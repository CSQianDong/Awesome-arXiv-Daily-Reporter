# What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA 

**Authors**: Jekaterina Novikova, Lovedeep Gondara, Sagarika Suresh, Jack Ji, Jithin Pradeep  

**Link**: [PDF](https://arxiv.org/pdf/2612.04322)  

**Abstract**: LLM judges and model agreement are increasingly used as inexpensive substitutes for answer keys, yet it is often unclear what these signals actually measure. We study this question using 19,269 financial QA items whose reference answers can be verified by executing their calculations, together with constructed wrong answers. Five LLM judges score answer support and question determinacy. We find that what a judge sees can change the construct it measures. When the stated answer is visible, a question intended to measure whether the context determines a unique answer also discriminates correct from wrong answers; for the larger tested judges, its normalized wrong-answer discrimination reaches 94-99% of the support question's. Rewording the instruction reduces this effect little, whereas hiding the answer eliminates pairwise discrimination by construction while preserving substantial variation in determinacy scores. We then examine unanimous model-reference disagreements, which agreement-based checks cannot distinguish by definition. On these items, each of four judges, including the generating model judging itself, separates correct from disagreeing items better when scoring the verified reference answer (AUROC 0.64-0.75; 0.80-0.86 on FinQA) than when scoring the model's answer (0.49-0.62), a paired gap of 0.13-0.17. The judges also side with the model against the reference on largely the same items. These results show that repeatability alone does not establish measurement validity and that the judge's information set should be treated as part of the measurement protocol. 

---
# Catalytic P systems with one catalyst are computationally complete 

**Authors**: Petr Sosík  

**Link**: [PDF](https://arxiv.org/pdf/2612.04280)  

**Abstract**: We show that catalytic P systems with one membrane and a single catalyst, working in the maximally parallel mode and taking results from halting computations, generate every recursively enumerable set of vectors of natural numbers. This settles a question that has been open since two catalysts were shown to suffice, and it refutes the conjecture that one catalyst is not enough. The proof simulates no zero test. It combines a decrement that blocks on an empty counter, in the spirit of the known simulation of partially blind register machines, with two new ingredients. An object with a non-cooperative rule $U \to UV$ emits one object in every step, so a population of such objects adds its own size to a counter in every step. Two populations that are created together and destroyed with a controlled delay yield an exact product of two counter values. Completeness then follows from the theorem of Matiyasevich, Robinson, Davis and Putnam. As a consequence, it is undecidable whether a P system with one catalyst has a halting computation, and one catalyst is the optimal number. 

---
# This Is Not a Competition: Modeling Interactions Between Word Senses in a Diachronic Polysemy Dataset Using Replicator Dynamics 

**Authors**: Michal Olbrich, Andreas Baumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.04264)  

**Abstract**: The relative frequencies of a word's senses change over time as a reflex of interactions between them. Although lexical semantic change has been extensively studied from both theoretical and, more recently, computational perspectives, the nature of interactions between individual word senses and how they evolve has not yet been systematically investigated. Here, we model this evolutionary interplay within the framework of Evolutionary Game Theory using replicator dynamics, a system of ordinary differential equations modeling scenarios such as competition, predation, and cooperation, governed by a matrix of interaction coefficients. To estimate these coefficients from empirical data, we employ methodology based on nonlinear least-squares optimization for fitting the evolutionary model to observed trajectories of word-sense frequencies. Our experiments show that cooperation is the most common interaction type for words with two senses, whereas predation dominates among words with three senses. Surprisingly, direct competition is not the prevailing interaction type, despite being one of the most frequently discussed mechanisms in theories of lexical semantic change. 

---
# AutoRankCS: Automatic Ranking of Clustering Systems through LLM Judges 

**Authors**: Monica Leone, Alberto Gasparin, Sebastian Steindl, Laura Aina, Nikos Voskarides  

**Link**: [PDF](https://arxiv.org/pdf/2612.04124)  

**Abstract**: Evaluating text clustering typically requires gold labels, which are expensive to obtain at scale. We present AutoRankCS, a reference-free framework that decomposes clustering quality as two prompt-based judgement tasks: precision (are a cluster's items mutually coherent?) and recall (were equivalent items wrongly split apart?). Together, these reveal whether a system over-merges unrelated items or over-splits coherent ones, with item-level judgements that illustrate each failure. Given competing clustering systems over the same corpus, AutoRankCS samples a small subset of items, obtains binary LLM judgements on each axis, and ranks systems by the fraction of items judged error-free. This reference-free ranking reproduces the gold B3 metric ordering at Kendall tau=0.76 for precision and tau=0.57 for recall across six dataset families (where tau=0 indicates no association and tau=1 perfect agreement). Importantly, judging roughly 5-10% of a corpus already suffices to preserve the full system ranking. Our results hold across two backbone LLMs tested as judges. 

---
# Variable-size Discovery and Representation of Atomic Propositions 

**Authors**: Francesco Ortame, Roberto Navigli  

**Link**: [PDF](https://arxiv.org/pdf/2612.04123)  

**Abstract**: Sentence embeddings represent meaning as a single fixed-size vector, regardless of the complexity of the input sentence. This design compresses all propositional structure into a single point, losing part of the internal structure of the sentence in the process. To address this, we introduce Atomic Proposition Embeddings (APE) to dynamically discover and encode atomic propositions in sentences as variable-size bags of vectors. We use a slot mechanism, inspired by object detection in computer vision, over an encoder backbone. APE is trained on a proposition-decomposed version of WikiSplit, and matches or outperforms sentence encoders up to 15x its size on PAWS-Wiki and SNLI with no task-specific fine-tuning, using proposition-level scoring rules at inference time. We further introduce PropSearch, a retrieval benchmark for proposition-level embeddings in which models must retrieve source sentences given atomic propositions. APE leads on PropSearch over proposition-level alternatives, with its advantage growing with sentence complexity. Ablations confirm the gains are architectural rather than data-driven and that APE can generalize over its training signal. We release our code, data and models for research purposes at this https URL. 

---
# Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning 

**Authors**: Fuyuan Zhang, Xiaodong Zhong, Huabi Liang, Ping Lu, Guirong Xu, Hengyuan Cao, Hui Zhang, Haidong Wang, Xiaohua Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04106)  

**Abstract**: Job-person matching is a core component of recruitment platforms. Large language models (LLMs) judge semantics better, yet deploying them here is difficult: online pipelines bound latency and concurrency, API and self-hosted inference costs scale with volume, and long chain-of-thought (CoT) tightens both. We study two scenarios and a low-cost path: resume screening must return a verdict in one minute, replacing a per-call external API with a self-hosted model; ad-invitation ranking must consume all JD-resume pairs in about ten minutes, so any slowdown misses the window. They leave one feasible region: a single small model with no-CoT inference.
We build on Qwen3-4B and organize JD dimension extraction, dimension-level matching, and overall matching into a capability ladder, with independent samples and one distillation pipeline for two-stage training: an SFT cold start followed by GSPO-based reinforcement learning (RL). On stratified evaluation sets (4,388/3,587/4,093), SFT (E9) raises the exact-match rate of both structured tasks from 23.0/14.2 to 72.4/59.8, and RL4 further to 88.4/64.1; overall matching stays near 0.64. Dimension extraction exceeds Qwen3.7-Max and DeepSeek-V4-Pro, dimension-level matching trails them by 3.6-7.8 pp yet beats Qwen3.7-Plus and DeepSeek-V4-Flash, and overall matching trades wins and losses with all four. RL gains shrink with reward verifiability: largest on extraction; on noisy semantic judgment, SFT must come first, with RL as conditional refinement.
Online experiments yield two re-ranking rules: the LLM re-ranking increment concentrates in a pCVR band, where in-band weighting helps, with limited cross-band gain; after rollout by job family, HR positive feedback rises in soft-semantic families and falls in hard-skill families, canceling out globally. LLM intervention in re-ranking should thus be opened by band and job family, not at full volume. 

---
# Pessimistic Process Supervision for Medical Reasoning 

**Authors**: Mohamed Imed Eddine Ghebriout, Gaël Guibon, Ivan Lerner, Christophe Cerisara  

**Link**: [PDF](https://arxiv.org/pdf/2612.04036)  

**Abstract**: Early errors in medical reasoning may causally propagate to later reasoning steps and should therefore be detected and handled has soon as possible. We propose a pessimistic process reward model (PRM) that distinguishes correct, erroneous steps, and inherited errors, and predicts the source of each inherited error. By tracking these dependencies, the PRM can use later steps to locate earlier errors that were initially undetected and guide revision from their source. We show that revising from predicted error sources improves answer performance over strictly restarting from the first detected error. Our approach improves answer accuracy over binary PRM and naive pessimistic PRM by mimicking a smarter process supervision. 

---
# OOM@GermEval Shared Task 2026: Classical ML, ModernGBERT, and Few-Shot LLMs for German Offensive Language Detection 

**Authors**: Henri Fröhlich, Marinus Holitschke, Matej-David Minar, Paula Wimmer, Tibah Hussein  

**Link**: [PDF](https://arxiv.org/pdf/2612.04010)  

**Abstract**: Detecting harmful content in social media is crucial for maintaining safe online spaces but remains challenging due to the nuanced nature of abusive language. This paper describes our submission to the GermEval 2026 Shared Task on Harmful Content Detection in Social Media, addressing all four subtasks. We explore and compare three approaches: classical machine learning classifiers, the modern transformer-based model ModernGBERT-134M, and a large language model approach using Qwen2.5-14B in a few-shot prompting setup. Additionally, we evaluate an ensemble utilizing a majority vote of all three methods. Our results show that the fine-tuned ModernGBERT appears to consistently perform better than the other standalone approaches, achieving the highest macro f1 scores in C2A ($0.8436$), DBO ($0.5975$) and DEF ($0.7467$). While the few-shot large language model (LLM) approach lags behind, the majority vote ensemble successfully improves robustness on the most challenging subtask, Violence Detection, reaching an f1 score of $0.3831$. Our findings highlight the continued competitiveness of domain-specific fine-tuned transformers over broader few-shot LLMs for highly specialized German text classification. 

---
# Multilingual Content Production with AI Assistance 

**Authors**: Kai Zhu, Kai Gu, Lorenzo Lupo  

**Link**: [PDF](https://arxiv.org/pdf/2612.03978)  

**Abstract**: We examine what AI-assisted translation contributes to reader access and the knowledge stock on multilingual platforms. Using multilingual embeddings and large language models, we compare assisted and independently written Wikipedia articles in ten languages, each paired with its English reference. After accounting for article characteristics, assisted articles contain about 27% more information in the target language because they carry over more from English. They add about half as much information beyond the English reference, and the pairwise knowledge stock is about 9% smaller. A reader of the target language alone finds more, while a reader or an AI system drawing on both languages finds less across the pair. These findings support evaluating assistance by what readers can access and what assisted articles add to the knowledge stock. 

---
# Chain-of-Thought Breaks at Small Output Vocabularies While Direct Answers Survive 

**Authors**: Tairan Fu, Carlos Arriaga, Javier Conde, Thomas Hikaru Clark, Pedro Reviriego  

**Link**: [PDF](https://arxiv.org/pdf/2612.03969)  

**Abstract**: Vocabulary pruning makes language models smaller and faster, but it is tested with direct-answer metrics. We ask what a small output vocabulary does to chain-of-thought (CoT) reasoning. The intervention acts at decoding time only: the model reads the prompt normally, but a logit mask lets it generate from only the lowest-index token identifier fraction {\alpha} of its ordinary tokens, plus the few tokens needed to write the answer line. We test 21 checkpoints on MMLU, ARC-Challenge and GSM8K. First, with lowest-index kept sets, CoT performance degrades faster: on MMLU and ARC the median model-task pair keeps about half of its accuracy at {\alpha} = 0.05 and under a fifth at {\alpha} = 0.01, while direct letter answers of instruct checkpoints survive down to {\alpha} = 0.001 (a lower bound, because the answer letters stay in the kept set). Second, the floor varies substantially between checkpoints and follows model version and post-training, not size. Third, at the smallest {\alpha} most correct CoT answers are written before any reasoning is done. Fourth, at {\alpha} = 0.05 a random set of tokens of the same size gives almost no correct answers (Qwen3.5-2B and 9B), while a set of the most frequent tokens does as well as or better than the lowest-index set (2B and 9B; the size of its gain on 9B GSM8K depends on 536 always-kept tokens), so the floor depends on which tokens are kept and not only on how many. We draw out what this means for evaluating vocabulary pruning: test with chain of thought, compare more than one way of choosing the kept tokens, and check stopping and parse rates, not only accuracy. 

---
# Beyond Standard Greek: Adapting Whisper for Greek Dialects through Curriculum Multitask Learning 

**Authors**: Antigoni Klimi, Dimitrios Damianos, Stavros Bompolas, Vivian Stamou, Stella Markantonatou, Vassilis Katsouros, Georgios Paraskevopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.03953)  

**Abstract**: In this work, we investigate training strategies for improved Whisper adaptation for Greek dialects under low-resource constraints. We propose a unified framework that integrates three pillars: data augmentation with an adjacent donor language, multitask learning (joint speech recognition and translation), and a staged curriculum. Our curriculum is implemented as a progressive training pipeline, beginning with cross-lingual translation and donor-language supervision, gradually transitioning to dialect-specific ASR. Empirical results across three distinct low-resource settings (Cypriot, Cretan, and Messenian) demonstrate that our method consistently outperforms conventional fine-tuning across various model scales. Furthermore, detailed ablations validate our design choices, confirming that the synergy between curriculum learning and multitask supervision is essential for effective adaptation. 

---
# When Does Preference Optimization Transfer to Reasoning? A Preference-Signal Ablation on Llama-3.2-3B-Instruct 

**Authors**: Abbas Sani  

**Link**: [PDF](https://arxiv.org/pdf/2612.03912)  

**Abstract**: Direct Preference Optimization (DPO) is a default post-training recipe, but its effect on mathematical reasoning is unclear, and reports of an "alignment tax" rarely separate the optimization method from the preference data. We run a controlled ablation on Llama-3.2-3B-Instruct (4-bit QLoRA) that holds the model, LoRA configuration, DPO hyperparameters, preference-set size (500 pairs) and evaluation fixed, and varies only the preference source: general chat preferences from UltraFeedback (Condition A) versus correct-vs-incorrect chains of thought sampled from the model itself on GSM8K training problems (Condition B). On 500 GSM8K test problems, with three seeds per condition and pre-specified tests (exact McNemar, Bonferroni-adjusted pooled McNemar, paired bootstrap), neither condition changes accuracy: mean differences from the 68.4% baseline are -0.3 pp (A, pooled p = 0.40) and -0.7 pp (B, p = 0.35), and every per-seed 95% CI includes zero. The training logs qualify this null. After 63 optimizer steps the final DPO loss is within 0.009 nats of ln 2 and late-training reward accuracy is 0.46-0.62 in every run, so neither model learned to reliably separate its preference pairs. The conditions still differ behaviourally: Condition A leaves 81% of greedy responses byte-identical to baseline, while Condition B changes 59% of them, with rescues and breaks roughly cancelling. Mean per-token KL divergence from the base model is indistinguishable between conditions (about 2.4e-4 nats). We conclude that this budget sits in an under-optimized regime in which a null result cannot distinguish an absent reasoning signal from an unlearned one, and we release code, preference data and per-problem outputs to support larger-budget follow-ups. 

---
# Recurloop Transformer: Superposition Across Depth and Tokens 

**Authors**: Wenjun Feng, Yifei Shen, Hao Liu, Jinbo Sun, Haoxiang Guan, Guang Liang, Xiaoqian Cheng, Zhouchen Lin, Bin Shao, Jiyan He  

**Link**: [PDF](https://arxiv.org/pdf/2612.03907)  

**Abstract**: Scaling large language models has relied on growing parameters, data, and compute together, leaving open how far efficiency can be pushed at fixed parameter count, in both finite-data and fresh-data regimes. A natural route is superposition, reusing shared weights for multiple computation steps along the two orthogonal dimensions of autoregressive modeling. Vertical depth loops iterate shared layers within each token, while horizontal cross-token loops pass each position's final state to the next token. Unifying both promises compounding gains, yet naive single-stream composition creates a representational conflict between token identity and carried history, trailing a plain Looped baseline at matched compute. Guided by ablations and mechanistic analysis, we introduce the Recurloop Transformer, combining gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule, where preserving an unperturbed token pathway enables cleaner information fusion between current tokens and carried history. Across 113M-1.3B parameters, Recurloop outperforms standard and looped baselines at every scale under matched tokens and FLOPs, delivering up to 2.39x FLOP efficiency (2.0x without data repetition), higher effective dense capacity, and 1.64x-1.85x H100 wall-clock training speedups. At 1.3B, Recurloop also achieves substantially stronger entity tracking and scratchpad-free code execution while surpassing Qwen3.5-2B-Base on the ten-task mean and all four math and coding benchmarks. Full-prefix decoding with Parallel KV caching aligns inference with training, adding +7.6 points at 1.3B while retaining 87%-93% of single-pass decode speed. We release all models, data, and code. 

---
# EGAL: Evidence-Grounded Multi-Agent Adversarial Learning at Inference Time for Research Ideation 

**Authors**: Riasad Alvi, Md. Ahashan Habib, Md. Faiyaz Abdullah Sayeedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03867)  

**Abstract**: Large language models have shown promise in automating research ideation, yet their quality is fundamentally constrained by the frozen parametric knowledge encoded during pre-training. We introduce EGAL (Evidence-Grounded Adversarial Learning), an inference-time multi-agent framework that addresses this limitation by grounding every adversarial optimisation step in dynamically retrieved external evidence. An Optimizer agent converts identified weaknesses into targeted literature queries within the same inference call, injecting retrieved contrasting papers into each subsequent revision step. A Dual-Criterion Discriminator enforces convergence only when the revised idea both improves over the previous iteration and demonstrably addresses the retrieved evidence, preventing surface-quality plateaus from masking unresolved evidence gaps. Across 1,000 papers spanning five scientific domains and nine open-weight language models (7B-685B parameters), EGAL improves feasibility by 22-31% over a parametric adversarial baseline. Over the same baseline, the Evidence Engagement Rate rises from 21% to 68% and the share of ideas free of direct contradiction by the retrieved evidence from 71% to 91%, indicating that the refined ideas explicitly engage the retrieved literature rather than only improving surface fluency. 

---
# DISSENT: Breaking False Consensus in Multi-Agent Debate via Evidence-Grounded Adaptive Control 

**Authors**: Chuyi Kong, Wenya Xie, Yiming Wu, Wei Gao, Jing Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.03780)  

**Abstract**: Autonomous multi-agent debate offers a scalable way to harness the interplay between collective and individual intelligence, however, its effectiveness mainly relies on when to terminate. Existing fixed-round, judge-based, and consensus-based methods overlook problem difficulty, incur additional cost and bias, or mistake agreement for meaningful convergence. In particular, interactive hallucination such as sycophancy and conformity may suppress informative dissent and drive isolated agent toward an erroneous majority, producing false consensus. To address these challenges, we propose Dissent, an evidence-grounded adaptive debate paradigm that preserves useful dissent through process control until further interaction provides no new information. Specifically, Dissent grounds debate in explicit evidence and citation chains, steers isolated agents to preserve independent judgment, and terminates at evidence saturation. Experiments across three tasks show that Dissent outperforms conventional termination methods. Our analyses further demonstrate that our method mitigates premature false consensus and hallucination propagation during social interaction, thereby improving multi-round debate dynamics. 

---
# Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling 

**Authors**: Sixian Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.03769)  

**Abstract**: In hierarchical top-$p$ sampling, grouping the same $d$ answers into different trees changes the draw distribution. For $p>1-1/d$, peeling off the most probable remaining answer keeps every answer reachable under any tree and minimizes model-expected single-draw accuracy. The threshold is sharp for $d\ge3$. Count potential survivors through the first rank whose weight reaches a fraction $p$ of the remaining mass. At $p=.90$, any menu size qualifies when at most nine answers can survive. In either regime, a tree that drops a survivor beats the chain on one draw but loses on all sufficiently large budgets for a gold answer sampled independently from the model. Averaged equally across the two four-choice benchmarks, the observed gold hit rate favored the controls at one draw and first favored the chain at three. 

---
# ALPS: Admissible Locality and Payload Semantics for Region-Based Parallel Mining 

**Authors**: M Mohaiminul Islam, Taukir Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.03741)  

**Abstract**: Region-based parallel mining assigns transactions to independently validating regions. When regions read the same starting state and merge accepted updates, payload-based placement can split debits of one balance and produce a negative balance. This paper characterises balance-safe placement in that execution model and evaluates whether a sender-local allocator can improve token retrieval. It proves that guarded-key locality is necessary and sufficient for balance non-negativity under samesnapshot, additive-merge execution without cross-region coordination. ALPS enforces the stronger sender locality needed for account-wide Ethereum nonces and combines semantic distance, interaction cut, and historical-load control. The evaluation uses four Ethereum and BNB Smart Chain traces of 145,372 recorded on-chain direct calls. Across 24 static settings, ALPS lowered the interaction cut relative to balanced sender k-means in all settings; retrieval locality improved in 19, tied in two, and worsened in three. In a prospective 70/30 holdout, ALPS scanned 4,404 rows at 90.78% suffix recall, versus 8,312 rows at 88.46% for a causal METIS adaptation, while incurring a higher interaction cut (.592 versus .097) and load imbalance (1.534 versus 1.191). The results identify a balance-safe option for retrieval-oriented workloads whose scan savings justify the interaction, load, and allocation costs; they do not establish end-to-end latency gains. 

---
# LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training 

**Authors**: Seungyoon Lee, Seongtae Hong, Sungbin Han, Jungseob Lee, Chanjun Park, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03679)  

**Abstract**: Effective context compression for Retrieval-Augmented Generation (RAG) requires a careful balance among three competing objectives: preserving evidence for accurate answer generation, achieving substantial context reduction, and minimizing latency introduced by the compression process. However, existing approaches struggle to harmonize these aspects, relying either on heuristic supervision or on large language models (LLMs), which fail to serve sufficient compression and incur considerable latency overhead. In this paper, we introduce LEAN, a lightweight, goal-aligned context compression framework that optimizes this triad of objectives through a tailored reward design and document-level inference. LEAN undergoes supervised warm-up to establish an evidence-aware policy and achieves a favorable balance through goal-aligned reinforcement learning, which employs answer quality and compression rate as a unified feedback signal. Empirical evaluations across various setups show that LEAN consistently achieves competitive RAG performance with high compression rates and extremely low compression latency compared to major baselines. Notably, these benefits become more evident as retrieval depth increases, as it discards a large portion of irrelevant content while maintaining essential cues. Furthermore, evidence-level analyses demonstrate LEAN's capacity to discriminate between supporting evidence and misleading distractors in noise-intensive environments. Our code and model are available at this https URL. 

---
# Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation 

**Authors**: Aswini Kumar, Apoorv Jain, Tanmoy Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.03629)  

**Abstract**: How might peace advocates such as Mahatma Gandhi and Nelson Mandela respond to hate speech online? Existing counterspeech generators often produce generic responses or condition on broad socio-pragmatic intents and emotions, overlooking the rhetorical strategies of influential philosophical personas. We introduce PeaceCONAN, a corpus of 9,792 counterspeech instances grounded in the pacifist philosophies of Gandhi and Mandela, and PULSE, a persona-guided discrete diffusion framework for counterspeech generation. PULSE learns persona-specific stylistic representations through vector quantization and fuses them with contextual features using a Continuous-Time Markov Chain formulation. In a two-phase pipeline, learned latent style codes guide the reverse diffusion process by dynamically modulating token-level transition rates. Across extensive experiments, PULSE outperforms 36 baselines, improving ROUGE-1 and BERTScore by approximately 3 points and ROUGE-2 and cosine similarity by approximately 2 points. Human evaluations further indicate strong perceived persona fidelity, fluency, and argumentative effectiveness. These findings suggest that combining persona-specific rhetorical style with contextual generation can produce more contextually relevant and rhetorically compelling counterspeech. 

---
# Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion 

**Authors**: Thu-Huong Vu, Christian Bizer  

**Link**: [PDF](https://arxiv.org/pdf/2612.03623)  

**Abstract**: Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and athletes with multi-hop attributes and the reference sources excluded, the adaptive RAG pipeline was the most accurate on every dataset across three rounds. It reached 89.9% cell accuracy against 85.1% and 70.4%, while issuing 41% fewer searches and incurring approximately 26% lower cost than the value-wise pipeline. All pipelines achieved approximately 95% precision on filled cells, so they differed mainly in how many cells they could fill. 

---
# Where Language Lives: Investigating Code-Switching Across Modalities in Small Vision-Language Models 

**Authors**: Akshata  

**Link**: [PDF](https://arxiv.org/pdf/2612.03605)  

**Abstract**: Code-switching is the alternation between two languages within a single utterance. It happens constantly in everyday speech and text, and increasingly in images too, such as a screenshot of a Hinglish tweet or a photo of a handwritten note. In vision-language models (VLMs), we do not know whether a model reads that text using the same attention heads it would use for plain text tokens, or whether reading language through pixels calls on a different set of heads entirely. We are not aware of prior work that tests this directly for code-switched content, comparing the same sentence as text and as a rendered image at head-level granularity. We test this with a three-condition design (A = text, B = image+query, C = image-only) on real Hindi-English and Spanish-English code-switched sentences, rendered as images and evaluated across four open, sub-3B VLMs spanning three decoder lineages. Using gradient-based head-importance scoring (LAHIS), we find that two of the four models keep text and image pathways separate, one nearly merges them for Hindi, and one shows no strong pattern either way. All four vision encoders can already tell Latin from Devanagari script by their first layer, though how well varies widely across models (0.63-0.99 peak balanced accuracy). Which heads a model treats as language-important tracks decoder lineage more closely than vision encoder or language competence. The overlap falls as lineage distance grows, from 18 of 20 shared heads for a same-lineage pair down to zero for the most distant pair. With only four models, this is an observation rather than an independently replicated finding. Zero-ablating these heads shifts output script well above a random-head control in every model tested, which indicates these heads causally affect the output script rather than merely correlating with it. We release the pipeline, the code-switched corpus, and the per-head results. 

---
# Far, Not Just Long: What Limits Long-Context Speculative Decoding 

**Authors**: Xiaolin Lin, Kai-Chiang Wu, Freddy Gabbay, Shaoyi Huang, Bing Li, Grace Li Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03576)  

**Abstract**: Speculative decoding speeds up large language models: a small drafter proposes several tokens, and the target model verifies them in one step. However, the acceptance of widely used drafters drops sharply on long inputs that the target handles well. We find that this drop comes mainly from distance: a drafter keeps its acceptance while the text it needs lies well within its effective range, the farthest distance it met in training and can attend to, and loses much of it once this text lies farther back. A longer input also lowers acceptance, but less. We observe this proximity law in EAGLE-3, DFlash and DSpark drafters of several targets, whether training or an attention window sets the range. It leads to a placement principle: a method restores much of the lost acceptance when it places the needed text within the effective range. As one way to apply this principle, we propose FreeLong, a training-free and lossless method that moves the needed text into the drafter's effective range. The target picks the needed sentences with its own attention, and the drafter reads only these sentences and the most recent tokens, in a 2K token working set. Across ten released drafters at 32K and 128K tokens, FreeLong raises acceptance to 1.8-2.6 times that of the original drafters on RULER and 1.2-2.6 times on AgentLongBench. In SGLang, it decodes 1.6-6.6 times faster than the target alone and 1.2-2.3 times faster than the original drafters. 

---
# One Token Flips the Verdict: Hypergraph Propagation and State Readout Dissociate in Selective Belief Revision 

**Authors**: Yilin Huang, Yining Sun, Hongming Tan, Wai Kin Victor Chan  

**Link**: [PDF](https://arxiv.org/pdf/2612.03544)  

**Abstract**: Selective belief revision requires propagating evidence changes while preserving judgments whose justification remains unchanged. We identify a propagation-readout dissociation in two 8B language models. We introduce Evidence-Intervention-Claim (EIC) to track each claim's supporting and opposing coverage as evidence changes. Updating intermediate hypergraph sources improves multihop revision over matched StaticSource training by 9.01 points on FLDx2-formal and 34.34 on EntailmentBank across three Qwen seeds. Yet pairing a graph-recoverable partial endpoint with itself reduces Qwen's joint accuracy from 94.94% to 11.24%, despite unchanged endpoint evidence and a bitwise-identical graph residual. Changing only the preceding state token from partial to full raises conditional second-state partial accuracy from 12.92% to 82.58%. Crossed interventions separate token, companion-evidence, and generated-history effects; a pre-specified prospective source-disjoint replication supports the same pattern. Frozen probes reveal decodable correct-state information on failed endpoints, and source-trajectory interventions demonstrate causal influence on native predictions. The dissociation also persists, though attenuated, when oracle graphs are replaced at inference by cross-fitted predicted graphs in an additional Qwen control. A matched Shared/Masked comparison isolates generated-label visibility while preserving training coverage, paired output grammar, supervision, and main-decoder forward-token budget. On non-identical evidence views missing different necessary premises but warranting partial at both endpoints, Joint accuracy rises from 8.37% to 59.67% across three Qwen seeds, at original-task affected/preserved/multihop Joint costs of 2.03/0.10/3.91 points. These findings identify generated-label visibility as a controllable source of judgment errors and quantify the preservation-update trade-off. 

---
# Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge 

**Authors**: Jiajun Zhu, Kai Zhang, Meikai Bao, Ye Liu, Yalong He, Renyu Zhu, Runze Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03541)  

**Abstract**: Long-term conversational agents require memory systems that continuously acquire and maintain user-specific knowledge from unstructured dialogue histories. Existing LLM memory solutions often rely on flat text storage or coarse summaries, which suffer from redundancy and weak factual grounding, making it difficult to reason over evolving information in long-term interactions. To address this issue, we propose \textit{Schema-Mem}, a structured and evolving memory framework inspired by Schema Theory in cognitive psychology, which represents conversational knowledge as fact-level schema units. Schema-Mem incrementally builds a connected memory graph by extracting key facts from each dialogue turn, linking related historical units through hybrid lexical-semantic search, and refining memory via LLM-based verification to resolve conflicts and incorporate new details. For response generation, it performs multi-source retrieval to provide grounded evidence for reliable answers. Extensive experiments on LoCoMo and LongMemEval show the efficacy of Schema-Mem in maintaining long-term memory and producing reliable responses during extended interactions. 

---
# Mixture-of-Readers (MoRe): Enabling Scanpath Generation for Different Reader Groups 

**Authors**: Anna Bondar, David Robert Reich, Lena Ann Jäger  

**Link**: [PDF](https://arxiv.org/pdf/2612.03499)  

**Abstract**: Eye movements during reading constitute a rich behavioural signal of moment-to-moment cognitive processing. As such, they have long served as a central dependent variable in psycholinguistic research, and, recently, have been leveraged for cognitively enhancing language models. However, eye-tracking data are scarce, which has motivated the development of deep learning models of eye movements during reading. Previous work has shown that these models benefit from training on multiple reader groups, partly because this increases the amount of training data. A central limitation of previous approaches, however, is that, despite being trained on heterogeneous data, the models generate overly homogeneous scanpaths and fail to capture group-specific reading patterns. Preserving such group-level differences is important for both psycholinguistic and NLP research. In this paper, we introduce Mixture-of-Readers (MoRe), a model based on a mixture-of-experts architecture for generating group-specific scanpaths. We experiment with different routing mechanisms and evaluate our approach by predicting scanpaths for dyslexic and neurotypical L1, as well as L2 readers across English and Danish. We evaluate the models in terms of predictive performance and their ability to preserve scanpath diversity between and within reader groups. We further analyse the expert selection patterns across the reader groups. 

---
# Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level 

**Authors**: Suryodaya Bikram Shahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03368)  

**Abstract**: Tokenizers are usually judged by how few tokens they need. We test whether that predicts model quality for Devanagari languages. We build Ancoda, a lossless byte-level BPE tokenizer that keeps frequent Devanagari letter units intact inside an ordinary merge table. In each of four vocabulary-size classes it needs the fewest tokens per word on Devanagari text of the 20 tokenizers we compare, though it loses English at 32k to 128k. We then train 59M-parameter language models that differ only in the tokenizer, three seeds each, under a pre-registered decision rule. Our main finding is that tokens per word on test text, the usual measure, did not predict model quality. A Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte. A plain BPE tokenizer trained on the same text as Ancoda needs more Nepali tokens, yet gives an equally good model. And Ancoda's small lead over two Yak tokenizers on held-out text from its own sources disappears on FLORES+. On our held-out set, the best models came from the two tokenizers trained on text like the models' own; our design for keeping letters intact added nothing to bits per byte. Ancoda's models are worse on text with joiners; removing synthetic joiner text from its training helps with ZWJ but not ZWNJ, which it hurts on FLORES+. 

---
# RLEF: Reinforcement Learning from Ecosystem Feedback for LLM-Powered Industrial Retrieval 

**Authors**: Ziwei Guan, Shivani Modi, Buyun Zhang, Liang Luo, Zhengyu Zhang, Jingjing Zhang, Tongyi Tang, Maksym Omelchenko, Abhinandan Kelgere Ramesh, Hongnan Wang, Wenqian Ye, Junlan Lu, Yang Cao, Pan Chen, Xinyue Zhu, Xiao Liu, Li Li, Liquan Huang, Aidong Zhang, Wenlin Chen, Qin Huang, Ellie Dingqiao Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03359)  

**Abstract**: Industrial recommendation systems increasingly use LLM-generated content as input, but the generators are still trained primarily with language-level objectives that ignore the retrieval outcomes their content induces. Attributed conversions appear to provide the missing supervision, but each conversion reflects a specific interaction. The resulting signal is sparse and does not generalize across the broader candidate set. We propose Reinforcement Learning from Ecosystem Feedback (RLEF), which combines attributed conversions with qualified off-loop engagement and turns them into a rank-based reward over the serving candidate index. For mobile app advertising on a major platform, we post-train an LLM generator with on-policy rollouts scored by the frozen production encoder and serving-time candidate index, rewarding profiles that rank feedback targets ahead of hard-negative competitors. Across five independent offline runs, RLEF improves recall@200 by 10.6% over a strong reward-filtered distillation baseline. Reward-source controls show that ecosystem feedback supplies most of the gain, while evaluations with nine dense encoders show transfer beyond the training embedding space. We deployed in two stages. A first launch introduced the semantic-profile path with a zero-shot generator and lifted the App Ads topline metric by 2.1% and conversion rate by 1.0%. A follow-up launch of the RLEF-trained generator, with an updated candidate ordering, added a further 2.79% and 0.8%, respectively. 

---
# Coupled Activation Flow and Submodular Path Selection for Context-Bounded Knowledge Graph Question Answering 

**Authors**: Yang Gao, Zuoxu Zhao, Jianshu Zhang, Xing Wang, Lin Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.03321)  

**Abstract**: Growing data-privacy and governance demands increasingly compel institutions to self-host language models rather than transmitting sensitive queries and proprietary knowledge graphs (KGs) to external cloud services; under practical hardware and serving-cost constraints, locally deployed 8B-27B small-to-medium language models (SLMs) offer economical choices yet operate under tight context-memory limits. However, existing KG retrieval methods suffer from slow traversal speed, complex fine-tuning or multi-agent deployment, and heavy prompt token consumption that inflates inference latency, raising a central hypothesis: can accurate multi-hop KG retrieval be achieved with fewer tokens, faster speed, and simpler training-free deployment? To test this hypothesis, we propose Coupled Activation-Flow Gated Memory Knowledge Retrieval (CAF-GMKR), a single-step, training-free framework that couples unique-predicate hybrid priors and one-hop compound value type (CVT) sibling lookahead with a forgetting-contracted graph memory, multi-parent atomic path blocks, and twin-greedy submodular knapsack selection under exact byte-pair encoding (BPE) ceilings. Across locked evaluations on WebQSP (N=1,639) and zero-shot MetaQA (N=3,000) spanning three local 5-bit SLMs (Qwen3-27B, Qwen3-8B, and Llama-3.1-8B-Instruct) and five BPE ceilings (1k-12k), CAF-GMKR attains 0.6817-0.7458 Set F1 on 27B (0.8063-0.8093 on two-hop CVTs at 8k-12k), outperforming nine single-step baselines (p <= 0.0002) and iterative Think-on-Graph agents (+23.5-31.3 points at 1k). Notably, 27B CAF-GMKR at 2,048 tokens (0.7158 F1) surpasses 8,000-token baselines, 8B backbones peak at 2k-4k (0.7022 and 0.6821 F1, exceeding 8k), and 12k retrieval accelerates by 26.7x (357.5 ms), validating token-frugal, cross-family KG retrieval for private on-premise SLMs. 

---
# SHEMA: Learning to Listen with Temporal-Depth Prefixes for Frozen SpeechLLMs 

**Authors**: Yunsu Kim, Eunil Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.03229)  

**Abstract**: Existing SpeechLLM adaptation methods primarily focus on improving language model reasoning, while largely overlooking how incoming speech is represented during streaming. We propose SHEMA, a listening-centric framework that steers intermediate speech representations through temporal-depth-conditioned prefixes. A lightweight prefix generator is trained solely with downstream response supervision, keeping both the speech encoder and LLM decoder frozen. Across two SpeechLLM backbones and three tasks, SHEMA consistently outperforms parameter-matched encoder LoRA, while achieving competitive performance with LLM-side LoRA in several settings. Representation analyses reveal multidimensional perturbations that remain distinguishable through the frozen LLM decoder. Inference-time interventions further confirm their functional importance, highlighting the effectiveness of steering how SpeechLLMs listen rather than modifying how they reason. 

---
# VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses 

**Authors**: Ming Zhang, Changhao Jiang, Yifei Cao, Yujiong Shen, Shunhua Zhao, Yuhui Wang, Jiayi Chen, Yueyuan Huang, Zhenghao Xiang, Mingxu Chai, Maxm Pan, Tao Gui, Qi Zhang, Xuanjing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03227)  

**Abstract**: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.742, so this pair cannot test source specificity. Corpus stance thus forecasts value-sensitive behavior on retrievable, stance-bearing questions without certifying provenance. Our code and data are publicly available at this https URL. 

---
# Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction 

**Authors**: Hyunsu Go, Sumin Lee, Kyeonghun Kim, Subeen Lee, Eunseob Choi, Ken Ying-Kai Liao, Nam-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03188)  

**Abstract**: Evaluation protocols for eye-tracking-based reading-comprehension prediction differ in which readers and texts are this http URL also differ in whether training contains correctness labels from other responses by the same reader or to the same question. Reported performance can therefore reflect both current-trial inputs and information from other responses. We use paired comparisons that hold the base predictor and test observations fixed while adding cross-fitted reader or question corrections. On OneStop and SB-SAT, large question-level gains fall to 0.3 and 0.5 AUROC percentage points after inputs that distinguish questions are added. The OneStop reader-level gain remains about six AUROC percentage points across representations. In a prequential evaluation, earlier responses improve pooled AUROC but not within-reader ranking. These differences support reporting current-trial performance separately from performance augmented with other response labels. 

---
# UI-Redline-bench: A Benchmark for Web UI Code Modification based on Redline Instructions 

**Authors**: Satoshi Hiai, Ryo Fujii, Yosuke Kishinami, Makoto Morishita  

**Link**: [PDF](https://arxiv.org/pdf/2612.03171)  

**Abstract**: While humans frequently use non-linguistic visual marks such as simple sketches in collaborative work, interpreting these marks remains a crucial challenge for Vision-Language Models (VLMs). To systematically evaluate this capability, we focus on the Web UI development "redline" process as a practical scenario where such intuitive marks are essential for conveying intent that is difficult to verbalize. Accordingly, we propose a novel code modification task driven by visual instructions on screenshots and introduce a new benchmark UI-Redline-bench. Unlike existing benchmarks that primarily rely on natural language instructions, our benchmark uniquely challenges models to process human-crafted visual annotations directly as input, closely mirroring real-world design review practices. Evaluation experiments using major VLMs reveal that current models still face significant hurdles in appropriately interpreting these visual marks. In particular, our analysis suggests that integrating spatially distant information, such as resolving references connected by annotated arrows, is a key difficulty. 

---
# Distilling Model-Inherent Reasoning Circuit for Large Language Models 

**Authors**: Wenshui Luo, Jialiang Tang, Jie Yang, Chen Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.03091)  

**Abstract**: Knowledge Distillation (KD) is widely adopted to compress Large Language Models (LLMs) by aligning the output distributions of teacher model and student model. However, output matching alone does not explicitly characterize the internal computations reflecting the teacher's reasoning capability, and directly aligning the representations of paired Transformer components risks disrupting the student's intrinsic reasoning pattern. To address these limitations, we propose model-inherent Reasoning Circuit Distillation (RCD). RCD characterizes model-inherent reasoning patterns as critical circuits formed by Transformer edges, with a separate circuit identified for each model using Edge Attribution Patching with Integrated Gradients. Subsequently, to transfer the teacher's reasoning capability, RCD aligns the predictive effects of both circuits by matching the logit variations induced by circuit attenuation. Theoretically, we establish guarantees for recovering the ground-truth reasoning circuits and show that the empirical RCD loss controls the population discrepancy in predictive effects between the ground-truth circuits of the teacher model and the student model. Experiments on mathematical reasoning and code generation show that RCD consistently outperforms state-of-the-art KD methods. 

---
# Distilling Language Knowledge Across Generative Processes 

**Authors**: Yangtian Zhang, Yizhe Zhang, Hanqing Zeng, Yuxin Xiao, David van Dijk, Rex Ying, Yang Song, Fei Sha  

**Link**: [PDF](https://arxiv.org/pdf/2612.03006)  

**Abstract**: Diffusion language models enable parallel text generation. Prior work has shown that distillation from pretrained autoregressive (AR) models offers a promising route to acquiring strong language capabilities. However, the causal-prefix supervision used in prior work does not fully account for the mismatch between the two generation processes: an AR teacher predicts from a left prefix, while a diffusion student reconstructs missing text using observed context on both sides. To address this mismatch, we introduce CrossDLM, a framework for distilling language knowledge across these generative processes. CrossDLM uses the teacher's sequence-level scores to evaluate candidate tokens in the context of subsequent text, providing supervision for bidirectional reconstruction. This supervision incorporates visible evidence while accounting for uncertainty in unresolved content. Shared teacher computation across token alternatives and aggregation over a small number of student-generated completions make this supervision practical. With on-policy self-distillation, CrossDLM converts pretrained AR checkpoints into DLMs using approximately 0.10B generated rollout tokens per model. It outperforms causal-prefix distillation across a range of benchmarks and model families. 

---
# UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models 

**Authors**: Vy Nguyen, Ziqi Xu, Jeffrey Chan, Estrid He, Feng Xia, Renqiang Luo, Erik Cambria, Xiuzhen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03002)  

**Abstract**: Large language models often hallucinate, producing fluent yet incorrect answers rather than acknowledging uncertainty. A large body of prior work mitigates this problem by improving model capability and factual grounding, incorporating external evidence, and encouraging abstention under uncertainty. Despite these efforts, recent research suggests that, even with error-free training data and explicit abstention examples, models retain a persistent tendency to generate plausible but unsupported continuations under common training and evaluation practices. We call this tendency overcommitment. We propose Unlearning Overcommitment (UnCommit), a post-training framework that treats overcommitment as a behavioural tendency to be suppressed, thereby reducing hallucinated answers. UnCommit estimates a low-dimensional representation subspace in which overcommitment is distinguishable from legitimate answering and general instruction-following, then trains a lightweight LoRA adapter to redirect overcommitted representations toward abstention while preserving desired behaviours. Across dense and Mixture-of-Experts (MoE) models and diverse benchmarks, UnCommit reduces hallucinations through appropriate abstention, achieving a 9.6-percentage-point reduction in false commitment rate over the strongest baseline, while also reducing hallucinated responses on unseen factual benchmarks and largely preserving legitimate answering behaviour. 

---
# Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning 

**Authors**: Rui Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.02997)  

**Abstract**: In multistep mathematical reasoning, each step builds on earlier ones. An early error can carry over to later steps and compound until the reasoning fails. An important question for reliable reasoning is how to use past corrections to recognize steps that are prone to error and decide when to prompt a model to check its work before it proceeds. We introduce E2SG (Experience to Streaming Guidance), a streaming guidance framework that draws on past solutions and corrections to identify common sources of error and ways to check and revise the reasoning. When the solver agent reaches a step that has caused problems in the past, the guidance agent can use the reasoning so far to prompt the solver to check that step before continuing. Once the answer is complete, the system verifies it, corrects it if needed, and uses the full record to update its experience library. The process requires no updates to model parameters. We evaluate four large language models on five mathematical problem sets, using each set both to accumulate experience and to evaluate performance. Average accuracy rises from 42.2% when the models solve the problems independently to 59.3% with the full E2SG framework. These results support the value of E2SG for mathematical problem solving and illustrate how models revise individual reasoning steps in response to guidance. 

---
# DLA: Decomposed Latent Attention for Looped Language Models 

**Authors**: Zhenhe Wu, Weihua He, Xinlai Kang, Yaping Jin, Haoyu Wang, Hanlin Xu, Weizhe Lin, Yonghan Dong, Yihang Luo, Xianjie Wu, Yaoyuan Wang, Jie Hu, Hanting Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02990)  

**Abstract**: Looped language models increase test-time computation by repeatedly applying shared Transformer layers, but storing key-value (KV) states from multiple loops introduces substantial inference memory overhead. We introduce Decomposed Latent Attention (DLA), which stores the full-dimensional mean across loops and compresses the remaining variation into low-dimensional contrast codes. Each loop reconstructs its historical KV states on demand. To address the discrepancy between parallel training and token-sequential inference, we further introduce DLA-SW, a sliding-window variant that retains exact KV states for recent tokens and completed compressed codes for distant history. When the training block fits within the window, block-parallel training preserves the cache dependencies of tokenwise decoding on the same prefix. DLA and DLA-SW are trained with the task loss only, without additional reconstruction supervision. We evaluate DLA and DLA-SW on Ouro-1.4B-Thinking and Huginn-3.5B across MATH-500, MBPP+, and QASPER using fixed cache hyperparameters. Averaged over these six settings, DLA reduces resident memory by 23.5% relative to LLA, while DLA-SW reduces by 15.2% relative to HLA. Across all twelve paired comparisons, the DLA variants improve task scores by 2.29 points on average. 

---
# PreLat: Prefill States as Latent Messages Between Model Families 

**Authors**: Zhen Lei, Jingyang He, Xin Shu, Ang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.02983)  

**Abstract**: Language models in multi-model systems usually exchange text, which any model can read but which must be decoded token by token. Latent channels avoid decoding, yet existing cross-family designs are typically trained per model pair, modify receiver internals, or keep most of their gains when messages are swapped with another example's. We present PreLat, a cross-family interface that builds messages directly from a sender's single question-conditioned prefill pass: a Perceiver-style encoder compresses the prefill states into latent slots, and a receiver-specific linear reader maps them into the input embeddings of a frozen receiver from another family. We train it by distilling the receiver's answers under the sender's best written candidate, so text guides training but is never decoded at inference. In multi-hop QA where only the sender sees the evidence (Llama-3.2-3B -> Gemma-3-4B), PreLat's gains depend on message content (35-64 F1 are lost when messages are swapped); it outperforms the base sender's text on HotpotQA, MuSiQue and 2WikiMultiHopQA and matches or exceeds text senders fine-tuned on the same messages, at 8.2-9.0x lower median single-request latency than 128-token text. Because the two sides are decoupled, a new model joins at O(1) training cost by training only its own interface: with new senders (Phi, Gemma, Falcon) and receivers (Mistral, Llama, OLMo), the nine pairs never trained together recover 0.72-0.88 of the text gain on held-out test splits, and training a new sender against a fixed two-model panel improves its link to receivers outside the panel at matched training steps in all four tests. Prefill states thus provide fast, reusable messages for cross-family information transfer. 

---
# LLMs Probe, Experts Decide: Disagreement-Guided Taxonomy Refinement 

**Authors**: Mengyang Qiu, Yang Gu, Jungyeul Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.02935)  

**Abstract**: Annotator disagreement is usually treated as noise, even though its recurrence can signal defects in the annotation taxonomy itself. Finding and repairing such defects is labor-intensive, because each revision cycle traditionally requires a new round of human annotation. The present study introduces Disagreement-Guided Taxonomy Refinement (DGTR), an expert-led method that treats recurrent disagreement among large language models (LLMs) as diagnostic evidence for revising the taxonomy. Multiple LLMs independently annotate the same data, recurrent disagreements are diagnosed, and experts revise the taxonomy and record each revision's expected effect before re-annotation. The method was tested in a controlled retrospective case study, in which five LLMs labeled the same learner edits under three existing versions of a Chinese learner grammatical error taxonomy. Agreement among the five models rose from Fleiss' $\kappa$ = 0.52 to 0.72 on the development set, and the increase held on the test set. In a blind check of the final version, two experts agreed on the major label layers, and model labels largely agreed with their consensus. The findings suggest that LLM disagreement offers scalable, systematic evidence for taxonomy development, with experts deciding which distinctions are worth keeping. 

---
# Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs 

**Authors**: Alvin Tan, Jay Campanell, Richa Misra, Naina Panjwani, Jessica Fu, Rida Faraz, Joel Walsh  

**Link**: [PDF](https://arxiv.org/pdf/2612.02922)  

**Abstract**: Despite advances in the instruction-following capabilities of LLMs, long-form content generated by state-of-the-art models still lacks coherence and consistency. Previous work in Question Answering and factual text generation has leveraged knowledge graphs (KG)' representation capabilities, but there have been limited efforts to incorporate KGs in creative tasks. To improve LLMs' zero-shot performance in narrative generation, we propose a multi-agent story generation pipeline with knowledge graphs as long-term context storage to improve character and relationship consistency in long fiction. To this end, we designed and tested a pipeline that can generate long narratives chapter by chapter with LLM agents responsible for generation planning, knowledge graph extraction, and next chapter generation. We also created a comprehensive list of starting prompts to evaluate the pipeline's performance across genres. In order to evaluate the pipeline quantitatively, we devised a novel retention-based story consistency metric due to a gap in effective quantitative metrics for unreferenced text generation. The character retention metrics and relationship retention metrics reflect a narrative's long-term consistency across chapters. Through a statistical analysis of stories generated with the multi-agent KG pipeline and those generated with naive prompting, we found significant improvement in retention and cohesion in stories generated with KG guidance. 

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
# LIM-Fuse: Automatic Lexical Hate Speech Detection through Anchor Identification and Multi-Source Fusion 

**Authors**: Breno M. M. U. Cavalcanti, Camila B. Vieira, George D. C. Cavalcanti, Rafael M. O. Cruz  

**Link**: [PDF](https://arxiv.org/pdf/2612.02832)  

**Abstract**: Lexical hate speech detection requires identifying offensive target terms and combining complementary semantic signals, such as dictionary and LLM-generated definitions, to assess contextual toxicity. Existing methods, however, depend on manually annotated anchors and small generative models. We extend this framework through: (i) a Lexicon Identification Module (LIM) that extracts target terms directly from raw text; (ii) context-aware definitions generated by stronger LLMs; (iii) a comparison of fusion strategies, including concatenation, Stacking, and Cross-Attention; and (iv) an analysis of evaluation protocols. Replacing annotated anchors with LIM predictions preserves or improves classification performance, while stronger LLM definitions provide a stable complementary signal, especially with automatically predicted anchors. Multi-source models outperform the best single-source configuration across all encoders and protocols, with Stacking achieving the strongest generalization performance (78.83 OoV macro-F1). We also show that standard cross-validation can misrepresent lexical generalization because terms with conflicting labels across folds distort results, supporting term-disjoint evaluation as a cleaner benchmark. Code: this https URL. 

---
# Coh-Metrix for German: Development, Validation, and Cross-Linguistic Evaluation of a Multilevel Text Analysis Resource 

**Authors**: Daniel Baumartz, Maxim Konca, Alexander Mehler, Mevlüt Bagci, Felix Voll, Quentin Weinbrenner  

**Link**: [PDF](https://arxiv.org/pdf/2612.02824)  

**Abstract**: Computational text analysis requires linguistic measurement instruments whose validity, interpretability, and cross-linguistic comparability can be systematically assessed. Coh-Metrix provides a theoretically grounded set of indices spanning multiple levels of textual organization, but its applicability across languages remains limited. We present an open-source, extensible reimplementation of Coh-Metrix and its adaptation to German. We document differences in linguistic resources and operational definitions, assess fidelity to the original implementation, evaluate predictive validity on multiple benchmarks, and investigate cross-linguistic comparability using parallel texts. While individual indices vary in their fidelity and cross-linguistic correspondence, the feature sets capture established differences in text difficulty and achieve predictive performance comparable to existing linguistic feature sets. Beyond readability assessment, we investigate linguistic differences between human-written, AI-generated, and hybrid human-AI texts across genres, generators, and languages. We find multidimensional, predominantly genre-dependent differences, rather than a uniform linguistic profile of AI-generated text. Finally, we apply the indices to parliamentary speeches in the German Bundestag from 2017 to 2026. The proportion of speeches classified as AI-like by one of our detectors increases from at most 3.3% through 2024 to 12% in 2025 and 2026, with corresponding changes observed within individual MPs. The reported decline in linguistic complexity manifests primarily in shorter sentences rather than reduced lexical complexity. These findings show the analytical advantages of multidimensional linguistic measurement over aggregate readability and detection scores, while highlighting the limitations of transferring such measurements across languages, genres, and modes of text production. 

---
# DR Tulu 2: Scaling Simulated Environments for Deep Research Agents 

**Authors**: Zijian Chen, Gonçalo Faria, Jingming Zhuo, Rulin Shao, Shashank Gupta, Dongfu Jiang, Luke Zettlemoyer, Pang Wei Koh, Noah A. Smith, Faeze Brahman, Pradeep Dasigi, Akari Asai  

**Link**: [PDF](https://arxiv.org/pdf/2612.02821)  

**Abstract**: Long-horizon reinforcement learning (RL) for Deep Research agents is challenging to scale. Repeated live web search API calls make long rollouts slow and costly, and synthesizing realistic tasks beyond entity-centric web questions remains difficult. Inspired by automatic environment construction for coding agents, we introduce DR-Anything, a framework that co-designs research tasks and simulated search environments for long-horizon RL. Given a document collection and a small set of seeds, DR-Anything uses a Deep Research agent to synthesize questions and verifiers grounded in the collection, and expands the local search corpus with web pages an agent is likely to issue queries for. We use DR-Anything to construct training environments for general web search, finance, and science. Local retrieval reduces search wait time per rollout 233-fold, enabling substantially higher training throughput without per-query API fees. We observe no sim-to-real gap across the three domains, with agents trained in simulation matching the performance of those trained using live search. Trained entirely in these simulated environments, our model, DR-Tulu2-4B, sets a new state of the art among open Deep Research agents on 9 of 10 diverse benchmarks, outperforming specialized agents nearly 10 times its size and on par with general models nearly 100 times its size. 

---
# Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue 

**Authors**: Fatemeh Fardno, Vishesh Prasad, Arindam Banerjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.02814)  

**Abstract**: RLHF-trained language models are typically optimized during training for the quality of individual responses and deployed with fixed parameters, without explicitly optimizing for how each response shapes subsequent user behavior. Yet dialogue is inherently sequential: a response that appears preferable in isolation, such as a confident answer to an ambiguous request, may lead to a worse conversational outcome than a seemingly less helpful response, such as a clarifying question. We propose imagined-conversation planning, an inference-time method that couples a preference oracle, an LLM-based user simulator, and a conversation-level value function. For each candidate response, the model imagines how the conversation would unfold over $H$ assistant-user exchanges, evaluates the resulting trajectories using turn-level preference rewards, a terminal conversation score, or their combination, and selects the candidate with the highest estimated objective, inspired by the principles of model predictive control. We use a preference reward defined relative to a fixed reference policy to avoid the degeneracy of comparing a policy against its own samples. We also discuss gradient-based local policy adaptation as an extension and examine the challenges of differentiating through discrete rollouts. We evaluate the resulting conversations on PRISM and ColBench, using multiple LLM-based evaluators to compare the three planning objectives against direct sampling and Best-of-$K$ selection. Our preliminary results highlight the potential of conversational lookahead to improve response selection and suggest that the effectiveness of inference-time planning depends on the choice of planning objective. 

---
# DualBO: Diversity-Aware Candidate Generation and Semantics-Behavior Coupled Bayesian Optimization for Prompt Search 

**Authors**: Ruotian Wu, Ahmad Rashid, Syed Shariyar Murtaza, Utkarsh Soni, Eugene Wen, Pascal Poupart  

**Link**: [PDF](https://arxiv.org/pdf/2612.02673)  

**Abstract**: Black-box prompt optimization is limited by both the quality of generated candidates and the reliability of candidate selection. Direct reflection-based rewriting often produces similar local variants, restricting the search space available to the optimizer. Meanwhile, Bayesian optimization (BO) based only on prompt behavior over a small minibatch can exhibit high posterior uncertainty when observations are sparse. We present DualBO, a prompt-search framework that addresses both limitations. First, staged strategy-oriented generation proposes distinct rewriting strategies before instantiating them as prompt candidates, reducing average pairwise F1 from 0.68 to 0.32. Second, a dual-view Gaussian Process surrogate combines task-grounded correctness vectors with semantic prompt embeddings for more stable candidate selection. Experiments over 10 runs on ETHOS, ARC, MMLU-Pro, and HotpotQA show that DualBO consistently outperforms behavior-only and semantic-only BO and is competitive with reflection-based optimizers while using substantially fewer model calls. Code for our work is available at: this https URL. 

---
# Dissociating word retrieval from semantic control in lesioned language models 

**Authors**: He Wang, Jingbo Chen, Wei Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02466)  

**Abstract**: Semantic dementia (SD) and semantic aphasia (SA) impair the same semantic tasks, yet whether their clinical markers reveal lost knowledge or inaccessible knowledge remains debated because natural lesions rarely isolate one function. We used these markers to locate and lesion components of a pretrained mixture-of-experts language model (Qwen3-30B-A3B-Instruct-2507), a simulated patient with known damage. Removing seven experts and one attention head lowered the probability of the correct name, given the concept's definition, most for rare words while comprehension stayed intact, the frequency effect of SD, and made naming rely more on a cue giving the name's first two letters. Removing four attention heads impaired choosing which of two words goes with a probe word when the wrong word was close in meaning. Applied only where the model writes its answer, this lesion made misleading cues more costly while correct cues helped as before, the semantic control deficit of SA. Size-matched random lesions produced neither pattern. In an exploratory second model, Phi-3.5-MoE, sets with both effects emerged, although only its retrieval set matched the main model on the other tasks. The lesions missed the associative naming errors and larger cue benefit of SA, and only a lesion optimized toward a damaged semantic hub made the same concepts fail in naming and comprehension, the profile of lost knowledge, and then only weakly. In this model, word retrieval and semantic control depend on separable components, and a frequency effect and cue benefit can arise with intact knowledge. Failing the same concepts across tasks and gaining little from cues remain the candidate markers of lost knowledge. 

---
# Grounded Policy Learning for Computer Use Agents 

**Authors**: Hyunseo Yang, Byungwoo Jeon, Jinheon Baek, Jinwoo Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.04357)  

**Abstract**: Multi-modal large language models have given rise to computer use agents (CUAs) that perceive screenshots and operate real desktop applications over long horizons. However, these agents frequently take actions that are plausible for the task at hand but not grounded in the given screen. We attribute this behavior to imitation learning on human demonstrations, in which nearly every action has its intended effect. The agent can therefore predict the next action from the instruction and its previous actions without reading the current screen. To address this, we introduce Grounded Policy Learning (GPL), a simple, yet effective reinforcement learning framework that rewards a CUA for actions that match the current screen rather than for actions that are merely plausible for the given task. Specifically, to prevent the agent from earning this reward without reading the screen, GPL first constructs counterfactual state pairs and then trains the agent using the pairs. Each pair keeps the instruction and previous actions the same and contrasts a screenshot and the screen description that the agent writes before acting with a realistic variant. The variant replaces either one sentence of the description with a sentence that describes the previous or next screen, or one interface element in the screenshot with a similar element from another screenshot. We also introduce a new benchmark called CUASense, whose screen sensitivity index measures how much the actions of a CUA change when only the current screenshot is edited. With only 1K AgentNet demonstrations, GPL improves the OSWorld-Verified success rate from 37.6% to 48.0% on Qwen3.5-9B and from 63.6% to 68.3% on UI-Venus-2-9B, while increasing screen sensitivity index from 54.7 to 63.0 on Qwen3.5-9B. 

---
# Unwrite: Deleting Records from Linear Attention Memory without Replay 

**Authors**: Yihao Qiao, Sihao Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04321)  

**Abstract**: Deleting a record read at inference time is important for language model assistants when a user has entered wrong or sensitive information. Softmax attention can drop the keys and values of the record, but linear attention mixes every token into fixed-size recurrent states without per-token entries. We identify two limitations of the existing remedies: (i) replay reprocesses everything read after the record, and (ii) cheaper remedies subtract a difference saved when the record is read and miss the record's effect on later tokens. We propose Unwrite, which addresses both limitations by maintaining the record-free state alongside the model as it reads the text. Specifically, Unwrite runs the model on a copy of its state that skips the record and stores the difference between the two states at low rank. This copy reads every later token in the same forward pass as the model and thus captures the record's effect on these tokens. While needing neither the text nor a checkpoint, a single deletion is one addition that equals replay at full rank on purely recurrent models. Empirically, Unwrite matches replay on answers on three linear attention models and removes more of the record's effect than attention masking on a hybrid model. Since its extra work is done during reading, a deletion takes about 1.4 ms and is up to $739\times$ faster than checkpoint replay on Gated DeltaNet 1.3B. 

---
# Generative Curriculum Learning 

**Authors**: Animesh Jha, Karthik Mohan, Haakon Mongstad, Maximilian Böther, Ties Robroek, Ari S. Morcos, David J. Schwab, Matthew L Leavitt, Pratyush Maini  

**Link**: [PDF](https://arxiv.org/pdf/2612.04319)  

**Abstract**: Curriculum learning, training on data in a defined order rather than at random, has been frustratingly inconsistent for LLM pretraining despite its intuitive appeal, success in reinforcement learning, and ubiquity in human and animal learning environments. We start by implementing representative curriculum methods to confirm the inconsistency. We find, for example, that a method that helps by 6 percentage points (pp) on one corpus hurts by the same amount on another, and only uniform sampling is robust to the choice of corpus. This leads us to identify a shortcoming of existing curriculum methods: they take the corpus as given and impose an order over it. We argue that this puts the cart before the horse. An arbitrary corpus that was never designed to be progressive may not contain the material a model needs at each stage or the signals required to create a curriculum. We sidestep this problem by turning to synthetic data, which allows us to write the curriculum directly into the data. We define this as generative curriculum learning. In generative curriculum learning, we specify a progression of stages first, and then generate the data for each stage. We demonstrate its efficacy first in math, in which we rewrite math problems using a curriculum of grade level difficulty for grades 1 through 7. Training in grade order beats uniform sampling of the same data by 3-6 pp on GSM8K and MATH-500 pass@8 at both 0.6B and 1.7B parameters. We find that this holds across domains, from mathematics to code. Our results suggest that generating data with an explicitly designed progression is a promising, underexplored axis for curriculum research in LLM pretraining. 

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
# What Survives Preregistered Testing in Multi-Agent Handoffs? 

**Authors**: Xiaobo Chen, Genliang Zhu, Ziyuan Wang, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04274)  

**Abstract**: A user tells an AI assistant that a one-week delivery delay is fine, or a packaging change is fine, but not both. An orchestrator splits the request across parallel subagents. Each part passes its own check, yet the merged plan can break the rule: accepted, but wrong. We tested which handoff designs keep such requirements in seven preregistered layers with over 8,000 workflows and nine models, scored exactly with no LLM judge. We varied whether subagents see the full request or a brief, whether they return summaries or structured records, and whether the merger rereads the request. No interface effect held up across task sets. Rereading at merge helped Qwen3-8B on the original tasks (+5.6 points, Holm p = 0.028) but not on fresh tasks (+2.4, p = 0.44). Visibility and handoff-form effects varied across three task sets (I^2 = 86% and 87%). Two early effects came from the instrument: empty summaries and an orchestrator that answered instead of delegating. A replication on five new models, including two GPT-6.1 tiers, added equivalence tests. Every interface contrast (visibility, rereading, handoff form) stayed within +/-10 points for the GPT-6.1 tiers, gpt-oss-20b and Gemma-4-12B. Only GLM-4.7-Flash differed, and only where its outputs hit the length limit. A single agent reading the whole request was the cheapest design for every model, never dominated on quality and cost. With GPT-6.1 it cost under a fifth of any parallel design. Builders should start from a single context and test handoff designs on many task sets. 

---
# StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL 

**Authors**: Qihong Lin, Xinyu Xie, Huabing Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04220)  

**Abstract**: Long chain-of-thought reasoning models suffer from severe overthinking, which inflates latency and causes repeated self-doubt that triggers looping truncations and self-overturns. Existing decoding truncation and early-exit probes fail to reshape the underlying reasoning rhythm, while online length-penalized reinforcement learning (RL) requires costly verifiers and unstable training. We introduce StratEdit, an RL-free, answer-free static weight editing method with zero inference overhead. By extracting length-coupled Fisher directions from easy-stratified rollouts and applying a single calibrated update to under 0.3% of weights, StratEdit reshapes when the model stops thinking. Across dense (Qwen3-8B) and sparse MoE (Qwen3.5-35B-A3B) blind benchmarks, it cuts thinking length by 57%, slashes easy-problem post-answer backtracks from 14-20 to ~4, and spontaneously separates easy from hard reasoning (widening the hardest-to-easiest length ratio from ~3.0x to 4.2x-4.3x). Though extracted solely from math prompts, this edit transfers to logic and non-math tasks -- preserving accuracy on dense 8B while lifting every held-out benchmark on 35B sparse MoE (+10.1 pp on blind MATH) with virtually unchanged general perplexity (+0.05%). 

---
# Sequential Stopping Rules for LLM Reasoning 

**Authors**: Terence D. Agbeyegbe, Toneukarin G. Agbeyegbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.04034)  

**Abstract**: Long-context reasoning in large language models (LLMs) is sequential evidence accumulation: each added sample, token, or step contributes information, and when computation is costly, deciding when to stop is a statistical problem. Existing heuristics (fixed budgets, confidence thresholds, entropy-based early exit) lack formal guarantees. We develop a framework grounded in classical sequential analysis, testing whether accumulated evidence has positive drift, with Type I error controlled at any data-dependent stopping time via Ville's inequality. We study two test supermartingales: a Beta-mixture e-process, with an $O(\sqrt{n \log n})$ boundary, and a Robbins-stitched betting e-process, attaining the law-of-the-iterated-logarithm rate $O(\sqrt{n \log \log n})$. Both give exact finite-sample control; the latter is rate-optimal (not constant-optimal), the lower bound imported from Wald (1945), Farrell (1964), and Lai (1976). We instantiate two settings: self-consistency certification (an i.i.d. $\pm 1$ vote process) and a cross-context content-sensitivity certificate for PaTH attention (a per-input certificate is precluded by within-context dependence and left open). Simulations of the actual constructions confirm validity; the cross-context PaTH certificate controls Type I with power 0.994; and on 60 GSM8K problems the method certifies 59/60, including one incorrect plurality, since self-consistency certifies the mode, not correctness. The finite-sample efficiency gap is small and sign-varying, favoring the simpler Beta-mixture. 

---
# Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions 

**Authors**: Sergio Burdisso, Hasindri Watawana, Diego A. Moreno-Galván, Shashi Kumar, Yanis Labrak, Dairazalia Sánchez-Cortés, Esaú Villatoro-Tello, Petr Motlicek  

**Link**: [PDF](https://arxiv.org/pdf/2612.04027)  

**Abstract**: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state; yes/no questions become two options and ratings one option per level, so a single readout serves every decision type. With the same data and training as the Jev head, on Qwen2-Audio-7B and Qwen3-Omni-30B-A3B, Optio matches it in-domain, and its advantage grows with the number of options: trained on questions with at most 13 options, it keeps 86-90% accuracy on ESC-50 questions with 50 options, 46 of them never seen in training, where the Jev head falls to 22-24%, and still answers 73-81% of questions with 219 options, about 17 times more than in training and far past the Jev head's cap of 64. It also adapts to rating scales of other lengths and leaves the backbone's own text generation intact. Optio-Audio-Jev is, to our knowledge, the first open family of System One models for audio: we document every design choice with ablations and release the code, the models and a server that accepts the Jev request format. 

---
# RLVR Makes Old Answers More Common on MATH-Perturb but Not on New Problems 

**Authors**: Mao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03956)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves the mathematical reasoning of language models, but may not remove all errors equally. This paper studies one error: giving the answer of a well-known original problem (the old answer) after a modification has changed the correct answer. On MATH-Perturb, which has two modified versions of each of 279 hard MATH problems, we compare six public pairs of a base model and an RLVR model trained from it. The RLVR ratio of an answer is the number of times the RLVR model gives the answer divided by the number of times the base model gives it. On MATH-Perturb, the old answer has an RLVR ratio of 1.21 (95% CI 1.07-1.35). The RLVR ratio of the most common other wrong answer is 0.84. The RLVR ratio of the answer to the other modified version, which no model can have seen in pretraining, is 0.98. Our own RLVR training of Qwen2.5-1.5B reproduces the rise of the old answer, also without training problems that resemble MATH-Perturb problems; training with a random reward does not. On 260 newly written problems, the old answer has an RLVR ratio of 0.68, compared with 1.21 on MATH-Perturb. Because the new problems also differ from MATH in source and style, the cause of this difference is not identified. Tests of RLVR on modified problems should therefore compare the old answer with other wrong answers and include newly written problems. We release the 260 problems and the programs that compute their answers. 

---
# Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning 

**Authors**: Tu-Phuong Mai, Phuong-Anh Chu, Minh-Ha H. Le, Duc-Luong Tran, Duy-Cat Can, Oliver Y. Chén, Hoang-Quynh Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.03745)  

**Abstract**: Individuals with depression may post social media content that reveals hints of their depressive states, offering opportunities for early detection and timely intervention. However, this faces several challenges. First, most social media posts are unlabeled or sparsely annotated, limiting supervised learning. Second, posts contain a complex temporal and conversational dynamics, making it difficult to capture transitions in depressive states. To address these issues, we propose CARE, a longitudinal Conversational Analysis with Relational and Evidence-guided graph learning for context-aware early depression risk detection. CARE models interactions between posts and responses as Conversational Graphs, employing localized attention to incorporate surrounding messages for context-aware understanding of a user's post. Context-enriched post embeddings are organized chronologically to form user-level temporal inter-graph connections, modeling the evolution of mental states across dialogues. These sequential representations are processed by a time-aware LSTM with adaptive forgetting, an enhanced variant of t-LSTM that dynamically adjusts memory states based on posting intervals. To handle sparse depressive annotations, CARE incorporates an evidence-guided semantic encoder enriching post representations with the Beck Depression Inventory-II (BDI-II) questionnaire and emotional features, then utilizes contextual graph pre-training to extract socially grounded depression signals. We evaluate CARE on Reddit posts from the CLEF eRisk 2025 and Moment of Change datasets. Results suggest that CARE achieves earlier and more reliable identification of at-risk users compared to state-of-the-art baselines. Beyond depression prediction, CARE unveils how unobserved mental states may underpin social media conversations, useful for studying social dynamics in mental health. 

---
# An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs 

**Authors**: Kizzy Terra, Diogo Cortiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.03698)  

**Abstract**: When a large language model (LLM) with web search answers a question, it usually does not search for what the user wrote: it decides whether to search, writes its own queries (derived queries), and synthesizes an answer from the sources it selects, a process known as query fan-out. We propose an approach for the external audit of query fan-out through providers' public APIs, organized around seven principles: literalness, observability as data, noise floor, self-comparison, calibration, pre-commitment, and traceability. We apply it to GPT-5.6 Luna, Claude Sonnet 5.5, Gemini 3.6 Flash, and DeepSeek V4 Flash in a paired design: 12 topics from Google's 2025 Year in Search for Brazil, prompts in Brazilian Portuguese and English, simulated user origin in Brazil and the United States, and five identical executions per combination (960 API calls). Only 9% of 2,015 derived queries match the literal query, and none do in OpenAI's system; only 13% reappear verbatim across identical executions, and the decision to search flips in 18 of 192 combinations. Each system draws on its own repertoire of sources, including the provider's own video platform in Google's case (11% of sources) and Chinese domains, mostly state media, in DeepSeek's (11%). Prompt language shifts queries and sources far more than user origin does. The origin hypothesis, tested by a rule fixed before collection, remained inconclusive because the negative control reacted. The APIs expose between 3 and 9 of 13 dimensions of the process, and no provider exposes or documents how sources are selected. The full application cost US$22.61 and required no agreement with the providers. We document the design for re-application and propose the fields an API would need to return to make query fan-out auditable from the outside. 

---
# Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents 

**Authors**: Trishala Jayesh Ahalpara, Jesica Bauer  

**Link**: [PDF](https://arxiv.org/pdf/2612.03696)  

**Abstract**: Enterprise agent benchmarks test whether a model can execute the work by opening an incident, routing it, closing it, but delegating judgment raises a harder question: can a model read the state of an operation and decide what to do, the way the person in a specific seat would? We show this question has no role-neutral answer. The same incident and audit data, read by an Incident Manager, Operations Manager, or Process Owner, yields different correct answers, because the three roles differ in objective, unit of analysis, and authority to act. We present a role-conditioned benchmark on an enterprise environment where every task is solvable by a scripted oracle through the agent's own tools. Ground truth is never stored: each answer is recomputed by an executable function against a frozen, fingerprint-verified copy of the instance, so the benchmark is designed to port to other instances without re-annotation, and a typed answer contract makes wrong-role answers mechanically detectable. Across eight models on 28 gate-admitted task instances, no model is best across roles: of twelve scenario-role tasks, gpt-5.1 and Claude Sonnet 4.6 each solve five, but only three are the same, so a pooled score ranks them equal despite different strengths. Models also answer in another role's frame and default to different perspectives when no role is stated. These findings highlight the need for modern operational benchmarks to evaluate agents across multiple roles, as the correct answer in enterprise service operations depends on who is asking. 

---
# MedInstructBench: Vision-Audio-Language Benchmark Towards Procedural Step Segmentation and Captioning in Medical Instructional Videos 

**Authors**: Zihao Chen, Frédéric Li, Falco Lentzsch, Miho Ohsaki, Marcin Grzegorzek, Kimiaki Shirahama  

**Link**: [PDF](https://arxiv.org/pdf/2612.03656)  

**Abstract**: Medical instructional videos are one of the main ways to learn health-related procedures. Yet, understanding them requires more than recognizing what is shown: a procedure unfolds as a sequence of steps that may be demonstrated on screen, spoken in narration, or shown as on-screen text, each at a precise moment in time. Existing medical video benchmarks focus on answer localization or vision-only captioning, and lack both a precise, modality-aware definition of a procedural step and training data at scale. To bridge this gap, we present MedInstructBench, a vision-audio-language benchmark for dense procedural video captioning. We define an explicit omni-modal step protocol, covering atomic instructions, a step's onset at its first appearance in any modality, and strict temporal continuity. Under this protocol, we build a test set of 1,974 question-clip pairs from 737 videos through a human-anchored pipeline, in which up to three human annotations per clip are fused with automatic boundary signals by an LLM, checked by an LLM judge and verified by human annotators. We further build a training corpus of 10.4K question-clip pairs, named MedInstruct10K. To provide a robust evaluation for our benchmark, we define a comprehensive framework with evaluation metrics measuring temporal grounding, annotation granularity and captioning quality of the models. We evaluate baseline models based on the Qwen2.5-Omni family, leveraging our corpus for supervised fine-tuning followed by GRPO with temporal, semantic, and granularity rewards. Comparative experiments show the importance of a holistic evaluation of the models' generated outputs, and that state-of-the-art open-source omni LLMs are outperformed by our fine-tuned ones. 

---
# Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation 

**Authors**: Kaihua Tang, Ziqing Xia, Ruijie Rao, Jinggang Zhuo, Xindong Ding, Ling Fan, Xian-Sheng Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.03587)  

**Abstract**: Large Language Models (LLMs) often generate homogeneous outputs for open-ended tasks, limiting their ability to support idea exploration. In this paper, we observe that simply increasing model scale fails to improve the diversity of LLM outputs, suggesting that creativity represents a distinct capability dimension beyond the traditional LLM scaling laws. Existing approaches either introduce unstructured randomness at the token level through high temperature or rely on discrete textual concept prompts sampled from the model itself, which fail to explore novel behaviors beyond the model's dominant generation modes. Therefore, we introduce Exploratory Decoding, a framework that improves diverse generation by exploring a continuous behavioral concept space rather than discrete prompt space. Our key idea is to distill the model's concept-conditioned behaviors into soft-prompt prototypes and synthesize novel behavioral directions through the corresponding vector space extrapolation. For proprietary models without access to soft prompts, we further introduce an in-context variant that transfers explored soft prompts through textual surrogates. To evaluate diverse open-ended generation in realistic scenarios, we construct three multilingual benchmarks covering product design, persona-based response generation, and advertising creation, together with a set of validity-aware evaluation protocols. Experiments across open-source and proprietary LLMs demonstrate that Exploratory Decoding consistently improves output diversity and utility, highlighting behavioral space exploration as a complementary paradigm to parameter scaling for open-ended intelligence. 

---
# Beyond Recognition Accuracy: Efficient CPU Streaming ASR for Dysarthric Speech 

**Authors**: Sanjid Hasan, Zaina Rahman, Suhita Islam Aurthi, Md Rashaduzzaman Rakib, Sadia Jahan Turabe, Md. Wasif Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.03556)  

**Abstract**: Real-time dysarthric speech recognition is difficult because articulation varies widely across speakers while streaming systems must run under strict CPU latency limits. We present our Track 2 (Streaming ASR) system for the Speech Accessibility Project Challenge 2 (SAPC2). We fine-tuned a 66.1M-parameter causal Zipformer transducer on the SAPC2 training set, supplemented with TORGO recordings and 41,850 synthetic utterances from Qwen and Kokoro TTS. Training used randomized causal chunk sizes, SpecAugment, and acoustic perturbations. We also expanded the vocabulary from 500 to 510 tokens to emit digits directly while keeping the original token IDs intact. For CPU deployment, we exported the model to mixed-precision INT8 ONNX and streamed 100-ms audio chunks through sherpa-onnx. On the official Test1 leaderboard, our greedy model reached 22.18% CER and 31.73% WER, beating the 34.59% CER baseline, with a 1.38 s median stable first-token latency and 117 ms last-token delay. On a 100-recording local subset, 4-path beam search further lowered WER to 19.47% (12.59% CER). Perceptual annotations of 437 samples show that recognition errors track perceived speech clarity (19.30% WER on clear vs. 57.28% on unclear speech) at least as strongly as medical etiology. Finally, we introduce Cadrate ASR, a 2.70M-parameter dual-rate CNN-GRU prototype that cuts CPU compute time below Zipformer, highlighting the trade-off between raw inference speed and recognition accuracy. 

---
# Guided Speaker Embedding Based Multiparty VAP 

**Authors**: Hien Ohnaka, Koichiro Yoshino  

**Link**: [PDF](https://arxiv.org/pdf/2612.03513)  

**Abstract**: Turn-taking prediction in multi-party conversations is important for spoken dialogue systems operating in the wild. A previous method, Multimodal Multiparty Voice Activity Projection (MuVAP), can predict turn-taking events for conversations with any number of speakers using single-channel mixture speech and face embeddings. However, because it relies only on face embeddings to identify speakers, its performance drops sharply when faces become invisible due to occlusion or movement outside the camera frame. We propose Guided Speaker Embedding-based MuVAP (gMuVAP), which uses each speaker's profile extracted from the mixture as an additional identifier alongside face embeddings. The proposed method iteratively updates these speaker profiles using its own predicted voice activity for each speaker as a guide. Furthermore, we introduce identifier dropout, which randomly drops face embeddings and speaker profiles during training to improve robustness when one of the identifiers is missing. Experiments show that gMuVAP maintains performance comparable to MuVAP when faces are visible, while achieving higher accuracy when visual information is missing. Our source code is available at this https URL. 

---
# Nuqta OCR: Open Vision-Language Models for Arabic Document OCR with Faithful Diacritics (Tashkeel) 

**Authors**: Salah AlHaismawi, Mohamed Saleh Tulib, Ahmed ElSayed Mohamed Ibrahim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03484)  

**Abstract**: We present Nuqta OCR, two open-weights vision-language models for Arabic document OCR, at 0.89B and 4.75B parameters. Both read books, scans, photos, tables, IDs and passports into plain text or Markdown with HTML tables, and both copy the diacritics (tashkeel) printed on the page and rarely add any: 0.08 and 0.16 invented marks per 100 letters on held-out pages. On KITAB-Bench the 4.75B model reaches a macro character error rate of 0.111, against 0.13 for the best published system, and the 0.89B model is level with that system at 0.132. On Misraj-DocOCR the 4.75B model reaches MARS 81.0 against 77.8 for the best published system; the 0.89B model scores 76.3 and runs fully offline on a phone. Five steps have a measured effect: label audits with annealing on clean data, counterfactual twins (the same text rendered with different or no marks), loop-targeted reinforcement learning that branches rollouts where a greedy reading starts to repeat, a page rule that enlarges small pages to the training resolution, and two inserted full-attention layers. A mark survival ledger and a dot-survival check showed no measurable effect in short controlled runs. Against public references that keep the printed marks, on Misraj-DocOCR and KITAB-Bench's SynthesizeAR lines, diacritic F1 is 0.88 to 0.93, against 0.72 to 0.78 for two other open systems. Weights, library, scorer and predictions are public. 

---
# Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior 

**Authors**: Alexander Brady, Tim Eilers, Junling Wang, Mubashara Akhtar  

**Link**: [PDF](https://arxiv.org/pdf/2612.03353)  

**Abstract**: Attention maps are widely used as indicators of visual grounding in vision-language models (VLMs), but it remains unclear whether better-localized attention corresponds to better use of visual evidence. We ask whether improving attention localization itself improves visual grounding, using a controlled post-training intervention on LLaVA-1.5-7B: an auxiliary objective that supervises text-to-image attention with dense grounding annotations, while the rest of training is held fixed. The objective increases chance-normalized attention mass on referenced objects by up to $12\times$ over the base model, with similarly large gains in complementary localization metrics, whereas a matched fine-tuning-only control remains near the base model. However, across a wide set of grounding-sensitive benchmarks, the aligned models show no consistent performance improvement over this control. Similarly, steering attention toward wrong regions moves it off the referenced objects but leaves performance unchanged. Together with mechanistic analyses of where the supervision is absorbed, our results show that attention localization can be substantially improved without any gain in grounded behavior. Thus, better-localized attention maps are not sufficient evidence of greater grounding competence. 

---
# ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents 

**Authors**: Conghao Xiong, Chaofan Tao, Jierun Chen, Yuxin Jiang, Ruoyu Wang, Sidi Yang, Xiao-Hui Li, Lifeng Shang, Hao Chen, Joseph J. Y. Sung, Haoli Bai, Irwin King  

**Link**: [PDF](https://arxiv.org/pdf/2612.03336)  

**Abstract**: Coding agents are moving from issue-level fixes to long-horizon development, but training environments with real-project complexity, clear goals, runnable workspaces, and reliable evaluation remain scarce. We introduce ProgramGen, a scalable and efficient pipeline that turns real repositories into such environments, where coding agents learn forward and reverse engineering. In forward mode, the agent implements a repository from a specification, and the repository tests grade the result. In reverse mode, the agent reimplements a reference program without seeing the source code, and tests generated by the proposed pipeline grade the result. ProgramGen constructs both modes in three steps: building the repository, generating the task, and validating the result. To keep the cost low, ProgramGen regenerates only the parts of a task that fail validation and uses rule-based programs to install dependencies, extract interfaces, and run the checks. Empirically, we show that with merely 2,585 trajectories, the mean pass rates of Qwen3.8-27B can be effectively boosted, i.e., $39.3\% \rightarrow 46.6\%$ on NL2Repo and $48.0\% \rightarrow 61.0\%$ on ProgramBench, respectively. The model also exhibits good generalization on SWE-related benchmarks, e.g., $41.6\% \rightarrow 60.2\%$ on DeepSWE, $60.7\% \rightarrow 70.8\%$ on Terminal-Bench 2.1, and $76.5\% \rightarrow 84.3\%$ on SWE-bench Pro V2 Hard. We open source the tasks, trajectories, model, and code for community research. 

---
# Beyond Decodability: Visual-JEV for Auditing Frozen Multimodal Decisions 

**Authors**: Zhijie Zhu, Youshan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03252)  

**Abstract**: Visual-JEV is a framework for transferring external visual representations into frozen decision models and auditing the resulting judgments. A trainable interface maps encoder features into the image slots of an Open-JEV receiver while preserving its backbone, LoRA, and candidate-scoring head. This design accommodates different visual encoders and produces candidate decisions without autoregressive answer decoding. To evaluate transferability, we combine complete-split benchmarks with fixed-weight spatial interventions, validation-controlled probes, and label-changing image pairs. Comparative experiments on multiple visual question-answering benchmarks demonstrate an average relative accuracy improvement of 40.31% across four encoders over their original models' outputs. On the full matched timing benchmark, Visual-JEV achieves an 11.61X speedup in mean end-to-end latency over explicit rationale generation. Controlled experiments further show that preserving spatial correspondence improves visual transfer, while successful decisions also depend on how the frozen receiver uses the transferred evidence. Our study provides an experimental basis for diagnosing transfer failures and evaluating visual interfaces for frozen decision models. Source code is available at this https URL 

---
# Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them 

**Authors**: Shuyang Hou, Xuan Qi, Ting Ye, Simon Shaolei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.03224)  

**Abstract**: Multimodal LLM judges score model outputs and supply training rewards, yet they often reward fluent responses that contradict the image. Is such a judge blind to the contradiction, or does it see it and rule against it anyway? We answer in three steps. Measure: CrossExam, 5,713 quadruples, crosses two paired images with two responses, each true of exactly one image, so that a correct verdict must follow the image and a judge's scores split into visual evidence and a preference for one response; eleven open judges and four closed judges behind APIs each misjudge 37-84% of the quadruples, and in most of these the evidence has the right sign but a preference matches or outweighs it. Explain: in every open judge a linear read-out of the hidden state ranks the quadruples correctly more often than the judge's own verdict, by 6 to 41 points, and activation patching traces the image to the verdict: the claim tokens read it at mid-depth, ten attention heads carry it on, and late MLPs write it into the score together with the response preference that outweighs it. Repair: under one pointwise protocol, making the judge look harder, amplifying this route and reinforcement-learning debiasing do not repair it; re-reading its own state does. Fused with the score, a read-out fitted on the benchmark's counterfactual labels improves all six judges tested by 5.5 to 29.1 points (4.3 to 27.1 when ties are not counted as errors) and transfers to natural errors, and the same signal supports abstention with a risk guarantee in distribution. 

---
# DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring 

**Authors**: Hyunjun Jeon, Dongha Lim, Kunwoong Kim, Daewon Choi, Jinwoo Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03206)  

**Abstract**: The overconfidence of Large Language Model (LLM) agents poses a critical challenge to their reliable deployment for complex, high-stakes tasks. Current confidence estimation methods predominantly treat agent execution as a flat, time-ordered sequence. This oversimplification fundamentally fails to capture the complex logical dependencies, branching paths, error propagation, and tool interactions inherent in agentic reasoning. To address this, we introduce DAG of Grounds (DoG), a novel method for agent confidence estimation via post-hoc trajectory restructuring. By transforming linear trajectories into Directed Acyclic Graphs (DAGs), DoG explicitly maps the grounding of an agent's final answer to its intermediate reasoning steps and tool outputs. We evaluate DoG on three benchmarks (GAIA, GPQA, and HLE), which involve long-horizon reasoning and iterative tool use. DoG outperforms existing calibration methods designed for general LLM outputs, performs comparably to or better than methods specifically designed for agent trajectories, and remains well calibrated across different LLM backbones and tool settings when its calibrator is fit on each. Without refitting, its ranking of trajectories also transfers across benchmarks, backbones, and tool settings. Furthermore, we release an interactive diagnostic tool that offers interpretability for analyzing opaque failure modes. Together, these contributions establish a structured, graph-based paradigm for confidence estimation that "sniffs out" overconfidence in autonomous systems. 

---
# Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To 

**Authors**: Zijian Zhang, Varinia Bernales, Alán Aspuru-Guzik  

**Link**: [PDF](https://arxiv.org/pdf/2612.03170)  

**Abstract**: Everett's many-worlds interpretation describes observers with definite measurement records within a globally coherent quantum state. Wigner's friend asks what it would take for an outside observer to reveal interference between such branches. We make the question concrete by taking the friend to be a language model, which reasons about her measurement, and by representing her inference as a reversible quantum computation. For the 7- and 27-billion-parameter Qwen models, the implementations we study leave different records on trillions of auxiliary qubits in the two outcome branches. Recovering interference requires coherent control of these qubits. If each unprotected qubit relaxes independently, the interference visibility falls exponentially with the number of qubits whose records differ. Holding the 27B model's record unchanged for one hour while keeping 90% of the ideal visibility would require a qubit relaxation time of about 26 billion years, about twice the age of the Universe. Such a language model is an example of an agent that reasons about its measurement and meets a collapse-like measurement event in a coherent world, and the counts make that event quantitative, setting how fast the recoverable interference decays and how long the records must be held coherent. 

---
# Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories 

**Authors**: Qin Wang, Afsoun Owji, Hang Yin, Guangyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02919)  

**Abstract**: Trajectories collected from deployed coding agents record many actions but little of the reasoning behind them. In a dataset of 20,000 sessions and 775K assistant turns, we observe only 17.6 non-empty reasoning blocks per 100 turns, i.e., more than 82% of assistant turns carry no reasoning supervision. In this paper, we study whether the missing reasoning can be synthesized from the recorded actions. Specifically, we propose an action-grounded synthesis method in which a writer model is shown the context and the kind of the next action (e.g., reading a file) but not its arguments, and several candidate rationales are generated for each position. The candidate under which a frozen student model assigns the highest log-probability to the true action is retained, where candidates are compared only within the same position. Moreover, we show that filtering rationales with a fixed threshold on this score strongly favors hindsight: 49.6% of the rationales written with the action visible pass the threshold, compared with 1.6% of those written without it. In matched-budget training of a 7B student, keeping the native reasoning lowers held-out real-thinking perplexity by 18.4%, and adding synthesized reasoning at empty positions improves held-out action log-probability by 3.9% on average across seed pairs, which exceeds the seed variation. It is worth noting that both metrics are proxies: no downstream benchmark was run, and the selection step was not tested in isolation. Finally, we release Trajector-SWE-20K, a public dataset of 20,000 consented sessions that have been redacted, credential-screened, decontaminated, and deduplicated. 

---
# Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context 

**Authors**: Roya Pakzad, Daniel Nissani, Lauren Mushro, Claudia Flores-Saviaga, Tanas Kazlas  

**Link**: [PDF](https://arxiv.org/pdf/2612.02844)  

**Abstract**: LLMs are regularly evaluated on static benchmarks or within evaluation harnesses that give them agentic capabilities. However, these evaluation methodologies try to be as context agnostic as possible. Due to this, the results of those benchmarks do not necessarily transfer over to production contexts. Nuances, specific failure modes, and multilingual usage are lost in those evaluations. We evaluate prompt-based guardrails in humanitarian, financial, and social engineering contexts, finding that guardrails prompted with bespoke policies outperform those prompted with generic safety policies on each context. Moreover, our evaluation uncovers that adding agentic capabilities to guardrails grants better alignment with expert annotators and increases performance parity across the assessed languages, although the evidence behind non-English judgments came mostly from English sources. 

---
# Identifiability of LLaMA-style decoders 

**Authors**: Pranav Venkata Konda  

**Link**: [PDF](https://arxiv.org/pdf/2612.02679)  

**Abstract**: We prove that a LLaMA-style decoder, with pre-norm RMSNorm, skip connections, rotary positions, grouped-query attention, a causal mask, SwiGLU feed-forward layers and a tied or untied unembedding, is determined by the function it computes on soft tokens, up to an explicit gauge group, for all parameters outside a proper algebraic subset. The group consists of one orthogonal change of frame of the residual stream, a torus and a general linear group for each key-value group, a scaling for each neuron, and permutations. For Mistral-7B its orbits have dimension $1.3\cdot10^{7}$, which is 0.18% of the parameters. For $\varepsilon>0$ and contexts longer than three times the head dimension, the function also determines each of the 2D sublayers at non-generic parameters and against wider networks, whenever every block has a head whose attention pattern occurs in no other block. A tied unembedding fixes the frame of the residual stream up to signed permutations. The method treats exponentials of attention scores and gate pre-activations as coordinates on a torus, shows that the partition function of a head that sees three positions is prime, and isolates heads and neurons by residues of an expansion at large input norm. We then test what exact equality leaves open in practice. In six released checkpoints of up to $7.2\cdot10^{9}$ parameters, the assumptions of the long-context corollary hold, and random gauge transformations move the weights by more than their norm while changing the logits by at most $5\cdot10^{-13}$. On small decoders, all 580 students that converge to their teacher lie on its orbit, or agree with it sublayer by sublayer when they are wider. At the trained weights of small decoders the differential of the parameter map has rank equal to the number of parameters minus the dimension of the group, on soft tokens and on sequences of hard tokens in which every token occurs. 

---
# Auditing VideoQA Benchmarks 

**Authors**: Hao-Tang Tsui, Zhiqiu Lin, Isaac Li, Jean de Dieu Nyandwi, Siyuan Cen, Abrar Anwar, Rodolfo Corona, Kewen Wu, Chancharik Mitra, Deva Ramanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02628)  

**Abstract**: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchmarks. Each sample receives two independent annotations, followed by reviewer adjudication and a final review. We find that 20% to over 50% of benchmark samples fail at least one check. We re-evaluate leading VLMs on the clean subsets and find that the leaderboard rankings can change. We further post-train a VLM (VidCheck) on our audited annotations, raising automatic detection of problematic samples from chance to 0.77-0.91 AUROC across checks. We release our annotations, clean evaluation subsets, audit protocol, trained model, and open-source annotation platform to enable future VideoQA benchmark audits. 

---
# Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation 

**Authors**: Santiago Rivadeneira Quintero, Denys Pushkin, Emmanuel Abbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.02543)  

**Abstract**: Answer-only accuracy is the default protocol for LLM math evaluation, but on olympiad problems it measures the wrong construct: a model can produce the correct final answer without any valid derivation, so answer-match scores reasoning it never performed. We make this measurement failure explicit through the per-problem verification gap (answer-only accuracy minus graded solution correctness) and introduce a simple, low-cost multi-stage filtering pipeline that, applied to any candidate pool of olympiad-style problems, removes problems susceptible to answer-only guessing and retains only those for which it is hard to guess the answer without completing the full proof. Applying our pipeline to 4,000 NuminaMath-1.5 olympiad problems across two disjoint runs (1,000 and 3,000 candidates), we create Numina-HARD-guess, a benchmark of N=881 problems. We adopt the relative verification gap as the headline metric: the per-problem answer-only accuracy minus solution-correctness accuracy (the mean of three judges >6.5/7 and the answer being correct), normalized by answer-only accuracy and averaged per model. On 8 held-out comparable-tier models, the relative gap on Numina-HARD-guess is 21.4% (bootstrap 95% CI [18.2%, 24.6%]), roughly half the 41.74% AIME 1983-2024 baseline; the two independent runs yield 20.8% and 21.0%, with all 8 models well below the AIME baseline. The triple-judge consensus aggregator is validated against N=200 IMO-GradingBench human-graded examples (aggregate Pearson r=0.820, Cohen kappa@5=0.677), with high binary inter-judge agreement at the 6.5 cutoff (Fleiss kappa=0.87). We release Numina-HARD-guess, the per-stage easy-to-guess pools as transparency artifacts, and the full reproducible filtering pipeline, at a total compute cost of roughly $1,100. 

---
# EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents 

**Authors**: Ni Zhang, Kuan Xu, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02477)  

**Abstract**: Large language models (LLMs) have shown promise in designing heuristics for combinatorial optimization, but most existing approaches focus on modifying individual functions within relatively simple solvers, where substantial improvements are easier to achieve. Whether LLM agents can further improve state-of-the-art solvers refined by experts over many years remains an open question. To this end, we formulate solver improvement as an evolutionary search over complete solver implementations. We propose EpicCO, a multi-agent framework in which one lead and two scout islands explore diverse source-code modifications, with migration integrating improvements into the lead solver and paired statistical tests guiding reliable selection. We evaluate EpicCO on eight state-of-the-art solvers covering four classical combinatorial optimization problems (capacitated vehicle routing, job-shop scheduling, two-dimensional bin packing, and weighted vertex coloring) and four problems involving real-world or industrial data (maximum-weight independent set, critical node detection, glass cutting, and last-mile routing). Experimental results demonstrate that EpicCO consistently improves all eight solvers and achieves new state-of-the-art results under comparable or smaller computational budgets. Specifically, it reduces the gap to the best-known solutions from 0.238% to 0.089% in vehicle routing, from 3.80% to 1.51% in weighted vertex coloring, from 0.305% to 0.222% in maximum-weight independent set, and from 41.09% to 12.73% in glass cutting. EpicCO also improves job-shop scheduling and bin packing, achieves solutions that outperform the best published results in critical node detection by 0.86% on average, and attains a last-mile routing score of 0.02389, surpassing the challenge winner and all subsequently published results. 

---
# Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs 

**Authors**: Yugesh Sarikonda  

**Link**: [PDF](https://arxiv.org/pdf/2612.02471)  

**Abstract**: A proof assistant can check a proof correctly while an interface displays the wrong result. We study how language models respond to such reports using 14 pairs of elementary Lean 4 statements and seven model deployments. Each model sees a statement, a candidate proof and a report, then chooses whether to keep, revise or reject the candidate. We measure the first decision separately from the correctness of the final submission. In the original Claude batch, fabricated errors reduced correct keeps of working proofs from 40/42 to 2/41. False statements were rejected in 37/42 responses without reports and 35/41 under fabricated successes; this does not establish equivalence. On true statements with insufficient proofs, fabricated successes reduced correct revisions from 18/26 to 5/26 for Opus and Haiku, whereas Sonnet revised 11/13 with a larger output budget. Initial decisions did not always predict final correctness: in the later Opus and Haiku batch, valid final proofs of general statements fell from 28/28 to 20/28 under fabricated errors, and six responses to closed statements recovered from an initial rejection. Four additional deployments showed differing baseline competence. These results support reporting both decisions and final submissions. They do not isolate checking difficulty or establish reliability in an interactive proof workflow. 

---
# Bipartite Edge Recovery in Formalized Mathematics 

**Authors**: Bockman Cheung, Ryan Divan, Eli Perman, Justin M. Baker, Matthew Sottile, Andrea L. Bertozzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02458)  

**Abstract**: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, a declaration may serve several statements, and many vertices may have no counterpart. We leverage community-developed projects with labeled \LaTeX{} (NL) and Lean (FL) cross-edges to train a model combining gradient-boosted edge scores, a global assignment that may leave a statement unmatched, and deferral of uncertain edges to an LLM. Across six projects, our pipeline improves edge precision and $F_1$ over an LLM-only baseline at less than half of its API cost, and it transfers to improved formalization of research mathematics. 

---
