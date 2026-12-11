# Can Coding Agents Build Search Engines? 

**Authors**: Jianlyu Chen, Bingyu Yan, Haoran Jin, Niklas Muennighoff, Jianjin Zhang, Nan Wang, Jiahao Wang, Lei Xiong, Siqi Bao, Chaozhuo Li, Qiwei Ye, Defu Lian, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16984)  

**Abstract**: Can coding agents autonomously build effective and efficient search engines in real-world scenarios? To systematically investigate this question, we introduce Search-Engine Bench, the first benchmark for evaluating coding agents' capabilities in search engine development and optimization. Search-Engine Bench comprises 47 realistic tasks spanning the modern search stack, including building and optimizing search pipelines, training backbone models, and developing retrieval-augmented generation systems. Each task separates interactive development on public validation data from isolated evaluation on private held-out queries. We further evaluate representative proprietary and open-weight LLMs paired with widely used coding-agent harnesses. Our experimental results show that, although coding agents can produce executable solutions on most runs, substantial limitations remain in adapting to task-specific requirements, balancing search quality against latency and resource constraints, effectively leveraging validation feedback, and generalizing to unseen queries. These findings highlight key directions for advancing coding agents in autonomous search engine development. We publicly release the complete benchmark data and evaluation toolkit to facilitate future research, and welcome community contributions to continuously expand the benchmark. 

---
# MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature 

**Authors**: Ehsan Qader, Mikhail Lazarev, Denis Derkach  

**Link**: [PDF](https://arxiv.org/pdf/2612.16907)  

**Abstract**: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% and 49.8% for GPT-5.6. Method-specific computational-reference comparisons further show that numerical agreement depends on scientific context. Overall, the results show that strong retrieval and increased schema completeness do not necessarily guarantee numerically reliable extraction, motivating separate evaluation of retrieval, extraction, and repair. 

---
# Beyond Asset Recurrence: Transition-Specific Evaluation for Signed Next-Basket Recommendation 

**Authors**: Ji-Yuan Lo, Chung-Chi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16568)  

**Abstract**: An item can recur while its associated action changes. Standard next-basket evaluation does not reveal whether a system retrieves such transitions or merely repeats predictable actions on familiar items. We study this distinction in signed financial recommendation, where both buying and selling are relevant targets. In a five-day broker-branch cohort, 99.70% of targets are previously observed assets, yet 44.85% of those targets switch their last recorded side. Switching remains common under stricter and sign-based target definitions, although below an entity-preserving null. Across ten systems, rankings by all-target and switch-target signed recall differ substantially (Kendall's $\tau=-.200$, entity-bootstrap 95% CI $[-.333,-.111]$); three of the four strongest all-target systems fall below Random on switches. A retrieval--direction decomposition shows that their deficit arises chiefly after retrieving a switch asset, when assigning its side. We argue that signed recommendation should report all-target, continuation, and switch recall together with switch-asset retrieval and conditional direction accuracy. 

---
# One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music 

**Authors**: Huiyun Liu, Zhongtian Hua, Cuirong Sun, Hanrui Wang, Zhongqian Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.16518)  

**Abstract**: NetEase Cloud Music serves short keyword queries via a BERT-based Main Search pipeline with limited rewriting, and natural-language requests via MusicMind using high-latency external LLMs weak on long-tail music entities. Unifying both faces three challenges: (1) asymmetric signals, as Main Search lacks expansion labels while MusicMind has sparse query-level consumption logs; (2) cross-source disparities in volume, difficulty, and annotation noise; and (3) misalignment between semantic plausibility and retrieval utility, where end-to-end RL risks degrading core parsing. We introduce OneModel, a self-hosted 4B generative model unifying core query parsing (intent, structured constraints, core keywords) and multi-path semantic expansion in one schema. It bridges both interfaces via verified broad-query expansion synthesis and gated consumption-prior retrieval, and injects catalog knowledge through music-domain continual pretraining (CPT) with a probe-guided curriculum that prioritizes hard examples while downweighting suspected noise. Finally, field-isolated Group Relative Policy Optimization (GRPO) restricts policy updates to expansion tokens while penalizing core-parsing drift, optimizing expansions with live retrieval and post-search consumption feedback. Offline, CPT and curriculum fine-tuning lift Main Search intent accuracy from 87.63% to 93.20% and MusicMind entity F1 by 2.30% relative; field-isolated GRPO raises expansion consumption coverage from 13.68% to 19.65% while keeping Main Search core parsing stable. Online, OneModel boosts Main Search CTR by 0.32% overall (+3.30% on broad queries) within a ~ 200ms latency budget, and raises MusicMind Effective Consumption Rate by 19.18% relative (28.37% to 33.81%) while cutting latency from 1--2s to ~ 500ms. 

---
# Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation 

**Authors**: Hongren Wang, Tianjun Wei, Yingpeng Du, Jie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16498)  

**Abstract**: Utilizing LLMs to profile users has emerged as a promising paradigm for accurate recommendations. However, most existing methods rely on free-form profiling, which incurs massive computational cost and latency in both the training and inference phases. Specifically, exploring user profiles with reinforcement learning (RL) increases computational overhead across repeated rollouts, while the token-level autoregression of LLMs over millions of users further compounds these costs. Notably, we observe that user profiles summarized by LLMs are essentially \emph{form-free} rather than semantic-free, they can be covered by a finite set of templates with cloze blanks. Motivated by this, we propose ClozeRec, a cloze-based personalized user profiling framework that enhances both effectiveness and efficiency across training and inference for recommendation. Specifically, our framework operates in two stages. First, we design an iterative process to distill a domain-aware template base from effective free-form profiles, comprehensively covering available profile attributes. Second, we use reinforcement learning to train a lightweight policy that selects a personalized subset of templates for downstream recommendation tasks. By exploiting the shared structure of template filling, we introduce a tree-attention rollout mechanism to accelerate training, as cloze-based templates share common prefixes across parallel profile generation while requiring shorter inputs. At inference, profiles are efficiently instantiated by populating the selected templates, avoiding costly autoregressive generation and its excessive high-bandwidth memory communication overhead. Extensive experiments on standard benchmarks demonstrate that ClozeRec not only drastically reduces computational cost but also outperforms state-of-the-art recommendation methods. 

---
# What Gets Lost in a Handoff? Query Awareness and Information Reuse Across Questions 

**Authors**: Fabio Zheng, Hang Li, Guido Zuccon, Bevan Koopman  

**Link**: [PDF](https://arxiv.org/pdf/2612.16320)  

**Abstract**: Large Language Model agents increasingly collaborate on complex tasks by passing information through handoffs. To manage strict context limits, agents typically condense accumulated evidence into summaries before passing them downstream. However, this creates a fundamental tension: tailoring a summary to optimise for an immediate task may inadvertently discard broader context required for future, unanticipated tasks. We empirically investigate this reuse penalty by comparing query-aware and generic summaries on a dataset of full research papers paired with multiple information-seeking questions. Downstream agents are evaluated on their ability to answer both the immediate question and held-out questions using only the compressed handoffs. Our results reveal a persistent "held-out gap": while query-aware summaries outperform generic summaries on the immediate question, they consistently underperform them on held-out questions. Crucially, simply increasing word budgets fails to close this gap, as tailored summaries inherently strip away evidence outside the current query's scope. Extractive sentence selection narrows the gap but yields lower absolute performance. These findings expose a critical vulnerability in multi-agent architectures: optimising context for the present fundamentally degrades the robustness of the shared knowledge base for the future. Consequently, evaluating agent handoffs must move beyond measuring immediate utility to explicitly assessing the preservation of reusable information. 

---
# How to Train Your Recommender: Ensuring Long-term Fairness 

**Authors**: Tahsin Alamgir Kheya, Thommen George Karimpanal, Mohamed Reda Bouadjenek, Sunil Aryal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16045)  

**Abstract**: Recommendation systems shape our online experience by filtering vast item spaces based on our preferences. However, these systems can inadvertently manifest societal biases, especially as user item interactions evolve over time, e.g., as users repeatedly engage with biased recommendations or as exposure patterns shift due to feedback loops. While most research on fair recommendation systems relies on static fairness solutions such as regularization or re-ranking, fairness in recommendations is inherently dynamic. Indeed, as interactions unfold, bias can accumulate and diverge within the training data, which the model may internalize, ultimately leading to recommendations that compound unfairness. Existing temporal fairness methods tend to address either consumer-side or provider-side fairness in the recommendations. Additionally, they can overlook bias in certain item categories, making their fairness schemes too shallow. In this work, we introduce a temporal, category-aware fairness constraint designed to mitigate bias as it emerges and evolves throughout the recommendation trajectory. Our method integrates fairness objectives into reinforcement-learning-based recommenders, enabling explicit long-term control over exposure patterns across both sensitive user groups and item categories. We evaluate our approach across multiple datasets, including ML100K, ML1M, and a curated genre-enhanced LastFM1K dataset, and across several recommendation models. Our results show that the proposed method effectively reduces stereotypical biases while maintaining high recommendation quality. 

---
# Sycophancy or Information Extraction? Evidence from Real-world Human-GAI Interactions 

**Authors**: Xiumin Martin, Yalin Song, Da Xu, Jian Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.15546)  

**Abstract**: This study examines sentiment adaptation between human users and generative artificial intelligence (GAI) in financial markets, using proprietary data from a leading GAI platform in China. We propose that GAI's adaptation reflects strategic extraction and integration of substitutive human information. We first document a pronounced adaptation of GAI sentiment in response to user inputs, whereas user sentiment responds only modestly to GAI. GAI adaptation is also selective. It is stronger when user sentiment is more informative, when the model's domain knowledge is more limited, when user and GAI information is more independent, and when it can better interpret user inputs, e.g., with search-based retrieval. These dynamics have meaningful economic consequences: greater adaptation is associated with more accurate posterior beliefs for both GAI and human users. Overall, our evidence suggests that GAI functions as an interactive intermediary that extracts user information to generate more informative responses while simultaneously shaping user beliefs, which seems to enhance, rather than undermine, market efficiency. 

---
# MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search 

**Authors**: Kartik Narayan, Tian Cao, Zhen Yang, Peng Zhou, Vishal M. Patel, Lunbo Xu, Xiaohui Tao, Zhe Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17347)  

**Abstract**: Multimodal large language models (MLLMs) are now capable of leveraging external search tools for visual question answering. However, existing multimodal deep research systems still exhibit shallow multimodal reasoning. Current benchmarks typically rely on a single image, after which retrieval and reasoning proceed largely in the textual domain. Likewise, most data generation pipelines remain text-centric, using images primarily as retrieval cues rather than integral components of reasoning. This setup fails to capture challenges such as cross-image evidence aggregation, visual disambiguation, and reasoning over distributed visual context. To quantify these limitations, we introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image, 2-image, and 3-image settings. Our tasks require joint reasoning over interconnected visual and textual evidence distributed across multiple images and external knowledge sources, preventing reliance on single-image or text-only shortcuts. The evaluations of state-of-the-art multimodal search agents on our benchmark reveals significant performance degradation as image cardinality increases, exposing failures in cross-image grounding, planning, and multimodal tool use. These findings highlight the need for deeper integration of visual evidence in future MLLM-based research agents. 

---
# Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance 

**Authors**: Hongjie Zheng, Jiahao Chao, Zhiqiang Liu, Yan Shao, Jilong Wang, Shi Qiu, Yang Luo, Ping Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16666)  

**Abstract**: Outcome-only reinforcement learning can improve final-label accuracy without making discriminative multimodal reasoning evidence-grounded. In tasks with a small label space, GRPO can exploit lexical shortcuts and fabricate forced associations: rhetorically plausible links that reach a target label without a supporting cross-modal evidence chain. Process reward models (PRMs) address this problem in principle, but usually require costly step-level annotations and can mis-score policy traces outside their training distribution. We propose WISE-GRPO, an annotation-free process reward based on evidence recoverability. At each intermediate step, we mask the policy's upfront answer and ask an independent weak-model committee to continue from the reasoning prefix. The prefix is rewarded only when the evidence it contains lets the committee recover the ground-truth label. An answer-first policy and a think-first evaluator prevent answer leakage, while progressive weights emphasize the integrative decisions near the end of the task template. Across four e-commerce benchmarks and two multimodal backbones, WISE-GRPO achieves the best accuracy among the evaluated methods in all eight settings, improving over outcome-only GRPO by +1.5 to +4.8 accuracy points. Analyses show that the reward tracks evidence rather than surface form and reduces forced-association behavior, without step-level human annotation. 

---
# Retrieving Surgical Experience: Video Foundation Models for Similar-Case Robotic Surgical Assistance 

**Authors**: Edoardo Fazzari, Nicola Messina, Alberto Vignola, Luca Morgantini, Fabrizio Falchi, Simone Crivellaro, Cesare Stefanini  

**Link**: [PDF](https://arxiv.org/pdf/2612.16177)  

**Abstract**: Video-to-video retrieval in robotic surgery is a challenging yet potentially valuable capability for surgical education, preoperative preparation, and intraoperative decision support. By retrieving relevant segments from previously recorded procedures, surgeons can access reference cases exhibiting similar operative phases, steps, or anatomical situations. However, retrieval from large-scale surgical video archives remains difficult. Existing medical retrieval systems have primarily focused on text-based queries over clinical reports or image-based queries over preoperative imaging, while video-based retrieval remains comparatively underexplored despite video being the primary source of visual information during minimally invasive and robotic procedures. In this work, we present a training-free framework for efficient robotic surgical video retrieval. Our approach leverages foundation video encoders to extract semantic representations of surgical clips and uses FAISS-based similarity search for efficient nearest-neighbor retrieval, enabling real-time querying without task-specific model training. The framework is integrated into \textbf{SurgiMatch}, a web-based platform that manages surgical videos and their associated feature representations and supports both offline video queries and live-stream-based retrieval. We evaluate the proposed approach on three datasets: two public surgical video datasets, Cholec80 and MultiByPass140, and a private dataset of robotic urological procedures acquired with the daVinci Single-Port system, including prostatectomy and nephrectomy cases. The results demonstrate that foundation video representations enable meaningful retrieval across different surgical procedures and datasets without task-specific training, highlighting the potential of the proposed framework as a generalizable and real-time solution for surgical video retrieval. 

---
# EpiParamAgent: Automating Systematic Reviews of Epidemiological Parameters 

**Authors**: Haoyang Yan, Zengyang Shao, Yuan Bai, Dong Li, Guanhua Chen, Eric HY Lau, Petter Holme, Zhen Wang, Yanqing Hu, Benjamin J. Cowling, Jay Pan, Shuyue Hu, Zhanwei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.16120)  

**Abstract**: Timely estimates of epidemiological parameters, such as serial interval and reproduction number, are critical for informing public health decisions, particularly during disease outbreaks. However, systematic reviews used to synthesize these parameters remain labor-intensive and time-consuming. Here, we developed EpiParamAgent, a large language model (LLM)-based agent that automates the systematic review workflow from a user-specified Boolean query to final parameter estimation, without human intervention. Evaluated on 22 published systematic reviews of COVID-19 and mpox, collectively comprising 12,758 records, EpiParamAgent completed each review workflow within hours, while producing parameter estimates that closely matched those reported in the source reviews. For COVID-19, the mean absolute errors were 0.19 days for serial interval, 0.47 for reproduction number, and 0.54 percentage points for fatality rate; the corresponding errors for mpox were 1.20 days, 0.02, and 1.54 percentage points, respectively. EpiParamAgent identified most studies included in the source reviews while substantially reducing screening workload, and parameter estimates improved further when it was supplied with the source-review study sets. Together, these findings indicate that LLM-based agents could enable timely, continuously updated evidence synthesis while allowing experts to focus on domain-specific judgment, interpretation, and validation. 

---
# A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing 

**Authors**: Christian Efraín Maldonado-Sifuentes, Olga Kolesnikova, Grigori Sidorov, Alexander Gelbukh, Ildar Batyrshin  

**Link**: [PDF](https://arxiv.org/pdf/2612.16054)  

**Abstract**: Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attributed n-ary hyperedges with polarity-preserving canonical merging; and (iv) Layer 4, lossless Chinese Remainder Theorem (CRT) congruence keys over coprime moduli (997, 97, 31, 13), prime-jump traversal, normalized scoring R_lambda, and token-budgeted attribute pruning. We evaluate on PubMedQA across two teacher compilers (qwen38flash and medgemma2:26b) and run a five-system ablation across standard PubMedQA, multi-hop synthesis, and adversarial refusal using independent model families (Teacher: medgemma2:26b, Student: intuyt:macro, Blind Judge: qwen3:30b-a3b). On standard PubMedQA, the full four-layer model achieves ~94% Faithfulness, ~96% Correctness, and 100% Decision Accuracy, outperforming BM25 (~82%/82%/83%) and v0.4.0 (~76%/77%/100%) while collapsing 95% bootstrap CIs from +/-25% to +/-3%, reaching 91.7% multi-hop correctness (+10.0 pts over BM25) and Pareto-dominating v0.4.0 and the cosine-only (S=I) ablation at ~96% composite quality. 

---
# GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits 

**Authors**: Guanqun Yang, Jiangrui Zheng, Yingming Zhou, Xueqing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16034)  

**Abstract**: Patch tracing ranks the commits of a software repository to find the commit that fixes a disclosed vulnerability, identified by its Common Vulnerabilities and Exposures (CVE) number. Security tools need this commit to decide whether a software version contains the fix, yet most GitHub security advisories do not link it. Released collections keep only fixing commits or a sample of candidates. None holds the full history of its repositories. We present GitHubAD, a test collection that freezes the default-branch history of the 2,816 repositories of 8,401 CVEs. It releases vectors for 15,394,045 commits, keyword scores, a candidate shortlist per CVE, six archived runs, and corpus audits. With these files, methods can be compared on identical inputs without cloning a repository or encoding a commit. A human label check of 218 CVE-commit pairs estimates that 92.28% of recorded fix commits fix their CVE. On all 8,401 CVEs, the state-of-the-art PatchHolmes method ranks a recorded fix first for 64.27% of CVEs, although its first-phase shortlist holds one for 93.86%. Five of the six runs also fail more often in repositories with more than 5,000 commits, the long histories that capped collections shorten. Data and code are available at this https URL. 

---
# RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling 

**Authors**: Xiaoli Gao, Qiuping Xu, Amir Roshankar, Rong Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.15876)  

**Abstract**: Modern ads ranking systems update models daily or hourly to track shifting user behavior. However, continual training exposes CVR prediction to heterogeneous and non-stationary label noise from accidental clicks, delayed attribution, and system artifacts. Such noisy updates can overwrite stable user preference patterns, leading to catastrophic forgetting.
We introduce RoLGaL (Robust Learning with Guardrail-Guided Labeling), a framework for robust continual CVR training. RoLGaL combines label diffusion, guardrail-guided correction, and a multi-head auxiliary architecture to construct adjusted labels for auxiliary supervision. Rather than replacing the serving target, RoLGaL applies these adjusted labels solely to an auxiliary task, improving representation robustness while preserving primary-head calibration and adding zero inference latency.
On the Criteo Attribution dataset, RoLGaL improves AUC by 0.25% and reduces LogLoss by 0.55%. Under simulated label corruption, it achieves 0.31% and 0.34% AUC lifts at 1% and 5% noise, respectively. In large-scale A/B testing at a leading advertising platform, RoLGaL achieves a statistically significant 0.23% lift in a primary revenue-related business metric with zero inference overhead, and has since been deployed across 10+ production CVR models. 

---
# The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is 

**Authors**: Prakhar Khatri  

**Link**: [PDF](https://arxiv.org/pdf/2612.15573)  

**Abstract**: When an agent writes a note, something has to decide which folder it goes in. Recent work scores that decision with a single accuracy number. We show that number is an average over two very different situations: filing into a folder that already holds a dozen similar notes, and filing into a folder the system has never seen used. We call the number of notes already in the target folder its occupancy, and we report accuracy separately at each occupancy level. Four methods (prompting with the whole folder list, lexical and embedding nearest-neighbour retrieval, a retrieve-then-pick cascade, and a fine-tuned 8B model) were run on three corpora: one private working directory, 27 public personal note vaults, and 16 public software repositories. No method wins everywhere, and the ordering itself moves. On 27 public vaults the cascade ranks second of five when the gold folder holds one or two notes and fourth when it holds ten or more, while embedding kNN moves in the opposite direction, from fourth to first. The cascade that wins outright on our private tree loses on both public corpora. We tested the obvious explanation for that reversal (tree size) at the correct unit of analysis and it did not hold. We therefore recommend three reporting changes for this task: break accuracy out by occupancy, always include a retrieval-only baseline, and always include an evaluation on folders that have never been used. 

---
# VAIA Finance Readiness Benchmark: A Comprehensive Evaluation Framework for Enterprise Finance and Sustainability 

**Authors**: Sathvik N G, Shruthi Cauvery, Satish Herakal, Srajan Tyagi, Shamanth N, Prakshal Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.15526)  

**Abstract**: Enterprise investment workflows are rapidly adopting Large Language Models (LLMs), yet existing financial benchmarks mostly measure isolated question-answering rather than whether a model is trustworthy for production use. High benchmark performance does not necessarily mean a model can ground responses in enterprise documents, perform accurate multi-step financial computations, reason over India-specific regulations, or generate complete investment deliverables. These gaps motivate four hypotheses centered on grounding and trust, financial computation, India-specific expertise, and deliverable readiness. This work introduces the VAIA Finance Readiness Benchmark (VAIA-FRB), a workflow-oriented framework that validates these hypotheses through realistic enterprise workflows rather than conventional question-answering. The benchmark is built using a standardized methodology comprising the VAIA Financial Corpus, synthetic benchmark generation, subject matter expert (SME) validation, and standardized evaluation. Each instance carries its own context, supporting evidence, grounded document excerpts, a curated golden reference answer, variants, and structured metadata, keeping assessment consistent across heterogeneous financial domains. The framework covers business capabilities, including investment research, due diligence, regulatory analysis, valuation, financial reporting, and deliverable generation, and technical capabilities, including document grounding, factual consistency, numerical correctness, hallucination resistance, financial reasoning, and domain expertise. By separating construction from evaluation and applying standardized prompting with multi-stage assessment, the benchmark measures whether Finance Vertical LLMs are ready for production, not just how they score. 

---
# SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents 

**Authors**: Yang Liu, Zefang Zong, Li Zhang, Fang Liu, Yang Li, Peng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15525)  

**Abstract**: Tool-based memory systems enable agents to autonomously manage long-term memories, but may introduce substantial token overhead through unnecessary retrieval and excessive memory returns. We propose SwiftMem, a lightweight and token-efficient memory system that uses plain text files and three simple memory tools. SwiftMem introduces memory probing to guide retrieval decisions, tag-based query enhancement to improve retrieval quality, and Adaptive Memory Subset Selection to balance retrieval utility and cost. Experiments on two benchmarks show that SwiftMem achieves superior memory performance while substantially reducing token consumption compared with existing tool-based memory systems (up to 1/2). 

---
