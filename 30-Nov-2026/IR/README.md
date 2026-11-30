# A Comparative Reproducibility Study of Jev and Leading Reranking Models 

**Authors**: Sajad Ebrahimi, Alireza Mirrokni, Negar Arabzadeh, Ebrahim Bagheri  

**Link**: [PDF](https://arxiv.org/pdf/2611.37664)  

**Abstract**: Large Language Models achieve state-of-the-art effectiveness in zero-shot document reranking, but their reliance on autoregressive text generation makes them prohibitively slow and expensive for production search environments. Non-generative decision models, which return calibrated probabilities over fixed answer spaces without generating text, offer a promising alternative. In this large-scale reproducibility study, we benchmark Jev, a novel decision model, against established neural rerankers and generative LLMs across 14 diverse datasets spanning web passage search (TREC DL), domain-specific retrieval (BEIR), and reasoning-intensive retrieval (BRIGHT). We reproduce established relevance evaluation paradigms (pointwise binary, pointwise graded, and list-based selection) and map them to Jev's typed primitives. We find that Jev's pointwise graded mode (Score) achieves effectiveness comparable to GPT-4o-mini while delivering up to a 28$\times$ speedup and an 80% cost reduction. Conversely, we demonstrate that list-based selection (Choice) fails catastrophically on datasets with long-tail passage distributions for both Jev and generative models, exposing fundamental vulnerabilities in listwise paradigms over long contexts. We release all code, prompts, and run files to support future reproducibility at this https URL. 

---
# Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information 

**Authors**: Arjun Nepal, Tobias Bocklet  

**Link**: [PDF](https://arxiv.org/pdf/2611.37351)  

**Abstract**: Structured information extraction from visually rich documents is increasingly important for automating document-centric workflows, where relevant information is often embedded in screenshots from mobile applications, wearable devices, and machine interfaces. This paper investigates multimodal key information extraction from heterogeneous sports and fitness screenshots by comparing three paradigms: layout-aware OCR-based extraction, document-oriented vision encoder-decoder models, and parameter-efficiently adapted multimodal large language models (MLLMs). Experimental results show that incorporating visual semantics significantly improves extraction robustness over purely rule OCR-based approaches, while document-oriented generative models enable competitive OCR-free extraction. The best performance is achieved by a Low-Rank Adaptation (LoRA)-adapted MLLM, reaching $88.1\%$ All slots recall and outperforming both OCR-based and document-oriented approaches by approximately $8-10\%$. Furthermore, increased LoRA adaptation capacity yields additional gains, confirming the effectiveness of parameter-efficient multimodal adaptation. These findings demonstrate that adapted multimodal foundation models provide a robust and transferable solution for information extraction from heterogeneous visual documents and heterogeneous screenshot-based document understanding tasks applications. 

---
# Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models 

**Authors**: Riccardo Terrenzi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37204)  

**Abstract**: In agentic knowledge graph question answering (KGQA), an LLM agent finds the answer to a question by navigating the graph step by step, reading the relations of each entity it visits and the facts they lead to. Since the LLM both directs the search and reads everything it returns, it carries the whole load on its own. Yet much of this load results in wasted tokens, because many entities have hundreds of relations, and choosing the ones that fit the question is often too trivial to deserve an expensive LLM. Existing approaches still leave these choices to the LLM and only control how much it reads, either pruning the candidates at the risk of discarding the answer, or showing them all and paying for every token. We propose a third option and delegate the choices to a decision model. Such a model is well suited to this task, as it understands the context like an LLM and chooses among given options, such as which relation fits or whether a row meets a condition, at a fraction of the cost. In our agent, an LLM navigator plans the search through four tools and sees only a compact summary of each result, while the decision model behind the tools does the reading. Evaluations on four Freebase benchmarks indicated that our agent achieves performance comparable to Search-on-Graph, the strongest training-free agent, while its LLM reads 4 to 6 times fewer tokens. The larger the neighborhoods it explores, the larger the saving. 

---
# MT-STAR: Spatio-Temporally Aware Generative Recommendation for Meituan's Local-Life Services 

**Authors**: Yingbin Mo, Wenjia Yi, Qihang Li, Peng Zhang, Xiuqi Zheng, Jialu Wang, Tao Feng, Qingsong Hua, Wei Lin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36946)  

**Abstract**: One practical application of generative recommendation (GR) is in local lifestyle services, where user needs are closely tied to location and time. In this context, semantic identifiers (SIDs) must capture both behavioral and geographic relationships, while the generator must account for preferences and accessibility that vary by location and time. Therefore, we present MT-STAR, a spatio-temporally aware generative recommendation framework with three components. First, we construct a collaborative geospatial SID (CoGeo-SID), whose prefixes reflect both geographic proximity and relationships inferred from user interactions. Second, we design a progressive learning method that aligns new contextual tokens with domain-specific knowledge and enhances the generator's ability to perceive user interests. Third, we introduce beam-guided preference optimization (BGPO), which adjusts the relative ranking of candidates based on behavioral preferences while taking into account request-dependent spatiotemporal accessibility. Offline experiments show a 35.79% relative improvement in Order-Recall@30 over conventional dense retrieval. Incorporating the geographic penalty reduces the proportion of out-of-range candidates in the top 30 from 6.43% to 2.57%. In an online A/B test, MT-STAR achieves a 0.26% relative uplift in UV_CTCVR over the control group. MT-STAR has been fully deployed across Meituan's hotel business and now serves tens of millions of users. 

---
# Context-Triggered Associative Retrieval through Lexical Conditioning 

**Authors**: Long Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36936)  

**Abstract**: A past experience can suggest a useful intervention even when it shares little wording with the current situation. A global embedding ranking may miss such an experience if candidates with similar wording occupy the highest ranks. We use the current situation to trigger associative retrieval and condition the ranking on lexical similarity. Hard conditioning gives priority to candidates with low lexical scores and ranks them by embedding similarity within that group. Soft conditioning subtracts a baseline estimated from lexical scores. Subtraction can reverse a useful ordering if the higher-ranked candidate receives a larger correction and the difference exceeds its original lead. With a frozen encoder and ten selections per context, hard conditioning retrieved 21 of 24 relevant query history pairs across four constructed contexts covering two intervention patterns. Dense ranking and reciprocal rank fusion retrieved none, and inverse BM25 retrieved four. Replacing two unrelated candidates per context with histories that used a different intervention reduced the count to 19. The two new misses both concerned recovering evidence of completed work. In a shared library, hard conditioning missed all six relevant pairs with high lexical scores, motivating a complementary channel for histories with similar wording. 

---
# ShieldRAG: A Robust RAG Defense Framework Against Complex Corpus-Poisoning Attacks 

**Authors**: Luping Wei, Yamin Hu, Sihan Shang, Shiyin Wang, Wenjian Luo  

**Link**: [PDF](https://arxiv.org/pdf/2611.36773)  

**Abstract**: Retrieval-augmented generation (RAG) improves the factuality of language models by grounding their responses in external knowledge, but it also exposes them to corpus poisoning attacks. Existing defenses are mainly designed for individual poisoning methods. Because these defenses rely heavily on the initially retrieved documents, they remain vulnerable to complex poisoning that combines multiple attack methods. To systematically evaluate defenses against such complex poisoning, we introduce a mixed-poisoning evaluation framework that incorporates both retrieval-oriented and generation-oriented attack methods. We further propose ShieldRAG, a defense framework against complex corpus poisoning attacks. ShieldRAG first filters pseudo-relevant documents from the initially retrieved documents and generates candidate answers independently using each retained document as context. It then constructs candidate-specific queries from these answers and retrieves additional documents from different perspectives. Finally, ShieldRAG uses the language model to filter conflicting and unsupported information from the retrieved documents and construct verification evidence. The language model analyzes this evidence together with its internal knowledge to generate the final response. Extensive experiments demonstrate that ShieldRAG achieves competitive robustness against both single-method poisoning attacks and complex mixed poisoning involving multiple attack methods. 

---
# AI Crawler Access for AEO and GEO: How Startup Websites Treat AI Search and AI Training Crawlers in robots.txt 

**Authors**: Soroush Mehri, Mojtaba Ebadi, Maziar Gomrokchi, Mehrdad Mehrbod  

**Link**: [PDF](https://arxiv.org/pdf/2611.36714)  

**Abstract**: AI search crawlers are rarely blocked in the this http URL files of startup websites, and AI training crawlers are blocked more often, mostly by name. For answer engine optimization (AEO) and generative engine optimization (GEO), this http URL is the file where a website tells AI crawlers whether they may read it. The major AI vendors now publish separate crawler names for search (for example OAI-SearchBot), for fetching a page at a user's request, and for collecting training data (for example GPTBot). Under a method fixed before data collection, we drew a stratified random sample of 600 websites of Y Combinator-backed B2B, fintech and developer-tool companies and read the this http URL file of each main host on 7 October 2026, resolving the rule that applies to 22 crawler tokens on six common paths with an RFC 9309 parser. Of the 569 sites that gave a readable answer, 102 (17.9 percent; 95 percent interval 15.0 to 21.3) name at least one AI crawler and 467 (82.1 percent; 78.7 to 85.0) name none. Three of the 569 (0.5 percent; 0.2 to 1.5) block an AI search crawler, all three in the ambiguous category of our locked rules, and no site blocks an AI search crawler while leaving every AI training crawler open (0 of 569; 0.0 to 0.7). Eighteen of the 569 (3.2 percent; 2.0 to 4.9) block at least one AI training crawler, and in 15 of those 18 the file names the blocked crawler. Fifteen of the 569 (2.6 percent; 1.6 to 4.3) block an AI training crawler while leaving every AI search crawler open. this http URL states a request, not an access control, and we do not measure crawler behaviour. The results describe young, venture-backed companies and do not generalize to publishers or to the web at large. We release the per-site dataset without site identities. 

---
# Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36697)  

**Abstract**: AI search visibility is now tracked by counting which sources AI answer engines such as ChatGPT, Google AI Overviews and Perplexity cite, often for answer engine optimization (AEO) and generative engine optimization (GEO). This paper explains what those citation numbers measure and when two of them can be compared. Every such number, whether a citation rate, a citation stability figure or a brand's AI visibility score, is an average of one underlying quantity: the probability that a source is shown for a query, through a given capture path, on a given occasion and draw. Two such numbers are rarely comparable, because each averages over different draws, occasions, queries, capture paths and engine sub-queries. We give a measurement model that separates a source missing from one draw from a source leaving the set the engine uses, define what citation stability and the admission stage of the citation funnel should mean, and prove what a study design can identify. Separating random noise from real change requires at least two draws of each query per occasion. Normalizing by that noise floor leaves a free-intercept decay fit unchanged. Intervals that resample only queries leave out between-occasion variance, so they cover the true value less often as more queries are added. We name five layers of averaging, including the engine's expansion of a user query into sub-queries, which no outside observer can condition on. The citation list shown with an answer is shaped by both the sources the answer was generated from and other features of the answer, so it is not a noisy copy of those sources, and conditioning on it can bias estimates in ways that more data and better parsing do not remove. A simulation study illustrates each result. We report which source fields four public AI answer surfaces expose and give a reporting checklist. We claim nothing about the effect of AEO or GEO actions. 

---
# Unpacking Provider Exposure Unfairness: A Diagnostic Framework Based on the Generalized Entropy Index 

**Authors**: Jingzhi Li, Weijie Feng, Ting Ran, Zhiyong Cheng, Richang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2611.36599)  

**Abstract**: Provider exposure fairness is essential to healthy multi-stakeholder recommender ecosystems. Yet existing evaluation practices often summarize exposure unfairness with a single score, making methods with different exposure distributions appear equally fair. Such scores cannot show whether method rankings remain stable as emphasis shifts from underexposed to highly exposed providers, or whether remaining unfairness lies mainly between or within provider groups. To address these limitations, we propose a diagnostic framework based on the \textbf{Generalized Entropy Index} (GEI), a family of inequality measures rooted in welfare economics. Its \textbf{tunable parameter}~$\alpha$ shifts emphasis across exposure levels, while its \textbf{exact decomposition} separates total unfairness into between-group and within-group components. The proposed framework leverages these properties through four diagnostic stages. \textbf{Configuration} specifies the values of~$\alpha$ and provider groupings. \textbf{Inequality profiling} traces unfairness across values of~$\alpha$, \textbf{ranking-reversal analysis} tests method-ranking stability, and \textbf{structural attribution} quantifies the between-group and within-group contributions. Together, these stages assess whether similar total unfairness scores imply stable method rankings and comparable structures. Experiments on three real-world datasets reveal multiple ranking reversals across values of~$\alpha$ and show that similar total unfairness can reflect either between-group disparity or within-group concentration. 

---
# WeightRec: Evolving Sequential Recommenders with LLM-Guided Weight Edits 

**Authors**: Xu Huang, Jiawei Feng, Hongzheng Qin, Jiancan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36398)  

**Abstract**: Sequential recommenders require continual adaptation as new user interactions arrive, item popularity changes, and previously unseen items enter the catalog. Existing update methods typically rely on gradient-based fine-tuning or predefined post-hoc corrections, without explicitly diagnosing which model parameters contribute to performance degradation. We propose WeightRec, an LLM-guided framework that updates trained sequential recommenders through direct weight editing. WeightRec enables an LLM agent to inspect model parameters, probe hidden representations, and evaluate interventions to identify promising parameter-level updates. Each update is represented as a symbolic program that specifies the target parameters and computes edit values from feedback statistics. To reduce overfitting to the data used to construct edits, WeightRec evaluates candidate programs on chronologically subsequent interactions. Accepted programs form an edit chain that can be re-materialized as new feedback arrives, either independently of gradient-based training or on top of a fine-tuned model. Experiments on three datasets and three sequential recommendation backbones show that WeightRec achieves higher NDCG@10 than the evaluated post-hoc corrections in all nine single-update settings. After three successive streaming updates, WeightRec improves NDCG@10 over incremental fine-tuning by 25% on average as a standalone updater and by 28% when combined with fine-tuning. These results demonstrate the potential of LLM-guided weight editing for adapting deployed recommender systems without modifying their inference architectures. 

---
# InfiniSearch: Retrieval from LLM-Scale Corpora Beyond Lexical Matching 

**Authors**: Mattes Ruckdeschel, Toine Bogers, Anna Rogers  

**Link**: [PDF](https://arxiv.org/pdf/2611.36106)  

**Abstract**: To understand modern Large Language Models (LLMs), we need to be able to explore their training data. A key problem for research on generalization and data attribution is that traditional retrievers do not scale to LLM dataset sizes. Byte Suffix Arrays (BSAs) offer fast retrieval that scales, but suffer from strict lexical n-gram matching. We introduce InfiniSearch a BSA-based first stage retriever that addresses the problem of lexical matching with keyword expansion, while preserving the scalability of BSAs. We validate its performance in a three-staged retriever setup on a range of information retrieval benchmarks, and we show its potential to support research on LLM-scale corpora in a qualitative study on a 4.6T token corpus. 

---
# Beyond Post-hoc Rationales: Improving Reasoning SFT for LLM-based Recommendation 

**Authors**: Yufei Ye, Jiaxin Deng, Xingmei Wang, Yingzhi He, Jian Liang, Ruiming Tang, Cheng Luo, Hao Wang, Defu Lian, Enhong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.36031)  

**Abstract**: Large language models equipped with Semantic IDs have enabled LLM-based generative recommendation by formulating next-item prediction as autoregressive token generation. Recent systems have begun to introduce CoT-style rationales into training, yet at the SFT stage their reasoning mode often lags behind direct prediction. We identify three causes: target-exposed CoT synthesis produces post-hoc rationales that are hard for the student to reproduce at inference; text-level CoT filters poorly reflect recommendation quality; and standard SFT dilutes supervision on the final target SID with long rationale tokens. We propose R$^2$-SFT, a reasoning-enhanced SFT framework for recommendation foundation models. R$^2$-SFT first synthesizes target-blind rationales from user history only, then uses a warm-up recommender as a SID-perplexity scorer to select rationales under a criterion aligned with the recommendation objective, and finally adds a target-aware loss that strengthens supervision on the recommended SID. Extensive experiments on RecIF-Bench demonstrate that R$^2$-SFT consistently enables reasoning-mode recommendation to surpass its non-reasoning counterpart at the SFT stage, and improves Pass@32 by 69\% on average over the OpenOneRec-SFT reasoning baseline. Code is available at this https URL. 

---
# Experience-Driven Online Learning for Agentic Recommender Systems 

**Authors**: Xin Xia, Junliang Yu, Min Gao, Hongzhi Yin, Shane Culpepper  

**Link**: [PDF](https://arxiv.org/pdf/2611.36008)  

**Abstract**: Large language models have enabled a new generation of agentic recommender systems, where recommendation can be formulated as an interactive decision-making process. However, most existing approaches learn either from offline training on historical interaction data or through reward-guided optimization, making it difficult to learn continually from post-deployment interactions. This limitation is amplified in dynamic recommendation environments, where evolving user preferences and interaction patterns generate rich and structured feedback that is difficult to faithfully capture with scalar reward proxies alone. This raises a fundamental question: how can rich interaction trajectories be transformed into reusable knowledge for continual improvement? To address this issue, we propose Online Experience-Driven Agentic Recommendation (OEAR), which introduces experience as an intermediate form of reusable knowledge that bridges interaction and model improvement. OEAR extracts transferable experiences from runtime agent interactions and internalizes them into agent backbones through on-policy experience distillation. Across successive learning rounds, updated agents generate new interaction trajectories that in turn provide supervision for subsequent improvement, forming a closed interaction-learning loop. Extensive experiments on three benchmarks show that OEAR consistently outperforms existing baselines in both recommendation and user simulation, with performance improving progressively over successive online learning rounds. 

---
# You CAN Teach an Old Model New Tricks: Domain Adaptation via Complementary Subspace Expansion 

**Authors**: Donghoon Han, SungHyun Moon, SeungJae Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.35672)  

**Abstract**: Adapting a deployed retrieval encoder can improve domain quality while degrading general retrieval and making existing corpus embeddings incompatible. We introduce \textbf{Complementary Subspace Expansion (CoSE)}, which preserves the frozen encoder's output and appends a complementary channel trained with both blended and standalone retrieval losses. An inference-time blending weight controls the domain--general trade-off, with a frozen endpoint that preserves every legacy score. Across four domains and three seeds, CoSE trains $6.4$M parameters and keeps all reported general benchmark means across three training seeds within $4.8$ percentage points of Frozen at equal channel weighting, while validation-selected weights improve domain retrieval over Frozen. Complementary-channel truncation and partial branching provide storage and encoding-cost trade-offs. Serving benchmarks and comparisons with two-table alternatives characterize the deployment trade-off: CoSE retains an auditable legacy-score endpoint within one expanded representation, at the cost of additional compute and corpus backfill. 

---
# When Popularity Fails: Fair and Equitable Long-Tail Recommendation with Fairness-Constrained Learning 

**Authors**: Subham Raj, Prateek, Sriparna Saha, Brijraj Singh, Niranjan Pedanekar  

**Link**: [PDF](https://arxiv.org/pdf/2611.35573)  

**Abstract**: Recommendation systems play a critical role in modern digital platforms but often exhibit strong popularity bias, where a small subset of highly popular items dominates user exposure while the majority remain underrepresented. This imbalance limits content diversity and raises fairness concerns, as items from minority creators or niche communities frequently fall in the long tail. Existing long-tail and fairness-aware methods are typically developed independently and address bias only after representations have been learned from skewed interaction logs. We propose Fairness-Aware Biased User History Synthesis (FA-BUHS), a framework that integrates fairness constraints directly into the user history synthesis process, intervening before biased representations can form. Our fairness-constrained sampling strategy generates synthetic interaction histories that balance long-tail exposure with demographic group representation, enabling the model to learn user embeddings from a more equitable distribution. We further incorporate conditional adversarial debiasing to remove demographic leakage from latent embeddings while preserving collaborative filtering signals. Evaluated on MovieLens-1M and BookCrossing against long-tail, causal, and fairness-aware baselines, FA-BUHS improves tail-item NDCG@10 by up to 69.8\% and demographic parity by over 100\%, showing that upstream fairness-aware synthesis can jointly address popularity bias and fairness without sacrificing recommendation quality. 

---
# From Visual Similarity to Exact Match: Joint Mining of Product and User Interactions for VLM Ranking in E-commerce Multimodal Search 

**Authors**: Qing Liu, Lianyu Du, Qiuyu Zhao, Zenghui Sun, Xu Chen, Jinsong Lan, Xiaoyong Zhu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35508)  

**Abstract**: Image-based product search often retrieves visually similar items that differ in identity-critical specifications. Existing methods optimize visual similarity or reason over predefined attributes, but rarely learn item-specific, behavior-informed representations for query interpretation and ranking. We represent decision-relevant attributes as schema-valid keys and catalog-supported values selected using behavioral signals. Query-product agreement on these attributes provides factor-level compatibility evidence for exact-match reranking. We propose a three-stage framework. First, an offline teacher uses product content and privileged evidence from historical search and filtering interactions to train a content-only student, which infers behavior-informed attributes without interaction features at serving time. These attributes are validated against multiple catalog sources for compatibility scoring. Second, a retrieval-augmented multimodal large language model performs schema-grounded visual reasoning to predict visually supported query attributes in the same catalog schema. Third, an offline ranking policy adapts attribute weights and hierarchical fusion priorities to query intent, aligning queries and products through visual fidelity and factor-level compatibility. On a large-scale e-commerce platform, our framework improves human-evaluated Top-1 exact-match relevance by 5.54 percentage points. Online A/B testing increases transactions by 2.16% and GMV by 4.11%, demonstrating the effectiveness of behavior-informed product representations, query-side visual reasoning, and SKU-level ranking. 

---
# DuoFormer: Parallel Shared and Task-Specific Modeling for Industrial Multi-Task Recommendation 

**Authors**: Xiangming Li, Shijie Zhu, Kai Zhang, Bencheng Yan, Chuan Yu, Jian Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35395)  

**Abstract**: Large-scale Web platforms model diverse user feedback and business objectives using multi-task recommender systems, which have achieved substantial performance gains by scaling model capacity. However, existing scaling approaches typically follow a sequential paradigm where input features are first encoded into shared representations before task-specific modeling is introduced, with model scaling largely concentrated on expanding the shared encoder's capacity. Early feature interactions therefore remain task-agnostic even as shared capacity grows. Furthermore, these approaches rely on coarse-grained task modeling and task-invariant feature representations, constraining the growth of task-specific modeling capacity as models scale. To address these limitations, we introduce DuoFormer, a dual-channel architecture for scaling multi-task recommendation through a parallel paradigm where fine-grained task modeling proceeds alongside shared feature learning from the earliest stages of interaction. Specifically, DuoFormer learns fine-grained task-specific representations through structured multi-view modeling and lightweight feature adaptation. To balance task specialization and cross-task knowledge transfer, we introduce role-aware communication that shares consolidated task information while preserving fine-grained task-specific representations. These mechanisms support efficient scaling within a unified backbone, where the shared channel reuses feature computation across tasks and the task-specific channel provides lightweight adaptation with limited additional overhead. Moreover, consensus-disagreement-aware gradient routing aligns optimization with the parallel dual-channel design without additional inference overhead. Extensive offline experiments demonstrate strong overall performance and favorable scaling behavior, while online A/B tests demonstrate substantial gains in business metrics. 

---
# UniCoRn: A Benchmark for Unified Compression and Reranking 

**Authors**: Grace Byun, Clifton Poth, Carlos Lassance, Nils Reimers  

**Link**: [PDF](https://arxiv.org/pdf/2611.35302)  

**Abstract**: Reranking and context compression are complementary strategies for identifying relevant document context in retrieval-augmented generation. Despite recent methods that combine both, their joint evaluation remains limited. Existing benchmarks measure end-task accuracy in clean retrieval settings, revealing little about why methods fail or how compression interacts with reranking. We introduce UniCoRn, a three-tier benchmark for unified evaluation of compression and reranking. The first tier, unit testing, isolates compression failure modes under controlled, retrieval-free settings. The second-tier, integration testing, evaluates reranking and compression over a fixed retrieval pool spanning 17 datasets, 10 domains, and 5 languages. The final, system testing, measures robustness inside search agents with dynamic retrieval. Further, we introduce metrics for preservation of answer-critical evidence and reranking-pruning alignment. We evaluate 11 compression methods while training models for both hard and soft compression, enabling a direct comparison between the two regimes. 

---
# Granite Embedding Vision R2 

**Authors**: Parul Awasthy, Yahan Yang, Aashka Trivedi, Ken Barker, Yushu Yang, Martin Franz, Yulong Li, Bhavani Iyer, Todd Ward, Radu Florian  

**Link**: [PDF](https://arxiv.org/pdf/2611.35217)  

**Abstract**: We introduce granite-embedding-748m-vision-r2, a 748M-parameter multilingual embedding model that makes visual document retrieval practical at enterprise scale. It retrieves page images directly from text queries without OCR or layout analysis, producing both single-vector embeddings for fast search and compact multi-vector embeddings for accurate late interaction in one forward pass. Across eight visual document retrieval benchmarks, it averages 0.721 nDCG while encoding about 35 pages per second on one NVIDIA H200 GPU- faster than all 20 comparison models in our evaluation, placing it on the speed-quality Pareto front. The only evaluated model under 1B parameters with higher retrieval quality runs at half its speed and stores roughly 1,500 vectors per page, compared with about 600 for ours. The model also matches the text-only granite-embedding-311m-multilingual-r2 on multilingual text retrieval and can query existing text indexes built with it, allowing visual retrieval to complement established text collections. Trained on data reviewed through IBM's data governance process, it is released under the Apache 2.0 license. 

---
# Evaluating Prior Art Search with Large Language Models: Linguistic Complexity and Benchmark Challenges 

**Authors**: Renukswamy Chikkamath, Linda Andersson, Markus Endres  

**Link**: [PDF](https://arxiv.org/pdf/2611.35201)  

**Abstract**: Recent advances in large language models (LLMs) have renewed interest in applying artificial intelligence (AI) to prior art search and other patent information retrieval tasks. While these models demonstrate impressive performance across many natural language processing (NLP) benchmarks, their effectiveness in the patent domain remains closely tied to the design and assumptions of the evaluation datasets on which they are tested. This paper argues that reported performance gains in patent retrieval often reflect benchmark construction choices rather than genuine improvements in retrieval capability or usefulness for patent professionals. We examine this issue through two case studies: the USPTO Explainable AI for Patent Professionals Kaggle challenge and the MoZIP multilingual benchmark for intellectual property. Our investigation of the USPTO challenge shows that extremely high scores can be achieved by exploiting weaknesses in query constraints, token counting, and model-dependent nearest-neighbor ground truth. A critical analysis of the MoZIP benchmark reveals similar concerns, including task formulations that diverge from real-world prior art search, reliance on model-induced relevance definitions, and the absence of strong retrieval baselines. Drawing on prior work in patent information retrieval, particularly the CLEF-IP collections, we emphasize the continued importance of benchmark design principles grounded in realistic workflows, transparent relevance judgments, and reproducible evaluation protocols. The findings highlight the risks of evaluating emerging technologies without adhering to established evaluation standards, even as the field rapidly adopts LLM-based methods. 

---
# Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost 

**Authors**: Jakob Gruber  

**Link**: [PDF](https://arxiv.org/pdf/2611.35121)  

**Abstract**: Chatbots and AI agents often answer from the few passages that a search puts on top, so the order of the search results decides what they can use. Rerankers set this order. Decision models are AI models built for one type of task: given a question about some input, they answer yes or no, pick one of several options or give a score, with a probability for each answer. Because they write no text, they are fast and cheap, typically \$0.01 to \$0.10 per million input tokens. This makes them suitable for reranking. This paper tests two variants, one yes/no question per passage or one multiple-choice question per query with the candidates as options. It compares 22 such setups, built on 19 decision models from 12 vendors, with nine dedicated rerankers on 35 test sets from four benchmarks. The best decision models, Perplexity Decider v1.2 and v1.3, score as well as the best commercial rerankers tested, at 20 to 45% of their cost. Averaged over six families of test sets, Perplexity v1.2 with one question per passage reaches an nDCG@10 of 0.540 (ranking quality, 0 to 1), as do Voyage Rerank 3 and Cohere Rerank 4 Pro. Decision models lead on reasoning-heavy queries, where 17 of the 22 setups score above the best dedicated reranker. On BEIR, dedicated rerankers lead by 0.02. Three findings matter in practice. First, with multiple choice, some models score lower when the candidates arrive shuffled, so the candidates should keep the first-stage order. Second, a high position on a public leaderboard gives no assurance. With multiple choice, the top decision model of the Artificial Analysis Decision Index on 13 November 2026 is the weakest reranker of 14 indexed models, but third per passage. Third, some providers refuse or block queries. Google's content filter blocks 6.8% of all queries to Gemini Decision 1, and GPT-6 Luna refuses 2.4%. 

---
# Exact Embedding Verification on an Edge NPU: Measurements and Deployment Constraints 

**Authors**: Georgios Feretzakis, Alexandros Papaspyridis  

**Link**: [PDF](https://arxiv.org/pdf/2611.37400)  

**Abstract**: Offline retrieval-augmented generation (RAG) on edge devices receives knowledge as signed packs of text and precomputed embedding vectors. Prior work showed that a signature does not bind the vectors to the text, that any verifier which accepts recomputed vectors within a cosine tolerance concedes a predictable share of queries, and that on a Raspberry Pi 5 the recomputation needed for exact checks costs a concurrently running language model 23-31% of its decoding speed on the CPU. Here we ask whether a neural processing unit (NPU) makes exact verification practical. On a Raspberry Pi 5 with a Hailo-8L accelerator, verifying 8 text-vector pairs per second costs the language model 1.3% of its decoding speed instead of 23-31%, and re-embedding a 1,745-window corpus takes 3.4 s instead of 72.9 s in FP32 on the CPU. The NPU's INT8 embeddings deviate from floating point (median cosine 0.917), so a tolerance set at the empirical 0.1% quantile of honest NPU-FP32 cosine similarities (0.784, about 38 degrees) would let an attacker who controls the vectors displace the correct document for essentially all evaluated queries; with that tolerance applied as an angular budget in a separate BGE-M3 experiment, an end-to-end attack lowers correct answers from 0.75 to 0.35. The same chip, however, returns bit-identical embeddings across repetitions, batch sizes and processes, which makes exact comparison against a reference generated on the same tested device and configuration possible. We also describe how to deploy exact verification: the device recomputes every chunk, retrieves only with its own vectors and, where the reference comes from a computation shown to reproduce its output, compares shipped reference vectors bit for bit; a mismatch is treated as an integrity event to be investigated rather than resolved by a tolerance; and a signed manifest binds every element that determines the bits. 

---
# Which Link Should I Look At First?: Automated Link Ranking in Code Reviews 

**Authors**: Panya Trakoolgerntong, Arus Thienmee, Patsathorn Chadbantern, Chaiyong Ragkhitwetsagul, Morakot Choetkiertikul, Tao Xiao, Patanamon Thongtanunam, Yasutaka Kamei  

**Link**: [PDF](https://arxiv.org/pdf/2611.36967)  

**Abstract**: Pull requests (PRs) on GitHub often include hyperlinks to issues, commits, and documentation that reviewers must manually inspect, which can lead to context switching and increased cognitive load. We conduct an empirical study of 486,423 PRs from 50 popular GitHub repositories and find that hyperlinks are pervasive, with an average of 4.69 links per PR description and a highly skewed distribution. Motivated by these findings, we propose an automated approach that ranks the links within a PR description by their contextual relevance. We compare techniques spanning lexical, semantic, and supervised methods, including TF-IDF, large language model (LLM)-based encoders, cross-encoder rerankers, and Learning-to-Rank (LTR). On a manually annotated dataset of 700 high-link-density PRs, our LTR model achieves the best ranking performance. We implement the approach as a GitHub Action, MonnetalX, which presents the ranked links together with summaries of the top-ranked resources. A human evaluation involving 14 participants shows that the ranked links help reviewers save time, stay focused, and reduce cognitive load, with 85.7% of participants rating the reduction in cognitive load as good or excellent. Our results show that links are pervasive in PR descriptions. LTR with lexical and semantic features performs best for link ranking, and link ranking benefits software developers by saving time, enabling greater focus, and reducing cognitive load. 

---
# CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework 

**Authors**: Abdullah As Sami, Youjian Tang, Trung Lam, John Licato  

**Link**: [PDF](https://arxiv.org/pdf/2611.36774)  

**Abstract**: Different individuals revise multiple organizational documents at different times. As a result, rules that apply to the same employee may contradict each other, and these conflicts often go unnoticed until someone follows one rule while violating another. Manual review is not scalable. A corpus of 1,700 clauses yields over 1.5 million possible pairs. We present CLASH, a framework based on large language models (LLM) that operates in two stages. First, it retrieves potentially conflicting clause pairs using context-enriched embeddings and contradiction-aware reranking, and then verifies each remaining pair within its source document. On two multi-document policy corpora and a contract corpus, CLASH achieves F1 scores between .840 and .921, while natural language inference (NLI) and whole-document prompting reach at most .340 in matched comparisons. The gain comes from giving the model document context at both stages. When applied unchanged to public corpora, the framework identified five actual contradictions, three in a university's regulations and two in a federal agency's personnel policies. We manually verified each against the source documents. 

---
# Tournament on Path: Global Relation Abstraction and Pair-wise Ranking for Knowledge Graph Reasoning 

**Authors**: Yihan Wu, Shihao Xiang, Yinan Yu, Shuai Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36664)  

**Abstract**: While Large Language Models (LLMs) integrated with Knowledge Graphs (KGs) show promise in multi-hop reasoning, existing step-wise frameworks suffer from shortsighted pruning decisions and unstable individual candidate scoring. To address these limitations, we propose Tournament on Path (ToP), which abstracts graphs into entity-agnostic relation paths, enabling global reasoning, and introduces a tournament pair-wise ranking strategy for more robust candidate selection. Evaluated on four benchmarks, ToP consistently outperforms strong baseline and improves scaling behavior across different foundation models. Source code: this https URL. 

---
# Accelerating experimental spintronics research through context provisioning for LLM agents 

**Authors**: Aditya Kumar, Kilian Leutner, Mathias Kläui  

**Link**: [PDF](https://arxiv.org/pdf/2611.36656)  

**Abstract**: Experimental spintronics combines solid-state physics, thin-film deposition, nanofabrication, and spin-sensitive characterization. Sample fabrication and characterization rely on customized apparatus. Automated deposition and measurement systems exist, but each experimental run remains resource-intensive and time-consuming, so raising throughput by running more experiments scales these demands proportionally. We therefore pursue a lower-cost lever, the information gained per experiment, by targeting the planning and analysis stages and giving agents based on large language models access to three sources of context: the scientific literature, internal laboratory documentation, and fast, routine characterization instruments, each exposed through the Model Context Protocol. Two on-premise retrieval systems, lit-RAG and wiki-RAG, provide the literature and documentation context, including figures. On a 10,000-document physics corpus, embedding figure captions retrieves the correct figure among the top ten results for 92% of test questions (recall@10 = 0.92), compared with 0.04-0.05 for vision-language image embeddings. Because domain terms recur across many documents in this corpus, fusing lexical with dense search lowers recall, whereas on the laboratory documentation dense retrieval reaches a page recall@10 of 0.98 and fusion does not lower it. For instruments, we describe a control architecture, demonstrated on Kerr microscopy, that lets agents operate laboratory hardware within declared physical limits. 

---
# Token-Level Diagnostics for Name-Bias Audits in Late-Interaction Retrieval 

**Authors**: Ziyu Kong  

**Link**: [PDF](https://arxiv.org/pdf/2611.36486)  

**Abstract**: Name-swap audits test whether retrieval scores change when a person's name changes while the rest of a document remains fixed. Aggregate scores show the size of that response but conceal its distribution across the query. We formulate token contribution disparity (TCD), a diagnostic that decomposes a paired score difference into signed query-token terms in late-interaction retrieval. We apply it to ColBERTv2's projected embeddings under a documented input format, using 55,440 name swaps across 33 professions, 120 name pairs and 14 templates. Function tokens show 1.44 times the mean absolute response of content tokens, but the contrast depends on query composition: relative to profession tokens alone, the ratio is 1.14. A separate perturbation panel also yields elevated ratios for numeral and invented-string edits. Group labels and character features both yield positive held-out-name prediction for function-token responses, without isolating a social or non-social mechanism. These findings illustrate how token-level inspection can refine hypotheses in name-bias audits while exposing the limits of a function/content summary. They do not establish an identity-specific detector or the absence of bias. 

---
# CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback 

**Authors**: Pranav Raikote, Korbinian Randl, Ioanna Miliou, Panagiotis Papapetrou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36012)  

**Abstract**: Large Language Models (LLMs) offer promising capabilities for automated grading, but their adoption in educational assessment raises concerns about grading reliability, transparency, and student data privacy. We present CHiLLER, an on-premise, human-in-the-loop grading system built on open-weight LLMs. The system combines calibrated confidence-based routing, which selectively defers uncertain predictions to teachers, with gradient-based token attribution and retrieval-grounded feedback from course materials. Teachers can inspect predictions, adjust grades, and provide corrections for subsequent model adaptation. Evaluated on 180 held-out student answers, the system routes only 16.1% of answers for human review while capturing 75% of large grading errors. By integrating selective grading, explainability, and source-grounded feedback in a locally deployable architecture, CHiLLER offers a practical approach to AI-assisted assessment that preserves teacher oversight and avoids transmitting student data to external providers. 

---
# How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost 

**Authors**: Isaac Chung, Bolin Pan, Chen Liang, Nawal Singh, Anas Khan, Daniel Del Castillo Llano, Eran Nussinovitch  

**Link**: [PDF](https://arxiv.org/pdf/2611.35666)  

**Abstract**: Video search often ranks videos by a short description that a vision-language model writes before any query arrives, and that description can omit what separates a full match from a near miss. This paper investigates whether splitting the query helps, or whether the system needs richer evidence. We build 722 LLM-written, human-checked queries over 8,603 videos, with static visual constraints and hard-negative near misses, and test both options. The results show that splitting does not help search: per-constraint search loses to one whole-query search; on its top descriptions one LLM judgment of the whole query outperforms our per-constraint grading by about 0.10 nDCG@10, while the two perform comparably on frames. The best-performing of three 2B cross-encoders, which also read the whole query, recovers about three quarters of the LLM's gain over whole-query search and outperforms our per-constraint grading. Richer visual evidence does help: reranking the description reranker's top ten on video frames adds 0.08 nDCG@10 but needs nearly $9\times$ its input tokens, and a human check agrees with it on cases where the two rerankers disagree. Longer descriptions recover two thirds of this gain at a fraction of the cost, while reranking only close calls on frames cuts input tokens by a fifth to a third. We release the dataset and code. 

---
# FINDER: Studying and Repairing What Test-Time Learning Changes in Deep-Research Agents 

**Authors**: Yinxi Li, Qingcheng Zeng, Weihao Xuan, Heli Qi, Fuheng Zhao, Puxuan Yu, Kaize Ding, Pengyu Nie, Tianyu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35455)  

**Abstract**: Test-time learning (TTL) lets a frozen language-model agent keep improving after deployment by turning its own experience into natural-language lessons read from its context. Its accuracy gains, however, do not reveal what the learned experience changes; this question remains under-explored for deep research, where an agent must repeatedly search, verify evidence, and decide when to answer. We present a process-level study on BrowseComp-Plus: we assign every incorrect trajectory from three frozen backbones a primary failure family and use the same families to classify the behavioral targets of experience learned by two representative TTL methods. Failures are concentrated but model-specific. General-purpose TTL raises accuracy without reliably repairing the dominant families, even though the learned artifacts already cover those families. This coverage-outcome mismatch shows that naming a failure in experience is not sufficient to change the action that produces it. Guided by this finding, we propose FINDER, which organizes experience by the Find, Verify, and Decide stages of the search workflow, diagnoses where a failed rollout diverges from a successful one, grounds a corrective lesson in that contrast and in retriever feedback, and curates it into a bounded playbook. Across four frozen backbones, FINDER improves judged accuracy by 3.7 to 19.2 points, and the same diagnostic shows that its gains repair each backbone's own bottlenecks with far fewer regressions than the baselines and without issuing more searches. Our code is available at this https URL. 

---
# MoSAIC-X: Architecture-Aware Scheduling of Tiled Neural-Network Kernels on GPUs via Solver-Calibrated Priority Search 

**Authors**: Shiva Ahir, Hashmath Shaik, Alex Doboli, Nadeem Yaseen, Simona Doboli  

**Link**: [PDF](https://arxiv.org/pdf/2611.35215)  

**Abstract**: GPU-accelerated neural network training decomposes computation into tiled matrix operations that form large task DAGs with thousands of interdependent kernels. Scheduling these DAGs effectively requires balancing task priorities with GPU memory hierarchy constraints; yet classical heuristics use fixed rules that ignore architecture, exact solvers cannot scale, and neural schedulers sacrifice interpretability. This paper presents MoSAIC-X, a framework that learns compact, interpretable scheduling heuristics by calibrating against exact solver solutions. MoSAIC-X represents scheduling priority as a linear combination of five structural DAG features (upward rank, depth, fanout, indegree, and communication cost) and uses a staged stochastic search to find weights that minimize makespan, with the CP-SAT constraint solver providing optimal makespans as calibration references. Across PolyBench and MachSuite kernels, synthetic graph families, and Transformer training DAGs with up to 3,333 tasks, MoSAIC-X achieves the best or tied-best makespan on seven of eight community benchmarks, stays within 0.5 percent of verified optimal solutions, and reduces makespan by up to 12 percent over HEFT on communication-heavy workloads. Hardware validation on an NVIDIA RTX 500 Ada GPU confirms a measured speedup factor of 1.015 on a 901-task configuration. Compared to the 417-parameter neural scheduler DeepSoCS, MoSAIC-X achieves superior scheduling quality using just five interpretable parameters. 

---
