# Guaranteed Adaptive-K in Recommendations 

**Authors**: Nitin Bisht, Linjiang Guo, Guandong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45122)  

**Abstract**: Recommender systems (RS) are crucial in offering personalized suggestions tailored to user preferences. While conventionally, Top-K recommendation approach is widely adopted to constitute a recommendation list, its reliance on fixed recommendation sizes overlooks the diverse needs of users, leading to some relevant items not being recommended or vice versa. While recent work has made progress, they determine K by searching over all possible recommendation sizes for each user during inference. In real-world scenarios, with large datasets and numerous users with diverse and extensive preferences, this process becomes computationally impractical. Moreover, there is no theoretical guarantee of improved performance with the personalized K. In this paper, we propose a novel framework, K-Adapt, which determines dynamic K-prediction set size for each user efficiently and effectively. Specifically, it reformulates per-user adaptive Top-K recommendation as a utility-based risk control problem, where a calibrated threshold based on current user utility metrics determines the prediction sets. A lightweight greedy optimization algorithm efficiently learns this threshold to generate dynamic recommendations. Theoretical analysis is provided by establishing upper bounds on expected risk as well as near-optimality and stability of learned threshold. Extensive experiments on multiple datasets demonstrate that K-Adapt framework outperforms baseline methods in both performance and time efficiency, offering a guaranteed solution to fixed Top-K challenges. 

---
# Will This Answer Survive More Search? Forecasting Evidence Fragility in Generative Search 

**Authors**: Xingfu Zhou, Pengfei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44877)  

**Abstract**: Generative search answers questions from a handful of top-ranked pages, implicitly treating the retrieved context as sufficient evidence. Yet Web evidence is a selected view: query wording, ranking, duplication, and source accessibility determine what becomes visible. We formulate directional evidence fragility forecasting: from the current answer and evidence prefix, predict whether, when, and in which correctness direction the verdict will first flip within a fixed further-search budget. EvidenceSurvivalBench contains 1,200 news and scientific claims as cumulative provenance-root trajectories, plus a 120-claim live-Web stress-test collection. The evidence-only SIEVE-root forecaster collapses derivative pages into provenance roots and combines the stance composition of independent roots with prior-prefix verdict instability in a landmark competing-risk model. For resource allocation, SIEVE-Guard fuses this evidence forecast with reported confidence. On a frozen untouched confirmation, SIEVE-root improves directional macro-AUROC over self-confidence by .0387 (claim-clustered 95% CI [.0171, .0645]), with gains for four of five generators and lower exact-time NLL. At a fixed 60% admission budget, SIEVE-Guard discovers 89.6% of future flips, compared with 80.7% for confidence-based control. SIEVE-Guard therefore turns answer stability into a falsifiable, actionable forecast: whether the current answer will survive more search. 

---
# Pushes in a Burst Share Their Clicks: Randomized Evidence from a Notification Filter 

**Authors**: Yufan Liu, Bharath Narasimhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.44087)  

**Abstract**: Push notification filters decide which pushes to send by predicting the clicks each will receive. On a social network, pushes arrive in bursts, and pushes in a burst are substitutes: a click on one is often a click another would have received. We measure this substitution with a randomized holdout in a push filter: for a random set of users, every push the filter scores is withheld with a small fixed probability. When another push is triggered within a minute of a withheld push, 60% of the clicks the withheld push would have received go instead to the pushes that follow it within the hour, so such a push, when sent, adds only 40% of the clicks credited to it. Across all candidates, including those with no later candidate within the hour, only 6% of lost clicks are recovered. We also find that a sent push lowers clicks on the next push for only one to two hours, while a naive comparison in logs puts the effect at many hours. Both findings point to a simple signal for deciding which pushes to cut: how recently the previous push arrived and whether it has the same notification type, such as comment or mention. In an offline evaluation of removing 10% of delivered pushes, a rule that adds this signal to a coarse version of the filter's score loses 44% fewer clicks than the coarse score alone. 

---
# Learning to Walk Knowledge Graphs for Long-Document Retrieval 

**Authors**: Rahul Rampure, Anindya Das, Adil Ashique, Rishabh Jain, Sameeksha Bhatia  

**Link**: [PDF](https://arxiv.org/pdf/2612.44061)  

**Abstract**: Answering questions over long documents often requires combining evidence distributed across multiple pages, tables, and figures. Conventional dense retrieval partitions documents into chunks and ranks them independently based on their vector similarity to the question. This approach overlooks conditional relevance, where a chunk with low similarity to the question may become relevant in the context of other supporting evidence. We address this limitation by constructing a knowledge graph that organizes chunks into topical groups and captures semantic relationships between them. Our research question is whether a learned traversal policy over this graph can retrieve the evidence dense retrieval misses. We propose a recurrent cross-encoder architecture that walks the graph, conditioning each step on the question and the path so far. On a public benchmark, our approach achieves 30% higher recall than both dense retrieval and a graph-augmented retriever, indicating that learned traversal recovers conditionally relevant evidence missed by similarity-based retrieval. 

---
# Blocking Is Not Enough: Real-Time Item Filtering for Generative Recommendation 

**Authors**: Jie Li, Dudu Luo, Jiayang Niu, Ke Deng, Yongli Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.44000)  

**Abstract**: A generative recommender writes the semantic ID of the next item digit by digit with beam search. In production, items sell out, close or leave the catalog at any moment, and the list must not contain them. Deployed systems block the branches that hold no available item, but a surviving branch keeps the probability of its unavailable items, so the beam is spent on the wrong branches and good items are lost. We first show that a simple table repairs most of this loss without any training. It stores how often each item was purchased, and during the search the score of a branch is multiplied by the share of its best available item. With 90% of the items unavailable, the table raises the Recall@10 of six generative recommenders by 10-23% on average and brings TIGER to 98% of what a near-exhaustive search reaches. One table serves all users, however, and in existing codebooks the items of a group are wanted by different users, so the model still has to write every digit. We therefore propose BADGER, which builds a codebook for the table: items share a group only when the same users want them. A second head on the frozen encoder of the deployed model writes the first two digits of the new IDs, and the last digit is read from the table. Any filter is applied without retraining, and unfiltered traffic is still served by the original head. On three catalogs with more than 100k items and these six backbones, BADGER has a higher Recall@10 than blocking in all 90 settings (79 significant), by 8-21% on average without a filter and by 17-33% when 90% of the items are unavailable. It needs 21 decoder positions instead of 41 to 101, and it remains better in 86 settings when blocking gets a beam 2.5 times as wide. On a seventh backbone, whose two decoders lose almost nothing under blocking, the method does not help. 

---
# Responsible Consumption as an Information and Communication Problem for Search Engines 

**Authors**: Frans van der Sluis  

**Link**: [PDF](https://arxiv.org/pdf/2612.43558)  

**Abstract**: Search engines increasingly shape which products become visible, comparable, and actionable, yet responsible-consumption concerns often fail to translate into purchase behaviour. This work-in-progress paper argues that this gap is also a problem of search. Drawing on survey, task-based, eye-tracking, and query-taxonomy work, it distinguishes two interlocking challenges: an information problem, concerning whether relevant evidence can be found, and a communication problem, concerning whether that evidence can be understood, trusted, and brought into a decision. Information asymmetries, fragmented evidence, vocabulary mismatches, and commercially shaped rankings constrain retrieval, while disclosure alone does not ensure contextualisation and sense-making. The paper frames responsible consumption as value-driven search and discusses how conversational shopping assistants could help users articulate heterogeneous values, recognize knowledge gaps, and compare products through source-cited explanations. It outlines a research programme spanning evidence availability, retrieval, communication formats, and assistants that make value-laden product attributes actionable at the moment of choice. 

---
# Decision Models in Web Crawling: A Case Study on Low-Resource Languages 

**Authors**: Michael Dinzinger, Kanishka Ghosh Dastidar, Michael Granitzer  

**Link**: [PDF](https://arxiv.org/pdf/2612.43458)  

**Abstract**: Decision models, also called System 1 models, return a calibrated probability for a typed question about a text, and they are increasingly used for zero-shot classification and ranking. A focused crawler faces such a question for every link it finds: does this link lead to a page that we want? We study where and why general decision models help a focused crawler for low-resource languages, and what a cheap link scorer misses. Web texts in these languages sit on a few small sites, mostly among pages in larger languages (on the Lezgian sites in our study, 7,347 of 54,351 pages are in Lezgian), and no data exist to train a link scorer. On GlotCrawl-60, our new web snapshots of sites in 60 languages, all crawlers replay the same crawl from the same seed URLs with the same request budget. On 40 test languages, the commercial decision model Jev finds 1.38 times as many target-language pages as a breadth-first (BFS) crawler and the open-weights Perplexity Decider 1.34 times, but a small zero-shot scorer that learns from its own fetches comes close with 1.33 times. A link-level analysis shows where the decision models gain: they rank links much better when the link address carries no code of the language and the link text is not in the language, where the cheap scorer has no direct signal. Most of their lead in harvest is a head start in the first tenth of the crawl, before the cheap scorer has learned from its fetches; after that, both find new pages at about the same rate. In the replay, each extra page that Jev finds costs about $0.002 in model fees. On a live crawl of five languages, the BFS crawler and the learning scorer reach 0.85 times the pages that the replay predicts (geometric mean), and the gain of the learning scorer over BFS is as large as in the replay (2.17 against 2.22 times), but on one language the order of the two crawlers reverses. 

---
# Beyond Two-Tower, Back to Local: Reproducing and Benchmarking ContextGNN for Top-K Recommendation 

**Authors**: Cosimo Curri, Selma Jawhari Idrissi, Daniele Malitesta, Alejandro Ariza-Casabona, Nikos Kanakaris, Tommaso Di Noia, Fedelucio Narducci  

**Link**: [PDF](https://arxiv.org/pdf/2612.43341)  

**Abstract**: ContextGNN is a recent recommendation framework that extends standard two-tower architectures by explicitly incorporating contextual information. It combines local pair-wise scoring over sampled user contexts with global two-tower scoring across the full item space. Although the original work reports strong results on relational and temporal recommendation tasks, its preliminary results on static link prediction, i.e., top-K recommendation, are less competitive. To understand this limitation, we focus this replication study on the static top-K setting. First, we reproduce the original static top-K evaluation of ContextGNN, obtaining results close to those reported in the original study. Then, we extend the evaluation to two additional datasets and evaluate the full model and its local and global branches separately to understand their contributions to recommendation performance. After that, we examine how these contributions vary under different neighbor sampling settings, GNN depths, and input features. We extend this analysis to four architectural and training choices: (i) the GNN backbone, (ii) the local-global fusion strategy, (iii) the contrastive learning objective, and (iv) hard negative mining. Finally, we assess whether our conclusions hold for users with varying training interactions. Across the evaluated datasets, the reproduced model and many competitive variants show similar performance for the full model and its local branch, while the global branch remains substantially weaker. Learned fusion can benefit from combining both scores, but does not consistently surpass the reproduced model. All in all, our results highlight the predominance of local re-ranking over sampled candidates in the static setting. 

---
# Mitigating Reward Hacking in LLM-based Recommendation: A Preference Optimization Approach 

**Authors**: Heyu Chen, Junkang Wu, Guoqing Hu, Kexin Huang, Xiang Wang, Jiancan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43339)  

**Abstract**: Post-training adaptation has become the central paradigm for leveraging large language models (LLMs) in recommendation. While recent preference optimization methods, such as Direct Preference Optimization (DPO), enhance pairwise preference discrimination, they remain vulnerable to reward hacking: models exploit imperfections in reward signals, leading to inflated training metrics without genuine recommendation gains. We analyze this issue from a gradient perspective and formalize the concept of the $\varepsilon$-insensitive region, where pairwise updates exert little influence on the ordering between positives and unsampled negatives. Under the Bradley-Terry model, we further show that these regions can occupy a substantial fraction of the preference space, inevitably leading to misaligned rankings. To address this issue, we propose Simulated Preference Optimization for Reward-hacking mitigation using Pseudo-negatives (SIRIUS). Our framework introduces pseudo-negative samples to enrich contrastive signals and reduce the prevalence of $\varepsilon$-insensitive regions. Extensive experiments on three public benchmarks show that SIRIUS consistently improves ranking quality and effectively mitigates reward hacking, providing both theoretical and practical insights for advancing LLM-based recommendation. Our code is available at this https URL 

---
# Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss 

**Authors**: Muhammad Imran, Tayyab Rasheed, Carlos Gómez-Rodríguez  

**Link**: [PDF](https://arxiv.org/pdf/2612.43014)  

**Abstract**: Embedding indexes are shrunk by truncation and quantization, justified by small benchmark losses. We ask whether benchmarks hide damage to fine-grained meaning. We score minimal pairs for negation, exclusion, negation scope, numbers and antonyms next to identically scored coarse controls, under 57 compression settings for ten open and commercial encoders. Binary codes keep 97% of benchmark performance yet reverse (flip) 30% of query--document negation decisions, against at most 7% on controls, while accuracy barely moves. One in eight answers of a retrieval-augmented LLM changes too. Fine-grained decisions are based on margins 10--100 times smaller than coarse ones. The geometry of the codes explains which decisions flip: sign codes measure angles, shrinking the gaps between moderately similar texts such as queries and documents, while scalar codes round away differences that near-identical texts do not share. Without fitting any parameters to observed flip rates, these models predict flips from full-precision vectors alone (r=0.995 over 648 conditions) and account for nearly all of the query--document excess; negation itself adds little. Negation fine-tuning protects decisions at a cost in general retrieval quality; shallow int8 rescoring removes most of the loss. We release the test sets and a tool that predicts flips before compression, and recommend reporting flip rates whenever embeddings are compressed. 

---
# SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes 

**Authors**: Souhil Ouchene, Bilal Faye, Mustapha Lebbah, Hanane Azzag, Selma Khebbache  

**Link**: [PDF](https://arxiv.org/pdf/2612.42790)  

**Abstract**: Late-interaction vision-language retrievers such as ColPali achieve strong visual document retrieval by representing each page with hundreds of patch-level vectors. This fine-grained representation, however, makes indexing and query-time scoring substantially more expensive, while existing compression methods often rely on backbone fine-tuning or attention-based proxies that are not directly aligned with the retrieval objective. We present SAGE-I, a post-hoc, query-agnostic framework for compressing late-interaction document indexes. SAGE-I consists of two modular components. First, a lightweight salience head is trained on a frozen backbone to predict patch importance distilled from MaxSim attribution, directly targeting the retrieval operation used at inference time. Second, a family of budgeted selection operators uses these salience scores while varying only in how much page geometry they exploit, from local spatial constraints to no geometric information. Across ViDoRe v2 and JinaVDR, SAGE-I reduces pages to a small fixed budget while preserving most of the uncompressed retrieval quality. With 64 vectors per page, our geometry-free operator SAGE retains 96.6% of the uncompressed nDCG@5, compared with 95% for AGC, while requiring no backbone fine-tuning. This reduces index size from 4575 to 256 KB per page (17.9x) and accelerates query-time scoring by 12.5x, with only 68 ms of GPU indexing overhead per page. Experiments on a multimodal RAG deployment further show that the most effective compression operator can depend on the document domain, motivating modular compression rather than a single universal compression strategy. 

---
# SMARTool: Structured Memory-Augmented Retrieval for Realistic Multi-Turn Tool Selection 

**Authors**: Guancen Li, Kailong Wang, Ling Shi, Yongxin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.42692)  

**Abstract**: Large tool libraries require information retrieval (IR) models to narrow tool candidates before LLM processing. In realistic multi-turn tool-use interactions, the current user request may omit evidence needed for the tool call, making accurate tool retrieval depend on whole context. Existing context-retrieval methods are not tailored to multi-turn tool use, while current benchmarks, featuring short histories and easily distinguishable gold tools, make this limitation difficult to detect. We present SMARTool, a context retrieval framework that organizes interaction history into typed, independently selectable records and ranks them by retrieval utility. To make this utility observable, we construct a stress setting that combines long histories with confusable, non-substitutable tools. Our Counterfactual Utility Learning (CUL) uses a frozen teacher to measure each record's effect on target-tool recall and distills this signal into a lightweight selector. SMARTool raises in-domain Recall@10 from 44.46 to 49.58 over query-only retrieval. More notably, under a one-record budget on T1, it achieves 40.74 Recall@10, outperforming the strongest evaluated relevance scorer by 20.56 points averaged across BGE and E5, while also improving two downstream pipelines without retraining. 

---
# FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research 

**Authors**: Xiangru Wang, Xuan Zhou, Runfa Zhao, Chunming Xu, Tianhang Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.42468)  

**Abstract**: Redox flow-battery literature spans several chemistries, and results obtained under different processing and operating conditions are not necessarily transferable. We developed FlowBD-R1, a retrieval-augmented generation (RAG) system that combines a source-linked, ontology-guided knowledge graph with hybrid text retrieval and rule-based screening of graph evidence. We tested FlowBD-R1, text-only hybrid RAG and a language model alone on 70 questions used during development and 20 held-out adversarial questions, with two responses per question and setting. Automated rubric-based pass rates were 168/180 (93.3%), 155/180 (86.1%) and 152/180 (84.4%), respectively. On the held-out subset, the two retrieval settings passed 36/40 and 30/40 responses (paired permutation p=0.125). Three domain experts rated the 90 first-round FlowBD-R1 answers with reference key points; mean scores for scientific accuracy, completeness and practical utility were 3.89, 4.44 and 3.96 out of 5. All 1,084 response-reference-number pairs resolved to retrieved documents. In an iron-chromium electrode case, researchers selected and tested a literature-informed precursor route at 900-1100 $^{\circ}$C. The 1000 $^{\circ}$C sample had the highest energy efficiency in the temperature comparison, while efficiency declined in the separate 300-cycle record. The retrieval log allows researchers to inspect evidence and screening decisions before evaluating an answer; the effects of individual system components and of retrieval on experimental decisions remain unmeasured. 

---
# DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation 

**Authors**: Rishabh Misra  

**Link**: [PDF](https://arxiv.org/pdf/2612.42339)  

**Abstract**: Generative recommenders replace flat million-scale item embedding tables with compact $L$-token Semantic IDs (SIDs) from residual quantization of pretrained content embeddings. Existing offline evaluations share a structural flaw: the SID tokenizer is fit on the full multi-year item catalog before leave-last-one-out splitting, leaking future item distributions and hiding longitudinal codebook drift. We introduce DriftSID-Bench, an open-source, strictly causal 12-window benchmark of 396,166 chronological interactions across 22,993 users and 12,259 items in three permissively licensed domains (fashion, media, knowledge), where 57.3% of items arrive after the $T_4$ tokenizer freeze, yielding 83,304 Day-0 cold-start events. Evaluating four tokenizers and six sequential recommenders across three seeds yields four findings. First, scale-aware orthogonal projection (SRQ-VAE) reduces inter-level residual coupling $|\cos(e_l, r_{l+1})|$ by $1.9\times$ to $6.7\times$ vs. Euclidean RQ-VAE and achieves the lowest out-of-distribution collision rate in all domains. Second, continuous dense retrieval (Dense-SASRec) beats discrete SID models on zero-shot Day-0 cold recall by $1.9\times$ to $6.7\times$ as leaf collisions bury cold items behind warm incumbents, whereas discrete prefix-decoded SIDs sharpen Head-Repeat memorization by up to $2.1\times$ in compact parameter footprints. Third, parallel Multi-Token Prediction with joint listwise ranking loss (MTP-Rank) cuts single-query GPU P99 decode latency by $1.3\times$ to $2.3\times$ over 3-step Trie Beam Search while leading discrete SID models on Day-0 cold recall. Fourth, refitting a codebook at $T_8$ mutates over 99% of historical tuples and collapses frozen-recommender accuracy by 34% to 92%, whereas retraining recommender weights over a frozen SRQ-VAE codebook recovers up to 97% of a full joint re-index. 

---
# Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models 

**Authors**: Bahadır Tatar, Cevat Şener, Selahattin Çamiçi, Murat Özdemir, Yasin Çakır  

**Link**: [PDF](https://arxiv.org/pdf/2612.42192)  

**Abstract**: Long-horizon agents must decide which records to retain under a fixed storage budget before future queries are known. We extend Learned Relevance Eviction (LRE) by neutralizing its fitted log-length term, reallocating the token budget through temporal record exchanges, and using semantic decision scores from partial session views to adjust local rankings. At 20% WordPiece capacity on SubtleMemory, Length + Temporal LRE preserves 87 complete evidence sets of 1,522 versus 55 for Adapted Original LRE (+58.18% relative). Exploratory broad Jev fusion ($\alpha=0.75$) preserves 85 (+54.55% against the same baseline). At the prespecified weight ($\alpha=0.50$), broad Jev increases complete sets returned by bounded hybrid retrieval from 32 to 57 of 1,522 (+78.13%) and short-evidence preservation from 31 to 88 of 599 sessions (+183.87%) relative to Length-Neutralized LRE. Shortest-First and Observable Length Control preserve more complete sets than either extension on SubtleMemory, and the matched Jev-Gemini comparison remains inconclusive. Rankings vary by dataset. On the previously exposed LoCoMo development histories, length neutralization alone raises history-macro complete retention from 34.05% to 39.14% (+5.09 percentage points). These results characterize annotated evidence retention and retrieval accessibility. Downstream answer accuracy remains unmeasured. 

---
# Exposure-Aware Generative Creator Ranking 

**Authors**: Niloufar Naeeni, Shayan Alipour, Mehdi Kargar, Morteza Zihayat  

**Link**: [PDF](https://arxiv.org/pdf/2612.42165)  

**Abstract**: LLM-based generative rankers can produce ordered creator identifiers from project descriptions, but standard next-token prediction provides little control over how exposure is allocated across creators with different levels of prior visibility. We propose \textsc{REDS}, an exposure-aware distribution shaping framework for generative creator ranking. \textsc{REDS} regularizes the project-local creator distribution using KL-based objectives over visibility-aware group and creator-level exposure targets. Experiments on two creator leaderboards show that \textsc{REDS} improves ranking relevance, shifts exposure toward less visible but relevant creators, and reduces visibility concentration across creator groups and individual creators. 

---
# Who Gets Seen? Creator Visibility from Ranking to Generation 

**Authors**: Niloufar Naeeni, Shayan Alipour, Mehdi Kargar, Morteza Zihayat  

**Link**: [PDF](https://arxiv.org/pdf/2612.42157)  

**Abstract**: Generative search increasingly shapes online visibility by deciding not only which sources are retrieved and ranked, but also which of them are ultimately selected and presented in generated responses. We study this problem in creator search, where prior attention is accumulated at the creator level while relevance varies across queries. This creates a visibility challenge: highly prominent creators may also be highly relevant, so exposure cannot be controlled by treating prominence itself as undesirable. We introduce Exposure-Aware Ranking (EAR), a pairwise learning framework that incorporates prior attention relative to query-specific ranking prominence while preserving relevance as the primary ranking signal. We then study how the resulting visibility patterns propagate through downstream generation. Our findings show that ranking-stage exposure can be controlled without necessarily sacrificing relevance, but generation remains an independent visibility-allocation stage that can reshape upstream effects. Creator visibility in generative search should therefore be evaluated across the full ranking--generation pipeline rather than from ranking alone. 

---
# What Stays the Same in Generative Search? A 103-Day Study of Answer Content, Entity Rankings, and Cited Sources 

**Authors**: Ruoyi Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.42011)  

**Abstract**: Suppose two answers a week apart list the same ten singers in exactly the same order. How informative is that agreement if two lists drawn at random from the same pool of answers often agree just as closely? We followed DeepSeek, Qwen, and Tencent Yuanbao for 103 days, scheduling eight observations per day for each of 12 fixed Chinese prompts. Screening retained 27,304 responses, including 27,303 at scheduled times.
We compared answer features across time lags and calendar windows. On all three platforms, the overlap between sets of contiguous 12-character strings was lower at four weeks than at one week. The pattern held whether we compared responses from a common start or worked backward from a common endpoint. Across 1,823 common starts for list prompts, entity overlap fell from 59.9% at 3 hours to 56.2% at 28 days, the probability of a change in the first listed item rose from 36.3% to 52.0%, and cited URL overlap fell from 28.4% to 7.9%.
We examined pairs where both responses cited the same retrospective and each contained one complete, numbered top-ten list. Of 210 DeepSeek pairs a week apart, 205 listed all ten singers in the same order (97.62%), against 97.64% expected under independent draws from the two marginal distributions. In 42 of 148 Qwen pairs (28.38%), only one response matched wording from the article excerpt. Independent draws from the full period predicted a switch rate of 49.68%. Restricting alternative endpoints to within seven days of the actual endpoint yielded observed and expected switch rates of 28.57% and 28.72% across 147 eligible pairs.
High repetition rates can reflect either a dominant ordering or the concentration of particular wording within a short window. Interpreting stability requires specifying what is compared, how far apart observations are, and which dates define the baseline. 

---
# Geo-Scenic Affect Coding: A Music Recommendation Method That Estimates the Atmosphere of a Scene from Location and Time 

**Authors**: Riku Hayashi, Asako Uraki, Yusuke Takahashi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41899)  

**Abstract**: People sense the atmosphere of a time and place from its landscape, weather, time of day, and season and imagine music that fits it. However, current maps mostly hold static attributes, making it difficult to quantify the dynamically changing atmosphere and link it to music. We propose Geo-Scenic Affect Coding, a music recommendation method that estimates the atmosphere of a scene from location and time alone through five maps: 1) constructing a scene of landscape, weather, time of day, and season from a landscape map and weather data; 2) placing the scene on the pleasure-arousal plane based on the affective quality of places; 3) computing the strengths of Hevner's eight adjective clusters placed on the same plane; 4) generating a target point in a space of Hevner's musical elements; and 5) selecting the song closest to the target point among songs represented by audio-extracted musical elements. In a 12-participant evaluation, songs selected by the method were judged to fit more often than those from the reversed scene direction (61% vs. 29%), indicating that the estimated direction agrees with human judgments, whereas the difference from random selection (51%) was not significant; improving song selection remains future work. 

---
# Rank-1 Fails First: Lower-Tail Margins in Dimension-Reduced Dense Retrieval 

**Authors**: Noriyuki Yamamoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.41879)  

**Abstract**: Reducing embedding dimensionality can preserve candidate retrieval while changing which document ranks first. We examine this difference in three embedding models using prefix truncation, document-fit principal component analysis (PCA), and Gaussian random projection. On the BEIR SciFact and NFCorpus collections, truncation from full width to 32 dimensions reduces Success@1 by 50-66% relative to its original value, compared with 13-27% for Success@100. Among queries with positive full-width relevance margins, smaller margins are associated with more frequent failures after truncation. On NFCorpus, where multiple documents can be relevant, the relevance margin predicts these failures better than the label-free top-1/top-2 score gap. At equal dimensionality, PCA retains more rank-1 success than truncation or random projection on SciFact. A separate synthetic stress test illustrates how designated-target ordering varies with dimensionality and competitor count. These results provide a query-level account of aggressive dimensionality reduction on two small collections. They support evaluating rank-1 success separately from candidate coverage and using full-width relevance margins to stratify that evaluation. The study does not compare quantization or retrieval pipelines at equal memory budgets. 

---
# GR-MARC: Group-Robust Multi-Attribution Reward Calibration for Long-Term User Retention in Short-Video Recommendation 

**Authors**: Dezhao Yang, Jingnan Bai, Xiping Ni, Yinxiao Yu, Xiaoshuang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41843)  

**Abstract**: Long-term user retention is a critical objective in short-video recommendation. However, accurately optimizing retention remains challenging because users exhibit diverse behavioral patterns with different pathways toward long-term engagement. The same interaction signal may reflect different levels of long-term value for different users, making retention attribution difficult under a unified modeling paradigm. Moreover, reliable retention outcomes require a delayed observation window, whereas real-time interactions provide fresh but incomplete feedback, creating an inherent trade-off between label completeness and model responsiveness. To address these challenges, we propose GR-MARC (Group-Robust Multi-Attribution Reward Calibration), a unified framework for long-term retention optimization. GR-MARC leverages a delayed-feedback offline data stream with mature revisit labels to train a multi-attribution reward model, capturing complementary dimensions of long-term user value. To model behavioral heterogeneity, we introduce behavior-based user grouping and group-specific Meta adaptation for personalized reward estimation. Furthermore, group $\chi^2$-DRO improves robustness across heterogeneous groups by emphasizing under-optimized populations, while contrastive teacher-student transfer enables knowledge sharing across related groups. To bridge delayed supervision and real-time decision making, GR-MARC calibrates the online policy with offline long-term rewards and optimizes session-level objectives through a GRPO-based calibration mechanism. Offline evaluations on a public benchmark dataset demonstrate improved model performance under chronological replay. Online A/B testing in a production short-video recommendation system further achieves a 0.048% relative improvement in user retention, validating the effectiveness of GR-MARC for real-world long-term value optimization. 

---
# What Does Personalization Buy a Small RAG Writer? Topic, Length and Judges in Personalized Long-Form Generation 

**Authors**: Ghadir Alselwi, Basem Suleiman, Hakim Hacid, Flora D. Salim, Imran Razzak  

**Link**: [PDF](https://arxiv.org/pdf/2612.41820)  

**Abstract**: Personalized generation often places a user's retrieved past writing in the prompt. We study what this context contributes to small open language models and whether agentic inference or training improves user-specific generation. Across LongLaMP and LaMP, we compare target-user profiles, topic-matched other-user profiles and no-profile conditions, and we evaluate LLM judges and authorship models on real texts. First, critique-and-refine, evidence planning and draft selection do not reliably beat a retrieval draft. Second, on long-form LongLaMP a topic-matched other user's profile appears to retain 56-98% of the target user's METEOR gain at 7B, but this share is largely a length effect: no-profile drafts are much shorter, and once drafts are length-matched, or scored with BERTScore or authorship models, most of the gain comes from the target user's own texts, as on short-form LaMP-4/5/7. Third, LLM judges up to 72B track query relevance more than style; contrastive LUAR identifies the target user's real text with 84-98% accuracy, above every judge on reviews and topic writing. Finally, training small (1.5B-7B) writers does not improve user style: apparent gains reflect output length or profile copying. We will release the protocol, code and authorship pairs. 

---
# AMScale-D Technical Report 

**Authors**: Jiahua Luo, Liangbo Ning, Jushuo Chen, Shuo Yang, Lingyu Wu, Feng Zhang, Bo Fu, Anduin Jiang, Shijie Quan, Yafei Wang, Linghan Zhang, Jieying Lin, Zhiyan Xiao, Tong Yu, Shudong Huang, Jie Jiang, Jiangwei Zeng, Ao Sun, Wenhao Zhang, Ze'en Xu, Zijin Yang, Henghuan Wang, Zhenzhen Chai, Yunbin Tu, Chuntao Hu, Jinming Wang, Biao Li, Zhen Zhang, Wenlin Dong, Fuhuai Liang, Anan Liu, Zhaoren Wu, Tingyu Jiang, Lifeng Wang, Chengguo Yin, Zhangbin Zhu, Lei Xiao, Haijie Gu, Wenqi Fan, Xiangyu Zhao, Xiuqiang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.41739)  

**Abstract**: In this paper, we propose Advertising Model Scaling for Knowledge Distillation (AMScale-D), a comprehensive teacher-student distillation architecture that explores how to obtain stronger recommendation capability within practical serving constraints. We investigate three complementary scaling strategies to construct three distinct teachers. Specifically, we first explore model scaling in parameters, data, and features while keeping the architecture and training paradigm of the online-serving model unchanged, resulting in In-Domain Teacher. To alleviate label sparsity, we then incorporate data from multiple scenarios and investigate scenario scaling, resulting in Streaming LFM Teacher. To better capture users' long-term preferences, we replace the conventional streaming training paradigm with multi-epoch training, yielding Stationary LFM Teacher. We then develop a practical knowledge distillation framework that decouples teacher and student training and introduces multi-teacher auxiliary towers to ensure robust knowledge transfer. To further mitigate potential biases in teacher supervision, we incorporate a teacher debiasing module to calibrate teacher logits and introduce the adaptive Jensen-Shannon divergence (A-JSD) to improve the distillation objective. Finally, to facilitate more comprehensive knowledge transfer from teachers, we further introduce hidden-state distillation to exploit teachers' intermediate representations beyond logits-level supervision. Online AB tests across five advertising scenarios demonstrate consistent GMV improvements ranging from 0.6% to 4.3%. Furthermore, progressively incorporating multi-teacher supervision, teacher debiasing, A-JSD, and hidden-state distillation increases the knowledge transfer rate from 37% to 73%, while improving the Student's AUC gain from 0.344 percentage points (pp) to 0.745 pp. 

---
# Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models 

**Authors**: Aniruddha Chattopadhyay, Ashraf Abdul-Muumin, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.45303)  

**Abstract**: In multi-hop question answering, an agent must combine facts from different passages to answer a user's question. As the agent builds a world model from these passages, its predictions can influence which facts it records. Greater agreement between predictions and recorded facts may therefore reflect better anticipation or more selective evidence acquisition. We introduce Q-PAIR, a framework for learning symbolic world models from successive documents. As a language model builds a knowledge graph, it generates its own open questions about missing information. Each open question predicts that a later passage will supply that information. In Q-PAIR, these questions guide evidence acquisition by identifying which facts to record from later passages. To answer new questions, the model integrates evidence across passages by linking facts that share an entity. The model reads the same 609 news articles twice in publication order, building one graph without access to earlier facts and open questions and another with both. In the first graph, later entries answer the model's questions 2.9 points more often than plausible alternatives about the same entities. In the second, this gap is 7.9 points. Evaluating both sets of questions against the first graph, we find no clear improvement in prediction. This pattern suggests that prior context helps the model identify and record relevant facts. On MuSiQue and 2WikiMultiHopQA, indexing facts by the questions they answer improves accuracy on independently written multi-hop questions. We group similar relations into 12 graph views. When shared entities link the supporting passages, following those entities across views yields more accurate answers than searching each view separately. Together, these findings show how a symbolic world model can use its own questions to guide learning and combine evidence across documents to answer users' questions. 

---
# The Company You Keep: Modeling Product Context for Search Advertising Image Generation 

**Authors**: Wenhong Huang, Weizhen Wang, Wei Feng, Ke Cao, Shen Zhang, Lu Wang, Haohan Wang, Jiahao Fan, Yexing Xu, Ao Ma, Zheng Zhang, Jingjing Lv, Changping Peng, Fangjun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44931)  

**Abstract**: In e-commerce search systems, an advertising image is displayed alongside competing products-the company it keeps, yet existing methods generate ad images from the target product alone, ignoring contextual impact. We formulate a context-aware advertising image generation paradigm for e-commerce search, where historically co-displayed products are aggregated to represent the target product's potential competitive environment and guide image generation. Our framework first introduces a Context Modeling Module that models multimodal context information, predicts target-dependent relevance scores to reweight and denoise multimodal context features, encodes interactions into a context memory, and queries the memory with the target product to extract target-specific competitive features. These features are then processed by a Context Comparative Strategist, specialized through supervised fine-tuning to make two context-conditioned decisions: (i) determining a semantic plan for image generation, and (ii) predicting the click-through rate ranking of generated rollouts. The semantic plan is decoded into an advertising image by a diffusion decoder, while the predicted ranking is converted into relative rewards for Group Relative Policy Optimization to generate images with higher expected click-through rates. We further construct ContextAd, the first large-scale search-context advertising dataset, containing more than 7 million target-context associations and 22 million click records. Extensive offline and online evaluations demonstrate the effectiveness of the proposed paradigm for reward learning and ad image generation for e-commerce search. 

---
# When Images Speak with Titles: Cooperative Diffusion and Autoregressive Models for Multimodal Advertisement Generation 

**Authors**: Wenhong Huang, Shen Zhang, Jiahao Fan, Weizhen Wang, Ke Cao, Haohan Wang, Yexing Xu, Wei Feng, Yuxin Qin, Ao Ma, Yuhao Luo, Jinyuan Zhao, Zheng Zhang, Jingjing Lv, Changping Peng, Fangjun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44930)  

**Abstract**: Multimodal advertisement generation aims to synthesize coordinated and user-engaging advertisement image-title pairs. However, existing decoupled paradigms often suffer from limited multimodal synergy and unimodal reward bias. Motivated by the insight that images speak with titles, we propose CoDiA, the first Cooperative Diffusion-Autoregressive paradigm for generating high-CTR image-text advertisements. Within this paradigm, an autoregressive semantic planner (AR planner) jointly predicts advertisement titles and visual priors, organizing textual messages and visual semantics within a shared multimodal perception space. These semantic signals then condition a diffusion-based visual renderer (DM renderer) to synthesize semantically aligned, high-fidelity advertisement images. To enhance multimodal synergy, we introduce Self-Evaluation Coordination (SEC). It reuses the AR planner to self-assess the coordination quality of the generated title and visual priors, and revises suboptimal plans before image synthesis, thereby avoiding costly post-rendering correction. Furthermore, to mitigate unimodal reward bias, we directly model reduced-bias click-through rate (CTR) feedback from image-title pairs, and develop Multimodal Group Relative Policy Optimization (MGRPO) to jointly optimize the AR planner and DM renderer toward user preferences. Additionally, we construct MAd, a large-scale Multimodal Advertisement dataset tailored for high-CTR advertisements, covering over 3.27 million advertisement image-title pairs and 351 million real user interactions. Offline and online experiments show that CoDiA achieves state-of-the-art multimodal generation quality and real-world advertisement effectiveness. 

---
# KíLín: An Open Framework for Private AI Assistants 

**Authors**: Iok-uí Tiunn, Anoop C. Patil, Sreekanth K. Manikandan, Joana B. Pereira, Carlo Manzo, Giovanni Volpe  

**Link**: [PDF](https://arxiv.org/pdf/2612.44695)  

**Abstract**: Artificial intelligence (AI) is transforming scientific research, but its growing reliance on commercial cloud services raises concerns about data privacy, reproducibility, transparency, and user control. Here, we introduce KíLín, an open-source framework for building private AI assistants. KíLín can run entirely offline on the researcher's computer. Researchers can select language models, define project types, and develop specialized tools according to their needs and preferences. Answers include references to user-provided sources, while execution traces record the steps through which they were generated, supporting traceability and reproducibility. We demonstrate how KíLín can be adapted to different scientific tasks through JSON configurations and Python plugin tools by using two project types as examples: one for scientific literature and one for code analysis. By placing researchers in control of their data, models, and workflows, KíLín offers a more private, transparent, and reproducible approach to AI-assisted scientific research. 

---
# Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention 

**Authors**: Rohun Agrawal, Hongfei Zhang, Venkata Anoop Suhas Kumar Morisetty, Kuan Heng Lin, Mihir Agarwal, Aleksander Holynski, Davis Wertheimer, Naigang Wang, Pavel Izmailov, Micah Goldblum  

**Link**: [PDF](https://arxiv.org/pdf/2612.44477)  

**Abstract**: Language model applications commonly require handling massive amounts of external information such as when querying internal documentation, reasoning over codebases, or personalizing responses based on past user interaction history. Retrieval-augmented generation (RAG) is the dominant mechanism for grounding models in such external information. However, standard RAG frameworks are post-hoc scaffolds around the model, using a brittle lookup that cannot be trained end-to-end. Furthermore, RAG incurs significant computational overhead from prefilling large volumes of text, slowing down subsequent generation by increasing the context length. To address these limitations, we introduce Retrieval Layers, end-to-end learnable sparse cross-attention layers that conduct fast lookup of external text in latent space, rather than prefilling retrieved text into the model's context. Retrieval Layers can be integrated into existing language models with minor post-training cost. We insert a Retrieval Layer into an off-the-shelf Qwen3-4B model and fine-tune it with custom SFT and RL datasets to produce ReLay-LM. On challenging multi-hop QA benchmarks, ReLay-LM achieves higher accuracy than vanilla and post-trained RAG while reducing per-query time to first token by more than a factor of 3. We also show strong performance on long conversation recall and demonstrate that Retrieval Layers can extend needle-in-a-haystack retrieval to 32M tokens. 

---
# Label-Efficient Semantic Annotation of Driving Behavior 

**Authors**: Osho Osho, Suchetana Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.44468)  

**Abstract**: Annotating driving behavior in naturalistic settings is critical for road safety and driver monitoring systems, yet it is constrained by the scarcity of labeled data and the cost of manual annotation. Driving data record high-frequency, multivariate sensor streams rich in behavioral information, but turning them into interpretable labels requires expert annotation that does not scale. We introduce AutoLabel, a knowledge-guided framework that annotates driving behavior directly from raw sensor data without instance-level labels; human input is limited to a predefined behavior taxonomy and a small set of expert rules, specified once. AutoLabel formulates behavior discovery as a single objective over representations, clusters, and their temporal coherence. Semantic grounding is then performed by a large language model that reasons comparatively over interpretable descriptors under the expert rules, assigning each discovered behavior a label with an agreement-based confidence. On three real-world driving datasets, AutoLabel achieves up to 97.8% macro-F1, outperforms the closest annotation-based method by more than 20 points, and performs comparably to label-efficient methods that require labeled data. 

---
# Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond 

**Authors**: Hamed Bonab, Sanket Lokegaonkar, Colin Lockard, Nasser Zalmout, Besnik Fetahu, Jianshu Chen, Binxuan Huang, Qingyu Yin, Bing Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.44256)  

**Abstract**: Documents can be connected by authored references, such as hyperlinks and citations, or by shared content. Both kinds of connection have been used to build training sequences, but most studies examine them separately, leaving their relative value at scale unclear. We construct WebGraph from 593M quality-filtered, deduplicated web documents and their 8.7B in-corpus hyperlink occurrences, then compare it with a dense retrieval graph over the same document collection. An LLM judge with an overlap-aware rubric finds that most hyperlinks are semantic, yet only half of linked pairs offer genuinely complementary context. The rest add little or nothing. Retrieval neighbors are relevant but often near-duplicates, with 37% of top-3 pairs judged to have high overlap. To separate relevance from added information at corpus scale, we train an edge scorer on the judge's labels, reducing the share of high-overlap retrieval pairs to 14%. Our 128K annealing experiments suggest that mixing the two relation types gives the broadest gains. With path ordering, the mixed graph beats the best single-source result on each of the three 128K measures (RAG, ICL, and RULER) by 1.2 to 4.7 points. Across the two orderings we test, the mixed graph raises MMLU by 5.5 to 7.1 points over the unstitched baseline, compared with at most 2.4 points for either source alone. 

---
# Auditing RAG and Agent-Memory Evaluations with Measured Error Rates 

**Authors**: Jason McInerney  

**Link**: [PDF](https://arxiv.org/pdf/2612.43880)  

**Abstract**: The accuracy reported for a retrieval-augmented generation or agent-memory system can mislead when its questions are answerable without retrieval, when its judge or answer key grades incorrectly, or when the comparison gives competing systems different token budgets. ProvGauge is an open-source audit that tests for each of these on a team's own questions, corpus, and logs: Regime measures accuracy without documents, Grader Audit compares a panel of judges and checks the answer key, and Lift compares the system with flat retrieval at equal tokens. We measured each diagnostic's error rates on cases with known answers. For planted differences from -10 to +15 points, when Lift declared one system more accurate, it was the correct one; with 200 questions it detected a 10-point gain in 97% to 100% of replicates, and falsely found equivalence in 0.5%. The answer-key auditor flagged all 30 keys with planted errors, but half or more of its flags on real keys were false, so a person must review them. An audit of Mem0 on 400 LoCoMo questions shows how much these choices matter. At equal evidence tokens, Mem0's memories were 14 to 16 points more accurate than flat retrieval; once the baselines also received the tokens that Mem0 spent building its memory, flat retrieval was 6 to 7 points more accurate. With every question removed whose key our review or an independent audit of LoCoMo found wrong, flat retrieval still led by 5.2 points, short of significance under the majority grades. A strict judge, applied to every system alike, cut Mem0's lead by about half, and on the first 120 questions it left the comparison unresolved. Who grades can change the size of a reported difference, and which tokens count can reverse its direction. ProvGauge reports these effects with measured error rates, so a team can judge whether the added complexity of a retrieval or memory architecture improves accuracy. 

---
# DriveMem: Graph Memory for Experience-Guided Trajectory Selection in Autonomous Driving 

**Authors**: Haipeng Liu, Ben Lu, Huimin Wang, Yiming Shu, Pei Liu, Bihao Cui, Teng Zhang, Kun Zhan, Jun Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.42869)  

**Abstract**: Autonomous driving planners often generate multiple plausible trajectory proposals for the same scene. The challenge is to select the safest and most effective proposal when these candidates lead to different driving outcomes. We introduce DriveMem, a graph-memory framework for experience-guided selection from multimodal trajectory proposals. During offline candidate evaluation, DriveMem evaluates the selected trajectory and its alternatives. Successful selections and improved alternatives are organized into prototypes indexed by observable driving conditions and linked to their trajectory records. At inference time, a bounded, rarity-aware memory retrieves related prototypes, while a residual critic combines retrieved trajectory features with planner and scene features to predict each candidate's score change relative to the original choice. A risk gate switches candidates only when the predicted aggregate gain exceeds a calibrated threshold, and the predicted safety-score decreases remain within a specified tolerance. DriveMem achieves 91.6 PDMS on NAVSIM v1, 88.1 EPDMS on NAVSIM v2, and 24.67 combined EPDMS on NAVHARD. It also achieves the lowest reported displacement error at both 3s and 5s on the validation and test splits of WOD-E2E. These results show that offline-evaluated experience can improve selection among multimodal trajectory proposals without retraining the base planner or generating trajectories outside its candidate set. 

---
# The Shape of Robustness: Understanding and Mitigating Corpus Poisoning Through Embedding Geometry 

**Authors**: Matan Ben-Tov, Yoray Herzberg, Mahmood Sharif  

**Link**: [PDF](https://arxiv.org/pdf/2612.42831)  

**Abstract**: Dense text embeddings underpin retrieval applications from semantic search to Retrieval-Augmented Generation (RAG). Such systems are vulnerable to corpus poisoning, where adversaries insert malicious passages crafted to rank highly for many target queries. Susceptibility to corpus poisoning varies substantially across retrievers, yet its causes remain poorly understood. Additionally, existing defenses are typically post-hoc retrieval transformations that add query latency and alter the retrieval pipeline. In this work, we connect corpus-poisoning susceptibility to the geometry of retriever embedding spaces, and leverage our insights to design a training-time defense that reshapes those spaces for robustness. First, we comprehensively study 40 retrievers, finding that robust embedding spaces typically exhibit low intrinsic dimensionality, high uniformity, and low hubness. Second, we propose HEART, a modified contrastive fine-tuning defense that reshapes embedding geometry toward these three properties. HEART incurs no deployment costs beyond those of adopting a new retriever, and causes only negligible harm to benign performance. We find HEART effective against diverse, potent attacks--including adaptive ones--substantially reducing the success of every attack we evaluate, both in isolation and on an end-to-end RAG pipeline. HEART also consistently outperforms existing defenses and relevant methods we repurpose as defenses. Overall, our work shows that embedding geometry is a practical avenue for studying and building more robust retrievers. 

---
# A Chirp Never Sent: Virtual FMCW Sensing via Rainbow Beamforming for LEO Satellite ISAC 

**Authors**: Haejung Kim, Wonjae Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.42124)  

**Abstract**: Low Earth orbit (LEO) communications satellites provide wide-area coverage. In bistatic LEO integrated sensing and communications (ISAC), a ground radar receiver exploits the echoes of the satellites communication signals from aerial targets without dedicated sensing transmissions, but cannot control the communication waveform. In this paper, we put forth Rainbow-FMCW, which enables virtual frequency-modulated continuous-wave (FMCW) sensing at the receiver while simultaneously observing a wide angular sector. The key idea is to turn two wideband beamforming limitations into a sensing mechanism. First, rainbow beamforming exploits the beam-squint effect through true-time-delay elements and phase shifters for simultaneous angular coverage. Second, Rainbow-FMCW uses time-varying rainbow beamforming to sweep the narrow subband observed in each direction along a triangular trajectory, forming a virtual chirp. The virtual chirp induces a delay-dependent temporal phase progression, enabling FMCW range estimation with an unmodified waveform. Our closed-form Fisher information expressions show that the triangular sweep adds range information while preserving angle and velocity information at fixed received energy. In the multi-target extension, Rainbow-FMCW retains range information from slot-to-slot phase changes even when overlapping echoes degrade the ranging performance of static rainbow beamforming. We jointly optimize the number of slots and the sweep bandwidth to minimize the position error bound (PEB) and develop a two-step estimator that separates delay from Doppler. Compared with static rainbow beamforming, Rainbow-FMCW reduces the PEB by 42% or achieves the same PEB with about half the bandwidth, and its position root-mean-square error approaches the PEB and is up to 85% lower at the same transmit power. 

---
# Sharp Bounds on Entity Counts from B-Cubed Scores 

**Authors**: Prashant Chaudhary, Kapil Khandelwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.41778)  

**Abstract**: Entity resolution systems are graded on precision and recall, and their output is then used to count. We show how much the grades say about the count. For a fixed reported partition with record-weighted B-cubed precision and recall, we derive bounds on the number of true entities that are sharp under replication. They stay sharp when only the largest cluster size and a few size frequencies are disclosed, because one completion of the missing histogram gives both endpoints. A second bound uses the fact that counts on a single file are integers. On public benchmark files, 46 of 128 matching settings with F1 of at least .90 miscount the entities by more than 5%. We turn the bounds into a reporting rule of fourteen numbers. Across all our settings it proves 141 miscounts, against 149 for the full histogram. Newer matchers do not close the gap, and a careful choice of threshold does not either. With thresholds tuned on labeled data, a pretrained embedding and a fine-tuned classifier still miss in 72 of 333 high-scoring outputs, and the rule proves none of them. Slight errors are the hard ones, and they need an audit. A uniform sample of records bounds the count with no assumption about entity size, provided each sampled entity is fully resolved. In simulated samples of entities, adding the scores gave no detectable gain. 

---
# AGE: Aggregating Generations as Evidence for Composed Image Retrieval 

**Authors**: Yizheng Huang, Yueting Chen, Jimmy X. Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41543)  

**Abstract**: Zero-shot composed image retrieval (ZS-CIR) retrieves a target image from a reference image and modification text without task-specific training. A common training-free pipeline asks a multimodal large language model (MLLM) to generate a target description and then retrieves images by CLIP similarity. This pipeline has two sources of error. A single stochastic description may omit or misinterpret details required by the modification. Global CLIP similarity may also misorder retrieved candidates because it does not directly verify the requested change. We propose AGE (Aggregating Generations as Evidence) for Composed Image Retrieval, a training-free sample-and-aggregate MLLM inference pipeline. AGE treats each MLLM generation as partial evidence rather than a final decision. At the query stage, it samples target descriptions and pools their embeddings to retrieve a candidate set. At the candidate stage, the same MLLM produces repeated relevance grades for small candidate groups. Graded Evidence Aggregation (GEA) accumulates these grades with a bounded Beta pseudo-count representation. Adaptive Challenger Sampling (ACS) directs later assessments toward candidates that could still become top-ranked. AGE then fuses the candidate-stage relevance estimate with query-stage CLIP similarity. Across four standard ZS-CIR benchmarks, AGE delivers consistently strong retrieval performance, matching or surpassing prior methods while using a single open-source MLLM without task-specific training. 

---
