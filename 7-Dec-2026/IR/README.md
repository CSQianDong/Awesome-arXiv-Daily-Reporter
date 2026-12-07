# LLM-Enhanced Multi-Hypergraph Diffusion Network for API Recommendation 

**Authors**: Haobing Liu, Haishuo Han, Yanmin Zhu, Yanwei Yu, Ruobing Jiang, Nannan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07840)  

**Abstract**: Web API recommendation aims to identify APIs that satisfy mashup requirements, thereby improving service discovery and composition efficiency. However, achieving accurate API recommendation still faces three main limitations: a semantic gap exists between the outputs of LLMs and the inputs of recommenders; substitutable and complementary relationships are generally not jointly modeled; and repeated message passing may accumulate noisy information (e.g., from description errors and inconsistent terminology) and reduce representation quality. To address these limitations, we propose LeadRec, an LLM-enhanced multi-hypergraph diffusion network. Specifically, an LLM-enhanced vector-quantized representation generation module transforms the representations output by the LLM into recommendation-oriented representations. A multi-view contrastive hypergraph convolution module jointly models high-order substitutable and complementary relationships and aligns different views through contrastive learning. A diffusion refinement module further improves the robustness of API representations to noise perturbations before recommendation. Extensive experiments on the real-world ProgrammableWeb dataset demonstrate that our method outperforms all compared methods. 

---
# BAD: Backtracking Autoregressive Decoding in Generative Recommendation 

**Authors**: Zhe Li, Weiqin Yang, Bohao Wang, Haibo Xing, Tongya Zheng, Zulong Chen, Can Wang, Jiawei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07775)  

**Abstract**: Generative recommendation (GR) represents each item as a sequence of discrete tokens and autoregressively generates the target item token by token. However, because standard autoregressive decoding is strictly forward-only, once an incorrect token is selected, the generation is irreversibly trapped in an erroneous branch, rendering the target item permanently unreachable. Notably, our empirical analysis reveals that over 80\% of samples already go astray at the first token. While equipping decoding with a backtracking mechanism to step back from erroneous tokens is an intuitive remedy, realizing it in GR faces two primary challenges: backtracking probabilities are non-trivial to estimate, and explicit trial-and-error simulation incurs prohibitive latency while being incompatible with existing decoding strategies. To overcome these challenges, we propose \textbf{BAD} (\underline{\textbf{B}}acktracking \underline{\textbf{A}}utoregressive \underline{\textbf{D}}ecoding), a plug-and-play and inference-efficient decoding framework. First, BAD freezes the pretrained backbone and attaches a lightweight backtracking head with $p$-aware reweighting to accurately estimate backtracking probabilities for high-forward-probability erroneous tokens. Second, BAD introduces implicit backtracking by modeling the step-wise backtracking process as a Markov chain and deriving a backtracking-aware forward probability from its closed-form stationary distribution, thereby avoiding sequential simulation while remaining fully compatible with standard decoding strategies such as beam search. Extensive offline evaluations across four datasets and three GR backbones demonstrate that BAD outperforms state-of-the-art baselines by an average of 4.44\% with marginal overhead, and online A/B tests on a large-scale industrial platform confirm significant gains in key business metrics. 

---
# Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks 

**Authors**: Liang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07549)  

**Abstract**: Sequential recommenders already learn from interaction histories. We study how much their rankings improve when candidates familiar to a user and candidates new to that user receive an explicit score adjustment, and when each group benefits from its own scorer. We compare the same baseline architecture with and without one validation-selected adjustment on KuaiLive, Twitch, Yambda, VTuber, and KuaiRec. Each KuaiRec scoring rule also selects its training epoch. Across the five tasks, mean relative gains in test normalized discounted cumulative gain (NDCG) range from 0.9% to 30.7%, with gains at all three seeds on every task. The value of separate scorers depends on the task and the model. On KuaiLive, a shared encoder with a history-aware output layer achieves nearly the same NDCG@20 as two separate scorers with about one quarter of their trainable parameters. On Twitch a different scorer for new streamers improves their ranks, while splitting LiveRec into two models lowers overall NDCG. These comparisons identify a low-cost baseline and show where modeling one group separately pays off. 

---
# ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks 

**Authors**: Zeliang Li, Xiaofen Xing, Kailing Guo, JinChen Tang, Xiangmin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07150)  

**Abstract**: Visual Document Retrieval (VDR) builds retrieval systems by encoding page image into embedding with vision-language models. Existing methods face a fundamental trade-off. Token-level multi-vector models enable fine-grained evidence matching through late interaction, but require substantial storage and incur high retrieval latency. Page-level single-vector models are more efficient, but compress the entire page into a single global representation, causing local evidence to be overlooked. To address this issue, we propose **ChunkingVDR**, a chunk-level multi-vector VDR framework. It first constructs an axial chunk pyramid by partitioning pages along horizontal and vertical reading axes. A lightweight residual alignment adapter then calibrates query and chunk representations through multi-node contrastive learning. Finally, a two-route multi-scale retrieval algorithm aggregates query-relevant evidence across scales. Without costly token-level late interaction, ChunkingVDR enables local-evidence-aware retrieval. Experiments on the ViDoRe v3 benchmark show that ChunkingVDR consistently improves mainstream single-vector backbones, with average gains of $2.10$ and $3.09$ points under the $8$B and $2$B settings, respectively. ChunkingVDR-8B achieves $96\%$ of the retrieval performance of the best token-level multi-vector model while using only $1.99\%$ of its storage and $12.05\%$ of its latency, achieving a better balance between performance and efficiency. 

---
# EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora 

**Authors**: Chuyue Zheng, Xiaodong Yang, Bingkun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07075)  

**Abstract**: EmojiCorpusAnalyzer (ECA) is a local workbench for indexing and retrieving Unicode and platform-native emoji in Chinese social-media corpora. ECA indexes each detected form by its exact surface string, class, and code-point span in the display text. The walkthrough uses two cleaned and masked demonstration corpora of 5,000 Weibo posts and 5,000 RedNote notes. The texts are paired on their counts of formal emoji, which include recognized Unicode sequences and profile-declared platform-native labels. Each corpus contains 3,439 texts with at least one formal emoji and 26,265 formal emoji occurrences. An exact-form query for U+2728 (SPARKLES) returns 766 occurrences in 264 Weibo texts and 527 in 245 RedNote texts. Matching-text counts agree across frequency and concordance, and the collocation anchors preserve the indexed spans. The verification scripts reproduce these checks with the documented corpora, profiles, and query settings. 

---
# E4EL: CRF-Based Efficient Zero-Shot End-to-End Framework for E-Commerce Entity Linking 

**Authors**: Hsiao-Ying Lu, Zeyu Wang, Zhejun Shen, Petar Ristoski  

**Link**: [PDF](https://arxiv.org/pdf/2612.06652)  

**Abstract**: Entity linking is a critical component of query understanding in e-commerce search. For a given user query, entity linking approaches ground mentions to catalog or Knowledge Graph entities, which are used in downstream systems for retrieval, recommendation, and relevance ranking. Prior approaches typically follow two paradigms in general. First, two-stage systems, which employ a bi-encoder to retrieve candidate entities followed by a cross-encoder for disambiguation. While these systems can perform zero-shot entity linking, their reliance on transformer backbones introduce non-trivial inference cost at e-commerce scale. Second, end-to-end generative models, which jointly detect mentions and generate corresponding entity names, but they cannot handle zero-shot entity linking for new inventory items whose names or IDs were unseen during training. To address these challenges, we present a lightweight alternative optimized for real-time e-commerce search. The framework combines a high-recall, low-latency mention and entity candidate detector with a multilayer perceptron trained using a conditional random field as the loss function for candidate disambiguation. The conditional random field refines detector predictions by modeling both mention-level and entity-level coherence, enabling context-aware resolution. Additionally, a graph neural network is trained to produce compact entity embeddings that capture the topological features of the Knowledge Graph, yielding manageable vector representations that encode coherence information. Using eBay's inventory-centric knowledge graphs, we evaluate the method against our current production baseline and show that it achieves higher F1 while maintaining low-latency inference. These results demonstrate that the proposed design enables both accurate and fast performance, making it well-suited for industrial-scale deployment in e-commerce search systems. 

---
# Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP Tool Discovery 

**Authors**: Olympia Saha, Suraj Arulmozhi, Srinivasan Manoharan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06553)  

**Abstract**: Enterprise gateways for the Model Context Protocol (MCP) expose thousands of tools behind one endpoint, so LLM agents must find tools by search. Our earlier work, SCOUT, showed that hybrid sparse and dense retrieval cuts tool-schema tokens by about 99%, but the right tool is often in the candidate list without being first. This paper describes what we added after retrieval in a production gateway fronting 255 MCP servers (205 active, 3,021 tools), evaluated on a 50-query benchmark over a 2,264-tool registry snapshot. First, bounded personalization: an earlier usage boost, on a scale far larger than the gaps between fused ranks, pushed habitual tools above the correct one. Restricting the boost to the retrieval top 20 and capping it at 6% of the best fused score raised Hit@1 from 36% to 74% (20 queries gained, 1 lost; exact McNemar p < 1e-4). Second, an LLM predicate reranker answers one yes/no relevance question per candidate, and its order is fused with the retrieval order by reciprocal rank fusion. It raised Hit@1 from 74% to 86% with no query ranked lower (p = 0.031) at a median added latency of 324 ms. Fusion kept the gain stable across instruction wordings, while the reranker alone varied between 50% and 88%. The same model scanning all 2,264 tools without retrieval reached only 57% expected Hit@1 at about 100 times the tokens. Third, exact-name resolution lets an agent that already knows a tool skip search. Fourth, tool descriptions must stay byte-identical across calls, because clients key permission grants and prompt caches on that text. Fifth, discovery does not depend on sign-in; execute_tool returns a user-scoped sign-in link when needed. Logs of about 29,000 executions by 1,424 people show agents ran the first search result in 52% of executions after a search, and 64% of executions in the overlapping period used exact names rather than search. 

---
# Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments 

**Authors**: Tengfei Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07802)  

**Abstract**: Retrieval evaluations compare systems with one or a few LLM relevance judges, yet intervals that resample only queries hold the judges fixed and measure within-panel precision alone. We construct a reference-pool interval that resamples queries and draws its judge layer from a reference pool that can be kept apart from the test panel. Its target is the system difference under a stated judge pool, here the 33 LLMJudge runs (seven teams) of TREC DL 2023. In pre-specified tests within this pool, with one judge and 10 to 25 queries, the query interval covers the pool difference at 0.84--0.89 and the reference-pool interval at 0.98--0.99. In post hoc analyses with reference judges from other teams or, in TREC DL 2020 and 2019, from other model families, the reference-pool interval covers each collection's pool difference at 0.92--0.97 on average across partitions, with 10 queries drawn without replacement. On those post hoc draws, it covers more often than the query interval at every panel size tested, trading half-width for coverage. Where per-judge labels exist, evaluations should name the judge pool and report a reference-pool interval; per-judge labels released with a collection let later comparisons on the same items draw the judge layer. 

---
# Vision-Language Identity Reranking for Text-to-Image Person Retrieval 

**Authors**: Jiayi Ni, Zac Wang, Cheng-Yen Yang, Sujit Biswas, Zheng Liu, Roopa Prabhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07762)  

**Abstract**: Text-to-image person retrieval (TIPR) searches a gallery for every image of a person described in natural language. A description is written from a single image, so other views of the person may hide some described attributes. Most rerankers, including recent ones built on vision-language models (VLMs), score each candidate independently and can rank such views below look-alikes. Even for a fine-tuned VLM reranker, an oracle that gives every view of the described person its best-matching view's score raises mAP by 10.7-16.1 points. To address this problem, we propose Vision-Language Identity Reranking (VLIR), which jointly learns cross-modal matching and intra-modal identity association within a single VLM. From the same visual tokens, the VLM produces a query-dependent match score and, through a linear head, a query-independent identity embedding. Identity-conditioned pooling then uses these embeddings to propagate the score of the best-matching view to candidates that likely show the same person, while preserving the top-ranked candidate. Since these embeddings are computed offline, we further propose an efficient variant that lets the VLM score only the top candidates and the pooling rank the rest. Experiments on CUHK-PEDES, ICFG-PEDES and RSTPReid show that VLIR surpasses existing methods in R@1 and mAP, including those with ReID-domain pre-training, and its efficient variant can outperform the fine-tuned VLM reranker on all 100 candidates in both metrics at a fraction of its GPU time. 

---
# EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG 

**Authors**: Jigyansha Jeevan Rout, Amlan Anurag  

**Link**: [PDF](https://arxiv.org/pdf/2612.07423)  

**Abstract**: Retrieval-augmented generation is moving onto phones and other edge devices, where the retrieval layer must fit in a small binary, run without a server, and perform well on mobile processors. We present EdgeVDB, an open-source embedded vector database written in C++17 with a single C interface used by Kotlin, Swift and Python bindings. Around an HNSW index it packages lexical (BM25) and structural ranking signals, a rule-based entity graph, an object and relation store, and device-to-device replication, in a 324 KB library. We evaluate the index on real sentence embeddings on four Android devices with processors from two vendors: a flagship (Snapdragon 8 Gen 3) and three mid-range chips. On all four, EdgeVDB is the fastest engine we tested at high recall. Over 57,638 vectors it reaches 0.994 recall@10 at a median of 0.48 ms per query on the flagship and 0.61 to 0.72 ms on the mid-range devices, which is 1.7 to 2.3 times faster than hnswlib and zvec at the same recall, 6 to 12 times faster than an exhaustive scan, and roughly two orders of magnitude faster than sqlite-vec. Two things make this possible. First, we document and quantify a pitfall in HNSW construction that mature libraries avoid but that is easy to introduce: when over-full neighbour lists are trimmed by distance alone, the long-range links kept by diversity-based selection are lost, and on tightly clustered data recall plateaus regardless of search effort. Second, we describe a low-memory incremental way to keep neighbour lists diverse, which costs one byte per node and brings build time back to that of distance-only trimming. We close with design lessons from building for mobile processors, including why quantised (int8) graph traversal does not yet pay off there. 

---
# Interpretable Exercise Recommendation through Stochastic Control 

**Authors**: Liam Cregg, John Lygeros  

**Link**: [PDF](https://arxiv.org/pdf/2612.07250)  

**Abstract**: We study the problem of personalized exercise recommendation to students in an online learning platform. We propose a framework based on partially observed Markov decision processes and item response theory to develop an interpretable model which achieves competitive performance on knowledge tracing benchmarks. A recommender based on a Monte Carlo tree search algorithm is presented. We also demonstrate that our model can be used to identify problematic questions within the question set, providing further utility to instructors. 

---
# Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking 

**Authors**: Jeewoo Yoon, Seong Choi, Jinyoung Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.06892)  

**Abstract**: Retrieval-augmented generation (RAG) has become the standard recipe for knowledge-intensive question answering, and its hardest setting is multi-hop QA, where evidence must be chained across passages. However, the reranker that selects which retrieved passages reach the reader often fails in this setting: standard cross-encoders and listwise LLM rerankers are unstable or even harmful on multi-hop queries. We trace this failure to the query-invisible bridge: a later-hop gold passage is relevant to an intermediate bridge entity rather than to the query surface, so relevance-based rerankers demote or drop gold that is already in the candidate pool; we confirm this diagnosis causally with an oracle bridge-injection probe. To address this issue, we propose Grounded-Bridge Reranking (GBR), a training-free reranker that (i) recovers the bridge entity through a citation-backed reasoning chain in a single LLM call, and (ii) grounds the recovered bridge against the corpus through a named-entity index with a global-frequency gate, promoting the query-invisible gold into the top-5 with no extra LLM call and no graph. Extensive experiments with four retrievers on six benchmarks, covering 7,255 multi-hop, single-hop, and news-domain queries, demonstrate that GBR ranks first on recall@5 in every evaluated retriever x benchmark cell (by up to 15 points over no reranking, with the gain significant on every multi-hop cell) and is never significantly worse than any baseline on F1, while decoding 3.5x fewer tokens than listwise reranking. 

---
# Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents 

**Authors**: Rongsheng Zhang, Ruofan Hu, Weijie Chen, Jiji Tang, Shengyang Xu, Junnan Ren, Tangjie Lv, Tao Jin, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06745)  

**Abstract**: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by DeepSeek-V3.2 on factual recall, insight recall, and overall role-playing response quality. We further analyze construction cost, model choice, memory organization, and retrieval depth. Code and data are publicly available at this https URL. 

---
# Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection 

**Authors**: Claudio Salvatore Arcidiacono, Ryan C. G. Chaves, Roman Y. Enzmann, Georgios Kolovos  

**Link**: [PDF](https://arxiv.org/pdf/2612.06476)  

**Abstract**: Every card payment processed by a payment service provider must be screened for fraud before it is authorized. Many fraud patterns, such as card-testing bursts and identities reused across unrelated cardholders, only emerge from the stream of payments received by a merchant, and are difficult to capture with per-payment engineered features. In this paper, we present Chopper, a transformer-based model that is pre-trained on merchant-level payment sequences and fine-tuned for credit card fraud detection. Chopper alternates attention within and across payments through a small set of summary tokens per payment, and it introduces two components tailored to payment data: 1) a within-sequence rank tokenization that exposes the repetition of high-cardinality identity attributes, such as card numbers, exactly and with a vocabulary independent of their cardinality; and 2) a leakage-free sequence construction that pairs the merchant's recent payments with a fraud-enriched historical context. On an out-of-time month of approximately 5M payments, Chopper improves over a gradient-boosted tree baseline, whose engineered features include more than 300 context features computed over the same sequences, by 105% in PR-AUC, and by 27% in recall and 12% in partial ROC-AUC at 1% false positive rate. 

---
# Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples 

**Authors**: Afshin Sadeghi, Sebastian Schmidt, Sujan Sai Gannamaneni, Michael Mock  

**Link**: [PDF](https://arxiv.org/pdf/2612.06456)  

**Abstract**: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).
We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.
Across AVeriTeC and PubHealth, with three language models, we find a retrieval-binding boundary: symbolic fusion improves accuracy over a strong no-retrieval baseline only when retrieved triples carry directional signal. High neutral-triple rates and, retrospectively, wrong-signed evidence explain when this advantage disappears. 

---
