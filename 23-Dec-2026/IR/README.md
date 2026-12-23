# Personalized Flow Matching with Dual Preference Dynamics for Sequential Recommendation 

**Authors**: Chengkai Liu, Jianling Wang, Kai Yin, Lingfeng Shi, James Caverlee  

**Link**: [PDF](https://arxiv.org/pdf/2612.37739)  

**Abstract**: Generative models have shown strong promise in sequential recommendation by casting next-item prediction as transporting a probability distribution toward the target item, offering richer expressiveness than discriminative recommenders. However, most existing generative recommenders share two limitations. First, they start generation from random noise, discarding the rich context in the user's history. Second, they model diverse user behaviors with a single generative flow, entangling two conflicting preference dynamics: stable long-term preferences and volatile short-term interests. We propose PMFlow, a Personalized Multi-Flow matching framework for sequential recommendation that addresses both issues. PMFlow initializes generation from a Personalized Prior derived from the user's history, which shortens the flow trajectory, and models these dual preference dynamics with a Multi-Flow Architecture: a Global Preference Flow for long-term taste and an Instant Interest Flow for immediate, context-driven transitions. Fusing the two flows at inference balances historical consistency with immediate context. Experiments on four benchmark datasets show that PMFlow consistently outperforms state-of-the-art discriminative, diffusion-based, and flow-based baselines. 

---
# Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors 

**Authors**: Seth Ockerman, Nathan LeRoy, Athos Georgiou, Marco Vasquez, Seth Wolfgang, Kyle Chard, Matthieu Dorier, Ian Foster, Amal Gueroudji, Robert Latham, Tanwi Mallick, Alexis Musaelyan, Brian O'Grady, Song Young Oh, Robert Ross, Robert Underwood, Shivaram Venkataraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.37646)  

**Abstract**: Vector database (VDB) benchmarks have not kept pace with the scale and complexity of modern retrieval workloads. Many lack filtered, sparse, or multi-vector retrieval; payloads and metadata; and ground-truth results for recall evaluation. Constructing more representative benchmarks, however, is challenging. Embedding generation must scale across diverse models and frameworks, while nearest-neighbor search (NN-search) must process billions of vectors that exceed the storage capacity of a single node. To address these needs, we present Supernova, an open-source toolkit for distributed embedding generation and scalable NN-search. Using Supernova, we release three benchmarks, including Qdrant-FineWeb-10B (Q-FineWeb-10B), a 50+ TiB benchmark with 10 billion dense and 10 billion sparse vectors alongside FineWeb text and metadata. Across dense, sparse, multi-vector, and filtered search, Supernova matches or exceeds existing baselines, outperforming FAISS's and cuVS's dense search by up to 2.17x and 3.65x, respectively. Furthermore, we compute exact ground truth for 120,000 dense, sparse, and filtered queries over Q-FineWeb-10B in 41.6 minutes using 20 EC2 instances for only $32.41. Together, these results establish Supernova as a practical tool for large-scale benchmark generation and a high-performance baseline for exact search across diverse retrieval workloads. 

---
# BR-Tax-Law: A Test Collection for Statutory Article Retrieval in Brazilian Portuguese 

**Authors**: Jayr Pereira, Eduardo Seiti de Oliveira, Roberto Lotufo, Leandro Carísio Fernandes  

**Link**: [PDF](https://arxiv.org/pdf/2612.37623)  

**Abstract**: We introduce BR-Tax-Law, a test collection for retrieving statutory articles in response to Brazilian Portuguese tax questions. It connects questions from the Federal Revenue Service's official guidance to a corpus of complete legal articles, using citation-derived question-article pairs for relevance assessment. The collection provides three primary qrels configurations: binary source citations, graded automatic judgments, and automatic judgments calibrated against a stratified human review. Supplementary human annotations support analysis of contextual usefulness and direct answer support. We characterize the collection through annotator agreement, probability calibration, judgment stability, and retrieval experiments with BM25 and nine embedding models. The seven highest-ranked systems retain their nDCG@10 order across the three qrels configurations, indicating that the relative ordering of the leading systems is stable across these judgment choices. Calibration improves event probability estimates but does not consistently improve agreement on relevance grades. BR-Tax-Law provides a resource for evaluating article-level legal retrieval in Portuguese and studying the effects of alternative relevance judgments. 

---
# Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism 

**Authors**: Yahya Momtaz, Massimo Brescia, Adriano Ettari  

**Link**: [PDF](https://arxiv.org/pdf/2612.37218)  

**Abstract**: Retrieval-Augmented Generation (RAG) systems are increasingly deployed in production environments; however, systematic methods for testing their reliability remain underdeveloped. This work adapts mutation testing to RAG pipelines by defining a set of operators across four stages: retrieval, context assembly, generation configuration, and query formulation. The approach is evaluated on a deployed heritage RAG system encompassing a multilingual collection of 15th-century incunabula, utilizing multiple independent large language model (LLM) judges and validation across two generator models. The results indicate that retrieval and context mutations primarily degrade relevance while preserving faithfulness, whereas removal of the grounding instruction leads to substantial hallucination, with the stronger generator exhibiting increased hallucination. Introduction of a novel adversarial context operator demonstrates that the LLM relies on retrieved context rather than parametric knowledge within this specialized domain. Statistical testing confirms significance for generation mutations and non-significance for all retrieval mutations. The proposed operators are system-agnostic and applicable to any RAG pipeline. 

---
# B2B-Parts-Rec: A Novel Dataset to Study Business-to-Business Recommendation Problems 

**Authors**: Francesca Stefano, Francesco Zanichelli, Dietmar Jannach  

**Link**: [PDF](https://arxiv.org/pdf/2612.36801)  

**Abstract**: Recommender systems (RS) research is dominated almost entirely by Business-to-Consumer (B2C) benchmarks, such as e-commerce and media streaming, partly because of the wide availability of public datasets in these domains. The Business-to-Business (B2B) domain remains comparatively unexplored, largely because inter-and intra-company transactional data are highly proprietary and no comparable public datasets exist. To support the development of RS tailored to the B2B setting, we introduce B2B-Parts-Rec, the first publicly available large-scale dataset of real-world B2B industrial procurement transactions, comprising 24,512 orders with 285,919 order lines collected over six years from a global network of industrial companies operating in the food and beverage manufacturing sector. After a rigorous anonymization process, we release an analysis pipeline that characterizes the domain's distinctive statistical properties, including a strong popularity skew, marked seasonality, and a pronounced dominance of repeat purchases over item discovery. Furthermore, we provide a reproducible evaluation framework for sequential recommendation models, including a repeat-aware baseline, considering two complementary evaluation protocols. To demonstrate that our dataset indeed contains features suitable for designing novel B2B recommendation models, we conduct experiments with a two-stage hybrid re-ranking approach, FASER (Feature-Augmented Sequential Ranking). FASER combines SASRec with LightGBM and serves as a proof of concept showing that explicitly encoding B2B-specific contextual features, such as machine compatibility and purchase recency, can lead to marked performance gains over existing sequential baselines. All code is publicly available at this https URL, and the dataset is archived on Zenodo at this https URL. 

---
# Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs 

**Authors**: Elham Ghanbari, Ashkan Panahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.36729)  

**Abstract**: Despite advances in retrieval-augmented reasoning through reinforcement learning (RL), it remains unclear when and why language models struggle with multi-step reasoning. We study this issue using a graph-based mathematical framework, in which a language model (LM) identifies valid reasoning steps by using statements as nodes and correct links as edges. We present a key theoretical result suggesting that such LMs are capable of internally identifying long reasoning chains. However, without multi-step reasoning, their confidence (margin) in distinguishing true from false links decreases as chains grow longer, making long-range dependencies increasingly error-prone. Motivated by this analysis, we develop theoretical principles for multi-step reasoning that break long chains into shorter segments with larger training margins. We instantiate these principles in PHyRR (Plan-Conditioned Hypergraph Retrieval-Reasoning), a RL framework for question answering (QA). PHyRR first decomposes queries into smaller sub-goals during planning, then performs hypergraph retrieval and reasoning adaptively based on the resulting plan. Its RL rewards further encourage reasoning steps that are theoretically predicted to be more effective. Experiments confirm the predicted margin behavior and show that PHyRR outperforms baselines across four QA benchmarks, with the largest improvements on multi-hop reasoning tasks. 

---
# Rank-Preserving Pruning and the Limits of Aggregate SLOs in Deadline-Constrained Multi-Evidence Retrieval 

**Authors**: Lin Huang, Yujuan Tan, Weisheng Li, Lixiang Zeng, Kun Yang, Suihan Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.36494)  

**Abstract**: A retrieval service can meet its latency and rejection targets while delivering no complete evidence to requests that arrive with little time left. We study this failure under a 500-millisecond client deadline. Our service removes redundant candidate transfers and bounds the support that cross-model evidence can contribute to a two-stage ranking. We prove when both operations preserve the ordered output. We then derive sharp bounds on the timely delivery that aggregate service objectives imply for a cohort and use client receipts to audit completed windows. A deadline-aware controller tests whether the displaced requests can still finish under a local service forecast. In paired HTTP replays of 1,200 historical automotive questions, pruning increases timely complete deliveries by 8.25 and 8.53 per second in two controlled experiments. Under a controlled delay affecting four percent of offers, the controller raises timely evidence delivery in that cohort from 37.51 to 95.36 percent relative to a remaining-time gate. A follow-up comparison finds no significant incremental benefit over simpler deadline scheduling with adaptive capacity. A two-hour run further shows how aligned monitoring windows conceal tail violations. These results separate ranking fidelity, admission losses, and the limits of service assurances. 

---
# lit-acquisition: An Open Multi-source Multilingual Biomedical Literature Acquisition System and Multi-Truth Coverage Study 

**Authors**: Zhengshuai Yang, Changyun Li, Guihu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.36477)  

**Abstract**: Variant classification in clinical genetics (e.g., ACMG/AMP) requires assembling evidence scattered across publisher databases, preprint servers, regional archives, and non-English journals. We present lit-acquisition, an open-source pipeline unifying 18+ providers behind one acquisition interface with LLM-based cross-lingual query translation, language-aware routing, citation-graph traversal, and open-access-aware full-text retrieval. We evaluate three complementary truths on 43 clinical variants: a heuristic reference set (822 papers), a pooled 10-system expansion (1,135 papers), and 3,275 ClinVar submitter citations across 36 variants. Under a 100-candidate budget, nested ablation, and Holm-corrected tests, the pipeline raises PubMed-only set recall from 0.269 to 0.467 (+0.198, 95% CI [+0.123, +0.269], p_Holm=0.0002) on the frozen set and 0.262 to 0.447 (+0.184, p_Holm=0.0003) on the pooled expansion, driven by multi-source federation. Cross-lingual routing recovers 34 of 38 German/French papers, versus at most one for PubMed, PubTator 3.0, LitVar 2.0, and all baselines. Deconfounding and independent validation yield three lessons. Lexical ranking leads on the title-heuristic set (Recall@20 0.218 vs. 0.152, p_Holm=9.9e-4), whereas MedCPT leads on ClinVar truth (0.0232 vs. 0.0127, p_Holm=0.042). Variant-normalized LitVar 2.0 (0.097) outperforms our multilingual pipeline (0.021, p_Holm=1.5e-4), due to six-language dilution; composing English federation with LitVar 2.0 lifts ClinVar recall to 0.149 (+0.053, p_Holm=2.1e-7). The LLM relevance gate has 96.7% pass-through, while reranker-based citation gating eliminates precision dilution (p_Holm<1e-4). We release the toolkit, raw lists, and analysis scripts. 

---
# Scale-aware Identifiers for Generative Recommendation 

**Authors**: Peiyao Xiao, Juan Zha, Zheng Li, Huiyuan Chen, Chaosheng Dong, Xiaoyu Lu, Kaiyi Ji, Haiyang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36146)  

**Abstract**: Generative recommendation predicts the next item by autoregressively generating its semantic identifier (SID), making SID construction critical to recommendation performance. Existing hierarchical SID methods commonly use residual quantization (RQ), where each level selects a codeword and directly subtracts it from the residual. This update ignores the projection magnitude along the selected codeword and can produce non-orthogonal, non-minimum-norm residuals, leading to redundant decomposition across levels. Therefore, we propose Scale-aware Residual Quantization (SRQ), which computes projection magnitudes and subtracts the selected codeword with its corresponding scale, yielding an orthogonal, minimum-norm residual. To use the continuous magnitudes for autoregressive generation, we discretize them into quantile-based magnitude tokens. Together with codeword tokens, they form Scale-aware Identifiers for Generative Recommendation (SIGER). Moreover, SIGER can be integrated into two-stage training, unified tokenizer-recommender training, and LLM-based post-training. Analysis shows that SIGER improves residual orthogonality and codebook utilization, reducing SID collision from $5.26\%$ to $2.99\%$ with codeword tokens alone and to $0.04\%$ with $128$ magnitude bins. These identifier-level improvements translate into stronger recommendation performance: SIGER improves two-stage baselines by up to $9.6\%$ Recall@5 and $9.9\%$ NDCG@5, improves over unified baselines by up to $2.4\%$ NDCG@5 on Beauty and $8.0\%$ Recall@10 on Pet, and achieves the best performance on Office in the LLM-based setting. Further ablations on 2-level and code-only variants show that SIGER encodes semantic information more compactly and demonstrate the effectiveness of scale-aware decomposition. 

---
# Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1 

**Authors**: Anpu Li, Wenlan Wei, Wenhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.36112)  

**Abstract**: Rank-R1 trains Setwise LLM rerankers with Group Relative Policy Optimization (GRPO) so that they reason before selecting the most relevant document. Its authors report that GRPO training matches supervised fine-tuning (SFT) in-domain with a fraction of the training data, and that it generalises better to reasoning-intensive retrieval, with a 14B model surpassing a GPT-4-based listwise reranker on BRIGHT. We replicate these experiments with the released code and checkpoints on a single 24 GB consumer GPU, examine sources of variation that the original study does not report (document order inside comparisons, code revisions, inference-server defaults, first-stage settings), and test whether the conclusions carry over to two benchmarks released after the original work: TEMPO (temporal reasoning) and RECOR (conversational reasoning). The GRPO-SFT comparisons behind both claims reproduce: in-domain, the released checkpoints are within .03 nDCG@10 of each other, and on BRIGHT the 14B GRPO model improves on SFT by .040 (reported: .038), although the original's own zero-shot results attribute only a third of this gap to RL training. Which of the two leads in-domain at 7B changes with the shuffle seed and between the two published versions of the paper; with 43 and 54 test queries, such differences remain unresolved even over ten seeds. On the new benchmarks, GRPO shows no advantage over SFT on temporal queries or on RECOR's new conversational domains; its advantage is confined to RECOR's BRIGHT-derived domains, where the SFT model falls below BM25 and often falls back to the first-shown document. 

---
# Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling 

**Authors**: Hao Xu, Siyun Wang, Yuqing Pan, Harshal Chaudhari, Kailin Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.35836)  

**Abstract**: Inspiring new shopping interests while improving engagement with active missions is important for customer lifetime value and business growth on e-commerce platforms. While recent practices increasingly rely on complex sequential ranking architectures to model evolving buyer interests, the serving cost and latency overhead can limit deployment at scale. We present a lightweight modeling approach, which improves both objectives simultaneously without expensive sequential components. Specifically, we propose MINT, a Mission-aware Interest Network with Temporal attention. MINT builds on the computational efficiency of Deep Interest Network (DIN), while introducing four elements for dual-mission modeling: 1) taxonomy-level multi-head interest representation to capture diverse user interests, 2) time-aware interest evolution through recency embeddings, 3) parallel interest towers over heterogeneous user activity histories, and 4) gated active and new mission engagement tasks.
MINT has been evaluated through both offline and online experiments, and subsequently deployed into production. It increases both active and new mission engagement metrics. Alongside the performance gains, MINT shows comparable serving latency and cost to a baseline wide&deep network with last-N interaction embeddings. Our solution offers practical guidance for e-commerce platforms seeking to improve multi-mission engagement without sacrificing serving efficiency. 

---
# Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks 

**Authors**: Anjishnu Kumar, Rahul Atul Bhope, Piyush Behre, Omar Zia Khan, Ankur Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.35738)  

**Abstract**: A benchmark measures retrieval only if better retrieval changes its score. We test this for the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems, using an evidence ladder that holds the reader fixed and varies only its evidence, from none through dense retrieval and the strongest pipeline we could build to gold passages. We find that most questions no longer measure retrieval quality. On three benchmarks, the strongest pipeline improves on dense retrieval by at most 3.5 F1 for two reader families, and HippoRAG 2 is indistinguishable from its own dense retriever. Questions that explicitly name every entity they need as evidence show no detectable gain from stronger retrieval. Substantial headroom remains for only one structure of question: serial chains in which two or more hops are unnamed and cannot be shortcut from the question, or in which the question implies a relation it does not state. Most published gaps between leading systems on the saturated benchmarks are too small for 1,000-question test sets to detect reliably. Future benchmarks will therefore need to become challenge sets built around this structure, and comparisons between systems will need to weigh dimensions beyond accuracy, such as compute cost and latency. 

---
# HAT-RAG: A Hierarchical Agentic Retrieval-Augmented Generation Framework for Reliable Industrial Knowledge Question Answering 

**Authors**: Hanqi Su, Chenrui Fan, Jay Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.37492)  

**Abstract**: In modern manufacturing and industrial environments, engineers frequently need to consult large collections of technical documents to resolve domain-specific problems. This process demands significant time and expertise, becoming a major bottleneck for operational efficiency and workforce training. While large language models (LLMs) offer a promising interface for knowledge access, they often underperform on specialized industrial queries, cannot access external and proprietary domain-specific knowledge, and are prone to hallucination. These limitations highlight the need for personalized industrial knowledge systems that can effectively organize heterogeneous technical documents and deliver reliable, evidence-grounded answers. To this end, we propose HAT-RAG, a hierarchical agentic retrieval-augmented generation (RAG) framework that transforms unstructured document collections into a queryable knowledge base for industrial question answering (QA). It coordinates four specialized LLM agents to progressively organize documents, interpret queries, retrieve relevant content through coarse-to-fine filtering, and synthesize verified answers via iterative reasoning with cross-document evidence accumulation. The framework requires no additional model training or fine-tuning, facilitating its adaptation to different industrial knowledge domains. To support quantitative assessment of system reliability, an LLM-driven benchmark generation pipeline is developed for automated quality assessment with human-in-the-loop refinement. Experimental results on two complementary benchmarks, IndustrialQA covering diverse industrial systems and BioPrintQA focusing on 3D bioprinting, demonstrate that HAT-RAG outperforms existing RAG baselines, achieving accuracies of 96.00% and 87.65% and precisions of 97.06% and 92.25%, respectively. 

---
# MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters 

**Authors**: Dongxu Yang, Yuyu Luo, Youmin Chen, Ying Zhao, Xiaojian Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.37124)  

**Abstract**: Agentic retrieval-augmented generation (RAG) often assigns retrieval, reranking, and search planning to separate models. We ask how far these stages can specialize through their inputs and computational depth while sharing one set of weights. In multi-hop search, the agent's current query often names the entity that connects a passage to the original question. On identical candidate sets from later hops in MuSiQue, a 12-layer reranker given both the question and the query outperforms a 32-layer reranker given the question alone (54.0% vs. 50.0% recall@10 on previously uncited evidence). Masking that entity drops the 12-layer score to 43.5%. A shallow filter lets us rescore just 20 of 100 passages at full depth, cutting reranking time by 26% at similar final recall. We test parameter sharing in MAG, which uses the first four layers of one 4B model for retrieval, twelve for filtering, and all 32 for rescoring and planning. MAG achieves 94.85% final recall@10 on MuSiQue. Training separate task adapters improves test recall by 0.7 percentage points but raises peak GPU memory from 13.7 to 20.9 GB when the adapters are merged for inference. 

---
# Scandalous: Characterizing Knowing Error in Football Decisions 

**Authors**: Meisam Mohammady  

**Link**: [PDF](https://arxiv.org/pdf/2612.37045)  

**Abstract**: Scandalous characterizes the probability that an incorrect officiating action was taken with knowledge of the required correct action. With mistake probability $e>0$ and a same-scope actual-knowledge floor $\kappa$, the sharp lower bound on knowledge conditional on mistake is $\max\{0,1-(1-\kappa)/e\}$. Our Scandalous Certification Theorem composes valid verdict, reference-reliability and knowledge guarantees without assuming independence between their validity events. A worked Arsenal--Manchester City case gives an exact conditional incident-score interval of $[82.70,92.70]$ under declared reviewer, phase and knowledge assumptions, and a separately reported public-evidence index. A three-season benchmark links all 1,140 Premier League fixtures to 159 public decision questions, 290 audience polls and 18 detailed cases with 42 attributed person--target records. The focal incident shares the highest strict commentary index with seven historical cases, illustrating both strong opposition and the limits of unanimity. Separate referee data yield AUC 0.832 and 24.8\% error capture at a 10\% audit budget. Four exact synthetic ablations isolate reference error, probe validity, transport and observation dependence: valid procedures remain below their 5\% false-certificate budget, whereas treating replicated records as independent raises false certificates from 1.59\% to 26.42\%. The evidence supports observable audit fidelity and conditional mathematical soundness; actual knowledge remains unmeasured in the public match records. 

---
# The Reliability Horizon: A Temporal Stress Test for Forecast Recalibration 

**Authors**: Adarsh Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.37000)  

**Abstract**: Recalibration that helps retrospectively can fail once deployed. We introduce the reliability horizon, a deployment protocol that requires a calibration gain to survive three checks: a balanced audit across lead times, utility guardrails, and independent temporal validation. On 1,481 resolved Polymarket markets, including 633 observed at every horizon, calibration shows no detected degradation from one day to six months. Metaculus shows the same pattern. Kalshi degrades sharply with horizon, and the protocol returns recalibrate, with the gain persisting on later events. For nine language-model forecasters, small retrospective ensemble gains fail multiplicity correction and are not confirmed on 111 later events or 312 frozen prospective outcomes. The protocol blocks deployment. Smoother Platt and beta maps reduce log-score penalties but do not change this decision. Synthetic controls detect injected defects in 91.7% of runs at the prospective sample size, and power analysis quantifies the effects that remain unresolved. The protocol recalibrates persistent defects that pass temporal and utility checks and leaves forecasts alone when those checks do not establish a benefit. 

---
# Read Grouping and the Capacity of DNA Storage Channels 

**Authors**: Guanjin Qu, Zixin Zhang, Huaming Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36958)  

**Abstract**: We study how read grouping affects the capacity of DNA storage channels. The pooled decoder observes an unordered multiset of reads. The grouped decoder also knows which reads come from the same strand. Neither decoder knows the strand indices. We first consider a discrete memoryless read channel with independent and identically distributed read counts of finite mean. We determine the grouped and pooled capacities as the number of strands $M$ and the strand length $L$ tend to infinity with $(\log_2 M)/L\to r<\infty$. For a fixed input distribution, we bound the contribution of each read count to the pooled rate in two ways. A random coding argument shows that joint decoding without prior clustering achieves the expected minimum of the two bounds. Maximizing this expectation over the input distribution gives the pooled capacity. Grouping can strictly increase capacity even when both capacities are positive. Let $c_j$ denote the capacity with $j$ conditionally independent reads per input symbol. If $c_j>c_1$ for some $j$ that occurs with positive probability, the grouping gain is positive on a single open interval. Its unique maximum occurs at $r=c_1$, where the pooled capacity vanishes. If no such $j$ exists, the capacities coincide for all $r$. We extend the capacity formulas to channels with synchronization errors. At equal mean coverage, independent Poisson sampling and a fixed number of uniform draws with replacement give the same capacity. We identify the rate intervals on which fixing the total strictly increases the optimal error exponent below capacity and the optimal correct-decoding exponent~above~capacity. 

---
# HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval 

**Authors**: Shuning Tang, Wei Peng, Xu Liu, Tingsong Jiang, Yang Yang, Benrong Zhang, Peng Wu, Wen Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.36907)  

**Abstract**: Multi-hop question answering (QA) requires large language models to combine evidence from multiple passages. Graph-based retrieval-augmented generation (GraphRAG) links passages through entities and retrieves evidence using graph algorithms such as Personalized PageRank (PPR). However, iterative PPR repeatedly updates passage and entity scores, increasing online retrieval cost. To identify which evidence benefits most from graph propagation, we compare coverage across retrieval methods: graph propagation provides greater gains for evidence whose retrieval depends on intermediate answers, while dense retrieval already covers most evidence for initial reasoning steps at low cost. These complementary strengths motivate dense passage seeding followed by efficient passage-to-passage propagation. We therefore propose HighwayRAG, which compiles entity-mediated PPR walks offline into weighted passage highways. Each highway aggregates multi-step walk contributions, allowing a small, fixed number of online passage-level propagation steps without updating intermediate entities. Finally, candidates from graph propagation, dense retrieval, and lexical retrieval are fused for complementary evidence coverage. Controlled experiments on MuSiQue show a 13.3-fold propagation-module speedup over original-graph PPR with nearly unchanged coverage. Across three multi-hop QA benchmarks, HighwayRAG achieves leading retrieval and answer quality while accelerating retrieval. This efficiency advantage persists on a larger corpus pooling passages from all three benchmarks, with over $550\times$ faster retrieval than LinearRAG, the fastest competing graph-based baseline. 

---
# Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks 

**Authors**: Yawar Azad  

**Link**: [PDF](https://arxiv.org/pdf/2612.36692)  

**Abstract**: Graph-based retrieval for multi-hop question answering often builds entity graphs with large language models (LLMs). We ask which components of an LLM-free passage-entity graph, built from named-entity mentions and walked with personalized PageRank from dense seeds, improve retrieval. We tested topic-conditioned co-occurrence nulls for edge selection in simplified all-null synthetic corpora at a nominal false-discovery rate (FDR) of 0.10. After tuning on 3,000 previously evaluated questions, we fixed the configuration, recorded its cryptographic hash and ran it once on 3,000 new questions from the 2WikiMultiHopQA, HotpotQA and MuSiQue development splits. A transfer test used MultiHop-RAG news, whose passages are not titled by entities. The nulls failed to control the FDR when plugged in (0.33), when the number of topics was misspecified (0.18-0.22) and when documents were duplicated (0.95). The walk raised macro Recall@5 from 70.3 to 80.4 (+10.08 points, 95% CI [9.23, 10.92]), with gains on every dataset; a dense-BM25 hybrid and LinearRAG, run afterwards, both trailed it. Title anchoring, which links an entity mention to the passage titled by that entity, added 4.27 points, whereas entity-entity edges changed Recall@5 by a negligible -0.16 points. With a 7B open reader, exact match rose from 34.2 to 40.6. On news, the walk changed Recall@5 by -3.32 points and BM25 was strongest. LLM-free entity walks help on entity-titled corpora, through both the walk and title anchors, but are not a general addition to dense retrieval. 

---
# BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking 

**Authors**: Yixin Qin, Shi-Zhe Chen, Zhiqi Yu, Siyuan Cheng, Jinwen Luo, Zheng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.36574)  

**Abstract**: Pointwise neural rerankers are widely deployed for their O(N) inference efficiency, yet learning them effectively involves balancing within-query discrimination against cross-query score consistency. Hard pointwise targets discard distinctions between relevance grades, whereas listwise ranking objectives are shift-invariant and lack an absolute anchor, leading to cross-query scale drift that degrades global thresholding. We propose BandRank, an interval-anchored ListMLE training framework. BandRank couples ListMLE with a smooth two-sided softplus penalty defined over query-shared score bands, encouraging predictions to remain within grade-specific intervals while ListMLE governs the relative ordering. To evaluate cross-query score reliability, we examine threshold transfer using transferred balanced accuracy (this http URL) under frozen validation cuts. On the MultiVENT 2.0 video benchmark, BandRank improves on the previous state of the art by 7.6 points in nDCG@5 and 5.1 points in Recall@5, while improving lower-boundary tr.,BA over a controlled pointwise BCE baseline by 2.1 points on verified judged negatives (70.4% vs. 68.3%) and by 6.1 points in full-pool candidate filtering under an unjudged-as-negative proxy (85.6% vs. 79.5%). Furthermore, BandRank transfers thresholds stably even under calibration-data scarcity, and the same objective and band layout carry over to visual document (MMDocIR) and text passage (TREC DL) reranking. Code is available at this https URL 

---
# Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks 

**Authors**: Guangyuan Dong, Jiaxin Zhang, Zihao Li, Fei Shen, Sami Dhahbi, Bouthaina Dammak, Yu Wang, Lei Liu, Zepeng Chen, Xuehao Zhou, Zhen Tian, Yizhen Li, Bingchen Liu, Zhengshan Wang, Han Sai  

**Link**: [PDF](https://arxiv.org/pdf/2612.36485)  

**Abstract**: Visual sensing in the Internet of Things runs through retrieval: a frozen vision-language embedding recalls candidate camera frames for a text query or an automatic alert, and a reranker orders them. The reranker confuses images that share a scene and differ in one relation, and mistakes a change of illumination, camera, or sensor for a change of event, because a dense similarity sums evidence over every embedding coordinate and the environment occupies more of them than the event. We propose CoMPASS, a reranker trained with paired interventions: environment twins, from synchronized cameras and validated image edits, hold the event fixed and change the environment; event twins do the reverse. Two twin objectives supply the robustness to environment shift, prototype-routed sparse supports make the scorer cacheable and enlarge that robustness, and an interventional margin with deferral turns the score into an alert decision solved as a constrained programme. Across traffic and multiview camera networks with held-out colour and thermal cameras, other sites, real adverse weather, and million-frame galleries, CoMPASS gains most where the environment shifts: at thresholds fixed on validation it lowers the false-alert rate on shifted cameras from 22.3% to 13.5%, at 46 ms per query from an 8 KB cache on a Jetson Orin NX. Applied unchanged to cervical cytology, where stain and optics stand in for weather and sensor, the recipe transfers across datasets. 

---
# Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds 

**Authors**: Zongye Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36181)  

**Abstract**: Retrieval for retrieval-augmented generation is tuned with metrics like recall and nDCG, under which adding a relevant passage never lowers a list's score. We test whether this holds for the large language model that reads the passages. On questions from NQ and TriviaQA that a model cannot answer alone, we give it a passage that leads to the correct answer, with filler text. We then replace the filler with a second relevant passage of the same length, which also leads to that answer, but less strongly. In all ten open-weight models (1.5B to 72B parameters), this lowers the odds of that answer. In their outputs, the models combine the evidence of the two passages as a weighted average that leans on the stronger one, not as a sum. Yet in a list of ten with irrelevant passages, the same passage raises the odds. What a passage contributes depends on the rest of the list. 

---
# TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval 

**Authors**: Yu-Shu Chen, Yu-Jung Liang, Pengtao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.36145)  

**Abstract**: LLM agents must deliver relevant evidence from growing interaction histories within limited reader contexts. Preserved interactions can still be excluded during retrieval and context selection. TagGraph preserves source interactions and indexes them with grounded hierarchical Who, What, When, Where, Why, and Extra tags. Explicit candidate admission, ranking, and whole-body packing make evidence selection inspectable. Matched retrieval comparisons use frozen Qwen- and provisional Gemma-ingested LongMemEval-S-cleaned memories; some evaluation questions had informed earlier filter development. On 325 Qwen-ingested questions, TagGraph achieves 84.62% QA accuracy versus 76.62% for BM25, 74.46% for MiniLM dense retrieval, and 81.85% for hybrid. Baselines search the same notes with tags+body under a shared GPT-4.1-mini reader, judge, and context policy; mean source-body contexts are 5.8-6.0K tokens. Paired intervals support gains over BM25 and dense retrieval; the hybrid QA difference remains uncertain. Complete-evidence retrieval at top-12 improves over hybrid in both ingestion conditions. Tag-augmentation and all-notes controls support useful vocabulary and ordering signals; a vocabulary-preserving flat index reproduces candidate sets, while ancestor tag context helps ranking under some conditions. Most inspected LoCoMo failures occur after admission; historical ATANT traces identify blocked recovery. These results establish an evaluated memory-retrieval pipeline whose stage outputs connect performance to inspectable evidence-selection decisions. 

---
# The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation 

**Authors**: Suchitra Roy, Suprio Ray  

**Link**: [PDF](https://arxiv.org/pdf/2612.35915)  

**Abstract**: The ever-growing volumes of unstructured data, often associated with different modalities, necessitate efficient management of such data. Traditional relational databases are not well-suited for managing and querying multi-modal unstructured data. Advances in Large Language Model (LLM) have ushered in a new paradigm that enables natural language processing tasks on unstructured text. Since LLMs are susceptible to `hallucination', Retrieval Augmented Generation (RAG) guided by vector indexes has emerged as a key enabler for LLM oriented data analysis. Consequently, several specialized vector database systems have been proposed. However, maintaining different data systems for different data tasks is fraught with challenges. A unified vector-relational database can offer the best of both worlds and hence may be preferable over custom solutions. Although vector-relational databases, based on vector extensions, have been introduced recently, their functionalities and performance vary widely. Recent innovations in LLMs technology have led to Vision-Language Models (VLMs) that can incorporate visual inputs. This has opened up new possibilities for analyzing multimedia data, besides text, through multi-modal retrieval. In this paper, we present a multi-faceted and systematic experimental evaluation of VLM supported multi-modal RAG search with two open-source vector-relational databases. For our experimental analysis, we utilize an AI-assisted personalized nutrition application that we have developed, as well as a synthetic dataset with different data volumes to evaluate the scalability. Our study reveals several interesting findings and a few issues with existing systems, and it points to some future research directions. 

---
# Towards a Broad View on Meaningful Data Context for Agentic AI 

**Authors**: Ralph Foorthuis  

**Link**: [PDF](https://arxiv.org/pdf/2612.35735)  

**Abstract**: Large Language Models have introduced powerful capabilities for developing AI agents that are able to reason and operate autonomously. However, they also come with non-deterministic, unpredictable and hallucinatory behavior and do not have knowledge of the specific data sources or of other characteristics of the organizational setting. This study introduces a broad perspective on meaningful data-related context that grounds AI agents in the setting they operate in. The theoretical view features three levels of data context, namely 1) raw data, 2) metadata and prepped data, and 3) contextualized data. In addition, three context management patterns are introduced, i.e. the top-down, bottom-up and self-managed patterns. 

---
# From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review 

**Authors**: Geir Thore Berge, Tor Oddbjørn Tveit  

**Link**: [PDF](https://arxiv.org/pdf/2612.35723)  

**Abstract**: Evaluating patient-safety incident reports requires clinical reviewers to search electronic health records that often contain hundreds, and occasionally thousands, of free-text notes. While our earlier concept-search system relied on manually engineered vocabularies and deterministic rules that do not scale to open-ended review, this preliminary study evaluates whether a concise behavioral prompt on local open-weight language models can replace such engineering without data leaving the hospital. We developed an on-premises pipeline that converts incident reports into structured queries, retrieves candidate notes from MIMIC intensive care records via hybrid search, applies whole-document relevance filtering using an ensemble of two independently trained models, and extracts supporting evidence strictly as verbatim sentences. Across 21 incident cases (3,411 notes) evaluated against a partially verified, model-generated reference standard via stratified Horvitz-Thompson estimation, the standard configuration achieved 97.2% estimated recall (95% CI 96.7-99.1%; conservative bound 65.7%) and 44.6% precision in 8.4 minutes per case. Evaluating full documents rather than excerpts increased recall from 73.6% to 83.9%, and combining two distinct model families raised it to 97.2%, whereas note-type-specific rules cut recall by ~40 percentage points. Automated case verdicts agreed with clinician consensus in 17 of 21 cases ($\kappa = 0.39$), though the small sample limits definitive conclusions. Local open-weight models can enable high-recall, auditable evidence retrieval for open-ended review on premises, though low precision and latency remain unresolved and automated verdicts must serve as unverified suggestions under human oversight. For recurring, predefined clinical concepts, specialized rule-based and hybrid architectures remain faster, more precise, and deterministic. 

---
