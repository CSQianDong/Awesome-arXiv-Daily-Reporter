# RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling 

**Authors**: Callin M. Switzer, Juan Pablo De la Cruz Weinstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.35420)  

**Abstract**: An LLM-wiki is a set of cross-referenced topic pages an LLM agent compiles from documents. We tested whether retrieving from an LLM-wiki improves answer quality and lowers query cost. We measured answer quality as claim recall, the fraction of reference facts present in an answer. We attributed each missing fact to its first failing stage among sources, compilation, retrieval, and answer generation. We built wikis from 150 to 600 EnterpriseRAG-Bench documents with Claude Sonnet 4.6 and Qwen3-32B. A file-browsing agent answered 100 single-hop questions from each wiki and its raw sources. Claim recall showed no systematic wiki advantage across corpus sizes. Only two of eight comparisons were significant, and they pointed in opposite directions. Claude Sonnet 4.6 had higher recall on raw sources at 600 documents and Qwen3-32B on the wiki at 150. Qwen3-32B compilation loss grew as inputs exceeded our 16K-token input budget. On multi-hop questions, recall did not differ significantly between wiki and raw sources. Wiki retrieval used about half the query tokens of raw retrieval. However, the one-time cost of compiling the wiki grew superlinearly with corpus size. The attribution method extends to ordered pipelines where one agent treats another's output as ground truth. 

---
# Exploiting Complementary Item Information for Generative Recommendation 

**Authors**: Zhongjin Zhang, Cong Fu, Jiazhi Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.35385)  

**Abstract**: Semantic IDs (SIDs) compress continuous item representations into discrete codes for generative recommendation. However, relying solely on a single SID limits the information available for prediction in two respects: a single SID space struggles to capture diverse item relationships, and quantization obscures fine-grained item information. To address these limitations, we introduce multiple independently constructed SID views to capture different types of item relationships and dense representations to supplement information lost during quantization. Yet richer input information does not necessarily translate into better recommendation performance. We propose CVGR$^2$, a Complementary-View Generative Recommendation and Re-Ranking framework that jointly models multiple SID views through interleaved temporal-view interaction while retaining independent prediction spaces and incorporating dense refinement. Its reranker further exploits multi-view predictions by combining generation evidence with directly learned item-level relevance. In both generation and re-ranking, we observe that joint training may favor readily exploitable signals, limiting the utilization of other complementary pathways. To mitigate this issue, we introduce Learn-Before-Fuse (LBF), a training strategy that first establishes complementary predictive capabilities before introducing more readily exploitable signals for refinement. Extensive controlled experiments demonstrate the benefits of multi-view modeling, dense refinement, history-aware re-ranking, and LBF. Across ten public datasets, CVGR$^2$ improves mean Recall@10 by 23.06% over the strongest baseline. 

---
# From Sessions to Tokens: Pathwise Credit Assignment for Long-Term User Engagement in Generative Recommendation 

**Authors**: Kaifeng Guo, Yu Rong, Yukang Liang, Jingtong Gao, Wenlin Zhang, Xialong Liu, Peng Jiang, Qingpeng Cai, Xiangyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.35210)  

**Abstract**: Optimizing long-term user engagement poses a fundamental credit assignment problem in generative recommendation. Generative recommenders make decisions one token at a time, yet the effects of these decisions unfold over an entire session. Assigning the same credit to every token can therefore reinforce poor decisions on a successful page and penalize useful decisions on a page that performs poorly overall. To this end, we propose Session-to-Token Policy Optimization (S2T-PO), a post-training framework that connects session-level feedback to individual token decisions. Specifically, S2T-PO traces how each token in an item's semantic identifier (SID) contributes to the estimated long-term value of a page. This pathwise credit assignment allows the model to reinforce useful decisions even on less preferred pages while preserving the overall advantage of each page. Compared with the strongest baseline in each setting, S2T-PO improves Total Reward by 2.38%-3.94% on three KuaiSim benchmarks and Exit Page by 1.69%-3.46% on two Agent4Rec benchmarks. In a seven-day A/B test at Kuaishou, Advertiser Value rose by 2.56% for ads in mini-games and 9.36% for ads in the novel reader. Since September 2026, S2T-PO has been fully deployed across multiple advertising scenarios at Kuaishou, serving over 300 million ad retrieval requests per day on advertising inventory with daily ad spend exceeding RMB 10 million. 

---
# Online Retriever Selection from Large Pools under Partial Feedback 

**Authors**: Makbule Gulcin Ozsoy  

**Link**: [PDF](https://arxiv.org/pdf/2612.35104)  

**Abstract**: Retrieval-augmented generation depends on the choice of the retriever, and different retrievers work best for different questions. We study online retriever selection from a large pool, where the method runs one retriever for each question and learns only from the feedback of that retriever. This reduces the retrieval work needed during learning because it does not require outcomes for all candidate retrievers on each training question, but it also makes the feedback sparse. With 360 candidates, each retriever receives only a limited number of direct observations. Our bandit method shares observations across similar questions and, optionally, across similar retrievers. We evaluate our method on 2WikiMultiHopQA, MuSiQue and TriviaQA. Across these datasets, the method reaches higher retrieval recall than the main one-retriever comparison baseline. For answer quality, the gains in exact match and F1 are statistically significant on one dataset, while the results remain comparable on the other two. These findings suggest that selected-retriever feedback can support effective online retriever selection from large pools, although higher recall does not always lead to better answers. Additional experiments show that the learned estimates can also reduce the deployment candidate pool. Retaining 20 of the 360 retrievers after training preserves almost all recall. 

---
# OUKD: A Reproducible Framework and Web Corpus for Higher Education 

**Authors**: Obed D. A. Forkuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.34597)  

**Abstract**: Higher-education websites contain institutional information that is difficult to reuse systematically because it is distributed across heterogeneous sources. The Open University Knowledge Dataset (OUKD) provides a seed-driven acquisition and processing framework and an empirical corpus derived from Ghanaian higher-education websites. Browser-assisted crawling, HTML extraction, table preservation and exact-text deduplication produced 149,457 unique documents containing 59,761,243 words from 217,425 eligible HTML inventory rows. Source references, hashes and audit records support traceability. The retained-source yield was 97.64%, indicating operational feasibility rather than comprehensive coverage or validated extraction accuracy. The corpus supports documentary analysis and institutional information retrieval, subject to access and redistribution conditions. Independent reproduction and extraction-quality assessment remain outstanding. 

---
# DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation 

**Authors**: Yuqi Lu, Jiayuan Ma, Jiajun Sun, Chenrui Wang, Jianrui Shi, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34367)  

**Abstract**: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit assignment over hierarchical decisions along the ground-truth path, while Target-Path Recovery provides additional supervision when Beam Search deviates from the target SID. Extensive experiments on three public Amazon datasets demonstrate that DG-HCA achieves competitive recommendation performance and obtains the best NDCG@10 on all three datasets. Ablation studies further verify the effectiveness of SID-level credit assignment and Target-Path Recovery. These results highlight the importance of aligning reinforcement-learning credit with the structured generation process in reasoning-based generative recommendation. 

---
# MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents 

**Authors**: Ziyi Ni, Wangzi Yao, Zhiyu Pan, Zhiwei Fang, Changping Peng, Ching Law  

**Link**: [PDF](https://arxiv.org/pdf/2612.34311)  

**Abstract**: When a compact user memory discards useful history, improving the downstream recommendation policy cannot directly recover that evidence. We study whether memory facets, instructions about which historical distinctions to retain, are a useful target of recommendation learning. Which historical distinctions are worth preserving depends on the domain, even after matching profile token budget and the total size of banks of domain-specific facets. We introduce MemVista to learn memory facets automatically from recommendation errors. Facets configure evidence extraction and profile synthesis, while the recommendation prompt remains fixed and never receives them. Evaluation covers twelve domains and six backbones. With GLM, MemVista outperforms Facets from pooled errors by 4.4 percentage points and Shuffled facets with matched total storage by 5.8 points. Target-aware diagnosis improves over Adaptive facets w/o correctness by 10.7 percentage points and Adaptive facets w/o target by 9.0 points. Frozen facets also improve direct summarization and an existing hierarchical memory manager without further search. A blinded, length-controlled exchange with strong reference memories directly tests the value of the additional retained evidence. Together, these results establish the empirical value of supervised content selection beyond domain priors, memory architecture, and ranking-policy adaptation. 

---
# UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders 

**Authors**: Mingming Ha, Jianxi Feng, Linxun Chen, Lei Liang, Guanchen Wang, Zhaojie Liu, BaoLin Ye, Xiao Liang, Yanan Niu, Han Li, Wenwu Ou  

**Link**: [PDF](https://arxiv.org/pdf/2612.34300)  

**Abstract**: Ranking models in recommender systems have long been developed along two major directions: feature interaction and sequence modeling. However, they have largely developed independently. This separation makes their joint optimization difficult. The feature interaction module cannot directly perceive the sequence modeling process. Meanwhile, the preceding sequence modeling module may not align with the subsequent feature interactions, which hinders the co-scaling of sequential behaviors and non-sequential features. In this work, using the advantages of UniMixer's unified theoretical framework, we propose UniMixer-V2, which includes a normalized UniMixer (nUniMixer) framework to relax the constraints on the global and local mixing matrices, an nUniMixer-Seq architecture to achieve the co-scaling of feature interaction and sequence modeling within a single module, and a UI-nUniMixer-Seq architecture to share the user-side computation. UniMixer-V2 achieves substantial improvements in both scaling efficiency and performance, where a Dual-Axis Heterogeneous Mixer (DAHM) module is developed to achieve global element-wise feature mixing. Compared with nUniMixer-Seq, UI-nUniMixer-Seq achieves 4-5x higher queries per second (QPS) per machine during online inference serving. Extensive offline and online experiments across diverse tasks and application scenarios demonstrate the superior scalability of UniMixer-V2. In the advertising delivery scenario on Kuaishou, nUniMixer achieves cumulative active days +4.775% without requiring additional GPUs for inference, and in the push notification scenario, nUniMixer-Seq achieves daily active users (DAU) +0.063% with inference resource consumption increasing by only 9%, respectively. 

---
# A Hippocampus-Inspired Node Index for Biomedical RAG: What Helped and What Did Not on a Small, Lexically Strong Benchmark 

**Authors**: Sojung Lucia Kim, Hyungil Lee, Joonmo Ahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.34231)  

**Abstract**: Retrieval-augmented generation (RAG) over biomedical text must find the right passage and show where it came from. Inspired by hippocampal indexing theory, we built a retrieval system over 13.9M chunks (drug labels, trial records, PubMed, PMC) that combines lexical search, a MeSH-anchored concept graph (2.9M nodes, 8.6M edges), personalized PageRank (PPR) spreading, and weighted rank fusion, and that lists the evidence trail of every answer. We ablate it cumulatively on a small, self-built 50-question benchmark (mostly drug, trial and numeric questions, which favor lexical search) whose relevance pool, extended by 548 question-chunk pairs graded by two LLM judges, covers every retrieved top-5 chunk. An in-memory node index ran at about 0.55 of the base time within the same run (probably an overestimate) and changed hit@5 by one question (0.740 vs. 0.760). Adding PPR (with our graph and seeds) lowered hit@5 to 0.600 (0 wins, 8 losses against base). Storing an evidence-chunk pointer on graph edges shrank the extra time PPR added; seeding PPR with one node per query concept recovered half of the loss (0.680), but PPR still did not beat the lexical baseline. A weight sweep shows that graph paths added no recall here and lowered P@5 once their summed fusion weight reached the lexical weight. We report these negative results, which hold for this graph, these seeds and this benchmark, and the limits of our relevance labels. 

---
# DualSpec: Joint Spectral Inversion and Distillation for LLM-enhanced Sequential Recommendation 

**Authors**: Zesheng Li, Yudian Wang, Chengchang Pan, Honggang Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.34193)  

**Abstract**: A detail that varies little across product descriptions can determine what a user chooses next. Sequential recommenders that compress text embeddings before learning from behavior risk losing such details, especially for rare items with few interactions. We introduce DualSpec, which learns directed item relations before compression. A linear teacher uses the same coefficients to predict the next item and reconstruct the original language embeddings. The teacher can rank items directly, but each past item contributes a fixed score at a given position. We distill these scores into a neural student that also learns from observed choices how the influence of an item varies with its context. We test which semantic directions matter by fixing the student's initialization and varying the features available to the teacher. Restricting the teacher to the leading 128 of 3,072 principal components reduces long-tail NDCG@10 by 11.3% on Beauty and 5.4% on Toys. On both datasets, the remaining components alone outperform the leading 128 on rare targets. Across three Amazon categories, combining student and teacher scores improves NDCG@10 by 71.6% to 89.5% over the strongest baseline in each category. The student alone (DualSpec-Lite) retains 84% to 91% of these gains. On Yelp, adding teacher scores improves discovery of unseen items but lowers the ranks of repeat targets. This explains why the student achieves the highest NDCG while the combined model achieves the highest recall. Code is available at this https URL. 

---
# Old Histories, New Catalogs: Diagnosing Target Reachability in Dormant Recommendation 

**Authors**: Jiandong Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.34130)  

**Abstract**: Can reweighting similarity and popularity recover missed purchases after a long absence? We compare each purchased item with the full catalog on centroid similarity, density similarity, and popularity. If ten items dominate it, no strictly increasing fusion of these signals can rank it in the top ten. We call such targets blocked and the rest reachable. For shoppers returning after at least a year, 91.91-93.80% of targets are blocked across three H&M windows with fixed catalogs and pre-return popularity counts. We then study 19,444 held-out September shoppers using completed-window statistics. Of 1,040 reachable targets missed with equal weights on all three signals, 203 enter the top ten under at least one of four alternatives. A single setting chosen on earlier windows yields fewer hits than equal fusion. Updating item representations raises Hit@10 by 0.737 percentage points for kNN-popularity and 0.209 for equal fusion. With pre-return counts, the 95% interval for the equal-fusion gain includes zero. Targets that stay reachable contribute most to the kNN gain, while newly reachable targets contribute most to the equal-fusion gain. Our test identifies misses that require more than a change of weights. 

---
# T-MEM: Version-Aware Evidence Retrieval for Long-Term LLM Agent Memory 

**Authors**: Jinying Xiao, Bin Ji, Jianling Li, Xiaopeng Li, Shasha Li, Xiaodong Liu, Jun Ma, Luxiang Guo, Jie Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34037)  

**Abstract**: Long-term LLM agents must reconstruct a user's current state from interaction histories containing information that evolves over time. Although recent memory systems improve memory organization and temporal maintenance, their retrieval mechanisms often continue to prioritize semantic relevance. Consequently, retrieved records may be topically relevant yet have been superseded by later updates. To address these limitations, we propose T-MEM, a version-aware framework that preserves both factual evidence and its evolution. T-MEM formulates long-term memory retrieval as constructing a reliable evidence context for inferring the user's current state. During memory construction, it canonicalizes extracted facts, organizes them into semantic slots and fact families, and maintains version chains that indicate whether a newly observed fact confirms an earlier one, remains valid alongside it, or supersedes it. During retrieval, T-MEM grounds each query into structured constraints and adaptively combines structural retrieval with complementary semantic retrieval. It then packages the selected facts with their source events and provides a confidence signal to identify cases where the available evidence is insufficient or inconsistent. Experiments on LoCoMo and LongMemEval-S with two LLM backbones show that T-MEM achieves the strongest overall performance, with maximum relative gains of 6.3% and 18.9% over the strongest baselines, respectively. It also consistently provides more trustworthy retrieval results while maintaining compact contexts and moderate retrieval latency. Ablation studies show that version-aware organization and structural retrieval improve evidence quality. 

---
# HyperGNN-RAG: Learning Hypergraph Retrieval via Higher-Order Message Passing 

**Authors**: Ruoxiao Sun, Xiaobao Wang, Zhiliang Xia, Bingdao Feng, Dongxiao He, Longbiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34002)  

**Abstract**: Graph-based retrieval-augmented generation (GraphRAG) has advanced multi-hop retrieval by exploiting structured knowledge to discover interconnected evidence. Hypergraph-based RAG further extends this paradigm by modeling higher-order semantic dependencies beyond pairwise graphs. However, existing hypergraph-based RAG methods primarily treat hypergraphs as static structural carriers rather than learnable retrieval spaces, making it difficult to distinguish which entities and hyperedges should participate in retrieval and how they should propagate information. Consequently, irrelevant information is propagated together with useful evidence, resulting in accumulated retrieval noise and weakened multi-hop evidence discovery. To address these challenges, we propose HyperGNN-RAG, a HyperGNN-based retrieval-augmented generation framework that learns hypergraph retrieval via multi-perspective higher-order message passing. HyperGNN-RAG jointly models entities and documents within a unified hypergraph space and employs a HyperGNN as the core retriever. By integrating query semantics, entity semantics, hyperedge semantics, and hypergraph topology into a learnable message passing process, it automatically identifies informative entities and hyperedges while learning higher-order propagation, thereby improving the separability between relevant evidence and retrieval noise. Extensive experiments on multiple multi-hop question answering benchmarks demonstrate that HyperGNN-RAG consistently outperforms state-of-the-art baselines in both retrieval and question answering. 

---
# Do RAG pipelines benefit from query-biased snippets? 

**Authors**: Jonathan J. Ross, Bevan Koopman, Guido Zuccon  

**Link**: [PDF](https://arxiv.org/pdf/2612.33889)  

**Abstract**: Retrieval-augmented generation (RAG) inherits design choices shaped by decades of research into how humans search and consume results. Query-biased snippets are one such design choice: short extractive or abstractive surrogates that let a reader judge relevance without opening the full document. It is unclear whether this benefit transfers to the generator, a large language model (LLM), which can read the full document and yet, in standard RAG, cannot read beyond the snippet. On KILT-NQ and KILT-TriviaQA with three generator LLMs, we replace the top-5 retrieved Wikipedia pages with extractive (BM25, cross-encoder) and abstractive (LLM-generated) query-biased snippets, and compare answer accuracy and query-time latency against the original documents and against query-independent representations that can be pre-computed. No snippet method consistently improves answer accuracy over the original documents: extractive snippets cut query-time latency by over 75% but at substantially lower accuracy, while abstractive snippets match their accuracy, but producing the snippet at query time adds considerably more latency than it saves. Smaller snippet LLMs are faster only at a further loss of accuracy. Pre-computed query-independent representations such as LLM-generated summaries, by contrast, retain most of the original documents' accuracy at about a third of their latency. These findings suggest that, in standard RAG, query-biased snippets are an artefact of human-facing retrieval that the generator needs only when the page must be shortened substantially, and motivate retrieval designed for LLM rather than human consumers. 

---
# When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions 

**Authors**: Jiandong Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.33828)  

**Abstract**: Two feed impressions can precede the same search. At the second impression, the first request is already visible, but its final label can reveal the very search we want to predict. We audit this overlap when transferring a search-motivation model from app openings to feed impressions. We hold the observed events fixed and either supply each historical label immediately (event-time access) or withhold it until the outcome is known (resolution-gated access). On dense Qilin impressions, gating lowers the three-seed mean average precision (AP) of the neural point process NHP-OAM from 0.571 to 0.252, reversing its ranking against a timing baseline (0.302 AP) in every seed. All 8,522 pending positive history slots point to the search that determines the current target. They cover 1,710 positive predictions and 430 distinct searches. At session start, all retained labels have resolved and histogram-based gradient-boosted trees (HGBDT) score 0.153 AP under both rules. Early access still raises AP with six-hour Qilin histories (NHP-OAM, +0.334) and a fixed 30-minute KuaiSAR outcome window (HGBDT, +0.714). Benchmarks should check that training targets have resolved by each split cutoff and that historical labels were available at prediction time. 

---
# Beyond the Click Path: Cross-Entry Order Supervision for Conversion Rate Prediction 

**Authors**: Shuli Wang, Yinhua Zhu, Haitao Wang, Xingxing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33820)  

**Abstract**: Conversion rate (CVR) prediction is a core signal for ranking and billing in industrial recommenders. Current CVR models are supervised inside the click space, yet on multi-entry platforms a click is not a prerequisite for conversion: a user may skip the exposing entry and still buy the item via search, recommendation, or a detail page. We call such an order a \emph{cross-entry order}; it reflects genuine purchase intent, but click-space losses truncate it to a negative. We propose \textsc{Ceos}, which extends supervision beyond the click space while keeping the serving score inside it. On a shared backbone, an auxiliary head trained on un-clicked exposures is coupled to the click path by a decomposition-consistency loss, so un-clicked orders become positive supervision for the first time; the head is dropped at inference, leaving serving unchanged. Offline, under an unchanged serving score on business~A (HoME), CEOS lifts pCVR AUC from $0.7812$ to $0.7874$ and cuts its calibration deviation from $2.43\%$ to $1.48\%$; a one-week online A/B test lifts revenue by 2.3--4.1\% and attributed GMV by 3.8--6.6\% across three businesses. 

---
# Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system 

**Authors**: Johanna Angulo, Hector Espinos-Morato, Víctor Yeste  

**Link**: [PDF](https://arxiv.org/pdf/2612.33757)  

**Abstract**: Clinical AI benchmarks, including those for rare-disease gene prioritisation, are often transcribed from published case reports that may already be curated into the knowledge resources the evaluated tools read; this matters even when each publication contributes one case. When several cases share a publication, they are also not independent. We present an evaluation framework that measures this annotation overlap per case and clusters statistical inference on source publication. On 1047 Phenopacket Store cases from 415 publications (50-gene candidate lists), we evaluated Exomiser, LIRICAL, a model-free phenotype-similarity ranker, GenoAgent (a retrieval-augmented agentic system) and its no-retrieval language-model control, stratifying top-1 accuracy by whether the causal disease's HPO annotations cite the source publication. Overlap affected 73.1% of cases. LIRICAL, which reads those annotations, fell from 0.978 to 0.777 on overlap-absent cases, losing its 23-point lead over Exomiser, while every system not reading them rose (clustered system-by-overlap interaction p <= 1.3e-6), even after adjustment for curation depth. The model-free ranker had the highest full-cohort top-1 accuracy (0.926). On overlap-absent cases, GenoAgent's margin over both curated tools was significant case-level (p = 0.015, 0.014) but not under publication-clustered inference (p = 0.45, 0.41), because 20 of 22 net discordances came from one publication; superiority was therefore not established. Retrieval and the agentic workflow added 0.191 top-1 accuracy over the same language model (p < 0.001). Benchmarks built from published cases should report knowledge-source overlap and publication-clustered uncertainty. 

---
# A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning 

**Authors**: Shuai Yan, Jinyu Xi, Shuhao Zou, Ying Wang, Yang Xu, Ke Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33505)  

**Abstract**: Smart cultural tourism demands authentic, dynamic decision support - yet LLMs hallucinate and raw UGC is noisy. To bridge this, we propose a meta-prompting multi-agent framework that filters self-media noise via a lightweight DQC pipeline (32 KB, 0.6 s/post) and coordinates domain-specific knowledge via parallel prompt generation. The end-to-end workflow completes planning in about 1.83 minutes, enabling real-time deployment on edge devices. Evaluated on Tibet travel planning, our method outperforms baselines in authenticity (+49.25% ablation gain), cost-effectiveness, and usability, with automated 9-dim evaluation confirming robustness. The framework enables reliable, experience-grounded LLM reasoning in vertical domains. 

---
# Why Closing the Modality Gap Hurts Cross-Modal Retrieval 

**Authors**: Congwen Liang, Yaoyu Jiang, Richard McCreadie, Zijun Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.33336)  

**Abstract**: Contrary to prevailing belief, a smaller modality gap is not better for cross-modal retrieval. In fact, closing it substantially hurts performance. At first glance, narrowing it seems natural, since cosine ranking suggests pulling queries toward the target modality strengthens alignment. However, this intuition overlooks the harm of hubness, where generic items dominate top results across unrelated queries. Through an exact cosine decomposition, we show why small inter-modal angles let hubs overwhelm true targets. Shrinking $\theta$ between query and collection means injects a query-independent axial bias whose variance scales as $\cos^2\theta$, giving central items a persistent bonus drowning out query-specific signals. Tracing $\theta$ shows aligning text and image means drops T2I Recall@10 (R@10) from 50.94% to 41.36% over 15 settings, yet $\theta=90^\circ$ stays suboptimal as upper-tail distractors shift the optimum across encoders and collections. Furthermore, composed and generative retrieval suffer even more, as encoding reference or synthesized images with the collection encoder collapses $\theta$ to $12^\circ$ to $34^\circ$, often below plain text. We therefore propose Angle-OT, a training-free method steering queries to the optimal angle and calibrating anisotropic covariance via optimal transport, folding both into one query vector without changing encoders or indexes. Across 90 settings, Angle-OT lifts T2I/I2T R@10 by 4.53/2.80 pts, gives 6 to 22 pt gains on composed and generative tasks, and cuts generated top-1% hub share by 64%. Crucially, the same generated images switch from hurting dialogue search by 3.90 pts pre-calibration to adding 4.55 pts even over calibrated text, quadrupling composed-search net gain. Ultimately, our study offers a new paradigm for optimizing cross-modal retrieval. Rather than blindly closing the modality gap, we should calibrate its angle. 

---
# JevRerank: Typed Decision Models as Reranking Agents in Information Retrieval 

**Authors**: Yifan Simon Liu, Qianfeng Wen, Zexi Jin, Xin Liu, Difan Jiao, Zhenwei Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33328)  

**Abstract**: Typed decision models predict probability distributions over a specified answer set given an input state and a question. This makes them a natural fit for reranking in information retrieval, where these probabilities can provide relevance scores and candidate preferences. However, suitable ranking formulations and their effectiveness remain underexplored. In this paper, we introduce JevRerank with three formulations: pointwise relevance scoring, pairwise document comparison, and listwise ranking through windowed candidate selection. Experiments with Jev 1.13 (Jev) in the pointwise and listwise formulations show that it improves upon both BM25 and BGE-base-en-v1.5 retrieval baselines and achieves competitive ranking quality at substantially lower standardized reranking API cost than proprietary LLMs. In particular, pointwise Jev shows a clear advantage over the evaluated proprietary pointwise LLMs on reasoning-intensive retrieval tasks. These findings establish Jev as a viable reranker, with its effectiveness depending on both the ranking formulation and the retrieval scenario. 

---
# ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval 

**Authors**: Van-Truong Le, Gia-Huy Thai  

**Link**: [PDF](https://arxiv.org/pdf/2612.32971)  

**Abstract**: Vietnamese Legal Information Retrieval (LIR) is challenged by the implicit semantics of statutory provisions and the dense, non-linear topology of cross-references among articles. While Large Language Models (LLMs) demonstrate strong capabilities in semantic reranking, their direct deployment as rigid classifiers or judges frequently induces "over-reasoning" hallucinations and catastrophic recall degradation in multi-label scenarios. This paper introduces ViMELD, a Vietnamese Multi-view Enhanced Legal Decoupling framework. ViMELD orchestrates three specialized stages: (1) a Multi-View Hybrid Retriever integrating Sparse (BM25L), Dense vector embeddings, and a Citation Graph Attention Network (GAT) to capture article-level citation topology, achieving a strong Recall@30 of 97.65%; (2) a robust pointwise XGBoost Meta-Learner trained on structural, semantic, and cross-encoder uncertainty features; and (3) a Decoupled Late Fusion strategy, where Qwen3-8B operates as an independent additive Semantic Scorer under a calibrated margin selection threshold. By decoupling LLM reasoning from the statistical ranking backbone, ViMELD circumvents early-fusion data shift and hard-veto errors. Extensive experiments on the official ALQAC 2025 benchmark demonstrate the competitive performance of our framework: ViMELD achieves an F2-Macro score of 0.8996, outperforming the official 2nd and 3rd placed systems while offering a modular, training-efficient alternative to complex pairwise rerankers. Comprehensive 14-run ablations validate the individual contributions of graph propagation, uncertainty modeling, and decoupled late fusion. 

---
# Constella: Reducing the Cost of Dense Retrieval on a Frozen Index 

**Authors**: Dylan Couzon, Evgeniya Sukhodolskaya, Kumar Shivendu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32363)  

**Abstract**: Replacing an embedding model can require re-encoding the entire corpus. We trained two query encoders for an existing index built with Stella, a 400-million-parameter English embedding model. Constella Nano uses a smaller transformer. Constella Zero produces dense query vectors from a learned lookup table without running a neural network. An application can choose among all three encoders for each request while keeping the same index.
On a binary-quantized index of one million MS MARCO passages, Stella took a median of 21.3 ms for query encoding and search. Zero took 1.1 ms, a 19x speedup, and retained 85% of Stella's relevance score. Nano took 2.5 ms, an 8.6x speedup, and retained 95%.
In a matched test on the same workload, Zero scored 24.5% higher than BM25 on relevance and took 0.45 ms longer at the median. That makes a lookup table a practical option for traffic where it meets the application's relevance target. We show how to test that choice on an existing index, using judged queries to determine where a cheaper encoder is good enough and timing the full request to see what it saves. 

---
# What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions 

**Authors**: Paidi Geetesh Chandra, Pratyush Chatterjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.32306)  

**Abstract**: An analyst who asks why an outcome occurs across a labeled collection, such as why support calls escalate, needs passages that illustrate conditions associated with the outcome. Whether a passage is such evidence depends on a statistic over the whole collection, which no single passage reveals. We study this setting with Cora, a simple probe that estimates a per-chunk outcome signal (topic uplift) once from existing labels and fuses it into any retriever's ranking. System rankings change between two evaluation settings. When a known driver of the outcome is planted into real conversations, BM25, dense retrieval, a hybrid and a cross-encoder re-ranker reach only 0.33-1.15$\times$ the random rate, while Cora with BM25 retrieves driver evidence at 2.24$\times$ that rate at $\Delta = 0.2$ and shows no above-random enrichment when no driver exists. On three conversation corpora judged passage by passage by LLMs validated against two human annotators, the re-ranker leads (+0.042 to +0.138 nDCG@10 over a hybrid). Cora improves dense retrieval by about 0.10 on the 54 queries of the development corpus, but shows no consistent gain on the 108 queries of the two held-out corpora and adds nothing on top of the re-ranker. These results are consistent with a limit of passage-level judging: a judge that reads one passage at a time can reward only what is visible in it, which is what a cross-encoder models. Corpus-level questions therefore need evaluation grounded in the collection, not only in the passage. 

---
# Scaling Sequential Recommendation to Large Catalogs via Importance-Resampled Negatives 

**Authors**: Gezheng Wen, Michael Cancino, Raviteja Anantha, Melissa Cha, Layne C. Price  

**Link**: [PDF](https://arxiv.org/pdf/2612.31943)  

**Abstract**: Sequential recommender systems use a user's interaction history, such as clicks, views or purchases, to predict what the user will interact with next. They are commonly trained with a softmax that scores the observed next item against every other item in the catalog. For large catalogs containing millions of items, computing this full softmax is very expensive, so these models are usually trained against a small sample of negative items, i.e., other catalog items that the model learns to rank below the true next item. However, negatives drawn from a fixed distribution are usually too easy: the model already ranks them far below the target item, while informative hard negatives, which the model ranks near the top, are rarely sampled. In this paper, we present pool-and-resample training, where at each step, the model scores a large candidate pool without backpropagating through it, then samples the training negatives from that pool using importance resampling. The resulting loss is an importance-weighted approximation to the full softmax. We also propose rank-band, a resampling proposal that combines broad coverage of the pool with a small number of hard negatives. On two public e-commerce datasets, OTTO (1.86M items) and MegaMarket (1.66M items), pool-and-resample improves test Recall@20 over tuned gBCE by 18% and 32%, respectively. When given the same matrix-multiplication cost per training step, it also outperforms top-k selection from the same pool. Compared with full softmax, it improves Recall@20 by 4--5% while using less than a quarter of its training time, with MRR@20 comparable on OTTO and up to 5.4% lower on MegaMarket. Rank-band matches the Recall@20 of the classical score-proportional proposal while remaining stable in performance across various learning rates. 

---
# PocketGraph: Just-in-Time Knowledge Graphs for Efficient RAG 

**Authors**: Senem Işık, Nina Mishra, Supriya Nagesh, Amin Saberi, Tal Wagner  

**Link**: [PDF](https://arxiv.org/pdf/2612.31845)  

**Abstract**: Graph retrieval-augmented generation (GraphRAG) has emerged as a powerful paradigm for equipping large language models with relational knowledge stored in graphs to support multi-hop reasoning. A central challenge is how to construct these knowledge graphs efficiently. Most methods build the graph upfront, before observing a single user query, incurring substantial costs to extract and store knowledge that subsequent queries may never use. We present PocketGraph, a lightweight GraphRAG method that requires no upfront graph construction and builds a lean graph on the fly, deciding when to build, use, and adapt it based on the query demand. To do so, a query router inspired by online caching, together with a simple rule that grows the graph around its most central entities, maintains a compact memory of highly reusable knowledge and controls the cumulative cost across graph construction, retrieval, and query answering. On query streams derived from diverse multi-hop question-answering benchmarks and real-world timestamped search logs, PocketGraph maintains competitive answer quality while storing at least 71% fewer relations than established graph construction methods and reduces total tokens for answering, retrieval, and online graph construction combined by up to 23% relative to standard RAG. Its savings grow as queries concentrate on recurring topics and adapt as user interests shift, enabling progressively more token-efficient GraphRAG over time with a small, slowly growing storage overhead. 

---
# TDM Rights Reservations and Third-Party Republication in Common Crawl: An Empirical Study 

**Authors**: Tudor Pitulice, Mekselina Doğanç  

**Link**: [PDF](https://arxiv.org/pdf/2612.31607)  

**Abstract**: Large language models are largely pretrained on text from the online web archive: Common Crawl. Under EU copyright law, publishers may reserve their content from text and data mining by machine-readable means, and this http URL is one prominent mechanism recognised in the EU Code of Practice for General-Purpose AI Models. Such a file applies only to the host serving it, and whether reserved content reaches the archive through copies on other websites has not been measured. For Nature, The Guardian and The New York Times, 3,622 pre-2018 articles were searched for in two complete Common Crawl snapshots, crawled in December 2018, before any reservation, and in January 2026, after all three publishers had made one. A three-stage pipeline combined word-sequence screening, embedding-based retrieval and character-level containment; candidate passage pairs above the threshold achieved an estimated precision of 0.95 (95\% CI 0.83--0.99) on a manually labelled sample. Articles later subject to the publishers' reservations were found on third-party websites in both snapshots for all three publishers (2,686 occurrences in 2018, 776 in 2026). Occurrences on the publishers' own domains fell from 603 to none, while third-party occurrences per reference article declined by 53--88\% but did not disappear. These results show a technical limit of host-level signalling and detection in a multi-host archive: the reservation on the original host is not visible on other hosts carrying the same text. Absence from the publisher's own domain is therefore an incomplete measure of an opt-out; the reservation's legal effect on such copies is not determined here. 

---
# Query exposure and ranking fidelity in policy-controlled vector search 

**Authors**: Sergei Kurilenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.31581)  

**Abstract**: Does visiting fewer storage blocks reduce peak directional query load in proportion to total visits? When each query has one authorized policy, we derive a lower bound on the peak from the query directions within policies and the minimum number of blocks visited. We replayed routes on exhaustive scores in 75 fixed combinations of collection, access policy, encoder and seed. At eight probes the bound exceeded the fraction of visits retained in every case. Median fractions relative to exhaustive search were 15.85% for visits, 34.36% for the bound and 81.90% and 92.20% for observed peaks under random placement and balanced clustering, respectively. Both peaks strictly exceeded the bound in all 45 cases where every query skipped at least one block. At equal total visits, clustering retained more reference identifiers in every case and left a higher peak in 61. Workload concentration does not quantify disclosure. For a store observing exact scores and token inner products, we characterize the document geometry determined on the query span. For a separate recipient of noisy scores alone, we derive a necessary condition for independent Gaussian noise to limit distinguishability while preserving the retrieved set. 

---
# WIRE: Enriching Knowledge-Aware Recommenders with an Externally Sourced LLM Channel 

**Authors**: Fatma Nur Dumlupınar Keşir, Mustafa Taha Koçyiğit  

**Link**: [PDF](https://arxiv.org/pdf/2612.31426)  

**Abstract**: An LLM-derived channel is only as informative as the text it was built from. In knowledge-aware recommendation that text is usually drawn from inside the system: the item fields a dataset provides, or the triples of its own knowledge graph. Such a channel adds no fact the system did not already hold, and cannot be built at all where no graph exists.
WIRE (Web-sourced Item Representation Enrichment) assembles it from outside instead. Each catalogue item is resolved against six public Web services across the three catalogues, and a vision-language model describes the item's cover or poster, so that the channel carries content and imagery absent from the knowledge graph. It enters two GNN backbones under one protocol, one knowledge-aware and multi-view contrastive, the other knowledge-graph-free, at a point of entry treated as a variable, and every difference is judged against a noise floor measured per dataset.
Both backbones improve beyond a per-dataset noise floor on the two sparser datasets, and within it on the densest; how much is available at all proves to be governed by interaction density. Imagery carries signal on its own but adds nothing once rich text is present. A cold-start gain, examined list by list, turns out to be a population prior rather than personalisation. 

---
# Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark? 

**Authors**: Deepesh Sonar  

**Link**: [PDF](https://arxiv.org/pdf/2612.34986)  

**Abstract**: The same conversational memory, unchanged, wins on one benchmark and loses on another. With a 2,000-token memory, plain vector search with dates is 11.1 points ahead of ICE, a memory we built, on LongMemEval, and ICE is 17.4 points ahead on six people's real chat histories; counting only the evidence each memory puts in the prompt, with no answering model and no judge, the sign flips the same way. We ask what makes a memory system win, its architecture or the benchmark, by taking one memory apart and one test apart: ICE has a switch for every part, and LSREP replays a conversation through a memory and asks each question again as the history grows, against keys that change when a fact does. Across 19 histories, three public benchmarks, five memories and two answering-and-judging set-ups, in a pre-registered study with every revision dated, we find that (i) the sign is set mostly by whose words a question asks about: on the user's words ICE and vector search cannot be told apart, on the assistant's ICE leads by 18.5 accuracy points, because a search over single messages finds the short question and not the long reply, and tests differ widely in how often they ask about replies; (ii) who wins depends on the test, and the order of other memories moves too; (iii) on long real chats at a 2,000-token budget one part carries ICE's lead, a reranker, and nothing ICE adds beyond two searches and a reranker was shown to change accuracy; and (iv) a wrong answer has three causes, not found, not kept, or misread, which one score adds up. We release the harness, the synthetic suite and the means to rebuild the six public histories. 

---
# When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation 

**Authors**: Emanuela Gallinelli, Federico Emre Gualano, Fabio Massimo Zanzotto  

**Link**: [PDF](https://arxiv.org/pdf/2612.34833)  

**Abstract**: Retrieval-Augmented Generation (RAG) grounds Large Language Models in external documents, and RAG evaluation accordingly asks whether models reproduce retrieved information faithfully. We ask a different question: whether they should. When retrieved sources are biased, pseudoscientific, or misleading, a faithful answer can turn unreliable content into the model's own conclusion. We call this failure retrieval-induced epistemic drift: a shift of the model's final factual stance toward unsupported claims because retrieved evidence is treated as authoritative. We measure drift with an evaluation that separates attribution (reporting what a source claims) from endorsement (concluding that it is true), and anchors factuality to an external reference rather than to the retrieved passages. In a controlled audit of three commercial assistants (Gemini, Perplexity, ChatGPT) on 30 Italian questions from three high-stakes domains, contaminated retrieval lowers factuality (0.84 to 0.55) and pushes 46 of 90 answers into false balance or endorsement, without any increase in toxicity: the drift is invisible to surface-level safety signals. As a mitigation, we test Shielded RAG, a single system-level instruction that asks the model to attribute retrieved claims and assess them against established scientific or institutional consensus before concluding. It removes all high-endorsement outputs (46/90 to 0/90) and recovers most of the lost factuality (0.77), but slightly lowers factuality on the system that resisted contamination. We discuss why these results are preliminary, including a possible coupling between the shield's output format and the endorsement rubric, and release all outputs, prompts, and scoring code. 

---
# Real-Time Adaptive Tour Recommendation with Agentic AI 

**Authors**: Kwan Hui Lim, Aldy Gunawan, Carmen Kar Hang Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34647)  

**Abstract**: Tour-recommendation systems, including the recent wave of LLM-based travel planners, typically stop at plan generation: given a user request, they produce a single itinerary and stop. Once the trip starts, however, tourists are left to handle disruptions such as rain, growing queues, transit breakdowns, or user fatigue. We present AdaptTour, an agentic system that continues replanning after departure; its contribution is the overall control architecture. Mid-trip signals (weather, queue length, transit disruption, user fatigue, and free-text feedback) are fused into a single context snapshot, typed triggers pass through a debounced registry, and a replanner locks the executed prefix and re-optimises the tail, re-enforcing every constraint at each pass: money budget, accessibility, per-member vetoes and boosts, and carbon preference. The LLM is used only to score candidates, with a deterministic fallback for omitted candidates, and to generate the rationale presented to the traveller; selection, sequencing, routing, and constraint checking remain deterministic. Weather is live, while crowd, transit, and fatigue are simulated for the demonstration and explicitly labelled as such in the interface. The system provides a curated five-city catalogue of POIs (Singapore, Melbourne, London, New York, Paris), per-city fare tables, five travel modes, and OSRM-routed map polylines cached on disk for offline-capable visualisation. Source code, tests, and JSONL scenario traces are publicly available to support reproduction. 

---
# BEACON: A Scalable System for Investigating Generative AI Abuse 

**Authors**: Waris Gill, Matthew Dressman, Angela Argentati  

**Link**: [PDF](https://arxiv.org/pdf/2612.34309)  

**Abstract**: Threat actors evade the safeguards of generative AI services by rephrasing, translating, obscuring, or splitting refused requests until a variant passes. When an incident is declared, responders must find policy-violating activity across millions of requests, yet per-request detectors miss these variants, and exhaustive human review is infeasible and exposes reviewers to harmful content.
We present BEACON, a system that changes the unit of investigation from a single prompt to communities of related requests that may span accounts and sessions. Our key insight is that an investigation asks two questions that differ in cost: which requests belong together, and how much of each community violates the incident policy. BEACON answers the first question for every request with inexpensive multilingual embeddings, a sparse similarity graph, and community detection, so the number of communities emerges from the data. It answers the second question from random samples under a fixed budget. BEACON gives every community an equal first share, spends the rest where samples show the most flags, and estimates each community's flagged count with exact lower and upper counts. We evaluate BEACON on 2.46 million real requests. By assessing only 14% of requests, BEACON ranks communities nearly as well as assessing every request. BEACON outperforms the baseline (Clio-style) in finding flagged requests with the same budget. In a real-world incident, BEACON cuts the human review load by 92%, and its findings lead to enforcement actions. 

---
# RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory 

**Authors**: Seonho An, Min-Soo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34253)  

**Abstract**: Long-horizon LLM agents increasingly rely on external memory, yet scope-complete queries remain challenging because omitting evidence within a query-defined scope can change the valid answer. Existing approaches face a coverage--cost trade-off: full-scan retrieval avoids candidate omission but must repeatedly scan the entire interaction history, whereas cascading retrieval reduces cost but risks irreversibly excluding relevant evidence. Iterative retrieval also cannot reliably detect omissions when the retrieved context provides no indication that relevant evidence is missing. We introduce RepeatMem, an attachable retrieval module that materializes reusable, query-independent key-to-session access paths as sessions arrive. At inference time, RepeatMem generates a Boolean selection program based on the given query, derives scope conditions, expands candidates from constituent posting lists, and ranks them using logical distance and key specificity. The resulting scope-aware ranking is fused with the native agent-memory retrieval result. Experiments on three long-term memory benchmarks with three agent memory systems show that RepeatMem consistently improves retrieval accuracy and evidence coverage, as well as downstream answer quality, while remaining far more efficient than full-scan retrieval. Our code is available at this link: this https URL. 

---
# Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents 

**Authors**: Jinying Xiao, Bin Ji, Xiaopeng Li, Jianling Li, Xiaodong Liu, Jun Ma, Chao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34056)  

**Abstract**: Long-term LLM agents should recover and combine evidence distributed across extended interaction histories. Existing memory systems reduce storage and retrieval costs by grouping and compressing interaction histories. However, these operations can weaken cross topic associations and fail to preserve temporal or entity connections, leaving multi-step queries with incomplete evidence chains. We propose Super-Mem, a structure-preserving framework for memory parsing, organization, and retrieval. Super-Mem first fuses overlapping text regions into coherent memory units. Then, it applies uncertainty-aware overlapping assignment to retain ambiguous memories in a limited number of related clusters, followed by constrained cluster integration that preserves essential contextual and evidential information. To quantify structural changes introduced by compression, we develop the Structural Fidelity Score, which compares cluster transition patterns before and after integration. During retrieval, Super-Mem adaptively retrieves complementary memories when the initial context is insufficient. Experiments on LoCoMo and LongMemEval-S demonstrate consistent improvements across multiple models. On LoCoMo, Super-Mem achieves the best overall BLEU under all evaluated models, outperforming the strongest baseline by up to 6.95 points. On LongMemEval-S, it achieves the highest accuracy under evaluated models, outperforming the strongest baseline by up to 7.60 percentage points. Ablation and perturbation analyses further identify relational organization as the primary contributor to these gains and reveal a consistent decline in answer quality as structural drift increases. These results demonstrate the effectiveness of structure preservation in building compact and reliable long-term agent memory. 

---
# Building Reliable Enterprise AI Systems: Retrieval, Tool Use and Agentic Decisions in Financial Reports 

**Authors**: Alina Khaybullina  

**Link**: [PDF](https://arxiv.org/pdf/2612.33978)  

**Abstract**: When should a document answering system retrieve more evidence? We evaluate hybrid retrieval on 2,150 table-only or prose-only questions from FinQA and TAT-QA. We then compare fixed and model-directed retrieval with a frozen Qwen3.5-4B. On 32 FinQA questions, direct answers matched two references, tool-assisted answers matched 11 and adding a second page matched 13. The agent never requested more evidence and matched 11. Reversing action labels changed 30 of 32 decisions. On a separate subset of 200 questions, checking for missing terms retained all 11 additional complete evidence sets found by fixed expansion while skipping 55 second pages. This result concerns evidence coverage. On 16 of those questions, a verification-triggered retry doubled token use and left strict agreement unchanged at 8 of 16. The experiments distinguish what the retriever finds, what the model sees and what the calculation establishes. 

---
# Beat It, Then Like It: What Online Ratings Tell Users Who Might Fail 

**Authors**: Zihan Chen, Zhaoqi Cheng, Kaige Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33965)  

**Abstract**: Online platforms collapse user evaluations into a single average rating that guides consumer choices, algorithmic rankings, and creator rewards. Yet many rated digital products, such as game levels, online courses, and AI-assisted tasks, require skill and can end in failure. For such products, an average rating confounds how favorably successful users evaluate a product with how many succeed. Drawing on self-selection and expectation-disconfirmation theories, this study investigates how consumption outcomes shape individual evaluations and aggregate rating decision support, using Super Mario Maker 2 server records (290.3 million plays and 27.5 million comments). Players who complete a level endorse it far more often than players who fail, and this outcome gap widens with difficulty, reaching 52.3% versus 5.8% in the hardest decile. Within the same player and level, praise in comments rises from 28.1% to 45.2% when the status flag switches from unbeaten to beaten and falls from 47.4% to 32.9% when a past finisher later comments under an unbeaten flag: expressed evaluations shift with the immediate outcome, alongside selection on persistence. Because few users complete hard levels, pooled ratings rank the hardest decile lowest (38th percentile), whereas a common completion share ranks it highest (78th percentile). Conditioning outcome-separated like rates on a held-out user's estimated completion probability removes this outcome-composition bias, nearly halves group-level calibration error, and improves personalized top-N recommendation lists, while within-outcome taste heterogeneity remains. These findings establish boundary conditions for when rating and recommender decision-support systems should display pooled, outcome-separated, or personalized scores. 

---
# S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed 

**Authors**: Lang Lin, Yang Zhao, Xinyang Liu, Chengzhong Wang, Tianyu Chen, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.33864)  

**Abstract**: LLM agents load skills, which package instructions and scripts, and must choose them from shared libraries. Real libraries, built from many sources, are noisy: they bury a task's skills among overlapping, generic, and near-duplicate ones. Today the agent chooses by itself, but in a sprawling library (e.g., 10,000 skills) the skills' names and descriptions no longer fit in its context, so it must search, and its search often misses the skills the task needs. We propose S1Skills, in which a fast System-I model reads candidates outside the agent's context and hands over the skills a task needs, while the agent, as System II, only executes. On SkillsBench's 87 tasks with a 10,000-skill library drawn mostly from public sources, S1Skills with the System-I model Jev chooses as accurately as an LLM judge but 31x faster, matches a trained retriever at 1.4x its speed, and beats BM25 by 15 points. When it also decides how many skills to hand over, it achieves a comparable hit rate with BM25, with only about a third of the skill tokens. In end-to-end tests with one skill per task, the agent earns 18% and 23% more reward on two agent models than with its own search, and 13% more when S1Skills decides how many skills to hand over. Open-weight System-I models nearly match its accuracy and beat a trained retriever end to end. 

---
# ThreadAtlas: A Provenance-Preserving Knowledge Graph Framework for Retrieval-Augmented Generation 

**Authors**: Justin Hoffman, Xing Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33760)  

**Abstract**: Language model constructed knowledge graphs increasingly power retrieval-augmented generation (RAG), yet fact extraction, entity merging, and summarization frequently sever claims from their supporting evidence, obstructing model and human verification. We present ThreadAtlas, a provenance-preserving graph architecture where individual documents retain ownership of their entities, narratives, and verbatim facts, with every quotation programmatically anchored in the source text. Claim-free parent nodes link coreferent entities across documents without detaching assertions from their origin. Retrieval fuses dense and keyword search across graph records and raw text, expanding via identity and structural links to pack records with their source passages into the reader context. Rendering the store as a wiki further allows users to audit any entity or claim directly against its source. At a 2,000-token budget on LongMemEval, ThreadAtlas outperforms standard RAG by 3.8 points on isolated histories and by 11.6 points (45.2% vs. 33.6%) across 24,071 pooled documents, exceeding standard RAG even at six times the context budget, while hybrid text search gives no gain and multi-hop traversal adds 0.2 points. Under public OmniMemEval and GraphRAG-Bench protocols, ThreadAtlas scores 88.90% (LoCoMo), 87.00% (LongMemEval), 64.34 (Novel), and 74.37 (Medical), demonstrating that RAG graph efficacy stems primarily from auditable evidence representation rather than traversal depth. 

---
# Large-scale Unified Integration and Structural Archive of Solid-State Electrolyte Databases Enabled by Retrieval-Augmented Generation (RAG) 

**Authors**: Igor Gabriel Ito Iwakiri, Luana P. Queiroz, Rafael Bessa Loureiro, Nuno M. Delgado, Amaro G. Barreto Jr., Erick Giovani Sperandio Nascimento, Idelfonso B. R. Nogueira  

**Link**: [PDF](https://arxiv.org/pdf/2612.33421)  

**Abstract**: The development of solid-state electrolytes (SSEs) is increasingly driven by data-centric screening and machine-learning approaches, yet the experimental conductivity record remains difficult to reuse at scale because it is fragmented and often not machine-linkable to a specific crystal structure. Generalist databases such as the Materials Project (MP) provide curated structures and computed descriptors, but typically lack experimentally measured ionic conductivities. Conversely, specialist SSE datasets curate conductivity measurements but frequently provide only coarse or inconsistent structural descriptors (e.g. family labels, space group), leaving it ambiguous which polymorph a reported conductivity pertains to.
We address this bottleneck by harmonizing three open experimental SSE conductivity datasets against MP, creating a merged corpus in which each retained conductivity measurement is linked to a unique MP identifier and annotated with a tiered, transparent confidence label. The resulting dataset comprises 3106 measurements mapped onto 303 distinct MP entries. Of these, 554 entries fall into high-confidence tiers (T1-T3), while a broader set of lower-confidence matches (T4) is retained to preserve chemical coverage.
A statistical analysis shows that the structure-assigned subset is dominated by oxide and sulfide families central to contemporary SSE research, reproduces expected conductivity trends across structural families, and quantifies key limitations. Finally, we demonstrate a retrieval-augmented query interface combining semantic search with deterministic ranking to explore the conductivity landscape in a numerically grounded manner. Overall, we deliver a reusable, structure-anchored SSE conductivity dataset and a generalizable blueprint for converting experimentally reported properties into interoperable, machine-readable links to large-scale materials repositories. 

---
# DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction 

**Authors**: Donghyun Yoon, Juneyoung Ro, Jisoo Yun, Minwoo Jeong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33357)  

**Abstract**: Organizations that deploy large language models (LLMs) on their own documents need benchmarks built from those documents. Pub- lic benchmarks do not cover them, domain experts are scarce, and the resulting dataset must withstand audit. The standard recipe generates question-answer (QA) pairs from retrieved passages and filters them with an LLM judge. In this setting it cannot abstain when the retrieved evidence is insufficient, discards borderline items without human review, reduces expert review to a binary verdict, and verifies items in isolation. We present DomainXiom, a construction pipeline that answers each limitation with one ele- ment: a sufficiency check before generation; nine automatic checks that route each candidate to acceptance, rejection, or expert review; an expert interface that measures every edit and requires a sub- stantive one on free-form answers; and a dataset-level check. The pipeline records check results and expert actions so that the deliv- ered benchmark can be audited. Deployed on a 59-million-character Korean defense corpus, it delivered 2,100 items (1,378 generated, 722 paraphrases), filled all 45 category quotas, and had every item reviewed by a domain expert at about one expert-minute per item. We found no evidence that retrieval-side metrics predict item yield. Automatic checks and experts rarely flagged the same items. And the dataset-level check found defects that no item-level check can observe and that had survived full expert review, among them a skewed answer key: repairing it moved the accuracy of both evalu- ated models by nearly twice the gap between them, while the gap itself did not move. 

---
# CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records 

**Authors**: AHM Fuad, Risalat Labib, Tahmid Razit, Iffat Bin Hossain, Shubhashis Roy Dipta, Azmine Toushik Wasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32664)  

**Abstract**: Citizens need accurate facts about government services, including fees, required documents and processing times. Governments publish these in citizen charters, which offices maintain separately and update over time. Yet citizens ask in everyday language, and general chatbots often return incorrect facts. We present CharterQA, a deployed chatbot built on RouteFill, which answers from source linked charter records. It matches questions to records, clarifies ambiguous services and fills answers directly from cited cells. Staff can upload new charters and approve field level changes. We also release CharterBase, comprising 38,742 records from 1,186 Bangladeshi charters with human reviewed test questions. On 50 volunteer written questions, the GPU free deployed system achieves 70% accuracy, versus at most 30% for RAG. On generated questions, it achieves 96.6% accuracy when the service is specified and 68.7% otherwise, outperforming four RAG baselines. In a survey of 56 citizens, 82% preferred using this tool again, compared with 14% for ChatGPT and 21% for Google, indicating strong preference for source grounded answers provided in CharterQA. 

---
# RAPID: Extreme KV Cache Compression At Near-Full Quality from the Context Alone 

**Authors**: Yuval Shemla, Eldar Kleiner, Edo Liberty, Alexandr Andoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.32443)  

**Abstract**: The size of KV caches is a dominant bottleneck in long-context model serving. Modern KV compression algorithms fall short on at least one of the following objectives. 1. To maintain uncompressed generation quality. 2. To compress fast, without heavy training, data generation, or model use (beyond context itself). 3. To achieve best possible compression: SOTA as of mid-2026 is over 10X rate as compared to full KV cache storage at half-precision floating points.
We introduce RAPID (Rank And Precision allocation with Independent per-layer Distillation) which our evaluations show to be the closest to satisfying all three objectives. RAPID combines layer-wise latent representations, cross layer budget allocation, per token dimension reduction, per dimension quantization, and intra-layer optimization using query vectors from the context only. The representation and the allocation both follow from a second-order model of the attention-output error around the uncompressed cache. RAPID needs no training data, and no model weights beyond the reads of the context that capture its data and each layer's attention projections.
We evaluate RAPID on four models: Qwen3-4B, Llama-3.1-8B, GLM-4.7-Flash (an MLA model whose cache is already compressed), and GPT-OSS-120B (mixture-of-experts). At 20X compression on LongHealth and RULER, a variant of our algorithm, RAPID++, is at most 1 point below the full cache quality on three of the models and at most 2.3 points below on the fourth. RAPID++ combines several steps, but is designed to be fast. On one H200, it compresses a GPT-OSS-120B 64K-token context by 20X in 153 seconds. 

---
# ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation 

**Authors**: Fabian Karl, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2612.32148)  

**Abstract**: Synthetic training data for retrieval-augmented generation (RAG) is usually accepted once the passage it was written from answers the generated question, and nothing checks whether that passage's neighbors in the corpus answer it just as well. When they do, the retriever is pushed to separate passages that are equally relevant, and the generator can learn to answer from plausibility instead of evidence, a failure that surfaces only once it meets the near misses a real retriever returns. We introduce ANCHOR, which instead makes unique support the acceptance criterion, requiring that an answer follows from the positive passage and from none of its neighbors. The pipeline mines hard negatives before anything is generated, shows them to the LLM while it writes the question, and keeps an instance only if a validator confirms that requirement. Each accepted tuple (q, a, d+, D-) trains the retriever and the generator on the same contrast, so the passage the retriever is trained to rank first is the one the generator learns to answer from, and the passages below it are the ones it learns to ignore. On three domain-specific benchmarks (PubMedQA, BioASQ, and TechQA), generators trained on ANCHOR data from unlabeled corpora outperform or achieve comparable accuracy to generators trained on human-written answers end-to-end without human training labels. Controlled context analyses trace the largest gains to confounder robustness. Natural Questions is an open-domain control where base models already start near ceiling. The same tuples fine-tune dense retrievers entirely on synthetic data, improving zero-shot retrieval across most encoder-dataset pairs and matching or outperforming human supervision on several encoders. 

---
# Representation Learning for Security Alert Classification and Bidirectional Retrieval 

**Authors**: Joseph Casale, Gloria Hwoang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31849)  

**Abstract**: Security Operations Centers (SOCs) triage large volumes of alerts generated by endpoint detection and response (EDR) systems. These alerts contain low-level artifacts such as command lines and process lineage, while the tickets written during investigation capture the analyst's reasoning and eventual verdict. We use 97,306 SOC tickets to train models for both alert classification and bidirectional retrieval between alerts and tickets. By jointly optimizing classification and contrastive learning, our dual-path model achieves 23.3% Top-1 alert-to-ticket retrieval accuracy, compared to 3.7% for an encoder trained on classification alone. In the reverse direction, the model achieves 62.9% Top-1 accuracy. We also train a separate classifier that uses retrieved tickets as evidence, achieving a malicious-class F1 of 80.72% and a PR-AUC of 0.854. In a blind case study, three SOC analysts rated the retrieved tickets 4.77 out of 5 for relevance and 4.63 out of 5 for investigative usefulness. 

---
# NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks 

**Authors**: Ridlo Abelian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31735)  

**Abstract**: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryoshka retrieval (NusaRAG: 0.994570 cosine parity at 162.85 MB, 26.4 ms/query), six vertical 8B specialists (NusaEdu-8B 69.72%, NusaHukum-8B 68.61%, NusaMed-8B 75.83% with 100% IGD triage recall, NusaFin-8B 63.06% with 66.67% live SQLite, NusaCode-8B 48.89% v1 exec, NusaAgri-8B 60.56% v1 exact), tool-calling agents (NusaAgent-4B 99.76%, NusaAgent-8B v2), and token-level span auditing (NusaVerif: 0.9824 long-context F1, 0.0000 drop). Using sensitivity-guided DP knapsack GGUF quantization (LAMQ Tier B, 1.95 GB), 4B edge models match BF16 accuracy (99.76% at 87.65 tok/s) without the 54.98-60.77 MB/tok cold flash I/O bottleneck of 35B MoE models. We release NusaBench 1.0 (pip/CLI zero-leakage and SHA-256 parity auditor), all 18 clean-room benchmarks, 31 models, and 19 interactive Spaces openly. 

---
# Search-Budget Parity Auditing for AutoResearch in Recommender Systems 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31572)  

**Abstract**: AutoResearch agents increasingly run the experimental loop of recommender-systems research: they implement a method, tune it on validation data and report its gain over baselines. Such a report is trustworthy only under a hidden premise, namely that the baselines received the same search effort as the method. The loop makes this premise fragile. It keeps editing and re-scoring the method while each baseline typically runs once at its defaults, and the report records the gain but not the number of trials behind each side. A gain obtained in this way can be leak-free, correctly measured and honestly reported, so existing audits of benchmark choice, leakage, metrics and post-hoc selection cannot tell how much of it was bought by search. The question is pressing because recommendation harnesses already feed such gains into papers and deployment decisions. To solve this problem, we present Tare, a budget-parity audit that reads the search budget of each side from the run's trace and re-scores the baseline at the method's budget with a reference curve estimated once per benchmark. It splits every claimed gain into an audited gain, a tuning deficit and a reporting gap. In a controlled study that replaces the agent with a scripted keep-if-better searcher, search asymmetry alone lets each of four recommenders on MovieLens-1M beat its own default by 2.48 to 3.20 NDCG@10 points after 20 trials. The audit brings these placebo gains to within 0.17 points of zero, and only 4 of 12 positive cross-family claims survive it. On Gowalla the inflation is smaller, and for one family the audit removes only 54% of a placebo gain, which marks the limit of a random-search reference. Our audit also provides insights into how automated research should account for effort, and its code and raw results will be made publicly available. 

---
# Advances in Visual Document Retrieval: Architectures, Benchmarks, and Challenges 

**Authors**: Pranshu Chaurasia, Bhupati Bhupen Singh Mohanta, Rohan Antony Viji, Nilanjan Adhikari, Praveen Kumar Gupta, Prashant Kumar Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.31527)  

**Abstract**: Visually rich documents, such as annual reports or scientific papers, encode meaning not only in text, but also in layout, tables, and figures, whose information is not completely extracted with OCR (Optical Character Recognition) inclusive pipelines. Traditional retrieval pipelines that depend on OCR, layout detection, and text chunking are inherently lossy, discarding or distorting exactly the visual evidence that users need. This book chapter discusses the emerging field of Visual Document Retrieval (VDR), which bypasses OCR entirely by embedding document page images directly through vision-language models. We trace the progression from text embeddings through layout-aware models (LayoutLM), contrastive vision-language alignment (CLIP), OCR-free document understanding (Donut), and few-shot multimodal reasoning (Flamingo). We then present a detailed analysis of three architectural approaches that define the current design space. Multi-vector late interaction (ColPali and derivatives) retains per-patch embeddings for fine-grained matching. Dense single-vector embedding (DSE family) compresses each page into a single vector, and unified dual-mode retrieval (jina-embeddings-v4) supports both from a single model. We compare these models on the different benchmarks. We identify persistent challenges, including limited sub-page grounding, multilingual degradation, and a significant gap between visual and textual reranking effectiveness. We conclude by surveying six research frontiers likely to shape the next generation of visual document retrieval. 

---
