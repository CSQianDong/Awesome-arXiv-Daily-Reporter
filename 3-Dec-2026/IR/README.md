# FlashRetrieve: Ultrafast and High-Throughput Sparse Retrieval using GPU Acceleration 

**Authors**: Sean MacAvaney, Maik Fröbe, Ferdinand Schlatt, Antonio Mallia, Benno Stein, Nicola Tonellotto  

**Link**: [PDF](https://arxiv.org/pdf/2612.04332)  

**Abstract**: We introduce FlashRetrieve, an exact top-k sparse retrieval engine that adapts efficient query processing techniques for use on GPUs. FlashRetrieve combines (1) dynamic block-max pruning, (2) shared-memory score accumulation, and (3) a global top-k threshold shared across parallel workers. Experiments show that it can perform BM25 retrieval over MS MARCO at 39 {\mu}s/query on a single consumer-grade GPU (14x faster than the strongest exact baseline), achieving a throughput of nearly 150k queries/s when queries are batched. We find that it supports other sparse representations (including SPLADE-v3, at 78 {\mu}s/query), runs on a variety of GPU architectures and multi-GPU environments, and scales to collections that exceed available GPU memory (64 {\mu}s/query over 134M MS MARCO v2 passages, with 1.7 GB of postings offloaded to host memory). Altogether, FlashRetrieve provides faster retrieval results to end users, can handle the deluge of queries issued by agents, and may enable new applications that need top-k sparse dot products. The code is available at: this https URL 

---
# Improving Sequential Recommendation through Reinforced Serendipitous Guidance from LLMs 

**Authors**: Hongxi Cui, Yijia Sun, Xuri Ge, Jiyuan Yang, Shiguang Wu, Zhumin Chen, Qiang Luo, Yiyu Wang, Ruiming Tang, Han Li, Xin Xin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03849)  

**Abstract**: Serendipity recommendation aims to introduce unexpected yet interesting items to broaden user interests, mitigating filter bubbles and improving long-term system profits. While recent studies have explored Large Language Models (LLMs) for serendipitous recommendation, existing methods still fail to: (1) achieve low-latency exploration over a large scale of items due to the high cost of LLMs; and (2) effectively integrate serendipitous exploration with the exploitation of collaborative signals.
To address the above limitations, we propose RESELL, a novel framework to improve sequential recommendation via reinforced serendipitous guidance from LLMs. Specifically, RESELL first utilizes a teacher LLM to perform serendipitous intent reasoning from historical interactions. Then, a student LLM is trained upon the reasoning trajectories and reinforcement learning (RL) based on the recall of serendipitous items. The student LLM then serves as the model to infer serendipitous user intents. Finally, a lightweight sequential recommender (e.g., SASRec) is fine-tuned through RL to align with the serendipitous intent guidance from the student LLM, successfully integrating serendipitous exploration with sequential collaborative signals. For serving, only the fine-tuned lightweight sequential recommender is utilized to generate recommendation,without any heavy LLM computation. Experiments on four real-world datasets show that RESELL effectively improves the sequential recommender, significantly boosting recommendation serendipity while maintaining superior overall accuracy. Codes are publicly accessible via this https URL. 

---
# REAL: A Rubric- and Evidence-driven Agentic Labeling Framework for Search Relevance 

**Authors**: Yuansu Hao, Yi Lu, Li Wang, Xialong Liu, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03806)  

**Abstract**: High-quality annotations are essential for training relevance models in industrial search advertising, but large-scale manual annotation is costly and subject to inter-annotator disagreement. Although large language models (LLMs) show promise for relevance annotation, existing methods focus on individual stages, lacking holistic modeling and coordinated optimization of the human annotation workflow.
We propose REAL, a Rubric- and Evidence-driven Agentic Labeling framework that integrates evidence gathering, judgment, review, and rubric updating into a collaborative system. For evidence gathering and judgment, Judge Agent uses augmented knowledge obtained from Analyzers to make relevance judgments. For low-confidence samples, Review Agent examines alternative labels through selective counterfactual verification to reassess the initial judgment. For rubric updating, Feedback Agent diagnoses annotation errors to identify error patterns and gaps in the rubric. Rubric Agent proposes revisions, and REAL incorporates those that pass evaluation into the rubric for subsequent batches.
Experiments on four datasets show consistent improvements over baselines, with accuracy gains of up to 10.7 percentage points over the strongest baseline. An online A/B test on Kuaishou's search advertising platform achieves a 1.11% revenue increase and a 3 percentage-point reduction in the human-assessed top-8 bad-case rate. 

---
# An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs 

**Authors**: Kizzy Terra, Diogo Cortiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.03698)  

**Abstract**: When a large language model (LLM) with web search answers a question, it usually does not search for what the user wrote: it decides whether to search, writes its own queries (derived queries), and synthesizes an answer from the sources it selects, a process known as query fan-out. We propose an approach for the external audit of query fan-out through providers' public APIs, organized around seven principles: literalness, observability as data, noise floor, self-comparison, calibration, pre-commitment, and traceability. We apply it to GPT-5.6 Luna, Claude Sonnet 5.5, Gemini 3.6 Flash, and DeepSeek V4 Flash in a paired design: 12 topics from Google's 2025 Year in Search for Brazil, prompts in Brazilian Portuguese and English, simulated user origin in Brazil and the United States, and five identical executions per combination (960 API calls). Only 9% of 2,015 derived queries match the literal query, and none do in OpenAI's system; only 13% reappear verbatim across identical executions, and the decision to search flips in 18 of 192 combinations. Each system draws on its own repertoire of sources, including the provider's own video platform in Google's case (11% of sources) and Chinese domains, mostly state media, in DeepSeek's (11%). Prompt language shifts queries and sources far more than user origin does. The origin hypothesis, tested by a rule fixed before collection, remained inconclusive because the negative control reacted. The APIs expose between 3 and 9 of 13 dimensions of the process, and no provider exposes or documents how sources are selected. The full application cost US$22.61 and required no agreement with the providers. We document the design for re-application and propose the fields an API would need to return to make query fan-out auditable from the outside. 

---
# Asymmetric Query and Static Gallery Calibration for Frozen Composed Image Retrieval 

**Authors**: Jiaxuan Li, Shijie Dong, Yao Liu, Zixiang Jin, Yuewei Xue, Weicong Li, Qiao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03666)  

**Abstract**: Frozen composed image retrieval (CIR) presents asymmetric adaptation conditions: queries observe a reference image and modification text at request time, whereas gallery vectors must remain static for pre-indexed search. We introduce Ranking-Gradient Complementary Calibration (RGCC), a budgeted two-stage framework that calibrates both sides while preserving the native static index. Query-difference-text calibration (QDT) combines composed, reference-difference, and text cues into a low-rank query residual under a gallery score-perturbation budget. With QDT frozen, cross-query listwise gradients are aggregated per image, projected into its orthogonal complement, and bounded to form reusable regression targets. An image-only predictor learns these targets and folds its corrections offline into original-dimensional gallery vectors. On a task-adapted 2.13B Qwen3-VL host, RGCC improves CIRR test R@1 by 1.12 points to 54.73, FashionIQ validation Mean by 1.04 to 65.31, and zero-tuning Qwen CIRR-to-CIRCO test mAP@10 by 0.53 to 43.73. It outperforms reproduced post-hoc adapters and improves 15 of 16 frozen retriever-dataset pairs, with gains up to 5.4 points without target-CIR visual fine-tuning. Query and gallery calibration work independently or together, with zero online candidate computation for folded gallery corrections. At fixed query and Task-SVD geometry, regression achieves similar measured source quality to direct listwise ranking, improves transfer on the evaluated Qwen CIRR-to-CIRCO route, and accelerates resident-feature three-rate gallery sweeps by 2.1-5.2 times at half the peak VRAM. Ablations, ANN evaluations, and latency measurements characterize mechanism and deployment boundaries. Code will be released at this https URL. 

---
# Hypergraph Reasoning and Clustering-based Aspect Enhancement for Explainable Recommendation 

**Authors**: Quang-Huy Nguyen, Duc-Hoang Pham, Huy-Son Nguyen, Cam-Van Thi Nguyen, Duc-Trong Le, Hoang-Quynh Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.03416)  

**Abstract**: Explainable recommendation requires identifying the aspect-level rationales that drive user preferences, yet most existing methods rely on shallow interaction graphs or coarse-grained embeddings and thus fail to capture heterogeneous, higher-order dependencies among users, items, and aspects. We present H-CLARE, a graph-based framework that unifies hypergraph reasoning with cluster-aware representation learning to improve both interpretability and scalability. H-CLARE constructs a user-item-aspect hypergraph to model triadic semantic relations and applies a dual-stage attention mechanism to propagate information between nodes and hyperedges, producing expressive aspect-level embeddings. To mitigate data sparsity and computational cost, a multi-scale clustering module groups users and items into semantically coherent clusters, enabling efficient retrieval of aspect descriptors. Retrieved cluster-level evidence is integrated into a retrieval-augmented fine-tuning pipeline for a large language model, aligning generation with verifiable aspect signals and reducing hallucination. Experimental results on Yelp, Amazon, and Google datasets show that H-CLARE improves explanatory quality by up to 12.09\% in BERTScore-Precision and 20.88\% in BARTScore, while maintaining competitive stability. These results demonstrate that modeling heterogeneous dependencies through hypergraph reasoning, coupled with clustering-enhanced scalability, offers a principled and effective path toward interpretable and efficient graph-based recommendation. Resources is publicly available at: \href{this https URL}{this https URL}. 

---
# Hierarchical Conditional Transition Memory for Generative Recommendation 

**Authors**: Mingjia Yin, Hao Wang, Xinrui Miao, Luankang Zhang, Yawen Li, Feijiang Li, Peiwen Li, Xin Li, Enhong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03251)  

**Abstract**: Generative recommendation (GR) with Semantic-ID (SID) represents each item as a short sequence of semantic tokens. These tokens introduce dual-role dependencies: fine-grained token transitions capture reusable structures shared across instances, whereas next-item selection demands dynamic contextual inference over user history. Standard dense Transformers entangle both roles within uniform computations, lacking an explicit retrieval pathway for recurrent structural patterns. Our empirical investigation reveals that existing GR models fail to fully exploit such reusable transitions, hindering their representational capacity. To address this, we propose Hierarchical Conditional Transition Memory (HCTM), which decouples generation into retrieval-augmented transition lookup and context-dependent preference inference. HCTM integrates an encoder-side Item-Internal Token Memory with a decoder-side Prefix-Conditioned Transition Memory, fusing retrieved memories into hidden states via context-conditioned residual gating. Extensive experiments across three benchmark datasets demonstrate that HCTM consistently outperforms competitive baselines. In-depth analyses further confirm that the performance gains stem directly from selective transition retrieval, while the memory substantially accelerates training convergence. 

---
# Intent-guided Semantic Regularization for LLM-enhanced Sequential Recommendation 

**Authors**: Hye-young Kim, Seongmin Park, Jongwuk Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.03208)  

**Abstract**: Large Language Model (LLM)-enhanced Sequential Recommendation (SR) leverages rich item semantics to alleviate the long-tail problem. A prominent paradigm, LLM-as-Extractor, initializes item embeddings in SR models with LLM-generated representations, offering both efficiency and performance gains. However, existing methods have two limitations: (i) LLM semantics gradually deteriorate during behavior-driven training, and (ii) item-level representations fail to capture higher-level user intents shared across items and users, which can provide robust guidance under sparse interactions. To address these limitations, we propose Intent-guided semantic Regularization (IntReg), which leverages natural-language user intents as semantic guidance in training SR models. Specifically, IntReg first constructs a domain-specific intent pool. Each user sequence is then represented as a context-dependent mixture of intents, yielding a semantic distribution over candidate items. This distribution is kept frozen and used to regularize the collaborative prediction with sequence-adaptive strength, thereby preserving LLM semantics throughout behavior-driven SR training. Extensive experiments on four real-world datasets show that IntReg consistently outperforms existing LLM-as-Extractor models, achieving gains of up to 14.5% in N@10 overall and up to 22.4% in H@10 for tail items. The code is available at this https URL. 

---
# Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation 

**Authors**: Rahad Arman Nabid, Jeni Sorathiya, Stephen MacNeil  

**Link**: [PDF](https://arxiv.org/pdf/2612.02668)  

**Abstract**: Large language models (LLMs) can help instructors quickly draft programming assignments, but it can be challenging to ensure that these assignments are fully aligned with course goals, course-specific software, and programming patterns. This is especially true when instructors use pedagogical libraries or teaspoon languages. We investigate the use of retrieval-augmented generation (RAG) to generate assignments based on BRIDGES, a research toolkit and API designed to support the visualization of data structures. Results show that RAG reduces both the iterations needed to produce functional assignments and the hallucination rate, although some hallucinations persist. These preliminary results suggest that RAG may help streamline assignment creation for libraries and languages that are not well represented in LLM training data. 

---
# ColPiPNN: Lifting Partition-Based Graph Construction for Scalable Multi-Vector Retrieval 

**Authors**: Kishen N Gowda, Laxman Dhulipala, Lars Gottesbüren, Rajesh Jayaram, Tobias Rubel, Richard Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02602)  

**Abstract**: Multi-vector models such as ColBERT represent queries and documents as sets of token vectors, scored by Chamfer similarity, and achieve excellent retrieval accuracy. Multi-vector retrieval systems like PLAID and WARP rely on token-level inverted indexes (IVF). In single-vector search, by contrast, proximity graphs are the standard because they reach high recall while comparing far fewer candidates than IVF. This matters even more under Chamfer, which scores thousands of token pairs per comparison. However, Vamana-style graph building is very slow here because each insertion searches the partial graph using costly Chamfer scores. At query time, naive graph search remains slow under Chamfer even though it scores far fewer documents than IVF.
We present ColPiPNN, a native multi-vector graph index. To avoid document-level search at build, ColPiPNN extends PiPNN by partitioning token embeddings into overlapping leaves, aggregating (lifting) within-leaf matches into per-document shortlists, and pruning each with full-token Chamfer scores. At query time, it navigates on 1-bit codes of token-pooled documents with a coarse summary filter and reranks only the final candidates with high-precision Chamfer.
We evaluate ColPiPNN on 12 datasets against 8 baselines. To isolate our algorithmic gains, we re-engineered the baselines, speeding up builds by over 17$\times$ and queries by 13$\times$ on average. Against these strengthened baselines, ColPiPNN still builds 2.2$\times$ faster than the fastest competitor on average and achieves 4.5$\times$ higher query throughput at 90\% recall. On MSMARCOv2 (7.95B tokens), which no unmodified baseline can index within our memory or 12hr limit, ColPiPNN builds in 18.6 min on one machine and serves 7500 QPS at 90\% recall. ColPiPNN shows that native proximity graphs are a scalable foundation for billion-token multi-vector retrieval. 

---
# Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching 

**Authors**: Guangyuan Dong, Xuanbo Su, Yufei Luo, Haodong Jing, Jiaye Lin, Yuchao Hou, Rongchao Zhang, Jiaxin Liu, Jiayu Fang, Yangchen Zeng, Xiaojian Lin, Shuang Chen, Zhen Tian, Jiachen Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04324)  

**Abstract**: Image-text matching compares two representations tacitly assumed to describe the same content at comparable granularity. They usually do not: a caption names a handful of concepts while its image affords many more, or the reverse. We formalise this as semantic coverage imbalance and make it measurable. Our Coverage-Balance Estimator projects both modalities onto one shared dictionary of dynamic semantic atoms and combines a mass gap with a content gap. We instantiate the balance estimator using a lever-inspired formulation in which own-side salience supplies the arm and cross-modal support supplies the force, yielding a statistic that is provably symmetric, approximately scale-invariant, exactly invariant to token duplication, and equal to one only when the two coverage profiles coincide, a property that scalar capacity gaps lack. We then close the loop: a bounded guarded controller supplements the deficient modality from a train-only evidence bank, with proofs of finite termination, monotone descent, coverage-cap feasibility, mass conservation and candidate independence, so supplementation remains candidate-independent and preserves single-pass encoding. Blind human annotation validates the estimator (three-way macro-F1 0.72 vs 0.61 for the strongest learned alternative). CLoSS improves rSum by 6.2/6.1/8.7 on Flickr30K/MSCOCO-1K/MSCOCO-5K over a re-trained matched D2S-VSE baseline, consistent across all five seeds, adds 3.7 points on SugarCrepe, and by design leaves balanced pairs untouched. 

---
# Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning 

**Authors**: Fuyuan Zhang, Xiaodong Zhong, Huabi Liang, Ping Lu, Guirong Xu, Hengyuan Cao, Hui Zhang, Haidong Wang, Xiaohua Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04106)  

**Abstract**: Job-person matching is a core component of recruitment platforms. Large language models (LLMs) judge semantics better, yet deploying them here is difficult: online pipelines bound latency and concurrency, API and self-hosted inference costs scale with volume, and long chain-of-thought (CoT) tightens both. We study two scenarios and a low-cost path: resume screening must return a verdict in one minute, replacing a per-call external API with a self-hosted model; ad-invitation ranking must consume all JD-resume pairs in about ten minutes, so any slowdown misses the window. They leave one feasible region: a single small model with no-CoT inference.
We build on Qwen3-4B and organize JD dimension extraction, dimension-level matching, and overall matching into a capability ladder, with independent samples and one distillation pipeline for two-stage training: an SFT cold start followed by GSPO-based reinforcement learning (RL). On stratified evaluation sets (4,388/3,587/4,093), SFT (E9) raises the exact-match rate of both structured tasks from 23.0/14.2 to 72.4/59.8, and RL4 further to 88.4/64.1; overall matching stays near 0.64. Dimension extraction exceeds Qwen3.7-Max and DeepSeek-V4-Pro, dimension-level matching trails them by 3.6-7.8 pp yet beats Qwen3.7-Plus and DeepSeek-V4-Flash, and overall matching trades wins and losses with all four. RL gains shrink with reward verifiability: largest on extraction; on noisy semantic judgment, SFT must come first, with RL as conditional refinement.
Online experiments yield two re-ranking rules: the LLM re-ranking increment concentrates in a pCVR band, where in-band weighting helps, with limited cross-band gain; after rollout by job family, HR positive feedback rises in soft-semantic families and falls in hard-skill families, canceling out globally. LLM intervention in re-ranking should thus be opened by band and job family, not at full volume. 

---
# Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion 

**Authors**: Thu-Huong Vu, Christian Bizer  

**Link**: [PDF](https://arxiv.org/pdf/2612.03623)  

**Abstract**: Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and athletes with multi-hop attributes and the reference sources excluded, the adaptive RAG pipeline was the most accurate on every dataset across three rounds. It reached 89.9% cell accuracy against 85.1% and 70.4%, while issuing 41% fewer searches and incurring approximately 26% lower cost than the value-wise pipeline. All pipelines achieved approximately 95% precision on filled cells, so they differed mainly in how many cells they could fill. 

---
# ENCORE: Private Retrieval Beyond Vector Similarity 

**Authors**: Yunki Kim, Sunpill Kim, Hyunjung Son, Jae Hong Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.03596)  

**Abstract**: Information retrieval (IR) is widely used to obtain information relevant to a query, and a query reveals what its user intends to do; in retrieval-augmented generation (RAG), every user prompt becomes such a query. Private retrieval (PR) hides the query from the IR server, but so far at a large cost in retrieval quality: with the same encoder, Tiptoe, PACMANN and PILLAR reach only 30-47%, 54-77% and 73-91% of the nDCG@10 of non-private exhaustive search on seven text corpora. All three decide their final order by vector similarity. IR systems, in contrast, generally add a second stage that reranks the candidates with a stronger scorer, such as a cross-encoder, and adding such a stage to an existing PR protocol is not enough, since its candidates miss too many relevant documents.
This paper presents ENCORE, a two-stage PR protocol that selects candidates with quantized embedding vectors and reranks them with a cross-encoder; the client fetches the records of both stages through private information retrieval (PIR).
Because ranking is the cross-encoder's job, finer quantization buys almost nothing: on NQ, raising the bit budget from one to four bits per dimension lifts ANN recall@10 from 73.4% to 90.0% and moves final nDCG@10 by at most 0.75 points. With two bits, the first-stage database is 12.6-13.0 times smaller than at full precision, and ENCORE reaches 94-109% of the nDCG@10 of non-private exhaustive search on the seven text corpora. Across these corpora, of up to 32.9M passages, and two cross-modal workloads, ENCORE has the highest nDCG@10 on eight of the nine, even when the same cross-encoder reranks the other protocols' candidates. On the text corpora and costed on the same PIR, the two protocols closest to it in quality need 2.8-31.7 times its communication and 1.0-14.5 times its server computation. 

---
# An artist ranking system based on social media mining 

**Authors**: Amalia Foka  

**Link**: [PDF](https://arxiv.org/pdf/2612.03582)  

**Abstract**: Currently users on social media post their opinion and feelings about almost everything. This online behavior has led to numerous applications where social media data are used to measure public opinion in a similar way as a poll or a survey. In this paper, we will present an application of social media mining for the art market. To the best of our knowledge, this will be the first attempt to mine social media to extract quantitative and qualitative data for the art market. Although there are previous works on analyzing and predicting other markets, these methodologies cannot be applied directly to the art market. In our proposed methodology, artists will be treated as brands. That is, we will mine Twitter posts that mention specific artists' names and attempt to rank artists in a similar manner as brand equity and awareness would be measured. The particularities of the art market are considered mainly in the construction of a topic-specific user network where user expertise and influence is evaluated and later used to rank artists. The proposed ranking system is evaluated against two other available systems to identify the advantages it can offer. 

---
# Cross-modal Image Recommendation for News Articles by Multimodal Foundation Models-based Retrieval-Reranking 

**Authors**: Damianos Galanopoulos, Andreas Goulas, Vasileios Mezaris  

**Link**: [PDF](https://arxiv.org/pdf/2612.03476)  

**Abstract**: Retrieving relevant images for a given news article is challenging and can be considered a special version of the cross-modal retrieval problem. This notebook paper presents our solution for the MediaEval NewsImages 2025 benchmarking task. We propose a retrieval-reranking solution based on multimodal foundation models such as VLMs and multimodal LLMs, and utilizing multiple levels of textual granularity. We report the official results of our submitted runs and additional experiments we conducted internally to evaluate our runs. 

---
# Detection-Driven CSI-AoI Effective Capacity Maximization for ISAC Systems Using FBC 

**Authors**: Peina Zhao, Jingqing Wang, Wenchi Cheng, Liping Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03042)  

**Abstract**: Integrated sensing and communication (ISAC) supports sensing-assisted channel acquisition and data transmission within a unified framework, making it attractive for latency- and reliability-critical services. However, existing ISAC-based quality of service (QoS) frameworks typically characterize sensing or channel-state-information (CSI) quality within individual transmission blocks, without explicitly tracking the cross-block persistence of CSI. In practical systems, unsuccessful target detection can prevent CSI refresh and force subsequent transmissions to rely on outdated channel knowledge, resulting in progressively increasing channel mismatch. To address this challenge, this paper develops a detection-driven CSI age-of-information (CSI-AoI) effective capacity framework under finite blocklength coding (FBC). Specifically, the target detection probability is used to model the CSI update process and derive the CSI-AoI distribution and violation exponent. The CSI-AoI state is then mapped to an AoI-dependent channel mismatch model, which affects the effective signal-to-noise ratio, achievable rate, and FBC decoding error probability. Based on the resulting service process, we derive a rigorous Markovian CSI-AoI effective capacity expression, and then obtain a low-complexity approximation using the steady-state CSI-AoI distribution. The corresponding maximization problem is formulated under detection probability, sensing reliability and power allocation constraints. Numerical results show that target detection reliability, CSI aging, and decoding reliability jointly determine the sustainable service rate in ISAC systems. 

---
# Refetch times of AI crawlers: a paired comparison with Googlebot 

**Authors**: Jens E. d'Hondt, Joe Walsh  

**Link**: [PDF](https://arxiv.org/pdf/2612.02670)  

**Abstract**: AI answer engines learn about the web through three types of crawlers: training crawlers collect pages for future models, search crawlers keep the engine's index up-to-date, and user fetchers retrieve a page when a user's prompt triggers it. When a publisher changes a page, an answer engine can show the change only after one of these crawlers fetches the page again. Previous works have analyzed request counts and distinct pages, but none have measured how long a crawler takes to refetch a page. In this work, we measure the refetch time of ten crawlers (including eight AI crawlers) on Prerender customer sites using a Kaplan-Meier survival analysis, and compare it with Googlebot on the same domains in the same months. Googlebot fetched half of its pages again within 13 days on a typical customer's site. AI search crawlers are slower: OpenAI's took 28 days and Perplexity's more than 90. Training crawlers differ by operator, from 6 days for Meta's to 46 for Anthropic's and 66 for OpenAI's. User fetchers come back as often as users ask: OpenAI's took 10 days. A bootstrap and a sign test over customer accounts find these gaps significant, and they survive our robustness checks. We conclude that a change to a page can take weeks longer to reach AI search indexes than to reach Google's, and one and a half to two months to reach OpenAI's and Anthropic's training crawlers, which matters to every publisher whose prices, stock or facts change. 

---
