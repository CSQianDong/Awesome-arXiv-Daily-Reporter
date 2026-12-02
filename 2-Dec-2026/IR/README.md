# VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales 

**Authors**: Manuel Couto  

**Link**: [PDF](https://arxiv.org/pdf/2612.02360)  

**Abstract**: Online story discovery groups news articles into stories as they arrive. We present vmfstream, an online memory operating at two time scales: a one-time offline adaptation of its sentence encoder on the events of a disjoint year, and gradient-free updates of von Mises-Fisher nodes that accumulate and forget sufficient statistics with every incoming article. With one configuration chosen on a development stream and one run per test set, it reaches B-cubed F1 0.899, 0.861 and 0.877 on News14, WCEP18 and WCEP19, above SCStory and HRSTORY on every metric and test set, though with event labels SCStory does not use. It trains nothing on the stream: on one CPU thread it runs three times faster than SCStory on a GPU, with 1.3 MB of state against 260 to 480 MB. To remove the need for labelled development data, it can instead choose its granularity daily from the silhouette of its clusters, reaching the same level at over a hundred times the cost. With nothing trained, it beats every training-free baseline. LLM-generated node narrations let an LLM reader assign held-out articles at least as well as the human summary, though not significantly better than keywords, and 92% of their claims are entailed by the cited exemplars. 

---
# GovernRAG: Governance of Retrieval and Response Generation 

**Authors**: Madhav Sunil, Tasneem AS  

**Link**: [PDF](https://arxiv.org/pdf/2612.02208)  

**Abstract**: Industrial maintenance assistants use Retrieval-Augmented Generation (RAG) to answer questions from equipment manuals, standard operating procedures, inspection reports, and troubleshooting records. Access-aware retrieval, document versioning, evidence tracking, grounding checks, and abstention address individual failure modes, but do not jointly preserve the scope of a human deployment approval as sources and their derived indexes change. GovernRAG introduces a governance layer with two contracts. The Knowledge-Scope Contract records an immutable deployment snapshot of approved document and chunk identifiers, source-file hashes, logical index manifests, and retrieval settings. Dense and sparse retrieval are restricted to this snapshot before evidence reaches the reranker or language model. A source or index mismatch marks the contract stale and blocks inference until human reapproval. The Grounding Contract assesses evidence sufficiency, checks claims against retrieved context, allows one repair attempt, and otherwise abstains. We evaluated GovernRAG in a pilot comprising a ten-query poisoned-knowledge experiment and forty live requests across four retrieval configurations. Each unrestricted configuration (dense and hybrid) returned 9 out-of-scope chunks among 50 retrieved results and crossed the approved boundary in 6 of 10 live queries. No out-of-scope chunks were observed for human-scoped retrieval or GovernRAG. GovernRAG detected all five simulated fingerprint mutations. The heuristic verifier abstained on 4 of 8 answerable queries, reducing task success to 50.0%. The pilot supports the feasibility of approval-bound retrieval governance and identifies verifier quality as the main practical limitation. 

---
# Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval 

**Authors**: Huang Hui, Zhu Haotian, Velcin Julien  

**Link**: [PDF](https://arxiv.org/pdf/2612.02064)  

**Abstract**: Multi-document question answering requires retrieving a complete set of supporting documents, yet initial retrieval can return many relevant documents while missing a critical bridging piece, leaving the evidence set incomplete. Simply retrieving more documents with the unchanged question rarely fills this gap, as a missing document may share little overlap with the question. Existing dense pseudo-relevance feedback (PRF) methods refine queries using retrieved passages for general relevance rather than missing evidence, whereas large language model (LLM) agents guide iterative search but incur multi-second generation latency. We propose Selective Feedback Retrieval (SFR), a lightweight two-pass framework over a frozen encoder and document index. SFR selects a few informative sentences from first-pass results, encodes them with the question, and applies a small query-vector adjustment for one supplemental search. Across HotpotQA, 2WikiMultiHopQA, and MuSiQue on two dense encoders (BGE and MPNet), SFR improves evidence completeness by 7.4 % to 25.1 % with BGE over one-pass retrieval. SFR (BGE) matches or exceeds Search-R1 in under 42 ms per query, running over 60x faster than LLM agents and 8 to 12x faster than EfficientRAG. We will release our code for the community. 

---
# Personalized Query Suggestion via Reinforcement Learning with a Production Search Engine in the Loop 

**Authors**: Nayoung Choi, Xiaokai Wei, Shengjian Chen, Vincent Su, Jinho D. Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02013)  

**Abstract**: Personalized query suggestion guides users toward what to search for by recommending queries tailored to their interests. Most prior work optimizes how appealing a suggested query is, but in production the query should also return search results the user finds valuable. On a large-scale gaming platform with a continually growing catalog, we train a small LLM to generate query suggestions from a user's recent play history via reinforcement learning, with the production search engine as the environment. Each query is rewarded by how well its search results cover the user's future game interests, and the query set is further rewarded for covering them jointly. On unseen users and later time periods, the trained model improves Hit@10 and Recall@10 by 9.5% and 11.3% over the initial model, and training with both rewards improves set-level recall@10 by 9.5%. This shows that a production search engine can serve directly as a training environment for personalized query suggestion, steering suggestions toward better search results. 

---
# Constraint-Gated Recommendation for Patient-Oriented Health Recommender Systems: A Unified Formal Framework and a Simulation Study 

**Authors**: T.V. Afanasieva  

**Link**: [PDF](https://arxiv.org/pdf/2612.01939)  

**Abstract**: Health recommender systems (HRS) that address patients and lay users directly must produce recommendations that are not only relevant but clinically safe and explainable, often for users with little or no interaction history. The recommender-systems literature offers three formulations of the recommendation task - rating prediction, learning to rank, and semantic search in a knowledge model - but they are usually described with incompatible notation and evaluated with different criteria, which makes it hard to decide how to combine them in a patient-oriented system. This paper makes three contributions. First, we restate the three formulations in a single notation and compare their inputs, objectives, quality criteria, cold-start behaviour and safety guarantees. Second, we propose a constraint-gated hybrid (CG-Hybrid) in which hard clinical constraints from a knowledge base define the admissible candidate set, and a fuzzy knowledge utility and a pairwise learning-to-rank model are fused only inside that set. Third, we evaluate the framework in a fully synthetic simulation of 2,000 patients and 120 lifestyle-recommendation items with five contraindication rules. Across five seeds, CG-Hybrid reached NDCG@5 = 0.884 0.005 with no contraindicated items in the top five, against 0.674 0.009 and 6.5 % unsafe items for an unconstrained pairwise ranker and 0.603 0.021 for a knowledge-only recommender. Using the same knowledge utility as a soft score without the gate still left 7.0 % contraindicated items, so safety came from the gate rather than from the knowledge utility itself. The guarantee held only as far as the knowledge base was complete: removing one rule raised the share of contraindicated items to 1.5 %. The gated hybrid concentrated recommendations in fewer categories than the unconstrained ranker; a simple category quota restored diversity at a cost in NDCG. 

---
# AdLoop: An Agentic Feedback Loop for Domain-Specific LLMs Post-Training in Local-Life Service Advertising 

**Authors**: Long Zhang, Mengting Li, Hao Jiang, Sheng Yu, Fei Pan, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01814)  

**Abstract**: Large language models (LLMs) often struggle to make reliable decisions in specialized domains where key concepts and decision rules are underrepresented in general-domain corpora. Local-life advertising exemplifies this challenge: sparse ad cues leave critical business semantics---such as the actual decision maker and fulfillment constraints---implicit. Adapting LLMs to acquire such semantics requires labor-intensive cycles of supervision construction, evaluation, error analysis, and data revision, motivating agent-based methods that automate data synthesis, refinement, and weakness discovery. However, these methods either generate supervision in a single pass without evaluation-driven revision or operate within predefined training, evaluation, and task spaces and rely on diagnostics based on task-level error categories or free-form capability descriptions. Consequently, they cannot form an end-to-end feedback loop that starts from raw business signals, localizes weaknesses at the business-semantic level, and reconstructs supervision accordingly. We present AdLoop, a closed-loop post-training framework in which four specialized agents construct supervision and diagnostic benchmarks from raw business signals, localize field-level weaknesses, and reconstruct supervision through feedback. The Ad Understanding Card serves as a shared semantic interface across agents, mapping cross-task failures to actionable semantic fields that guide supervision reconstruction. Card-Chain Learning (CCL) further uses the Ad Card as output-side intermediate supervision before the final answer. On LocalAds-Bench, AdLoop improves Qwen3-8B accuracy from 60.24% to 69.67%, outperforming Llama-3.3-70B and most of the proprietary models evaluated under the same protocol, while incurring only a 0.44% average drop from the base model across five general-capability benchmarks. 

---
# BASIS: Bridging Hard and Soft Semantic IDs for Graph-based Recommendation 

**Authors**: Yang Cao, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01761)  

**Abstract**: Knowledge graphs (KGs) enrich recommender systems with explicit item semantics, but their effectiveness depends on the coverage and distribution of item-side relational evidence. In real-world KGs, some items have rich semantic neighborhoods, whereas others receive few or no informative relations. Existing knowledge-aware recommenders improve the encoding of observed graph structures, but remain constrained by the relations available in the original KG. Content-based Semantic IDs (SIDs) provide catalog-wide discrete representations, yet content-only quantization is not guaranteed to preserve KG-induced item relations. BASIS is a KG-guided hierarchical SID framework that treats the observed KG as a relational teacher and transfers the learned semantics to graph-based recommendation through a frozen--adaptive dual interface. BASIS first learns residual semantic codes from item content, while shared-entity consistency and graph-level alignment organize the discrete space according to KG evidence. It then converts selected hard codes into typed item-to-code edges and initializes the corresponding code entities with pretrained codebook vectors, which remain frozen as stable semantic anchors. In parallel, a differentiable SoftSID pathway adapts a separate codebook copy to recommendation supervision and injects the resulting semantic representation as a residual item feature. Experiments on MIND-F, Alibaba-iFashion-small, and KGRec-Sound with multiple knowledge-aware recommendation backbones show that BASIS consistently improves all three native backbones. The gains are most pronounced on MIND-F, where item-side KG coverage is sparse, and remain significant on Alibaba and KGRec-Sound under denser KG regimes. 

---
# Aligning Where It Matters: Critical-Branch Preference Optimization for LLM-based Generative Recommendation 

**Authors**: Ruifeng Ren, Shaojie Zhu, Yudong Li, Jingsen Zhang, Yong Liu, Chengxiang Zhuo, Zang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01649)  

**Abstract**: Generative recommendation increasingly represents items with hierarchical Semantic IDs (SIDs) and formulates next-item prediction as autoregressive token generation. While pretrained large language models (LLMs) have shown strong potential for SID-based recommendation, how they exploit the internal structure of SIDs remains insufficiently understood. In this work, we conduct a fine-grained analysis of hierarchical SIDs in LLM-based generative recommendation. We find that the advantage of pretrained LLMs is highly concentrated at early SID levels, which are both sufficient and necessary for recovering item semantics and are more critical for preserving behavior-relevant information. This observation motivates us to explicitly optimize early SID decisions through preference learning. However, we show that standard Direct Preference Optimization (DPO) is mismatched with autoregressive SID generation: suffix tokens introduce both margin-scale and gradient-direction interference, such that improvement of the critical decision cannot be guaranteed. To address this issue, we propose Critical-Branch Direct Preference Optimization (CB-DPO), which applies preference supervision directly at the first-divergence position of each preference pair, providing a cleaner optimization signal and guaranteeing an increase in the critical margin. Experiments on KuaiRec and KuaiRand-1K demonstrate the effectiveness of CB-DPO across both LLM-based and LLM-free generative recommendation models. 

---
# Semantic IDs Are Interfaces: Stability-Constrained Evolution for Continual Generative Recommendation 

**Authors**: Jinfeng Xu, Zheyu Chen, Ziyue Peng, Shuo Yang, Jinze Li, Jian Chen, Wenhao Yuan, Shujie Li, Victor Leung  

**Link**: [PDF](https://arxiv.org/pdf/2612.01572)  

**Abstract**: Generative recommender models represent items as discrete semantic IDs and generate recommendation lists as token sequences. This design makes item identifiers more than bookkeeping devices: they become the model-facing interface between a dynamic catalog and an autoregressive recommender. In continual environments, refreshing semantic IDs can improve adaptation to newly observed interactions, but it can also migrate the token targets of old and frequent items. Such migration perturbs historical sequences, weakens previously learned token-embedding alignment, and can waste substantial computation without proportional ranking gains. This paper studies \emph{stability-constrained semantic ID evolution}, a continual recommendation problem that jointly optimizes ranking utility and interface migration cost. We first show that unconstrained semantic-ID evolution can create high support-weighted and head-item code churn, revealing a mismatch between code adaptivity and serving stability. We then propose SCOPE, a deployment-layer method that treats updated codes as candidates and selects only the migrations expected to improve recommendation while satisfying explicit stability constraints. SCOPE supports lightweight drift-based utilities and teacher-rank-aligned utilities, and admits budgeted selection with interpretable migration controls. On continual Amazon recommendation benchmarks, SCOPE improves H@10 and N@10 over full migration across the evaluated dataset-period comparisons, while reducing support-weighted churn by up to 82.7\%, test-sequence position perturbation by 57.2\%, and consistently suppressing migrations among high-support head items. These results suggest that continual generative recommendation should evaluate not only how well semantic IDs adapt, but also how reliably their token interface evolves. 

---
# Yuanbao-Reranker v1.5: Joint Pruning of FFN Width, Attention Heads, and Layer 

**Authors**: Jiahao Cao, Dezhi Ye, Hongyuan Xu, Jie Liu, Haijin Liang, Haibo Shi, Jin Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.01429)  

**Abstract**: Decoder-based rerankers are accurate but costly per candidate. Yuanbao-Reranker v1.5 combines activation--weight FFN-channel selection, optional grouped-query-attention (GQA) group pruning, and ranking-aware recovery before truncating a decoder suffix. The exported models remain dense and retain the native scoring interface. Two checkpoints are released with 0.410B and 2.370B parameters, reaching five-panel mean nDCG@10 ($\times100$) of 69.50 and 71.59. A 2.527B intermediate variant reaches 72.14, compared with 73.63 for the published v1 baseline, at 37.15\% fewer parameters. Across ten joint targets from six source checkpoints spanning Qwen3, Qwen2, and Gemma, parameters decrease by 31.16--41.07\% and analytical decoder FLOPs at 2,048 tokens by 39.35--49.25\%, with Avg. decreases no greater than 2.06 points relative to the published baselines. These results assess pruning together with recovery training. Single-accelerator measurements on the released Yuanbao checkpoints show lower inference cost at both scales. The 2.370B target achieves a 1.49$\times$ median end-to-end speedup on 100-candidate FiQA2018 queries at candidate batch size 1 under eager PyTorch. 

---
# Retrieval Fairness vs. Generation Fairness: An Analysis with Fair Ranking Data from NTCIR and TREC 

**Authors**: Hanpei Fang, Sijie Tao, Tetsuya Sakai  

**Link**: [PDF](https://arxiv.org/pdf/2612.01339)  

**Abstract**: Fairness in Information Retrieval (IR) is typically evaluated over retrieved rankings, but Retrieval-Augmented Generation (RAG) changes how retrieved information is ultimately presented to users. Recent work has shown that generation-stage fairness can differ from retrieval-stage fairness, yet it remains unclear whether fairness relationships among retrieval runs are preserved after generation. We study this question using participant runs from the NTCIR FairWeb-1/2 tasks and the TREC 2021/2022 Fair Ranking tracks. Using the Group Fairness and Relevance (GFR) framework, we measure group fairness (GF) at both the retrieval and generation stages across 14 open-source generators from five model families. Topics with higher retrieval-stage GF generally have higher generation-stage GF, but generation-stage GF is lower on average across all datasets. Moreover, generation can change the fairness-based ordering of retrieval runs, such that a run that is fairer at retrieval is not always fairer after generation. The retrieval--generation GF gap also varies with model size, but larger models do not consistently yield smaller gaps. These findings show that retrieval-stage fairness alone is insufficient to characterize the fairness of RAG outputs. 

---
# Structure Diffusion Quantization: Learning Stable Coarse-to-Fine Semantic IDs for Generative Recommendation 

**Authors**: Cong Xu, Zihan Liao, Lingxiao Wei, Jun Wang, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01219)  

**Abstract**: Residual Quantization (RQ) has been widely adopted for constructing item semantic IDs in generative recommendation. While previous efforts have focused on incorporating collaborative information through elaborate training objectives, the residual quantization strategy itself has rarely been examined. In particular, RQ still suffers from two fundamental limitations. (I) Hierarchy: residual quantization greedily encodes as much information as possible at each stage, yet provides no principled guarantee of the desired coarse-to-fine hierarchy. (II) Stability: RQ-based quantizers are known to be sensitive to codebook initialization and checkpoint cherry-picking, resulting in unstable performance and poor reproducibility.
In this paper, we propose Structure Diffusion Quantization (SDQ), which interprets residual quantization stages as discretized graph diffusion at different time steps. SDQ offers three key advantages. First, based on Dirichlet energy, SDQ formally characterizes the common information encoded at each quantization stage, enabling an energy-guided hierarchical organization of semantic IDs. Second, it directly incorporates structural priors into quantization, facilitating collaborative information injection without elaborate loss designs. Third, it improves data utilization by providing broader supervision to code vectors on average, leading to more stable optimization and faster convergence. By enforcing forward--backward consistency in graph diffusion, SDQ-KMeans and SDQ-VAE substantially outperform their RQ-based counterparts in hierarchical structure, training stability, and downstream recommendation performance. 

---
# EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG 

**Authors**: Yujun Lin, Pengfei Jiao, Dalin Zhang, Yuling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01200)  

**Abstract**: Retrieval-augmented generation (RAG) depends on effective use of retrieved evidence. Once evidence availability is fixed, how that evidence is organized becomes a distinct, reasoner-dependent optimization target. We hold retrieved evidence and the downstream reasoner fixed, optimizing only a compact planner that generates structured reasoning blueprints. Useful blueprints are non-unique, making single-reference supervision incomplete, while evaluating each rollout requires costly frozen-reasoner execution. We propose Execution-Grounded Blueprint Optimization (EGBO), an RL framework that decouples one-time execution calibration from repeated policy optimization. Before RL, an SFT-initialized planner samples candidate blueprints for each training question; the frozen reasoner executes each candidate once, and the realized utilities form a static, question-local cache. During RL, question-local similarity matching transfers these cached utilities to new rollouts as an execution-grounded proxy reward, combined with task and structure signals under standard GRPO. This design updates only the planner and requires no additional reasoner calls inside the policy-optimization loop. Across six QA datasets and two frozen reasoners, EGBO achieves the strongest aggregate performance among the evaluated RAG pipelines and improves macro-average EM and F1 over the strictly matched Base-GRPO control under both reasoners. Under controlled HotpotQA distractor injection, EGBO maintains higher answer accuracy and produces shorter complete planner outputs. At ten distractors, automatic reference-alignment diagnostics detect fewer positive distractor references for EGBO than Base-GRPO (0.86 vs. 2.33 per example), with high annotated support-chain retention (0.980 vs. 0.991). These observations concern complete blueprints, which include planner-generated answers as well as structured evidence. 

---
# Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation 

**Authors**: Wei Yang, Zihan Lin, Zhishan Jiang, Yiqun Chen, Yu Xia, Rui Zhong, Jiaxin Mao, Cheng Chen, Huan Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.01134)  

**Abstract**: Modern recommender systems leverage heterogeneous recommendation pathways to capture different aspects of user preferences, while large language models (LLMs) offer new opportunities for contextual understanding and personalized decision-making. However, richer recommendation evidence does not necessarily translate into better recommendations: relevant items may be overlooked during candidate selection, while retrieved items may remain under-ranked due to insufficient contextual preference modeling. This raises a central challenge for agentic multi-path recommendation: how to effectively coordinate heterogeneous recommendation evidence and translate it into personalized decisions. To address this challenge, we propose Agent-R, a multi-agent recommendation framework that connects two complementary processes: candidate consideration and contextual preference refinement. Specifically, a Planning Agent coordinates heterogeneous recommendation pathways to adapt candidate selection under a fixed budget, while a Ranking Agent leverages user memory, contextual information, and existing recommendation signals to refine personalized rankings. Extensive experiments across diverse recommendation domains demonstrate that Agent-R improves candidate coverage and ranking quality, achieving an average relative improvement of 17.8% in Recall@10 over the strongest multi-route fusion baselines. Further analyses reveal how candidate adaptation and contextual ranking contribute to final recommendations by discovering relevant items and refining personalized preferences. 

---
# Scenario- and Value-Aware Model Scaling for Ad Ranking on Heterogeneous Traffic 

**Authors**: Cuiwen Che, Wangbin Sun, Xiaolong Zhai, Xin Shi, Hao Chen, Zijin Yang, Shijie Quan, Shudong Huang, Haijie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00834)  

**Abstract**: Scaling up dense parameters has become an effective way to improve industrial ranking models. In advertising, however, a single ranking model often serves highly heterogeneous traffic: in Tencent's advertising system, over ten thousand ad slots span diverse platforms, scenarios, and media, and the top 20% of requests account for over 80% of revenue. Under such traffic, uniform scaling is both costly, because inference cost grows across all requests while incremental revenue concentrates in a few slots, and less effective, because weakly represented scenario signals are diluted as the model grows. We propose Moira, a framework that co-designs model expressiveness and inference-resource allocation. Its Multi-Scenario Mixer (MoMixer) injects scenario information at tokenization and into every block through scenario-aware gating and token prefixes, and sparsifies token mixing to keep sparse scenario features from being dominated. Moira jointly trains a full and a lite branch over a shared embedding table and routes each request by the commercial value of its ad slot, reserving the full branch's capacity for high-value requests while serving low-value traffic at low cost. Offline, MoMixer outperforms RankMixer and RankUp at comparable parameters and floating-point operations (FLOPs) and yields token representations of higher effective rank. Online, Moira scales the ranking model to 16.7 times the parameters of the production baseline while increasing total serving resources by only 11.7%, and a 12-day A/B test shows a 1.96% gain in overall gross merchandise value (GMV). Moira is now fully deployed in production. 

---
# SiftMax: Progressive MaxSim Reranking with Quantization Bounds for Multi-vector Retrieval 

**Authors**: Ximu Zeng, Yutong Gou, Boyuan Wu, Alexandr Guzhva, Li Liu, Themis Palpanas, Kai Zheng, Cheng Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.00706)  

**Abstract**: Multi-vector retrieval captures fine-grained query-document interactions through MaxSim scoring, but evaluating these interactions remains expensive even after a dense retriever narrows the corpus to a candidate set. We present SiftMax, a progressive MaxSim reranking framework that uses quantization bounds to prune uncompetitive candidates and selectively refine token-level similarities. SiftMax composes RaBitQ inner-product bounds into token-level maximum similarity bounds and document-level MaxSim bounds. It first evaluates inexpensive 1-bit codes to filter candidates, then selectively accesses additional quantization bits for higher-precision scoring. To strengthen pruning, we derive a centroid optimization objective targeting expected squared inner-product error bounds, using the unit-norm property of ColBERT query vectors. We further introduce query bound propagation, which exploits similarities among query vectors to bound unevaluated token interactions and enable earlier document termination. Vector-pair skipping and early termination further reduce higher-precision computation, and final ranking uses quantized score estimates without retaining the original document vectors. On Science, at a MaxSim-ranking recall of 0.90, a pipeline with dense retrieval and SiftMax achieves 9.1x and 10.1x the QPS of PLAID and LEMUR, respectively. 

---
# Beyond Global Top-k: Certified Soft Aggregation over Semantic Facets 

**Authors**: Jiacheng Ding, Xiaofei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00507)  

**Abstract**: Search, recommendation and RAG applications increasingly ask aggregate questions of semantically retrieved content, such as the average rating of reviews about battery life per category. The standard pipeline answers them with one global top-k vector search followed by aggregation. We show that a single global ranked list is a poor plan for this query shape: it guarantees neither facet coverage nor bounded omitted weight. On a 1.35M-review catalogue with 33 categories, a top-100 retrieval answers only ten, because semantically similar items concentrate in few facets, not because the budget is small. Per-facet (grouped) retrieval repairs coverage and is our strongest baseline, but it still reports no error bound.
We treat grouped relevance-weighted (softmax) aggregation as a database operator: per group a Nadaraya-Watson kernel regression estimator, evaluated with the max-shifted online softmax accumulator under exact predicates. We contribute (i) an overflow-safe mergeable execution with 40 bytes of state per facet, where plain SQL fails differently in two engines and PostgreSQL aborts on underflow even in the textbook max-shifted rewrite; (ii) incremental maintenance in which insertion and ordinary deletion are constant-time state updates, four to five orders of magnitude cheaper than recomputation, while deleting a facet's anchor costs one pass over that facet; and (iii) a deterministic per-facet error bound, the omitted softmax weight times the group's value range, with a plan that proposes a truncation from a sketch, verifies it against the true omitted mass, and repairs any facet that misses. Measured in our engine on three corpora (Amazon Reviews, StackExchange, IMDb), every delivered answer met its declared error budget. A row-count analysis assuming a score-ordered per-facet candidate generator shows the same bound could certify answers while reading 0.6-9.3% of the rows. 

---
# Approximate Reverse Indexing for Ephemeral Content Retrieval 

**Authors**: Joseph Zhu, Nicholas Yang, Hongxi Jin, Haoteng Yin, Hui Miao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00284)  

**Abstract**: Live streams are available only while a creator is broadcasting, creating a distinct content-retrieval problem for recommendations. Retrieving relevant live streams at scale requires freshness, coverage across long-tail watch histories, and low compute cost. Existing approximate nearest-neighbor (ANN) architectures cannot satisfy all three requirements at once: batch indexes go stale, while streaming scans demand high serving compute. We present Approximate Reverse Indexing (ARI), which exploits the asymmetry between serving query rates and candidate publish rates. At publish time, ARI matches active streams against a shared static seed index and writes them to key-value posting lists, keeping serving compute low while maintaining freshness. To satisfy coverage, ARI adds a 1-NN lookup over the same seed index at query time. We deployed ARI in YouTube Live's recommendation system, where it more than doubled item hit rate and increased live-stream views by 1.30% and daily engaged users by 1.16% over an exact reverse-indexing baseline using five times fewer seeds, while keeping serving compute independent of active corpus size. 

---
# OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights 

**Authors**: Yanqing Liu, Letian Zhang, Huaxiu Yao, Zeyu Zheng, Yuyin Zhou, Cihang Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.02432)  

**Abstract**: Industry labs offer leading multimodal embedding models only via proprietary APIs (e.g., Google, Amazon, ByteDance) or open weights (e.g., Alibaba, Tencent, NVIDIA), without releasing their full post-training data, recipes, and code. We present OpenEmbed, a family of 0.8B-9B multimodal embedding models with frontier-competitive performance and fully open post-training. Built on Qwen3.5 backbones over 122 datasets (51M curated query-target pairs), our two-stage recipe pairs contrastive learning with decoupled distillation. Across 2B-9B, OpenEmbed matches or approaches leading industry models on MMEB-V2, scoring 81.1 on its 36 image tasks (including a state-of-the-art 97.6 on grounding) and 82.4 on 24 visual-document tasks at 9B. OpenEmbed-2B exceeds the strongest prior fully open 2B model (VLM2Vec-V2) by 14 points on images and 11 on visual documents. OpenEmbed-9B also surpasses public benchmark results for Google, Amazon, and Voyage APIs on DOCCI and ViDoRe V3. Controlled ablations show that broader task coverage, lightweight vision adaptation, explicit page negatives, and decoupled distillation drive these gains. We release our data, code, and weights to support fully reproducible multimodal embedding research. 

---
# Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics 

**Authors**: Michael Kurian, Carlos Monroy  

**Link**: [PDF](https://arxiv.org/pdf/2612.02310)  

**Abstract**: Many existing Natural Language Processing (NLP) methods described as semantic fail to detect the destruction of meaning when text is shuffled, exposing a discriminant validity gap in computational semantics. We introduce Symbolic Category Entropy (SE or S$\Sigma$, a metric that information-theoretically measures motif concentration. Motifs are defined as semantic categories indexed by certain tokens (words or phrases). Symbolic Category Entropy tracks an important theoretical construct for semantics: the narrative semantic motif structures theorized by Lubomir Dolezel. A Shuffle Test is applied to seven widely-used NLP methods and to SE on two datasets, Genesis 1-3 (KJV) and Tolkien's The Fellowship of the Ring. No comparison method achieves Strong detection (d >= 1.5) on sentence-shuffle; SE is the only method to do so (d = 1.70, LOTR), and the only method achieving Strong on both word-shuffle and sentence-shuffle simultaneously. Symbolic Category Entropy is quantified via Cohen's d on the per-window $\ell_2$-norm of the S$\Sigma$ KL-contribution vector and visualized using heatmaps. SE consistently shows distinguishable outputs that contrast original, word-shuffled, and sentence-shuffled versions of corpora. This demonstrates order-sensitive semantic measurement where all seven comparison methods fall short. 

---
# D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory 

**Authors**: Nayoung Choi, Jonathan Zhang, Jinho D. Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.01976)  

**Abstract**: AI assistants now accumulate conversation history spanning days, months, or years, making retrieval of past context essential for grounded responses. Users may seek specific details from prior interactions, either explicitly through history search or implicitly during ongoing conversations. Unlike typical document retrieval in RAG settings, dialogue history forms a coherent sequential discourse in which the meaning of an utterance depends on its surrounding context. Existing approaches construct dialogue retrieval units through segmentation, summarization, or hybrid memory construction, but these units are constructed offline and therefore cannot adapt to the information needs expressed by the current query. We propose D-ACR (Dialogue-Aware Context Retrieval), which dynamically identifies relevant segments at query time via KadaneDial, our adaptation of Kadane's maximum-subarray algorithm to the dialogue domain. Across four conversational memory benchmarks and four backbone LLMs, D-ACR achieves the highest retrieval hit and recall while retrieving fewer turns than other strong methods, and maintains stable performance regardless of the backbone LLM. 

---
# KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory 

**Authors**: Lin Zhu, Jiahao Hui, Junxiu Chen, Xining Ran, Qiujia Ji, Yishen Hu, Siyuan Zhang, Jingdong Shu, Zetai Jiang, Yiyi Chen, Tian Tian, Yeshou Cai, Gong Chen, Haijie Gu, Jie Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01942)  

**Abstract**: Advertising, recommendation, and commercial agents require reusable user understanding, yet implicit user behavior is noisy and fragmented. Lifelong user memory distills this behavior into traceable facts and incrementally aggregates them into structured memory objects. This is a long-horizon, multi-turn decision-making task. Conventional GRPO assigns a shared trajectory-level reward, obscuring individual turns' contributions, carrying over scores from inherited memory, and entangling quality with penalties. We propose KuaFu-Credit, a reward-penalty-decoupled framework for turn-level credit assignment through differencing. Each turn's advantage combines a trajectory-level baseline with separately normalized quality and penalty differences. Counterfactual differencing re-evaluates the previous turn's memory objects using the current turn's input, holding the evaluation input fixed to reduce contamination from inherited memory and noise from changing inputs. A penalty-weight curriculum counteracts collapse to empty memory output, while span credit further refines advantages at the memory-object level. Experiments on an SFT-tuned Qwen3.5-4B model ablate turn-level differencing, dual-axis decoupling, and the curriculum, and compare against ProxMO. The benefits depend strongly on task difficulty: KuaFu-Credit leads on moderately difficult tasks, while its curriculum variant overtakes it on longer tasks. Removing differencing or axis decoupling harms key-information retention on long trajectories. In downstream incremental evaluation, KuaFu-Credit improves over the SFT base model by 1.8 percentage points, rising to 3.0 points with the curriculum; removing axis decoupling instead reduces performance by 0.7 points. These results support structured credit assignment for long-horizon memory construction with dense rewards and no natural stage boundaries. 

---
# Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability 

**Authors**: Kirill Zhgutov, Vasily Alekseev, Konstantin Vorontsov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01863)  

**Abstract**: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and subtracted its highest mean in any other eligible chain of the document. For model consistency with the chain annotations, we averaged all defined differences. For a topic, we averaged those from chains it led. Across corpora, posterior-weighted normalized pointwise mutual information (NPMI) had the highest mean Spearman correlation with model consistency (+0.335). The mean was -0.254 for NPMI based on each topic's ten most probable words. We ranked topics within each model by coherence and consistency, then took the median correlation for each corpus. Cosine SemantiC, which compares the topic profiles of nearby words assigned to the same topic, had the highest mean of the seven medians (+0.241). In 982 of 999 shuffles of subject labels within documents, the mean model-level correlation for weighted NPMI fell below its observed value. For cosine SemantiC, the observed mean of the seven medians lay within the central 95% of the shuffled values. 

---
# RADA: Residual-Aware Dual Adaptation for Online Traffic Allocation in E-Commerce 

**Authors**: Kaiyuan Liu, Ying Song, Haiyang Dou, Yijing Wang, Jiatao Wu, Yunxin Mao, Lu Chen, Ziyue Yang, Minghong Xia, Yifan Wang, Fei Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.01571)  

**Abstract**: Traffic steering in large-scale e-commerce can be formulated as an online matching problem that minimizes platform-wide transaction-value loss while satisfying periodic platform objectives, such as new-product incubation and support for high-potential supply. Existing approaches, however, often suffer from myopic request-level problem formulations, high computational overhead, and limited foresight into future fulfillment needs. These limitations become particularly pronounced under traffic shifts caused by frequent promotions, seasonality, and changing user trends. We propose RADA (Residual-Aware Dual Adaptation), a lightweight first-order dual-based framework that decouples request-time decisions from periodic dual updates. The learned dual variables are interpreted as the marginal costs of global constraints. RADA extends stochastic dual descent with adaptive preconditioning and a residual-aware correction mechanism, enabling efficient multi-constraint adaptation while preserving lightweight serving in production. We provide theoretical guarantees on regret and constraint satisfaction under a stochastic input model. Extensive offline replay evaluations across heterogeneous traffic regimes, together with a large-scale online A/B test on Taobao, demonstrate significant improvements. Compared with the production benchmark, RADA achieves a 12.7% relative increase in the target-supply paid-order share and a statistically significant 0.13% increase in overall search GMV. The system has remained deployed in production for nine months and has supported traffic-steering campaigns across multiple business cycles, further demonstrating its robustness and practical value at scale. 

---
# Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency 

**Authors**: Bhavya Yajush Awasthi, Amit Khaparde  

**Link**: [PDF](https://arxiv.org/pdf/2612.01130)  

**Abstract**: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through this http URL. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a legal claim. Qwen2.5-1.5B achieved a structural usability rate of 1.00 but a citation-grounded response rate of 0.16. Llama-3.2-1B achieved a structural usability rate of 0.92 and the highest mean end-to-end throughput (6.21 tokens/s), while Phi-3 Mini Q4 had the highest citation-grounded response rate (0.38) but the greatest mean time to first token (69.11 s). These results show that structural usability, citation behaviour, and inference efficiency are distinct properties of local SLM-based legal RAG. The study provides a controlled comparison under a shared retrieval and generation protocol and highlights the need to evaluate citation behaviour separately from fluency and latency. 

---
# Spatial Precedent as Generative Resource: A Retrieval and Adaptation Framework for Residential Floor Plan Design 

**Authors**: Camilo Cruz Gambardella, Victor Calixto, Wanchao Su, Duncan Maxwell  

**Link**: [PDF](https://arxiv.org/pdf/2612.00528)  

**Abstract**: Generative models for floor plan design are becoming more capable of synthesising layouts from scratch, obscuring the connection between computational output and the design knowledge black-boxed in their weights. This paper presents a framework that instead makes the RPLAN corpus of 80,000 human-designed residential floor plans accessible as a generative resource. Each plan is encoded through a 64-dimensional descriptor combining a Fourier boundary signature, entrance geometry, and room composition. Given an input boundary, nearest-neighbour search returns similar precedents; the selected plan is fitted to the boundary by similarity alignment and as-rigid-as-possible(ARAP) deformation, then a geometry-aware refinement stage corrects residual defects under an invariant guard that precludes regressions, using a vision-language model only for paired-preference judgment. On 100 RPLAN plans the pipeline achieves a mean adaptation score of 0.883 (90 at or above 0.80; entrance alignment correct in 99). The approach keeps the precedent connection legible and the designer in a curatorial role. 

---
# LeanExplore Bench: A Benchmark for Lean 4 Declaration Search 

**Authors**: Justin Asher, Pietro Pellegrino  

**Link**: [PDF](https://arxiv.org/pdf/2612.00494)  

**Abstract**: We present LeanExplore Bench, a benchmark for search engines that index Lean 4 declarations. It consists of 3,200 queries about Mathlib, split evenly across four types of query: names and keywords; natural language; formal statements and proof states; and questions derived from Lean Zulip threads. Every query is paired with one or more Mathlib declarations that answer it. We report scores for four hosted engines, a BM25 baseline, and Lumen, the development version of LeanExplore. Among the hosted engines, Lean Finder leads with an MRR@10 of 83.4, ahead of LeanSearch at 73.6, Octo Search at 67.0, and LeanExplore at 48.4. Lumen, which we designed on the benchmark's development split and which searches the descriptions that the query writer saw, scores 92.5. A query often has correct answers beyond the declaration it was written for, and counting them raises the scores of the hosted engines by 8 to 12 points. The dataset and the code are public. 

---
# Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection 

**Authors**: Kainan Zhou, Janet Sung, Lu Yi, Zhaoyi Li, Hang Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00409)  

**Abstract**: Can a fact verifier lose the evidence for a conclusion even when the relevant abstract stays in view? We study this question on 20 SciFact claims, keeping two abstracts fixed and varying a third source, a procedural note. Qwen3-8B initially returns the correct verdict and a complete annotated rationale for 15 claims. A direct exclusion note leads to target-source omission and a wrong verdict on 11 of those 15. Adding a safety warning to the command yields 6 such failures. Marking all source text and adding system guidance lowers the counts to 5 and 1, respectively. Under the combined note, all six original failures disappear, but a different claim fails. Clean verdicts stay the same even as one correct answer loses its full rationale and another gains one. All six truncated responses across 160 validation calls exhaust the output budget before closing the reasoning block. A lexical ranker, Best Matching 25 (BM25), finds a complete rationale in its top three sentences on 82 of 100 additional clean claims. It also does so on the clean packets for 10 of the 11 direct-note failures. In those cases the verifier later omits a source whose supporting passage is readily located. 

---
