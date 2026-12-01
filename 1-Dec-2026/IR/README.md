# Do AI Assistants Fetch Empty Pages More? A Pre-Specified Log Study of ChatGPT-User Fetches, Referred Visits and Index Crawls on a Long-Tail Site 

**Authors**: Keisuke Watanabe, Kazuki Nakayashiki  

**Link**: [PDF](https://arxiv.org/pdf/2611.41860)  

**Abstract**: When a person asks an AI assistant a question, the assistant may fetch a web page for that person and may then send the person to it. Site owners see both events in their logs, but to our knowledge prior studies count either crawler requests or referral traffic, not both on the same pages. We report an observational log study on this http URL, a site of YouTube summary pages, covering tens of thousands of pages that ChatGPT's user-triggered agent (ChatGPT-User) fetched over four weeks (27 October to 23 November 2026). The analysis plan was fixed in a private, time-stamped commit before the outcome window; it is not a public registration and cannot be verified from outside. Three one-sided hypotheses were tested with Holm correction. H1, that empty and missing pages are re-fetched more than article pages, was not supported: the adjusted re-fetch rate ratio for empty versus article pages was 0.84 (95% CI 0.81 to 0.87). Exploratory checks show this gap is fragile (0.96 (0.94 to 0.97) with all fetches as the outcome; not statistically different from 1 (1.14, 95% CI 0.98 to 1.32) among pages with four or more pre-period fetches), so the data do not establish the opposite either. H2, that article pages receive more assistant-referred visits than empty pages, was supported: among served visits the ratio ranged from about 1.7 to 2.7 across measures (planned estimate 2.43, 2.22 to 2.66), and it is larger when requests stopped by the site's bot challenge are counted. H3, that more than 30% of fetched pages had no verified Bingbot or Googlebot crawl in the preceding 28 days, was supported (57.8%), but this measures how rarely these pages are crawled, not absence from the indexes. Pages were not randomized, so H1 and H2 are associations. The readout ran six days late, and the first three days were collected in one late run that may have lost rows; H2 and H3 should be read as exploratory. 

---
# From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation 

**Authors**: Yuxi Huang, Silin Zhou, Wenwen Zhao, Shen Gao, Shuo Shang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41578)  

**Abstract**: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve category semantics, while collaborative signals enable fine-grained discrimination for autoregressive generation from user intent to specific POIs. AlignGPR further introduces Progressive Multi-level LLM Alignment, which extends the LLM vocabulary with SIDs and progressively aligns the LLM through concept-level index-language grounding, knowledge-level trajectory preference understanding, and task-level generative POI prediction. Experiments on three real-world datasets show that AlignGPR consistently outperforms the strongest baseline, improving MRR by up to 15.99% with only supervised fine-tuning on a 1.5B LLM. 

---
# LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation 

**Authors**: Yixuan Xu, Yuheng Chen, Fan Zhang, Hailin Liu, Zhixi Xiong, Chao Yang, Yang Xiang, Chenji Pan, Can Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41409)  

**Abstract**: Generative recommenders retrieve next items by predicting discrete semantic IDs (SIDs), yet existing decoders face an acute tension among index resolution, decoding efficiency, and multi-intent expressiveness. Autoregressive decoders serialize long codes across multiple backbone passes and risk pruning valid targets via beam search. Parallel decoders score flat codes in one pass, but predicting a single set of position-wise marginals breaks intra-item codeword coupling and can tie unsupported "ghost" tuples with plausible purchases. We introduce LAMP (Language-Aligned Multi-Intent Parallel Decoding), a single-pass generative recommender that preserves codeword coupling by scoring each candidate's complete ID under multiple learned intent slots before pooling via LogSumExp. During training, a soft winner-take-all mixture loss concentrates gradients on slots that better explain the observed target, while two training-only bidirectional language objectives -- next-title prediction and item-text-to-SID alignment through the shared code head -- anchor slot specialization in discrete code space at zero inference cost. Across three Amazon domains and three seeds, LAMP improves NDCG@10 by 25.0-29.9% over RPG; on the same Qwen3-0.6B backbone, it outperforms MiniOneRec-SFT-AR by 89.2-127.9% while cutting single-request p95 latency by 4.7x-11.9x and raising batched throughput by 13.4x-78.3x. Controlled ablations confirm that bidirectional grounding significantly widens the four-slot advantage over single-readout baselines across all three domains, while item-text alignment yields its largest lifts on low-frequency targets (+37.5-71.8%). LAMP further transfers to training-free SimHash IDs, improves on Toys from 0.6B to 4B parameters, and ranks a resampled one-million-item catalog in 24.0 ms at p95. 

---
# Trust Matters: Unbiased Interleaving for Ranker Selection Under User Trust Bias 

**Authors**: Dario Simionato, Andrea Tonon, Mingxue Wang, Xiaoyue Li, Tong Gui, Xijian Ju  

**Link**: [PDF](https://arxiv.org/pdf/2611.41307)  

**Abstract**: Interleaving experiments are widely used in place of A/B tests to accelerate comparisons between ranking systems. Yet, despite their theoretical guarantees, existing "unbiased" interleaving methods can produce misleading conclusions because their analyses rely on simplified user behavior assumptions that do not hold in real-world settings. As a result, an important limitation of existing methods has remained largely unrecognized: their guarantees can fail under realistic forms of user behavior such as trust bias, where users develop trust in ranking systems and preferentially engage with higher-ranked results.
To resolve this fundamental limitation, we introduce Trust-Aware Balanced Interleaving, the first interleaving framework that provides provably unbiased ranker comparisons and fidelity under arbitrary levels of trust bias through a novel credit-attribution mechanism. We then show that existing propensity-scored interleaving methods implicitly rely on positivity assumptions that, if violated under trust bias, lead to unrecognized and uncontrolled false positives. We further show that standard propensity-scored interleaving emerges as a special case of our framework under the restrictive assumption of no trust bias, connecting prior work to a more general theoretical formulation.
We then study whether our unbiased interleaving can be extended to multileaving settings and show that naive generalizations fail to preserve fidelity. This lead us to develop an efficient pairwise comparisons framework that enables unbiased candidate selection without requiring quadratic comparisons, enabling the identification of the set of top-k rankers for subsequent A/B/n testing. Experimental evaluations demonstrate that our approaches provide unbiased ranker comparisons under trust bias and enable reliable ranker selection while retaining the sample efficiency of interleaving. 

---
# Jev-GR: Autoregressive Semantic ID Prediction with a Decision LLM for Generative Recommendation 

**Authors**: Jingyu Li, Chenhao He, Qiuyi Xin, Pengcheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41084)  

**Abstract**: Large language models (LLMs) have spurred interest in generative recommenders that use item descriptions alongside interaction histories to predict what a user will choose next. Generative recommenders retrieve items by predicting semantic identifiers (SIDs) one symbol at a time. Users who reach the same SID prefix face the same catalog-valid continuations, yet their histories can favor different subtrees. An observed item's path supplies a ranking signal only at prefixes with competing continuations. We propose Jev-GR, which encodes a user's historical SIDs, their corresponding item descriptions, and the current prefix with a Qwen backbone and an OpenJev-initialized adapter. A depth-specific projection scores the valid next symbols from one shared prefix state. Supervised fine-tuning averages each target's loss over its branching positions, and beam search ranks unseen items by the cumulative log probabilities of their paths. On the Amazon Industrial and Scientific and Tools and Home Improvement (5-core) datasets, Jev-GR achieves Recall@20 of 0.0893 and 0.0453, respectively, compared with 0.0721 and 0.0349 for the strongest baseline on each dataset. Ablation study shows that Recall and NDCG fall on both datasets when the adapter is frozen or the loss is normalized by the full SID length. 

---
# A Multi-Layer Reference-Free Completeness Framework for Retrieval Tuning in ESG KPI Extraction 

**Authors**: Kianna Kazemi, Motaz Saad, Ivan Gentile, Antonella Longo  

**Link**: [PDF](https://arxiv.org/pdf/2611.41053)  

**Abstract**: Retrieval-augmented generation (RAG) systems for ESG KPI extraction depend strongly on retrieval settings such as chunk size and retrieval depth, but selecting these settings is difficult when ground-truth answers are unavailable at scale. This paper studies retrieval tuning in an extractive ESG RAG pipeline using a reference-free evaluation framework based on data completeness. We define a multi-layer completeness framework that combines response-level completeness, field-level completeness for structured outputs, disclosure-conditional completeness, and a refusal taxonomy. We apply this framework to a parameter sweep over chunk size and top-k retrieval on a stratified set of European sustainability reports and ESG questions. The results show that retrieval parameters materially affect completeness and cost, and that the proposed framework provides a practical way to compare configurations without annotated reference answers. The framework measures output completeness rather than factual accuracy. A post-hoc, evidence-grounded multi-model audit diagnoses failure modes on a bounded sample, but it is not a reference-answer accuracy benchmark. The study supports the use of multi-layer reference-free completeness as a configuration-selection signal for ESG KPI extraction pipelines 

---
# Codebook-Based Semantic IDs in Generative Recommendation: Enabling Interface, Emerging Bottleneck 

**Authors**: Danil Gusak, Evgeny Frolov  

**Link**: [PDF](https://arxiv.org/pdf/2611.40864)  

**Abstract**: Codebook-based semantic IDs (SIDs), short discrete code sequences produced by quantization over item representations, made generative recommendation practical by turning catalog-scale retrieval into low-cardinality generation. Yet the same interface now concentrates the field's hardest questions. We revisit the canonical two-stage pipeline for SID-based recommendation - item tokenization using RQ-VAE, K-means variants, or related methods, followed by training a generator to emit the resulting codes - as a past-present-future story. Our thesis is that these identifiers succeeded as an enabling interface, but not yet as a stable theory of item identity for recommendation: a single SID must simultaneously preserve behaviorally useful similarity, protect identity under head-tail skew, survive catalog drift, align with language-model generators, and remain decodable under production constraints. We organize the present literature around five recurring fractures - objective mismatch, identity-versus-sharing tension, static codes in dynamic settings, LLM alignment tax, and serving feedback into identifier design - and argue that SID utility is regime-dependent: model capacity, catalog scale, and interaction density jointly determine whether semantic structure helps or is redundant. We close with a research agenda centered on recommendation-native tokenization, adaptive identity, explicit alignment protocols, and co-design of tokenization with serving. 

---
# CollabBank: Compact Collaborative Memory for Accurate Federated Recommendation 

**Authors**: Daewon Gwak, Jaehyun Park, Hanvit Lee, Gyuwon Je, Jinhong Jung  

**Link**: [PDF](https://arxiv.org/pdf/2611.40811)  

**Abstract**: Federated recommendation aims to build personalized recommendation models across distributed clients without collecting their raw interaction data on a central server. Effective federated collaboration requires sharing useful knowledge across heterogeneous clients. However, existing methods combine collaborative knowledge across clients without explicitly separating distinct behavioral patterns, potentially transferring irrelevant information while overlooking useful signals for a target client. Moreover, most learn such knowledge through iterative federated optimization, requiring repeated client-server rounds to update shared states.
In this work, we propose CollabBank (Collaborative Memory Bank), a novel memory-based method that casts federated collaboration as retrieval over compact server-side memories. On the server, CollabBank first uses semantically rich item embeddings from a pretrained language model to construct a small shared basis of semantic item groups and distills collaborative evidence from client groups sharing similar semantic patterns into separate memories stored in a memory bank. Afterwards, when a target client sends a compact query, the server retrieves and combines query-relevant memories from the bank and returns a client-specific memory that complements local recommendation. Once the memory bank is constructed, each client retrieves its memory through a single round. Through extensive experiments, we show that CollabBank achieves strong accuracy against its competitors and validate the effectiveness of our collaborative memory design. 

---
# CC-RankMixer: View-Centered Training of Per-Token FFNs for Industrial Ranking 

**Authors**: Chao Ma, Shun Jia, Chuan Qin, Qiangsheng Bai, Heng Li, Yang Zhang, Yang Zhao, Jiawei Kang, Li Zhang, Qiang Fu  

**Link**: [PDF](https://arxiv.org/pdf/2611.40710)  

**Abstract**: Industrial ranking models need expressive feature interactions without increasing serving cost. RankMixer uses parameter-free token mixing and independent per-token feed-forward networks (P-FFNs). We propose CC-RankMixer, a view-centered training parameterization that couples P-FFNs through a shared weight center while preserving view-specific transformations through multiplicative offsets. The learned effective weights fold exactly into ordinary independent P-FFNs before deployment, preserving the deployed P-FFN graph and its theoretical inference computation. We derive cross-view gradient coupling and effective-weight updates to characterize how shared and specialized learning signals interact. Using the original ranking loss with Adagrad, CC-RankMixer improves both AUC and LogLoss over RankMixer on KuaiRand-27K, MovieLens-1M, and industrial music. On industrial music, AUC increases from 0.7119 to 0.7245 and LogLoss decreases from 0.6190 to 0.6103. A five-day online A/B test observes gains of 3.83% in duration per play and 7.41% in duration per user. Measured view CKA and cross-view gradient-cosine statistics show greater representation similarity and alignment, providing empirical support for coordinated learning across views. 

---
# Does Positional Encoding Matter for Semantic ID-based Generative Recommendation? 

**Authors**: Yuqing Liu, Huiyuan Chen, Jingru Cheng, Geo Zhang, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.40349)  

**Abstract**: Semantic IDs have emerged as an effective representation for generative recommendation, where each item is represented by multiple discrete codes. These codes are typically serialized along the user interaction sequence into a flattened token sequence for generative modeling. However, such a formulation couples two structurally different sources of positional variation: the sequential order of user interactions and the hierarchical order induced by residual quantization. We argue that these two structures should be modeled on their respective positional axes. Based on this insight, we propose SimPos, a simple structure-aware positional modeling method that replaces the Transformer backbone's positional encoding with separate interaction-level and residual-level attention biases, requiring no additional learnable parameters. Experiments on four real-world recommendation datasets with different backbones and residual tokenizers show that SimPos consistently outperforms existing positional encoding methods, with relative gains of up to +24.88% in Recall@5. These results indicate that positional encoding matters in semantic ID-based generative recommendation, and that directly inheriting it from the Transformer backbone is suboptimal. Our code and data are available at this https URL. 

---
# When Does Query Expansion Help Agent Memory? A Multi-Seed Study of Selective Expansion and Gate Reliability 

**Authors**: Salomon Diei  

**Link**: [PDF](https://arxiv.org/pdf/2611.40323)  

**Abstract**: Long-horizon software agents store execution traces and later retrieve them with natural-language questions, so the query and the memory are written in different "languages". LLM query expansion can bridge this gap, but it costs generation on every query. We study Selective Query-Side Expansion (SQE), which expands a query with hypothetical execution traces and paraphrases only when the top-1 dense retrieval score is low, then fuses all rankings with Reciprocal Rank Fusion. Across 8 resampled memory stores with rebuilt indices (4,000 queries over SWE-smith agent steps), SQE reaches 69.4% Recall@5 while expanding 48% of queries; in a token-measured rerun it uses 55% fewer LLM tokens than always-on expansion. The observed gain over dense retrieval is 0.9 Recall@5 points (95% CI [+0.1, +1.7], Holm-adjusted p=0.092). Recall@1 drops, and the fixed top-1 gate shows no reliable gain over random selection at a similar budget. In an oracle analysis, expansion helps only 5.3% of queries and hurts 4.2%, so a perfect gate for this policy gains at most 5.3 points. We release the memory stores, per-method summaries, and analysis scripts. 

---
# ANTIDOTE: A Defense Harness for Retrieval Diversification and Evidence Consolidation in Agentic Recommender Systems 

**Authors**: Hongru Hou, Denghui Geng, Jinhui Huang, Zixi Liu, Zhitao Yin, Tiehua Mei, Weiyuan Li, Ao Xu, Hengrui Chen, Ganlin Xu, Jiaqing Liang, Deqing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40294)  

**Abstract**: Agentic recommender systems operate as proxies to bridge users with platforms. They receive requests and construct recommendations by actively querying external tools to retrieve candidates and gather evidence for reranking. However, reliance on externally retrieved candidates and review evidence introduces two distinct failure modes in the retrieve-then-rerank pipeline: limited candidate exposure at retrieval and susceptibility to review-text manipulation during reranking. To systematically investigate these issues, we construct an Agentic Recommender Systems Benchmark, ARSBench, demonstrating that retrieval-stage diversity deficits constrain downstream brand and feature coverage, while injected attribute-free subjective text can manipulate product rankings. To address these issues, we propose Antidote, a defense harness designed for agentic recommender systems. It employs a Forage module to probe locally underrepresented features and broaden candidate exposure, alongside a Sieve module that consolidates attribute-grounded claims to limit evidence-volume amplification during reranking. Extensive experiments across a vanilla LLM and four agentic recommenders show that Antidote improves retrieval diversity and recommendation quality while mitigating ranking manipulation under review-text injection attacks. 

---
# OmniPreRank: Progressive Computation Reuse for Pre-Ranking as a Step towards Unified Ranking 

**Authors**: Zhi Kou, Zhangming Chan, Yichao Liu, Jingchen Gao, Chenxi Wang, Jianqi Xie, Yan Jiang, Zhenyuan Lai, Chaochao Zhao, Wenchao Wang, Dagui Chen, Jian Xu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.40289)  

**Abstract**: Unified ranking, which replaces the retrieval-and-ranking cascade with one model, is gaining attention in recommendation, but industrial advertising systems tightly couple each stage with bidding, candidate filtering, and business rules, making wholesale replacement costly. We pursue an incremental path: stages retain their decision roles while their models and computation are progressively merged, so later stages continue earlier computation rather than restarting. We instantiate this design as OmniPreRank, a multitask Transformer that merges computation across a filter within pre-ranking. Shallow and Deep heads at two depths of a shared backbone each predict a ranking signal and the transaction value used for bidding. The shallow round scores all candidates; after bidding and engine-side filtering, the deep round resumes from retained candidates' intermediate states. GPU state caching and request routing enable continuation across requests, while lowlatency data exchange between the prediction and GPU bidding services keeps the second bidding call within the latency budget. Deployed with a 16,000 $\to$ 2,000 $\to$ 400 funnel, OmniPreRank improves consistency with fine-ranking at both depths and increases RPM by 2.14%, retaining 91.1% of the RPM gain of full-candidate deep scoring, with 36.7% fewer prediction machines than the complete production fleet serving separate LTR and GMV models under equal request load. Fully deployed in production, OmniPreRank represents a practical step toward unified ranking, enabling successive decisions to share one model and progressively reuse computation. 

---
# Diagnosing the Limits of Large Language Models for Structured Scientific Evidence Extraction 

**Authors**: Zhiyin Tan, Jennifer D'Souza, Sören Auer  

**Link**: [PDF](https://arxiv.org/pdf/2611.40039)  

**Abstract**: Scientific evidence is predominantly communicated through unstructured articles, while many downstream workflows require structured representations of study populations, variables, methods, and quantitative findings. Large language models (LLMs) offer a promising route toward automating this transformation, yet their reliability in constructing schema-constrained evidence records from parsed scientific full texts remains insufficiently understood. Evidence synthesis is a representative use case in which systematic reviews and meta-analyses require accurate, structured study information before quantitative integration can begin. We present a schema-grounded, tiered evaluation framework for structured scientific evidence extraction that increases task difficulty from single-entity identification to relational tuples and corpus-level statistical tasks. We evaluate frontier commercial and open-weight models across five scientific domains under a stricter multi-level assessment protocol, complemented by human validation of model-based judging and process-level inspection of intermediate reasoning for statistical tasks. Results reveal a clear pattern: models perform substantially better on low-complexity extraction tasks than on tasks requiring correct bindings among entities, numerical values, and methodological attributes. Intermediate-step analysis further indicates error amplification under exact downstream aggregation, where small upstream errors often prevent correct final outputs. Scaling model size yields uneven gains and does not remove these weaknesses. These findings show that recent advances have not resolved the fundamental challenges of structured scientific evidence extraction. We provide a reusable query suite and diagnostic evaluation framework to support future fine-grained benchmarks and more rigorous assessment of models for evidence-intensive scientific workflows. 

---
# Unified Slate and Top-k User Modeling Under the Mixed Multinomial Logit Model 

**Authors**: Thorsten Krause, Harrie Oosterhuis  

**Link**: [PDF](https://arxiv.org/pdf/2611.39930)  

**Abstract**: When users can choose only one of multiple recommended items, items compete with one another. Existing top-k recommendation methods ignore this competition, producing monotone recommendation lists that under-perform at drawing user engagement. Existing slate recommendation methods require complex architectures that are incompatible with top-k recommendation, rendering building and maintaining these systems expensive, especially when top-k tasks need to be served simultaneously. In this paper, we propose employing the mixed multinomial logit model (MXL) as a light-weight alternative that can perform both tasks. Similar to multi-embedding methods, the MXL learns the importance of different user needs and substitutes. Its generalistic and theoretically grounded framework can explain both top-k and slate choice behaviour. We derive an implementation of the MXL that is compatible with common matrix factorization-based recommendation models and evaluate it on synthetic and real-world data. We find that the MXL matches and even succeeds baselines on top-k recommendation tasks while producing more relevant and more diverse slates, making it a promising candidate for unifying relevance and diversity under one elegant framework. 

---
# CRAFTS: Candidate-Ranking Agent with Feedback-Refined Transferable Skills 

**Authors**: Jiayin Feng, Min Gao, Zongwei Wang, Bincheng Gu, Junliang Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.39730)  

**Abstract**: LLM-based recommendation agents have demonstrated considerable potential in understanding user preferences and supporting personalized decision-making. However, existing approaches primarily rely on instance-specific interaction contexts or case-level external memory for preference modeling. While useful, such information is often redundant and context-bound, providing limited reusable guidance for preference interpretation and candidate comparison. To address this limitation, we propose CRAFTS (Candidate-Ranking Agent with Feedback-Refined Transferable Skills), a framework that abstracts recurring patterns of preference judgment and candidate comparison from historical recommendation experiences into transferable decision skills. Given a new recommendation instance, CRAFTS retrieves the skills most relevant to its interaction context. To bridge the gap between skill retrieval and effective skill use, CRAFTS introduces skill-guided trajectory supervision. Specifically, a high-capacity teacher model generates recommendation trajectories that demonstrate when and how to apply the retrieved skills. These trajectories supervise a lightweight recommendation agent to selectively integrate relevant skills into candidate-level ranking decisions. CRAFTS further performs feedback-driven Skill Bank evolution by analyzing failed recommendation trajectories to identify missing or insufficient decision patterns and update the Skill Bank accordingly. Experiments on multiple recommendation benchmarks demonstrate the effectiveness of CRAFTS while ablation studies further validate the effectiveness of transferable skill learning and adaptive skill utilization. The source code is available at this https URL. 

---
# Beyond Single View: Cross-Modal Graph Transformation for LLM-based Recommendation 

**Authors**: Yibiao Wei, Jie Zou, Weikang Guo, Xiao Ao, Chaoning Zhang, Yang Yang, Heng Tao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2611.39580)  

**Abstract**: Large Language Models (LLMs) have recently been introduced into graph-based recommendation to enhance the semantic understanding of traditional graph-based recommendation methods, typically by converting graphs into textual sequences. However, such methods still face two major challenges: (1) long input sequences exacerbate the Lost-in-the-Middle'' problem, causing the model to underutilize information in the middle of long contexts, (2) the multi-hop and multi-relational topological dependencies in graphs are linearized into sequential text, leading to semantic flattening and weakening structural modeling capacity. To address these limitations, we propose GTRec, a framework for multimodal LLM (MLLM)-based recommendation. To alleviate semantic flattening, we transform the MITG into a visual modality, which preserves global topology and complex graph dependencies beyond linearized textual sequences. To mitigate the Lost-in-the-Middle'' problem caused by long textual inputs, we introduce Cluster-based Graph Compression (CGC), which clusters semantically similar nodes into compact descriptions while preserving the core semantics of user interests. Finally, we design a multimodal prompt template that integrates visualized MITG and compressed text into MLLMs, enabling joint reasoning across modalities. Experiments on three datasets show that our method achieves state-of-the-art performance, validating its effectiveness in recommendation accuracy. 

---
# PoTAS: Post-hoc Tail Alignment of Similarity Scores for Embedding Compatibility with Mixed Databases 

**Authors**: Jaeseok Byun, Joonyoung Chang, Taesup Moon  

**Link**: [PDF](https://arxiv.org/pdf/2611.39198)  

**Abstract**: Upgrading embedding models in deployed retrieval systems often requires costly re-embedding of the entire gallery due to embedding incompatibility. Backward-compatible methods enable new queries to retrieve old embeddings, but gradual migration results in mixed databases requiring retrieval results from old and new embeddings to be combined. We find that mismatched similarity score distributions make this combination challenging in realistic cross-model, cross-modal upgrades. To address this, we propose PoTAS, a post-hoc framework that aligns the high-score tails governing retrieval result merging without retraining either embedding backbone. It combines tail-matched calibration (TMC), which aligns score tails at partition-size-aware depths without training or reference data, with tail-focused hard-negative refinement (THN), which refines the backward adapter using high-scoring negatives. Across image-text and visual document retrieval, diverse model upgrades, and multiple adapter-based backward-compatible methods, PoTAS is the only approach that, on average, consistently outperforms the old model from the onset of migration, surpassing all baselines by substantial margins with minimal computational overhead. 

---
# Towards Explainability with a Multi-Branch Gated and Cross-Attention Hybrid Rating Predictor Recommender System 

**Authors**: Sina Heydari, Amirreza Abbasi, Mohsen Hooshmand, Amirhossein Dadashzadeh Taromi  

**Link**: [PDF](https://arxiv.org/pdf/2611.39145)  

**Abstract**: While recommender systems that combine collaborative embeddings with side features have achieved strong results on rating prediction, there remains a gap in improving prediction accuracy and robustness to sparse rating matrices, along with a need to explain how much each source contributes to a given prediction. To address these challenges, we propose a two-stage approach evaluated on MovieLens 100K and 1M. In the first stage, a Collaborative Attention Autoencoder (CAAE) learns user and movie embeddings. In the second stage, a predictor builds four interaction branches from these embeddings and the side features, and we compare two branch-aggregation mechanisms, an independent softmax gate (AFIN) and self-attention across branches before pooling (AFINca), each evaluated with frozen and fine-tuned encoders. Fine-tuned AFIN achieves the lowest RMSE, 0.9073 on ML-100K and 0.8497 on ML-1M, and cross-branch attention yields no accuracy gain. Branch-zeroing ablations show that AFIN's weights do not track branch importance, since the collaborative branch receives a middling weight yet zeroing it raises RMSE by about 17\%. In AFINca, the weights align better with the ablation effects, but all effects are small and spread across branches. Branch weights should therefore be validated by intervention before being interpreted as importance. The source code is publicly available at: this https URL. 

---
# MExAS: Measuring Exhaustive Agentic Search 

**Authors**: Lyuxin David Zhang, Dan Roth, Tomer Wolfson  

**Link**: [PDF](https://arxiv.org/pdf/2611.41869)  

**Abstract**: Language model-powered agents have become a popular approach to querying document corpora, providing users with easy access to vast amounts of data. However, prior work on agentic search has largely overlooked the problem of exhaustive search: identifying every relevant answer within a large-scale corpus. This setting is particularly important in high-stakes domains such as law and medicine, where failing to retrieve even a single relevant legal case or treatment option can have serious consequences. To address this gap, we introduce MExAS, a benchmark for systematically evaluating the exhaustive search capabilities of agents. MExAS introduces exhaustive search tasks over 10 corpora in fact-checking, programming, law, and medicine. Using MExAS, we evaluate the performance of frontier search agents built with the Codex and Claude Code harnesses. Our results show that all agents struggle on exhaustive search tasks, with the top performing Opus 5.5 reaching just 64.4% F1. Importantly, our analysis reveals misleading behavior, as Codex agents rarely acknowledge that their results may be incomplete even when reviewing less than 50% of the corpus. These findings underscore the limitations of existing agents in tackling exhaustive search tasks. Our codebase and data are publicly available at: this https URL 

---
# The Photo Gap: How Much Retrieval Accuracy Consumer Photographs Cost Zero-Shot Fashion Encoders 

**Authors**: Reem Mohanty  

**Link**: [PDF](https://arxiv.org/pdf/2611.41388)  

**Abstract**: Matching a garment to its catalog entry from a photograph is a routine component of visual search, styling and resale products, and in practice it is built on an image encoder used as released, without task-specific training. Such systems are tuned and demonstrated on catalog imagery, yet the photographs they receive from users are taken on phones, in homes, by people. We measure what that difference costs. Seven publicly released encoders (CLIP ViT-B/32, CLIP ViT-L/14, SigLIP ViT-B/16, FashionCLIP, Marqo-FashionCLIP, Marqo-FashionSigLIP and DINOv2) are evaluated zero-shot on the DeepFashion Consumer-to-Shop benchmark: 47,434 consumer photographs queried against 22,669 catalog images of 16,941 items. Recall@10 ranges from 7.9% to 46.6%. To separate the difficulty of the photograph from the difficulty of the item, we add a control in which catalog images of the same 4,152 garments serve as queries against the same gallery. On identical items the best encoder reaches 75.7% Recall@10 from a catalog query and 50.5% from a consumer query; we call the 25-point difference the photo gap. For the other vision-language encoders the gap is 29 to 40 points, and for DINOv2 it is 45. Three further observations order the options available to a practitioner: the pretraining recipe of the base model is worth as much as fashion fine-tuning (a general SigLIP ViT-B/16 matches the fashion-tuned Marqo-FashionCLIP); model scale buys little (CLIP ViT-L/14 improves on ViT-B/32 by 1.7 points of Recall@1); cropping to the garment recovers about a quarter of the gap; and lower-body garments are retrieved at half the rate of tops and dresses by every model. Code reproducing every figure is released. 

---
# Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search 

**Authors**: Raghav Mittal, Minghao Li, Nick Koudas, Gautam Das  

**Link**: [PDF](https://arxiv.org/pdf/2611.41192)  

**Abstract**: Approximate nearest neighbor (ANN) search is increasingly used to power retrieval-augmented generation (a.k.a. RAG) pipelines, which are used to ground LLMs in external data. To keep retrieval accurate, existing methods set the search effort of a query before it runs, with the goal of hitting a predefined "recall target" at any cost. For a growing class of compute- or time-constrained workloads, this is not possible. Instead, their goal is to maximize recall under a fixed budget. Recall gains are known to diminish with search effort, and spending a budget uniformly across a query workload either (i) overspends effort on easy queries whose recall has flattened, or (ii) underspends it on hard queries whose recall is climbing. Adaptive methods, meanwhile, remain tied to recall targets. Either way, downstream tasks that operate under tight budgets suffer.
This paper presents the Learned Effort BuDGEting for Recall (a.k.a. Ledger) framework, which maximizes the total recall of a workload under a fixed budget of effort. Given a batch of queries, Ledger first executes a "probe" up to the sparse upper layer of a hierarchical graph (e.g., HNSW), where a sample of features tells us how hard a query is. Ledger then groups the queries with similar hardness feature points into hierarchical spherical clusters that are indexed by the Budget-Allocation tree, a.k.a. Ball-tree. The Ball-tree uses tables to record cost-recall growth across varying search efforts. With these tables, we show that our problem can be seen as an instance of the multiple-choice knapsack problem, which Ledger solves to allocate budgets across a mix of easy and hard queries in the workload. Ledger provides guarantees on the quality of budgets given and replaces both (a) fixed-effort searches and (b) recall-tuning methods (that are budget-agnostic) with fast and principled allocations. 

---
# Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory 

**Authors**: Beichen Huang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2611.40954)  

**Abstract**: Long-term conversational agents answer queries over hundreds of sessions where few turns support the answer. Verbatim retrieval scores turns individually for topical relevance, missing state updates, multi-turn links, and cross-query calibration, forcing systems to feed noisy, outdated turns inside a fixed top-$k$ window. Most memory systems therefore rely on offline LLM memory construction to resolve conflicts, link sessions, and compact context, burning tens of millions of tokens and irreversibly losing dates or phrasing. To recover these benefits directly over lossless verbatim retrieval, we propose Vernier, a single-pass evidence selector trained over frozen retrieval. Given a query and retrieved candidates, Vernier compares all turns bidirectionally in one forward pass, retains compact evidence sets, and prunes redundant or outdated turns within a budget under one fixed threshold. Evaluated zero-shot across five readers and four benchmarks up to 1.5M tokens, Vernier beats offline builders by $\geq$+7.7 pp on LongMemEval-S with zero LLM builds. It also outperforms full-budget reranking by +2.5-2.8 pp on LongMemEval-S/M using 50%-57% fewer tokens, matching end-to-end latency on LongMemEval-S. 

---
# Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search 

**Authors**: Zekai Wu, Rong-Hua Li, Junjie Yao, Qiangqiang Dai, Guoren Wang, Xiaowei Zhu, Kai Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2611.40712)  

**Abstract**: Recent advances in multimodal retrieval-augmented generation (RAG) have increased the demand for efficient out-of-distribution (OOD) vector search, in which query and base vectors follow different distributions. Mainstream graph-based indexes perform well for in-distribution (ID) queries but often require substantially more distance computations for OOD queries to achieve the same recall. Although existing OOD methods use sampled queries to improve graph construction, searches still need to examine many candidates. In this paper, we propose Matrix, a graph-based index that learns how to adjust distances during graph construction. Specifically, we derive a unique symmetric positive definite matrix that matches the second moments of distance differences for transformed base vectors and OOD queries. We also prove that paired transformations preserve the original query distances during graph repair. To further improve search efficiency, we learn a binary tree from sampled OOD queries and their nearest neighbors to quickly select suitable entry vertices. Extensive experiments on four real-world OOD datasets show that, at matched Recall@10, Matrix achieves up to 2.97x the throughput of the fastest state-of-the-art OOD index and up to 43% fewer distance computations than the baseline with the lowest count, while maintaining a modest index cost. 

---
# Synchronous Verified Semantic Caching: An Empirical Study 

**Authors**: Chengyou Xin, Maryam Aly Mohamed Aly Abouelseoud  

**Link**: [PDF](https://arxiv.org/pdf/2611.40702)  

**Abstract**: Semantic caches reuse an LLM's past answer when a new query is similar enough to an old one, but similarity is not correctness: on the benchmarks studied here, a loose static threshold serves a wrong answer on 11-34% of requests. Prior work either learns better thresholds (vCache) or adds an LLM judge that runs asynchronously, off the serving path, and is evaluated with an oracle in place of the judge (Krites). We measure the missing case: a real, lightweight verifier that checks gray-zone hits synchronously, before they are served, in a single-tier cache. We compare it with static and adaptive thresholds at matched error rate on two public benchmarks (about 210,000 requests), a third paraphrase dataset, and real customer-support traffic.
With an oracle verifier, synchronous gating raises hit rate by 20-28 percentage points at matched error rate, so the mechanism has real headroom. An off-the-shelf cross-encoder captures little of it: +0.9 to +3.1 points on LmArena under honest calibration, and a net loss on SearchQueries, where it ranks gray-zone candidates worse than raw similarity does. We call this a weak Go. Fine-tuning the same model on each dataset's own gray-zone labels raises held-out AUC from 0.72 to 0.88 and from 0.60 to 0.71, and the fine-tuned verifier beats the static threshold at all 18 honestly calibrated operating points across three datasets. It tolerates about 30% label noise, but on multi-year support traffic a drifting base rate makes fine-tuning harmful; a simple change-point test on the labels detects this. Larger off-the-shelf rerankers, rewriting rejected answers, and verb-based bucketing do not substitute for fine-tuning. Finally, a blinded human check finds the benchmarks' correctness labels noisy at high similarity: comparisons at matched error rate are unaffected, but absolute error rates are overstated. 

---
# Clipstral: Image, Video, and Multilingual Text Embedder 

**Authors**: Umberto Tomasini, Federico Baldassarre, Rupert Menneer, Matthieu Futeral, Josselin Somerville Roberts, Matthieu André, Hugo Thimonier, Sean Cha, Kilian Tep, Emmanuel Gottlob, Tomas Hodan, Sagar Vaze, Aaron Buhendwa, Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Petralia, Adrien Sadé, Agnes Valenti, Alan Jeffares, Albert Jiang, Alberto Bietti, Aleksandr Dremov, Aleksandr Timashov, Alexandre Cahill, Alexandre Gavaudan, Alexandre Laval, Alexandre Sablayrolles, Alexandros Sanchez Vassopoulos, Amélie Héliou, Amos You, André Jonasson, Andrea Tirinzoni, Andreas Fürst, Andrew Bai, Andrew Zhao, Andy Ehrenberg, Andy Lo, Angele Lenglemetz, Anmol Agarwal, Ansgar Pfeifer, Antonia Calvi, Antonio Tirone, Arata Suzuki, Arjun Majumdar, Arnaud Tournier, Arnav Arora, Artem Korkhov, Arthur Fournier, Arthur Wilcke, Artjom Joosen, Ash Kumar, Augustin Lombard, Avi Sooriyarachchi, Aylin Guliz Akkus, Aysenur Karaduman Utkur, Bachir Djermani, Baptiste Bout, Baptiste Rozière, Barna Pásztor, Baudouin De Monicault, Benjamin Holzschuh, Benjamin Tibi, Benno Stein, Bernhard Stadlbauer, Bhargavi Bhaskar, Binbing Hou, Błażej Osiński, Boris van Breugel, Brennan Sprinkle, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Claudio Teixeira Medeiros, Clémence Lanfranchi, Colin Bonatti, Corentin Barreau, Corentin Sautier, Cyprien Courtot, Daniel Lopes, Daniel Marczak, Darius Dabert, David Byrne, Diego Couto de las Casas, Dominik Nuss, Dylan Rubini, Dzmitry Soupel, Edouard Vilain, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Erik Aas, Etienne Duchesne, Etienne Goffinet  

**Link**: [PDF](https://arxiv.org/pdf/2611.40240)  

**Abstract**: Embedding images, videos and text in a shared space enables retrieval, curation and zero-shot classification over large media collections. Real collections are heterogeneous, with images and videos across a wide range of resolutions and descriptions that can be long and multilingual. Yet, no compact open model excels at both retrieval and classification across this full range. We introduce Clipstral, a 1.2B open-weight dual encoder built for this setting. The vision tower is a vision transformer that can process images at their native resolution and aspect ratio, and extends to video through a lightweight spatio-temporal encoder that attends jointly to the patch tokens of all frames; the text tower embeds text of any length in many languages. Under one zero-shot protocol covering 37 image and video benchmarks at four resolutions, we compare Clipstral with 13 open-weight encoders up to 4B parameters. Clipstral is the strongest image and video retriever, leading on long-caption and multilingual retrieval, and ranks second on image and video classification, behind models 1.7-2x larger. Accuracy holds across all tested resolutions (224-1036 px), and the model pushes the accuracy-size Pareto frontier for image and video classification and retrieval. We also introduce V*-classification, a zero-shot benchmark of small details in native high-resolution images. On full images, every evaluated model scores within 10 points of chance on this benchmark, exposing fine-detail recognition as an open problem. The model weights, inference code and benchmark are released under an open license. 

---
# Adaptive Temporal Retrieval for Time-Sensitive Question Answering 

**Authors**: Daksh Agarwal, Shashank Kumar, Rishi Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2611.39979)  

**Abstract**: Answers to many questions change over time, yet standard retrieval-augmented generation (RAG) ranks passages by semantic similarity alone and makes no explicit decision about whether to retrieve or which dates the evidence should cover. TempoRAG adds a temporal policy on top of one dense index: a two-head query router (retrieval necessity; current, historical, or timeless), a date window whose width follows the question's time cue, a sufficiency loop, and date-aware sentence selection. We compare one frozen configuration with no retrieval, standard RAG, a fixed +/-2-year filter, and a TempRALM-style year-decay ranker, with an extractive reader, answer projection, and entity cut shared by all retrieving systems. The policy ties the fixed filter on 77 templated questions (exact match 0.948 vs. 0.935, McNemar p=1.0), beats it on 193 questions about six held-out entities (0.762 vs. 0.684, p=6.1e-5), and has a non-significant containment edge on 500 TimeQA questions (0.296 vs. 0.270, p=0.117), while clearly beating the decay ranker there (0.234, p=5.4e-4). Ablations attribute most of the gains to the entity cut and the sentence selector; the sufficiency loop adds latency but no answers. Finally, a DeBERTa-v3 router trained on 80,145 questions with LLM labels, a year rule, and counterfactual minimal pairs removes the rule router's hand-written trivia list: it matches the rule router's answer correctness on all 770 test questions, raises counterfactual-probe accuracy from 12/36 to 29/36 over a regex-label router, and has a confidence ECE of 0.056, but it does not beat the rules. 

---
# Beyond Alternative Text: Institutional Semantic Preparation and Local Question Answering for STEM Documents 

**Authors**: Nicola Dall'Acqua, Gerd Kortemeyer  

**Link**: [PDF](https://arxiv.org/pdf/2611.39552)  

**Abstract**: A scientific graphic can be consulted for its overall pattern, a particular value, or a comparison. For a blind user relying on screen-reader software, a short description may omit the needed detail, while an exhaustive one can turn a simple lookup into lengthy listening. We present a proof-of-concept preparer/reader architecture that separates the amount of information stored from the amount the reader must hear. The institution bears the cost and processing time of using a large, multimodal, reasoning-capable language model to interpret each document once. Preparer software records descriptions, structured data, numerical facts, and source references in a reusable semantic layer. This deliberately verbose layer is intended for machine consumption, not sequential narration to the user: its detail occupies storage rather than listening time. Reader software retrieves relevant evidence from this layer for a small, CPU-based language model to answer the user's questions. The reader targets ordinary consumer laptops and operates without a dedicated GPU or internet connection once the software, models, and document package are installed. Direct document reading remains available, and responsibility for accessible publication and quality assurance remains with the institution. Question answering supplements these obligations rather than replacing them. An initial evaluation of four local models reveals incorrect or incomplete answers and timeouts, showing that prepared evidence alone does not ensure reliable answers. The prototype establishes an inspectable preparation-to-reading workflow; dependable question answering and accessibility benefits remain to be demonstrated. 

---
# The Revision Is the Evidence: Evolution-Aware Retrieval for Auditing 5G Security Standards 

**Authors**: Guangyuan Dong, Zidong Yu, Guohao Qi, Zhengqi Feng, Han Yang Alexander Lim, Diqing Xu, Bingchen Liu, Jinxu Zhang, Zhen Tian, Bohan Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.39386)  

**Abstract**: Standards are versioned corpora: every change to a 3GPP specification is a public Change Request stating what changed, why, and which clauses it touches. An audit asks which clause version holds at a date, what a revision touched, and which text supports each claim; document retrieval cannot tell superseded from current versions. We treat the revision history as the evidence. 3GPP-EvoCorp organizes 198,553 parsed Change Requests, 26,932 of them security-relevant, into an audited bitemporal Protocol Evolutionary Graph with 351K nodes and 1.04M typed edges, with three expert-checked benchmarks. SpecGuard retrieves, classifies and traverses the graph under a snapshot frozen at the query date and writes audits in which every claim cites a Change Request or clause version and rules stated as in force are checked against the version current then. Across 39 configurations and four backbones under chronological splits, it lifts structural exact match from 0.672 to 0.752 and cuts unsupported claims from 9.4 to 6.2 percent against the strongest baseline, and most of this gain transfers to other retrievers through the revision-chain organisation. In a retrospective, anchor-consistent check on CREEK's public sets it recovers 12 and explains 11 of 14 weaknesses confirmed in commercial networks. 

---
# Toryx Stratum: Evidence Selection for Local Multi-Document QA 

**Authors**: Luis M. Sánchez, Kosrow Dehnad, Marcelo Siero  

**Link**: [PDF](https://arxiv.org/pdf/2611.39207)  

**Abstract**: Multi-document question answering requires finding the relevant evidence and then using it to produce an answer. We evaluate Toryx Stratum (STRATUM), an evidence-selection layer coupled to Toryx-Glimmer, an adapted 30-billion-parameter open-weight large language model (LLM). The central question is whether a selected subset of evidence can improve answer accuracy when all required evidence is already present in the larger context.
We test this with a control that keeps the answering model and the questions fixed and changes only the evidence supplied. The control uses development questions that also informed configuration choices, so its results are not held out. Supplying only STRATUM's selected passages (up to ten of roughly 35 to 45 candidates per question) instead of the full candidate set raised exact match (EM) on all three development sets: by 6.0 points on HotpotQA, 3.0 on 2WikiMultiHopQA and 9.0 on MuSiQue. The paired 95% intervals exclude zero for HotpotQA 1.5, 11.0 and MuSiQue 3.0, 15.0 but not for 2WikiMultiHopQA -1.0, 7.5.
On 300 held-out questions per benchmark, STRATUM plus Toryx-Glimmer was competitive with five frontier cloud models on HotpotQA and 2Wiki but trailed on MuSiQue. It scored 69.0%, 86.3% and 55.0% EM, respectively, using roughly one-fifth to one-third as many answering-model input tokens as the cloud models. Coverage diagnostics identify a remaining difficulty with longer evidence chains. Answers cite passage identifiers; an exact answer that cites every gold passage is produced on 66.0%, 85.7% and 43.7% of the held-out questions. 

---
# ViCam3D: Geometry-Supervised Virtual Cameras for Text-3D Scene Retrieval 

**Authors**: Tengjia Kang, Fanghui Sun, Jilong Zhang, He Hao, Xingchen Chen, Bairui Luan, Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2611.38902)  

**Abstract**: Text-3D scene retrieval requires bridging the profound modality gap between natural language and unstructured point clouds. While rendering virtual views offers a promising bridge to leverage powerful pretrained image-text models, the retrieval value of these views strictly depends on which scene surfaces they expose. We present ViCam3D (Virtual Cameras for 3D), a geometry-supervised camera pipeline for bidirectional text-3D scene retrieval. To capture discriminative views without manual annotations, ViCam3D initializes a budgeted camera set via Greedy Surface Coverage and refines their poses using a lightweight network trained to maximize geometric coverage and observation entropy. By rendering these refined views and encoding them with frozen EVA-CLIP, we construct a reusable visual index that completely bypasses per-scene neural representation fitting. A direction-specific score normalization interface then enables seamless, training-free fusion with existing 3D retrievers. Evaluated on the CrossOver ScanNet and 3RScan validation galleries under a compact 12-view budget, our fused macro Rsum3 reaches 86.38 for text-to-scene and 77.53 for scene-to-text. Furthermore, comprehensive evaluations across seven retriever families reveal a key insight: while ensembling pure 2D models yields redundant visual features, fusing our geometry-aware index with 3D-native retrievers unlocks broad and significant complementary gains. 

---
# FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language 

**Authors**: Gosuddin Kamaruddin Siddiqi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38479)  

**Abstract**: Evaluating open-ended responses from humans or large language models (LLMs) remains a fundamental challenge. Existing metrics ranging from BLEU and ROUGE to embedding-based similarity and LLM-as-a-judge struggle to capture logical fidelity, structural consistency, and semantic entailment. The outcome of this paper entails FOLBench, a logic-grounded evaluation suite that consists of graph-based metrics built from parsing the First-Order Logic (FOL) translated from Natural Language (NL). The suite of symmetric metrics and its composition compares the First-Order Logic forms of candidate Natural Language and gold references. FOLBench provides interpretable, deterministic, verifiable, and compositional evaluation signals. A parameter efficient fine-tuned small language model is also shared to facilitate translations from Natural Language (NL) to First-Order Logic (FOL). In addition, this fine-tuned language model is quantized using AWQ quantization method, thereby minimizes the high VRAM requirement to generate First-Order Logic. Experiments show that FOLBench exposes reasoning failures invisible to existing metrics and correlates strongly with expert human judgments. The evaluation suite is available as pip package, and the source code is open to further contribution and reproducibility at GitHub (this https URL). The fine-tuned models are hosted at HuggingFace space (this https URL). 

---
# Where Should the Vectors Live? Locality-Aware Retrieval for RAG on Geo-Distributed SQL 

**Authors**: Sharath Chandra Kampili, Abhilash Rao Mesala, Ramakrishna Kommineni  

**Link**: [PDF](https://arxiv.org/pdf/2611.38297)  

**Abstract**: Enterprise retrieval-augmented generation (RAG) increasingly runs vector search inside geo-distributed SQL databases, where the corpus is fresh, transactional, and subject to data-residency rules. Where the vectors live relative to their users then decides retrieval latency, freshness, and compliance. We compare five placement strategies on a three-region deployment of a commercially available geo-distributed SQL database with emulated wide-area latency and its native vector index: a centralized table, follower reads, a global table, and home-region partitioning searched globally or locally. The workload is 20,963 SQuAD passages with real questions. Approximate nearest neighbor search amplifies network distance: a remote top-10 query costs 4.2 round trips beyond its local cost, so medians span 6.4 ms to over 700 ms (112x) across strategies that differ only in placement. Local strategies pay elsewhere, in staleness, write latency, or missed answers. We propose LARR, a locality-aware retrieval router that searches the home partition first and escalates to a cross-region fan-out only when the best local distance exceeds a calibrated threshold. With 90% of questions issued from the answer's home region, LARR matches the fan-out's hit@10 (70.7% vs. 70.5%; 95% CI of the difference [-1.4, +1.9] points) at 5.9x lower mean latency. The result holds live on held-out questions, with production-style three-node-per-region replication, and on three real cloud regions (6.1x). With a second, transformer-based embedding model, LARR matches the fan-out at 3.5x lower latency, and its throughput advantage persists under concurrent load. A replicated centroid sketch (LARR-S) sharpens escalation when locality is weaker. We also report a pitfall with partitioned vector indexes. 

---
# MOLDCAST: Contradiction Retrieval with a Single Inner Product 

**Authors**: Debayan Banerjee, Ricardo Usbeck  

**Link**: [PDF](https://arxiv.org/pdf/2611.38271)  

**Abstract**: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the numbers a sentence mentions. Code and data: this https URL. 

---
# SocialWeave: Supporting Comment-supplemented Navigation of Video Content with Structured Engagement with Community Comments 

**Authors**: Jingxian Liao, Yi-Ting Hung, Yi-Hong Lin, Wen-Chieh Lin, Hao-Chuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38232)  

**Abstract**: People's navigation over online videos often leaves socially accessible cues, such as reactions, comment snippets. Drawing on Information Foraging Theory and prior work, these traces could act as "social scent" for cross-video navigation, yet they sit below the fold and accumulate beyond what people can leverage. This raises the need to understand how these ad hoc comments actually influence navigational behavior if available and how to make them accessible and actionable. We present SocialWeave, a video navigation interface that blends social comments with video-content-based guidance as navigation scaffold. In a study using YouTube data, we compared SocialWeave with content-based guidance only and a video playlist. We found that comments opened a parallel consultation channel, as participants consulted them at routing moments for verification and new directions. Our study reveals behavioral and stance factors impacting human interaction with algorithm-distilled comment cues, with design implications on AI-augmented search interfaces from diverse channels. 

---
# Rethinking Decomposition: A Controlled Pilot Study of Agentic Text-to-SQL 

**Authors**: Duoduo Liao, Sehaj Gill, Shubham Sandeep Nirgude, Callie C. Liao  

**Link**: [PDF](https://arxiv.org/pdf/2611.38183)  

**Abstract**: Agentic Text-to-SQL systems often decompose complex questions into intermediate sub-questions before SQL generation. However, the independent contribution of decomposition remains unclear, as existing approaches typically combine it with other architectural components. To address this gap, we propose a controlled experimental framework to isolate the effects of decomposition and conduct a controlled pilot study. The evaluation compares 100 human-crafted natural-language question-gold SQL pairs from a real-world database and 62 additional questions from selected BIRD benchmark databases. Specifically, we compare direct generation with Large Language Model (LLM)-based manager-orchestrated decomposition under selective and forced routing, while keeping databases, schema, prompts, verification mechanisms, and evaluation protocol fixed across multiple model families. The results show no statistically significant performance improvement from manager-orchestrated decomposition under the evaluated conditions. Direct generation achieves the highest execution accuracy (90% strict, 91% normalized, 92% LLM-judge-gated) while requiring substantially fewer inference calls. Although selective decomposition occasionally solves questions that direct generation fails, these improvements are offset by errors in other cases. Moreover, decomposition more than doubles end-to-end latency without improving accuracy. Human evaluation indicates that decomposition process generally produces valid intermediate sub-questions, suggesting that downstream SQL generation and composition remain key sources of error. These findings suggest that the decomposition should be applied selectively rather than assumed to provide consistent benefits, highlighting the need for more effective routing policies and SQL composition strategies to enhance the reliability and efficiency of agentic Text-to-SQL systems. 

---
# Skill-Venus: Towards Agent-Oriented Skill Search 

**Authors**: Venus Team, Sunhao Dai, Changle Qu, Minghao Tang, Xiaofeng Wu, Jingwen Chen, Shiyu Ni, Qiao Tong, Guoqing Wang, Changshuo Zhang, Keping Bi, Changhua Meng, Weiqiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38132)  

**Abstract**: As large language model (LLM) agents increasingly rely on external skills to solve complex tasks, effectively retrieving useful skills from large repositories has become essential. However, existing skill search methods primarily rely on the initial user request, overlooking the evolving capability needs that arise as agents execute tasks. To address this limitation, we introduce Skill-Venus, an agent-oriented skill search framework that enables a new paradigm of on-demand skill acquisition through a skill-search meta-skill. Agents use the meta-skill to autonomously formulate queries for the current step, inspect candidate skills, load suitable ones, and search again as new needs arise. Training a skill search model for this paradigm requires data that capture both what agents search for during execution and which skills help them make progress. To obtain these data, we develop a skill-grounded synthesis pipeline that produces nearly 100K executable tasks and collect trajectories from agents performing them. From these trajectories, we extract search queries and derive supervision based on skill relevance, adoption, and utility to train our skill searcher with a masked contrastive objective. We further construct complementary benchmarks for offline skill search and end-to-end task execution. Extensive experiments demonstrate that Skill-Venus improves skill search performance over corresponding base models. Notably, across three agent models, Skill-Venus improves average end-to-end task scores by 6.3% while reducing skill search calls by 26.4%, demonstrating the value of skill search aligned with agents' evolving capability needs. 

---
