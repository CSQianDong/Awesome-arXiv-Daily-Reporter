# Credit Without Context: Rethinking Execution Accuracy in Retrieval-Augmented Text-to-SQL 

**Authors**: Arjun Rao, Nishant Gopinath  

**Link**: [PDF](https://arxiv.org/pdf/2612.11688)  

**Abstract**: Retrievers, table budgets and generators for text-to-SQL are compared on public benchmarks by execution match (EX): does the query return the reference rows? We show that public-benchmark EX can overestimate performance when the model cannot rely on familiar table names and key values, mainly when retrieval is incomplete. On a copy of BIRD with opaque database and table names and remapped identifier keys, the model writes new queries from the same retrieved tables. Public EX overstates the copy's execution match by 10.0 points for Claude Sonnet 5.5 and 2.9 for GPT-5.4 (all conditions), and by 40.0 and 14.0 points on incomplete top-5 retrievals. Much of the excess comes from queries that read unshown tables or use original identifier values. We propose GEX (grounded execution match), computed from saved SQL, which keeps a match if the query reads only shown or evidence-named tables, still matches when identifier keys are scrambled, and passes a literal check on natural keys. For both models, GEX on BIRD is within about 1 point of the copy and agrees with it case by case at kappa 0.90 and 0.85 (EX 0.71 and 0.78), partly by construction. Across three retrieval changes per model, GEX estimates effects on the copy with a mean absolute error of 1.2 points versus 4.9 for EX; it is closer in five of six, and overstates the reranker's cost for Sonnet (7.9 points; 4.7 on the copy). On an audit sample drawn before GEX was refined, a three-family LLM-judge panel finds initial GEX credit deserved 92.3% of the time, versus 82.2% for EX (+10.1, question bootstrap [5.8, 16.1]), partly by construction. For teams' own systems, we propose GDM (grounded data match): GEX's grounding gate over a lenient data match, reporting the ungrounded share as a deployment risk. Later metric versions and their pass criteria were fixed before scoring; GDM failed its first test and passed a second, declared afterwards. 

---
# Is There a "17" for Brands? Category-Specific Brand Associations in Real Consumer AI Prompts 

**Authors**: Benjamin Tannenbaum  

**Link**: [PDF](https://arxiv.org/pdf/2612.11509)  

**Abstract**: A language model can systematically favor a salient answer to a request for a random number. We ask whether similarly recurring associations arise between consumer categories and brands. In a consumer-interface pilot, we replay authentic first-turn questions, including four men's-fragrance prompts. Across three rounds, Chanel leads 100% of responses to the two broad fragrance wordings; Yves Saint Laurent and Versace lead 100% of the date-night and summer-college responses, respectively (11 fragrance responses overall). The seven matched follow-up responses retain the first brand but have top-three Jaccard overlaps of only 0.20-0.50. A separate historical case series of 20 real prompts across five categories nominates Apple and Duolingo as additional candidate associations. To examine repeatability at greater scale, we analyze 796 existing monitoring responses to four anonymous prompts across three model versions, identifying the first listed brand in 783 responses. The median modal-brand share across the 12 prompt/model cells is 33.3%, and only 25% of cells exceed 50%. First-brand agreement falls from 20.8% within a prompt/model cell to 9.6% across models for the same prompt, and 2.4% across prompts for the same model. The modal brand remains the same in both chronological halves in 58.3% of cells. These findings suggest associations specific to wording, context and model, rather than a universal category winner. Because search, personalization and model version are not fully controlled in the consumer pilot, we cannot attribute these associations to training data or establish unfair brand bias. The reproducibility package contains coded real-prompt observations and pseudonymized aggregate monitoring counts, not private account or conversation records. 

---
# LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction 

**Authors**: Hongji Li, Haoran Bai, Putian Zhao, Chang-You Tai, Huoyu Liu, Yue Hu, Junxiong Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11153)  

**Abstract**: Customer lifetime value (LTV) is the total value a user generates throughout their relationship with a business. Most existing LTV methods directly regress cumulative value at predefined horizons, compressing the underlying daily value trajectory into endpoint targets. In contrast, the generative paradigm explicitly models the future value trajectory, enabling a single model to derive cumulative LTV at any horizon within the prediction window. However, this formulation introduces three challenges. First, token-based autoregressive generation requires discretizing continuous daily value, but the standard categorical loss ignores numerical distances between value bins. Second, teacher forcing creates exposure bias through a train-inference mismatch, while the zero-inflated and long-tailed value distribution amplifies the resulting error propagation. Third, pointwise daily objectives penalize small shifts in purchase timing even when the predicted and ground-truth trajectories have the same cumulative value. To address these challenges, we propose LTV-GPT. Order-preserving tokenization replaces categorical loss with ordinal boundary losses, so errors spanning more bins are penalized across more thresholds, while an in-bin offset recovers continuous-value precision. Distribution-aware reinforcement learning reduces exposure bias by optimizing model-generated trajectories with a reward that decouples zero occurrence from positive amount. Aggregated value generation supervises consecutive-day block totals, making the generator's supervised target invariant to purchase-timing shifts within each block. Experiments on a public benchmark and two industrial datasets show that LTV-GPT accurately matches aggregate LTV while achieving the best overall balance of user-level prediction accuracy and ranking performance among the evaluated methods. 

---
# LiveCast: Probabilistic Future-State Forecasting for Survival-Based Watch-Time Prediction 

**Authors**: Xiaolan Zhu, Yuchen Wang, Xueliang Wang, Yifan Wang, Chengwen Fan, Xiaoyu Zhang, Shijun Wang, Lantao Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11107)  

**Abstract**: Watch-time prediction in live-streaming recommendation is more challenging than prediction for static content. After a user enters a live room, content, popularity, and interaction intensity may change rapidly, affecting user retention and exit behavior. Most existing watch-time models rely primarily on historical or exposure-time observations, and thus fail to explicitly account for the uncertainty of post-entry live-stream state evolution. We propose LiveCast, a unified framework that integrates probabilistic future-state forecasting with discrete-time survival analysis by marginalizing the watch-time distribution over latent future trajectories. A multi-scale historical encoder represents observed live-stream history at two temporal scales: a long-term baseline and short-term evolution, while a probabilistic future-state forecaster generates multiple candidate future trajectories with confidence scores. A survival-based watch-time predictor further takes these candidate trajectories and their confidence scores as inputs to model the stage-wise retention and exit process through stage-specific exit hazards. The predictor employs the intra-trajectory temporal correspondence module to capture the stage-specific effects of future states and the inter-trajectory distributional correspondence module to preserve uncertainty across candidate trajectories in the final watch-time distribution. An asynchronous dual-stream training scheme keeps future-state supervision consistent with the information available 

---
# Refining Noisy Textual Modifiers for Cultural Heritage Composed Image Retrieval with Multimodal Large Language Models 

**Authors**: Fan Xu, Luis A. Leiva  

**Link**: [PDF](https://arxiv.org/pdf/2612.11049)  

**Abstract**: Digital Humanities (DH) researchers use cultural heritage image collections to compare objects and assemble sources for interpretation. Composed Image Retrieval supports this exploration through searching for target images based on a reference image and a textual modifier. We investigate target-conditioned modifier refinement and its sensitivity to simulated textual corruptions on the noisy EUFCC-CIR dataset, which omits visual context and expresses inappropriate transformations due to the use of a fixed modifier template. We obtain better modifiers using a state-of-the-art Multimodal Large Language Model (MLLM) that (i) directly compares the reference image and up to three ground-truth targets, (ii) generates a short instruction describing the essential change, and (iii) reviews linguistic outliers against the sampled images. Subsequently, textual corruptions are introduced to evaluate the robustness of generated modifiers. Retrieval models search targets within the image gallery under different corruption conditions. We find that generated modifiers alone achieve the strongest performance on both in-distribution and out-of-distribution test splits across three runs, indicating better alignment with the reference and target images. We further find that typing corruptions usually have a small impact on performance. Our findings identify opportunities for collection discovery in DH, showcasing the importance of textual quality to image-oriented search and the effectiveness of the MLLM-based refinement pipeline. We release our code and the refined dataset at: this https URL. 

---
# DRAFT: Recursive Self-Improvement in Sequential Recommendation via Distribution-Aware Score Adjustment and Rademacher-Sampled Fidelity Testing 

**Authors**: Yunje Kang, Zae Myung Kim, Hyunji Jeong, Kwanghee Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.11029)  

**Abstract**: Sequential recommenders can improve recursively by generating synthetic sequences and retraining on them. To prevent errors from accumulating, Recursive Self-Improving Recommendation (RSIR) checks whether each generated sequence still predicts the user's real interactions. Even when individual sequences pass this test, popular items can account for a growing share of the synthetic data over successive iterations, eventually reducing recommendation accuracy. We introduce DRAFT (Distribution-Aware Score Adjustment and Rademacher-Sampled Fidelity Testing), which curbs this concentration by penalizing items generated more frequently than their share in the current training data. To reduce generation cost, DRAFT tests sequences in batches and estimates item ranks from a uniform sample of items, using a Rademacher error bound to determine the sample size. We also evaluate DRAFT-exact, which computes ranks over the full item catalog. Neither variant requires an additional model. Across three datasets and three backbone models, DRAFT-exact outperforms RSIR in all 18 comparisons, improving NDCG@20 by up to 4.3%. DRAFT also improves NDCG@20 over RSIR while achieving up to a 7.8x speedup in generation. 

---
# Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction 

**Authors**: Song-Liang Pan, Chun Yang, Chao Dong, Da-Han Wang, Xiaobin Zhu, Xu-Cheng Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.10866)  

**Abstract**: Multi-vector visual document retrieval (VDR) models use late interaction for fine-grained query-page matching, but dense page-token storage and corpus-wide MaxSim are costly. Recent work uses sparse autoencoders (SAEs) to encode dense token embeddings as sparse codes and performs final late-interaction scoring directly in the sparse space, reducing corpus storage and per-comparison cost. However, corpus-wide token scoring remains expensive, and tight sparsity budgets distort the token similarities used for ranking. We find that the codes preserve enough relevance information for candidate retrieval. Decoding the same codes before MaxSim consistently improves final ranking. Motivated by these findings, we introduce Reconstructive Late Interaction (ReLI), a plug-and-play framework for frozen multi-vector VDR backbones. ReLI replaces dense corpus embeddings with sparse page-token codes and retrieves candidate pages through a page-level sparse index, reducing storage and avoiding corpus-wide token-level scoring. It reconstructs only the candidate page tokens for MaxSim reranking with the original dense query tokens, limiting reconstruction and Dense MaxSim to the candidate set. We further introduce a recovery-oriented SAE training strategy that combines boundary-adaptive supervision with an evidence-guided reconstruction loss to improve reconstruction under the sparsity budgets used at inference and emphasize page tokens that contribute most to query-page matching. Experiments with four backbones on ViDoRe V1/V2 and the full English subset of MIRACL-VISION show that ReLI retains retrieval quality close to the uncompressed baseline while reducing storage and retrieval latency, with both savings growing with embedding dimension. 

---
# A Benchmark Suite for Online Learning of Non-Stationary User Preferences in Recommender Systems 

**Authors**: Tonmoy Hasan, Wenyu Gao, Razvan Bunescu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10421)  

**Abstract**: A recommender system's performance depends crucially on accurate estimates of user preferences, which are often non-stationary. Correspondingly, the speed with which recommender systems adapt to changes in preferences becomes an important contributor to user satisfaction. However, evaluation benchmarks are dominated by performance measures that aggregate rating prediction accuracy across histories of recommended items. Due to the infrequent nature of user preference changes, such aggregate measures cannot characterize how quickly models can detect these changes. This paper introduces a benchmark suite for evaluating online learning models in terms of their capability to effectively track non-stationary user preferences while also maintaining a stable recommendation performance. The synthetic data portion contains a large set of user profiles, with time-varying preferences that reflect a diverse set of behaviors, such as preference shifting, preference broadening, or preference conservation. Time series of items are generated using topic distributions that differ in terms of how they match either ground truth or estimated user preferences. The real dataset portion of the benchmark is compiled from a large book recommendation dataset, where a set of heuristic procedures are used to determine time steps where user preferences are either stable or change substantially. We provide implementations and comparisons of 8 online learning algorithms, as well as metrics that quantify performance on rating prediction, preference estimation, and preference change detection. Experimental evaluations reveal an empirical dissociation between aggregate rating prediction accuracy and preference tracking capability: models that exhibit strong rating prediction do not necessarily provide effective preference tracking. Datasets and code: this https URL 

---
# Learning Semantic and Co-engagement Aware Embedding for Item-to-Item Recommendation 

**Authors**: Jingbing Wang, Zihan Liu, Yan Yan, Hongwei Wang, Guangtao Wang, Xia Zhang, Rui Luo, Yang Gao, Jiayi He, Jianyu Wang, Qi Guo, Xiangjun Fan, Yuanfeng Li, Luning Pan, Zhenheng Yang, Xuan Zou, Mingze Gao, Hongyu Xiong, Zhengyu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.10396)  

**Abstract**: Item-to-item (I2I) recommendation retrieves and recommends items related to those a user has previously engaged with. Its effectiveness depends on item embeddings. Beyond capturing the semantic content of an item, a high-quality embedding should also encode the collaborative signals reflected in user behavior. Specifically, it should place two items close when they are likely to attract similar engagement, even if their content is not similar.
To this end, we propose an I2I embedding model built on a multimodal large language model (MLLM) and trained under a multi-task learning framework with two complementary objectives. The primary task is an in-batch contrastive learning module that learns item representations from carefully curated positive item pairs. The auxiliary task asks the model to reason over a pair of items, jointly considering their semantic relationship and other signals, and to predict whether the pair is likely to exhibit strong co-engagement. This reasoning task encourages the base MLLM to internalize both item semantics and user engagement structure, yielding more generalizable item embeddings. We further study two implementations of the auxiliary task. The first distills behavioral reasoning from a larger teacher MLLM, while the second uses reinforcement learning to align the base MLLM with real co-engagement patterns.
Extensive offline and online experiments on our short video platform show that our model substantially outperforms strong multimodal baselines, especially on cold-start content. The live A/B test increases watch time by 31.5% on the I2I retrieval traffic and 3.6% overall. 

---
# Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance 

**Authors**: Jiwon Jeong, Kyuil Sim, Hyeongyu Kang, Donghee Han, Jaewoo Lee, Taeyoung Yun, Mun Yong Yi, Jinkyoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.10336)  

**Abstract**: Learning Path Recommendation (LPR) is a central task in online education that aims to provide sequences of learning items tailored to each learner's knowledge state and goals. Existing methods construct learning paths step by step in a fixed left-to-right order. This autoregressive nature cannot prioritize pedagogically important positions and causes errors to accumulate over the path. To address these limitations, we propose LPR-Diff, a novel self-correcting discrete diffusion framework that formulates LPR as a sequence infilling problem, enabling flexible generation order and revision of earlier decisions. Building on this framework, we introduce two components for educationally appropriate paths: pedagogical structure-aware training incorporates conceptual similarity and prerequisite relations among learning items, and guidance sampling favors generation toward concepts that improve mastery of the target goals and match each learner's current mastery. Extensive experiments on two educational datasets demonstrate that LPR-Diff consistently outperforms existing methods, validating the effectiveness of self-correction and pedagogically aware guidance. 

---
# More Than a Match: State-Informed Attention for Unified Ranking 

**Authors**: Yuwen Hao, Junwei Pan, Jin Chen, Shangyu Zhang, Chao Zhou, Jinchang Zhu, Menglin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10205)  

**Abstract**: Unified ranking models use heterogeneous features and behavioral histories as evidence for predicting user feedback. Standard attention selects this evidence through contextualized query--key compatibility, expressing content matching and predictive usefulness through the same score. We introduce RISE (Ranking with Input-dependent State Enhancement), a plug-in attention module that provides an explicit score-level channel for contextual importance. RISE combines Amplitude Modulation (AM), which accumulates input-dependent decay controls to regulate auxiliary interaction strength, and Phase Alignment (PA), which accumulates input-dependent phase controls to adjust the relative orientation of low-dimensional auxiliary projections. The transformed projections produce a signed, query-specific correction to the original attention score, while preserving the backbone's native score-to-weight rule and value aggregation. Experiments across multiple backbones and datasets show that RISE improves average AUC over the corresponding baselines. These results support explicit contextual-importance modeling alongside the representations learned by ranking backbones. 

---
# Lorentz Prefix Entailment Cones for Hyperbolic Generative Product Retrieval 

**Authors**: Gaoming Zhang, Angqing Jiang, Liyuan Kong, Jianchun Song, Yuan Zhan, Wei Lin, Defu Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.09884)  

**Abstract**: Generative Retrieval (GR) has emerged as a promising paradigm for large-scale search, retrieving items through autoregressively generated Semantic Identifiers (SIDs). While hyperbolic space has shown great potential in dense retrieval for capturing taxonomical hierarchies and power-law distributions, its integration into GR remains largely unexplored. Existing methods typically construct SIDs via Euclidean quantization, reducing the induced prefix tree to a discrete constraint structure where parent-child relations lack geometric constraints. Consequently, standard Trie-based decoding cannot dynamically guide path expansion by hierarchical consistency. To address these, we propose \textbf{Lore}ntz Prefix Entailment Cones for Hyperbolic \textbf{G}enerative Product \textbf{R}etrieval (\textbf{LoreGR}). LoreGR first constructs SIDs using a Lorentz residual quantizer under hyperbolic distance. To preserve the tree taxonomy, we parameterize prefix nodes using depth-aware radial bands on the Lorentz manifold, modeling them as transitive hyperbolic entailment cones optimized via a pairwise structural loss. During inference, we align the final-layer decoder hidden states with geodesic prefix paths in the Lorentz tangent space to dynamically calibrate next-token logits before beam expansion. Extensive experiments on three public datasets and one proprietary industrial dataset demonstrate the effectiveness of our proposed framework. 

---
# Diagnosing Cross-Domain Gains in LLM-Enhanced Sequential Recommendation 

**Authors**: Ruiying Liu, Dandan Chen, Jingyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09812)  

**Abstract**: Large language model (LLM) embeddings provide semantic information for items with sparse interaction histories, but improvements from LLM-enhanced cross-domain recommenders do not by themselves establish that transferable preferences have been learned. We examine the additional value of source-domain behavior when the LLM item embeddings are fixed. Our diagnostic framework covers item adapters, shared user embeddings, and mixed behavior sequences, using identity permutation, semantic permutation, inference-time source removal, auxiliary-only source training, and regularization replacement controls. For three Amazon domain pairs, LLM-enhanced models yield 7.85-10.40 percentage points over SASRec, delivering long-tail gains, whereas the additional gains of cross-domain models vary across tasks and comparison baselines. With multiple-comparison correction, no detectable effects emerge from user matching or source-domain semantic correspondence. Most of the point-estimate gain of cross-domain models over the LLM-enhanced baseline is reproduced by single-domain counterparts, but the CIs neither establish equivalence nor exclude meaningful transfer gains. Comparing cross-domain models with architecture-matched controls on Recall@10, the largest upper endpoint of the 95% CIs (2.86 percentage points) lies below the smallest lower endpoint of LLM-SA's gain over SASRec. Implementation choices produce changes comparable to the cross-domain increments. These findings motivate stronger baselines and diagnostic controls before attributing gains to cross-domain preference transfer. 

---
# Omni2Vec: From Omni-Modal Language Models to Unified Embeddings 

**Authors**: Xuan Lu, Haohang Huang, Qiang Li, Weixiong Lin, Anhao Zhao, Junlong Tong, Yuxuan Zhang, Rui Meng, Xiaoyu Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09747)  

**Abstract**: Recent advances in omni-modal large language models (Omni LLMs) offer unprecedented opportunities for learning unified representations across text, images, videos, and audio. However, how to effectively transfer their capabilities into general-purpose embedding models remains underexplored. We introduce Omni2Vec, the first fully open framework for transforming Omni LLMs into unified embedding models for any-to-any multimodal retrieval. Our training recipe combines balanced data exposure, source-homogeneous batching, and multi-positive contrastive learning to accommodate heterogeneous retrieval tasks. Using approximately three million training exposures exclusively from public datasets, Omni2Vec achieves an overall score of 54.7 across 190 tasks on MMEB-V3, outperforming all baselines in our public-data and comparable-scale evaluation. Through systematic experiments, we characterize the interplay between data and model scaling and identify effective strategies for training omni-modal embeddings, including KL distillation, which yields a 3.27-point improvement on video tasks under a matched training budget. Comparisons with models trained on substantially larger corpora suggest considerable potential for further scaling. Beyond semantic alignment, we demonstrate that target-modality preferences can be effectively controlled through lightweight query calibration without modifying the encoder or candidate index. We release the complete training and evaluation pipeline, including data construction recipes, training data, training logs, intermediate checkpoints, model weights, and comprehensive evaluation results, providing a fully reproducible foundation for future research on omni-modal embeddings. Code and models are available at this https URL 

---
# ADEPT: Adaptive Dual-Path Evolution with Per-User Tuning for Graph-Based Recommendation 

**Authors**: Xiaolong Luo, Bo Liu, Zihao Huang, Shichao Zhang, Jingqi Ye, Fujun Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.09496)  

**Abstract**: Graph-based recommendation has become a fundamental paradigm of modern recommender systems with broad real-world applications. To improve recommendation capability, previous works have mainly focused on enriching user and item representations with LLM-derived semantic knowledge or retrieving compact personalized subgraphs. However, these existing works neglect two key factors, i.e., user heterogeneity and complementary information, which limit their effectiveness across users of varying activity levels and interaction densities. To address these limitations, we propose an Adaptive Dual-Path Evolution framework with Per-User Tuning for Graph-Based Recommendation, termed ADEPT. ADEPT consists of three novel and effective strategies. Specifically, we first design an Adaptive Granularity Subgraph Construction to learn user-specific subgraph granularities from coverage-based pseudo-labels. Then, a Dual-Path Graph Evolution with Contrastive Learning strategy is proposed to simultaneously preserve low-frequency collaborative commonality and high-frequency user-specific distinctions during subgraph propagation. Finally, we develop a Per-User Calibrated Multi-Signal Inference strategy to fuse structural, collaborative, and semantic scores with per-user calibration, making each signal's contribution adapt to the user's score distribution. Comprehensive experiments and comparisons are conducted across 3 benchmark datasets and 10 competitive baselines. The results demonstrate that ADEPT consistently outperforms these baselines on multiple metrics and achieves promising recommendation performance. 

---
# WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for LLM-Compiled Wikis 

**Authors**: Xingyu Chen, Shuming Zhang, Shuhan Zhang, GuangYu Wu, Yongxuan Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.09466)  

**Abstract**: LLM-compiled Wikis turn source collections into linked pages that retrieval agents can navigate. Under a hard read budget, however, the agent must choose jointly sufficient pages before seeing their contents: one missing bridge can break multi-hop reasoning, while exposing graph structure on every query adds cost. This creates a pre-read action-allocation problem between never and always using the graph. To address this allocation problem, we present WikiSetRisk, a no-training controller that makes graph-conditioned retrieval a selective, bounded second-stage action. It first selects a joint evidence set from an anonymous page directory, then uses a gold-free structural opportunity score to permit at most one graph-aware proposal. A constraint-checked acceptance rule adopts the proposal only when it is valid and has greater induced-edge support. On 350 prospectively frozen, question-organized and query-withheld MuSiQue artifacts, WikiSetRisk improves Page Complete@5 over the primary policy by 4.57 points (95% CI [2.00,7.43]), with the direction preserved by source-span and blind human-verified audits. A dated-snapshot mechanism bank isolates a 4.29-point gain from graph input over matched-call no-link self-refinement ([2.00,6.86]). The graph-specific effect remains positive across frozen candidate orders (+3.05 points pooled) and controlled expansion from 20 to 200 candidates (+6.04 points pooled). The controller uses 32.4% fewer tokens than always refining, while HotpotQA and DeepSeek-V4-Pro preserve the retrieval direction. Together, these results establish one bounded graph-conditioned retrieval action as an effective and auditable strategy for complete evidence-set acquisition in the controlled pre-read layer of LLM-compiled Wikis. 

---
# EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery 

**Authors**: Tayyab Ali, Sowmya Sathi, Shivani Samarla, Hong Li, Xiaocan Lucy Wang, Bill Helman, Rick Davis, Xin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09422)  

**Abstract**: The increasing accessibility of open educational resources (OER) has posed new obstacles for the efficient identification of pertinent learning materials due to the fragmented nature of digital repositories. Based on a grant-supported research project at Towson University, this article presents EduRAG, a research-driven chatbot built on Retrieval-Augmented Generation (RAG), designed to enhance access to open textbooks and educational materials. Unlike standard generative models, this open textbook chatbot combines semantic retrieval with large language model (LLM) development to deliver contextually relevant, grounded responses to academic inquiries. To ensure technical transparency and reproducibility, metadata for 15,225 textbooks was gathered from various OER repositories, including the Open Textbook Library, OASIS, and MERLOT, and subsequently indexed utilizing a FAISS vector database with sentence transformer embeddings. The open textbook chatbot employs a locally hosted Llama 3.1 model to produce replies derived from acquired contextual information, mitigating the risk of AI hallucinations. The experimental assessment of relevant academic queries yielded an average response delay of 7.85 seconds and semantic similarity score of 0.56. The model was adapted by following the librarian-curated reference service standards. The findings demonstrate that this method significantly enhances the accessibility and discoverability of open textbooks via structured conversational engagement, providing a proof of concept of a scalable framework for intelligent educational assistants and AI-powered library reference support. 

---
# A Traceable Clause-Level Retrieval and Evidence-Based Question Answering System for Tunnel Specifications 

**Authors**: Yafei Sun, Xuesong Shen, Sisi Zlatanova, Khalegh Barati, Milad Mousavi, James Linke  

**Link**: [PDF](https://arxiv.org/pdf/2612.09315)  

**Abstract**: Tunnel engineering specifications are critical normative documents for compliance verification and decision support. Existing text-based retrieval methods do not sufficiently exploit the hierarchical structure between clauses, making it difficult to reliably locate evidence and prioritize core clauses. This paper proposes a clause-level retrieval and evidence localization method for tunnel specifications that explicitly leverages document structure as retrieval evidence. A two-stage framework is adopted, where text-based candidate retrieval is followed by structure-aware reranking. A lightweight structural knowledge graph is constructed to encode clause hierarchy and document membership, enabling the derivation of interpretable document-level aggregation and clause-level structural cues. These features provide an explainable structural bias for ranking without training reranking models or requiring additional annotation. Experiments on actual tunnel specifications with 50 engineering queries show improved top-ranking accuracy and evidence coverage over lexical and semantic baselines, while keeping millisecond-level retrieval latency. The results indicate that modeling structural cues is an effective foundation for evidence-based question answering. 

---
# Search, Sources and Facts: What Drives an LLM's Car-Brand Recommendations in Poland and Estonia 

**Authors**: Dmitrij Żatuchin  

**Link**: [PDF](https://arxiv.org/pdf/2612.09228)  

**Abstract**: Chinese car brands are gaining share in European markets, and buyers ask AI assistants which car to choose. We asked Gemini 4 Hydrogen how Chinese newcomers and established brands fare in its recommendations for buyers in Poland and Estonia, and what moves those recommendations: the brand name, the source of the evidence or the facts in it. We collected 796 answers to 48 buyer questions in Polish, Estonian and English, with search on and off. For Polish questions about Poland, Chinese brands made up 13.5% of the Chinese and established brands named per answer, averaged over questions, without search, close to their 13.4% share of new-car registrations to October 2026, and 23.0% with search. Across all questions the Chinese share was 10.8% without search and 16.3% with it, a rise of 5.5 percentage points (95% interval 2.9 to 8.4) that held with any one make left out. For Estonia it was 7.1% and 9.0%, 1.9 and 2.4 times the 3.7% registration share. Question language had no measurable effect. Two model adjudicators put the brand matcher's precision at 99.7% to 100% and its recall at 99.5%. In 1,152 prompts that gave the evidence directly, a better value of one fact raised the target car's choice rate by 94 to 100 percentage points over a worse value, and a Chinese car priced 10% below an otherwise identical established car was chosen every time. With identical facts, real names and a stated Chinese origin had small or no effects, while the model chose the first-listed car in 378 of 384 answers. A car attributed to a known national media outlet beat cars attributed to an anonymous blog in all 192 source prompts, in any position. The data come from one model, two markets and one 69-minute collection run. For this model, most of the Chinese brands' visibility was present without search, search added about 5.5 points, and when the evidence was controlled, its facts decided the choice. 

---
# Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective 

**Authors**: Lingfeng Liu, Hongyu Gu, Ying Sun, Shijin Wang, Chao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09108)  

**Abstract**: Fixed graph propagation is widely used in graph collaborative filtering, yet its role is primarily understood from a representation-shaping perspective. We investigate a complementary optimization-conditioning question: how does a fixed propagator affect the process through which recommendation preferences are learned? To address this question, we introduce Propagator-Conditioned Optimization (PCO), which formulates fixed-propagator collaborative filtering as low-rank positive-semidefinite kernel learning over propagator-induced ranking measurements. PCO characterizes three effects: the expected ranking margins induced before preference learning, the early row-wise gradient pressure jointly determined by the propagator and triplet sampler, and the joint geometry governing the conditioning of ranking comparisons. Guided by these insights, we develop EQUIP, a no additional trainable parameters, plug-and-play propagator that leaves the loss, sampler, trainable factors, and auxiliary objectives unchanged. Experiments on four public benchmarks validate PCO's predictions and show that EQUIP improves optimization conditioning and convergence, weakens exposure-gradient coupling, and maintains competitive recommendation accuracy. Code is available in this https URL . 

---
# Impact of Response Length on Nugget-Level Stance Distribution in Conversational Search 

**Authors**: Momo Kumano, Ken Tobioka, Takehiro Yamamoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.08838)  

**Abstract**: In this study, we investigate how response length affects the nugget-level stance distribution of information in large language model (LLM)-based conversational search. The balance of pro and con information presented in system responses may influence user opinion formation, but it remains unclear whether changing response length also changes this balance. We focus on eleven controversial topics, such as "Are social networking sites good for our society?" For each topic, we generated ten pro-, neutral-, and con-stance queries, resulting in 330 queries in total. We then collected long and short responses from two LLMs, segmented the responses into nuggets, and assigned each nugget a pro, neutral, or con label with respect to the corresponding topic. The results show that short responses tend to contain fewer neutral nuggets and a higher proportion of nuggets aligned with the stance implied by the query than long responses. This tendency is especially clear for con-stance queries and is observed in both LLMs. We also find that the strength of this effect varies depending on the topic. These findings suggest that response length should be considered as a factor that can influence the balance of viewpoints presented in conversational search. 

---
# Generating Comparative Table by LLM-based Product Review Summarization 

**Authors**: Kanako Nakai, Takehiro Yamamoto, Hiroaki Ohshima  

**Link**: [PDF](https://arxiv.org/pdf/2612.08827)  

**Abstract**: In this study, we propose a method for generating a comparative table by summarizing product reviews using a Large Language Model (LLM). A comparative table summarizes, for each aspect of two products, the evaluations present in reviews and the number of reviews for each evaluation. By using an LLM to create the table, it becomes possible to generate the table on demand and to change the aspects to be compared depending on the products. The proposed method employs an LLM to extract aspects and their associated evaluations from reviews. These evaluations are summarized for each aspect to create a table mapping evaluations to their respective aspects. We used a review dataset from Rakuten Ichiba and automatically summarized reviews using an LLM to generate comparative tables. We conducted a user study to verify whether the tables are useful for comparing products. Based on the results of the user study, the proposed method was found to be more helpful for comparison than the baseline. 

---
# TG-CLEA: A Triplet Graph Attention Network with Contrastive Learning for Next Basket Recommendation 

**Authors**: Somayeh Zamani, Hamed Talebi, Mohammad Aliannejadi, Roman Obermaisser  

**Link**: [PDF](https://arxiv.org/pdf/2612.08772)  

**Abstract**: Predicting a user's future purchases in next-basket recommendations, considering their historical basket sequence, recently has gained considerable attention both in academia and industry. To improve recommendations, it is crucial to filter out irrelevant baskets and identify truly relevant items, given the unpredictable nature of user behaviors. In this regard, graph-based recommender systems use neighborhood data to derive embeddings. Therefore, in this paper, we propose the novel method, TG-CLEA, that utilizing the power of graph attention mechanisms with previously denoised triplet input data can enhance the ability of the next basket recommendation engine to capture intricate relationships and patterns, improving its overall performance. To achieve this, we adopt the CLEA denoising generator empowered by Gumbel Softmax. We then adaptively extract items relevant to the target item from a historical basket, obtaining two sub-basket sequences for each basket over each user. After that, we represent the positive and negative sub-baskets by creating two graphs, each based on their respective constituent items as well as the anchor graph as the inputs of the graph attention network. Finally, a two-stage anchor-guided contrastive learning process is used for relevance modeling. We conduct our experiments over three real-world datasets. The results demonstrate that our proposed TG-CLEA outperforms existing state-of-the-art alternatives in recommendation performance. 

---
# PAT: Popularity-Aware Tokenization for Generative Recommendation 

**Authors**: Yue Pan, Weiqin Yang, Bohao Wang, Xinyu Wang, Jing Cao, Jiawei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08742)  

**Abstract**: Despite the effectiveness of generative recommendation via token-wise autoregressive generation, we find that it suffers from severe popularity bias, concentrating disproportionate exposure on popular items. Through systematic empirical analysis, we identify upstream token-level popularity bias as a key root cause: standard frequency-agnostic quantization maps popular items onto a narrow subset of semantic tokens, and the dominance of these tokens is further amplified during downstream generation.
To address this issue at its source, we propose Popularity-Aware Tokenization (PAT), a backbone-agnostic framework that promotes higher popularity-weighted token entropy during tokenizer training. Because global token entropy over discrete assignments is non-differentiable in mini-batch training, PAT introduces a differentiable surrogate regularizer that tracks historical token popularity via an exponential moving average and guides local soft assignments away from over-concentrated tokens. Jointly optimizing this regularizer with the semantic reconstruction loss encourages a more balanced popularity allocation across semantically similar tokens while preserving representation fidelity. Operating strictly during upstream tokenization, PAT integrates seamlessly into existing generative recommendation backbones without altering model architectures or adding inference overhead. Extensive experiments across three public datasets and two representative backbones demonstrate the effectiveness of PAT in mitigating popularity bias while improving recommendation quality. 

---
# Base-Preserving Boundary Calibration for LLM-Enhanced Sequential Recommendation 

**Authors**: Jinfeng Xu, Zheyu Chen, Ziyue Peng, Zheng Lin, Jing Yang, Zhengru Fang, Shuo Yang, Jinze Li, Wenhao Yuan, Jian Chen, Victor Leung  

**Link**: [PDF](https://arxiv.org/pdf/2612.08653)  

**Abstract**: LLM-derived item embeddings have become an important tool for sequential recommendation by injecting semantic knowledge that interaction logs alone cannot provide. A remaining bottleneck is not only whether language models produce useful item representations, but also how such semantic evidence should be allowed to affect the final top-$K$ decision. We show that direct auxiliary ranking losses and unrestricted semantic residuals often improve one frequency region while damaging another, because they alter a base ranker that is already well calibrated for many users. This paper proposes Base-Preserving Boundary Calibration (BPBC), a backbone-agnostic layer that calibrates only uncertain candidate orders while preserving the original LLM-enhanced recommender. BPBC learns a detached candidate utility under a bounded score budget, activates it through validation-selected frequency and margin gates, and leaves large-margin base orders unchanged by construction. The framework turns semantic adaptation into a controlled decision-boundary problem rather than another representation-learning objective. Across recurrent, bidirectional, and self-attentive sequential backbones, BPBC improves strong LLM-enhanced recommenders under a unified evaluation protocol. Diagnostics show that the gains come from boundary-local calibration and automatic risk control, not from increasing the weight of auxiliary semantic losses. Appendix can be found in code repository. 

---
# Evaluating Query-Encoder Updates for a Fixed Image Index: Calibration, Transfer, Update Size, and Rank Depth 

**Authors**: Zijun Long, Congwen Liang, Yaoyu Jiang, Guanxuan Li, Yixiao Liu, Quan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.08575)  

**Abstract**: Updating only the query encoder keeps a text-to-image service's stored image index valid without re-encoding. We fit low-rank text-side updates on MS-COCO for four dual encoders (two CLIP models, SigLIP 2, and GME-2B) and evaluate against frozen image vectors on held-out COCO captions and the full Fashion200K, VisualNews, and RSICD catalogs. Three evaluation choices can distort or reverse conclusions. First, subtracting a tuned fraction of the source query mean without training adds 0.74 to 2.46 Recall@5 points, accounting for 42% to 144% of apparent gains over native encoders and reversing the measured sign on both CLIP models. On SigLIP 2, the calibrated original outperforms the update by 0.23 points. Second, three ordinary updates lower full-catalog VisualNews Recall@5 (542,246 images) by 2.1 to 2.4 points, including SigLIP 2, which shows no measurable COCO gain. Third, Recall@$k$ on a uniform positive-preserving gallery retaining fraction $f$ of distractors transitions near full-catalog depth $k/f$. A 5,000-image sample captures only one-third to three-fifths of VisualNews losses but inflates Fashion200K's 0.35-point drop to 2.66 points. The 120 queries flipping in a 5,000-image Fashion200K panel and the 36 flipping on the full catalog do not overlap. Pooling the calibrated original's top candidates reproduces exact full-catalog Recall@1-10 for these updates with 500 images per query on Fashion200K and 2,000 on VisualNews. Sizing updates solely on COCO development captions curbs regressions across all three seeds and outperforms a 64-step training-length ablation. Post-hoc LoRA scaling raises CLIP ViT-L/14's COCO gain from 2.15 to 4.32 points and turns its VisualNews loss into a 0.73-point gain. Text-tower interpolation reaches +6.36 points on COCO, and positive-congruent distillation keeps COCO negative flips below 0.6% of queries across all backbones and seeds. 

---
# Breaking the Tie: Personalized Reranking for Relevance-Saturated Educational User-Generated Content Search 

**Authors**: Anbang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08491)  

**Abstract**: In large-scale educational user-generated content search, strong semantic retrieval leaves a persistent gap: head queries yield relevance-saturated candidate pools where scores cluster tightly and ranking shifts from topical matching to fine-grained differentiation among near-tied candidates. We present a production case study from Quizlet, a leading educational technology platform, deploying a personalized LambdaMART reranker atop semantic retrieval. In a large-scale randomized online experiment (approximately 5.8 million sessions), retrieving and reranking a candidate pool twice the size of the displayed result set yields a statistically significant 2.70 percent lift in Search-to-Study, with the downstream engagement lift sustained across the seven-day measurement window (study time 0.91 percent, engaged learner rate 0.56 percent). An offline ablation shows that user features are load-bearing, while feature importance shows that user subject-affinity signals dominate and the semantic score ranks 32nd; together, these results indicate that the reranker learns complementary signal beyond what retrieval already captures. 

---
# Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It 

**Authors**: Enrico Nello  

**Link**: [PDF](https://arxiv.org/pdf/2612.08384)  

**Abstract**: Most Italian training data for neural retrieval is machine-translated from English, and almost none of it covers legislation. We present Nostrano, an openly licensed Italian retrieval dataset generated by a local LLM from 33,617 passages of native Italian text (Wikipedia and national legislation from Normattiva). It has four subsets: 59,815 retrieval queries and 12,371 reasoning queries, each with ten hard negatives scored by an 8B cross-encoder teacher; 7,571 three-turn conversations with full rewrites; and 9,996 queries with graded relevance judgments over ten candidates. The whole pipeline ran on one consumer GPU in roughly 135 GPU-hours. The test split was reviewed in full by an LLM of a different model family, with a human check of its objections; estimated error rates are 2% for retrieval, 12% for reasoning and 27% for conversations, and we publish them. In controlled comparisons with the same model, recipe and number of queries, Nostrano beats the strongest existing Italian training data (machine-translated) on EU-law retrieval in three model families -- a dense embedder, a late-interaction retriever and a cross-encoder -- and is on par elsewhere on Italian law, long documents and general-domain retrieval; an ablation shows that most of this advantage comes from the curated negatives and teacher scores rather than from the questions alone. We also release Setaccio, a 135M-parameter Italian cross-encoder distilled on Nostrano. Evaluated against 19 existing rerankers on identical candidate lists, it is on par with the best model up to roughly 300M parameters and 2.3x faster than bge-reranker-v2-m3 on CPU, while models 4-13x larger remain ahead. We release the data, the model and the code. 

---
# After the Model Change: Answer History Predicts Brand Mentions in a New Gemini Model Better than Brand Memory 

**Authors**: Dmitrij Żatuchin  

**Link**: [PDF](https://arxiv.org/pdf/2612.08345)  

**Abstract**: On 12 November 2026 Google brought Gemini 4 Hydrogen to Google Search for all users. Brand monitoring built on the previous model then needs to know whether the answer history collected so far still says which brands the new model will name. We froze forecasts from 12 Gemini 3.1 Pro answers per brand and question and scored them on Gemini 4 Hydrogen answers collected 2.5 days after the last Pro answer: 54 buyer questions in English, Estonian and Finnish, 12 software brands, 162 answers without search and 162 with search. We compared this history with two brand-level memory scores: a recall probe that asked Hydrogen to list the best-known brands in each category, and a public authority score derived from Hydrogen's recall. Without search, the pooled Pro history scored a Brier score of 0.0489, against 0.0313 for the same kind of forecast on Pro's own answers of 13 November. The arm with search also added a search instruction; there the history scored 0.0587, against 0.0563 for Pro history on a Pro wave with the same instruction. The recall probe scored 0.1986 and 0.2022, the authority score 0.2215 and 0.2216, and a constant 0.5 scores 0.25. History beat both memory scores in both arms, with every paired interval excluding zero, also with any one brand left out. Hydrogen ranked Microsoft Dynamics 365 among the best-known CRM brands and named it in 2% of answers; it never listed MyCashflow yet named it in 33% to 50% of answers about small online shops in Finland and Estonia. Of 197 brand and question cells that Pro named always or never on 13 November, 186 kept that pattern without search and 181 with search; the changes concentrated in e-commerce. Two model adjudicators confirmed all 100 sampled mentions. Per-question answer history survived this model change with a moderate loss of accuracy, and brand memory is a weak substitute for it. 

---
# Automating Low-Code RAG Agent Service Operations through Diagnosis and Improvement Guidance 

**Authors**: Heeyong Eun, Seungyeon Chung, Hyejee Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.08102)  

**Abstract**: Enterprise low-code AI agent platforms enable business users to configure retrieval-augmented generation (RAG) agents, creating a need for operational services that identify improvement targets and provide actionable guidance.
This paper presents an automated service that identifies RAG-agent improvement targets and generates evidence-based improvement guidance. The proposed approach combines standardized execution traces with RAG-specific diagnosis to track evidence across retrieval candidates, document selection, context construction, and model input.
We evaluated 200 controlled RAG executions derived from 100 HotpotQA questions, generating 800 diagnostic reports under four experimental conditions. Mean report-quality scores were 24.49 for the baseline, 23.84 for log-format standardization alone, 36.73 for RAG-specific diagnosis, and 56.53 for the proposed approach. RAG-specific diagnosis improved the score by 12.24 points over the baseline, while the proposed approach achieved a further 19.80-point improvement, yielding an overall gain of 32.04 points.
Future research will extend evaluation to normal executions and diverse RAG architectures, identify essential and optional logging steps, and automate concrete configuration and source-code improvement guidance for service operations. 

---
# Theoretical Grounds for Popularity Bias in Two-Tower Models Trained with Cosine-Based Loss 

**Authors**: Andrey Atamanyuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.08068)  

**Abstract**: Two-tower models may exhibit popularity bias: a positive correlation between item frequency and embedding norm inflates dot-product scores for popular items, making magnitude dominate over directional similarity in the retrieval outcomes. This phenomenon is due to specific properties of loss and encoder architecture. We identify sufficient conditions under which embedding updates are provably orthogonal to the current embedding and hence monotonically increase its norm. Our theory yields explicit guarantees for the emergence of popularity bias in practical two-tower setups (InfoNCE loss, asymmetric two-tower architecture, plain SGD on the item side) and corrects a common misconception in prior works that orthogonality of the gradient alone implies norm inflation for deep encoders. Empirical studies support the theory via geometry-first investigation: configurations that satisfy these premises exhibit strictly orthogonal embedding movements and a robust statistically significant frequency--norm coupling, whereas violations of any premise break orthogonality and yield non-systematic update trajectories. The results provide theoretical grounds for popularity bias in cosine-trained two-tower models (particularly in recommender systems, though not limited to them) and show when it should be expected in production systems. 

---
# Measuring Directed Documentation Structure with Normalized Magnetic Spectra 

**Authors**: Rocker D'Antonio, Dimitrios Michael Manias  

**Link**: [PDF](https://arxiv.org/pdf/2612.11515)  

**Abstract**: Answering procedural questions can require information from several documentation pages. Hyperlink direction shapes the routes available to readers and retrieval agents seeking the semantic context needed to answer. This work evaluates an established symmetric normalized magnetic Laplacian as a documentation measurement profile, with explicit graph views, ordinary connectivity comparators and numerical qualification, implemented in the reusable RetrievalArena framework introduced in this work. Across fourteen corpus snapshots, component profiles reveal structural differences whose interpretation depends on connected coverage, charge and topology. Controlled directed-cycle reversals preserve the weighted undirected graph, degrees, reciprocity, connectivity partitions and trophic incoherence. They produce numerically resolved changes in ten corpora (54 of 77 selected reversals), with magnitudes and localization varying by corpus. A whole-corpus Docker refinement application changes the profiles and supplies observed use of editor-added links, without establishing improved retrieval or answer quality. The study establishes orientation sensitivity, blind spots and the coverage and localization checks needed for interpretation. 

---
# OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech 

**Authors**: Mykhailo Shtopko, Ihor Stepanov, Dmytro Vodianytskyi, Oleksandr Lukashov  

**Link**: [PDF](https://arxiv.org/pdf/2612.11176)  

**Abstract**: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2), 1.2 points below the teacher's public results, reaches 91.5% of the teacher on the English non-OCR tasks of MIEB with 2.7x fewer active parameters per image, and comes within 1.2 points of it on the English speech tasks of MAEB. The 4-layer OmniDeBERTa-100M-A30M-Embedder, with 30M active parameters, keeps 96.7% of the teacher's MTEB score. OmniDeBERTa-300M-A115M-Base transcribes LibriSpeech with 3.6% and 7.3% WER on test-clean and test-other, close to Whisper this http URL, and reaches 79.0 CIDEr zero-shot on NoCaps with selection among six candidates. All Embedders share the teacher's vector space and, on GPU with our fused kernels, encode images and speech 4-18x faster than the teacher. 

---
# Equal ε, Unequal Exposure: Re-identification Disparities in LDP for Music 

**Authors**: Najla Sadek, Razane Tajeddine  

**Link**: [PDF](https://arxiv.org/pdf/2612.11144)  

**Abstract**: Local differential privacy (LDP) provides a formal $(\varepsilon,\delta)$-guarantee. Under pure LDP ($\delta=0$), mechanisms with the same $\varepsilon$ satisfy the same worst-case indistinguishability bound, yet this does not imply the same empirical re-identification risk. We design two $\varepsilon$-LDP randomised-response mechanisms for melodies that act independently on each note (per-note $\varepsilon$-LDP over pitch classes): with probability $p(\varepsilon)$ the note is kept, otherwise it is replaced by a note drawn from a replacement set. The mechanisms differ only in this set: a structure-agnostic one uses a random set of seven pitch classes drawn per melody, while a structure-aware one uses the C-major scale. Using a 1-nearest-neighbour retrieval attack with a length-normalised melodic distance on 200 Essen folksongs, we show that the structure-aware mechanism leaks up to 2.9x more melodic identity at $\varepsilon=\ln 4$ (572 vs. 195 correct retrievals of 6,000 queries; non-monotonic in $\varepsilon$). A naive mechanism-agnostic evaluator would overstate this gap (up to 4.8x). On Meertens 500 (Dutch folk, $\chi=8.8\%$, where $\chi$ is the fraction of notes outside C major) and SymbTr 200 (Turkish makam, $\chi=21.5\%$), the gap varies with chromaticity, reaching 3.4x and 2.1x respectively, with the SymbTr gap shrinking to parity or a slight reversal at high $\varepsilon$. On the highly chromatic Weimar Jazz Database ($\chi=37.9\%$), the effect reverses under our retrieval-based attackers (ratio $<1$ for all $\varepsilon$), although a likelihood-based attacker restores a modest ratio $>1$, so the direction depends on the attacker as well as the corpus. Equal $\varepsilon$ therefore does not ensure equal privacy exposure: risk also depends on the structural relationship between the corpus and the replacement set, which practitioners must audit independently of $\varepsilon$. 

---
# Relaxing the Equal-Weight Assumption: A Citation Intent-Framework for Novelty Measurement of Academic Papers 

**Authors**: Yi Xiang, Chenggang Yang, Chengzhi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10968)  

**Abstract**: Quantifying academic papers' novelty through the lens of recombinant innovation is a foundational paradigm in scientometrics. However, traditional approaches typically rely on an equal-weight assumption, treating knowledge units as equally important while overlooking their differentiated contributions to a paper's substantive novelty. To address this limitation, this study proposes a measurement framework that integrates fine-grained citation intents to capture these differences in contributions. Leveraging deep learning models, we classify in-text citation contexts into three primary intent categories: Background, Method, and Result Comparison. These intents are then translated into ordinal weights and incorporated into the computation of combinatorial novelty. Empirical validation against external expert benchmark datasets shows that the intent-weighted measures improve the directional alignment with human expert judgments compared to unweighted baselines, while citation intent provides more informative differentiation than citation frequency alone. Extensive sensitivity and robustness analyses across alternative benchmark datasets, intent-weight specifications, and novelty measurement formulations further support the robustness of the main empirical patterns. Overall, this study demonstrates the value of relaxing the equal-weight assumption through citation-intent information in novelty measurement and illustrates how advanced scientific text-mining techniques can be integrated into large-scale research evaluation. 

---
# Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents 

**Authors**: Zhenyu Lei, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10320)  

**Abstract**: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extracted from a lightweight retrieval probe to estimate each view's utility. Dual-Level Utility Supervision (DUS) integrates LLM judgments of evidence sufficiency and answer correctness with gold-answer F1, giving greater weight to judge signals when F1 poorly distinguishes candidate views. At inference time, MemRx executes only on the selected view and requires a single LLM call. Experiments on LoCoMo and PerLTQA demonstrate the benefits of adaptive transformation selection, with gains of up to 2.05 average F1 points over the strongest fixed transformation on LoCoMo. 

---
# How Much of a Retrieval Gain Is Noise? 

**Authors**: Raghav Kachroo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10224)  

**Abstract**: Image and video retrieval benchmarks give each test item several text queries, such as five captions per image or about forty per video, but results are reported as if every query were independent. We measure what this hides. When items have many queries, error bars are about 3x too small: on MSVD's human captions as on a benchmark built from paraphrases. On MSVD, 4 of 10 comparisons between fine-tuned models look significant only under the usual calculation, and two training runs of the same recipe look significantly different about half the time. With five captions per image (COCO, Flickr30k) the effect is smaller (1.2-1.3x), but the test sets are small: on Flickr30k, two fine-tuned models need a gap of about 1.8 R@1 points to be detected reliably (80% power), so a single-run gain of one or two points needs an interval before it is claimed. Training seeds add about as much noise again. We suggest three simple fixes and release a tool that applies them. 

---
# CHASE: Conformal Heuristic Search for Multi-hop Evidence Retrieval on Knowledge Graphs 

**Authors**: Duong Hien Chi Kien, Huynh Thanh Trung  

**Link**: [PDF](https://arxiv.org/pdf/2612.09862)  

**Abstract**: We study bounded-hop evidence retrieval on knowledge graphs, where a system returns answer entities with evidence walks and aims for the set to contain at least one correct answer with probability at least $1-\alpha$. Graph search prunes branches irreversibly: local per-hop calibration can accumulate errors, while post-hoc conformal filtering after a fixed beam is capped by beam recall. We introduce CHASE, a conformal heuristic search method whose question-level nonconformity score is the smallest pruning threshold at which search reaches a gold answer. For a state-based scorer, this score is computed exactly by a bottleneck dynamic program over graph states, enabling calibrated pruning inside search with one exchangeable score per question. The guarantee is standard marginal split-conformal coverage under exchangeability, but it cannot exceed the $H$-hop reachability ceiling and abstains when the requested level is not certifiable. On WebQSP, CWQ, and BioHopR with $H=2$, exchangeable re-split coverage tracks the target within 0.5 percentage points above the Hit@1 floor. Same-scorer comparisons isolate set construction: every statistically significant comparison against UaG-style variants and wide CPR-style beams favors CHASE, while narrow beams trade smaller sets for a hard recall cap. Sets can grow near the reachability ceiling, e.g., CWQ at an 80% target. Conformal training reduces APSS by 20-59%, and pruned search exactly matches unpruned DP output while visiting 3-27x fewer DP states with zero LLM calls. 

---
# Past the Plateau: Offline Optimization of Already-Strong Prompts 

**Authors**: Pan Du, Yuyang Liu, Omar Bari  

**Link**: [PDF](https://arxiv.org/pdf/2612.09781)  

**Abstract**: A recurring situation in production NLP is a prompt that is already strong, written by domain experts and hardened through search-based optimizers until further manual effort stops paying off. We present an empirical study of late-stage prompt optimization, asking whether a lightweight, offline-trained model can extract additional gains from an already-strong prompt cheaply enough to be practical. We study this on two public benchmarks (GSM8K, IFBench), using public data, task-standard metrics, and a specified train/validation/test protocol, and validate it on a proprietary legal citation-verification task derived from a deployed product workflow and an expert-refined prompt, for which we report relative gains only. We find that (i) measurable gains remain past the plateau, including on top of a strong search optimizer it composes with; (ii) the gains come from systematic, bidirectional calibration rather than blunt strictness, and require a learned preference model, since naively sampling and selecting variants does not suffice in the near-ceiling regime; and (iii) how much it helps depends on how much headroom remains, an empirical pattern that can help indicate when to apply it. The method is inexpensive to apply within a task/prompt family: after a one-time offline data-construction and training cost, it produces a candidate static prompt in a single reformulator pass, with no live search loop. This makes it feasible for the late-stage problem rather than cheaper than search at the same task. 

---
# CRISP: Coarse-to-Fine Refinement with Informative Global Semantic Profiling for Topic Dilution 

**Authors**: Yuanfeng Shang, Yishan Jiang, Jiaren Li, Xiaorui Wang, Yuxuan Yang, Chunjie Luo, Fanda Fan, Jianfeng Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09736)  

**Abstract**: When large language models (LLMs) generate topic labels in standard pipelines, each label is produced in isolation from the rest of the document collection. We show that this lack of global context leads to Topic Dilution: labels that are semantically valid but systematically too broad to differentiate between clusters. We trace this failure to a dual deficiency: contextual isolation deprives the LLM of cross-cluster awareness, while unfiltered intra-cluster noise obscures each cluster's distinctive identity. We propose CRISP, a training-free coarse-to-fine framework that first constructs a discriminative profile of the entire document space and then uses this profile to steer fine-grained per-cluster label generation, supplying the cross-cluster awareness absent from standard pipelines. We further introduce Semantic Entropy ($H_{\mathrm{sem}}$), a metric that captures over-generalization where conventional co-occurrence measures fail. On standard benchmarks, CRISP reduces semantic entropy to within 0.01 entropy units of embedding-based discriminability on all three benchmarks and lifts label-driven document retrieval P@5 from 0.37 to 0.71. On 20 Newsgroups, CRISP-All achieves a zero-shot classification Macro-F1 of 44.3%, compared with 33.8% for TopicGPT. 

---
# Automated Data Collection and Registration System for Politically Exposed Persons: A Solution for Financial Innovation 

**Authors**: Richard Marko, Ctibor Kovalčík  

**Link**: [PDF](https://arxiv.org/pdf/2612.09706)  

**Abstract**: Politically exposed person (PEP) screening remains hampered by fragmented, unstructured, and fast-changing public information. Existing solutions are either proprietary and opaque or narrowly scoped scrapers that lack auditability and consistent quality controls. We present an end-to-end, provenance-aware system that automatically acquires, validates, normalizes, and stores PEP profiles from publicly accessible web sources. The system introduces (i) a jurisdiction-agnostic PEP schema that models offices, terms, affiliations, and close-associate relationships with temporal scope and source provenance; (ii) a modular extraction pipeline for heterogeneous websites; and (iii) cross-source verification and entity resolution to reconcile noisy, multilingual signals into a single profile. Beyond basic identity, the pipeline aggregates photographs, biographical details, and contextual metadata and packages an evidence bundle (URLs, timestamps, snapshots) to support audit and explainability. We evaluate coverage, precision, timeliness, and cost at scale against public baselines and official rosters, and we discuss deployment trade-offs, legal/ethical safeguards, and failure modes. The results show a transparent, auditable alternative to black-box lists and demonstrate practical applicability to AML operations. 

---
# Forensic Localization in LLM Multi-Agent Systems 

**Authors**: Anjun Gao, Yueyang Quan, Yufei Xia, Zhuqing Liu, Minghong Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09438)  

**Abstract**: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based multi-agent systems, which spans three application scenarios, four communication structures, and twelve attack instances, with 21,200 interaction logs annotated at the agent, module, and unit levels. We further propose MATracer, a black-box forensic framework that resolves the three-level attribution through a coarse-to-fine cascade driven by log-likelihood queries on a proxy LLM, progressively localizing the source agent, the compromised module, and the contaminated units. Extensive experiments show that MATracer accurately localizes the attack across diverse multi-agent settings, outperforms ten baselines on nearly every configuration and attack, and remains robust under adaptive attacks. Our code and data are available at this https URL. 

---
# Syntactic-Semantic Feature Fusion for Entity Extraction in Tunnel Specification Knowledge Graph Construction 

**Authors**: Yafei Sun, Xuesong Shen, Sisi Zlatanova, Khalegh Barati, Milad Mousavi, James Linke  

**Link**: [PDF](https://arxiv.org/pdf/2612.09323)  

**Abstract**: Tunnel specifications contain dense technical knowledge governing infrastructure design and maintenance, yet this knowledge remains largely trapped in unstructured text. Knowledge graphs can organize such regulatory content into a structured, queryable form, but their construction hinges on accurate entity extraction from highly specialized documents. This paper proposes a feature fusion framework for named entity recognition that integrates part-of-speech embeddings with contextual representations from a pretrained language model, feeding the combined features into a neural network decoder for sequence labelling. Two fusion strategies, direct concatenation and attention-gated integration, are evaluated. Extracted entities are linked through rule-based relation extraction and stored in a graph database. Experiments on annotated clauses from real-world tunnel specifications covering ventilation, fire safety, and electrical systems show that the attention-gated model achieves a weighted F1 of 86.6%, outperforming the baseline by 2.8 percentage points. Ablation results confirm that syntactic features yield benefits for entity categories prone to ambiguous boundaries. 

---
# Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval 

**Authors**: Xuhang Lou, Jun Li, Haomiao Tang, Shu-Tao Xia, Jinpeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08640)  

**Abstract**: Composed Image Retrieval aims to retrieve the target image given a reference image and a textual modification. Existing methods either overlook fine-grained editing on image components or rely on direct alignment in the fine-grained level without holistic semantics. To address this issue, we propose REBIND, an Unbind-Edit-Rebind pipeline that unbinds components from the holistic visual space, edits them according to the fine-grained modification, and rebinds them back for retrieval. Specifically, we first map the holistic image representations into fine-grained components through a network parameterized with the Cayley transform. The model then learns to distinguish preserved and active components according to the modification text via Partial Optimal Transport and performs adaptive editing. Finally, the edited components are rebound to holistic semantics for retrieval. Extensive experiments on Fashion-IQ and CIRR demonstrate that REBIND achieves state-of-the-art performance. 

---
# A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization 

**Authors**: Jiawei Sun, Ruijie Ye, Zhennan Pang, Yihao Song, Zijun Chen, Chaoyang Ouyang, Siru Chen, Xianting Huang, Xiyu Wang, Yuling Xiong, Jiahe Yu, Kaihui Wu, Chao Zhou, Junwei Pan, Chengguo Yin, Haijie Gu, Irwin King, Shaohua Liu, Shudong Huang, Qingsong Luo, Shaoxin Liu, Changyuan Cui, Hanbin Wang, Zhigang Jiang, Xi Chen, Lingling Li, Xing Zhou, Liang Fang, Yilong Sun, Liwen Xiao, Ze'en Xu, Zhenzhen Chai, Henghuan Wang, Shijie Quan, Bo Fu, Zhangbin Zhu, Lei Xiao, Qin Xie, Anduin Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08441)  

**Abstract**: As AI systems evolve into tool-using agents, open-ended optimization can proceed through repeated intervention and reliable evaluation. Yet many existing systems remain workflow-centric, with predefined stages and roles, and follow a single lineage or rely on hand-designed exploration mechanisms. We present NOVA, a self-evolving, agent-centric swarm of AI researchers for tasks with well-defined evaluation metrics. Agents coordinate through shared experimental state, observing one another as part of their evolving environment while maintaining distinct research preferences. Under a fixed budget, agent concurrency governs the breadth-depth trade-off, and budget-mediated selection determines which agents remain active. Role Evolution distills successful and failed trajectories into updated agent policies. The knowledge loop integrates external literature, business knowledge, and experimental evidence through on-demand research and an agent-facing LLM Wiki, while a Reflector maintains an external Wiki for humans. We evaluate NOVA across recommendation model optimization, learning-algorithm optimization, low-level performance engineering, and constrained mathematical optimization, and further validate it through competition against human teams and production deployment. NOVA ranks 1st among 630 teams in the preliminary round and 4th among 20 finalist teams in the Tencent Advertising Algorithm Competition, and delivers GMV lifts of 2.2% and 1.3% in two human-approved online A/B tests on Weixin Moments. These results show that NOVA has shifted optimization from AI-in-the-human-loop to human-in-the-AI-loop, where humans define objectives and boundaries and intervene only when needed. 

---
# Generative AI search boosts perceived result quality regardless of the underlying information availability 

**Authors**: Marianne Aubin Le Quéré, Isabel Corpus, Stephen Dong, Mor Naaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.08402)  

**Abstract**: The broad introduction of generative AI into popular search engines is reshaping global information access. What happens when these AI summaries are generated in low-quality information environments? We used the natural variation in availability of information for U.S. counties to perform a large-scale audit of Google's AI Overview (AIO) feature of generated search summaries. Issuing 115 civic queries across all 3,000+ U.S. counties at two different time points, we show that Google's AIOs are generated at very high rates even in information-sparse environments, and that summaries generated for lower-resourced counties disproportionately draw on databases and aggregators over local news or government sources. A pre-registered online experiment (N = 1,971) further demonstrates that participants consistently perceive AIOs as more relevant and more credible than traditional search results. AIOs also substantially reduce participants' propensity to click on cited sources. Additionally, our results indicate that, when evaluating AIOs, people may have a harder time distinguishing between high and low-information environments. Together, these findings suggest that AI-based search makes information seem more reliable than traditional search results, and washes out the differences between low- and high-quality information. Generally, while AIOs seem to build on high-quality information when available, they undermine it in two major ways: people are less likely to engage with sources directly, and they may not notice when high-quality information is gone. 

---
# RaBitQ Vector Search on the Arm Cores of a CXL Memory Device: Costs, Energy, and a Hot Tier 

**Authors**: Shiju Li, Younghoon Min, Hoshik Kim, Jongryool Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.08375)  

**Abstract**: Some CXL memory devices carry processors. We measure two-stage RaBitQ vector search on one, Marvell's Structera A with 16 Arm cores. Its speed depends on four costs: the call, the memory path, the waiting host thread, and irregular refinement. With these handled, one board reaches the single-query IVF latency of a tuned 32-core host socket at about a third of the incremental energy. On billion-scale DEEP1B, the board keeps the most-probed clusters as a hot tier in front of CXL memory, which lowers median latency by 18% and energy by 17%. Against a host DRAM cache with the same clusters, it saves 13% energy at equal latency. The gain grows with the memory its cores reach. 

---
# Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories 

**Authors**: Mario Michael Krell, Ellen Ma, Sebastian Zuba, Marcus Yearwood  

**Link**: [PDF](https://arxiv.org/pdf/2612.04967)  

**Abstract**: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (Vendi count over embeddings), coverage (over category pairs within semantic axes), and complexity (lookup type, and number and selection of constrained semantic axes). We find that without constraints from semantic axes, we observe diversity collapse in question-drafting which replicates in both a private cohort and DHRD. On the Stockholm cohort, a Vendi count over sentence embeddings finds 7.6 distinct questions per 40 exported free draws, against 12.2 to 14.8 for constrained questions. Our variety and coverage findings replicate across three LLM families (Claude Opus 5, GPT-5.6, and Gemini 3.5 Flash) and all three cities in DHRD. We release PantryBenchGen for teams to generate benchmarks from their own data, with the DHRD run and its Mem0 and Letta artifacts as a reference. 

---
