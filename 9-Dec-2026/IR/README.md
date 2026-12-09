# Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale 

**Authors**: Nicola Cogotti  

**Link**: [PDF](https://arxiv.org/pdf/2612.13449)  

**Abstract**: We evaluate Noesis, a production deterministic-first retrieval system, on the four regimes where enterprise RAG actually runs: multi-turn conversations, cross-domain synthesis across separately maintained knowledge bases, numerical reasoning over financial documents, and grounded single-shot enterprise work. Current RAG and GraphRAG systems still produce confabulated values at rates exceeding 10% on real enterprise queries. Our headline results: (i) a 4B model on local hardware passes 125/125 on an enterprise certification battery over three production corpora, with zero confabulated values; (ii) the production system nearly doubles cross-domain bridge discovery over flat retrieval at the 2B edge class, with the advantage largest exactly where on-premises deployments operate; (iii) on a 1,000-question public multi-hop benchmark, the production configuration -- local 35B on the agentic path -- is the best of four path x model cells (85.15% content accuracy), matching the companion paper's frontier-API cell (84.95%) at zero per-token cost; zero of 4,000 answers are classified ungrounded; (iv) on two held-out corpora never seen -- enterprise SEC filings and research papers -- the same 4B system reaches 83.3% correct-or-partial, nine times the bare 4B (9.2%) and 6.3 points above flat retrieval, with zero confabulated values. Verifiability on the adversarial TAT-QA sample: 89% of correct answers traceable to source, versus 56% for conventional retrieval. All measurements come from one deployment across seven domains, with no per-domain tuning. 

---
# When the Best Items Disappear First: Availability Bias in Recommender Systems 

**Authors**: Wenjun Zhou, Pan Li, D.J. Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13427)  

**Abstract**: Many digital platforms, such as crowdfunding, job, and housing marketplaces, are demand-depleted, in that the most attractive items draw the most demand and close first. Recommender systems learn by contrasting each chosen item with items sampled from the catalog (i.e., negative sampling), which treats the closed items as if they were rejected by later users. We argue that, when demand decides which items close, this practice penalizes the best items and misguides model training and selection. We term this phenomenon availability bias. We prove that, even with unlimited data, the naive estimator does not recover the true utility of each item. Its limit is offset by an item-specific shift determined by how often the item was open and by its competition. This shift varies across items and can distort the learned ranking. To remove this bias, we propose the active-set estimator, which contrasts each chosen item only with other items open at the interaction time, and we prove that it recovers the true utilities. To provide empirical evidence, we train and evaluate recommenders with and without the active set on the full log of an education-crowdfunding platform. Evaluation over the whole catalog would lead the platform to drop features such as funding progress from its most accurate model, so that the deployed model is 14% less accurate and captures 9% fewer donation dollars. On two further platforms, the direction and size of the bias largely follow how demand affects availability, consistent with our theory. A platform should first check whether demand decides when its items close and, if so, train, evaluate, and select its recommenders over the active set. State features raise accuracy substantially, and models with them depend most on the active set. Which items a recommender contrasts is therefore a design decision that can change the deployed model. 

---
# EvoUSR: Self-Evolving Expert Teachers for Low-Resource User Simulation in Recommender Systems 

**Authors**: Chenghao Yang, Junyi Bian, Haipang Wu, Qiang Wang, Jitao Sang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13269)  

**Abstract**: Simulated users let Web platforms test recommendation changes before real users see them, but only if their choices match real choices. Because labeled choices are scarce, a small simulator trained on them alone gets little supervision. A generic LLM can label more scenarios but passes on its behavioral bias, and filtering its labels against real choices needs one real label per checked example. We introduce EvoUSR, which instead spends limited behavior feedback on reusable decision rules for a frozen teacher LLM, whose labels on unlabeled scenarios then train a lightweight student. EvoUSR rewrites whole rule sets from the full prediction context and screens each rewrite by executing it and counting the errors it repairs and introduces. On UserMirrorer-eval, a public benchmark of 6,400 scenarios in 11 domains, the resulting expert teacher reaches 49.41% macro accuracy with 100 fit and 100 validation labels per domain, compared with 47.54% for the matched teacher without rules. A Qwen3.5-2B student trained on the expert teacher's labels for 10,000 unlabeled inputs, whose target choices the teacher never reads, reaches $42.13 \pm 0.49$% macro accuracy, against $41.36 \pm 0.09$% with labels from the matched teacher and $39.24 \pm 1.30$% for SFT on the same real labels. 

---
# Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval 

**Authors**: Yun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12984)  

**Abstract**: TREC RAG 2026 asks for long-form answers to persona-rich narratives over whole web documents. Many pipelines prepare the retrieved evidence before generation, for example by extracting claims, but whether such preparation can make up for a weaker generator is not known. Here, with retrieval and reranking fixed, we cross two generators, GPT-5.6 Terra and Gemma 4 31B, with two inputs, the reranked documents and claims extracted from them, and compare the answers pairwise with an LLM judge. With either generator the answer written from claims is preferred, by a similar margin, but claims do not make up for the weaker generator: GPT-5.6 Terra on documents beats Gemma 4 31B on claims on 116 of 119 narratives. We also find that no judge we tested is the most order-consistent on both of two close comparisons. Our submitted run, GPT-5.6 Terra writing from claims, has the highest nugget coverage of any evaluated run on the 25 narratives with nuggets written by NIST assessors. Our code will be available at this https URL. 

---
# GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search 

**Authors**: Chunyuan Yuan, Chong Zhang, Wei Pan, Xiaoyu He, Ming Pang, Changping Peng, Law Ching  

**Link**: [PDF](https://arxiv.org/pdf/2612.12974)  

**Abstract**: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.
To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale learning, retrieval, and ranking within a unified student objective. Specifically, reward-aligned Chain-of-Thought (CoT) supervision distills behavior-grounded reasoning signals into continuous intent states during training. Fast-Thinking Inference bypasses explicit CoT and ID generation, directly generating multiple intent embeddings for parallel retrieval and downstream ranking. Extensive offline experiments and an online A/B test on live traffic demonstrate improvements in retrieval/ranking quality and statistically significant business gains. 

---
# FUSE: From Discrete to Continuous Attribute Unlearning in Recommender Systems 

**Authors**: Yuyuan Li, Kaixiang Li, Xiaohua Feng, Junjie Fang, Jiaming Zhang, Bowen Li, Tianyu Du, Qiang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12929)  

**Abstract**: Recommender systems learn user representations from historical interactions, but these representations may encode sensitive attributes and expose users to attribute inference attacks. Attribute unlearning offers a potential mitigation strategy, but existing methods mainly target discrete attributes and formulate leakage as categorical inference. Our empirical studies show that this discrete view is limited, as adversaries can infer continuous attributes from user representations. This motivates continuous attribute unlearning, where sensitive information manifests as continuous variation rather than class category. However, directly extending discrete unlearning methods faces two challenges: i) eliminating class separability is insufficient, since continuous attributes can be recovered through implicit functional mappings; and ii) disrupting these mappings severely distorts embedding structures and impairs recommendation performance. To address these challenges, we propose FUSE, a unified attribute unlearning framework for both discrete and continuous attributes. Specifically, we suppress attribute-induced local geometry, weakening exploitable functional mappings through a unified geometric formulation, thereby addressing CH1. By preserving the geometry underlying original recommendation ranking, we limit representation distortion to maintain recommendation performance, thereby addressing CH2. Experiments on four real-world datasets show that FUSE achieves effective continuous attribute unlearning, remains compatible with discrete attribute unlearning, and strikes a favorable trade-off between unlearning effectiveness and recommendation utility. 

---
# OPERA Technical Report 

**Authors**: Ge Fan, Chenyi Wang, Sitong Lu, Xinran Fan, Kai Meng, Cong Luo, Xinao Wang, Huabin Chen, Shuyan Liu, Huiping Chu, Jialin Liu, Minxuan Wu, Xuwen Wang, Weimin Li, Yuanxi Ma, Fangmei Zhu, Jinguo Gao, Nan Zhao, Yang Fu, Han Zhu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12810)  

**Abstract**: Industrial recommendation feeds serving tens of millions of daily active users interleave heterogeneous content (product videos, short dramas, live streams, and ads) on one page. Conventional cascades decouple fine ranking from cross-source blending, redundantly re-scoring retained candidates across isolated pipelines while limiting re-ranking to a few dozen items per request. We present OPERA (One-Pass Estimation for Ranking and Allocation of Heterogeneous Content), a production redesign that unifies pointwise prediction vertically across stages and horizontally across content types while decoupling shared estimation from business-specific allocation. OPERA (1) unifies event tracking, labels, and multi-task scoring in a shared model (Overture) with sample-type-aware feature masking; (2) validates cross-stage agreement via production replay before merging fine ranking and blending into one-pass serving, while relocating position-dependent policies to the served order; and (3) reinvests the reclaimed latency into business-specific delivery channels and type-based slot reservation for heuristic and generative sequence generation, scaling re-ranking roughly eightfold to hundreds of candidates with minimal net latency overhead.
Deployed across our video feed in 2025-2026, a joint A/B test lifted effective consumption PV by 13.36% and item-page views (IPV) by 12.01%, alongside higher order and add-to-cart counts; on an evaluated traffic subset, page-level diversity satisfaction rose by 26.12 percentage points over the legacy baseline. Pool-size studies show that candidate-pool scaling depends on aligned allocation rules and fusion weights, while exposure guardrails govern the production operating point. Extending this design to a purchase-oriented feed via service colocation scaled re-ranking to roughly a thousand candidates, lifting attributed orders and transaction value. 

---
# RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation 

**Authors**: Yuqing Liu, Huiyuan Chen, Jingru Cheng, Geo Zhang, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12107)  

**Abstract**: Scaling sequential recommenders through deeper stacks increases computational depth and parameter count together, raising the question of how much independent parameterization is needed to preserve recommendation performance. We introduce RecScale, a framework that combines recursive parameter sharing with depth-specific low-rank specialization, decoupling computational depth from the number of independent encoder blocks. We instantiate RecScale on attention-based HSTU and state-space Mamba-2 encoders, jointly training shared weights and adapters from scratch. Experiments on four Amazon datasets show that, at a matched effective depth of 16, sharing two blocks across eight loop iterations reduces encoder parameters by approximately 87.5%, with average relative performance losses of approximately 3-4%. Adding depth-specific specialization narrows HSTU's average NDCG@10 loss to 0.94% and yields a 1.50% gain for Mamba-2, while retaining encoder parameter reductions of at least 57.7% and 59.0%, respectively. Further analyses characterize how shared block count, adapter rank, computational depth, and loop strategy shape this trade-off. These findings show that stacking less and looping more offers a parameter-efficient alternative to independent depth expansion. Our code is available at this https URL 

---
# Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG 

**Authors**: Hua Ye, Yuqin Dai, Canran Xiao, Yongliang Shen, Jun Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.11788)  

**Abstract**: Agentic retrieval-augmented generation (RAG) uses workflows to retrieve and process evidence. However, training RAG policies is computationally expensive, while handcrafting workflows requires repeated case review and validation. Reusing past workflows offers an alternative, but previously effective workflows may become counterproductive under new conditions. We investigate failure modes in RAG workflow reuse and identify three phenomena: Workflow Reversal, Success Mismatch, and Noise Amplification Loop. These findings motivate verifying whether a workflow provides a benefit under the evidence conditions in which it is applied. To avoid ineffective reuse, we propose REMEDY-RAG with three stages: Discover, Verify, and Assemble. It extracts workflows from past executions, learns evidence-conditioned assignments from paired gains over no intervention, and independently verifies these assignments. An external workflow map selects a verified workflow or no intervention based on the initial evidence state. With the same verified workflow, evidence-conditioned admission raises macro F1 from 47.0 to 50.3 across three QA benchmarks. Across five benchmarks, REMEDY-RAG with a frozen Qwen3-8B executor reaches 50.8 macro F1, surpassing the strongest baseline while using 80.1% less offline adaptation compute. The map complements policy training and improves the performance of Qwen3-32B and GPT-5.4 without target-side rediscovery, reverification, or tuning. These results highlight the value of learning and verifying when past experience improves agentic RAG. 

---
# When Early Offline Evaluation Rejects Better Conversion Models 

**Authors**: Zhe Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.13650)  

**Abstract**: Conversion-rate models are often compared offline on recent clicks whose conversions are still arriving. Such comparisons favor the model with lower average logits on the pending conversions. On Criteo data with 30-day labels, a network trained with a delayed-feedback loss had the lower mature log loss in all 8 development and holdout windows, yet a comparison one day after each window rejected it every time. Inverse probability of censoring weighting and label imputation remove most of this bias, but each fails under conditions found in real data, and their residual error matters more as traffic grows. Using only information available at each decision, a rule that declares a winner only when both corrections agree beyond a bias margin chose wrongly in 2.5% of Criteo comparisons with 7-day labels, and only between nearly tied models, against 25.0% for direct comparison. In a 21-week e-commerce replay with 30-day labels, it never chose wrongly and decided 1.4 days sooner on average than an equally safe test on imputed labels after three days. Opposite shifts in conversion rate and delays can still mislead both corrections. Delayed feedback thus changes how such models should be evaluated, not just trained. 

---
# DoZero: Tiny Portuguese Embedding Models Trained from Scratch 

**Authors**: Tardelli Ronan Coelho Stekel  

**Link**: [PDF](https://arxiv.org/pdf/2612.13444)  

**Abstract**: We present DoZero, a family of Brazilian-Portuguese text-embedding models with 1.5M, 7.5M and 37.5M parameters, trained from random initialization. Each model is a single mixture-of-experts encoder with two output views: a mean-pooled single vector for classification, clustering and similarity, and 128-dimensional per-token vectors scored with MaxSim (late interaction) for search. Training has two stages. The first distills Qwen3-Embedding-8B into the single vector on 800k decontaminated Portuguese texts. The second trains both views jointly on up to 690k synthetic query-passage pairs written by an LLM and filtered by a teacher round trip, with mined hard negatives and knowledge distillation from a ColBERT teacher. On MTEB-BR, a benchmark of native Brazilian-Portuguese tasks, the 1.5M and 7.5M models reach 48.6 and 50.0 macro when the eight search tasks are routed to the MaxSim view (46.0 and 48.7 with the single vector alone). No model below 97M parameters on the MTEB-BR leaderboard scores higher. On four CPU cores the two models encode 390 and 80 passages per second, 18 and 3.7 times as many as multilingual-e5-small. In our ablations, a pretrained initialization brought no gain for the single vector, more synthetic data mattered more than the choice among ColBERT teachers, and a much larger teacher hurt a very small student. Scaling the student to 37.5M parameters adds only +1.1 macro. A comparison with the teachers suggests why: in search the students reach 91-97% of their ColBERT teachers, but they recover only 67-78% of the large teacher's pair-classification and STS quality, which points to the supervision signal rather than model capacity as the limiting factor. Models, code, training data and teacher vectors are released under permissive licenses. 

---
# Learning Distance between Mathematical Expressions 

**Authors**: Pavan Kumar Perepu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12785)  

**Abstract**: For a given query in LaTeX format, retrieval of similar Mathematical Expressions (MEs) involves two steps. In the first step, distances between MEs are computed while the distances are sorted and top 'k' similar expressions are retrieved in the second step. To compute distances, standard string matching algorithms like Longest Common Subsequence (LCS), Levenshtein edit distance etc., have been used in the literature. In this paper, we have presented a novel approach of learning the distances using a deep learning model. We have proposed to use Siamese Network to learn distance between two MEs and we have chosen LCS based distance in our framework. We have trained and tested the network using 600 ME pairs and experimental results are reported on them. 

---
# Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA 

**Authors**: Prashanth Kumar Murali  

**Link**: [PDF](https://arxiv.org/pdf/2612.12552)  

**Abstract**: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within about 3 points of naive RAG where the source was present and closed-book where it was not. Verifying only answers that disagree with closed-book costs half as much as verifying everything, though still twice naive RAG. In the pre-registered test, all three primary hypotheses held after Holm correction, and two of them follow largely from the design. The pooled gain over naive RAG (0.635 vs. 0.538) reflects the experiment's mixture, in which two pools in three lack support, so we report it as a function of how often the source is present. In a post-hoc arm where the source abstract was edited to support another answer, answers followed the edit, and support verifiers accepted 70% (Sonnet) and 90% (gpt-4.1) of naive answers, about as often as with the unedited source, because they cannot tell that the passage itself is wrong. Answer movement can flag answers worth checking, but a separate support test must decide whether the passage backs the answer. 

---
# ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment 

**Authors**: Pengxinag Cai, Longhan Zhang, Zihao Ye, T. Y. Tsui, Shuzhou Sun, Zhehong Ai  

**Link**: [PDF](https://arxiv.org/pdf/2612.12286)  

**Abstract**: Reaction condition recommendation should construct compact, high-value variable subspaces from expanding candidate sets for more efficient experimental search. However, existing methods trained to recover historical conditions or rank predefined candidates struggle to generalize to unseen reagents under sparse comparative supervision, or to effectively model joint reaction-category-reagent dependencies. To address these limitations, we propose Chemical Variable-space Design (ChemVD), a hierarchical open-candidate retrieval framework for compact screening-space construction. ChemVD jointly conditions reagent retrieval on reactions and categories in a shared embedding space. Multi-positive contrastive learning learns from multiple annotated alternatives, while yield-aware supervision and chemical constraints guide rankings toward productive reaction conditions. On HTE-OOD, under a 20% screening budget, ChemVD achieves a mean achievable maximum yield of 68.78% through domain-specific representation learning with a frozen 8B-parameter backbone, closely competitive with the strongest LLM baseline (trailing by 3.38 percentage points) while outperforming the 1.6T-parameter LLM baseline by 20.44 percentage points. Beyond reaction conditions, ChemVD provides a framework for turning large candidate libraries into compact search subspaces across diverse hierarchical recommendation tasks. 

---
# Inferring GNSS Spoofing Parameters from Estimator Residual Sequences 

**Authors**: Frederick Owusu-Ambrose, Parham Kebria, Abdul-Rauf Nuhu, Ahmad Mohammadi, Yonas Ayalew, Benjamin Lartey, Abdollah Homaifar  

**Link**: [PDF](https://arxiv.org/pdf/2612.12256)  

**Abstract**: Estimator residuals are widely used for Global Navigation Satellite Systems spoofing detection and integrity monitoring in autonomous and connected vehicle localization, yet their capacity to support estimation of the parameters governing the underlying spoofing process remains unexplored. This paper formulates parameter recovery as an estimator-induced inverse problem using finite residual trajectories from nonlinear recursive estimators. Recoverability is examined through global trajectory distinguishability and Jacobian-based local identifiability and conditioning. Spoofing parameters are estimated through direct model-based inversion using covariance-weighted nonlinear least squares and supervised learning using conventional regression and temporal neural networks. Experiments on KITTI-derived spoofed trajectories using Unscented Kalman Filter residuals demonstrate recovery of step-bias and ramp-rate parameters. Temporal neural networks generally improve recovery over conventional regression, while incorporating residual statistics and estimator covariance information further improves most learning-based methods. Sensitivity experiments show that increasing measurement uncertainty degrades recovery, while shifts in the observation window relative to spoofing onset affect recovery depending on the spoofing profile and the portion of the residual trajectory retained. These findings establish estimator residuals as informative signals for spoofing-parameter inference beyond conventional anomaly detection. 

---
# Discourse Boundaries Shape Context Retrieval in Language Models 

**Authors**: Matthew DosSantos DiSorbo, Kieran Murphy, Harang Ju  

**Link**: [PDF](https://arxiv.org/pdf/2612.12193)  

**Abstract**: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Boundary influence decays over a short range of token positions, with distinct decay profiles across attention heads. In natural-language tasks, chat-template boundaries also shift the relative influence of evidence on model predictions. This includes increased effective weighting of post-boundary evidence, even when models natively overweight older information, sometimes by an order of magnitude. Together, these results identify boundary-sensitive attention as a mechanism that shapes access to context and show how discourse formatting can alter the information used by language models. 

---
# Permission-Aware Answer Caching for the Agentic Web 

**Authors**: Gaurang Kher  

**Link**: [PDF](https://arxiv.org/pdf/2612.11779)  

**Abstract**: Agentic Web systems answer questions by generating text from permissioned knowledge sources shared across organizational boundaries, where users see different content. Caching and reusing generated answers across users who ask similar questions cuts latency and model-invocation cost, but naive semantic caching is unsafe: because the cache keys on question similarity alone, an answer generated from documents one user can read may be served to another who cannot, silently leaking restricted content. This paper presents a permission-aware answer cache that makes cross-user reuse safe. Each entry records the provenance of its answer, and the cache re-checks the consuming user's live authorization against that provenance before serving; authorization failures fall through to fresh generation rather than leaking. A compact permission fingerprint shares the decision across entries with identical effective authorization and invalidates entries when access control changes. A correct gate serves zero unauthorized answers by construction; the research questions are what safety costs and where this guarantee holds. On a simulation with a correlated access-control model, a real collaboration-graph topology, and a real earned-hit query workload, the gate recovers the authorized cross-user hits that the naive safe fix (disabling reuse) discards, serving each user's exact entitlement. The paper characterizes the assumption the guarantee rests on, complete answer provenance, and measures where it breaks. To our knowledge, this is the first cache to re-verify per-user authorization against the provenance of a reused generated answer, where restricted content is already embedded in the served text. 

---
# Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval 

**Authors**: Surya Saka  

**Link**: [PDF](https://arxiv.org/pdf/2612.11751)  

**Abstract**: Legal retrieval systems rerank the candidates of a dense retriever with a cross-encoder, but they usually show the reranker only the opening of each document or a single matching passage. Legal documents are long, and the text that decides relevance, such as the court's reasoning on the point at issue or a clause deep inside a licence, often lies far from the opening. Current rerankers read up to 32K tokens per query-document pair, so the evidence they see can be selected instead of truncated. We propose long query-focused evidence: for every candidate, an excerpt of up to 16,000 characters that keeps the document's opening, the passages most similar to the query in their original order, and the operative part of judgments. With an off-the-shelf reranker and no training, it raises macro nDCG@10 on 21 legal retrieval datasets in four languages from 79.40 to 81.30 and on judgments of the European Court of Human Rights from 55.8 to 70.9. The gain carries over to a second reranker, and of the three parts of the excerpt the query-matched passages matter most. A query-adaptive fuser, a two-expert mixture of experts gated by query-performance signals and trained across datasets, raises the 21-dataset average to 81.60. Evaluated leave-one-dataset-out, the system scores 89.26 nDCG@10 on the ten original datasets of the Massive Legal Embedding Benchmark (MLEB) and 87.18 on all twelve, against 86.38 and 81.86 for the best published single embedding models. Frozen and run once on three new datasets, its linear and mixture-of-experts variants improve over reranking with short evidence (the opening and the best passage) by 2.42 and 2.57 points (Holm-corrected p=0.0002). The median query takes 0.30-0.49 s. 

---
# A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt 

**Authors**: David Hartmann, Hadi Asghari, Bettina Berendt, Arman Noroozian  

**Link**: [PDF](https://arxiv.org/pdf/2612.05667)  

**Abstract**: Generative AI chatbot services increasingly answer user prompts by retrieving and synthesising web content, intensifying tensions over the bots that scour the open web. In the absence of other low-barrier technical solutions, the Robots Exclusion Protocol (REP) remains the primary way for web publishers to grant or deny bots access to their content. This voluntary consent system is in crisis, yet prior evidence is largely observational, and to our knowledge no controlled audit of GenAI chatbot services' compliance exists. Moreover, providers now run separate pipelines for training data collection, search indexing, and prompt-time retrieval, so honouring a consent signal in one pipeline need not carry over to another. We ran a controlled honeypot audit of six chatbot services: we published 24 synthetic researcher profiles, each under one of four consent-signal settings, probed them daily through provider APIs for 120 days, and compared the responses with our server logs. Chatbot services do not all behave alike. Four of six providers largely honour consent signals present at publication, and when a restriction is lifted, several resume retrieval within days. One provider kept returning restricted content regardless. When consent is withdrawn, however, a case prior research has left unexplored, retrieval of already indexed content changes very little. Our server logs explain why: the agents that read the directive are often not the ones that fetch content to answer prompts. Consent can thus be given but not effectively withdrawn. We argue that this asymmetry matters for fairness and AI governance, as it places the burden of consent on content producers, who have the least technical leverage. We contribute a reusable honeypot method for auditing inference-time compliance. 

---
