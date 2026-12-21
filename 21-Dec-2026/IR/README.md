# Design Debt in Neural Retrieval: Encoders Should Read Like BM25 

**Authors**: Pierre Erbacher, Thibault Formal, Paulo Roberto Moura Junior, Cosimo Rulli, Sebastian Bruch  

**Link**: [PDF](https://arxiv.org/pdf/2612.31336)  

**Abstract**: Neural retrievers are typically fine-tuned from general-purpose encoders, thereby inheriting design choices that were not made with retrieval in mind-what we call design debt. Whereas text generation depends on fine-grained linguistic features, we hypothesize that retrieval relies mainly on coarse-grained matching between queries and documents, so that encoders trained on raw text spend capacity modeling linguistic variation that retrieval does not need. We test that hypothesis by bringing the text normalization of classical lexical retrievers-case folding, stemming, and stopword and punctuation removal-to the neural retrieval stack. In a controlled setting, we apply it across the entire modeling pipeline: tokenizer training, encoder pretraining at three parameter scales (17M, 68M, and 150M), and fine-tuning as dense, late-interaction, and sparse retrievers. Beyond the efficiency gains from shorter input sequences, normalization makes encoders more effective at retrieval, as they operate on units better suited to matching. We then scale up this approach with modern pretraining data and retrieval training recipes, and release two encoders, Racine-xs at 17M parameters and Racine at 150M parameters, which reach state-of-the-art or very competitive results at their respective scales for all three retrieval architectures. In particular, the Racine late-interaction retriever reaches 58.7 nDCG@10 on BEIR-15, 1.5 points above the comparable ModernBERT-based LateOn model. Our results suggest that what an encoder reads matters as much as how it is trained, and that foundation models for retrieval should not simply inherit the design choices of general-purpose models. 

---
# MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents 

**Authors**: Zhiyi Shi, Xi Zhu, Kwan Kin Chan, Weijing Cheng, Ze Chen, Colin Zhuge-Mao, Bingxuan Li, Yuyang Ye, Shichao Zhu, Jimeng Sun, Quanzheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.31020)  

**Abstract**: Recommendation agents can draw on user histories, item catalogs, and external tools to satisfy complex user requests. Their task is not merely to rank plausible items, but to construct recommendation sets that jointly satisfy constraints grounded in distributed evidence. End-to-end success alone cannot reveal whether an agent correctly grounded these constraints, constructed a compliant set, or recovered from an earlier error. We introduce MosaicRec, a benchmark that separates the post-retrieval recommendation pipeline into specification grounding and set construction, enabling separate evaluation of each stage and diagnosis of their interaction. It targets explicit requests that have a single executable reading, and it measures compliance with the request rather than preference alignment. MosaicRec contains held-out tasks from Goodreads and an independently constructed Amazon split, each paired with a solver-certified feasible specification. Its constraints include personalized predicates that require joining user histories with catalog metadata. The evaluation crosses predicted and gold specifications with language-model and exact constructors, checks specification safety through counterexample search, and compares model-generated recommendations with exact execution of the same cached specifications. This design reveals stage-specific weaknesses and cross-stage interaction. Under identical common gold specifications, Gemma 4 31B substantially outperforms a similar-sized Qwen3-32B model, revealing a gap in constrained set construction. Separately evaluating intermediate specifications and final recommendations shows that a model constructor that retains the original request and tools can return valid recommendations even when its written specification is unsafe; for GPT-5.6-sol, replacing this stage with exact execution of its predicted specifications reduces end-to-end success. 

---
# SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation 

**Authors**: Yuxiang Li, Yixin Song, Dazhong Shen, Chao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30909)  

**Abstract**: Large language models (LLMs) provide a promising foundation for jointly performing recommendation and generating personalized explanations. However, fluent explanations do not necessarily reflect the preference evidence most relevant to a specific user--item interaction. Existing methods often aggregate multiple preference cues or select them based primarily on semantic relevance, without explicitly assessing how individual cues support the corresponding recommendation. To address this limitation, we propose SPA, a Structured Preference Attribution framework for LLM-based explainable recommendation. SPA first generates structured preference factors that preserve fine-grained aspect, opinion, polarity, and contextual information. It then employs a lightweight factor-conditioned scorer and Shapley attribution to quantify the interaction-specific support of each factor for the current prediction. Finally, SPA incorporates selected factors, signed attribution signals, and scorer-derived interaction representations into an LLM through continuous and textual conditioning, enabling joint recommendation and decision-aligned explanation generation. Experiments on two review-based datasets demonstrate that SPA improves both recommendation performance and explanation quality. Further ablation studies and attribution analyses validate the effectiveness of its main components and show that the generated explanations better capture interaction-relevant fine-grained preferences. 

---
# LLM2VM: Constrained Distillation of LLM Recommenders into Value Models 

**Authors**: Luoshu Wang, Yukang Yang, Yihong Hu, Qicheng Huang, Jintao Liu, Liwei Wang, Zheng Wu, Yuting Zhang, Yang Song, Chuanqi Wei, Zellux Wang, Yaping Zhang, Penny Pan, Zhi Li, Zhihao Zheng, Olivia Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30726)  

**Abstract**: Industrial recommendation systems usually rely on a lightweight value model to combine dozens of predictions and signals into a single score that ranks candidates, so every trade-off between competing objectives is made there. This model is often a hand-tuned formula, manually re-calibrated whenever user behavior or upstream predictions drift. Large language models, which learn jointly from user, item, and context signals, produce the holistic ranking judgments that such tuning approximates, but their long chains of thought are too expensive to serve in an industrial ranker, which must respond within milliseconds at millions of queries per second.
We present LLM2VM, an end-to-end framework that trains a strong LLM recommender as a teacher and distills it into a lightweight online value model. The teacher is post-trained in two stages: supervised fine-tuning teaches it to rank each request's candidates listwise, and a second stage trains it on its own rollouts, either with our proposed RankDAgger method, so it also learns from states that oracle demonstrations never reach, or with reinforcement learning on user-feedback rewards. We further propose GuardedDistillation, a constraint-guided algorithm that fits a lightweight student to the teacher's per-request rankings while keeping guardrail metrics no worse than the baseline. The student serves in microseconds on CPU and recovers over 90% of the teacher's ranking gain.
In seven-day online A/B tests on three surfaces of a content platform serving billions of users, LLM2VM increases watch time by 0.96%, sharing by 1.42%, and platform sessions by 0.04% on short-video surface A; watch time by 0.93%, sharing by 3.17%, and platform sessions by 0.06% on short-video surface B; and platform sessions by 0.02%, sessions of a high-priority cohort by 0.19%, and watch time by 0.62% on feed surface C. Several launches now serve live traffic. 

---
# GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering 

**Authors**: Zhongzheng Wang, Zhewei Li, Yuanhe Tian, Quanming Yao, Shuxin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.30575)  

**Abstract**: Generative recommendation aims to create and recommend novel items beyond fixed catalogs, addressing users' evolving or unrepresented preferences that existing catalogs cannot adequately capture. It is important to generate content aligned with users' historical preferences while reliably extrapolating beyond observed history. We formulate this task as collaborative preference-field completion in continuous item space, with user-based and item-based collaborative filtering providing two completion mechanisms. We instantiate this formulation in GReCF, our proposed reference-free generative recommender in the image modality. GReCF represents users with adaptive multi-interest themes, anchors each generation to one theme, and injects user and theme conditions into a pretrained diffusion model through residual preference attention. Shared training transfers evidence across users, while masked-interest training learns relations among co-occurring themes to support extrapolation beyond observed history. To support generative recommendation research, we construct CIGR, a synthetic dataset with one million positive interactions. We also introduce an extrapolation-focused evaluation protocol specifically for the generative recommendation task. Across three datasets, GReCF achieves competitive ranking, strong personalization, favorable image quality, high coverage, and reliable CF extrapolation with few unsupported generations. We further investigate the cold-start generation capability of GReCF and show that it preserves initial interests while enabling CF extrapolation. 

---
# Degree-Corrected Motif Closure for Graph Contrastive Recommendation 

**Authors**: Muhammad Naeem, Jian Yu, Zardad Khan, Pola Wang, Zhizhong Liu, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30399)  

**Abstract**: Graph-based recommender systems achieve reasonable performance by modeling user-item interactions as a bipartite graph and propagating collaborative signals via higher-order neigh borhoods. However, there is remain the key issue of sparse interaction sensitivity and pop ularity bias in existing graph collaborative filtering and graph contrastive learning methods. More specifically, high-degree items generally participate in various ways and local subgraphs, making it hard to find whether an observed motif is really informative or only a consequence of node degree. Toaddress this key limitation, we proposed a Degree-Null Motif Surprisal Closure model for recommendation. This method evaluates motif closures against a degree-preserving null expectation and retains only those closures that are surprising beyond popularity effects. Furthermore, a sparse motif-enhanced graph view is formed from retained closures and inte grated with a LightGCN-style recommendation backbone. Furthermore, it is optimized with a ranking loss and graph contrastive regularization. The proposed method preserves useful higher-order motif signals while reducing noisy signals from popular items with the help of comparing each and every motif structure with a degree-preserving null model. 

---
# Multi-Relational Dependency Recovery via Dual-Level Graph Expansion for Federated Bundle Recommendation 

**Authors**: Wenchuan Yang, Bo Yan, Suoyi Tan, Xin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30311)  

**Abstract**: Bundle recommendation aims to suggest coherent sets of items as a whole. Most existing methods assume centralized access to user-bundle, user-item, and bundle-item relations. In federated settings, user interactions are distributed across clients, disrupting the propagation of information across these relations. Recovering the missing high-order dependencies can improve recommendation quality but risks exposing fine-grained user preferences. We propose FedBRIDGE, a privacy-aware Federated Bundle Recommendation framework with Integrated Dual-Level Graph Expansion. FedBRIDGE recovers missing dependencies without transmitting raw interactions or explicit user embeddings. At the collaborative level, each client aggregates the bundles and items a user has interacted with into preference proxies. FedBRIDGE uses fuzzy membership matching on these proxies to identify collaborative neighbors across clients. At the composition level, it identifies structurally related neighbors from bundle-item affiliations. Bundle-level contrastive alignment preserves semantic consistency during graph expansion. Experiments on three public datasets show that FedBRIDGE consistently outperforms the strongest federated recommendation baselines across all datasets and metrics, with relative improvements of up to 47.2%. 

---
# Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research 

**Authors**: Yi Wu, Klemen Kloboves, Ruixiao Sun, Daokun Jiang, Mengyu Fu, Yujie Zhou, Libo Wang, Yincheng Mao, Zhenrui Yue, Bhaswati Das Gupta, Sagar Savla, Xiaojie Dai, Liang Liu, Hong Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30146)  

**Abstract**: LLM agents can now implement new modeling ideas in hours, shifting the bottleneck in large-scale recommender systems from ideation to evaluation, where verifying a change in production still takes weeks to months. A common way to evaluate faster is to train on a random subsample of traffic, but random subsampling thins out the user-item interaction graph and degrades model quality. We instead propose the Regional Sandbox: train the unchanged production architecture on all data from one small, self-contained region, preserving dense local interactions at a fraction of the cost. Evaluated on the ranking model of a major short-form video platform, the Regional Sandbox matches production quality in a live regional experiment, whereas an equal-size random-subsample model significantly degrades satisfied user engagement. It trains an order of magnitude faster in streaming mode -- and nearly two orders of magnitude faster on a materialized snapshot -- while producing an offline signal with lower run-to-run noise and higher directional agreement with production than random subsampling. We further propose a multi-evaluator agent framework that coordinates sandbox and production evaluations through a shared journal, enabling engineers and LLM agents to find changes later adopted in production. 

---
# IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory 

**Authors**: Yilin Zhang, Chunyu Wei, Yueguo Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30095)  

**Abstract**: Long-term memory systems for conversational agents differ in how they organize memory but share one retrieval primitive: dense embeddings ranked by cosine similarity. We argue that this primitive, not the memory structure, is the bottleneck, because personal recall hinges on rare user-specific identifiers whose exact identity mean pooling averages away. We reframe recall as imprint-following, where each rare token is a trace pointing back to its source session, and instantiate it in IMPRINT, whose single Token Profile Table serves as an IDF-weighted inverted index and drives an online consolidation pool, with no retrieval training, no LLM calls at indexing, and no GPU at query time. We prove that rarity-weighted exact matching keeps a separation margin independent of the retrieval-unit length, whereas the dense margin decays as $L^{-1/2}$; the same result explains why session-level sparse retrieval was dismissed by prior work. On LoCoMo (27 sessions) and LongMemEval (500 sessions), IMPRINT beats the strongest prior memory system by up to +15.8 Recall@3 and +3.9 QA-F1, outperforms dense retrieval under an identical pipeline, and produces the best answers on LoCoMo. 

---
# Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos 

**Authors**: Xuhang Shi, Linyao Zheng, Zhifang Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29983)  

**Abstract**: Workplace agents serving multiple users at once must gather evidence from colleagues' private silos under scarce attention budgets. We argue that shared memory here is decided upstream, at acquisition time. Asking narrowly for one user discards records needed by peers. Asking broadly and forwarding raw replies leaks peer records. We propose Verified Joint Inquiry (VJI), which asks wide and delivers narrow. A joint LLM planner issues one shared query per turn for several users, pooling replies in Shared Receipt Memory (L1). A deterministic, fail-closed relational router derives each user's Task-Scoped Working Memory (L2), attaching an audited certificate of declared-demand equivalence with zero raw fallback. Across all 47 eligible development-disjoint PeopleJoin-QA organizations at one query per turn, VJI beats batch individual planning by +9.31 pp (p=0.0006). This gain replicates across runs, payload fees, and a second model family. It narrows when three queries fit per turn or budgets relax, and reverses on wide-table multi-query schemas. On identical shared receipts, verified routing cuts cataloged exposure by 75.7% over raw forwarding and nearly halves tasks with same-table peer-row exposure left by column projection. It raises adversarial safe-accuracy on cataloged (+8.85 pp) and open-semantic (+16.81 pp) audits, with zero false deliveries across 5,575 empirical and 25,007 admitted fuzzing certificates (62,500 pairs, 40.01% acceptance). Against narrower single-task acquisition, pooling more L1 cells trades higher residual open-semantic disclosure for accuracy. 

---
# TRIM: Training-Free Retrieval from Intermediate Model States 

**Authors**: Runpu Wang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.29933)  

**Abstract**: Intermediate layers of large language models (LLMs) often perform poorly in dense retrieval when read out as a single vector. It remains unclear whether these layers lack retrieval-relevant information or the native readout fails to capture it. We introduce training-free retrieval from intermediate model states (TRIM), a framework combining theoretical analysis and retrieval interventions to investigate this question without training or modifying the underlying model. We bypass single-vector pooling and perform token-level matching on shallow states. Even very shallow layers recover substantial retrieval performance despite near-zero performance with the native readout, indicating that retrieval-relevant evidence is already present but remains distributed across tokens. Re-aggregating token states using the model's own attention substantially improves single-vector retrieval at middle depths, suggesting that incomplete aggregation limits the native readout. The geometry of the resulting embedding space largely explains the remaining gap. Training-free geometric calibration recovers more retrieval quality at deeper layers. These results reveal a depth-dependent transition from distributed retrieval evidence to incomplete aggregation to geometric mismatch. We combine attention-based readout with geometric calibration in a training-free early-exit retrieval pipeline. Without updating the backbone or using relevance labels, the pipeline retains 91.6% of full-depth nDCG@10 across seven datasets. It reduces query encoding time by 26.8-30.5% in our timed setting. 

---
# Say What You Want, Skip What You Don't: Steering Generative Recommenders via Decoupled Reading and Descendant Look-Ahead 

**Authors**: Kairan Zhang, Haoran Wang, Xiongfeng Shan, Hanchong Chen, Xing Tang, Xiuqiang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.29876)  

**Abstract**: Generative recommenders decode items as semantic IDs (SIDs) from interaction history, yet users often express immediate preferences in natural language, including negations and mixed requests like "something lighthearted, no politics." Fine-tuning the recommender on such requests causes request misreading: in diagnostic probes, polarity accuracy on held-out negation idioms falls from 67.6% to 40.0%, and single-polarity controllers cannot express mixed constraints. We propose ReqSteer, which keeps the recommender frozen and delegates parsing to a Compositional Request Reader scoring attributes and constraint count via textual entailment. Because SIDs form a finite catalog trie, Cumulative Descendant Look-Ahead aggregates over real descendant items so compliant candidates survive early beam pruning, while Co-Visitation History Support addresses user-agnostic tie-breaking. Under cross-annotation and dual-threshold evaluation on MIND, Beauty, and ML-25M, ReqSteer attains the highest positive satisfaction among frozen-backbone controllers in all three domains, outperforms a backbone-retrained controller sharing the same Reader on every ML-25M request metric and every Beauty ranking metric, improves joint satisfaction across all six MIND dual-condition groups, and transfers across five backbones and two domains without retraining. 

---
# Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer 

**Authors**: Yuxi Huang, Silin Zhou, Chenhao Wang, Rui Zhang, Shen Gao, Shuo Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29601)  

**Abstract**: Generative recommendation (GR) has emerged as a promising paradigm for end-to-end item retrieval, directly generating semantic identifiers (SIDs) of target items from user interaction histories. Recent studies have highlighted the value of dense recommendation (DR) knowledge for improving performance in GR. However, existing approaches primarily exploit DR knowledge for SID learning or auxiliary dense retrieval, leaving its potential for training the generative model itself underexplored. We propose DEGET, a progressive Dense-to-Generative Transfer framework that integrates DR knowledge of dense matching into GR's native encoder-decoder architecture. DEGET first jointly optimizes the semantic projector and encoder through full-catalog dense matching, enabling them to capture user preference knowledge from DR. The learned projector is then used to quantize items into SIDs. With the entire encoder and dense item representations frozen, which preserve user preference knowledge learned from the full catalog, DEGET trains the decoder to express this dense knowledge through SID generation, thereby grounding the shared SID embeddings in DR knowledge. These SID embeddings are subsequently combined with the frozen item representations for SID-based history encoding, and joint encoder-decoder adaptation internalizes the transferred knowledge within GR. Extensive experiments on real-world datasets demonstrate substantial improvements over strong recommendation baselines. By preserving baseline SID tokenizers and applying DEGET's progressive transfer strategy, existing GR methods also achieve consistent performance gains. Our code is available at this https URL. 

---
# EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation 

**Authors**: Yuan Ren, Gang Zhou, Nan Yang, Feifei Li, Mingxue Liao, Pin Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.30707)  

**Abstract**: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct evidence for retrieval and generation, while evolution logs model the relationships between them as they evolve. It organizes query-specific views of original evidence together with logged evolution information, incorporating knowledge evolution into both retrieval and generation. Experiments on multiple dynamic RAG benchmarks show that EvoLog improves answer quality under outdated-evidence interference and source deletion and restoration, with an F1 gain of 22.43 points over Matched Vanilla on HoH. In addition, EvoLog supports efficient incremental updates by avoiding full index rebuilding. 

---
# What Survives the Proof? How Lean Proof Packaging Changes Premise Retrieval Scores 

**Authors**: Zehao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30549)  

**Abstract**: When a Lean proof uses one direction of an equivalence, a dependency extractor may credit the equivalence itself, both directions, or the lemmas behind the chosen direction. How much does that choice matter to a retrieval score? We replace projections with their original component proofs and submit each rewrite to Lean's kernel. In a fixed sample of 1,834 mathlib modules, 2,090 of 2,573 rewritten consumers gain direct theorem references, while 927 lose transitive theorem references beyond the disappearing bundles. Holding rankings fixed, mean Recall@5 falls from 22.64% to 15.06% for a statement-based BM25 retriever on 2,093 paired queries. A frozen ReProver reranker on a smaller sample scores 21.56% and 12.04% on the same two label conventions. Much of the asymmetry is visible before reranking. We then vary the argument and the final reduction in two separate developments. In a logged proof of Ramanujan's series, six of 25 stage labels change while all other reachable declarations remain fixed. These results motivate reporting sensitivity to accepted proofs alongside retrieval scores and recording search decisions at the time they occur. 

---
# Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation 

**Authors**: Ruitao Feng, Xudong Hong, Mayank Jobanputra, Mattes Warning, Vera Demberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.30538)  

**Abstract**: Data-to-text (D2T) generation describes the task of verbalizing data, often given as attribute-value pairs. While this task is relevant for many different data domains beyond the traditionally well-explored tasks of weather forecasting, restaurant recommendations, and sports reporting, a major challenge to the applicability of data-to-text generation methods is typically data sparsity. For many applications, there is extremely little training data in terms of attribute-value inputs and target language outputs available for training a model. Given the sparse data setting, recently developed prompting methods seem most suitable for addressing D2T tasks since they do not require substantial amounts of training data, unlike finetuning approaches. However, prompt-based approaches are also challenging, as a) the design and search of prompts are non-trivial; and b) hallucination problems may occur because of the strong inductive bias of these models. In this paper, we propose a retrieval-augmented modular prompt tuning () method, which constructs prompts that fit the input data closely, thereby bridging the domain gap between the large-scale language model and the structured input data. Experiments show that our method generates texts with few hallucinations and achieves state-of-the-art performance on a dataset for drone handover message generation. 

---
# KNIT: Recovering the Passage That Top-k Truncation Cuts 

**Authors**: Zongye Lyu, Yu Liu, Lizhen Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30020)  

**Abstract**: Retrieval-augmented generation (RAG) passes the top k passages of a retrieval pipeline to the LLM that answers. For a multi-hop question, the evidence is complete only when the top k holds every passage of the question's evidence chain. But top-k selection scores each passage on its own, by how well it matches the question. The passage that completes a chain is often linked to the others only through a bridge entity the question never names, so it ranks low and falls outside the top k. We introduce KNIT, a training-free layer that selects the top k as a set. KNIT keeps the pipeline's relevance scores and adds links between passages that share an entity, read from a graph built once per corpus. A graph stage selects 2k linked passages that together cover the question, and one LLM call keeps k of them. We apply one configuration, fixed on MuSiQue, to five published retrieval pipelines on five corpora. We measure chain completion: the share of questions whose top 5 holds the whole chain. KNIT raises it on all 25 pipeline-corpus pairs, significantly on 23. On the three Wikipedia corpora, the average gain is 10.6 to 13.7 points. KNIT improves even PropRAG, the strongest pipeline on Wikipedia, which already reads such a graph during retrieval. KNIT's gains carry over to question answering on Wikipedia: a 72B reader answers significantly more questions from KNIT's passages on 13 of the 15 Wikipedia pairs. On MuSiQue, our analysis shows that the graph stage's gain comes from the entity links rather than from diversity. 

---
# Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy 

**Authors**: Madhulatha Mandarapu, Sandeep Kunkunuru  

**Link**: [PDF](https://arxiv.org/pdf/2612.29724)  

**Abstract**: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two-way disambiguation $\mathcal{D}(\mathbf{z}, s_0)$ with reverse precedent chaining, and bounds false dispatch via locally-studentized conformal calibration. Proving a Linear-Readout Expressivity Dichotomy, we show how Cypher-AST decision models close overlapping-tool and asymmetric role gaps without token decoding. Across 24 languages, 589 Supreme Court judgments, 31 biomedical tools, and 821 live-database queries on 11 graphs (2.85M nodes, 5.80M edges), we achieve 96.43--100.0% 24-language dispatch in 1.489 ms, 100.0% BNS and precedent recall, 97.5% biomedical Mode 2 accuracy, and 67.76% live-DB accuracy in 23.29 ms (70.36% vs. 21.50% for 7.6B Cypher), sustaining 68.33% under 4-graph merging where fixed heads drop to 0.0%. 

---
