# Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation 

**Authors**: Fengshi Zhang, Cong Xu, Xiyan Ding, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41137)  

**Abstract**: Semantic IDs (SIDs) allow generative recommenders to share information across items. With only a few tokens per item, each token should capture information that the others miss. Residual quantization can assign multiple tokens to similar attributes, while separate codebooks at successive levels limit token reuse across positions. We propose LARS-NTB, a framework that separates token selection from token ordering. Our tokenizer, LARS, represents each item embedding as a sparse linear combination of vectors from a shared codebook. It jointly estimates their coefficients using the Lasso, which tends to select one of several highly correlated vectors. This can leave room for complementary attributes. Because all positions share one codebook, each token denotes the same vector wherever it appears. Reordering the selected vectors together with their coefficients preserves the reconstruction but changes which items share a prefix. We exploit this flexibility in Near-Tie Branch Balancing (NTB), which reorders tokens to reduce the concentration of frequent items under a few prefixes. Across three datasets, LARS-NTB improves NDCG@10 by 5.08% to 7.91% over the strongest external baselines in autoregressive recommendation and achieves the highest mean NDCG@10 on each dataset in parallel recommendation. On Beauty, later tokens capture additional attributes, and a category mapping learned at the first position transfers to later positions. 

---
# Clarification Timing under a Fixed Search Budget 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41080)  

**Abstract**: Top-leading solutions for deep search let an agent issue many searches on behalf of a user and return a grounded answer, and increasingly let it ask a clarifying question when a request admits several readings. The agent must then decide when to ask: before the first search, or after a round of exploration, on the presumption that what it finds will make the question better informed. Whether this presumption holds matters, because searches and user turns are both metered, and exploration draws on the same budget that later has to find the evidence for the reading the user holds. However, a search queries the corpus and not the user. When the agent and the user share a prior over readings, search results show which readings have retrievable evidence and say nothing about which one the user means. In end-to-end evaluations the moment of asking changes together with the model, the question and the number of searches, so its effect stays confounded. To solve this problem, we present Onset, a controlled protocol that moves one yes/no clarifying question along a fixed search budget and holds everything else constant, using real ambiguous questions, a static corpus of real web-search snippets, a preset oracle answerer and exact evaluation over the hidden intent. On 792 test questions with four searches, asking first raises success from 0.283 to 0.446, and asking after three searches gives up 0.016 of this gain, all of it through lost evidence. With a free question and a uniform prior the loss is no longer detectable at eight searches, and in an exploratory subgroup analysis it reverses for questions with four or more readings. The experiment involves no language model and no human, and characterizes the decision rather than any deployed agent. Our protocol also provides insights into budgeting user interaction in agentic search, and its code and results will be released. 

---
# SARAF: Review-guided Sequence Augmentation with Reasoning and AI Feedback 

**Authors**: Zixuan Li, Yunshan Ma, Lizi Liao, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.40880)  

**Abstract**: User behavior sequences, typically logged in chronological order, are fundamental to many e-commerce tasks such as sequential recommendation and purchase intention prediction. However, these sequences are often short, which poses challenges for sequence modeling methods that rely on longer input data to perform well. To address this, recent works have explored augmenting short sequences with pseudo interactions in reverse order. While these approaches show promise, they often overlook guidance from the final task signal, leaving the connection between augmented data and downstream performance ambiguous. In this paper, we propose SARAF: Sequence Augmentation with Reasoning and AI Feedback. SARAF is a novel and model-agnostic framework that leverages large language models (LLMs) to enhance short user sequences. It enriches the data by extracting user and item features from textual context and generates augmented sequences through reasoning. To ensure alignment with downstream tasks, SARAF introduces an AI-based labeler that ranks augmentation candidates for each raw sequence, creating a preference dataset. This dataset is then used to improve augmentation quality through Direct Preference Optimization (DPO). We validate SARAF on multiple public datasets through extensive experiments. Results demonstrate that SARAF effectively addresses the short sequence issue and significantly boosts the performance of state-of-the-art sequential recommendation models. It also consistently outperforms existing augmentation methods, highlighting its potential for data-centric improvements in sequence modeling. 

---
# The Scalpel Edit: Targeted Weight Editing for LLM Rankers in Tencent Yuanbao Search 

**Authors**: Ganglin Bao, Dezhi Ye, Jiahao Cao, Aiting Liu, Chao Deng, Jie Liu, Haijin Liang, Haibo Shi, Jin Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40698)  

**Abstract**: Tencent Yuanbao Search serves general queries alongside specialist requests in finance, medicine, and law. Adapting a shared search ranker to one vertical can hurt ranking quality on general queries. We introduce the Scalpel Edit, a post-training method that updates selected weights of an LLM ranker without changing how it scores documents at inference. We specify which score gaps to change and which to preserve. A regularized least-squares fit targets margins derived from satisfaction grades on vertical queries while penalizing changes to relative scores on separate reference queries. We evaluated the method on two checkpoints from Tencent Yuanbao Search. In Vertical 1, the edit changed 0.158\% of the values stored in a 1.32B-parameter ranker. Relative to the base, the positive-to-negative ratio (PNR) rose by 4.90\% on random target queries and fell by 0.36\% on random general queries. Estimated GPU-hours were 87.5\% lower than for one historical full fine-tuning run. In Vertical 2, we edited only the scoring head and screened candidates on four replay panels. After refitting, PNR rose by 1.62\% on the primary collection and by 0.19\% on random general queries. In a separate two-week online A/B test, expert-rated Good/Same/Bad (GSB) increased by 14.4\% and the bad-case rate fell by 18.2\% relative to the control. These findings highlight the potential of direct weight editing as an efficient alternative to full fine-tuning for vertical specialization in large-scale search systems. 

---
# Generalizable Generative Recommendation with Relationship-Aware Code Indices 

**Authors**: Jujia Zhao, Xinyu Lin, Suzan Verberne, Zhaochun Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.40566)  

**Abstract**: Generative recommendation casts item retrieval as sequence generation, often representing each item as a semantic identifier (SID) composed of discrete codes from learned codebooks. Within each codebook, proximity between code embeddings provides a basis for identifying related codes. However, standard supervision and decoding overlook these local relationships, limiting information sharing across related codes. In this paper, we propose GenGR, a framework that constructs relationship-aware code indices and incorporates their local neighborhoods into supervision and decoding for improved generalization. Specifically, geometry-guided reindexing constructs these indices by ordering codes within each codebook so that index differences serve as a local proxy for embedding proximity, enabling efficient neighborhood construction. Building on these indices, neighborhood supervision assigns distance-based target weights to related codes while retaining the exact code as the primary target. Adaptive neighborhood decoding uses the same indices to redistribute next-code probabilities before beam expansion, with stronger adjustments when predictions are uncertain. Experiments on three public benchmarks demonstrate improved ranking performance over the compared baselines. Further evaluation shows consistent gains over the evaluated generative baselines on unseen transitions between items observed during training. 

---
# Beezy: A Hybrid DNA Storage Architecture for Strand Order Recovery 

**Authors**: Guanjin Qu, Tao Han, Huaming Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40309)  

**Abstract**: DNA offers high information density and stability, but synthesis length limits require dividing files into short strands. Therefore, recovering block positions from unordered reads commonly requires indices whose length increases with storage scale, reducing space for data. Here we present Beezy, a hybrid DNA storage architecture that uses payload sequence features and short headers to recover strand order, while storing the complete position mapping digitally so that headers need not grow with storage scale. In simulations without error correction or sequence errors, Beezy correctly positions all remaining strands after 80\% strand loss. With error correction, it completely recovers an image file at $11\times$ depth under 10\% total insertion, deletion and substitution errors in simulations and at $7\times$ sequencing depth in vitro. Calculations show that, for a 48~nt strand budget, storing 1~PB requires 45.45\% fewer nucleotides than explicit indexing, excluding primers and error correction redundancy. 

---
# TENANT: Tenant-specific Evolution of Nomenclature for Accurate Network Triggering in Agentic Enterprise Search 

**Authors**: Subhadip Maji  

**Link**: [PDF](https://arxiv.org/pdf/2612.39876)  

**Abstract**: Enterprise search intent detection suffers from a "vernacular gap" where static admin-defined metadata fails to capture tenant-specific aliases, and privacy constraints prohibit manually tuned per-tenant models. We propose TENANT (Tenant-specific Evolution of Nomenclature for Accurate Network Triggering), a self-evolving metadata framework. TENANT utilizes diversity-preserving clustering for semantic bootstrapping and a dissatisfaction-driven (DSAT) feedback loop to learn organizational vernacular. The resulting metadata descriptors are ranked using a UCB1-based rule that shares click feedback across descriptors in each routed profile and enforces a 300-token budget per connector. Offline, TENANT improved macro-F1 by 21.54% relative to the production baseline. We ran two sequential four-week, user-randomized A/B tests across five tenants. In the second test, updating profiles rather than keeping the initial LLM extraction fixed increased click-through rate (CTR) by 23.8% and reduced DSAT by 34.4%. Compounding the two phases yields estimated changes of +58.7% in CTR and -50.5% in DSAT relative to production, rather than a direct comparison with the original baseline. 

---
# DevMem: An Efficient On-Device Personal Memory System for Smartphones 

**Authors**: Jiahe Dou, Bufang Yang, Liran Dong, Guoliang Xing, Zhenyu Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39862)  

**Abstract**: Smartphone use produces a large history of information across mobile applications. Much of this information remains useful long after the original interaction, even when users do not actively save it. Users may later need to revisit this information, or mobile agents can draw on past interactions to assist with future tasks. However, efficiently constructing and retrieving this growing history on resource-constrained smartphones remains challenging. Existing methods typically require precomputing and storing embeddings for all this information, incurring substantial costs on resource-constrained devices. In this paper, we present DevMem, the first on-device personal memory system that supports fast memory construction and accurate retrieval over the full history of mobile screen records without the high cost of pre-encoding every record. Our key insight is that screen records collected during the same user task often share similar content, allowing a few representative records to guide retrieval of others. Specifically, during offline memory construction, DevMem encodes only representative records and links them to related unencoded records, supporting selective semantic retrieval over the full history. We evaluate DevMem on both a large-scale public dataset and real-world smartphone histories with on-device experiments conducted on three commercial smartphones. Results show that DevMem improves the rate of retrieving all required evidence within the top 10 records by 8.0% and answer accuracy by 10.0% over the strongest baseline, while reducing the computational cost of memory construction by 89.6% and storage requirements by 71.0% compared with conventional full-encoding retrieval. 

---
# What Retrieval Measures and Reconstruction Needs: Shared Content and Retrieval-Selective Alignment in Neural Visual Decoding 

**Authors**: Wootaek Jeong, Sangmin Jo, Heung-Il Suk  

**Link**: [PDF](https://arxiv.org/pdf/2612.39839)  

**Abstract**: Brain-to-image studies report strong retrieval and reconstruction, yet retrieval is a relative decision whose meaning depends on the candidate pool. Holding THINGS-EEG queries fixed, we replace each natural candidate with another image of its concept, either synthetic or real. Retrieval collapses alike in both cases, so standard retrieval largely reflects instance-level matching rather than directly measuring semantic decoding. For several top targets, ours included, even the image representation alone barely matches a photograph to its synthetic counterpart, so their collapse reflects the target rather than EEG. This is partly a product of alignment: appearance-invariant content transfers poorly from EEG, and aligning our target to EEG more than halves this matching. We then compare EEG conditions that each fine-tune the same REPA-pretrained generator through one single-vector interface. Interventions that change retrieval leave reconstruction statistically unchanged, and training the EEG encoder for reconstruction does not help. Analyses across and within conditions suggest that decodable content is shared by both tasks, whereas EEG--image alignment serves retrieval alone and reconstruction tracks content that nonlinear readouts recover better; removing the condition embedder's nonlinearity degrades generation. Our framework, which aligns EEG to a fused multi-encoder image target, attains 95.8\% (THINGS-EEG) and 59.7\% (THINGS-MEG) intra-subject 200-way Top-1 retrieval and the best reconstruction among compared conditions under the shared interface. 

---
# RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation 

**Authors**: Jiajun Chen, Congcong Li, Liang Wu, Yiman Hu, Jian Xu, Bo Zheng, Yangyang Wu, Xiaoye Miao  

**Link**: [PDF](https://arxiv.org/pdf/2612.39830)  

**Abstract**: E-commerce advertising videos are organized around a selling intent rather than an event narrative, and their retrieval calls for cross-modal judgments at multiple granularities. This poses two challenges for multimodal representation learning. The first is a domain gap: the domain semantics and task forms of e-commerce ad retrieval extend beyond the coverage of general-purpose video representations. The second is a mismatch between hierarchical ad understanding and flat representation: understanding progresses from product evidence through content structure and commercial claim to an overall message, whereas existing embedders, including reasoning-augmented ones, supervise only the final global vector. To address both, we construct EAV-Bench, a domain-specific retrieval benchmark spanning four capability axes, nine sub-tasks and eleven dimensions, and propose RSE (Reasoning-Snapshot Multi-Embedding). RSE reads snapshot embeddings at the boundaries of a structured reasoning chain, gives each direct retrieval supervision, and lets an instruction-only router merge them into a single retrieval vector. Supervised routed snapshot training is followed by reward-driven retrieval-reward alignment, which aligns generation with the representation objective. On EAV-Bench, RSE achieves the best overall performance among the evaluated systems, exceeding Qwen3-VL-Embedding-8B in mean R@1 by $45.6\%$ in relative terms. In an industrial short-video advertising system, it raises search-tag HitRate@5 by $4.6\%$, while online test records $14.3\%$ more clicks on newly added tags. Code and data will be released upon publication. 

---
# Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search 

**Authors**: Siddharth Vohra, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40519)  

**Abstract**: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.250), so this is a shift in degree rather than a reversal of verdicts. The trajectories mirror it: skeptic framing more than doubles deny-seeking queries (net -9.9 points against +0.5 for believer framing). Crossing the retrieved evidence between framings splits the gap into how the agent reads what comes back (0.23, CI 0.12 to 0.34) and which evidence comes back at all (0.08, CI 0.00 to 0.16), two channels that add to the end-to-end gap by construction and put about three quarters of it on reading, though the evidence interval reaches zero. Labeling retrieved results against the claim finds no evidence that stated doubt returns a more hostile pool (1.7 points, CI -1.5 to 5.5). An indicative post-hoc follow-up on the 32 claims it reached adds a both-sides instruction to the skeptic condition, where the bias lives, and shifts conclusions by 0.16 (CI 0.04 to 0.30). We release FramedFacts-48: claims, prompts, and analyzed runs. 

---
# Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale 

**Authors**: Anantharaman Janakiraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40372)  

**Abstract**: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9% of 99 real user questions, and 99.2% of 3,595 numeric claims in generated answers were traceable to engine-computed statistics, against 40.7% when the same claims were checked against the prompts of other queries. Median server response time was 56 seconds. The accuracy of the offline extractions and the end-to-end usefulness of answers are not evaluated here; we state what those evaluations require. 

---
# GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine 

**Authors**: Yeongji Noh, Mintae Kim, Youngsub Han, Byoung-Ki Jeon, Sangyeob Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40121)  

**Abstract**: Production RAG teams that already operate a text-search engine are reluctant to add a graph database just to get GraphRAG-style gains. We ask whether LLM-extracted (S,R,O) triplets can instead be stored as a second index in the same standard text-search engine and retrieved by the same hybrid pipeline (BM25 + dense + reranker) used for text, with no graph store or traversal algorithm. In an offline feasibility study on a fixed snapshot of a real 26K-document Korean customer-support corpus (not deployed to live traffic), the deciding variable is the delivery form: inlining the identical verbalized triplets into document bodies lowers retrieval below the text-only baseline, while indexing them separately raises recall@10 by +9.1pp on a 762-query gold set. Under the token-matched control the second index gains on four of five corpora and loses on ESCI (-0.69pp); we do not yet know what determines the size of the gain. On the industrial corpus, answer accuracy rises +4.6pp on average over four GPT-5.1 runs (+2.4 to +7.1pp, every run positive), at +0.3-0.9% retrieval latency; six open-weights runs average +3.9pp (sign test p=0.13), so the direction is consistent but the size is uncertain. On MultiHop-RAG, against HippoRAG2 with the same answer LLM and the same reranker, the dual index leads end-to-end by +1.82pp and +4.83pp with two answer LLMs; on HotpotQA there is no end-to-end gain, as retrieval is already near-saturated. 

---
# Exploring the Patent Landscape of Data Center Power Technologies Using LLMs 

**Authors**: Jaiwin Mehta, Prasad Enjeti  

**Link**: [PDF](https://arxiv.org/pdf/2612.40118)  

**Abstract**: In this article, we look at why searching US patent databases is a daunting task for a university researcher, industry engineer, expert witness, investor or patent attorney, and how an AI tool can make it simple. Furthermore, in emerging areas such as data center power requirements/architectures, conference and journal publications seem to be a lagging indicator. The real frontier is in Patent filings by large scale data center developers. There seems to be real speed mismatch, the AI data center buildout is moving faster than any published review cycle. By the time a paper clears months of peer review, the architecture it describes is already two generations old and patents file in weeks. Furthermore, a single patent family can cover several topologies / control strategies, and packaging approaches in multiple independent claims. A paper usually gets one contribution, and this does not seem to work in academia in favor. It is therefore imperative that an easy-to-use patent search tool can be a real asset to many researchers and industry engineers alike. Our LLM-assisted Patent Search Pipeline (PSP) meets this need. It connects live to the USPTO, finds the right CPC code from plain words, downloads an entire technology area and answers any question about it in plain English, citing every patent it uses. It also separates independent from dependent claims and maps the companies and inventors behind them, so engineers without legal training can read the patent frontier as it forms. 

---
# Grounded Entity-Attribute-Value Extraction from Operational Documents 

**Authors**: Yasmin Salehi, Neda Kordjazi, Mariam Dundua, Vishaal Kapoor, Evren Yortucboylu, Sarthak Ahuja, Rebecca Steinert  

**Link**: [PDF](https://arxiv.org/pdf/2612.39997)  

**Abstract**: Extracting reusable entity-attribute-value (EAV) records from operational documents requires locating the relevant text, associating the fields correctly, and avoiding extraction from passages that make no claim. We evaluate an encoder-based pipeline with a fine-tuned span highlighter, four grouping methods, and an optional classifier for rejecting nonclaim passages, on human-annotated technical documentation for a commercial cloud computing service. Across five paired seeds, the precision-constrained configuration with the highest validation F1 reaches $71.02 \pm 3.93$% precision, $58.68 \pm 1.83$% recall, and $64.19 \pm 1.46$ exact-EAV F1 on a test set containing claims and nonclaims. A policy-guided zero-shot LLM baseline reaches 57.14 exact-EAV F1 on the same test set. Rejecting passages classified as nonclaims increases mean test precision at the cost of recall. Diagnostic experiments that supply gold entity, attribute, and value spans improve mean F1 for three grouping methods but lower it for the fourth when model weights and decision rules remain fixed. 

---
