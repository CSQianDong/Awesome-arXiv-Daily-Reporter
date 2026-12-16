# Query Likelihood, Three Decades Later 

**Authors**: Nour Jedidi, Sahel Sharifymoghaddam, Lingwei Gu, Jimmy Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.25077)  

**Abstract**: Nearly three decades ago, Ponte and Croft proposed a language modeling approach to information retrieval where relevance was reinterpreted in terms of query generation probabilities. At the core of their approach was the estimation of query likelihood: the probability $\Pr(Q \mid D)$ that a language model (LM) estimated from a document $D$ would "generate" the observed query $Q$. While language models have advanced considerably since Ponte and Croft's work, the field has largely moved away from this approach. In this paper, we revisit query likelihood, asking a simple question: How effective is query likelihood when estimated with modern transformer LMs? To stay true to the unsupervised nature of Ponte and Croft's original approach, we use a "pure" LM that has undergone only next-token pre-training on unstructured text. To this end, we introduce transformer Query Likelihood (tQL), which estimates query likelihood directly using a decoder-only transformer LM pre-trained entirely from scratch. We apply tQL as a component within relevance-based LMs (i.e., RM1 and RM3) and as a standalone query likelihood reranker, two "classic" language modeling approaches in information retrieval where estimating $\Pr(Q \mid D)$ plays a central role. Using a "pure" transformer LM with just 0.6B parameters, we show that tQL can (1) substantially improve the estimation of relevance-based LMs and (2) serve as an effective unsupervised pointwise reranker. Taken together, our findings demonstrate that advances in language modeling have indeed led to substantial improvements in query likelihood estimation. 

---
# Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, Mitigations, and Challenges 

**Authors**: Peichun Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.24877)  

**Abstract**: Retrievers decide which documents reach a user or a language model in search and retrieval-augmented generation (RAG). A growing body of work shows that retrievers also score documents by how they are written or presented, a tendency we call form bias. They may favor model-generated text over human text, short passages over long ones, evidence placed early in a document, literal term overlap, and particular surface formats. These preferences propagate downstream: they shape which sources a generator reads and cites, how much human-written content remains visible as generated pages enter the corpus, and what an evaluation concludes about a system. Although the empirical evidence is extensive, it remains scattered across studies that test isolated signals on different corpora and metrics, while rewriting a page with a language model simultaneously alters its provenance, length, style, and fluency. This survey organizes the literature by the manipulated signal, the pipeline stage that responds to it, and the outcome used to establish bias. We review evidence for each preference across model families, compare competing causal accounts, show that exposure, ranking quality, citations, and answer accuracy can diverge, and organize mitigations by their point of intervention. We conclude with open problems that existing work has not resolved, including retrievers retrained on polluted corpora, multi-step retrieval agents, adaptive content producers, and what a fair retriever should normatively prefer. A continuously maintained paper list is available at this https URL. 

---
# A Framework for Skill Gap Detection and Training Recommendation Using Large Language Models and Reasoning 

**Authors**: Cedric Pruski, Celia Da Costa Pereira, Marcos Da Silveira, Gabriele Marconi, Marie Gallais, Andrea G. B. Tettamanzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.24647)  

**Abstract**: In a labor market shaped by automation and digital transformation, lifelong learning is essential for employability and workforce resilience. However, two major challenges limit effective upskilling and reskilling: identifying the competencies required for evolving occupations and selecting training opportunities aligned with individual learning needs. Job advertisements, resumes, and course descriptions often contain implicit, ambiguous, or inconsistent references to skills, making competency matching difficult at scale. To address this problem, we propose a hybrid artificial intelligence framework for personalized learning recommendation in workforce development applications. The proposed method combines generative artificial intelligence with symbolic reasoning in two stages. First, large language models enrich job and training documents with concepts from the European Skills, Competences, Qualifications and Occupations classification. To improve semantic consistency and interoperability, we introduce a graph-based disambiguation method that aligns generated annotations with standardized taxonomy concepts. Second, we develop a logic-based recommendation engine that identifies pedagogically relevant training opportunities according to learners existing competencies and targeted career paths. The framework follows the search-as-learning paradigm and integrates labor-market relevance criteria into the recommendation process. The approach is evaluated on real-world datasets using a manually annotated corpus and expert assessment from human resource specialists. Results demonstrate that the proposed hybrid artificial intelligence approach improves the accuracy and relevance of competency extraction and training recommendation, supporting scalable lifelong learning and intelligent workforce transition management. 

---
# Composed Image Retrieval for Cultural Heritage Collections through Query Reformulation with Generative Multimodal Large Language Models 

**Authors**: Fan Xu, Yahanaa Mathansingh, Luis A. Leiva  

**Link**: [PDF](https://arxiv.org/pdf/2612.24609)  

**Abstract**: Composed Image Retrieval (CIR) aims to retrieve target images from an image gallery by combining a reference image with a textual modifier describing desired semantic changes. While recent CIR approaches operate primarily in a shared multimodal embedding space to perform CIR tasks, this paper empirically investigates a generative single-modality formulation for cultural heritage collections. Using a CIR benchmark designed for Galleries, Libraries, Archives, and Museums (GLAM) collections, we evaluate the effectiveness of our pipeline that converts reference images and textual modifiers into unified natural language descriptions via generative Multimodal Large Language Models (MLLMs). The generated descriptions are subsequently encoded by state-of-the-art retrieval models, such as OpenCLIP, to perform image retrieval against images in the collection. In addition, we examine the role of structured collection metadata in improving retrieval performance. In particular, we incorporate auxiliary metadata fields, including hierarchical annotations of materials and object types, as complementary information to the MLLM generation process. Experimental results demonstrate that incorporating these metadata improves retrieval performance comparing with those of not using metadata and that translating the metadata into English also increases performance in general. Our findings highlight the importance of metadata and hierarchical abstraction for multimodal retrieval in digital heritage collections and demonstrate the potential of generative CIR pipelines to support more feature-rich, researcher-directed exploration of GLAM collections. To facilitate reproducibility and future research, we release our code at this https URL. 

---
# Searching Places in Historical Photo Archives by Fusing Complementary Visual Features 

**Authors**: Ratan Sebastian, Eric Müller-Budack, Anett Hoppe, Ralph Ewerth  

**Link**: [PDF](https://arxiv.org/pdf/2612.23898)  

**Abstract**: Finding other photographs of the same building or place in a historical archives supports metadata enrichment and search. This is usually treated as instance-level image retrieval and solved with a single model which generates an image embedding trained to match the same place across viewpoints. However, it remains unclear how well such approaches perform on historical photo collections. We hypothesise that deep neural networks trained on related tasks have learned complementary features for this retrieval task. In this paper, we therefore investigate models for visual place recognition, geolocation and general image representation and propose two methods of fusing these models to combine their strengths: reciprocal rank fusion and distillation. We also suggest a fine-tuning approach that uses synthetically aged images for domain adaptation. The experimental results show that instance-retrieval models indeed perform significantly worse on four historical photo archives (mean average precision, mAP, below 0.70) compared to contemporary image retrieval benchmarks (mAP 0.85 to 0.92 on rOxford5k and rParis6k). The combination of complementary models using reciprocal rank fusion performs best and improves over the strongest single model on all four benchmarks by 1.6 to 2.7 mAP points, significantly on two of them. These results give first insights into the complementary strengths of different model types for instance-level place retrieval in historical photo archives. 

---
# Are LLM Rankers Worth It? Compact Fine-Tuned Rankers on Two Financial Retrieval Tasks 

**Authors**: Yuzhen Hu, Duy Tuong Phuoc Pham, Kikwang Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.23681)  

**Abstract**: Large language models (LLMs) offer flexible relevance ranking but impose substantial inference costs. Is this cost justified, or can supervised learning offer a more economical alternative? We study two financial retrieval settings. On FiQA, an open-corpus benchmark, fine-tuning a compact MiniLM reranker yields limited gains over its pretrained starting point (at most 0.351 versus 0.347 nDCG@10), consistent with limits on both evidence accessibility and supervision: a quarter of test queries have no labeled relevant passage among their BM25 top-100 candidates, and 98.7% of those candidates are unlabeled. PRISM, a published LLM pipeline, derives most of its FiQA gain from a stronger retriever (OpenAI text embeddings) rather than GPT-5 reranking. On FinAgentBench, where the search is confined to a single filing and experts label every passage, our three-model MiniLM pipeline placed second among 50 teams (0.723 nDCG@5), above PRISM (0.712), with deterministic rankings and without its $0.146 per-query API cost. These findings suggest that the value of LLM-based ranking depends on evidence accessibility and supervision quality: when reliable labels are obtainable, learning relevance offline can offer a competitive alternative to costly query-time reasoning. Code for our FinAgentBench pipeline is available at this https URL 

---
# Count Bytes, Not Vectors: At Equal Storage, Many Low-Bit Vectors Beat Few Full-Precision Ones 

**Authors**: Umut Halil, Max Riffi-Aslett  

**Link**: [PDF](https://arxiv.org/pdf/2612.23342)  

**Abstract**: Late-interaction retrievers such as ColPali store about a thousand vectors per page, totalling 258 KB in bf16. A page's size in bits is its number of vectors x dimensions per vector x bits per dimension, so a compressor can reduce any of the three. With the dimensions fixed by the retriever, most compressors either keep fewer vectors or store every vector in fewer bits, and are evaluated on that axis alone. We compare compressors at equal bytes per page, from 256 B to 16 KB. When k-means merges each page's vectors into centroids, storing more centroids at 1-2 bits per dimension beats storing fewer centroids in bf16 at every budget up to 4 KB. On ViDoRe v1 at 1 KB, 64 centroids at 1 bit score 12.6 nDCG@5 points above 4 centroids in bf16. The effect holds for a second retriever and on ViDoRe v2 and v3. No compressor we test, whether it prunes, merges or quantises, significantly beats k-means with 1-bit centroids at any budget. 

---
# Scraping with Jev: hybrid web extraction with structured decisions 

**Authors**: Harshee Jignesh Shah, Vaibhav Mishra, Jiya Jignesh Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.23053)  

**Abstract**: A growing fraction of production data pipelines, retrieval systems, and language-model agents depend on structured information extracted from the public web. The dominant implementation calls a large language model (LLM) once per page to produce typed records. This substitutes inference workload for parsing workload: cost scales with traffic, outputs vary across runs, and the model occasionally emits values absent from the source page. We revisit classical supervised wrapper induction and pair it with a structured decision model (Jev) whose typed quality flag is used not just as a signal but as a dispatcher: pages Jev marks "healthy" are returned by the deterministic extractor; the rest are re-extracted with an LLM. On 8,000 held-out pages across all eight SWDE verticals, the dispatched hybrid achieves mean per-page F1 of 0.709, versus 0.591 for the deterministic extractor alone and 0.556 for zero-shot gpt-4o-mini alone through the same API gateway. A hierarchical bootstrap over sites and pages gives 95% CIs on the F1 difference of [+0.054, +0.191] against the deterministic baseline and [+0.106, +0.205] against the LLM baseline; both are strictly positive. Dispatch achieves this at $0.88 per 1,000 pages, roughly 2.3x cheaper than always calling the LLM. The ordering of per-page F1 by Jev's flag is monotonic in every vertical. We release the code and a Model Context Protocol tool. 

---
# W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting 

**Authors**: Jining Luan, Hongji Li, Boyi Zhang, Zihao Rao, Xinyu Fang, Hao Zeng, Ersheng Ni, Hanwen Du, Yongxin Ni, Youhua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23017)  

**Abstract**: Recommender systems have become an integral part of modern news platforms and have traditionally been optimized for engagement metrics such as click-through rate (e.g., Microsoft News and Toutiao). As news recommendation extends to specialized domains such as Web3, where information is highly time-sensitive and decision-oriented, ranking quality alone provides an incomplete view of recommendation value, motivating complementary evaluation of downstream economic utility. To address this gap, we introduce W3{\alpha}, a News-to-Alpha benchmark built from an industrial Web3 information platform. It spans four years of manually curated news and diverse user interactions, with millisecond-resolution timestamps aligned with market data. Beyond standard recommendation benchmarking, W3{\alpha} provides a quantitative trading evaluation protocol that converts recommended news into structured sentiment context and measures downstream utility under unified execution constraints and market frictions. We evaluate W3{\alpha} with diverse recommendation models and controlled backtests, covering both ranking quality and downstream trading utility. Results show that backtesting complements ranking metrics by revealing return and risk patterns across market conditions and sentiment consistency. 

---
# What If Recommender Systems Were Circuits? 

**Authors**: Matteo Attimonelli, Claudio Pomo, Tommaso Di Noia, Dietmar Jannach, Antonio Vergari, Pasquale Minervini  

**Link**: [PDF](https://arxiv.org/pdf/2612.22996)  

**Abstract**: Recommender system research largely focused on learning richer user and item representations and designing novel objective functions, while many approaches still model user-item interactions as a simple factorization realized via a dot product. We revisit this factorised component from a probabilistic perspective, asking whether it can support tractable probabilistic inference and learning, without redesigning the underlying recommender architecture. To this end, we introduce CiRe, a plug-in interaction head that replaces the usual dot product with a nonnegative squared circuit, thus delivering a tractable generative model that can be trained with maximum likelihood, avoiding the use of negative sampling and supporting probabilistic queries over user--item interactions. We show that across nine recommender architectures and five datasets, CiRe frequently matches or improves top-$k$ ranking performance with the strongest results combining circuit parametrisation and likelihood training. For simple encoders, removing negative sampling can also reduce training time, whereas richer architectures exhibit different computational trade-offs, which we analyse. 

---
# RoSC: Robust Semantic Communication for Cross-Modal Retrieval 

**Authors**: Yiming Du, Jian Li, Ziyu Wang, Mustafa Ibrahim, Rui Ning, Daniel Takabi, Shuai Hao, Lusi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22995)  

**Abstract**: Cross-modal retrieval over distorted wireless channels remains a key challenge in semantic communication (SemCom) systems. Although models such as CLIP achieve strong retrieval performance under clean conditions, their performance degrades substantially when channel noise disrupts cross-modal similarity relationships, particularly in low-SNR regimes. To address this issue, we propose Robust Semantic Communication (RoSC), a framework that improves the noise resilience of cross-modal retrieval without modifying pretrained encoders. Specifically, RoSC employs a lightweight shared residual adapter to refine semantic features before transmission, improving their adaptability to channel distortion while preserving cross-modal alignment. We further introduce a batch-level SNR-aware noise injection strategy during training, enabling the model to generalize across a wide range of SNR conditions without SNR-specific fine-tuning. RoSC is backbone-agnostic and can be readily integrated with different CLIP variants while keeping their pretrained encoders frozen. Extensive experiments show that RoSC learns robust and discriminative representations, consistently improving both image-to-text (I2T) and text-to-image (T2I) retrieval performance across diverse SNR conditions. 

---
# Cascade-Balanced Optimization: Learning to Interact with Rules for E-commerce Relevance Modeling 

**Authors**: Xizi Luo, Xiangjiang Tang, Yifan Ma, Li Huang, Weida Zhu, Renqian Zhang, Zian Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.22992)  

**Abstract**: E-commerce search relevance often depends on fine-grained domain rules, yet existing large language model approaches typically determine rule use through prompting, external retrieval, or reward design. We introduce a learned rule interaction mechanism in which the model selects applicable rules for each query-item pair from a compact index, and the environment returns their full texts for subsequent reasoning and staged decisions. The resulting structured trajectories vary substantially in both component length and decision depth, causing standard token-level objectives to implicitly couple optimization weight with token count and trajectory depth. To address this issue, we propose Cascade-Balanced Optimization (CBO), which hierarchically normalizes objectives across semantic units and active decision stages. We instantiate CBO for both supervised fine-tuning and group relative policy optimization. On an industrial benchmark containing 60K query-item pairs, our method achieves 85.83% accuracy and 83.77% Macro-F1, outperforming the strongest structured reinforcement learning baseline by 1.24 and 1.53 points, respectively. Ablations support the contributions of learned rule interaction, cascade-balanced aggregation, and dynamic sampling. 

---
# Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory 

**Authors**: Andrew Ryan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25039)  

**Abstract**: A memory plugin inside another agent's harness does not own the transcript: the host replays, retries, merges and restarts it. How can such a plugin show that it loses no message and stores no silent copy? Our answer: against a definition of one message occurrence and an audit of its store against the host's transcript. We give both for LCM-X, our Lossless Context Management (LCM) plugin for Hermes Agent, through v0.30.4. We state the retention half of losslessness as an occurrence contract: each occurrence in the host's transcript is stored, a replay creates none, and doubt favours a marked copy; some cases stay open. Against a stub host, its cases reproduced one known shipped loss: a changed reply without timestamp or message id was not stored. In twelve chats on a real gateway, every final-transcript row had a stored match, but retries, undos and outside deliveries often left visible second copies. A storage audit of v0.30.4 and v0.30.3 printed FAIL on 3 and 2 pairs of rows; a later hand check explained all five, and a log check found a distinct stored match for each of the 932 prompts sent per version in 938 calls. LCM-X's leaderboard rows cannot stand in for that audit: these v0.28.0-era rows ran no compaction and no host ingest path, and test full-text plus vector retrieval over raw messages and a 1,200-character prefix of each session, not LCM. Among reproduced scores, they placed second of 13 on LongMemEval (used in development), led OmniMemEval BEAM by 1.08 and 3.57 points whose uncertainty these data cannot estimate, and placed fifth to eighth on three others; with platform-side answering and scoring and a disclosed local embedder, they placed fourth of 20 and 65th of 89 on two AML Cycle 2 boards. Such scores need care: a text matcher found none of one PersonaMem-v2 category's 509 dev gold turns in the delivered context, and only one is verbatim in the ingested 32k histories. 

---
# CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search 

**Authors**: Kejing Lu, Zhenpeng Pan, Yoshiharu Ishikawa, Chuan Xiao, Ye Yuan, Jianbin Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.24657)  

**Abstract**: SSD-based graph search uses compact in-memory codes to select vector records for retrieval, but longer codes improve routing at the cost of collection-wide memory. We present CoSearch, which combines estimates from point codes in memory and edge codes stored with parent SSD records. CoSearch builds on CoEst, a unified unbiased inner-product estimator with variance and probability bounds that guide codebook design and fusion. As edge information arrives from multiple parents, CoSearch incrementally refines candidate priorities before issuing SSD reads. Independently adjustable point and edge budgets let SSD information compensate for short or absent point codes. With no point codes, CoSearch achieves about twice the geometric-mean QPS of PipeANN at 95% recall for top-100 search while using 60-88% less peak search memory. At matched standard point-code budgets, it performs 15-74% fewer random I/Os than PipeANN. 

---
# SciHelix: Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents 

**Authors**: Chang Zong, Yizhuang Dai, Lei Zhang, Jian Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24405)  

**Abstract**: Scientific agents may retrieve the right formula yet overlook a tool that supplies a missing input, especially when the tool comes from another field and uses different terminology. We introduce SciHelix, a role-aware routing plug-in that searches across sources, domains, and knowledge types for resources whose outputs can supply inputs missing from an existing selector's plan. From paired solver trials, SciHelix learns to combine these input-output matches with semantic relevance to decide whether the plan suffices and, if needed, which resource to add. In 21,840 paired runs with a Qwen3.5-9B agent, SciHelix raises accuracy by 0.88 to 3.63 percentage points across five benchmarks, with heterogeneous evidence involved in 391 of 511 successful corrections. The agent retains at least 96.3% of initially correct answers on each benchmark, and 59.3% of runs use no extra tokens despite a 46.4\% increase in total token use. SciHelix thus helps agents build on existing selectors by adding heterogeneous knowledge where it is needed, with gains that vary across benchmarks. Code is available at this https URL. 

---
# AISS: An Ontology for Aircraft Turnaround Operations and Event Confirmation 

**Authors**: Aiman Al Masoud, Marco Arazzi, Davide Gabrielli, Antonino Nocera, Matteo Zucchetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.24231)  

**Abstract**: During aircraft turnaround, airport partners need to know which operations can proceed, which resources they require, and what evidence confirms that their prerequisites have been met. We present the Airport Information Semantic Scheme (AISS), an OWL ontology that represents ground operations, their dependencies and resource requirements, and the sources that report events. Five competency queries returned the expected answers for a synthetic turnaround scenario. A separate comparison across ten synthetic cases showed how source qualification and sensor independence affected readiness decisions. Accepting a report from a qualified operator or corroboration from two independent sensors yielded one false readiness decision, compared with five when any positive report was accepted. A resource allocation simulation illustrates how two planners can use the same event and resource descriptions. The evaluation establishes these capabilities for the modelled scenarios. Future work will investigate whether AISS can improve information retrieval and support access control in a shared airport information system. 

---
# How Feedback Granularity Shapes Sample Thresholds for Average Precision 

**Authors**: Binhan Luo, Wenhua Nie, Ching-Wen Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.24073)  

**Abstract**: Two logging policies can retain the same number of positive labels on average yet require different sample sizes for the same gain in average precision (AP). We study one ranking of $n$ items learned from $\lfloor cn\rfloor$ independent records. Each record reveals a uniform subset of its $p$ positives, with size $R\ge2$ drawn independently. For fixed $p,c$ and equal item marginals, the minimax ratio of expected AP to optimal population AP tends to $b=2/(p+1)$. The excess over $b$ has order $1/\log n$ for $c\le 1/\mathbb{E}[R(R-1)]$ and $\log\log\log n/\log\log n$ above this threshold. In the latter regime, a deterministic polynomial-time search places dense groups of different sizes in successive rank intervals, guaranteeing excess $\Omega((\log n)^{-1/3})$. We also obtain matching statistical bounds in this regime as the allowed marginal deviation $d$ varies. For fixed $d>0$, counts from one uniformly sampled positive per record attain the optimal excess rate over $b/(1+d)$ for every fixed $c>0$. 

---
# Hook First, Play Real: Balancing Personalization and Gameplay Fidelity in Game Video Advertising 

**Authors**: Ruoxuan Xia, Yiyan Xu, Xinting Hu, Xiaoyou Zhou, Jiayi Lyu, Haodong Chen, Wei Jiang, Jiaming Zhang, Liu Zhaojie, Wenwu Ou, Wenjie Wang, Fuli Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.23903)  

**Abstract**: Game video advertising plays an important role in attracting potential players on short-video platforms. Existing rule-based editing approaches preserve gameplay fidelity but offer limited personalization and diversity, whereas directly generating video ads may introduce hallucinated game visuals and mechanics, potentially misleading users. To balance these objectives, we introduce a hybrid generation paradigm that combines personalized generative hooks with authentic gameplay footage, enabling engaging, interest-aligned advertising without compromising gameplay fidelity. To achieve this, we propose GameHook, a hook-centric multi-agent framework that coordinates personalized hook generation and its seamless integration with authentic gameplay. Specifically, GameHook models user preferences at the group level and employs specialized agents to jointly plan ad narratives, generate and refine personalized hooks, and compose coherent audiovisual ads grounded in real gameplay. Furthermore, we develop a two-stage optimization strategy that combines supervised fine-tuning for personalized hook planning with reinforcement learning guided by a reward model trained on 14 million real-world user interaction records. Real-world online A/B experiments demonstrate significant improvements in advertising engagement and game participation, validating the effectiveness of GameHook at industrial scale. 

---
# Vector length shifts MTEB classification rankings under a fixed-penalty probe 

**Authors**: Miit Daga, Swarna Priya Ramu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23818)  

**Abstract**: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, and six of the seven that rise are static word-embedding models; the best-ranked of the 37 is 79th. In a 115-model subset, 34 of 37 rank changes keep their sign at ten times unit length and 21 at one tenth. On the Polish suite (30 models re-scored), $\tau_b$ is 0.928, supportive only, as just 76% of official scores reproduce. Standardising features before the probe makes it invariant to global scale; its scores are a median 0.37 points below the official probe's. Users should check whether each model normalises its output. 

---
# DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support 

**Authors**: Fangze Xu, Yukai Song, Siqi Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23599)  

**Abstract**: Developer-support agents must find product documentation and explain the conditions and steps needed to resolve a question. Retrieving a relevant page alone tells us little about which steps the answer covers or how many tokens the agent used. We introduce DocsQA, a benchmark linking 467 real questions from GitHub Discussions to 4,860 documentation pages across four software products, 601 normalized question-page labels, and 1,926 model-generated answer requirements. We evaluate five static retrievers in two search settings and compare three agents over 1,401 episodes with a shared generation model. On this development pool, the two agents with indexed search used 59.0-60.5% fewer runtime tokens than the filesystem agent. Mean weighted answer coverage ranged from 71.1% to 72.2%. All paired 95% intervals for coverage differences included zero. Across three reviews of the same 50 documentation packages, 111 of 150 judgments (74.0%) rated the supplied pages sufficient to answer the question. These results illustrate why it is useful to measure page recovery, answer coverage, and token usage separately. 

---
# FlourishFinder: Expert-Guided Similarity Search for Medieval Pen Flourishing 

**Authors**: Florian Kibler, Jakob Huber, Aleksandar Miloradović, Tiffany Müller, Franz-Steven San-Diego, Raphael Schmidt, Christina Wu, Mohammad Chegini, Andreas Babic, Markus Seidl, Matthias Zeppelzauer, Djordje Slijepčević  

**Link**: [PDF](https://arxiv.org/pdf/2612.23094)  

**Abstract**: The manual analysis of pen flourishing in medieval manuscripts is a time-intensive task that becomes increasingly difficult to sustain as digitization efforts expand the volume of accessible historical material. We present FlourishFinder, a web application that supports domain experts in similarity-based retrieval of pen flourish motifs through metric learning and human-in-the-loop feedback. The system segments manuscript page scans into patches, embeds them using a Siamese Neural Network, and retrieves visually similar motifs. Similar Feature Activation Maps provide visual explanations of retrieved matches, while expert feedback is used for periodic model fine-tuning. A preliminary usability assessment with domain experts indicates that the system is well-received, providing a practical basis for expert-guided annotation and refinement workflows. FlourishFinder demonstrates that metric learning combined with expert feedback is a viable approach for AI-driven style analysis in digital humanities, reducing the effort required for manual visual comparison of ornamental manuscript features. 

---
# Understand Once, Retrieve Many Times: SAADI for Single-Pass Retrieval of Distributed Evidence in Long Documents 

**Authors**: Zeinab Sadat Taghavi, Lars Klein, Mery-Anne Hartley, Andreas Marfurt  

**Link**: [PDF](https://arxiv.org/pdf/2612.23014)  

**Abstract**: Long-document retrieval is challenging when relevant evidence is spread across distant passages or multiple hops especially under a limited retrieval budget. Single-pass top-k retrievers have predictable compute and latency at query time, whereas agentic systems pursue higher recall by reading a document over several steps. We move progressive document understanding to index time so that a single-pass top-k retriever can use it without query-time LLM calls or adaptive trajectories. SAADI(Stateful Accumulation of Document Information) builds a query-agnostic document state with one state-update call per chunk, using an active-entity memory and a hierarchical summary of the prefix. The original chunks remain the retrieval and evidence units. At query time, auxiliary memory and summary scores are fused with a sparse or dense base retriever in a single top-k pass. Index-time calls, including summary folds, are fixed before any query arrives and are at most 1.25 per chunk in the default configuration; per-call context grows only logarithmically with document length, and appended chunks extend the state without rebuilding it. Across four datasets and five retrievers, SAADI improves HR@10 over its base retriever by 0.3 to 12.4 points (1.1 to 4.0 under BM25), ranks first or second in 34 of 40 dataset-retriever-depth cells, and is ahead of agentic retrievers in 16 of 20 pairs at comparable average evidence exposure. Gains persist to 256K-token contexts and across evidence-hop counts. After a break-even number of queries per document, agentic query-time costs exceed SAADI's one-time construction cost. Ablations show that the entity-memory and summary signals each improve retrieval, and that fusing both is best in every setting. Thus document-level connections behind distributed and multi-hop evidence can be established once at index time, at a cost known before the first query. 

---
# Public Sentiment Analysis of Traffic Management Policies in Knoxville: A Social Media Driven Study 

**Authors**: Shampa Saha, Shovan Roy  

**Link**: [PDF](https://arxiv.org/pdf/2512.03103)  

**Abstract**: This study presents a comprehensive analysis of public sentiment toward traffic management policies in Knoxville, Tennessee, utilizing social media data from Twitter and Reddit platforms. We collected and analyzed 7906 posts spanning January 2022 to December 2023, employing Valence Aware Dictionary and sEntiment Reasoner (VADER) for sentiment analysis and Latent Dirichlet Allocation (LDA) for topic modeling. Our findings reveal predominantly negative sentiment, with significant variations across platforms and topics. Twitter exhibited more negative sentiment compared to Reddit. Topic modeling identified six distinct themes, with construction-related topics showing the most negative sentiment while general traffic discussions were more positive. Spatiotemporal analysis revealed geographic and temporal patterns in sentiment expression. The research demonstrates social media's potential as a real-time public sentiment monitoring tool for transportation planning and policy evaluation. 

---
