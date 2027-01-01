# AMIS: Advanced Metadata Intelligent System 

**Authors**: Ala Eddine Laouir, Fatiha Idmhand, Sabine Loudcher, Melanie Bouland, Andres Echavarria Pelaez, Ioana Galleron, Ameni Guizani, Roxana Patras, Constantin Rachita, Simone Rebora, Amelia Sanz  

**Link**: [PDF](https://arxiv.org/pdf/2612.50827)  

**Abstract**: A key step in ensuring that a document is findable on the Web, in accordance with the FAIR principles, is to describe it using rich metadata. In the field of digital humanities, producing such descriptions remains largely manual and time consuming. Existing work on automating this task treats the target vocabulary as an output schema to be filled, and assumes that the document contains the metadata to be extracted, an assumption that holds for scientific articles but rarely for literary and historical objects. To address these challenges, we present AMIS (Advanced Metadata Intelligent System), an LLM-based assistant designed to help humanities researchers create rich metadata. AMIS builds on the CAO\_CRM ontology, and uses it as the structure of the reasoning itself: the formal definition of each semantic entity, its properties and the chronological order of the life cycle it describes determine what the language model is asked, in which order, and with what context. AMIS keeps the human in the loop, so that every decision remains with the user, and incorporates various RAG mechanisms to facilitate metadata enrichment from external sources. Experiments show that AMIS, with a small open-weight model, is able to reach 90.4\% accuracy. 

---
# Private Vector Search for Cloud-Native Databases 

**Authors**: Rahul Rampure, Aryan Mondal  

**Link**: [PDF](https://arxiv.org/pdf/2612.50804)  

**Abstract**: Cloud-native databases separate compute from storage so that each can scale independently, and vector databases have adopted the same architecture for embedding search. When the two sides belong to mutually distrusting parties, the server holding the corpus must not learn the query, and the client must learn nothing beyond the results of its search. Private nearest neighbor search algorithms provide these guarantees, but they have been studied as standalone cryptographic protocols rather than as part of a database system, and they remain too costly for practical deployment. We describe the design and implementation of a vector database in which every search runs as a secure two-party computation between the client and the server. We also propose a locality-aware data layout, computed when the index is built, which reduces the server's per-query computation by nearly 50% relative to the baseline on two standard benchmarks, with a relative loss of about 3.5% in recall@10. 

---
# WSP4Rec: Towards Controllable Weight-Space Programming for Recommender Systems 

**Authors**: Hongxu Ma, Hanchen Yang, Chenghou Jin, Jiaqi Wang, Wenqi Rao, Han Zhou, Bingzhe Yu, Renliang Qian, Jihong Guan, Peng Jiang, Qingpeng Cai, Shuigeng Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.50459)  

**Abstract**: Weight-space programming (WSP) enables large language models (LLMs) to directly interpret and modify neural network weights, yet its practical utility remains underexplored. This capability is particularly appealing for recommender systems, where platform objectives (e.g., mitigating popularity bias) often evolve faster than user feedback accumulates. We first systematically investigate WSP for recommendation and uncover an editability-controllability gap. While LLMs can steer learned preferences, they struggle to precisely control these changes while preserving personalization. To bridge this gap, we exploit the statistical information inherent in the very sparse-dense coupling that complicates selective intervention and derive four Weight-Space Reasoning Principles governing edit localization, directional decoupling, magnitude control, and behavioral reachability. These principles underpin WSP4Rec, a theory-guided, LLM-driven framework that pairs a Principle-Guided Programmer with a Principle-Guided Critic under zero-data and zero-forward constraints. Experiments across two real-world domains and six heterogeneous architectures highlight its controllability, sample efficiency, and composability. 

---
# GRADE: Relevance-Aligned Grassmannian Subspace Compression for Dense Retrieval 

**Authors**: Jing Miao, Yuren Mao, Yunjun Gao, Yaobo Liang, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50340)  

**Abstract**: Post-hoc dimensionality reduction is vital for industrial applications. It cuts peak memory and speeds up search on precomputed embeddings without retraining encoders. However, existing post-hoc methods either break direction meanings through nonlinear compression or still keep noisy linear directions that hurt ranking when only a few dimensions remain. To address these limitations, we introduce a Grassmannian Retrieval-Aligned Dimensionality Reduction of Embeddings framework, called GRADE. GRADE learns a $k$-dimensional subspace on the Grassmann manifold under a multi-positive contrastive loss. It optimizes this subspace via horizontal tangent updates and signed QR retraction. Offline, the resulting orthogonal projection compresses candidate embeddings into a shared $k$-dimensional index. Online, query projection adds only one matrix-vector product before search. Across five datasets, the cosine variant GRADE-cos surpasses all compression baselines in mean nDCG@10 on three encoders at $k=64$ under $12\times$ to $16\times$ reduction. On the large-scale MS MARCO dataset, GRADE-cos meets $98\%$ DEV retention at $k=256$, half the width of competing methods. Against Full, it cuts peak memory by over $72\%$, with up to $3.2\times$ faster offline builds alongside $3.8\times$ speedups in throughput and batch P95 latency. 

---
# Bool-SPLADE: Expanding the Logical Expressivity of Learned Sparse Retrieval 

**Authors**: Hua Chen, Ruoxuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50164)  

**Abstract**: Learned sparse retrievers score each document with a single dot product, leaving logical structure already stored in a frozen index unused. When the only full match to $k \ge 2$ requirements is the average of $k$ partial matches, its dot product equals their mean for every signed query vector, so a partial match always ties or beats it; scoring each requirement separately with a soft conjunction ranks it strictly first on the same fixed vectors. Likewise, on $(A \land B) \lor (C \land D)$, taking a max over branches separates valid matches from cross-matches that no single dot product can outrank, even with linear branch scores. Bool-SPLADE parses requirements, alternatives, and exclusions in one frozen encoder pass via marginal-edge-first decoding, expands parallel options into branches, retrieves candidates via one signed dot product per branch, and scores each requirement separately. On LIMIT+ across nine frozen backbones (66M-8B), structured execution of the same parse lifts all 9/9 backbones (mean nDCG@10 $0.434 \to 0.475$, vs. corpus-aligned flat BIO $0.434$), cuts top-1 negation violations $6.0\% \to 1.0\%$, and boosts polarity pairs $+6.5$ pp. Fixed-parse isolations confirm both mechanisms: branch max beats linear sum on 9/9 backbones ($+0.101$), and soft-conjunction reranking lifts 8/9 on three-way conjunctions ($0.578 \to 0.651$, $+0.073$; $+0.005$ overall). On 4-domain X-BENCH (1.17M docs), pure-neural parsing beats regex rules by $+7.92$ pp (9/9) and corpus-aligned BIO by $+1.75$ pp (8/9; $0.19\%$ SciFact FP), while matching or beating BIO across all 9 backbones on ExcluIR-90K ($.8238/.8476$ vs. $.8239/.8468$; 9/9 over regex). 

---
# LaMR: Latent Memory for Long-Horizon Recommendation Agents 

**Authors**: Chengliang Liu, Haohao Qu, Wenqi Fan, Qing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50101)  

**Abstract**: Recommendation agents (RecAgents) built on large language models (LLMs) increasingly serve users over long horizons, where re-reading full histories becomes increasingly expensive. Prevailing text-memory RecAgents rewrite textual memories via extra LLM calls, incurring costly generation, blocking gradients, and losing collaborative signals. Continuous latent memories avoid decoding, yet RecAgents pose three obstacles: multimodal cold-start writing, fixed-capacity readout dilution, and long-horizon credit assignment without text targets. We propose LaMR, maintaining user memory as a fixed-size LLM-side hidden state written, updated, and read without text decoding. A semantic-collaborative codebook (SCC) maps warm and cold items into compact continuous tokens in a shared code space; recurrent memory update (RMU) compresses each item block into a request-independent state in one generation-free pass, keeping latency flat with near-lossless compression; anchored reading reuses SCC's code space for lightweight fine-grained lookup alongside instruction-aware LLM reasoning; and because updates are differentiable, chain-wise next-item prediction densely supervises intermediate states from observed interactions. Across three InstructRec benchmarks, LaMR consistently outperforms text-memory agents (up to 2.4x higher HitRate@1 at up to 1,247x lower steady-state serving cost), full-text LLMs, and fine-tuned raw-text readers with flat latency; ablations confirm each component. 

---
# Auditing Human-AI Agreement in E-Commerce Evaluation 

**Authors**: Chang Xu, Eunsun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.50085)  

**Abstract**: E-commerce researchers use large language models to judge whether products match shoppers' searches and to classify records such as billing requests. To compare these models with human raters, some studies combine human and model ratings into one agreement score, or compare the model with the human majority vote. Neither comparison directly answers whether the model agrees with an individual human rater as often as two humans agree with each other. We show that adding a model rating to each item in an unchanged human panel can leave the pooled Fleiss' kappa unchanged even when the model's direct match rate is higher or lower than the agreement rate between humans. For a billing benchmark, we use the published kappa values and released human label frequencies to bound direct agreement, provided the pooled score adds one model rating to the same five original human ratings on every test record. Separately, in a product-search study, some model configurations exceeded that study's fixed human-human baseline when compared with majority votes but not when compared with individual ratings. We recommend reporting model-human and human-human match rates on the same items, together with human and model label frequencies. 

---
# SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models 

**Authors**: João Pedro Rodrigues Mattos, Donald Loveland, Shubham Vij, Kyle Montemayor, Matthew Kolodner, Arlei Silva, Neil Shah, Yozen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49730)  

**Abstract**: In real-world recommendation systems, link prediction often takes the form of retrieval: identifying relevant items or entities from massive candidate populations. Graph Foundation Models (GFMs) can share predictive knowledge across relationships, tasks, and graph domains, but must capture diverse structural linking patterns while preserving efficient indexed retrieval. We identify three bottlenecks in retrieval-compatible GFMs: neighborhood sampling can discard predictive structural evidence, standard similarity readouts restrict its use, and shared structural mechanisms can suffer negative transfer across relationships. We introduce SURF, which augments a pretrained graph-transformer backbone (HGT by default) with precomputed full-neighborhood node signatures, lightweight relation-conditioned structural operators, and score fusion. Each domain-relationship task adapts and combines structural evidence without updating the shared backbone. By restricting relation-dependent computation to the query side, SURF preserves reusable candidate representations and indexed retrieval without online graph traversal or query-candidate-specific neural computation. We show that suitable signature channels and lightweight query-side operators can express neighborhood-overlap and finite random-walk heuristics. Across 16 datasets, SURF improves MRR over its HGT backbone on 14 under sampled large-candidate retrieval, including all six held-out domains after adaptation. On three real-world production tasks, SURF achieves 73.4-183.6% relative MRR gains across three backbones, each evaluated on over one billion query-candidate pairs. These results demonstrate that structural expressivity and large-scale indexed retrieval need not be competing objectives for GFMs. 

---
# Eliciting User Intent through Adaptive Multiple-Choice Questions for Interactive Recommendation 

**Authors**: Jujia Zhao, Ruihao Yu, Xin Xin, Zhumin Chen, Suzan Verberne, Zhaochun Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.49707)  

**Abstract**: Interactive recommender systems clarify users' current needs and adapt recommendations through active feedback. However, free-form interaction makes it difficult for systems to anticipate how possible responses will update their belief about the user, while requiring users to recall, organize, and articulate preferences that may not yet be clearly formed. To address these challenges, we propose ChoiceRec, a choice-based framework that presents explicit high-level intent hypotheses and asks users to select the one that best matches their current goal. This constrained response space lets users recognize a preferred intent rather than formulate it from scratch and allows the system to anticipate the effect of each choice before asking a question. ChoiceRec maintains a Bayesian latent intent memory, constructs decision-sensitive alternatives from recommendation boundaries and memory uncertainty, uses value of information to decide when to ask, and incorporates each choice through a Laplace posterior update. Across three public datasets, ChoiceRec consistently outperforms SOTA baselines in both ranking performance and interaction effectiveness. 

---
# Visibility in Generative Search: The Role of Engagement Signals 

**Authors**: Shayan Alipour, Niloufar Naeeni, Mehdi Kargar, Morteza Zihayat  

**Link**: [PDF](https://arxiv.org/pdf/2612.49665)  

**Abstract**: Generative search engines are transforming content visibility by replacing ranked links with synthesized answers and citation panels. While online content accompanied by engagement signals, such as social media posts, are prevalent, the extent to which these signals influence citation allocation within generative search remains understudied. We examine these dynamics in a controlled generative search environment built over a corpus of 149K Instagram posts across three domains, with four language models and four presentation conditions that vary in ranking order and whether engagement signals are shown. We find that altering the presentation reshapes which sources are cited from an identical candidate pool. By controlling for position, relevance, and linguistic features, we show that when engagement signals are present, posts with higher engagement are systematically more likely to be cited. Further, we show that while this effect is modest, the resulting shift toward popularity comes at the cost of source relevance, and this bias is amplified when the candidate pool is also ordered by popularity. Our findings underscore the need to account for engagement signals in the design and evaluation of these systems, particularly as generative search engines risk implicitly operationalizing engagement signals as proxies for informational value. 

---
# Living Evidence: a large language model-assisted platform for traceable, continuously updated evidence synthesis 

**Authors**: Mengshan Zhao, Hao Dai, Haoran Ding, Tien-yu Chang, Grace Schmitt, Grace Montana, Jiale Zhang, Shuyan Luo, Xing He, Jingchuan Guo, Jiang Bian  

**Link**: [PDF](https://arxiv.org/pdf/2612.49624)  

**Abstract**: Objective: To build and validate the Living Evidence, an open-source platform that uses large language models to retrieve evidence from literature search to a dashboard of comparable findings. Materials and Methods: The researcher sets the question and makes the final decisions. The platform finds studies, extracts each estimate with a supporting quote and checks it against the source, codes populations, drugs and outcomes to standard vocabularies (SNOMED CT, RxNorm and Anatomical Therapeutic Chemical classes), and groups the estimates into clinical questions, without pooling them. In screening, extraction, source checking and coding, two models work independently and a third adjudicates. We ran it on observational studies of glucagon-like peptide-1 receptor agonists and cancer. Results: Of 371 initial records, the platform included 109 studies and kept 3,726 effect estimates. Those that fitted a clinical question formed 459 questions, 97 of them with two or more studies. Screening sensitivity was 81.6% (95% CI, 73.9%-87.4%) and specificity 97.2% compared to the human reviewers. On 15 randomly sampled papers, the platform extracted 88.9% of the estimates printed in the articles. The source check confirmed 98.3% of estimates. Reviewers accepted 17 of 20 adjudicated codes (85%). Conclusion: Living Evidence makes evidence synthesis faster to run and easier to keep up to date: it finds and reads the literature, organizes the results by clinical question, and keeps every estimate traceable to its source, while researchers make the final decisions. Released as open-source software, it offers a practical tool for building and maintaining living evidence syntheses. 

---
# From Brand Preference to Position Bias: How Marketing Claims Reshape LLM Product Recommendations 

**Authors**: Xi Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49494)  

**Abstract**: A new brand starts winning recommendations after adding a marketing claim. Does it still win when the products switch places? We analyze 2,219 choices by three large language models. Each model chose between an established skincare brand (the incumbent) and a fictional challenger. With no added text, the incumbent won all 147 valid choices. When listed first, the challenger won a majority in 44 of 90 comparisons. In 19 of those 44, the incumbent regained the majority when the order was reversed. This happened in 13 of 20 cases with GPT-4o-mini, six of eight with Claude Sonnet and none of 16 with Gemini Flash. In a related public dataset covering four skincare tasks in English and Chinese, the challenger lost 24 of 46 first-position wins when listed second. Across 81 series in which a product attribute varied over five levels, the mean absolute gap in selection rates between positions was largest at the first improvement. For some models, a claim can weaken brand preference just enough for presentation order to decide the winner. 

---
# GainRank: Marginal-Gain Reranking for Deep-Research Agents 

**Authors**: Haodong Chen, Shuai Wang, Shengyao Zhuang, Guido Zuccon, Teerapong Leelanupab  

**Link**: [PDF](https://arxiv.org/pdf/2612.49492)  

**Abstract**: Deep-research agents need evidence that adds useful information as their searches progress. A relevant document may contribute little beyond previously visited documents, occupying a result slot that could otherwise present missing evidence. We study marginal-gain reranking, which favours candidates that are relevant to the main question but not yet covered by previously visited documents. A proof of concept with online LLM judges shows that reranking by marginal gain reduces agent steps compared with relevance reranking. We introduce GainRank, a compact cross-encoder that scores candidates by their marginal gain given the agent's visit history. It is trained on gain labels derived offline from Qwen3.5-27B judgements of relevance and coverage, without access to gold answers. Across four first-stage retrievers with Tongyi, GainRank improves answer accuracy over no reranking by an average of 7.0 percentage points on InfoSeek-Eval and 8.0 points on BrowseComp-Plus, while reducing agent steps on both benchmarks. On BrowseComp-Plus, the gains extend across eight first-stage retrievers and six agent backbones. Ablations show that both the visit history and marginal-gain supervision contribute to these gains, and analyses show that GainRank ranks unvisited gold documents ahead of visited ones and surfaces them earlier, which helps most under small turn budgets. Code and model will be released.H.3.3 

---
# What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets 

**Authors**: Muhammad Aimal Rehman, Chi-Kuang Yeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.49490)  

**Abstract**: A retriever upgrade can improve average retrieval effectiveness while moving relevant evidence beyond the context available to a downstream application. This creates a problem for services that supply the same ranking to applications with different context budgets. We use conformal risk control to calibrate a query-level choice between the incumbent and candidate rankings. The policy treats the loss of a previously successful retrieval at any evaluated depth as a regression. On Natural Questions, evaluation at the largest cutoff missed most regressions at smaller budgets. Joint calibration reduced these losses and preserved more retrieval utility than random switching at similar observed risk, although empirical risk narrowly exceeded the target. In an exploratory question-answering study, the policy preserved more previously correct answers than unrestricted replacement while retaining much of its accuracy gain. 

---
# An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering 

**Authors**: Muhammad Aimal Rehman Chi-Kuang Yeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.49484)  

**Abstract**: Hybrid retrieval can elicit more answers from a language model than dense retrieval alone. How many of those gains reach users when a conformal filter can withhold an answer? We study this question in retrieval-augmented generation by separating initial abstentions from answers suppressed after generation. Across question answering benchmarks, hybrid retrieval generally retains an advantage in answer rate over dense retrieval, although the gap narrows at the strictest factuality target. On NewsQA, the filter removes enough hybrid answers to reverse the ranking at the greater retrieval depth. This reversal is sensitive to the calibration split. An exploratory replication with Claude preserves the aggregate advantage but does not reproduce the reversal. BM25 remains competitive with both approaches. Tracking answers through generation and filtering reveals where a retrieval advantage diminishes, disappears or changes direction. 

---
# AI Agents for Chemical Process Safety: Incident and Enforcement Analysis 

**Authors**: Yichen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49463)  

**Abstract**: Analyzing incidents and enforcement actions in chemical manufacturing requires engineers to extract evidence from investigation reports, recommendations, regulations and inspection records. Manual review is laborious, and differences in terminology and filing practices can obscure relevant evidence. We developed a multi-agent system to search documents and query structured data. A supervisor combines the agents' findings into a response with citations. We evaluated the system using a benchmark of 214 standard and 24 adversarial questions and revisited an earlier analysis of 79 US chemical plant incidents. For 193 eligible questions, the system placed a target source among the first five results in 70.6% of cases across three runs. Conventional retrieval-augmented generation achieved 31.1% and a single agent achieved 29.0% in one run each. Interleaving conventional search results by source raised the rate from 31.1% to 63.2%. For a piping inspection question, the agents retrieved a citation missed by both comparators. Checking its identifiers showed that the source label named the wrong provision. A separate analysis using fixed queries showed that five process safety management provisions retained their relative ranking when deleted records were excluded. Mechanical integrity accounted for about one fifth of violations of the standard under both counting rules. Tracing an agent's analysis to our derived file revealed 43 constructed cases, precluding independent verification of the original ranking of incident factors. The system could help engineers locate and verify evidence for hazard analyses and mechanical integrity reviews. Its effects on review time and safety outcomes remain unmeasured. 

---
# Do search-augmented models cite their own developer's web properties more than the opponent on the same prompt? A paired analysis of the public Search Arena battles, March to May 2025 

**Authors**: Keisuke Watanabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.49366)  

**Abstract**: Search-augmented language models cite web pages, and some of those pages belong to the model's own developer. We ask whether a model cites its developer's hosts more than a rival model does on the same prompt. We use the public Search Arena release (24,069 battles from March to May 2025, API versions of 12 search models from Google, OpenAI and Perplexity), pair the two sides of each battle, and count cited links on an owner list fixed before the run. In 4,303 battles with a Gemini model on one side, Google-owned hosts were on average over battles 5.73% of the Gemini side's cited links and 4.60% of the opponent's, a difference of 1.13 percentage points (98.33% interval 0.49 to 1.78), below the 2 points set in advance as the smallest difference of interest. How Gemini's redirect links were handled before release is undocumented; our rule found none in the release. As description only: YouTube accounts for the difference (1.30 points); the difference is 3.58 points against OpenAI opponents and -0.16 against Perplexity opponents; and in the OpenAI pairing Wikipedia, a host no developer owns, differs by more in absolute value (-7.05 points; Reddit 2.50). OpenAI and Perplexity hosts were almost never cited in their arms (100 and 67 links in 5,803 and 7,138 battles), so those arms, read as equivalent, floor-bound, say little. The data are 19 to 21 months old and support no claim about today's models or consumer apps. A raw share of an engine's citations going to its owner is best read next to the rival's share on the same prompts and next to a host that neither developer owns. 

---
# EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models 

**Authors**: Beichen Huang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.50633)  

**Abstract**: Existing conversational memory architectures rely heavily on strong LLMs for history rewriting, retrieval planning, and exact reasoning. This dependence creates a sharp mismatch when one smaller local model must handle both memory construction and question answering. Across ten settings spanning three open-weight families, five published memory systems underperform raw-turn retrieval in 39 of 50 comparisons, including 13 of 15 at compact 1.7B-4B scales. We introduce EasyMem, which keeps bounded semantic interpretation in the local model while shifting verbatim storage, retrieval control, and formal verification to deterministic modules. EasyMem stores all turns verbatim alongside selective human-turn anchors, fuses both views without LLM planning, and combines a one-token semantic router with deterministic temporal alignment, participant scoping, and conditional symbolic verification. Across all ten settings, EasyMem improves over raw-turn retrieval by 2.2-13.2 percentage points and leads each setting's strongest external temporal baseline by 5.3-24.8 points, reaching up to 84.6% on LoCoMo and 81.8% on LongMemEval-S. Even at compact scale, end-to-end Qwen3-4B reaches 81.3% and 74.6%, beating every evaluated 8B external baseline. Code is available at this https URL. 

---
# What Aggregate Accuracy Hides in Multimodal Agent Memory 

**Authors**: Congwen Liang, Quan Zhou, Yaoyu Jiang, Zijun Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.50504)  

**Abstract**: A single end-to-end accuracy mean has become the de facto gold standard for multimodal agent memory. Yet one summary score conflates mismatched setups, cancels opposing answer changes under aligned conditions, and hides errors across storage, retrieval, and reasoning. Direct inspection of stored textual claims neither generalizes across graphs, layered summaries, and visual pointers nor captures how retrieved images and text interact under bounded budgets. We introduce MM-MemAudit, an intervention-based framework that locates failures by testing how answers change under matched cutoffs and budgets, controlled image loads, and direct ground-truth history. Evaluating 11 systems and three open vision-language models across four benchmarks uncovers bottlenecks at every stage. In storage, once aligned cutoffs and captioners remove ranking reversals, five 8B summarization agents spend 3-4x as many write tokens across benchmarks yet fail to beat source-preserving LiteReopen across 20 comparisons, while raw pointers remain competitive under an 8K online cap. During retrieval on 8B WorldMemArena, raw frames raise mean accuracy by only 0.6 percentage points yet flip 20.8% of answers, with 76.5% canceling within subtasks. Controlled load tests show frames recover visual details but disrupt queries solvable from text alone. We therefore retrieve images only when text-only answers abstain, invoking images on 21.2% of queries while outperforming text-only and always-image retrieval by 2.8 and 1.7 percentage points on 2,987 held-out WorldMemArena queries. Finally, even when we supply completed state-transition histories directly on 8B WorldMemArena, 69%-83% of each system's errors persist. MM-MemAudit moves evaluation beyond single-score rankings toward answer-change and ground-truth history checks, guiding systems to preserve raw records, retrieve images selectively, and strengthen state reasoning. 

---
# STLQ++: Efficient Index Construction and Search with Topological Linkage Vector Quantization 

**Authors**: Kuizhi Liu, Xindi Ma, Xiangyu Wang, Keyong Hong, Junying Zhang, Qi Jiang, Chen Gong, Jianfeng Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.50427)  

**Abstract**: Multi-codebook quantization (MCQ) is widely used for approximate nearest neighbor search, enabling compact storage and fast asymmetric distance computation (ADC). However, conventional methods encode database vectors independently, ignoring spatial redundancy among nearby vectors and limiting accuracy under constrained bit budgets. Our previous method, Spatio-Topological Linkage Quantization (STLQ), exploits such cross-vector redundancy through a compact directed forest, but incurs heavy construction costs and introduces sequential traversal dependencies during retrieval. To address these limitations, we propose STLQ++, an efficient shallow MCQ method that improves accuracy while accelerating both index construction and retrieval. For index construction, STLQ++ introduces a ranked single-deviation encoder that improves code initialization while reducing costly refinements. An alternating full-replay training pipeline further amortizes the repeated construction overhead of the directed forest. For retrieval, we design a SIMD-accelerated scanning scheme over an optimized memory layout, resolving traversal dependencies by decoupling parallel codeword scoring from sequential parent-score accumulation. Moreover, a lightweight ADC calibration reuses existing norm labels to compensate for norm distortion with no extra per-vector storage. Experiments on million- and billion-scale datasets demonstrate that STLQ++ generally achieves lower reconstruction error and favorable recall-throughput trade-offs than existing methods, while substantially reducing construction cost relative to STLQ. 

---
# Arena-OM: Agent Harness for Ontology Matching Evaluation 

**Authors**: Zhangcheng Qiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50420)  

**Abstract**: Ontology matching (OM) is a key technique for achieving ontology interoperability. While many OM systems have been developed over the years, OM evaluation has become critical. The variety of OM systems, with different programming languages and customised settings, makes it difficult to conduct fair comparisons. In this paper, we propose Arena-OM, an agentic platform for OM evaluation. Arena-OM adopts harness engineering for large language models (LLMs) and builds an autonomous LLM agent for OM evaluation. The agent uses function calling to access internal datasets and criteria, uses the model context protocol (MCP) to access different types of OM systems, and uses skills to guide the evaluation workflow. Reproducing the results of the Ontology Alignment Evaluation Initiative (OAEI) 2025 campaign demonstrates its effectiveness in automating unified OM evaluation for real-world applications. 

---
# Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation 

**Authors**: Chengliang Liu, Liang-Bo Ning, Wenqi Fan, Qing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50090)  

**Abstract**: Retrieval-Augmented Generation (RAG) enables reasoning language models to answer knowledge-intensive queries, but it also introduces an inference-cost attack surface in which a single injected passage induces excessively long chains of thought. Existing stealthy cost attacks optimize passages by decoding full responses during reward evaluation, coupling training time directly to output length. We investigate whether signals of extended reasoning can instead be read from prefill activations before decoding begins. From length-matched factual-contradiction and deliberative-style contrasts on an open-weight proxy model, we extract two nearly orthogonal Conflict-Induced Hesitation (CIH) directions. Positive steering along these directions expands response length on held-out reasoning queries, and their prefill projections correlate with clean-relative output-length shifts across five unseen frontier target models without length supervision. Our attack method, Hesitation-Aware RAG Poisoning (HARP), uses this prefill signal as a surrogate reward, accelerating reward scoring by 106.6x and full reinforcement learning by 5.69x while matching a decoded-reward baseline in cost amplification and answer accuracy. Our defense, CIH-Shield, applies the same frozen directions with benign-calibrated thresholds to screen retrieved contexts in 95 ms and isolate flagged passages. It reduces excess output cost by 23%-46% under overt cost and answer-poisoning attacks, and by 5.6%-10.4% under covert RL attacks. 

---
# Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research 

**Authors**: Abhinav Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.49400)  

**Abstract**: One of the tasks of foresight is to notice early signs of change, and in science these often appear as rare concepts mentioned in only a few papers. Text mining can search far more papers than a human can read, but a concept missing from its list of candidates never reaches the experts who judge what matters. This paper proposes a strategy for validating such lists and a network-based method for recovering rare concepts that foresight studies based on topic modelling can miss. All methods read only space research abstracts from 2010-2015 and use embeddings from a language model trained only on text up to 2015. Each list is compared with a checklist of 975 phrases that were rare in those years and common in 2020-2025. The comparison shows which of these phrases each method would have kept in view at the time, without asking it to predict their growth. Standard BERTopic, a widely used topic modelling method, recovered 1 of the 975 phrases, and a second run on its outlier papers recovered 28. The proposed method, which links similar outlier papers, recovered 45. Phrases were lost when papers were grouped and when descriptive phrases were chosen for each group. Many checklist phrases the proposed method missed ranked just below the chosen ones, so changing how these are selected could recover more. 

---
# Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift 

**Authors**: Chengyou Xin, Maryam Aly Mohamed Aly Abouelseoud  

**Link**: [PDF](https://arxiv.org/pdf/2612.49380)  

**Abstract**: Semantic caches verify borderline hits with a small cross-encoder and a calibrated threshold. We stress-test this on three benchmark streams and a real support stream. (1) On 306 LLM-generated minimal pairs, an off-the-shelf verifier accepts 84.0% under forced verification, and in-domain fine-tuning does not help. False accepts alone mislead: a word-level diff of the cached query cuts them to 12.4% mostly by rejecting correct rewordings. On correct edits as small as the adversarial ones, the diff hurts in all eight comparisons, and only an NLI-pretrained cross-encoder with targeted data clearly beats similarity (AUC 0.82-0.86 vs 0.68), still accepting 41-51% of adversarial pairs at 10% false rejects. (2) Margin-based deferral to an LLM judge and a per-request conformal gate do not beat a cost-tuned threshold with periodic recalibration. (3) The discarded retrieval similarity helps only a weak verifier. In a two-candidate cascade the second candidate's correct rate climbs from 0% to 83% as the cache fills, defeating fit-then-freeze calibration. With full feedback an online threshold holds a per-request target (4.8-6.4% at 5%) without a prospective guarantee; neither it nor a frozen threshold nears target for error among accepted hits. 

---
