# Learning-Free Attribute Hypergraphs for Relational Retrieval 

**Authors**: Tsuyoshi Yamashita, Andrew Shin, Kunitake Kaneko  

**Link**: [PDF](https://arxiv.org/pdf/2612.15128)  

**Abstract**: Graph neural networks (GNNs) are the default for relational retrieval, such as prior-art search and recommendation, but they need labeled training data and retraining whenever the data change. We study a learning-free alternative. Items are vertices of a hypergraph whose hyperedges are shared attribute values or interactions -- terms, classification codes, applicants, past citations, readers, tags, or visitors -- and candidates are ranked by simple scoring functions on this hypergraph: a weighted random walk with restart, its exact one-step transition, or BM25. Nothing is trained; a few settings are tuned, on validation queries where available. In three main experiments the best learning-free scorer matches or exceeds a GNN: on 164,075 Japanese patents it reaches the recall of a supervised GNN for cut-offs up to 100 once applicant, attorney, and IPC hyperedges are added; on Goodbooks book recommendation the one-step scorer exceeds LightGCN by 4.5 points of Recall@20 (95% CI 3.7-5.3); on Gowalla location recommendation it reaches 18.5%, comparable to the published LightGCN (18.3%). An in-depth analysis of PubMed citation recommendation delineates where the approach does not apply: for new papers connected to the corpus only through 500 vocabulary words, GraphSAGE leads by 7.2 points, and by 4.7 points even when new papers keep half of their citation links, although the best learning-free scorer then switches from BM25 to the random walk. Elsewhere, wherever all three scorers were compared, the one-step or BM25 scorer matched or beat the walk. Attribute hypergraphs are thus a practical learning-free basis when relevance is carried by shared relational structure. 

---
# SpreadRAG: Evidence Spread as a Difficulty Axis for Multi-Evidence Retrieval 

**Authors**: Sahngmin Yoo, Sehyun Kwon  

**Link**: [PDF](https://arxiv.org/pdf/2612.14861)  

**Abstract**: Multi-hop retrieval-augmented generation requires retrieving complementary passages within a limited top-K budget. A single-vector dense retriever ranks all passages from one query direction, even when the required evidence lies far apart in embedding space. We quantify this dispersion using evidence spread, the minimum angular radius of a spherical cap enclosing the gold-passage embeddings for a given encoder. Across existing multi-hop benchmarks and dense retrievers, Recall@K generally declines as spread increases. However, existing benchmarks sparsely cover high-spread cases and unevenly represent spread levels. We therefore introduce SpreadRAG, a Wikipedia-based stress test with 31,089 audited queries and broad spread variation within each evidence count. Experiments across retrievers, corpus scales, and retrieval interventions show that performance degrades systematically along this axis, with dense single-vector retrievers particularly affected at high spread. These findings suggest that evidence spread captures a previously underexamined difficulty axis for dense multi-hop retrieval. 

---
# GRIPS: Evidence-grounded RAG for Sustainable Public Procurement 

**Authors**: Yingqiang Gao, Niklas Schmidt, Luca Rolshoven, Veton Matoshi, Jeremy Austin Jan, Matthias Stürmer, Gerold Schneider, Tilia Ellendorff  

**Link**: [PDF](https://arxiv.org/pdf/2612.14742)  

**Abstract**: Sustainable public procurement requires evidence-based sustainability criteria, yet drafting them remains manual, time-consuming, and difficult to standardize across groups of goods and services. We present GRIPS (Grounded Retrieval In Procurement Sustainability), an accessible retrieval-augmented generation framework that assists procurement experts in drafting criteria grounded in authoritative documents. GRIPS integrates hierarchical document ingestion, hybrid retrieval, cross-encoder re-ranking, and adaptive evidence verification. We compare eight generation strategies spanning direct in-context prompting, Chain-of-Thought reasoning, and Tree-of-Thought search, including retrieval-grounded planning tailored to hierarchical procurement criteria. We evaluate this framework through a case study using Swiss national sustainability recommendations. Our evaluation combines LLM-as-a-Judge with assessment by native German-speaking procurement researchers to measure evidence-grounding, completeness, diversity, and correctness. Across multiple groups of goods and services, direct in-context prompting outperforms more elaborate reasoning strategies, while the evidence-grounding retrieval pipeline substantially improves factual grounding and practical applicability. These findings offer a systematic study of accessible RAG for sustainable procurement and inform knowledge-intensive professional drafting. 

---
# Geometric Signatures of Compounding Error in Sequential Recommendation 

**Authors**: Pervez Shaik  

**Link**: [PDF](https://arxiv.org/pdf/2612.14596)  

**Abstract**: When sequential recommenders feed their predictions back into the input history, an initial ranking error can affect subsequent recommendations. We study how this error propagation changes the geometry of the model's hidden states. By replacing items in observed user sequences with counterfactual alternatives, we compare continuations that return to the observed sequence with those generated autoregressively. Across three Amazon Reviews categories, autoregressive continuations remain separated from the clean trajectories and show lower retrieval accuracy. Their hidden-state paths exhibit lower bending energy and greater straightness, while moving farther from clean reference states. Together with increased manifold detour ratios, these findings are consistent with trajectories that cut across the model's natural activation manifold. To measure how nearby contexts evolve, we extend Ollivier-Ricci curvature from static item neighbourhoods to distributions of counterfactual rollout endpoints, using optimal transport to compare these distributions. The resulting trajectory-level curvature is negative on average in all three categories, indicating that nearby contexts tend to produce more widely separated future distributions. Higher static curvature of recent-history items is associated with less expansive dynamics in two categories, with substantial variation across domains. These results characterize the geometry of compounding error and provide a framework for studying the stability of sequential recommendation. 

---
# Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification 

**Authors**: Manuela Bergau, Moritz Lange, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.14537)  

**Abstract**: As AI-assisted writing becomes common, checking whether cited sources truly support scientific claims is increasingly important. Existing tools can detect non-existent references, but they do not address claim-source mismatch when citations are real but misused. We benchmark citation-grounded claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and the scientific Error Detection dataset) and four LLMs, performance drops substantially with task complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval depth does not reliably improve Macro-F1 on the harder datasets, indicating that quantity of evidence alone is not the limiting factor; distinguishing retrieval quality from evidence interpretation requires oracle-evidence experiments that we leave to future work. Overall, robust citation verification requires reliable retrieval, strict output control, and model-specific agent design. 

---
# Auditing Title-Style Exposure Shifts in LLM Recommenders with Item Title Generation 

**Authors**: Jie Zhao, Dengwei Feng, Ziyu Guan, Cai Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14249)  

**Abstract**: Title-generating LLM recommenders use item titles as textual identifiers, raising the question of whether title style is associated with item exposure. In this paper, we study title-style exposure shifts, the systematic amplification or suppression of title-style groups relative to user-history and item-pool reference distributions. We develop an empirical audit that (1) constructs title-style groups based on part-of-speech patterns, syntactic structures, and learned style embeddings; (2) measures distribution-level output divergence from convex mixtures of behavioral and availability-based references; and (3) quantifies group-level amplification and suppression relative to these references. We further examine the robustness of these shifts across grouping granularities and their variation across rank bands, and assess whether item popularity can explain the observed shifts. Experimental results across three Amazon product domains reveal persistent title-style exposure shifts under all three style representations. These shifts are often strongest at rank 1 but remain present at lower ranks without a consistent decay pattern. Ground-truth distributions are not markedly closer to the outputs than these two references, providing little evidence that the observed shifts mirror the style composition of the correct next items. Moreover, popularity-based distributions remain close to the item-pool distribution and show limited directional agreement with model outputs. Our findings highlight title-style exposure shifts as a measurable phenomenon in title-generating recommenders, motivating further investigation into the factors associated with these shifts and their implications for recommendation quality. 

---
# Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast 

**Authors**: Hao Yu, Yuanfeng Li, Zhenheng Yang, Yang Gao, Chenghui Yu, Robert Jing, Matt Neal, Jianyu Wang, Rui Luo, Jagadish Ramamurthy, Hongyu Xiong, Adam, Song, Lars Backstrom, Fei Sha  

**Link**: [PDF](https://arxiv.org/pdf/2612.14174)  

**Abstract**: Foundation models encode objective, largely static world knowledge, formalized in language and, increasingly, in pixels and other modalities. But how well do they capture the knowledge embedded in user behavior - signals that are noisy, context-dependent, and irreducibly subjective? Much of modern recommendation implicitly assumes the two coincide: cold-start leans on multi-modal embedding similarity, and generative retrieval derives semantic IDs from frozen multi-modal encoders. We make this assumption explicit and measure its cost.
Using large-scale short-video data, we quantify the gap between objective content understanding (frozen foundation model embeddings) and subjective content understanding (models tuned end-to-end to interaction data) through two tasks. First, we predict a content item's lifetime engagement rates along a graded ladder of subjective signal - a learned head over frozen embeddings versus end-to-end fine-tuning. End-to-end adaptation wins consistently over the strongest frozen embedding alternative; notably, the gap is largest for the smallest backbone and narrows as the encoder scales from 2B to 8B, suggesting scale partially - but far from fully - substitutes for behavioral supervision. Second, we autoregressively forecast engagement-intensity trajectories over a content's first 24 hours to locate the crossover at which observed behavior renders content understanding uninformative. Objective knowledge carries real but narrow value: it is worth at most about one hour of early engagement traffic, after which observed behavior dominates.
Beyond quantifying practitioner folklore, we contribute strong machine learning models for engagement forecasting, and argue that the gap is governed by the platform's distribution policy, making the alignment of semantic and behavioral similarity a central obstacle for foundation model powered recommenders. 

---
# Evaluating Vector Search at Fixed Retrieval Quality: A Cross-Architecture CPU Benchmark of ANN Libraries 

**Authors**: Marko Sladojevic, Marko Arsenović  

**Link**: [PDF](https://arxiv.org/pdf/2612.14076)  

**Abstract**: Approximate nearest-neighbour indexes are usually compared at a recall target, although applications see the retrieval quality of the final ranking; on code search, recall misjudged that quality in both directions (exploratory). We therefore hold each system to its fastest configuration that keeps 99% of exact-search MRR@10 or nDCG@10 on development queries by a bootstrap lower bound, frozen before any held-out query runs; this selects configurations and guarantees nothing for new queries. Our system, sweet-ANN from the open-source sweet-search engine, finds candidates with binary codes (an exact scan up to 150k vectors, an HNSW walk above) and rescores them. It is compared with six libraries (FAISS, USearch, hnswlib, ScaNN, DiskANN and Intel SVS) on five x86 and ARM CPUs, one query at a time on one core. In a pre-registered replication on two fresh sets of 0.5M and 1M vectors, with one embedding model and three cloud CPUs, it was faster than the dev-fastest library in all six latency tests under the declared page-fault rule (1.45-2.83x), also with the index preloaded (post hoc). Faster and non-inferior together held in three of six tests, all on MS MARCO; on CQADupStack neither our system nor the selected libraries kept 99% by the held-out bound. The harness, frozen configurations and records are released. 

---
# MaxSim Is Not One Function: LIRK-Bench, a Benchmark of CPU Late-Interaction Kernels for ColBERT-Style Reranking 

**Authors**: Marko Sladojevic, Marko Arsenović  

**Link**: [PDF](https://arxiv.org/pdf/2612.13986)  

**Abstract**: Late-interaction (MaxSim) libraries for ColBERT-style reranking differ in normalization, clamping and padding, so a latency comparison without a correctness check compares different functions. We present LIRK-Bench (Late-Interaction Reranking Kernels), which checks each implementation against a float64 reference of its own scoring contract on rerank calls from the open-source code-search engine sweet-search and two BEIR datasets. It compares the engine's int4 kernel, sweet-maxsim, with NumPy, PyTorch, maxsim-cpu, NextPlaid and NumKong on five CPUs under a recorded freeze. The checks found two new defects, including invalid NumKong scores on Intel AMX CPUs, and confirmed a known one. Choices almost harmless on ColBERTv2 are costly on answerai-colbert-small, whose candidate scores lie close together: the int4 rule loses up to 21% of its nDCG@10, and NumKong reaches about half of its exact score. For ColBERTv2, a test fixed before the held-out runs (k = 100, margin 0.01 nDCG@10) found the int4 rule non-inferior to float32. With warm calls, sweet-maxsim was faster than the fastest exact float32-input library on the same decoded int4 data on fresh BEIR calls on four CPUs (PyTorch was faster on Intel) and 1.4-3.3x faster on previously examined coding-agent calls on all five. Code and raw results are released (doi:https://doi.org/10.5281/zenodo.24983320). 

---
# A Text-Attentive GCN for Scholarly Paper Recommendation on the AMiner Citation Network 

**Authors**: Naman Chawla, Rachna Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.13931)  

**Abstract**: Researchers struggle to find relevant papers in a fast-growing literature. Text and relational signals are common inputs to paper recommenders, and we describe a pipeline that combines both. Papers form a graph whose edges come from shared authors and citations, and each paper carries term frequencyinverse document frequency (TF-IDF) features of its abstract together with bibliographic metadata. A graph convolutional network (GCN) encodes the graph, a text attention branch re-weights abstract terms, and the two outputs are fused into a paper embedding. Because the corpus has no relevance judgements, the model is trained to predict cluster-derived pseudo-labels, and recommendations are ranked by cosine similarity between embeddings. On a random subset of the AMiner citation network, the model reaches 92.2% validation accuracy on the pseudo-label task. If a candidate is relevant if it is in the same cluster as the query, the rankings have a mean reciprocal rank (MRR) of 0.902, normalised discounted cumulative gain (NDCG) of 0.927 and an AUCROC of 0.882. These results indicate that the fused embedding preserves the topical structure of the corpus and facilitates accurate label-free retrieval. 

---
# Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec 

**Authors**: Zhe Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.13864)  

**Abstract**: Teams often tune the weight $\lambda$ of a diversity or calibration re-ranker on offline logs within a small accuracy budget. We check whether such choices keep the budget on KuaiRec's nearly fully observed matrix (1,411 users $\times$ 3,327 videos). For 14 recommenders combined with MMR or calibrated re-ranking, a predefined rule picks the $\lambda$ that maximizes diversity among liked items within a 2% loss of NDCG@10, and each choice is checked on held-out users (100 random splits). Weights chosen on other users' logs exceed the budget in 38% of checks and twice it in 23%, against 20% and 5% when chosen on fully observed feedback. Twofold excesses concentrate on calibrated re-ranking of the seven models trained on positive plays (56% against none). There the logs understate the accuracy cost, especially when re-ranking shifts lists toward longer videos; a duration-adjusted label lowers it only to 37% (against 4%). Uniform 1% subsamples show no median understatement but much noise: they rank base models well (Kendall's $\tau$ = 0.79 for NDCG; logs 0.36), yet misjudge the sign of a re-ranker's NDCG effect in 28% of comparisons. Ranking models rests on large differences; tuning $\lambda$ rests on far smaller ones. 

---
# DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation 

**Authors**: Renugadevi N, Vignesh Kumar Kembu, Antonino Nocera, Mitul Bhavesh Sheth, Vinod P  

**Link**: [PDF](https://arxiv.org/pdf/2612.15364)  

**Abstract**: Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metrics: retrieval rank, semantic divergence, attack success rate, and pairwise head-to-head Elo ratings. Evaluated across 400 query executions on an academic corpus with a 9.6% poison ratio, DP-RAG achieves a 91.5% mean Attack Success Rate(ASR), 100% top-k retrieval penetration, an average poison retrieval rank of 1.4, and a +202 Elo rating displacement toward compromised outputs. Cross-family validation yields a 90% success rate, confirming that document supply-chain poisoning represents a systematic, model-agnostic vulnerability across modern RAG deployments. 

---
# Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice 

**Authors**: Inhyuk Cho, Ji Yong Cho, Sungik Choi, Jaeyeon Kihm, Geon-Hyeong Kim, Jaeyoung Kim, Jihyuk Kim, Juyeon Kim, Yu Jin Kim, Moontae Lee, Joongbo Shin, June Yong Yang, Kanghoon Yoon, Daeseong Kim, Jimin Park, Kyungjae Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15137)  

**Abstract**: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners. 

---
# WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales 

**Authors**: Junjie Zhou, Ke Mei, Lei Li, Tianyi Wang, Qijie Wei, Guanyou He, Jinjing Huang, Chen Ling, Rihong Qiu, Feng Lin, Fengyun Rao, Jing Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15097)  

**Abstract**: In this report, we present WeMM-Embedding-Omni, a family of universal omnimodal embedding models that advances the WeMM-Embedding series across modalities, tasks, and scales. The family spans model sizes from 0.9B to 35B-A3B with flexible output dimensions and supports text, images, visual documents, standalone audio, and native audio--visual videos alongside arbitrarily interleaved inputs. All variants are trained through a three-stage pipeline combining large-scale omnimodal alignment and curated multi-teacher distillation with joint training that incorporates closed-set decision tasks into the same bi-encoder model. WeMM-Embedding-Omni achieves state-of-the-art performance across extensive public evaluations. Our 35B-A3B model reaches 65.4 on MMEB-v3, significantly surpassing all prior models, and even the 0.9B model exceeds most larger baselines. The family outperforms existing baselines by nearly 10 points on the MAEB audio and MVEB audio--visual video benchmarks, with joint audio--visual encoding consistently improving over visual-only representations. It also leads omnimodal models on MIEB-lite and MTEB retrieval, and shows solid generalization in our initial exploration of closed-set decision-making. On in-house tasks across real-world WeChat applications, the models deliver substantial gains over strong baselines. We release the model weights and code to facilitate future research. 

---
# LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation 

**Authors**: Yuanhe Guo, Yunkai Ji, Ninghao Lu, Liuyang Bai, Haoming Liu, Hongyi Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14821)  

**Abstract**: The rapid growth of LoRA adapters for text-to-image diffusion models has made them difficult to understand, evaluate, and search beyond thumbnails and accompanying documentation. We introduce LoRA Scope, a framework that represents each LoRA by what it changes: the CLIP-space difference between matched base and LoRA-adapted generations. It connects three complementary components via diagnostic prompts and generated images. LoUPE (LoRA Understanding through Prompt Exploration) constructs adapter-specific diagnostic prompts using LLM-guided exploration and VLM-guided refinement; the LoUPE Score measures the stability, precision, and strength of the induced changes and correlates with human judgments; and LoCAL (LoRA CLIP Aligner) aligns LoRA weight representations with CLIP embeddings of these prompts and LoRA-generated images through learned query adapters, enabling both text- and image-to-LoRA retrieval without query-time diffusion generation. On a large corpus of real-world LoRAs, LoRA Scope provides interpretable adapter characterization, human-aligned quality assessment, and scalable, metadata-free retrieval directly from LoRA weights. 

---
# FLEKHS: Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications 

**Authors**: Jyotishka Das, Francesca Bugiotti, Paul-Henry Courn{è}de  

**Link**: [PDF](https://arxiv.org/pdf/2612.14567)  

**Abstract**: We present FLEKHS, which harvests a knowledge base for clinical trial applications inside a MongoDB database without a large language model. Sensitive data never leave the server, and humans keep oversight, as clinical settings require. From collections that are flat, partly nested or fully nested, FLEKHS infers containment and associative relationships through heuristics and semantic similarity, and stores them as a pseudo-graph with an inference state that records every proposal and every human decision. The inference is explainable, and the user can change thresholds, edit relationships and re-infer before validating each step. Users can then use the validated knowledge base to convert a set of attributes and conditions into a MongoDB read-only query. 

---
# ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization 

**Authors**: Shiyuan Liu, Ao Sun, Beibei Hu, Xiaoyang Wang, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14550)  

**Abstract**: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on predicted complexity, and (3) a coherence-driven evidence optimization module that evaluates set-level quality beyond relevance and transforms fragmented evidence into a structured reasoning chain via targeted supplementation and pruning. On two legal RAG benchmarks, ALEX outperforms the best baseline by 8.95 and 5.49 percentage points in accuracy and by 8.97 and 7.67 percentage points in weighted F1, respectively. 

---
# Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models 

**Authors**: Riddhiman Sherlekar  

**Link**: [PDF](https://arxiv.org/pdf/2612.14284)  

**Abstract**: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied with XGBoost (0.33) and a raw layout-box count (0.37); a 3B zero-shot VLM scores 0.06 and runs about 280 times slower on a 139-page filing. In a pre-registered experiment we then measure how much text pdfplumber loses against a Docling reference checked on 30 sampled pages. Neither MSRI nor the human ratings predict it. Spearman's rho with 4-gram sequence loss is -0.22 for MSRI (95% CI -0.43 to -0.003; the upper bound reaches zero after a disclosed markup correction) and -0.06 for the human tiers. SEC 10-K filings, rated among the most complex, lose 2.5% to 7.4% of their word sequence; arXiv papers lose a median of 51%, mostly because on 32 of 47 the extractor drops the spaces between words, a failure found at every complexity tier. Since text lost at extraction never reaches the model, we argue that a router should choose the extraction path from a direct quality signal before it chooses between small and large language models. 

---
# BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection 

**Authors**: Xinlong Xu, Leiming Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14246)  

**Abstract**: Graph Retrieval-Augmented Generation (GraphRAG) can expose source text that was not itself ranked for query relevance. Prior attacks on conventional RAG target passage retrieval or answer generation, while attacks on GraphRAG typically target graph knowledge or reasoning. By formalizing GraphRAG retrieval as query-to-graph mapping, graph propagation, and graph-to-text projection, we identify a structural prompt-delivery vulnerability: the graph object that earns retrieval relevance need not be the text exposed to the large language model (LLM). The vulnerability allows query-aligned entries extracted from a routing block to gain graph access and propagate relevance, while projection returns their shared prompt-bearing document to the answer generator. To exploit this vulnerability, we design BadCarrier, a query-aware black-box document-injection attack that co-locates a query-aligned routing block and a prompt block in one document. Across Microsoft GraphRAG, HippoRAG 2, and PropRAG on HotpotQA and 2WikiMultiHopQA, BadCarrier elicits a harmless marker from GPT-4o-mini in 52.1-92.9% of answers, exceeding the strongest baseline by 3.8-45.8 percentage points. Against the graph-aware baseline, it gains 47.9-68.0 points while using 79.1-79.8% fewer words. Controlled ablations link graph entry, relevance transfer, and prompt exposure to distinct retrieval interfaces. 

---
# Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance 

**Authors**: Mark Nowak  

**Link**: [PDF](https://arxiv.org/pdf/2612.14018)  

**Abstract**: Restricted cash and voucher assistance delivered through retailers requires every item of each retailer's assortment to be mapped onto the programme's goods categories, repeatedly, at tens of thousands of items per retailer. Titles are multilingual and noisy, category lists differ between programmes, no labelled data exist in the target lists, and deployment is limited to CPU servers. We present catsort, a 118-million-parameter multilingual bi-encoder that scores titles against centred prototypes of textual category cards with a hubness correction, so a new catalogue needs one encoding pass and no retraining. It was trained on one million titles in 126 languages, labelled for GS1 GPC, UNSPSC, ISO 18245 merchant category codes and the Google Product Taxonomy by open-weight language-model judges. On 2,002-item gold sets it reaches accuracy@1 of 0.37, 0.34 and 0.34 for GPC, UNSPSC and MCC, and 0.32 on merchant Google labels; accuracy@5 is 0.50 to 0.64, and the quarter of answers with the largest margin reaches 0.53 to 0.68. Hubness correction raised zero-shot accuracy from 0.150 to 0.221, hard negatives gained nine times what 4.7 times more machine-translated data gained, filtering suspect labels hurt while correcting them helped, and rerankers lost 5.5 to 6.6 points under label noise. The 118 MB INT8 model runs at 60 to 120 titles per second per CPU core; we show how dynamic quantisation makes embeddings depend on batch composition and processor architecture, and how to contain both. Labels and gold sets come from language models; accuracy on an aid goods taxonomy is not yet measured. 

---
# Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents? 

**Authors**: Yi Lu, Jinglan Yang, Yuyi Ao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14010)  

**Abstract**: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evidence more precisely than fixed-creator optimization, yet whether continued creator evolution helps is task-dependent, and executor gains do not accelerate. Trajectory analysis further shows that effective creators build compact, measurement-centred harnesses but attribute edits only within individual rounds. These findings suggest that autonomous evolution of web search agents remains far from reliably achieving RHI. 

---
# Async Attention 

**Authors**: Jonas Knupp, Sohir Maskey, Philipp Scholl, Kristian Kersting  

**Link**: [PDF](https://arxiv.org/pdf/2612.13771)  

**Abstract**: Long-context LLM decoding is slow and memory-intensive since layers wait for attention to read a growing KV cache that fills scarce GPU memory. We introduce asynchronous attention (async attention), which delays the use of attention outputs to later steps, taking attention off the critical path. During decode, async attention can run in parallel with subsequent layers, be batched across adjacent tokens to share KV-cache reads, or run as sparse attention/retrieval on CPU over an offloaded KV cache / vector database, hiding its latency while keeping GPU memory usage constant. Prefill and sequence-parallel training are not sped up. We run controlled ablations at a scale of ~12B-parameter MoEs and ~3.5T training tokens. Average accuracy drops by 0.3 percentage points. In exchange, across context lengths of 128k-10M, async attention reduces the attention decode latency by 1.9-4.9x (dense on GPU), 3.3-7.5x (sparse on GPU), and at least 52-124x (sparse on CPU). 

---
