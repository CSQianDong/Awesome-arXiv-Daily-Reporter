# Design Patent Prior-Art Retrieval Grounded in Examiner Citations 

**Authors**: Youjin Jung, Noah Lee, Hyun-seok Min, Sungchul Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.18571)  

**Abstract**: In design patent practice, retrieving relevant prior art is critical yet labor-intensive, both for applicants assessing patentability before filing and for examiners searching for citable references. Existing retrieval paradigms are predominantly framed as re-identification (Re-ID), supervised by different views of the same patent and thus optimized for global visual similarity. Prior-art relevance, however, is a finer-grained relationship between distinct designs that share specific design features--one that global visual similarity alone cannot capture. To bridge this gap, we formally define the task of Design Patent Prior-Art Retrieval, which aims to rank prior patents by their likelihood of being cited as prior art in examiner assessments of patentability. To support this task, we introduce Rejected Design patent pairs in Office Action (ReD-OA), the first benchmark that pairs design patents using examiner citations in Office Actions issued by the United States Patent and Trademark Office (USPTO). Building on this benchmark, we evaluate a broad spectrum of retrieval approaches to characterize the difficulty of the task and establish strong reference points for future research. As the strongest approach, we design DALI (Design-Attribute Late Interaction), a training-free retriever that represents each design patent with token-level embeddings in both modalities: CLIP text-token embeddings of LLM-extracted design attributes and CLIP image-patch embeddings of its drawings. It scores candidates by fusing per-modality ColBERT-style MaxSim late interaction, enabling fine-grained, attribute-sensitive matching beyond global similarity. DALI ranks first in both the $§$102 and $§$103 rejection scenarios. Our analysis further shows that substantial headroom remains in examiner-citation prior-art retrieval, underscoring ReD-OA as a challenging and practically grounded benchmark. 

---
# Lost in the Expansion: Anchor-Guided Tuning for Expansion-Robust LLM Reranking 

**Authors**: Jiacheng Zhu, Bing Li, Chenfeifei Zhu, Junda Lu, Wei Cui, Jiawei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.18476)  

**Abstract**: Candidate expansion is widely assumed to improve generative listwise reranking by exposing more evidence. However, deeper candidate pools are not always beneficial since they may lose evidence already discovered from a shallow pool, a phenomenon we term lost in the expansion. We study this effect via a gain-harm decomposition of candidate expansion, in which gain denotes newly found evidence and harm denotes loss of existing evidence. Based on this, we propose AGLET, a plug-and-play tuning objective for generative listwise rerankers. AGLET is trained against a frozen shallow-pool anchor. It rewards improvements on expanded lists while penalizing evidence displacement, yet its inference-time input and output formats remain unchanged. Across diverse generative listwise rerankers spanning 4B and 7B models, AGLET delivers consistent ranking improvements across all evaluated models, with its advantage persisting stably even on deeper candidate pools. The analysis further shows that AGLET improves evidence retention while reducing harm, thereby enhancing both ranking quality and robustness against evidence displacement. Code is available at this https URL. 

---
# Recursive Dense Retrieval 

**Authors**: Justus-Jonas Erker, Indraneil Paul, Nishchay Yadav, Nils Reimers, Goran Glavaš, Iryna Gurevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.18472)  

**Abstract**: Recursive retrieval comes in several flavors: single-hop retrieval iteratively expands context around one concept, whereas multi-hop retrieval continues an evidence chain (depth) and/or searches for complementary evidence (width). Although every scenario requires, at each step, decisions on (i) what to search for next and (ii) how to organize the evidence gathered along the way, encoder training and inference remain largely scenario-specific. We introduce RDR, a recursive dense retrieval framework that unifies single- and multi-hop retrieval. At the core of RDR is an instruction-conditioned encoder trained to map a retrieval goal and observed artifacts into a dense next-step query. Repeated encoding and index lookups build a retrieval tree, and we produce readouts (i.e., evidence rankings) by aggregating evidence scores across the tree's nodes. Because the instruction is part of the embedded state, the same encoder can both refine single-hop queries and follow multi-hop evidence chains. We train RDR-8B on Recursive Retrieval Worlds (RRW), a 4.75M-sample dataset compiled from existing retrieval data, contextual transformations, constructed worlds, and recovery supervision. With a four-level retrieval tree of branching factor three, RDR reaches 80.14 and 25.28 Recall@5 on MuSiQue and BrowseComp+, outperforming state-of-the-art encoders and multi-hop retrievers on all four multi-hop benchmarks. In single-hop retrieval, RDR's tree-based readout improves the encoder's five-benchmark mean by 2.5 points, most on conversational retrieval (70.79 nDCG@10) and on multi-aspect reasoning queries, where it nearly closes the gap to the strongest reasoning retriever. On average, RDR outperforms the strongest evaluated baselines by 5.8 Recall@5 on multi-hop and 3.6 nDCG@10 on single-hop retrieval. We will publicly release RDR-8B, RRW data, and the evaluation code. 

---
# SnapIR: Capturing Web Search Over Time 

**Authors**: Jüri Keller, Alisa Rieger, Timo Breuer, Philipp Schaer  

**Link**: [PDF](https://arxiv.org/pdf/2612.18464)  

**Abstract**: Studying web search requires datasets that connect information needs, queries, search results, retrieved content, and relevance assessments. Longitudinal evaluations additionally require repeated observations to capture changes over time. Few datasets cover all these components, and redistribution is often constrained, which makes reuse difficult. We propose SnapIR, an open-source toolkit for collecting and assessing web search snapshots for single-snapshot and longitudinal studies. SnapIR covers the full pipeline from acquiring information needs, over topic and query generation, gathering search engine result pages and web page snapshots, up to relevance assessments through humans or Large Language Models (LLMs). We demonstrate its use through a longitudinal analysis covering 30 topics over three weeks, examining differences in search outputs between static topics and dynamic topics related to ongoing news events. The results indicate substantial differences in SERP components over time and across topic types. SnapIR substantially simplifies the creation of dynamic datasets and thereby supports empirical research on web search. 

---
# Temporal Dynamics of Topical Relevance 

**Authors**: Jüri Keller, Alisa Rieger, Timo Breuer, Ran Yu, Stefan Dietze, Philipp Schaer  

**Link**: [PDF](https://arxiv.org/pdf/2612.18447)  

**Abstract**: Information needs on dynamic topics, which require up-to-date answers, challenge information access systems. Static LLMs and search systems cannot keep pace with rapidly evolving information and relevance. Empirical evidence on temporal changes in relevance and how dynamic topics are handled by search engines is limited. We present a longitudinal study of human relevance assessments for web search results, retrieved for 20 dynamic and 10 stable topics at three points in time. We find that search engine result pages for dynamic topics change substantially more often than those for stable topics: after only one day, an average of 47.5\% of their results have been replaced. They also differ structurally, for example, only 27\% contain an AI Overview, compared with 73\% for stable topics. Human relevance assessments for dynamic topics are likewise less stable: 60\% of the assessed items change relevance grade at least once and show considerably lower inter-assessor agreement compared to static topics. Finally, synthetic relevance assessments from three LLMs do not reproduce the temporal label changes observed on human assessors, even when the underlying web pages change. Our findings show that relevance judgments for dynamic topics are often not temporally robust and that synthetic assessments do not capture this instability by default. Therefore, special care is required when assessing dynamic information needs. 

---
# CEMA: Cross-Entity Multimodal Alignment for Local-Life Note Retrieval at AMAP 

**Authors**: Yi Zou, Siyuan Wang, Zhuang Yan, Pengjie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18101)  

**Abstract**: On mobility and local-service platforms such as AMAP, user-generated photo-and-text notes, physical points of interest, or POIs, and in-store products reflect coupled facets of the same local-life intent. Yet existing retrieval routes separate multimodal content matching from geographic and collaborative signals, leaving these entities disconnected and failing to capture shared experiences across distinct venues or bridge note-to-note and POI-to-note queries. We present CEMA, short for Cross-Entity Multimodal Alignment, a two-stage framework that unifies notes, POIs, and auxiliary product semantics in a shared embedding space. Stage 1 adapts a vision-language backbone through six generative tasks linking note content, venue attributes, spatial cues, and product semantics. Stage 2 trains an independent shared encoder via weighted contrastive alignment over session note clicks, product clicks, and POI navigation paired with structured geographic and category negatives. Daily incremental offline encoding and precomputed neighbor lists enable millisecond identifier-based online retrieval over tens of millions of notes and POIs. Offline experiments across multiple model scales show that CEMA consistently outperforms lexical and pretrained multimodal baselines on both retrieval directions. In an AMAP production A/B test, CEMA delivers statistically significant lifts of 2.94% in card PV_CTR, 2.25% in card UV_CTR, and 2.51% in card clicks per user while improving feed novelty, and has served full production traffic across AMAP homepage discovery feeds for the past three months. 

---
# Code$\times$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collaborative Signals 

**Authors**: Shuaishuai Zu, Jihao Zhao, Biao Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.18091)  

**Abstract**: Programming Knowledge Tracing (PKT) aims to predict students' performance for given programming questions based on their historical code submission trajectories. Recently, PKT studies have incorporated Large Language Models (LLMs) for extracting code's semantic information and understanding students' behavioral patterns. However, these methods often overlook the explicit refinement in iterative submissions and fail to effectively fuse implicit collaborative behavioral signals learned by ID embeddings. To bridge this gap, we propose Code$\times$KT, a unified framework that synergistically combines the strengths of LLMs in encoding Code semantic information and conventional KT methods in capturing collaborative signals. Specifically, we first propose a Dynamic Code Warping (DCW) metric to quantify semantic distance between adjacent code submissions. Next, building on this metric, a token reweighting module is developed to amplify meaningful "delta" information under the guidance of our designed DCW-based regularization loss. Then, to incorporate implicit collaborative signals encoded in ID embeddings, we propose a Question-Aware Rotary Position Embedding (QRoPE) mechanism that directly injects these signals into downstream attention computation. We theoretically reveal the desirable properties of DCW and QRoPE, and prove the effectiveness of the DCW-based regularization loss via gradient analysis. Experimental results on four real-world datasets show that Code$\times$KT enables four mainstream KT models to achieve new state-of-the-art performance. 

---
# FedHyperM: Modality-Sensitive Federated Hypergraph Learning for Heterogeneous Multimodal Edge Intelligence 

**Authors**: Qibin Zhou, Jianqi Shi, Boon Xian Chai, Rifai Chai, Xin Li, Di Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.17887)  

**Abstract**: Federated learning enables edge devices to collaboratively train models in edge-cloud environments without sharing raw sensor data. In practical edge deployments, however, devices often have access to different subsets of modalities due to hardware heterogeneity, varying sensing conditions, or temporary sensor failures. Such modality heterogeneity makes conventional federated aggregation unreliable, as parameters learned from different modality evidence may not be directly comparable. Meanwhile, this setting also raises privacy concerns, since image, depth, and signal data may reveal sensitive user or environmental information. To address these challenges, we propose FedHyperM, a privacy-preserving federated multimodal learning framework for edge devices. FedHyperM performs hypergraph-based multimodal prediction by treating modality-specific features as nodes and adaptively constructing hyperedges to capture high-order correlations among multimodal features. On the cloud server, FedHyperM further introduces modality-sensitive aggregation (MSA), which uses the minimum edit distance (MinED) between available modality names to weight uploaded hypergraph learning parameters during aggregation. Experiments on the UR-FALL dataset under different modality existence rate (MER) settings demonstrate that FedHyperM consistently outperforms representative federated multimodal baselines, including FedAvg, FedCor, FedProx, AutoFed, and FedInMM. Compared with the five baselines, FedHyperM improves average accuracy by 3.64% to 22.33% and average F1-score by 2.91% to 26.82%. 

---
# Recovering Affective Signals in Baroque Opera: A Comparative Evaluation of Human and LLM Annotation 

**Authors**: Carlos Vaquero Patricio, Álvaro Torrente  

**Link**: [PDF](https://arxiv.org/pdf/2612.17787)  

**Abstract**: We investigate whether affective annotations of 18th-century opera aria texts can be predicted from symbolic musical features beyond chance-level. Leveraging the Metastasian repertoire, in which single libretti were set by dozens of composers, we analyse 1,668 distinct musical settings across 85 aria texts. Evaluating 19 conditions, we contrast human expert annotations against zero-shot LLM labelling (Gemma 3, Phi-4) over three label space types: human-defined, historically motivated (Descartes' taxonomy of passions), and LLM-proposed. Classification skill is assessed using symbolic music features under aria-grouped cross-validation, normalised against a stratified dummy baseline. While human schemes yield statistically significant but modest predictive signal (skill=0.024-0.045), Gemma 3 re-annotation more than doubles this performance. Notably, the best-performing conditions across historically motivated and LLM-proposed taxonomies achieve skill comparable to human schemes, suggesting that composers' choices reflect textual affect under multiple taxonomy designs with capable annotation. Negative silhouette coefficients across all conditions indicate that affective categories do not form geometrically coherent clusters, suggesting that Baroque composers realised the same affect through musically heterogeneous strategies. However, the significant recovery of text-derived labels indicates that affective distinctions encoded in Metastasio's aria texts remain detectable across diverse musical settings despite compositional variance. 

---
# Fix the Code, Tune the Gain: A Gain--Shape Family for Embedding Quantization 

**Authors**: Mariano Tepper, Tommaso Teofili, Thomas Veasey  

**Link**: [PDF](https://arxiv.org/pdf/2612.17676)  

**Abstract**: Gain-shape quantizers compress an embedding into a discrete code for its direction and a scalar gain for its magnitude. Existing methods fix the gain in advance, with arguments about the reconstruction: the projection gain minimizes the mean-squared reconstruction error, the stored norm preserves the vector's length, and the unbiased gain of DRIVE and RaBitQ removes the bias of inner-product estimates. None of these criteria targets recall, the quantity that matters in retrieval. We show that these gains are members of a single one-parameter family, obtained by minimizing an anisotropic loss whose weight $\lambda\in[0,1]$ trades the error parallel to the vector against the orthogonal error. For every $\lambda$, the best code is the same: the cosine-optimal code that RaBitQ already uses. RaBitQ's quantizer is therefore the $\lambda \to 0$ end of the family, the projection gain is the $\lambda = 1$ end, and the stored norm lies between them. Because the code does not depend on $\lambda$, it can be computed once and the gain moved along the family afterwards. The same family describes Lucene's Optimized Scalar Quantizer (OSQ), which minimizes the same loss but ties its rounding thresholds to its scale, so that changing $\lambda$ moves its code as well as its gain. On 16 embedding datasets of the VIBE benchmark, with up to 21 million vectors, fixing the code and tuning the gain matches OSQ at one bit and is ahead of it at two bits on all 16 datasets, by $1.6$ points of recall@10 on average (significantly on 14). Most datasets prefer gains near the unbiased gain, which RaBitQ uses, but at one bit several prefer a gain between the unbiased and the stored-norm gains, which beats RaBitQ's gain by up to $1.9$ points and every gain used in the literature by up to $1.5$. 

---
# Configuring Project-then-Quantize Embedding Compression: An Exact Distortion-Rate Law and Recall Prediction 

**Authors**: Mariano Tepper, Tommaso Teofili, Thomas Veasey  

**Link**: [PDF](https://arxiv.org/pdf/2612.17664)  

**Abstract**: Embeddings for vector search are often compressed by projecting them onto a principal subspace, rotating, and quantizing each coordinate with a few bits. In deployments, the number of dimensions, the bits per dimension, the subspace, and the number of candidates to rerank are set by rules of thumb; in published evaluations, by sweeping configurations and measuring recall on each, which requires encoding the database once per configuration. We show that, averaged over a random rotation, the reconstruction error of every such encoder is exactly $2(1 - \bar{\rho}) + \bar{\rho}\,c$ for any data, where $\bar{\rho}$ is the average norm of the projected data and $c$ depends only on the codebook through its dimension and bitrate. For a principal subspace, the spectrum gives $\bar{\rho}$ up to a small remainder, so one eigendecomposition predicts the distortion of every configuration, with a median error of $0.3\%$ on sixteen embedding datasets and no fitted parameter, and orders the configurations by recall. For every bitrate and codebook, PCA minimizes the distortion among all subspaces up to a gap that is computable before quantizing ($0.3\%$ of the distortion in the median configuration). Finally, we step from distortion to retrieval: from the exact distribution of each candidate's score error, we derive a training-free recall estimator. Its estimates are within $0.6$ percentage points of the measured recall on average, in configurations with a recall of at least $80\%$. This accuracy makes it possible to find the smallest configuration, in code bits, that reaches a target recall from a small sample of queries and without quantizing the database. 

---
# Factorizing Sequences for Generative Recommendation 

**Authors**: Ahmad Bin Rabiah, Xiangyi Chen, Julian McAuley  

**Link**: [PDF](https://arxiv.org/pdf/2612.17611)  

**Abstract**: A user who buys a camp stove often buys a pot next, yet a typical generative recommender trained on such purchases can still recommend other stoves. The recommender fails because the semantic ID (SID) it generates for each item is fixed from that item's content before training, so items that could substitute for each other share an SID prefix. To change which items share a prefix, interaction sequences must shape the SID of the generated item, and even then a shared prefix is symmetric and cannot record which item comes next. We therefore introduce PAIR, which factorizes the sequence. Which items are used together shapes the SID, and which item comes next shapes the ranking. The tokenizer of PAIR, PairCode, gives items used together the same first token, learned from consecutive pairs counted in either order. PAIR then re-ranks the decoded candidates with the direction of those pairs. Because the first token pools evidence across the items that share it, older history items can be represented by their first token alone, which further improves accuracy. On three datasets, PAIR improves NDCG@10 by 5.0% to 15.1% over the strongest baseline, with the largest gains on rare items. 

---
# MaLaCo: Masked Latent Completion for Efficient Generative Recommendation 

**Authors**: Meysam Alishahi, Daniel Varivoda, Jayant Sachdev, Hasan Pourmahmoodaghababa, Kaiyi Zhang, Yogananda Domlur Seetharama, Siddharth Pratap Singh, Chittaranjan Tripathy  

**Link**: [PDF](https://arxiv.org/pdf/2612.17464)  

**Abstract**: Semantic-ID (SID) recommenders retrieve items by generating short discrete identifiers, but masked-diffusion decoding repeatedly processes every beam hypothesis through the full history backbone. We introduce masked latent completion (MaLaCo), which factorizes retrieval into a single bidirectional history-completion pass followed by trie-constrained SID generation with a small autoregressive head. Beam-dependent computation is therefore confined to the head. On one A100, at beam width 50, MaLaCo reduces amortized generation cost from $13.097$ to $0.526$ ms/query at batch $20$ ($24.9 \times $) and single-request latency from $24.453$ to $9.984$ ms ($2.4 \times $), despite a higher total parameter count relative to LLaDA-Rec, a leading generative retrieval baseline. Across four datasets, MaLaCo improves Recall@$k$ over LLaDA-Rec at every reported cutoff \(k\geq10\), with larger gains at deeper cutoffs. It trades Recall@1 for stronger deep recall on Industrial & Scientific, Musical Instruments, and Video Games, while also improving Recall@1 on Arts, Crafts & Sewing. We further introduce a collision-aware SID construction pipeline combining balanced residual quantization, last-level deduplication, learned candidate refinement, and catalog-level assignment. Across all four catalogs, it reduces the excess-collision rate from \(18.12\%\)--\(31.04\%\) to at most \(0.0122\%\). On an item-arrival partition of Arts, the method inserts the newest quarter of the catalog without changing existing identifiers or introducing new collisions. After recommender retraining, the extended vocabulary obtains \(0.04526\) Recall@10 versus \(0.04598\) after complete vocabulary refitting, a $1.6\%$ relative shortfall. Together, these results position MaLaCo as an efficient, high-recall candidate generator with collision-aware and stably extensible semantic identifiers. 

---
# Deep Learning-Based Detection of Prompt Injection Attacks in Turkish Inputs 

**Authors**: Sule Yilmaz, Ahmet Faruk Bilgin, Berkay Ozcam, Muhammed Ali Aydin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17434)  

**Abstract**: Large Language Models (LLMs) are increasingly deployed across critical domains such as software development, education, healthcare, finance, and cybersecurity. However, their rapid adoption has introduced novel security risks, particularly prompt injection attacks, in which adversarial inputs are used to manipulate system instructions and bypass safety mechanisms. While existing detection studies have predominantly focused on English-language datasets, Turkish-language cybersecurity resources remain scarce, and direct translation methods often compromise the semantic integrity of technical terminology in morphologically rich languages such as Turkish. To address these gaps, this study proposes a data-driven detection methodology that evaluates seven model configurations. These configurations combine TF-IDF and BERT-based vectorization strategies with classical classifiers (Logistic Regression, XGBoost, CatBoost) as well as a fine-tuned Transformer model for detecting prompt injection attacks in Turkish natural language inputs. A hybrid Turkish dataset consisting of 3,096 samples, comprising 1,570 malicious and 1,526 benign prompts, was constructed by combining open-source datasets, platform-based web scraping from Reddit and Discord, and synthetic generation methods. To mitigate semantic degradation during translation, a novel technical term masking algorithm was developed, which identifies cybersecurity-specific terms and preserves them through controlled substitution prior to multilingual translation. The fine-tuned BERTurk (dbmdz/bert-base-turkish-cased) model achieved a mean accuracy of 95.57% and a mean F1-score of 95.59% under 5-fold cross-validation, consistent with the 95.37% F1-score obtained on the held-out test set. 

---
# An Empirical Study of Intersectional Fairness and Bias Mitigation in Job Recommendation Systems 

**Authors**: Resmin Hossain, Stefania Zourlidou, Tai Le Quy, Frank Hopfgartner  

**Link**: [PDF](https://arxiv.org/pdf/2612.17352)  

**Abstract**: As automated job recommendation systems are increasingly adopted in recruitment processes, ensuring fair decision-making across diverse demographic groups has become a critical challenge. Existing research on fairness in job recommendation mainly focuses on single protected attributes, while often overlooking intersectional bias. This paper investigates intersectional fairness in transformer-based job recommendation systems using a recruitment dataset containing multiple demographic attributes, including gender, race, age group, and experience level. Fairness is evaluated using demographic parity, conditional demographic parity, and equal opportunity measures. In addition, several bias mitigation strategies are comparatively analyzed. Experimental results reveal that models appearing fair for individual protected attributes may still exhibit significant unfairness across intersectional demographic groups. Furthermore, while all investigated bias mitigation strategies improve fairness to varying degrees, category-aware pre-processing achieves the most consistent improvements across multiple fairness measures. 

---
# User Satisfaction with a Production-Grade Generative AI Copilot in Well Construction: Evidence from a PLS-SEM Field Study 

**Authors**: Claudio Benevenuto de Campos Lima, Antorweep Chakravorty, Arild Normann Nystad, Diogo Melo Paes, Marcelo Nogueira Grimberg, Vitor Brandão Sabbagh, Anderson Rapello dos Santos, Felipe Lima de Oliveira, Antonio Carlos da Silva, Claudia Evelyn Escobar Montecino  

**Link**: [PDF](https://arxiv.org/pdf/2612.18750)  

**Abstract**: This paper presents a field-based, cross-sectional statistical evaluation of user satisfaction with Cortex, a generative AI copilot deployed in well construction activities at Petrobras. Although large language models and retrieval-augmented generation (RAG) architectures are expanding in industrial environments, empirical evidence regarding the factors associated with user satisfaction in production-grade enterprise settings remains limited. Based on a structured survey of actual users (n = XXX), the study evaluates a structural model examining the relationships among prior use of AI tools, AI literacy, usability, response quality, benefits, and overall satisfaction. The analysis was conducted using partial least squares structural equation modeling (PLS-SEM), including measurement model assessment and bootstrapping with 5000 resamples. The measurement model met standard criteria for internal consistency, convergent validity, and discriminant validity. Eight of thirteen hypothesized relationships were supported. The strongest direct relationship was observed between response quality and perceived benefits ($\beta = 0.619$; $p < 0.001$), while perceived benefits showed the strongest direct association with satisfaction ($\beta = 0.394$; $p < 0.001$). Usability also exhibited substantial total associations with both benefits and overall satisfaction through indirect pathways. The model accounted for 71.6% of the variance in satisfaction ($R^2 = 0.716$) and demonstrated substantial in-sample predictive relevance ($Q^2 = 0.696$). The findings suggest that satisfaction is less associated with prior AI exposure and more with how usability and response quality translate into perceived gains in daily work. Implications for training, system design, and governance are discussed. 

---
# ADMIT: Support-Gated Memory-Write Admission for Document QA Agents 

**Authors**: Joongmin Shin, Gyuho Shim, Hyeonseok Moon, Jaehyung Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.18217)  

**Abstract**: Document QA agents may reuse unverified intermediate answers in later retrieval and synthesis before checking the final answer. We formalize evidence-based storage decisions as Evidence-Constrained Memory Admission (ECMA) and propose ADMIT to separate answer delivery from automatic reuse. ADMIT checks whether each proposed value appears in reader-visible text and permits at most one reread per proposed write. Values failing this check after rereading are withheld from reusable memory, while original answers remain available as tentative outputs. Across three representative agent designs, ADMIT reduces lexical contamination from 13.67% to zero and scores 5.56 pp above an answer-refusal policy with the same zero contamination under a substring-based metric. In controlled downstream QA tests, evidence-based selection yields mean score gains of 3.50 pp over continued storage and 3.33 pp over randomly withholding the same number of writes. With admission unchanged, source excerpts and retries after initial refusals improve base ADMIT's score by 5.86 and 1.11 pp on average, respectively, in separate tests. The rule transfers across eighteen retrieval and document-processing pipelines and five dataset settings while maintaining zero lexical contamination. These results show ADMIT's potential as an agent memory admission system that preserves tentative answers, controls reuse, and supports downstream QA improvements and practical extensions. 

---
# Gleaner: A Searchable Catalogue of What a Large AI-Written Proof Leaves Behind 

**Authors**: Keyao Shen, Junzhe Shi, Yuan Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18066)  

**Abstract**: Artificial intelligence (AI) systems can now produce mathematical proofs millions of lines long, consuming substantial computational resources and energy. When the knowledge generated along the way remains inaccessible, future research risks wasting energy by repeating work that has already been done. The proof of the Riemann Hypothesis released in November 2026, written as code that the program Lean checks, illustrates this challenge: its first release contains 17.4 million lines and about 825,000 theorems, without source comments or a searchable index. We estimate that producing it used up to the annual electricity of about 160 US households. We introduce Gleaner, an open-source framework and release procedure that turns large AI-generated formal artifacts into searchable catalogues. Gleaner combines dependency analysis, the proof checker and language models to record what each theorem states, what its reuse requires, whether existing mathematical libraries already have it, and which applied fields rely on it. Releasers run it once; researchers and their AI assistants search the catalogue and reuse theorems with their proofs. Applied to the Riemann Hypothesis proof, Gleaner catalogues over 81,000 theorems, most of which can be taken out with their proofs. For the facts that 30 applied fields rely on, it reports whether the proof holds each one, and it finds some stated in full, such as Hadamard's inequality, used in post-quantum cryptography. With the catalogue, AI agents find most of the theorems they are asked for, more often than from the source with a search tool. By making knowledge recovery part of releasing AI-generated research, Gleaner aims to reduce redundant computation and turn individual scientific discoveries into cumulative knowledge for human researchers and future AI systems. 

---
# Label-Free Corrections for Embedding Routers and Decision Models 

**Authors**: Benjamin Jacob Bodner  

**Link**: [PDF](https://arxiv.org/pdf/2612.17661)  

**Abstract**: Embedding routers send each query to the closest option, and a few options win far more often than they should. Label-free corrections re-score the options from a bank of past queries and need no labels at serving time. We test them in a pre-registered study of four intent datasets and eight encoders, extended post hoc, on development splits, to 29 later models that include LLM decision models. Without a prior, kNN smoothing added about 6 points for open encoders, and test-time template adjustment (T3A) about 8 (both exploratory). Within a dataset, the gain grew with the number of options, as pre-registered, and roughly in step with the raw router's error (post hoc). Balancing corrections, which even out how often each option is picked, backfire on skewed traffic: in a controlled study, Sinkhorn lost about 19 points once the busiest intent drew 16-27 times the mean share. Given the traffic prior as its target, it kept gaining at every skew level (exploratory). Most pre-registered predictions about hubs themselves failed. When the prior is unknown, subtracting the mean query embedding is the conservative default, though it too loses under strong skew. Code and results: this https URL 

---
# ObjBridge: Bridging Object-Level Language-3D Models to Text-to-Scene Retrieval 

**Authors**: Tengjia Kang, Fanghui Sun, Jilong Zhang, He Hao, Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.17656)  

**Abstract**: We describe ObjBridge, a training-free framework designed to bridge object-level language-3D models to text-to-3D scene retrieval (T3SR). Although pretrained language-3D models provide strong text-object correspondence, directly applying them to scene retrieval is nontrivial because their object-centric representations operate at a different granularity from scene-level retrieval and cannot capture holistic scene relevance alone. Existing T3SR methods mainly rely on global text-scene matching, leaving fine-grained object evidence only implicitly represented. To bridge this gap, we introduce an object-to-scene evidence lifting mechanism that transforms the strongest language-object correspondences from complementary context-preserving and target-focused query views into scene-level relevance. The resulting localized evidence is then integrated with holistic global retrieval scores over the complete gallery, enabling object-centric foundation-model knowledge to refine scene retrieval without retraining. With seven global retrievers and two text encoders, ObjBridge improves Rsum in all 56 reported settings, raising the macro average from 66.37 to 84.56. Object-level foundation-model features provide complementary evidence across the evaluated retrievers. 

---
# Luxical 2.0: Upgraded Lexical-Dense Embeddings 

**Authors**: DatologyAI Team, Luke Merrick, Troy Dutton, Anshuman Suri  

**Link**: [PDF](https://arxiv.org/pdf/2612.17639)  

**Abstract**: The release of Luxical introduced general-purpose lexical-dense text embedding models lightweight enough to run on commodity CPUs. Luxical showed that the flexibility of pretrained embeddings can be paired with the speed of lexical bag-of-ngrams models, and that distillation can transfer the semantic priors from large transformer embedding models to students operating on dramatically different featurizations of text. With Luxical 2.0 we upgrade the Luxical approach along three distinct axes -- software, architecture, and training -- and release a new open-weights model, Luxical-Two, generalized beyond the English-only domain of Luxical-One. On the software side, the luxical 2.0 release moves the stack onto a single PyTorch runtime for simpler checkpointing and native GPU support, while faster subword tokenization increases end-to-end CPU throughput by over 60%. On the architecture side, we introduce frequency-aware block-sparse n-gram embedding tables that more effectively allocate a fixed parameter budget -- assigning wider vectors to frequent n-grams while keeping co-occurring features separated before the dense network -- and tune the model's core shape parameters to substantially improve downstream quality. On the training side, we broaden the training data distribution across multilingual prose, source code, and technical text while ensembling four complementary teacher models for a higher-quality distillation signal. All code and model weights -- including luxical 2.0, Luxical-Two, and a fine-tuned programming language identification classifier -- are released under the Apache-2.0 license.
Embedding Model: this https URL
Code LangID Classifier: this https URL
Code: this https URL 

---
# SEISMOS: A Statistical Signal Detection Framework for Semantic Chunking 

**Authors**: Ishtiak Mahmud Saad, Mominul Islam, Shahriyar Zaman Ridoy, Md Manjurul Ahsan, Azmine Toushik Wasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17483)  

**Abstract**: Chunking is a hidden bottleneck in dense retrieval and retrieval-augmented generation (RAG): it determines the units that can be indexed, retrieved, and used as evidence. Yet most systems still segment documents with fixed token windows or globally thresholded similarity drops, treating chunking as an engineering heuristic rather than a statistical decision. We propose SEISMOS, a statistical signal detection framework for semantic chunking. SEISMOS models consecutive sentence-embedding cosine similarities as a document-level signal and derives boundary decisions from the null hypothesis of no semantic transition. Across four development BEIR corpora, we establish three corpus-invariant properties: bimodal document structure, rapid survival decay of shallow local minima, and positive lag-1 autocorrelation. These properties show that boundaries should be detected by variance-normalized deviations, not by document means or global thresholds. Accounting for autocorrelation yields a normalized discrete Laplacian detector with a single interpretable decision rule. On five BEIR benchmarks, SEISMOS consistently improves over fixed-length, recursive, and production semantic chunking baselines under one fixed configuration, and transfers without retuning to a held-out TREC-COVID corpus. It remains competitive with strong fixed-length chunking on long-document (DAPR, ConTEB) and multilingual (MIRACL) retrieval across four encoders, and in end-to-end RAG on LongBench it retrieves better-ranked evidence and yields more faithful answers at 15-23x lower preprocessing cost than production semantic chunkers. Our results suggest that the boundaries needed for effective retrieval are already encoded in embedding-similarity signals, and that principled, efficient, LLM-free chunking can be obtained by detecting them statistically. Project page: this https URL 

---
# CARE-PIC: Context-Adaptive Reuse Engine for Position-Independent KV Caching 

**Authors**: Ebod Shojaei, Adil Nadeem, Zhi-Qi Cheng, John C.S. Liu, Xutong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17357)  

**Abstract**: Position-independent caching (PIC) accelerates large language model serving by compiling reusable context chunks once and assembling their key-value (KV) caches on demand. This suits retrieval-augmented generation, where requests reuse overlapping documents in different orders. However, PIC introduces context staleness: independently compiled chunks encode local positions, so linked caches suffer positional misalignment and repeated position-zero attention sinks. Prior link-time repair engines differ only in which tokens they recompute, yet all assemble every cached chunk regardless of relevance to the query. A request therefore retains context the model does not need: in our workloads, 74-94% of chunks are irrelevant to the query. Repair cannot remove this dilution, the spread of attention over keys the query does not need, and full assembly pins resident KV at the full context size. We propose CARE-PIC (Context-Adaptive Reuse Engine for Position-Independent Caching), a link-time engine that decides which cached chunks to reuse before repairing them. At the coarse chunk level, it ranks cached chunks against the query with a lightweight encoder and keeps the highest-ranked whole chunks within a token budget, in their original order. At the fine-grained token level, it repairs only the survivors, recomputing their leading tokens under correct global positions. Resident KV and downstream attention then scale with the retained chunks, not the full context. CARE-PIC preserves 94.6% of full-recompute QA-F1 at a 4.25x time-to-first-token (TTFT) speedup and 40.5% of full-context KV across four question-answering workloads and three models. Relative to EPIC-128, the strongest repair-only baseline, it cuts TTFT by 25% with less than half the resident KV at matched quality, and a matched random control attributes +9.18 QA-F1 points to relevance ranking, not to shortening the context. 

---
