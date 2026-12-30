# Evaluation Targets, Source Composition, and Candidate Limits in FEVER Retrieval 

**Authors**: Takahiro Tsuchiya  

**Link**: [PDF](https://arxiv.org/pdf/2612.46836)  

**Abstract**: When a retrieval system misses evidence, how often can a better ranking help? We evaluate BM25 and MiniLM on FEVER, counting a claim as a success if the top five text windows cover every sentence in at least one annotated evidence set. Across 109,810 training claims with evidence, MiniLM succeeds on 2,478 more claims than BM25. Its advantage comes entirely from the largest group of claims linked by shared pages or repeated text. MiniLM leads by 2,784 claims in that group, while BM25 leads by 306 elsewhere. Combining the two top-50 lists by reciprocal rank fusion yields 9,418 new successes but loses 3,478 relative to BM25. We derive the range of weights for which every window retrieved by both systems outranks every window retrieved by only one. Within this range, 1,972 of the losses are unavoidable. On 13,332 development claims with evidence, reranking the first 50 fused candidates with a cross-encoder raises the number of successes from 5,705 to 7,924. Of the 5,408 remaining failures, at most 718 can be corrected by reranking the same 50 candidates. Restoring discarded candidates could resolve another 547. For the remaining 4,143, even the best five windows from the combined lists cannot supply a complete evidence set. 

---
# A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity 

**Authors**: Phuong-Giang Vu, Hieu T. Nguyen, Phuong Le-Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.46741)  

**Abstract**: Data sparsity is a major challenge for e-commerce recommender systems, particularly for users with short interaction histories and for long-tail items. Its effects on different algorithm families in implicit-feedback Top-$K$ ranking are not fully understood. We benchmark seven methods, namely the Vector Space Model (VSM), item-based $k$-nearest neighbors (ItemKNN), Bayesian Personalized Ranking matrix factorization (BPR-MF), Neural Matrix Factorization (NeuMF), Light Graph Convolution Network (LightGCN), Self-Attentive Sequential Recommendation (SASRec), and a Two-Tower model, against Random and Most Popular (MostPop) baselines on the Amazon Reviews'23 and H\&M Personalized Fashion Recommendations datasets. Controlled sparsification varies the average number of interactions per user (AIU) in the training data while the users, items, and test set stay fixed. We evaluate Recall and normalized discounted cumulative gain (nDCG) overall and by user activity, item popularity, and interaction imbalance. Most methods improve as data become denser, but by very different amounts. NeuMF, MostPop, and VSM perform relatively well on very sparse data yet improve slowly. At AIU 9 and above, SASRec and LightGCN are the most accurate; SASRec leads on dense data and remains above average on sparse data. NeuMF and SASRec do well for users with very short histories, whereas VSM and ItemKNN are more effective for long-tail items. Imbalanced item interactions can lower performance on less popular items. No algorithm is best in all conditions, so model selection should consider sparsity and the recommendation objective. 

---
# The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports 

**Authors**: Fabiano C. Rocha  

**Link**: [PDF](https://arxiv.org/pdf/2612.46721)  

**Abstract**: Vast intelligence archives make analogical recall a hard problem for both humans and machines. Humans tend to retrieve cases by superficial features instead of relational structures like modus operandi (MO). This paper presents a two-stage pipeline, modeled on MAC/FAC, over a synthetic criminal intelligence corpus, and tests whether machines perpetuate that human bias and whether LLMs can recover structural matches. Embedding search retrieves 20 candidates, and a local LLM re-ranks them by shared MO steps. Each of 10 target reports has planted surface and structural matches, so ranks are checked against known answers. At stage 1, surface matches outranked structural ones in all 10 targets, and 2 structural matches never reached the LLM. Stage 2 placed 7 of the remaining 8 in the top 7 shown to the analyst; embedding search alone would have placed only 3 of 10 there. An analogy lost at retrieval cannot be rescued later; therefore, tools that retrieve cases by embedding search, including retrieval-augmented generation (RAG) systems, should not rely solely on this technique. 

---
# CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval 

**Authors**: Sebastian Erhardt  

**Link**: [PDF](https://arxiv.org/pdf/2612.46667)  

**Abstract**: Industry codes miss most economically comparable companies: in US SEC filings, 66.5% of board-selected compensation peers and 56.4% of M&A fairness-opinion peers cross four-digit SIC boundaries. We introduce CompanySim, an open-weight 8B embedding model for comparable-company retrieval trained solely on public data: compensation peers, short and long company descriptions in English and German, and industry classifications. Fine-tuning on industry codes alone triggers what we call the Taxonomy Trap: classification rises, but cross-industry peer retrieval, German-English transfer, and market alignment fall below the base model. Joint training across all signals avoids this trade-off. On held-out US firms, CompanySim lifts compensation-peer NDCG@10 from 21.9% to 35.5% and beats Hoberg-Phillips ETNIC-3 and OpenAI's text-embedding-3-large on audited M&A peers, factor-adjusted return comovement, institutional co-holdings, and cross-sectional EV/Sales explanatory power. These retrospective market gains persist when peer labels are restricted to pre-2021 filings. Outside static public-filing networks, CompanySim generalizes to peer recovery and return comovement for post-2020 US IPOs and to German-language descriptions of private equity portfolio companies. 

---
# PECO ontology for food safety domain applied in systems automating systematic literature reviews 

**Authors**: Radosław Pytlak, Barbara Bukhvalova, Bartłomiej Fajdek, Danica Grahek-Ogden, Marek Łatuszko, Jacek Postupolski, Anna Wróblewska  

**Link**: [PDF](https://arxiv.org/pdf/2612.46613)  

**Abstract**: Systematic literature reviews (SLRs) are widely used in human health research. The reviews aim to systematize medical knowledge by formulating specific questions related to human health, identifying literature sources related to these questions, and then synthesizing the collected materials. One of the most important elements of the procedure is the skilful asking of a question that triggers the literature search process and ensures that appropriate sources are found in bibliographic databases that provide an answer to the question. This work focuses on procedures and related tools that facilitate appropriate querying of bibliographic databases. For this purpose, an ontology was built, the concepts of which represent the essential elements of well-formulated questions in systematic literature reviews. It turned out that questions to bibliographic databases given in the form of key expressions connected with logical operators should be structured. This work focuses on one such formalism called PECO in which P represents Population, E Exposure, C Comparison / Control, and O Outcomes. For the PECO framework, an ontology related to the food safety domain is presented, which together with the proposed application, allow for assigning ontological terms identified in a question to one of the categories of PECO formalism. 

---
# PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings 

**Authors**: Sebastian Erhardt  

**Link**: [PDF](https://arxiv.org/pdf/2612.46361)  

**Abstract**: PatentSim, a general-purpose 8-billion-parameter embedding model adapted with examiner X and Y citations, outperforms dedicated patent encoders on held-out prior-art retrieval and the public PaECTER index across the global archive of 74.2 million English patent families. Adaptation uses LoRA on English titles and abstracts. On a held-out benchmark of 500,000 families, compact 1,024-dimensional PatentSim vectors find a cited family within the top 22 results for 90% of queries; the strongest patent encoder needs 47. In the global archive, PatentSim places a cited family in the top 20 for 41.5% of queries, against 32.2% for the public PaECTER index and 19.9% for untuned BM25. On the independent DAPFAM benchmark, it ranks cited families higher than all external baselines, although PatEmbed-large recovers more of them within the top 500. Benchmark, code, and adapter weights are openly released. 

---
# ColdCast: Building and Operating a Generative Audience Index for Cold-Start Commerce Videos 

**Authors**: Ling Li, Liu Chenxu, Chi Zhang, Yusi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46318)  

**Abstract**: A new commerce video needs an audience before it can collect feedback. We present ColdCast, a deployed system that predicts audiences from video transcripts, product details and any early interactions. A language model generates audience codes for a requested behaviour. We invert these predictions hourly so requests can retrieve videos without running the model. We replay the first prediction for 7,235 videos with no recorded feedback at entry. Under immediate indexing, the share of videos matching an audience that later clicked rose from 0.51% with a two-tower model to 0.78% with ColdCast. Across the full test set, the generator leads by 0.443 percentage points in click recall at equal storage. Matching list lengths by audience and hour reduces this lead to 0.210 points. In a replay of one million inputs with immediate indexing, losses on competing videos offset 71% of the gain at a limit of five videos per audience and 31% at a limit of 70. A separate 20-day two-sided experiment evaluated the full channel, including two vector routes. The seven-day share of videos with a sale rose 2.40%. Gross merchandise value per user rose 6.25% in initial distribution and fell 0.57% across recommended commerce videos. These relative changes lack confidence intervals and cannot isolate the generator's contribution. 

---
# TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models 

**Authors**: Maojun Sun, Yancheng Yuan, Binyan Jiang, Ruijian Han, Jian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46070)  

**Abstract**: Tabular foundation models (TFMs) enable in-context learning to rank, but their limited context windows hinder applications in large-scale search and recommendation. Per-query retrieval preserves local relevance but repeatedly encodes overlapping historical data, whereas a single shared context sacrifices query specificity. To address this trade-off, we propose TFM-Rank, which combines three components: (i) Adaptive Query Clustering to group historical queries with similar candidate features, (ii) Anchored Compression to construct compact, reusable contexts that preserve within-query relevance contrasts, and (iii) a Shared Ranking Adapter trained on pairwise preferences to refine the frozen TFM's predictions. We also introduce TFM-Rank Lite, a training-free variant that omits the adapter and substantially reduces offline preparation costs. Across eight search and recommendation benchmarks and seven context budgets, TFM-Rank ranks first among 28 configurations with a mean NDCG@10 of 0.7167, while TFM-Rank Lite reaches 0.7082 NDCG@10 at much higher efficiency, placing both variants on the accuracy-time Pareto frontier. With TabPFN-3.5, TFM-Rank and TFM-Rank Lite rank 160 queries 7.3x and 48.7x faster than per-query retrieval, respectively. 

---
# After Cold Start: Why Post-Cutoff Items Still Miss the Candidate List 

**Authors**: Xiang Chen, Kong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45997)  

**Abstract**: We replay 575,488 daily recommendation requests across six domains to ask why items first seen after training still miss the candidate list. Of 148,869 target events with at least 20 prior interactions, 54.62% miss the top 120 when we read 32 neighbors per anchor and enable two-hop retrieval. No stream proposes the item in 97.49% of these misses. Most misses on Steam and MovieLens have a direct edge beyond rank 64. Most in four Amazon categories lack a direct edge from recent anchors. In a post hoc experiment, we vary which neighbors at ranks 33-64 can enter. Adding only post-cutoff neighbors raises user-averaged coverage of these well-supported targets by 0.393-4.127 percentage points across the six domains. Adding pre-cutoff neighbors as well costs 0.261-6.062 points relative to this policy. On Steam, selective expansion recovers 4,281 of the 4,330 earlier hits lost under full expansion. Its NDCG@10 point estimate for pre-cutoff items falls in every domain. In a separate fixed-slot test, personal paths beat matched donor paths in all six domains. Recent popularity still beats personal paths by 1.8921 points (95% confidence interval [1.4813, 2.3071]) in the sole locally prespecified comparison on Industrial and Scientific. 

---
# The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses 

**Authors**: Michael Iannelli, Alan Ai  

**Link**: [PDF](https://arxiv.org/pdf/2612.45938)  

**Abstract**: Simulated users are usually judged only on what they do inside the chat. But a chat is often only one part of a larger task. People go on to search or visit other sites, and the chat log doesn't record that. We call the assumption that the task ends with the chat the closed-world fallacy, and we test it in a consenting panel whose assistant conversations are linked to their web activity. People kept going after the chat stopped. They searched for the same task within a day of 41% of held-out chat exits, and in hours when they sent no messages, their linked searches and retailer visits ran 12.0 points above a placebo. Two LLMs prompted to simulate these users overshot, searching after more than 90% of exits under our original prompts, and both forecast people's next actions worse than simple base rates. Chat-only evaluation can hide such errors. With a revised prompt, one of them tied the base rate when we scored only the chat, then lost by 0.28 nats per exit once we also scored search. What helped was knowing each person's earlier behavior. A model given that history beat every baseline. When we shuffled what people did outside the chat, a proper score that used the history caught the change, while three realism detectors without that history barely registered it, if at all. We offer a checklist for validating simulators beyond the chat. 

---
# TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions 

**Authors**: Xiao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.45681)  

**Abstract**: A retrieved passage often names a second document that never appears in the question. In collections with canonical page titles, exact title mentions can recover that missing evidence without extra training, generative models, named entity recognizers, or graph propagation. TitleBridge scans the top three results of a hybrid retriever for complete page titles, reranks candidates using bidirectional mentions, and reserves up to two of the ten output slots for linked pages.
Across 2,363 multi-document MuSiQue questions, TitleBridge improves complete document retrieval at ten over an in-pool title reranker by 5.80 percentage points (95% group bootstrap interval [3.86, 8.07]), while complete supporting-paragraph coverage rises from 17.22% to 23.15%. Gains concentrate on the 1,199 two-hop questions, where full document coverage rises from 39.95% for the hybrid retriever to 53.21%, with little effect at three or four hops. On 492 held-out HotpotQA questions, complete document retrieval improves from 86.38% for the in-pool reranker to 92.68%. At ten results on MuSiQue, overall document coverage is comparable to lexical query expansion and a title-anchored graph walk; TitleBridge takes 2.63 ms of median post-processing versus 134.14 ms for the walk, while the walk retrieves more complete two-hop sets when only five results are returned. 

---
# A Second Look at System One: What Reranking Benchmarks Miss 

**Authors**: Michael Iannelli, Alan Ai  

**Link**: [PDF](https://arxiv.org/pdf/2612.45640)  

**Abstract**: Standard scoring gives no credit for unjudged passages. How much can this affect a comparison between retrieval systems? We reproduced the matched System One comparison at 8B. A dedicated reranker beat the decision model Kev on all ten collections. Across the eight we audited, Kev returned about 1.7 times as many unjudged passages in the top ten as the reranker.
A calibrated panel of two language models closed 51-58% of the average gap, depending on the ranking prompt. A text-free placebo based on top-ten membership closed 76-82%. Yet the panel better predicted both one author's grades and the grades that independent assessors later gave Touché passages. Neither was reliably closer to the change in the gap that those later judgments produced. When we hid official judgments to mimic the observed pattern of missing ones, the panel overshot the correction needed to restore the average gap by 2-4% and the placebo by 38-41%. The judges' uncalibrated grades came closest to the author's but overshot that correction most. Gains imputed from the author's audit left the reranker ahead on average, although for one wording the interval included zero.
How far a gap shrinks measures sensitivity to missing judgments. To assess the accuracy of a correction, we recommend testing grade prediction and recovery of known score differences separately. What we ask also matters. Asking the decision model Decider for "needed" rather than "relevant" evidence raised complete-chain recall on held-out MuSiQue questions from 58.7% to 73.2%. 

---
# Learning spatiotemporal preferences from online travelogues for tourist itinerary planning 

**Authors**: Xinxi Yang, Lei Qin, Zhan Zhao, Chengxiang Peng, Yamin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45916)  

**Abstract**: Tourist itinerary planning involves selecting points of interest (POIs) and organizing them into coherent routes within a limited time budget. Although individual POI preferences have been widely studied, how tourists organize visits into spatially coherent routes remains less understood, partly due to limited data availability. Existing studies also tend to focus on single-day itineraries, overlooking dependencies across days. To address these gaps, this study develops a framework that uses large language models (LLMs) to extract multi-day itineraries from online travelogues and a spatially aware maximum entropy inverse reinforcement learning (SA-MEIRL) model to learn spatiotemporal preferences and generate itineraries. The model incorporates route morphology features to capture the trade-off between POI preferences and route organization. Applied to Rednote travelogues from the Guangdong-Hong Kong-Macao Greater Bay Area, SA-MEIRL achieves a POI-F1 score comparable to that of the best-performing baseline and the lowest deviations in turning angle, path length, and total travel time among the five models. When POI and route preferences favor different candidates, POI-oriented choices predominate early in the day, while route-oriented choices become more common as the day progresses. Single-day itineraries favor proximity to the trip origin, whereas multi-day itineraries allow greater movement away from the origin while imposing stronger constraints on further spatial expansion and dispersion. These findings provide a behavioral basis for incorporating evolving route characteristics and multi-day context into tourist itinerary recommendation. 

---
# ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation 

**Authors**: Xiangyu Wen, Xuchen Li, Ronald Hagan, Ning Wang, Kaixiong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.45895)  

**Abstract**: Healthcare claims fraud detection seeks to identify suspicious billing and prevent fraudulent payments. Graph-based methods capture relationships among healthcare entities, but anomaly scores alone do not provide interactive explanations, integrate billing statistics, time series, and policy text, or reveal recurring fraud patterns. We present ClaimPilot, an agentic system for auditable investigation of anomalous Medicare claims. The system builds a heterogeneous claims graph from public synthetic Medicare records and applies AHEAD and GAD-NR to identify anomalous entities. A large language model (LLM) agent coordinates four local explanation tools: detector attribution, statistical analysis, temporal analysis, and policy pattern mapping. Global concept rules summarize recurring detector behavior, while cross-view analysis checks whether complementary evidence supports a finding or suggests a legitimate explanation. Through natural-language conversations, domain experts can inspect supporting records and visualizations, test alternative explanations, and refine the investigation across multiple rounds. ClaimPilot assembles the findings into evidence-linked reports that help experts interpret anomalies and select claims for further review. 

---
# LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure 

**Authors**: Omid Shams Solari  

**Link**: [PDF](https://arxiv.org/pdf/2612.45805)  

**Abstract**: Two-dimensional embeddings of high-dimensional data traditionally prioritise either local neighbourhood preservation (t-SNE, UMAP) or macro-scale metric fidelity (MDS, Isomap). Recent hybrid methods (DREAMS, AnchorMap, MERIDIAN) combine a t-SNE core with global regularisers or multi-phase schedules, leaving the local-versus-global trade-off implicit rather than governed by one stationary objective. We introduce LIMUNE, which minimises a unified objective coupling two per-pair log-likelihoods via one scalar $\lambda$: (i) the Kullback-Leibler divergence from an adaptive multi-scale neighbour distribution to a Student-$t$ embedding kernel, eliminating single-perplexity tuning, and (ii) a monotone rank-copula distance loss over a symmetric $K_{\mathrm{glob}}$-regular random pair graph (with profile-Gaussian and log-normal special cases), eliminating the $N/L$ degree imbalance and radial hub drift of bipartite landmark graphs in $O(N)$ time. Target distances (ambient, geodesic, diffusion) are selected via an intrinsic Gauss-developability screen or held-out local fit. We derive the exact gradient, scale-identifiability direction and curvature, pair a parameter-free $C^1$ repulsion homotopy with a Jacobi preconditioner, and provide damped-Newton conditional MAP placement with split-conformal and Mondrian novelty $p$-values. Across 16 methods (five seeds) on 71 development and 32 disjoint held-out datasets, LIMUNE ranks first on all-scale $R_{\mathrm{NX}}$ AUC on both suites and on all-pairs global Spearman across all 103 sets, controls novelty FDR at $\le 0.049$ at nominal $q=0.10$ across 6/6 atlases (vs. 0.11-0.56 for uncalibrated heuristics), cuts out-of-sample refit drift by 19.4%, and scales to $10^7$ points on one 24 GB GPU via fused Triton CUDA kernels. Code and archive: this https URL and this https URL. 

---
# Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45628)  

**Abstract**: Language models are increasingly used as judges of whether a text carries new information, or originality. We report ten preregistered experiments on such LLM-as-a-judge novelty scores, built on a bank of true, unpublished quantitative findings whose absence from the web holds by construction. When surface specificity is matched, a forced-choice judge separates generic claims from genuinely novel ones: 0.9265 [0.8897, 0.9583] on 102 pairs; 0.8785 [0.8415, 0.9138] on 143 pairs with a different judge pair, a run that missed its preregistered precision target; and 0.9271 [0.8896, 0.9604] on 60 answers from a consumer chat interface. Two failures follow. First, a precision cue moves the judge: adding an invented two-decimal value and a 95 percent confidence interval to a claim, without changing what it asserts, raises the share of the 60 chat answers that a single-claim score classifies as novel from 0.60 to 0.95 (paired change +0.3500 [0.2333, 0.4667]), and moves a pairwise score measured against generic references by +0.2063 [0.1521, 0.2667]. Second, obscurity is not novelty: a score that asks how many practitioners already know a claim ranks invented findings above real ones (AUC 0.3276 [o.2809, 0.3778], 143 items per class), although the same score separates real findings from generic text (AUC 0.8735 [O.8570, 0.8893]); the pairwise score is at chance on real vs. invented. Two models told to write authoritative expert copy answering questions they could not know were correct in 0 of 71 answers and committed to a specific value in 52, and of the propositions a model wrote from five search results, 0.5797 [0.5316, 0.6263] (240 of 414) were traced to a quoted line in those results, judged on titles and snippets only, with only 7 of 60 passages fully supported. Telling new from generic and true from invented are different tasks; these judges address only the first. Intervals are 95 percent. 

---
# Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45621)  

**Abstract**: When an AI answer engine composes an answer from several retrieved sources, the order in which those sources sit in the model's context may affect which ones it cites. For answer engine optimization (AEO) and generative engine optimization (GEO) this context slot is often confused with search rank. We measure the slot prior directly, in a controlled setting: a field of six candidate sources drawn from 24 synthetic entities, with nothing to tell the candidates apart on merit and no rank label, in which a byte-identical copy of one source is rotated through all six slots. On one OpenAI model deployment (gpt-5-5, temperature 0.7, low reasoning effort), the source in the first slot was cited in 0.4881 [0.4593, 0.5139] of answers, with 1,008 answers per slot, against 0.0982 in the last slot, a gap of 39.0 percentage points [35.9, 42.1]. The curve reached its lowest value at the fourth slot, 0.0625, and recovered weakly at the sixth, so it is not monotone. A context slot is not a search rank, and the result holds for one model in one controlled setting; the OpenAI deployment has since been retired, so these runs cannot be repeated on it. Intervals are 95 percent, from a bootstrap over entities. 

---
