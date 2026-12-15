# FiGen: Fine-Grained Generation for Interaction-Enhanced Pre-Ranking in Short-Video Search 

**Authors**: Xiaohua Qi, Zan Li, Xiaoze Jiang, Jingwei Zhu, Kaiqiao Zhan, Xuanping Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22932)  

**Abstract**: Short-video search pre-ranking must score thousands of candidate videos per query under strict latency constraints. The prevailing two-tower architecture, though efficient, lacks early cross-side interaction and struggles to capture query-conditioned matching signals. Existing interaction-enhanced methods mostly follow a discriminative alignment paradigm that fits one tower toward averaged representations, which weakens fine-grained supervision and obscures the inherent semantic diversity among relevant videos. We propose FiGen, a Fine-grained Generative alignment framework that reformulates cross-tower alignment as conditional generation. FiGen employs bidirectional Q2V and V2Q generators to synthesize fine-grained candidate-level representations with Inter-Level semantics and Intra-Level variations, together with target-aware cross-attention to aggregate the most informative generated semantics for late interaction, injecting rich cross-side information without compromising two-tower efficiency. Experiments on public and industry benchmarks, as well as online A/B testing on Kuaishou Search, show that FiGen significantly outperforms strong baselines. It consistently improves user satisfaction and has been deployed to serve hundreds of millions of active users daily. 

---
# BlitzRank++ with Decision Models: Effective Reranking at Lower Cost 

**Authors**: Sahel Sharifymoghaddam, Jimmy Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22833)  

**Abstract**: Decision models such as Jev return probabilities over explicit answer options, allowing retrieved candidates to be judged through relevance grades or direct choices. We show that these models are effective and efficient rerankers out of the box, without taskspecific fine-tuning. Across TREC DL, BEIR, BRIGHT, and Mr. TyDi, the cheapest tested decision model, pplx-decider, exceeds Cohere Rerank 5 Pro and Voyage rerank-3, two hosted pointwise rerankers from fall 2026, by 1.8 and 0.6 points in four-benchmark average nDCG@10, respectively, at only 59% and 52% of their API cost. To achieve these results, we pair decision rerankers with BlitzRank++, our enhanced version of the BlitzRank scheduling algorithm, which adaptively selects candidate subsets and uses score gaps and a cycle-breaking margin to resolve conflicting comparisons while preserving near ties. Our experiments indicate that decision models generally achieve higher effectiveness at lower per-query cost than the tested generative listwise rerankers. We also show that prompt formulation and window size strongly affect reranking effectiveness (up to 10.4 points in mean DL nDCG@10). Across all six decision models, graded scoring outperforms yes/no scoring and setwise choice at every common tested window size; grading candidates in shared context generally outperforms isolated grading, while pairwise choice can approach graded scoring's effectiveness but costs significantly more. 

---
# TEMPO-P: Evidence-Aware Temporal Path Optimization for Ordered Multimodal Event Retrieval in Video 

**Authors**: Minh-Huy Tran, Minh-Khoi Nguyen, Van-Thinh Vo, Anh-Quan Nguyen-Tran, Duy-Tan Nguyen, Loi Nguyen Khanh  

**Link**: [PDF](https://arxiv.org/pdf/2612.22770)  

**Abstract**: Ordered multimodal event retrieval asks for one video and one keyframe per event of a query, in the order in which the events are described, where each event may be characterized by visual content, on-screen text or speech. Existing temporal alignment methods score events by visual similarity only, so an event defined by a caption or a spoken phrase cannot be represented, and they align per-event candidates, so one weakly retrieved event can discard the correct video. We propose TEMPO-P, which builds candidate videos as a union over events and modalities, scores every keyframe with visual and graded OCR/ASR evidence in a single event score, selects a temporally ordered, compact path by an exact dynamic program that is linear in the number of candidate keyframes, and distributes a limited submission budget over the best videos. We evaluate it on five organizer queries of the Ho Chi Minh City AI Challenge and on 36 queries written by six laboratory teams after all parameters were fixed and without access to system outputs. TEMPO-P matches the DANTE-style visual-only dynamic programming baseline on purely visual queries (R@1 0.42 for both), reaches R@1 0.38 on queries containing an event defined only by on-screen text, and outperforms our previous per-event retrieval pipeline (R@1 0.36 vs.\ 0.11), although this comparison does not isolate the contribution of individual components. Component ablations reduce R@1 to 0.25 without textual scoring, 0.22 without dense scoring, and 0.28 without candidate union; removing budget allocation leaves R@1 unchanged but lowers R@10 from 0.47 to 0.39. Error analysis on multi-event queries identifies first-event localization as a recurring failure mode, while separate single-event tests show that unrecognized OCR/ASR cues remain a limitation. 

---
# Adaptive Multimodal Video Retrieval under Resource Constraints for Known-Item Search 

**Authors**: Son Q. D. Phan, Hoang-Quan Nguyen, Hong Phuc Nguyen Ho, Minh-Nguyen Chu, Tien Dung Nguyen, Van-Thinh Vo, Nhat-Tan Doan, Loi Nguyen Khanh  

**Link**: [PDF](https://arxiv.org/pdf/2612.22728)  

**Abstract**: Interactive known-item search seeks an exact video moment under time and hardware constraints. Visual retrieval alone can miss text, speech, and actions, while additional models increase memory use and latency. We present two retrieval strategies over shared visual, caption, OCR, and ASR indexes. Hardware Adaptive Multimodal Retrieval (HAMR) supports CPU and GPU configurations with optional vision-language reranking. LLM Managed Sparse Dense Retrieval (LMSDR) uses a hosted language model to rewrite queries, select channels, and set fusion weights while retaining one local dense encoder. Offline evaluation on TKIS, QA, and TRAKE queries from the Ho Chi Minh City AI Challenge 2026 shows task-dependent effectiveness--latency trade-offs: CPU Lite achieves synthetic KIS MRR of 0.334 versus 0.328 for GPU, while reranking improves audited KIS and TRAKE at increased latency. Our team, MLIoT_GPUOverHeat, scored 79.1/86 points in the qualifying round and received an overall assessment of Good in the final round across 35 TKIS, QA, TRAKE, and VKIS queries. 

---
# Neighborhood-Based Collaborative Filtering Bandits 

**Authors**: Noah Daniëls, Bart Goethals  

**Link**: [PDF](https://arxiv.org/pdf/2612.22584)  

**Abstract**: We investigate a novel collaborative filtering bandit algorithm using neighborhood-based aggregation. Our method determines pairwise user similarities from past interactions and uses them to personalize the predictions of an adapted (contextual) bandit algorithm. Personalization is achieved by reweighting past observations, thereby skewing the aggregated information towards interactions with similar users. Only taking into account similar users is not enough however and we explicitly incorporate global information to enable good performance in cold-start situations. Experiments on three real-world datasets and across different scenarios show that our algorithm performs competitive against state-of-the-art methods while being conceptually more intuitive. 

---
# Query Trees: A Measurement Theory for Auditing Brands in Generative Answers 

**Authors**: Junwei Yu, Ruochen Xu, Zhichen Han, Mufeng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22548)  

**Abstract**: Brands are now audited by asking generative engines questions and counting which names the answers contain, but such audits lack a structure that says which questions to ask, which may be treated as the same question, and at which level of aggregation a number can be trusted. We propose the query tree for this purpose: semantic business levels at the top, data-driven facet levels below them, and groups of interchangeable phrasings at the leaves, together with its measurement theory. Phrasings are compared by the distance between their expected answer profiles; by an exact identity, this distance measures how much more two phrasings' answers disagree than reruns of one phrasing do, which yields a rerun-calibrated tolerance. A query group is a set of phrasings within this tolerance on every monitored engine, hosted by one tree node. Within a group every Lipschitz KPI agrees to within the tolerance and every sufficiently clear optimisation decision is the same; complete linkage computes such groups, while the minimum-cardinality version is NP-hard. The tree is a laminar family: placement is unique when edges are subsumptions and siblings exclusive, multi-intent phrasings are placed by the entity type they ask for, orthogonal facets belong in tags, KPIs roll up without residual, repetitions cannot push a group's error below a between-phrasing floor, demand-weighted precision never decreases towards the root, and the value of a split equals the facet's dispersion. In 11,376 answers from three engines to 378 Japanese phrasings in two domains, wording similarity does not predict answer distance, answer-defined groups violate the tolerance on unseen draws about as often per engine as a phrasing compared with itself, region is a tree level under stores and hotels but a tag under booking platforms, and only the root and most first-level nodes, not the groups, reach 10-point precision. 

---
# Evaluating and Improving Search Relevance in Two-sided Marketplaces with Human-Aligned Multimodal LLMs 

**Authors**: David Blincoe, Oriane Cavrois, Yuqing Zhang, Orson Adams, Susan Liu, Congzhe Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.22527)  

**Abstract**: Search relevance in large e-commerce marketplaces is difficult to optimize using engagement signals alone: clicks and purchases are sparse, delayed, and biased toward popular or highly exposed items, while semantic relevance is often subjective and multimodal. We present an end-to-end, production-deployed system for improving search relevance in Etsy's two-sided marketplace using human-aligned multimodal large language models (LLMs). We first align an LLM annotator to expert relevance judgments with curated examples, reasoning-based prompting, and self-consistent inference, enabling scalable relevance labeling in a subjective domain. We then train a multimodal offline teacher on LLM-annotated data and distill its semantic knowledge into a low-latency three-tower student model for online retrieval-stage filtering. Across offline experiments, multimodal signals and rationale supervision consistently improve relevance classification, with gains concentrated on partially relevant and irrelevant cases. In online A/B tests on live production traffic, the deployed student model significantly reduces candidate irrelevance at the retrieval stage and enhances downstream search conversion when leveraged in ranking. These results demonstrate a practical, end-to-end path for integrating aligned multimodal LLMs into industrial search systems under strict real-time serving constraints. 

---
# When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking 

**Authors**: Martin Pavlíček, Martin Kotyrba, Eva Volná  

**Link**: [PDF](https://arxiv.org/pdf/2612.21944)  

**Abstract**: A fact-checker can retrieve every passage needed for a claim and still discard a bridge when ranking passages individually. We compare independent ranking and chain reservation when selecting eight passages from the same forty candidates. On three held-out fictional worlds of 1,000 passages each, reserving the best path in a graph extracted from text raises complete multi-hop evidence recovery from 14.6% to 88.5%. Recovery falls to 57.3% when three fixed rewrites remove familiar relation cues. On 400 HoVer claims requiring three or four Wikipedia pages, a name graph without alias resolution and model-guided flat search nominate complete evidence for 84.0% and 83.5% of claims respectively. With MiniLM, reservation raises recovery from 40.5% to 49.2% for the graph and from 40.2% to 72.2% for model-guided search. Replacing MiniLM with BGE for final selection reduces the reservation gain for guided search from 32.0 to 16.5 points and for the graph from 8.8 to 2.2 points. The graph uses less cumulative language-model time beyond about 383 queries per complete build at the observed rates, but the recovery gap remains. On the same stored HoVer packets, the accuracy advantage of model-guided search over hybrid retrieval rises from 2.2 points with a 9B judge to 13.0 with a reasoning 27B judge. The paired change is 10.8 points (95% interval 5.8 to 16.0) 

---
# Enhancing Transition Pattern Memorization and Generalization in Generative Recommendation 

**Authors**: Yuhao Ke, Hongsen Chen, Jingye Li, Xinbo Chen, Binquan Wu, Boyuan Li, Bin Deng, Xidi Cai, Shaowei Zhang, Qianli Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.21865)  

**Abstract**: Autoregressive generative recommendation (AGR) based on semantic IDs (SIDs) promotes knowledge sharing and generalization via shared tokens but may hinder transition pattern memorization due to weaker item distinctions. Meanwhile, most recommendations involve unseen transitions, which models predict far less accurately than seen ones, making generalization crucial to overall performance. To this end, we propose TMGRec, comprising TMGRec-B and a collaborative retrieval-augmented generation module CRAG. In TMGRec-B, we encode user histories with textual soft tokens and condense them into a generalizable global semantic interest driven by query-based aggregation and semantic contrastive learning. Guided by this interest, the decoder models local collaborative transitions using the SIDs of recently interacted items as its conditional prefix to enhance memorization. Furthermore, CRAG organizes each training sample's semantic interest, target item, and model predictions into a retrievable collaborative memory bank. Through local and global retrieval, it expands the candidate space and then adaptively integrates collaborative evidence based on relevance, reliability, and prediction confidence to enhance predictions. By jointly enhancing transition pattern memorization and generalization, TMGRec outperforms 26 baselines across 4 datasets, achieving a 26.4% relative gain in N@10 over the strongest baseline. Moreover, CRAG is a plug-and-play module applicable across diverse recommendation models. Code is available at this https URL. 

---
# MapSearchBench: Evaluating and Enhancing LLMs for Intelligent Map Search with Real-World User Interactions 

**Authors**: Chuyue Wang, Zhen Tu, Yuru Li, Hongsheng Wu, Yuxi Wu, Jie Feng, RuiFang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21859)  

**Abstract**: Online map search is moving beyond keyword retrieval toward conversational and agentic interaction, where users express spatial constraints, local-service needs, and multi-step planning intents in natural language. Existing geospatial and local-search benchmarks do not fully capture this pipeline, which involves query routing, intent understanding, evidence-grounded response generation, and end-to-end system behavior. We introduce MapSearchBench, a real-world benchmark built from anonymized user interactions collected from a large-scale commercial map application. It evaluates LLMs across staged map-search tasks, including scene routing, macro and micro intent recognition, controlled response generation, and end-to-end response quality. MapSearchBench combines accuracy-based metrics with five-dimensional response scoring, multi-judge evaluation, and controlled pairwise comparison. Experiments across 17 models and 4 complete systems show that domain adaptation substantially improves map-search understanding, while response generation and end-to-end performance depend on evidence synthesis, grounding, and service-aware system design. These findings suggest that intelligent map search requires diagnostic evaluation across pipeline stages rather than a single aggregate score. MapSearchBench is open-sourced at this https URL 

---
# Personalized Visual Representation Alignment for Generative Multimodal Recommendation 

**Authors**: Seonwoo Choi, Kibum Kim, Chanyoung Park, Donghyun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.21787)  

**Abstract**: With the development of Vision-Language Models (VLMs) for multimodal understanding, recommender systems have increasingly leveraged them to process heterogeneous sources of user-interacted items for recommendation. By fine-tuning VLMs on user interaction data, prior works have adapted these models to capture user preferences, enabling personalized multimodal recommendation. Despite these advances, however, we identify two key limitations: 1) the visual features directly extracted by vision encoders (e.g., CLIP) are insufficient for capturing personalized user preferences, as such encoders are generally trained for generic visual perception rather than capturing user-specific preferences; and 2) existing VLM-based methods often underutilize visual features of user-interacted items in later LLM layers, relying instead on textual descriptions for recommendation -- an unexpected bias that diminishes the contribution of visual features. To address these two limitations, we propose PerVRA, a VLM-based recommendation model consisting of a Personalized Visual Representation Learning (PVRL) module and a Personalized Multimodal Alignment (PMA) module. Specifically, we employ dual contrastive learning, where each module is equipped with its own contrastive objective: The PVRL module learns personalized visual features from user interaction history, while the PMA module enhances the contribution of visual features to the VLMs by explicitly aligning them with text features. Extensive experiments on real-world Amazon and H&M Fashion datasets demonstrate that PerVRA consistently outperforms strong VLM-based methods over diverse personalized tasks. Moreover, our ablation studies show that addressing these two limitations is critical for building effective VLM-based recommender systems. 

---
# HabitSim: Habit-Aware LLMs for User Simulation in Short-Video Recommendation 

**Authors**: Zhipeng Yi, Ruizi Wang, Chen Xu, Chuyuan Wang, Xiaoshuang Chen, Kaiqiao Zhan, Yongqi Liu, Wenjie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21573)  

**Abstract**: The emergence of Large Language Models (LLMs) has made user simulation a promising paradigm for evaluating recommendation strategies without costly online experiments. Short-video recommendation is especially challenging because users watch continuous video sequences within each visit while exhibiting persistent consumption patterns across sessions. Existing LLM-based simulators rely on prompting or token-level fine-tuning to model item-level or single-session responses, leaving cross-session behavioral consistency unmodeled in the training objective. Through an empirical analysis of longitudinal short-video logs, we observe substantial cross-session persistence in user consumption intensity. Grounded in economic habit-formation theory, where past consumption accumulates into a habit stock that shapes current utility, we propose HabitSim, a habit-aware LLM user simulator. HabitSim formulates a surrogate reward that integrates concave intra-session gratification utility with a session-level habit bonus governed by the user's historical habit stock. To make parameter estimation reliable on real-world interaction logs, we introduce a multi-task denoising module that extracts a calibrated engagement target from noisy click and completion feedback, and design a reliability-weighted hybrid reward that interpolates between population-level and personalized utility parameters according to user-level data support. Initialized via supervised fine-tuning, HabitSim optimizes session-level watch-time trajectories with Group Relative Policy Optimization (GRPO). Extensive experiments on two real-world datasets demonstrate that HabitSim outperforms traditional watch-time predictors and representative LLM-based simulators across video-level, session-level, and distributional metrics, while providing informative signals for downstream policy analysis and cold-start recommendation. 

---
# A Framework for Legal-Intent-Aware Retrieval and Agentic Source Selection 

**Authors**: Xiuping Zhu, Ehsan Shareghi, Faramarz Fekri  

**Link**: [PDF](https://arxiv.org/pdf/2612.21490)  

**Abstract**: Retrieving legal sources supporting a query is a problem of relevance rather than similarity. The correct source supplies a specific proposition required by the query. Effective legal retrieval requires identifying multiple implicit source needs, locating sparse proposition cues within long contexts, and distinguishing relied-upon precedents from cases that merely restate the same doctrine. Motivated by these challenges, we introduce LIRAS, a Legal-Intent-aware Retrieval and Agentic Source Selection framework. For each query, LIRAS constructs a structured representation (e.g., highlighting potential legal intents in the query) that guides two components: an intent-aware retrieval branch that issues one focused query per intent to improve candidate recall, and an intent-guided agentic post-selection module that proposes and verifies candidates against each intent. LIRAS exceeds the best official systems from two consecutive legal case retrieval competitions by 6.2 and 6.7 micro-F1 points, with agent rules transferred unchanged. When applied to other legal source retrieval settings, the same framework improves multiple retrieval metrics over strong published and reproduced baselines. Ablations show that the gains arise primarily from the harness rather than from unstructured model judgment, as the same model provides no meaningful improvement without the framework. 

---
# Latent Readouts for LLM-Based Recommendation 

**Authors**: Zesheng Li, Shan Chen, Chengchang Pan, Honggang Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.21451)  

**Abstract**: Language-model recommenders form latent states by feeding back hidden states or generating preliminary recommendations. Can the title decoder form these states as it reads the interaction history? ReadRec appends learned readouts to the history prompt. Causal attention lets each readout gather evidence from the history. Next-title prediction trains the readouts and decoder jointly. We derive how the readouts depend on historical tokens and how title supervision updates their queries. On three product domains, ReadRec improves all four metrics over the corresponding decoder baseline under both decoding settings. It leads IntuRec in 11 of 12 comparisons under B decoding and all 12 under D. Four readouts add 6,144 parameters to a 1.5B decoder. ReadRec reaches 2.65--2.68 times IntuRec's online throughput on an A800 and uses 50.2% fewer parameters in its online recommendation pipeline. The code is available at this https URL. 

---
# Unsupervised Copy-Transform Rule Mining for the Voynich Manuscript: Quantitative Comparison with Natural-Language Baselines 

**Authors**: Petr Chunaev  

**Link**: [PDF](https://arxiv.org/pdf/2612.21159)  

**Abstract**: We introduce an unsupervised method for mining copy-transform rules in the Voynich manuscript. It scores exact and edited copies of nearby words against a character Markov background. Three synthetic controls yielded 95.6-99.0% frequency-weighted rule recall. In a 20-corpus study, unrestricted bigram fits to the EVA and v101 transcriptions retained 84 and 69 rules, including exact copying. The rules reproduced medial filler edits and prefix changes. Families described by Timm, Stolfi and others carried 56% and 49% of edit weight. Edited copies received 34.7% and 24.5% of held-out weight, versus 1.5-8.9% in eleven natural-language texts. Word-internal edits carried 49.6% and 48.1% of edit weight, versus at most 14.0%. Both contrasts persisted with trigrams and stroke-based encoding. The Naibbe cipher of Latin shared both patterns. Across three surrogate models, 35-128 of 199 draws per model matched or exceeded its bigram score gain, versus none for either unrestricted transcription or Timm's generator. Holm-adjusted block bootstrap tests linked the dynamic copy-transform profile to scribal hand and illustration topic (p<0.05), in line with work by Davis and by Sterneck, Polish and Bowern. Copy weight was higher at folio ends than at starts. Its decline at line edges accords with Currier's view of lines as functional units. Copy simulations exaggerated spatial keyword clustering. These results constrain copying and cipher hypotheses. 

---
# Evaluating AI Assistants for Scientific Computing with Archi 

**Authors**: Hasan Ozturk, Jason Mohoney, Antonio Battaglia, Luca Lavezzo, Pietro Lugato, Krittin Phornsiricharoenphant, Mariarosaria D'Alfonso, Hsuan-Chi Liu, Warren Nam, Juan Pablo Salas, Viphava Khlaisuwan, Dmytro Kovalskyi, Stefano Belforte, Katy Ellis, Tim Kraska, Christoph Paus  

**Link**: [PDF](https://arxiv.org/pdf/2612.21129)  

**Abstract**: AI agents are increasingly deployed for operations in scientific computing facilities, but how accurate they are, and which design choices matter, is rarely measured. We evaluate agents built with Archi, an open-source framework for operational AI agents in scientific computing, across three deployments. Two serve the CMS experiment at CERN, CMS Computing Operations and the CMS Remote Analysis Builder (CRAB), and one serves MIT's SubMIT Analysis Facility. In each deployment, we consolidate internal sources such as tickets, documentation, code, and commit history into one knowledge base, and agents search the identical data through five retrieval interfaces, from grep to vector search and a knowledge graph. We collect benchmarks of questions from real user traffic in each deployment, and grade the agents' answers, fact by fact, against expert-reviewed references. We compare accuracy and cost of different models, retrieval interfaces, number of search rounds, pseudonymization, and access to live services. The best setups state 81-90% of reference facts, driven by grounding in the knowledge base and live services. We see no consistent difference in recall between the five retrieval interfaces. Model choice matters more: even without the two smallest models, the best and the worst model differ by 6-16 points of recall. Among the models we tested, the best open-weight ones match or beat every commercial one except the largest in recall, but make more errors. This study provides quantitative evidence for selecting knowledge representations, models, and tools when building agents for scientific computing operations and balancing accuracy, privacy, and cost. 

---
# Audio Event Retrieval using Latent Sparse Terms 

**Authors**: Reihaneh Iranmanesh, Debashish Chakraborty, Andrew Yates, Eugene Yang, William Walden, Reno Kriz, Alexander Martin, Ophir Frieder, Nazli Goharian  

**Link**: [PDF](https://arxiv.org/pdf/2612.20996)  

**Abstract**: Text-to-audio event retrieval matches natural-language queries against audio recordings. Current systems rely on dense embeddings, which standard inverted-index search cannot serve. We introduce Retrieval Over Audio using latent Sparse Terms, a post-hoc method that extracts a shared sparse vocabulary from a frozen audio-text encoder. We train a top-k sparse autoencoder (SAE) on the encoder's embeddings and read each active feature as a latent term for BM25 retrieval. Despite training only on text, the learned vocabulary generalizes to audio embeddings and matches dense retrieval on three audio event retrieval benchmarks: Clotho, AudioCaps, and MECAT. We then expand each recording with automatically generated captions and fine-tune only the SAE with a contrastive relevance loss. The resulting sparse retriever surpasses its dense backbone by up to 6.0% on Clotho, 3.1% on AudioCaps, and 10.7% on MECAT, and beats every baseline at every reported metric, while shrinking the index. We also compare three SAE objectives, namely text-only, joint audio-text, and group-sparse multimodal alignment, and show that explicit cross-modal alignment helps on out-of-domain data. To our knowledge, ROAST is the first method to extract a sparse, indexable vocabulary shared by text and audio from a frozen audio-text encoder, with no retraining of the encoder and no predefined vocabulary. 

---
# CRAFT: Correcting Credit Misattribution through Structure-Guided Reallocation for Feature Selection in Recommender Systems 

**Authors**: Huishi Luo, Suixin Zhang, Wei Chen, Yiqing Wu, Longrui Chen, Fuzhen Zhuang, Hao Geng  

**Link**: [PDF](https://arxiv.org/pdf/2612.20940)  

**Abstract**: Feature selection is a critical step for optimizing large-scale deep recommendation systems. Most existing methods follow a score-only paradigm that assigns an independent scalar importance score to each feature field. However, such methods are prone to an early-score lock-in phenomenon: features favored during early optimization become entrenched through representation co-adaptation, preventing informative but initially underestimated features from recovering their utility. Furthermore, they fail to eliminate structural redundancy among highly correlated features. Consequently, the model inevitably converges on a suboptimal feature subset. To address these issues, we propose CRAFT, a structure-aware feature selection framework that explicitly models inter-feature dependencies to rectify credit misallocation. Specifically, CRAFT parameterizes feature dependencies in a differentiable manner and propagates feature representations over the learned graph, enabling the dependency structure to be jointly optimized with the recommendation objective. Additionally, we introduce causally-inspired counterfactual interventions over multiple features to estimate their joint effects, such as synergy and interference, which guide hierarchical credit reallocation along the learned dependency paths. Extensive experiments on four public datasets and five backbones demonstrate that CRAFT significantly outperforms existing methods. The learned dependency graph not only improves performance but also provides transparent insights into feature relationships, offering actionable guidance for subsequent feature engineering. 

---
# TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation 

**Authors**: Sirui Chen, Yi Xu, Hao Deng, Yuan Gao, Yu Zhang, Xiaoyi Zeng, Jinxin Hu, Can Wang, Jiawei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20909)  

**Abstract**: Generative recommendation (GR) assigns each item a discrete Semantic ID (SID) via vector quantization and autoregressively predicts user preferences. However, existing quantization methods optimize purely pointwise reconstruction objectives, entirely ignoring the pairwise relational topology between items that is fundamental to recommendation quality. We propose TopoSID, a topological pairwise alignment framework for SID construction that explicitly injects inter-item relational structure into the discrete token space. TopoSID constructs an interaction graph and an attribute graph to capture collaborative and attribute-based item relationships, and defines a parameter-free multi-order topological similarity score that captures structural information theoretically equivalent to GCN propagation, yet avoids the optimization conflicts and scalability bottlenecks of jointly training a graph network. This score is then used as pairwise alignment objectives, supervising SID similarities to reflect high-order graph topology. Extensive experiments demonstrate that TopoSID generally improves recommendation quality across multiple tokenizer backbones, and an online A/B test on an advertising platform confirms significant gains in revenue (+1.77%), ROI (+2.90%), and GMV (+4.64%) with zero additional inference latency. 

---
# Retrieval-Optimal is not Knowledge-Optimal: Disentangled Agentic Search with Confidence Shaping 

**Authors**: Youchao Zhou, Heyan Huang, Shumin Shi, Shuanghong Huang, Xinglin Wang, Rong-Cheng Tu, Lizi Liao, Yang Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.20834)  

**Abstract**: Agentic retrieval-augmented generation trains large language models to act as search agents that iteratively decide when and what to retrieve. These agents must operate with imperfect retrieval systems. A knowledge-optimal trajectory, whose subqueries follow a logically sound decomposition plan, may fail to retrieve the evidence needed to answer the question. In contrast, a retrieval-optimal trajectory may rely on seemingly tangential subqueries to obtain the necessary evidence. Existing methods typically train a single interaction policy that couples subquery generation with evidence reasoning. However, this coupling makes it difficult to adapt subquery generation to retriever-specific behavior without interfering with knowledge-conditioned reasoning. The model may fall back on its internal parametric knowledge rather than grounding its answers in the retrieved evidence. Our goal is to preserve the model's knowledge-based reasoning ability while enabling retrieval-adapted generation. Therefore, we propose DISC, a disentangled agentic retrieval framework that separates retrieval planning from knowledge-conditioned reasoning through two complementary policies. The retrieval policy adapts to retriever interaction patterns, while the knowledge policy determines whether the accumulated evidence is sufficient to answer the question. We jointly train the two policies with reinforcement learning in an explore--shape loop, in which the knowledge policy's confidence gain guides the retrieval policy toward evidence-enriching subqueries. Across four multi-hop question-answering benchmarks, DISC outperforms recent agentic retrieval systems. Moreover, the critic learned by the knowledge policy serves as a knowledge-state estimator, enabling more reliable refusal decisions. 

---
# Does a Class Weight Pay? A Matched-Twin Audit of Weighted Configurations in Boosted One-vs-Rest Top-$K$ Ranking 

**Authors**: Akifumi Goto  

**Link**: [PDF](https://arxiv.org/pdf/2612.20772)  

**Abstract**: Per-label class weights are a common remedy for imbalance in one-vs-rest top-$K$ rankers; the textbook inverse reads a weight as a shift of $\ln w_j$ in each label's log-odds. In a boosted ranker the weight comes with a configuration: start, leaf-step cap and tree count. The start is the initial score: each label's prior log-odds by default, or the weighted prior, which adds $\ln w_j$. A self-registered audit compared each weighted ranker, from both starts, with an unweighted twin tuned and calibrated alike, in seven settings and one untuned Instacart cell, on five overlapping subsamples of one training set. A rule registered before any result of the audit kept the weight only where it was ahead on one utility (MAP@7 or rare-tercile recall@7) and within the margin or ahead on the other. From the default start the weight was dropped in all eight settings; the twin's median MAP@7 lead was 0.0102 to 0.0234 (Instacart: 0.0315). From the weighted prior the weight was kept only on bibtex and Instacart. Yet in neither did it lead an unweighted control given the same start, and analyses filed after the results kept an unweighted model in both. The draws show stability, not significance; none shows that a class weight cannot help. 

---
# Keep Defeating Defaults? An Update to a Worrying Analysis of Reproducibility and Progress in Recommender Systems 

**Authors**: Michael Benigni, Andrea Pisani, Matteo D'Agostino, Paolo Cremonesi, Maurizio Ferrari Dacrema, Dietmar Jannach  

**Link**: [PDF](https://arxiv.org/pdf/2612.20728)  

**Abstract**: In 2019, an alarming reproducibility study of then-recent recommendation models identified major shortcomings in common research practices. Beyond limited reproducibility, the authors found that progress in the field was largely hampered by experimental designs in which newly proposed models were compared against weak or insufficiently tuned baselines. Half a decade later, we revisit these concerns to assess whether the community has adopted more rigorous methodological standards and whether claims of outperforming the state-of-the-art can be validated more reliably today. To this end, we attempted to reproduce the results of seven papers published at a premier venue for recommender systems research. We also refine the methodology of previous reproducibility studies through a three-way comparison of published measurements, results obtained from the original source code, and repeated executions of validated ported implementations. Combined with a reproducibility criterion based on relative error across repeated runs and statistical significance testing, this approach enables a more detailed investigation of the potential causes of non-reproducibility and the empirical evidence supporting claimed improvements.
Our findings are sobering. Reproducibility remains an unresolved challenge, with many results proving difficult to reproduce. More concerningly, the reported effectiveness gains largely disappear when the proposed methods are compared with properly tuned baseline methods from the literature: of the seven analyzed methods, only one approach reliably outperformed baselines in most, though not all, evaluated settings. These findings suggest that methodological weaknesses continue to persist in the field and highlight the need for greater rigor throughout the scientific process, including experimental design, research reporting, and peer review. 

---
# Purpose-Aware Product Ranking via LLM-Annotated Aspect Ratings: A User-Centric Evaluation 

**Authors**: Kunal Kunal, Norbert Fuhr, Andrea Papenmeier  

**Link**: [PDF](https://arxiv.org/pdf/2612.20691)  

**Abstract**: E-commerce product ranking systems traditionally rely on aggregate star ratings, which fail to capture the diverse needs of users with different usage contexts. In this paper, we present AspectRank, a framework that enriches product ranking with purpose-aware ratings derived from large language model (LLM) annotations of user reviews. We collect a dataset of 50,949 reviews covering 4,834 products from major e-commerce platforms. Using an LLM, we automatically annotate each review with one of six user-purpose categories -- Student, Gaming, Professional, Creative, Travel, and Personal -- validated against 1,500 manual annotations from two independent annotators (inter-rater Cohen's kappa = 0.55; LLM-human agreement = 64.7%, kappa = 0.58). We then compute purpose-aware ratings per product by aggregating review-level purpose signals via a weighted scoring formula that accounts for review count, purpose-specific rating, and overall product rating. To evaluate the practical utility of AspectRank, we conduct a user study (N=50) via Prolific, presenting 20 interleaved laptops ranked either by a Bayesian average baseline (10 laptops) or by our purpose-aware ranking (10 laptops). Our ranking yields a statistically significant improvement in nDCG@10 in the Student purpose condition (N=32, delta=+0.058, W=57.0, p<0.001, d=0.97, large effect) and in the Professional condition (N=18, delta=+0.044, p<0.001, d=1.34). These results demonstrate that purpose-aware ratings can be a relevant signal for product rankings, leveraging important but often not utilized additional information from customer reviews. 

---
# Degradis: A Severity-Controlled Corruption-Robustness Benchmark for Visual Document Retrieval 

**Authors**: Utkarsh Lal, Anusha Hegde, Arjun Vinayak Chikkankod  

**Link**: [PDF](https://arxiv.org/pdf/2612.20428)  

**Abstract**: Visual document retrievers rival OCR pipelines on clean benchmarks, but real documents may arrive as noisy scans, screenshots and photos. Clean benchmarks cannot show which damage a retriever survives. Degradis is, to our knowledge, the first OCR-calibrated benchmark for visual document retrieval, applying 12 corruption types at four severities on the same 13,551 pages: ten ViDoRe V1 subsets, two harder financial subsets (5,222 pages) and 1,600 generated look-alike pages. An independent OCR engine measures how much each level hurts legibility. Across 12 visual retrievers and three OCR pipelines, retrieval loss follows that engine's character error: for the ten full-grid retrievers the two correlate at r=-0.574 over 4,800 results, and at r=-0.78 on the financial subsets. At equal error, smaller pixel change does not protect retrieval: the models behave more like readers than lookers. The strongest defocus blur cuts nDCG@5 by 44.6% on ViDoRe V1 and by 90% on the financial subsets. With a strong engine, OCR pipelines hold up about as well as visual retrievers, except under blur; with a weak one, worse. On the annual reports, answers in tables are more fragile than answers in text. Single-vector retrievers, on images or OCR text, barely separate pages differing only in a printed value; multi-vector retrievers and keyword search can, to varying degrees, until blur erases it. We release corrupted pages where licenses allow and code to rebuild the rest, with all scores and calibration data, so new retrievers can be benchmarked against these 15 systems on one calibrated grid. 

---
# What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO 

**Authors**: Pratyush Kumar, Nisha Kumari  

**Link**: [PDF](https://arxiv.org/pdf/2612.20318)  

**Abstract**: AI visibility tools report how often ChatGPT, Claude or Gemini names a brand when buyers ask about its category, usually as a score that moves from week to week. Our earlier study, GEO at Scale (arXiv:2606.20065), measured 102,025 such answers from five AI engines and found global brands named in 73% of unbranded answers and niche brands in 11%. Here we ask how much of a visibility score is real. We tested Ranqo's own tracker on Claude in an experiment whose analysis was fixed before any answer came in: 2,016 answers to 96 buyer questions in 12 categories, each checked for its category's 30 brands (60,480 brand checks in all), under seven tracker setups over three days. About half of the variation in whether an answer names a brand comes from the brand itself (51.4%). Another 29.6% comes from how the brand fits the particular questions on the list, and the day of the run adds only 3.0%. With 20 questions, a brand named in 20 to 40% of answers has to move about 18.1 points before the change is real, and about 30.6 points if the question list changed, so two tools with different lists can disagree by that much about a brand that has not changed. Adding questions buys more precision than repeating them. We found no evidence that web search helps little-known brands more than famous ones ($p = 0.137$). The tracker's own settings matter: moving from Claude Sonnet 5 to Sonnet 5.5 reordered brands more than a rerun did (Kendall's $\tau_b$ 0.78 against 0.90, $p = 0.007$), and an instruction asking for community and review sources made Claude search for Reddit in 91.0% of answers, though its search never returned a Reddit page. The paper gives the method behind each number, so any tracker can apply it. 

---
# Casual Queries, Formal Documents: Register Mismatch and Query-Centred Hubs in Dense Retrieval 

**Authors**: François Pachet  

**Link**: [PDF](https://arxiv.org/pdf/2612.20045)  

**Abstract**: Dense retrievers increasingly search formal text written by language models, while people search in their own casual words. Asked whether to keep a Parmesan rind, a person answers "Save it!" and an LLM-written index "It is recommended to save it": the same answer in two registers. We measure what this register mismatch does to retrieval. We rewrite four collections (SciFact, NFCorpus, FiQA, LoTTE) into an expository and a personal register with content held fixed, and retrieve with eleven embedding models. Casual queries against formal documents lower nDCG@10, the quality of the top ten results, in 40 of 44 collection-model pairs, and concentrate results on a few hub documents in 36; the reverse mismatch does neither. The hubs lie closest to the centre of the queries, not of the corpus as the standard account predicts, in all 44 pairs. Real queries pay too: on LoTTE, forum questions lose more than search queries on the same answers in all 11 models, up to 119k answers, and in 32 of 44 pairs in four other domains. Hubness reduction removes hubs but not the cost; rewriting the query into the documents' register removes both. 

---
# HAB: Benchmarking Hardware-Grounded Arduino Code Generation from Natural Language 

**Authors**: Amrutha Kanakatte Ravishankar, Efe Ozkaya, Wenlong Zhang, Heriberto Andres Nieves-Vazquez, Jun Ueda, Ping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20014)  

**Abstract**: Large language models can produce plausible Arduino sketches, yet deployability also requires grounding natural-language intent in exact components, libraries, APIs, board capabilities, and pin constraints. We present HAB, a benchmark of 434 real-world Arduino projects with standardized intents and hardware annotations, and HAB-REF, a six-stage reference pipeline that exposes intermediate grounding decisions. We evaluate GPT-5.6, Claude Opus 4.6, Llama 4 Maverick, and Mistral Medium 3.5 on all 434 projects using five-fold out-of-fold retrieval. All projects are scored on the five upstream stages; compilation is reported on the 236 projects whose explicit board targets are supported by the frozen toolchain. Claude and GPT compile 80.1% and 76.7% of this supported set, respectively, while performance falls with project difficulty. A difficulty-stratified 100-project ablation shows that decomposition is model-dependent: it improves GPT over the single-agent retrieval condition, is statistically unresolved for Claude, and degrades Llama and Mistral. These results replace a blanket multi-agent-gain claim with a more informative conclusion: explicit hardware grounding provides useful diagnostics, but orchestration must be matched to the model. HAB therefore supports both executable end-to-end evaluation and stage-level analysis of hardware-grounded generation. 

---
# CHIEF: Cost-Efficient Hybrid Text-to-Query Execution-in-the-loop Framework over EHR Tables and Clinical Notes 

**Authors**: Wenlong Zhang, Denghui Zhang, Lixian Chen, Efe Ozkaya, Tian Shi, Ping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20006)  

**Abstract**: Clinical questions often require evidence from structured tables and unstructured notes, yet existing natural-language interfaces usually treat SQL generation and text retrieval as separate tasks. We study query authoring, in which a large language model (LLM) authors executable queries while database services perform retrieval, filtering, joins, and aggregation. We introduce MIMIC-XQ, a six-route benchmark containing 7,883 questions over MIMIC-IV and MIMIC-IV-Note, with executable gold programs and verified answers. We present Cost-Efficient Hybrid Execution-in-the-loop Text-to-Query Framework (CHIEF), a router-assisted, execution-in-the-loop agent that integrates PostgreSQL, Elasticsearch, and a local join service. On an aligned 100-question evaluation, CHIEF answers all 48 count questions exactly, compared with 12 for BlendSQL; on 52 row-set questions, its macro precision, recall, and F1 are 0.987, 0.197, and 0.305, compared with 0.486, 0.017, and 0.032 for BlendSQL. CHIEF uses 75 times fewer LLM tokens than BlendSQL. On 5,004 scalar questions from the 5,505-instance Text-to-Query collection, CHIEF achieves 0.984 execution accuracy, compared with 0.954 for single-query generation. On 1,778 compositional questions, CHIEF reaches 0.781 accuracy, compared with 0.675 for program one-shot and 0.575 for single-query generation. Ablations show that the main gain comes from multi-step execution with backend feedback, whereas explicit operator hints have only a small effect. These results support execution-in-the-loop query authoring for accurate scalar cross-store questions and LLM-token efficiency, while complete row-set recovery remains challenging. 

---
# QoSkill: Unifying Skill Selection and Execution for QoS-Aware LLM Agents 

**Authors**: Jingyuan Zheng, Dongjing Wang, Xin Zhang, Haoxuan Li, Kai Wang, Hao Chen, Shuhong Shen, Yuxin Zhou, Yuxiang Wang, Xudong Shen, Haiping Zhang, Butian Huang, Dongjin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19887)  

**Abstract**: Completing complex tasks with large language model (LLM) agents requires turning reusable capabilities into reliable results with efficient resource use. Skills encapsulate specialized knowledge and workflows. Their delivery quality and resource consumption depend not only on functional relevance, but also on suitability for current requirements and how they are used during execution. Existing retrieval and autonomous execution methods enable agents to discover and use relevant Skills. However, pre-selection assessments of applicability and cost need to remain linked to subsequent actions to avoid incorrect deliverables and repeated work caused by overlooked usage guidance. We propose QoSkill, a quality-of-service (QoS)-aware agent architecture that connects Skill selection and execution through updatable use bindings. When selecting Skills, QoSkill jointly considers task requirements, usage conditions, and reading costs. During execution, it checks actions against previously read guidance and uses updated evidence to guide adjustments in Skill use and reuse of completed work. We compare QoSkill with retrieval methods, methods that optimize Skill selection and use, and full agent systems across 99 scenarios with a shared library of 111 Skills. All methods execute tasks autonomously, and we assess applicability across four execution models. In the main comparison using GPT-6-Luna, QoSkill ties for the highest number of qualified deliveries at 80, eight more than OpenHands. Including failed-run overheads, it reduces token consumption and time per qualified delivery by approximately 25% and 53%, respectively. These results show that consistently using selection and usage evidence in execution decisions enables more qualified deliveries at lower resource cost per qualified delivery. 

---
# Lim-PO: Replacing Reinforcement Learning with Fine-Tuning for Generative Recommendation 

**Authors**: Ziyun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19841)  

**Abstract**: Generative recommendation has become an important direction in recommender systems. During reinforcement learning (RL) alignment of end-to-end generative recommenders, however, low signal-to-noise ratios and sparse rewards limit the gains from RL. The prevailing view is that these difficulties can be addressed by improving RL algorithms or by using a ranking model to provide additional supervision.
Our main theorem shows that, for a range of RL algorithms including GRPO, supervised fine-tuning can fully reproduce their effects in no-thinking generative recommenders at substantially lower cost. Its weights are given by a function that depends solely on the probabilities of trajectories with nonzero reward. We call this family of methods Lim-PO. Our experiments demonstrate significant gains in both training performance and efficiency. These results suggest a new approach to designing post-training algorithms for generative recommendation. 

---
# FacetRec: Composing Preference Facets for Sequential Recommendation 

**Authors**: Zesheng Li, Chengchang Pan, Zhixuan Qi, Honggang Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19766)  

**Abstract**: A user's history supports different next items through different combinations of observations. A single scoring vector ties every candidate to the same preference summary. We introduce FacetRec, which carries complementary preference facets from historical evidence to candidate ranking. Queries anchored in the latest contextual state and history mean allocate evidence competitively within the final encoder layer. Log-sum-exp composition lets each candidate draw support from the facets that match it. Next-item cross-entropy trains the entire model jointly. We characterize evidence allocation and show that composition induces a catalog mixture whose gradients distribute target support across facets. Experiments on Amazon Beauty, Toys, Sports, and Yelp achieve state-of-the-art performance, improving Hit@20 by up to 17.93% and NDCG@20 by up to 18.47% over the strongest baselines. The facet readout adds 132 stored parameters and reduces measured matrix and attention FLOPs by 15.18% on Beauty. These results establish complementary preference composition as a compact architecture for accurate sequential recommendation. 

---
# Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian? 

**Authors**: Yohanes Andre Setiawan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19664)  

**Abstract**: Dedicated retrieval models are often built for morphologically rich, lower-resource languages, on the assumption that off-the-shelf multilingual models serve them poorly. Indonesian is a good test of that assumption. It builds words with many prefixes and suffixes, but it is written in Latin script and is well represented in pretraining, so it is morphologically rich without being low-resource. We evaluate fourteen off-the-shelf retrieval setups, from BM25 to commercial embedding APIs, on the Wikipedia-based MIRACL-id and mr-TyDi-id collections. We compare queries with high and low morphological mismatch, meaning the query and its relevant passages use different forms of the same root. No neural setup scores significantly lower on high-mismatch queries than on low-mismatch ones. BM25 without its Indonesian stemmer, which we use as a positive control, does score lower on MIRACL-id, by about 10 nDCG@10 points, and on both benchmarks the stemmer helps much more on high-mismatch queries. The test can therefore detect a penalty of that size, and no neural setup shows one. Most mismatch in these benchmarks is mild, so our result does not cover strong mismatch. 

---
# SAFIB: Spectral Adaptive Fusion with Information Bottleneck for Incomplete Multimodal Recommendation 

**Authors**: Lei Zhang, Sangqi Zhu, Jianxin Zhang, Yuanyuan Ge, Haipeng Yang, Fubo Sun, Hongke Zhao, Likang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19560)  

**Abstract**: Multimodal recommender systems enhance collaborative recommendation by exploiting visual and textual content signals, yet item modalities are frequently incomplete in real-world scenarios due to sensor failures, limited annotations and privacy constraints. Existing incomplete-modality methods mitigate performance degradation mainly via feature completion or invariant representation learning. However, they typically operate on holistic modality embeddings and fail to characterize the uneven reliability of fine-grained spectral components under missing conditions, leaving semantic misalignment and cross-modal noise largely underexplored. To address these limitations, we propose SAFIB, a spectral adaptive fusion framework regularized by a frequency-domain information bottleneck. SAFIB decomposes graph-enhanced multimodal representations into modality-wise spectral bands, where frequency components of different orders capture semantic signals at distinct granularities. To improve robustness, we introduce spectral band masking with consistency regularization to reduce the model's sensitivity to unstable frequency components. We further design an adaptive fusion module coupled with frequency-domain information bottleneck regularization, which adaptively emphasizes informative bands while suppressing excessive amplification of redundant and noisy signals. A cross-modal spectral alignment objective is also employed to enforce frequency-wise semantic consistency across modalities. Extensive experiments on three real-world datasets under both missing-modality and cold-start settings demonstrate that SAFIB consistently outperforms state-of-the-art multimodal and incomplete-modality baselines. 

---
# 1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System 

**Authors**: Dinh-Nguyen Tu, Minh-Trung Le, Truong-Kha Khuu, Dinh-Nguyen Nguyen, Phuc-Thai Tran, Cong-Diem-Hang Nguyen, Hai-Dang Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19079)  

**Abstract**: Interactive video event retrieval under time pressure burdens the operator as well as the engine: queries must be trimmed to fit the encoder, modalities switched on and off, and non-target segments remembered. We present 1STAR, automating these frictions by default while preserving operator control, in two ways. First, a narrative Story modality: Gemini 3.8 Flash structures OCR and ASR into Intro, Main, Bump and Outro units, replacing noisy separate text lanes. Added to WeMM, raw OCR and ASR lanes dilute ranking and lower R@50 from 86.5% to 79.0%; the synthesized Story lane raises it to 94.0%. The same units drive story-level deduplication and submission guardrails; on 100 hand-marked bumpers, start and end errors sum to at most 3 s (88 within 1 s). Second, one long-context embedding index (WeMM-Embedding-2B) accepts untrimmed hints in place of a rank fusion of three dual-encoders. On 200 team-written known-item queries (English translations) over 1.23M keyframes, untrimmed hints give MRR 0.45 (R@50 86.5%), 2.4 times the 0.19 (58.0%) of the fusion fed a query an operator compressed by hand to fit its text towers. Truncating WeMM's input at 77 tokens removes the gain from added hints. In the AI Challenge HCMC 2026 finals, 1STAR scored 1,762.25 points (5th of 27 high-school teams in Table B), ranking 2nd in Table B on the five Visual KIS tasks and 1st on a long CCTV query (85.03 points). 

---
# PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish 

**Authors**: Konrad Wojtasik, Stanisław Markowski, Adrian Berdowski, Krzysztof Żurawicki, Michał Rajkowski, Michał Bernacki-Janson, Marcin Oleksy, Maciej Piasecki  

**Link**: [PDF](https://arxiv.org/pdf/2612.19069)  

**Abstract**: We present a multi-domain benchmark for evaluating retrieval-augmented generation (RAG) systems in Polish, covering administrative, financial, legal, and encyclopedic domains. The benchmark provides human-annotated instances across six datasets, each equipped with annotations that enable both rule-based and LLM-as-a-Judge evaluation. Fast rule-based metrics deterministically check answer content, citations, and refusal behavior without requiring an external judge. LLM-as-a-Judge metrics assess answer correctness and conciseness, covering cases where rule-based evaluation is insufficient. We evaluate eleven language models ranging from 8B to 671B parameters and find that model size alone does not predict performance. The benchmark fills a gap in Polish RAG research as a complement to existing information retrieval and question answering benchmarks. We also provide an extensible annotation schema that can be adapted to different domains and languages, as well as flexible support for new metrics. 

---
# From Structural Distances to Metric Learning: A Conceptual Review of Architectural Floor Plan Retrieval Methods 

**Authors**: Dmitrii Galimzianov, Guy Austern  

**Link**: [PDF](https://arxiv.org/pdf/2612.22387)  

**Abstract**: Floor plan similarity supports an important architectural task: finding relevant precedents that can inform emerging, AI-assisted workflows for design, comparison, and adaptation. Yet architectural similarity is difficult to define computationally, because plans may resemble one another in shape, spatial organization, function, or other design qualities. This paper reviews recent approaches to floor plan retrieval and examines how these different notions of similarity are represented, learned, and evaluated. Based on 15 studies published since 2021, we distinguish four methodological groups: structural distances, engineered similarity, reconstruction-based learning, and metric learning. We further examine how retrieval quality is assessed across these approaches. The review shows that while recent methods learn similarity functions from data, they are commonly supervised by predefined geometric measures rather than architectural judgement. We therefore argue that future retrieval systems should be grounded more directly in human assessments of architectural similarity and evaluated through shared, ranking-based benchmarks. 

---
# Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding 

**Authors**: Jiajun Pan, Qi Zhu, Xiaoling Gu, Jinpeng Chen, Haobo Wang, Binhui Yao, Huan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21852)  

**Abstract**: Multimodal Document Understanding (MDU) requires grounding answers in documents spanning hundreds of pages with dense text and complex layouts. Current approaches, ranging from one-shot retrieval to iterative RAG, struggle to navigate this massive information space, often falling into a Paradox of Path Length: extending cross-modal reasoning chains to bridge semantic gaps leads to information dispersion and the propagation of local retrieval failures. To address this, we propose ATOM, a training-free framework for inference-time trajectory planning that reformulates MDU as an action trajectory optimization problem. To tackle information dispersion, ATOM introduces three Memory-Centric Atomic Actions (Retrieve, Read, Reason) that crystallize scattered evidence into a persistent unified memory. To mitigate propagated misguidance, we design a Visual-Semantic Lookahead Planner (VSLP). By simulating future steps in a latent belief space, VSLP evaluates intermediate actions via a hybrid value function, allowing the agent to prioritize promising trajectories and reduce further investment in low-value continuations. Extensive experiments on four benchmarks show that ATOM attains the best average accuracy under both tested backbones. Notably, average gains across the tested backbones (+3.81% on GLM and +3.62% on Qwen) indicate broad effectiveness across these backbones. The code is available at this https URL. 

---
# Return of the Graph: Cost-Effective Large-k ANNS for Production Search and Recommendation 

**Authors**: Qiao Liang, Zhiguang Chen, Yue Yu, Nong Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21696)  

**Abstract**: Production search and recommendation return hundreds to thousands of results for downstream reranking. Existing disk-based ANNS systems then spend most I/Os fetching on-disk full-precision vectors of candidates already discovered, which lowers throughput and raises latency. Under typical search and recommendation settings, adjacency lists take most of a graph index's space. RevANN keeps vectors in DRAM and packs the adjacency lists of nearby vectors into shared SSD pages. At 90% recall it serves 4.8 to 10x the QPS per dollar of Helmsman and PipeANN, and matches in-memory HNSW's (0.7 to 1.1x) with 4 to 10x less DRAM. 

---
# Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Evaluation and Student Perceptions 

**Authors**: Kovan Mzwri, Márta Turcsányi-Szabo, Zsuzsa Pluhár  

**Link**: [PDF](https://arxiv.org/pdf/2612.20965)  

**Abstract**: As generative AI increasingly supports code generation, problem formulation and formal specification remain essential skills in programming education, yet general-purpose model responses may bypass these foundational stages of problem solving. This study evaluated whether local, parameter-efficient fine-tuning improves alignment with course-defined Input, Output, Preconditions, and Postconditions and examined student perceptions of the resulting learning support. An instruction-tuned Gemma 2 2B model was adapted using Low-Rank Adaptation (LoRA) and a dataset of 3,000 instruction-response instances covering summation and counting patterns (2,700 training; 300 validation). Fine-tuning was conducted on an Apple M1 Pro computer with 16 GB of unified memory, and the adapted model was deployed as a Program Specification Knowledge Base within the Canvas-integrated Ask ME assistant. For technical evaluation, the base and fine-tuned models each generated responses to the same 200 held-out tasks; expert rubric scoring distinguished semantic correctness from formal representation. Student perceptions were examined through specification-specific items selected from the original post-course survey (101 respondents), supplemented by optional satisfaction ratings for in-scope interactions. The fine-tuned model achieved 83.4% of the maximum rubric score, compared with 43.8% for the base model; formal-representation scores were 84.9% and 17.3%, respectively. Agreement across the four survey dimensions ranged from 81.2% to 92.1%, and 93.4% of submitted ratings for in-scope interactions were four or five stars. The findings indicate that a locally adapted small language model can generate more course-aligned formal specifications within a bounded task domain, alongside positive student perceptions. Whether this support improves independent learning outcomes or generalizes beyond summation and counting re.. 

---
# Policy-Gated Verifiable Inference for GraphRAG 

**Authors**: AmirAli Hosseini Abrishami, Sadegh Dorri Nogoorani  

**Link**: [PDF](https://arxiv.org/pdf/2612.20492)  

**Abstract**: Deploying retrieval-augmented generation (RAG) in high-risk, audit-critical environments requires verifiable evidence provenance and immutable state. Standard textual citations provide surface-level attribution but fail to cryptographically bind responses to query-time retrieval state or guarantee temporal integrity. We present a GraphRAG architecture that pairs each served response with a digitally signed Verifiable Inference Receipt. Canonically serialized receipts capture retrieval state (queries, chunk digests, traversed subgraphs) and governance outputs: claim-entity bindings and the ternary decision (allow, qualify, abstain) of Candor, a versioned policy engine whose active version is bound into the receipt. Receipts are committed to an append-only Merkle log, enabling third-party auditors with only the public key to verify log inclusion and message integrity. We evaluated the architecture over 4,080 layer-wise ablation runs per model across six regulatory corpora and two hosted LLMs. The evaluations show that receipt generation incurs minimal performance variance of at most 0.007 relative to baseline graph and policy operations, yet adds verifiability to all responses. A three-judge rescoring and a measured comparison with a signed-citation baseline support these findings. 

---
# Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval 

**Authors**: Zitong Shi, Yixuan Tang, Anthony Kum Hoe Tung  

**Link**: [PDF](https://arxiv.org/pdf/2612.20088)  

**Abstract**: LLM assistants retrieve a few lines from a growing conversation history for each reply, but the memory a request needs is often relevant through an implication rather than through shared content, so retrievers that rank by similarity miss it. On the data side, current benchmarks insert LLM-written cues into human chat, so a cue can be found by its style without reading the request. On the method side, retrievers that encode the request and each memory apart miss links that appear only when both are read together, while rerankers run a full LLM pass per memory. We build ImpliMem, 9.4K synthetic requests whose memories share one style and whose hard negatives are facts of the same kind, so the needed memory can only be found through the request. We also propose ImpliRead, which writes each memory once as the per-layer KV states of a frozen LLM and lets the request read them twice: a list read screens many memories in one pass, and a joint read asks whether each surviving candidate should change the reply, so joint reading is paid only for screened candidates. On 927 implicit test cases from LoCoMo-Plus and InMind, the reader answers 70.66% correctly with ImpliRead, against 44.34% with the strongest off-the-shelf model and 68.39% with Qwen3-Reranker-8B fine-tuned on ImpliMem, at 0.36x that reranker's latency and 0.10x its FLOPs, and ImpliRead is slightly more accurate on LoCoMo QA (70.58% vs. 70.25%). 

---
# HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler? 

**Authors**: Krishna Rani, Jennifer D'Souza  

**Link**: [PDF](https://arxiv.org/pdf/2612.20086)  

**Abstract**: We introduce HighSchoolBench, a multimodal benchmark of 9,856 authentic multiple-choice and open-ended questions from 24 Grades 9--12 assessments and competitions across 11 subjects. It preserves required passages, equations, diagrams, charts, maps, and tables; 30.0\% are open-ended and 26.7\% require images. A reusable pipeline combines optical character recognition, source-specific preprocessing, large language model-based information extraction, and human validation. We evaluate 22 instruction-tuned and reasoning language and vision-language models in zero- and few-shot settings. Reasoning models lead on multiple-choice questions, but open-ended, image-based, and worked-solution tasks remain difficult, with inconsistent few-shot gains. 

---
# Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval 

**Authors**: Eyal Stolov, Yoav Goldberg, Oren Glickman  

**Link**: [PDF](https://arxiv.org/pdf/2612.19826)  

**Abstract**: High-stakes applications demand retrieving textual evidence for specific relational facts rather than broad topical similarity. However, standard retrieval benchmarks focus on general semantic relevance, masking dense models' inability to filter out superficially similar distractors. To address this gap, we introduce RELEVER, a benchmark formalizing RELation EVidence Retrieval at scale. Instead of relying on broad semantic matching, systems must identify passages that explicitly assert a targeted relational fact between entities. RELEVER spans 1,100 queries over 1.08M English Wikipedia paragraphs, producing over 2.24M query-passage pairs annotated by a human-validated LLM judge. Evaluating 18 competitive retrievers and 10 rerankers reveals a severe performance ceiling, where the top retriever, ColBERTv2, achieves a Precision@R of only 0.245, while general retrieval leaderboards fail to predict task performance. Ultimately, RELEVER exposes a critical blind spot in current neural search architectures and establishes a benchmark to drive the next generation of relation-aware retrieval engines. All code, data, and evaluation artifacts are publicly available. 

---
# Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs 

**Authors**: Jebish Purbey, Sanjeeb Prasad Panday, Barnnita Shrestha, Bikash Balami, Aakash Pandey, Bibek Khanal  

**Link**: [PDF](https://arxiv.org/pdf/2612.19806)  

**Abstract**: Retrieval-augmented generation assumes that language models can use relevant context while rejecting semantically related but non-evidential context. Further, multilingual retrieval adds a second assumption that when evidence appears in different languages, models arbitrate by factual content instead of language cues. We test both these assumptions as generator-side failures to understand how models bind, compare, and trust evidence across languages. We first study near-miss contamination where we add true, relation-matched context about a nearby entity that does not answer the target question. Across Mintaka and PopQA, this context raises distractor adoption before any direct contradiction is introduced, and the effect persists across every tested model and language.
We then study language evidence arbitration where English and local-language evidence disagree. We find that language preference is model-family dependent. GPT-5.4-mini leans toward English across all four languages, while DeepSeek models lean toward local-language evidence for all tested languages. We also run a label-only control where both snippets are written in English, and only the source label varies, and find that evidence labeled as English is over-trusted, with 95\% bootstrap confidence intervals excluding zero across all 16 model-language pairs. Our results thus show that context use is shaped by entity proximity, language preference, and source-language metadata. 

---
# On the Similarity of Occupations 

**Authors**: Alexander M. Esser, Thomas Reiser, Jan Jürjens, Jens Dörpinghaus  

**Link**: [PDF](https://arxiv.org/pdf/2612.19405)  

**Abstract**: How can we measure the similarity of two occupations? This question is relevant for a wide range of applications in vocational education and training (VET) and labor-market research. Methods for the automatic classification of job titles, the extraction of occupations from textual documents, or the analysis of vocational terminology all require a similarity metric in the background; they must be able to robustly determine whether two occupational expressions refer to closely related occupations or not.
In this paper, we propose an approach for measuring the similarity of occupations, taking into account two complementary types of similarity: lexical and semantic similarity. Lexical similarity captures how similar two occupational titles are with respect to their string representations. It is useful for handling spelling variants, typographical errors, and minor differences. For example, electrician and electricain (including a typo) have a high lexical similarity, as they differ only by one swapped letter. However, lexical similarity alone is insufficient for many occupational use cases, since different expressions may refer to the same or to highly similar occupations while being lexically different, for instance, software developer and programmer.
To address this limitation, we combine lexical and semantic similarity. While lexical similarity can be computed directly from the string representations of two occupations, semantic similarity is calculated on the basis of vector representations. Occupational titles are embedded into a numerical vector space such that semantic similarity is preserved.
To demonstrate the approach in practice, we also provide an online demo: this https URL 

---
