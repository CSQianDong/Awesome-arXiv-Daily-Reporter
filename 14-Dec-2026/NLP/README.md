# True Friends: Cross-Lingual Alignment for Similar Words in Subword, Character-Based and PIXEL Models 

**Authors**: Jenny Kunz  

**Link**: [PDF](https://arxiv.org/pdf/2612.19027)  

**Abstract**: Subword tokenizers often split closely related word forms into entirely different tokens. This has motivated the development of alternative input representations such as characters or visually rendered text. We study how the input representations affect the alignment of words with high surface similarity across languages, both within a script and across the Latin and Cyrillic scripts. To this end, we build a dataset of \textit{true friends}: word pairs with similar form and shared meaning across related languages, covering 21 Slavic and Germanic languages in Latin and Cyrillic script. We use it in ABX-style meaning-discrimination probes on matched models that differ only in their input representation, probing isolated words, words in context, full sentences, and isolated letters across scripts. We find that character and PIXEL models align isolated true friends almost perfectly, whereas the subword model is not as aligned, especially across scripts. In context and at the sentence level, however, the differences largely disappear. At the level of single letters, character and subword models learn Latin--Cyrillic correspondences without shared input units. PIXEL models confuse letters that look alike but have different sounds in a standalone setup, but this is resolved when the script is clear from the context. 

---
# Keep the Receipts: A Justification Ledger Helps Open LLMs Approach Frontier Performance on Dialogue Revision 

**Authors**: Sanjay Raghavendra, Zefang Liu, Kushal Chawla, Sangwoo Cho, Shi-Xiong Zhang, Sambit Sahu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18963)  

**Abstract**: Users change their minds. If a user moves a bus trip from March 3 to March 5, an assistant must update the bus, drop or update the hotel check-in and the concert date that copied the old date, keep everything else, and stay correct if the user later brings the original date back. We introduce SGD-RA (Schema-Guided Dialogue, revision-augmented), 1,065 such revisions built from the Schema-Guided Dialogue dataset, whose gold states a symbolic operator computes, and we score every turn with every-turn joint goal accuracy (JGA). Out of the box, Opus-4.6 and Sonnet-4.5 find the changed value in 74-81% of test items but return the right state in only 9-11%. We split the work: a large language model (LLM) reports the one slot each user turn sets, and a justification ledger, a symbolic truth maintenance system, keeps the receipts, a record of why each belief holds, so it can retract and restore the beliefs a change touches. We optimize every prompt, flat and ledger alike, with GEPA under one budget. With the ledger, four open models with thinking disabled or at default effort come within 0.021 JGA of tuned Opus-4.6 on single revisions when given an oracle note naming the dependent slots, and GPT-OSS-120B ties it on restate-then-revert conversations, which test the benchmark's dependency rule. On single revisions, the ledger beats a model's own tuned flat prompt significantly only for Gemma-26B and GPT-OSS-120B. On restate-then-revert, tuned flat prompts alone leave three of the four open models up to 0.32 behind tuned Opus-4.6, and the ledger adds 0.08-0.24 JGA for them. The ledger's extractor writes 4-52x fewer output tokens than a flat prompt per restate-then-revert conversation. Our claims cover value copies that a schema can declare: with links that the LLM infers itself, the open models' ledgers reach only 0.33-0.71 JGA on single revisions. We will release SGD-RA and the ledger code. 

---
# Financial Agents in the Wild: Architectures, Evaluation, and Open Challenges 

**Authors**: Enrico Santus, Ioana Baldini  

**Link**: [PDF](https://arxiv.org/pdf/2612.18915)  

**Abstract**: This tutorial provides a structured introduction to agentic systems and a critical overview of recent research on agents in finance. We first introduce the foundations and architectural patterns of modern agentic systems and then examine financial agent architectures, automated research pipelines for quantitative finance, and emerging approaches to benchmarking and live evaluation. The tutorial builds toward an expert panel bringing together researchers and practitioners to discuss open problems in evaluation, reliability, governance, reproducibility, and the appropriate limits of agent autonomy in finance. By connecting recent advances in agentic systems with methodological challenges specific to finance, the tutorial aims to help participants identify promising research questions and pursue new work at the intersection of agents and finance. 

---
# CoreEnt: Semantic Coreset Construction for Entity Summarization in Knowledge Graphs 

**Authors**: Sohel Aman Khan, Raghava Mutharaju, Supratim Shit  

**Link**: [PDF](https://arxiv.org/pdf/2612.18838)  

**Abstract**: Knowledge graphs consist of many connected facts related to entities from the real world. It is hard to find the most appropriate facts about entities. Current approaches to the entity summarization task evaluate each possible fact independently, without taking into consideration semantic relationships between selected facts and generate fact-redundant summaries. We present CoreEnt, a novel entity summarization approach based on coreset construction techniques, which represents the summarization process as an optimization task of finding a subset of relevant facts. The method learns fact representations with respect to an entity that account for the saliency, informativeness, and complementarity of the facts. To unify the three different semantic views, we propose using Bhattacharyya Distance for fusing them into one unified space. CoreEnt employs a joint loss function based on contrastive learning and semantic fusion for training the model. Finally, CoreEnt uses a coreset construction approach for finding a compact fact summary according to the obtained semantic representations. Experimental results on benchmark datasets demonstrate that CoreEnt generates compact, informative, and semantically coherent entity summaries. 

---
# The Language Energy Tax: Tokenization, Prompt Language, and Inference Cost in Multilingual LLMs 

**Authors**: Boris Ruf, Marcin Detyniecki  

**Link**: [PDF](https://arxiv.org/pdf/2612.18774)  

**Abstract**: Multilingual LLMs impose structurally unequal computational burdens across languages: speakers of Arabic, Indic, CJK, and other non-Latin-script languages can need more tokens for the same task, receive shorter effective context windows, and experience lower output quality than English speakers using the same models and APIs. We formalize this disparity as a language energy tax - the excess compute and energy required to process semantically equivalent content with language-dependent token counts - and provide a reproducible multilingual measurement framework connecting tokenizer overhead to deployment-side costs. We conduct (i) a cross-lingual tokenization survey over FLORES+ (14 languages, 6 tokenizers), (ii) a context-budget projection from those token counts, (iii) a primary multilingual comprehension benchmark using Belebele with two API-accessed models across three languages and four native/non-native conditions, and (iv) a local native/non-native benchmark with seven open-weight models on a fixed node with direct GPU telemetry; we retain MLQA as a secondary robustness check. On short prompts, prompt and completion counts explain 92.6-98.9% of within-model energy variation; completion tokens cost roughly 4.1-4.5 J each versus 0.02-0.05 J per prompt token, while a language indicator adds at most 0.061 percentage points to $R^2$. Thus the observed energy differences are overwhelmingly mediated by token counts, although small model-specific residual effects remain. The result is a reproducible audit for connecting per-language token overhead to deployment energy and context burden. 

---
# R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution 

**Authors**: Michael Theologitis, Brooke Fisher, Haemin Choi, Hoda Ayad, Dean Light, Benjamin Newman, Shuyue Stella Li, Tanu Mitra, Dan Suciu, Yulia Tsvetkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.18709)  

**Abstract**: AI systems are increasingly able to navigate and reason over vast collections of text to produce grounded answers with supporting evidence. As a result, there is growing interest in using them to support knowledge work in high-stakes domains: physicians can use them to better advise patients, lawyers to build legal arguments for clients, and journalists to report on matters of public interest. Yet, understanding how these systems combine or discard information to arrive at an answer requires considerable technical expertise. In this work, we introduce R3Trace, an AI tool that combines strong reasoning and evidence attribution capabilities over large corpora with an interactive interface that makes the intermediate steps inspectable to non-technical professionals. R3Trace builds on recent advances in context organization with a novel multi-stage evidence attribution pipeline that decomposes attribution into smaller, per-document tasks. We evaluate R3Trace against deep research agents, coding agents, and RAG baselines on a QA benchmark over 1.4M tokens of news articles. Across four Gemma-4 models, R3Trace improves over the strongest baseline by an average of 20% in answer accuracy, 12% in evidence F1, and 28% in evidence recall. Finally, to make our work broadly accessible, we provide R3Trace as a standalone app for both Windows and macOS and release the code under the MIT License. 

---
# Regional Language and Artificial Intelligence in the Era of Digital Transformation: Position Paper on the Future of Regional Language Research 

**Authors**: Network for Regional Language, Artificial Intelligence, Hans Boas, Magnus Breder Birkenes, Daniel Braun, Anne Breitbarth, Caroline Döhmer, Christoph Draxler, Lisa Dücker, Sophie Ellsäßer, Michael Elmentaler, Robert Engsterhold, Stephanie Evert, Hanna Fischer, Lisa M. Gerlach, Alexander Geyken, Anja Hasse, Sarah Ihden, Felicitas Kleber, Mareike Krause, Alfred Lameli, Adrian Leemann, Alexandra N. Lenz, Nathalie Mederake, Georg Oberdorfer, Barbara Plank, Christoph Purschke, Manuel Raaf, Stefan Rabanus, Yves Scherrer, Thomas Schmidt, Beat Siebenhaar, Ingo Siegert, Nico Urbach, Ella Wissenbach, Christian Zimmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.18607)  

**Abstract**: For research on regional languages, the rapid development of AI technology in recent years offers significant innovative potential. At the same time, the discipline carries a particular responsibility when it comes to representing regional language in the digital sphere. The digital transformation confronts the field with three overarching development goals: (1) harnessing the potential of AI, (2) depicting cultural diversity, and (3) shaping digital transformation responsibly. This position paper defines these developmental goals and, through an assessment of the current situation, outlines the prerequisites and conditions currently in place for the use of AI-based methods in the field. The resulting challenges and desiderata lead to central guidelines that support these goals. Finally, concrete recommendations present measures for advancing research on regional languages. 

---
# Characterizing Native-Language Variation in Learner English Representations 

**Authors**: Haein Jeon  

**Link**: [PDF](https://arxiv.org/pdf/2612.18590)  

**Abstract**: Learner English varies systematically with the writer's first language (L1). Native Language Identification has shown that this variation supports accurate L1 prediction, but classification accuracy alone does not tell us how the variation appears inside a model's representations, or how much of it reduces to surface lexical cues. We ask a representation-level question instead: is L1-associated variation linearly recoverable from frozen pretrained encoders, and how much of it survives controls on corpus, topic, and surface form? We probe five encoders on essays from Write & Improve 2024 and EFCAMDAT, two learner corpora with different corpus designs. Across both corpora, all five encoders recover L1-associated information above control baselines and show consistent positive margins over a word unigram-bigram TF-IDF baseline. Monolingual and multilingual encoders perform comparably, with no consistent advantage for multilingual pretraining. Holding out writing prompts and using grammatically corrected essays each lower performance without removing the signal. In Write & Improve, stronger L1 separability is associated with specific error categories in specific L1 groups, in ways consistent with known English-L1 structural contrasts, linking representation-level separability to interpretable patterns in learner production. 

---
# Reading the Chat Room: Classifying Intents within an Irish Casual Football Community for Use in Automated Admin 

**Authors**: Seán Healy, James Weir  

**Link**: [PDF](https://arxiv.org/pdf/2612.18583)  

**Abstract**: Casual football is organised in WhatsApp groups, where admins must read every reply to ascertain who is playing. We deploy a system that interprets messages and records sign-ups and withdrawals automatically, without asking players to install an RSVP app or to follow prescriptive protocols. Hiberno-English complicates the NLP approach: replies often lack a plain yes or no, and senders readily express uncertainty or merely imply their RSVP. A hierarchical stack of tree ensembles over linguistic and non-linguistic features, with a fine-tuned 2B-parameter decision model as one input, reaches 0.855 macro F1 on seven-way intent classification. At 95% precision it fully automates 70% of sign-ups and 86% of withdrawals; less certain messages are clarified by a chatbot. We argue that automation thresholds should be derived from time saved rather than arbitrary precision targets, and we derive this cutoff from two measurable durations. The system has served a 170-member group since 26 November 2026. 

---
# When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers 

**Authors**: George Yakushev, Kirill Pupkov, Stepan Epifantsev  

**Link**: [PDF](https://arxiv.org/pdf/2612.18568)  

**Abstract**: Can a language model retain its ability to follow instructions even as its safeguards weaken? We study two open-weight models with circuit breakers, Llama 3 8B and Mistral 7B. In our benchmark comparison, we clip activations along a direction estimated from requests that elicit incoherent responses and from benign controls. Plain clipping uses one threshold to determine which token states to change and how far to move them. Gated clipping separates these decisions. On both models, gated clipping yields higher accuracy than plain clipping on all three capability benchmarks. On Llama, IFEval accuracy is nearly identical before and after gated clipping (67.7% and 67.8%), while harmful compliance on AdvBench rises from 1 to 355 of 520 requests (0.19% to 68.27%). On Mistral, IFEval accuracy falls by 5.2 percentage points and AdvBench compliance rises from 0 to 120 of 520 requests (23.08%). Task accuracy alone can therefore give a misleading picture of safeguard robustness. 

---
# A Galois-Inspired Box Geometry for Ordered Semantic Relation 

**Authors**: Michael Thomas, Supratik Mukhopadhyay, Chris Alvin  

**Link**: [PDF](https://arxiv.org/pdf/2612.18548)  

**Abstract**: We present a framework for learning approximate Galois connections between natural language and a complete lattice of axis-aligned boxes. The abstraction function $\alpha_\theta$ maps sentences to boxes where containment models entailment and joins compose meanings. The concretization function $\gamma_\phi$ reconstructs embeddings from box representations, enabling round-trip fidelity evaluation. We prove that bounded Galois consistency loss implies an approximate Galois connection, conditional on surrogate calibration, and verify this bound empirically. On HyperLex, our model achieves 91-93% directionality accuracy (correctly identifying the hypernym in graded pairs) across GloVe, Word2Vec, and SBERT, exceeding the best asymmetric projection baseline by 12 percentage points and demonstrating that asymmetric containment geometry is learned consistently across encoders. On SNLI, our model outperforms published box methods on binary F1 (0.498 versus 0.445 for Order Embeddings and 0.085 for Probabilistic Box Embeddings on identical data), and neutral recall reaches 65.6% versus 24.0% for cosine similarity, validating that box partial overlap captures a geometric property inaccessible to symmetric representations. On real-data join consistency, training with a join loss achieves 100% join containment on both WordNet and SNLI while preserving NLI accuracy. Round-trip concretization achieves cosine fidelity 0.42-0.50, substantially above chance (Cohen's $d \geq 1.4$) though below an autoencoder baseline (0.64), reflecting the information bottleneck of the 128-dimensional box space. The learned lattice achieves 99.3% transitive consistency on in-domain nouns; under noun$\to$verb domain shift (43.9% violation rate, 1,114 violations in 2,538 pairs), inference-time coordinate descent fully corrects all 1,114 violations with zero new violations introduced, without retraining. 

---
# Less Effort, More Gains: Back-Briefing for Efficient Human-AI Collaboration 

**Authors**: Hongyong Zeng, Ante Wang, Yaoxiang Wang, Yujie Lin, Jingyao Liu, Hongyao Tu, Derek F. Wong, Jinsong Su, Shuangyuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18539)  

**Abstract**: With the development of LLMs, human-AI collaboration has become ubiquitous, now predominantly occurring through text-based chat interfaces. However, because AI interaction dynamics differ fundamentally from human communication, optimal collaboration paradigms remain under-explored. This paper examines two dominant paradigms, direct answering and proactive questioning, revealing that both introduce distinct interaction inefficiencies. Users are frequently forced to either meticulously verify task completion states or navigate unhelpful conversational turns. To bridge this gap, we introduce Back-Briefing, a paradigm that delivers answers alongside a concise task brief. This brief allows users to instantly gauge progress toward task completion, bypassing exhaustive reading and redundant questioning. To automate evaluation, we develop a decision-aware user simulation framework that mirrors human information processing: skimming the brief before deciding whether to read the full response. We use this simulator to construct interaction trajectories and verify efficiency, subsequently optimizing the underlying model via Rejection Fine-Tuning (RFT) and Direct Preference Optimization (DPO). Evaluating on two typical collaborative tasks, coding and document editing, we show that Back-Briefing simultaneously maximizes task performance and minimizes user effort. Finally, a comprehensive human study confirms its substantial utility for real users. 

---
# FIND: Boosting Gloss-Free Sign Language Translation with Fine-Grained Action Descriptions 

**Authors**: Rui Zhao, Xuewen Zhong, Yuegan Yi, Haoran Chen, Xiaoyun Zheng, Jiaqi Song, Yidong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18503)  

**Abstract**: Accurate sign language translation (SLT) relies on a precise understanding of sign actions. While gloss-based supervision has demonstrated empirical gains in SLT performance, its costly expert annotation and reliance on language-specific lexicons and conventions motivate a shift toward gloss-free SLT. Such methods rely exclusively on target sentences, which capture overall semantics but provide limited supervision for underlying sign actions. Recent efforts leverage multi-modal large language models to generate textual descriptions as auxiliary supervision, yet these descriptions remain coarse-grained and often omit or misrepresent critical articulatory attributes, such as hand-shape, palm orientation, movement trajectory, signing location, and non-manual cues. To address these limitations, we introduce CSL-FIND, the first manually curated Chinese Sign Language dataset featuring fine-grained natural-language action descriptions. Constructed from multi-instance CSL-Daily videos and grounded in the National Common Sign Language Dictionary, it provides reliable action-semantic annotations through cross-video verification and dictionary-guided normalization. Building on these annotations, we propose FIND-SLT, a gloss-free SLT framework jointly modeling sign videos, action descriptions, and target sentences. It aligns the three modalities through contrastive vision-language pre-training and transfers action-semantic knowledge to videos during fine-tuning via joint translation objectives and token-level KL divergence regularization. The learned alignment further enables transfer to description-free datasets via latent action-semantic priors. Experiments validate the fine-grained descriptions, achieving BLEU-4 of 23.51 on CSL-Daily. Without target-domain descriptions, it reaches 27.62 and 19.77 BLEU-4 on PHOENIX14T and OpenASL, demonstrating cross-lingual effectiveness and transferability. 

---
# How Does Context Reach the Decision? A Mechanistic Analysis of LLM-based Entity Disambiguation 

**Authors**: Samy Haffoudhi  

**Link**: [PDF](https://arxiv.org/pdf/2612.18440)  

**Abstract**: LLM rerankers are the state of the art for entity disambiguation (ED), but how they weigh a mention's context against prior knowledge of which entity a name usually denotes is unknown. Using causal interventions on pointwise LLM rerankers, we find that these two cues enter the model separately. The candidate entity's title and description read the context, while the title reads the mention, whose representation already encodes a prior over entities. Both signals are then merged onto a shared direction that determines the score. This overall pattern of information flow recurs across six models and explains the rerankers' errors, which occur when the context fails to rule out a more popular entity. Removing the mention's influence fixes many such errors but hurts where the popular reading is correct, because the model's internal prior is weaker than Wikipedia link statistics, yet over-weighted relative to the context. Replacing it with link counts, without retraining, avoids this tradeoff and improves accuracy across benchmarks. ED fine-tuning, we find, gains mainly in the mention route. The decision forms well before the final layer, so an early linear readout yields a faster scorer. We plan to release the code. 

---
# Calibrating the weight of normal and abnormal findings in radiology report evaluation 

**Authors**: Lukas Buess, Tri-Thien Nguyen, Hannah Marie Schuster, Paula Andrea Perez-Toro, Tomas Arias-Vergara, Andreas Maier  

**Link**: [PDF](https://arxiv.org/pdf/2612.18376)  

**Abstract**: Automated metrics often weight normal and abnormal findings equally when evaluating generated radiology reports, although omitted or hallucinated abnormalities matter more clinically. Building on the GREEN metric, we introduce OCHRE, which compares generated and reference reports, explains finding-level matches and errors, and scores them using radiologist-calibrated weights that distinguish normal from abnormal findings. The abnormal-finding counts also yield dataset-level precision, recall and F1, providing familiar classification measures. Upweighting abnormal relative to normal findings and excluding errors in normal findings improved agreement with radiologists; adjusting error-type weights gave no further gain. We fine-tuned 18 open-weight models (six families, 270M-8B parameters) and release RadEval-MF, adding 324 radiologist-annotated, text-grounded matched findings to the error-annotated RadEval dataset. OCHRE exceeded GREEN on three radiologist benchmarks (accuracy 0.70 against 0.62; correlations 0.65 against 0.59, 0.49 against 0.39), including one with mainly non-chest reports. Both the new evaluator and revised scoring improved agreement with radiologists. 

---
# DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models 

**Authors**: Yixia Yu, Qingyue Zhu, Shengjie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18366)  

**Abstract**: Masked diffusion language models write in parallel: each forward pass predicts every masked position, and the decoder chooses which predictions to commit. Positions committed in the same pass are sampled independently, so this choice controls how much of the model's joint distribution is lost. Most published decoders commit the most confident positions and were developed for greedy reasoning. When tokens are sampled for open-ended text on LLaDA-8B without semi-autoregressive blocks, top-k and threshold confidence decoders fall into repetition loops in 92-96% of outputs. We propose DADR, a training-free decoder with two stages. A dependence-aware draft (DAD) builds each pass's commit set greedily under a pairwise cost model in which dependence falls with distance and grows with the entropy of both positions; the model is fitted once to counterfactual measurements on a small masked diffusion model and reused unchanged. Spaced revision then redraws every 12th token from a single forward pass, approximating a sweep of single-site Gibbs sampling with 12 passes instead of 768. Because MAUVE does not separate the strongest decoders in this setting, our primary measure is a blind pairwise LLM judge, with each comparison and its decision criterion recorded before decoding. On LLaDA-8B-Base continuation with 96 forward passes, the judge prefers DADR to each of seven baselines that avoid the collapse in 83-92% of pairs (120 pairs per comparison; the preference holds on each of three seeds), at matched wall-clock time. Human text and a same-size autoregressive model are still preferred to DADR, and on greedy math reasoning confidence-based decoders remain far better. 

---
# EventBound-Lit: What Do Narrative Transition Scores Measure? 

**Authors**: Yupeng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18339)  

**Abstract**: Prior work links language-model (LM) surprise signals to human event segmentation of narratives, often as evidence that LMs track narrative structure. We ask what such scores measure. EventBound-Lit derives typed labels for 1,301 sentence gaps in 60 public-domain literary passages from LitBank's expert event and entity spans: an event-onset proxy, character, location, and entity shifts, and their broad union. In a blind audit, two independent readers marked boundaries at 21% of onset gaps and at 2-3% of gaps without an annotated event. We score 33 open-weight LMs with surprisal, KL update, and hidden-state change, and prompt four instruction-tuned models for Yes/No judgments. Signals are selected on development passages and compared on held-out ones with a classifier that sees only local surface form. On the broad union, this classifier ranks transitions more than twice as well as the selected LM score, and regressing the score on surface features roughly halves it. Event onset is hard for every scalar score, even with the whole event in view; a trained probe of hidden states ranks onsets above fixed KL but below surface form. Typed targets with surface controls separate what a score detects from how transitions are worded. 

---
# Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing 

**Authors**: Dongyeon Kim, ChangSu Choi, SunJin Park, Hoyun Song, KyungTae Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.18312)  

**Abstract**: Tool-integrated reasoning (TIR) augments language models with retrieval and computation, but models often use tools even when their parametric knowledge is sufficient, increasing cost and sometimes coinciding with correct-to-incorrect answer flips relative to Tool-Free execution. We study selective tool use as a routing problem under uncertainty. From query-level Tool-Free outcomes, we train a lightweight linear probe on the final input-token hidden state of a frozen backbone to estimate model-specific answerability. Although this pre-generation score is informative, its discrimination degrades near the knowledge boundary. We therefore introduce Adaptive-TIR, a three-band router that directly dispatches high- and low-score queries to Tool-Free and TIR execution, while reserving a bounded short draft ($\leq 80$ tokens) for uncertain cases. Within this band, Probe-Cascade combines the pre-generation score with draft entropy to resolve ambiguous decisions. Across two 8B backbones, eight QA and mathematical reasoning datasets, and retrieval and Python tools, Adaptive-TIR matches or exceeds TIR point-estimate accuracy in 13 of 16 settings while dispatching 19.5-95.4% fewer queries to the TIR policy. It reduces the observed harmful-call rate from 16.6% to 6.6% on average and lowers estimated latency by up to 31%. These results show that model-specific knowledge signals can support selective tool use by concentrating additional computation near the knowledge boundary. 

---
# Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router 

**Authors**: Jia Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18311)  

**Abstract**: Model routing selects a model from a pool of candidates for each query to balance answer quality and inference cost. Current routers rely on training-free priors from pretrained models (e.g., text embeddings) or predictors trained on limited labeled routing data. Yet recent benchmarks show that even advanced routers can underperform the best single model. Prior studies have shown that mixture-of-experts (MoE) models activate different experts across tasks and domains. This observation motivates our central hypothesis: a MoE's internal router can itself serve as an external LLM router.
Our experiments reveal three findings: (1) at the query level, routing patterns capture the capabilities a task requires, (2) at the response level, correct answers from different models elicit similar patterns of expert activation in deep MoE layers, and (3) at the model level, response routing patterns also reflect each model's writing style. More importantly, replacing text embeddings with MoE query routing patterns improves cost efficiency across all twelve advanced routers we evaluate.
Building on these observations, we introduce MoE-as-a-Router (MoER), a model cascade that uses query routing patterns to select an initial model and response routing patterns to decide whether to call another. MoER outperforms all baselines at the best single model's cost on all four benchmarks, with average gains of 2.6--4.9 pp on the four ID splits and 1.7--3.4 pp on the three OOD splits. At 95% of the best single model's score, MoER saves 79.8% in generation and verification costs on average, exceeding their savings by 4.6--45.1 pp. 

---
# Personalising language embeddings reveals structured individual differences in how humans represent meaning 

**Authors**: Fabian Schneider, Helen Blank  

**Link**: [PDF](https://arxiv.org/pdf/2612.18258)  

**Abstract**: People differ in the meanings they associate with words, but how these differences are organised across concepts remains unclear. Here we tested whether individual semantic judgements reveal stable, generalisable structure and whether personalising language embeddings can capture it. We measured semantic geometries using multiple-arrangement judgements across multiple sessions. Participants' judgements were more similar within and across sessions than to those of other people or embeddings. Adapting embeddings to individuals using ten minutes of behavioural data improved prediction of held-out judgements by approximately 45%, with benefits extending to word pairs and words absent from training. Demographic and experiential characteristics predicted both embedding-human divergence and individual departures from shared semantic structure. Individual departures varied systematically across semantic domains and word properties. These findings show that individual semantic differences contain stable, learnable structure that extends across concepts and is associated with demographic, experiential and word characteristics. 

---
# CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information 

**Authors**: Qing Zong, Yue Guo, Zecong Tang, Yisen Gao, Jiayu Liu, Yuxuan Liu, Zhanqiu Zhang, Yiwen Guo, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.18226)  

**Abstract**: World models help large language model agents anticipate action outcomes, but are mostly trained to reproduce the real next observation. When guiding agent decisions, however, such exact predictions waste world-model capacity on irrelevant details that can also bury what the agent needs. We propose CoWISE, which learns the content and form of world-model predictions from the agent's task outcome. A cold start teaches the world model diverse text and code forms. During joint training, the agent keeps or revises each action based on world-model predictions, so the task outcome selects those that help the agent succeed. Unlike prior joint training, where the world model still reproduces the environment and gains only more training data from the improving agent, CoWISE lets it adapt what it expresses as the agent's abilities change. Since both roles share one backbone, the agent in turn internalizes the world model's abilities: beyond anticipating action outcomes, it also learns to locate important world information in real observations. With only 7B and 9B backbones, CoWISE outperforms all baselines and many frontier API-called models on four benchmarks. Analyses confirm both effects: the agent performs well alone and under noisy observations, and the world model's preferred forms vary across tasks but remain consistent across backbones, showing that task outcome indeed shapes them. 

---
# ADMIT: Support-Gated Memory-Write Admission for Document QA Agents 

**Authors**: Joongmin Shin, Gyuho Shim, Hyeonseok Moon, Jaehyung Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.18217)  

**Abstract**: Document QA agents may reuse unverified intermediate answers in later retrieval and synthesis before checking the final answer. We formalize evidence-based storage decisions as Evidence-Constrained Memory Admission (ECMA) and propose ADMIT to separate answer delivery from automatic reuse. ADMIT checks whether each proposed value appears in reader-visible text and permits at most one reread per proposed write. Values failing this check after rereading are withheld from reusable memory, while original answers remain available as tentative outputs. Across three representative agent designs, ADMIT reduces lexical contamination from 13.67% to zero and scores 5.56 pp above an answer-refusal policy with the same zero contamination under a substring-based metric. In controlled downstream QA tests, evidence-based selection yields mean score gains of 3.50 pp over continued storage and 3.33 pp over randomly withholding the same number of writes. With admission unchanged, source excerpts and retries after initial refusals improve base ADMIT's score by 5.86 and 1.11 pp on average, respectively, in separate tests. The rule transfers across eighteen retrieval and document-processing pipelines and five dataset settings while maintaining zero lexical contamination. These results show ADMIT's potential as an agent memory admission system that preserves tentative answers, controls reuse, and supports downstream QA improvements and practical extensions. 

---
# Multi-Candidate Verbalization as a Reactive Measurement Instrument: Taxonomy, Reconciliation, and Bounds under Homogenization and Knowledge Collapse 

**Authors**: An-Sheng Jhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18153)  

**Abstract**: Post-training alignment reduces per-prompt output diversity and concentrates generations on canonical modes, while tightening cross-document information-density dispersion even as pretraining drives within-text uniformity; separately, knowledge collapse and long-tail erosion concerns arise from reliance on AI-mediated knowledge and self-consuming training loops. Multi-Candidate Verbalization (MCV)--including Verbalized Sampling (VS) and weighted multi-estimate prompts--is widely used both as an inference-time anti-collapse intervention and as a measurement instrument for cognitive biases, social stereotypes, and calibration. Treating MCV as a uniform debiasing or anti-collapse cure conflates surface diversity with distributional faithfulness. MCV is a reactive measurement instrument: while it expands surface variation in creative generation, on closed OlympiadBench math training-free distribution elicitation underperformed single-confidence elicitation in Qwen3-4B-Instruct, and VS increases diversity while lowering quality with limited overall benefit on non-creative dialogue/QA (Infinity-Chat, IssueBench). Verbalized and internal probabilities couple tightly with ground truth under synthetic frequency training, yet can diverge from scored token readouts or synthetic target distributions elsewhere. Crucially, instrument reactivity can also bias homogenization diagnostics themselves. To build a comparable measurement foundation, we contribute: (1) a three-axis taxonomy separating elicitation (splitting baselines into D-Choice, D-Prob, and D-Open, plus VS), readout, and reasoning budget; (2) a 2x2xCertainty normative framework; (3) a three-channel token-logprob audit protocol (T_choice, T_prob, T_wt); and (4) a Minimum Reporting Checklist. Shared MCV code and code for related studies are available at this https URL. 

---
# Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements 

**Authors**: Aivin V. Solatorio, Rafael Macalaba  

**Link**: [PDF](https://arxiv.org/pdf/2612.18116)  

**Abstract**: When a language model answers a question from official statistics, a wrong figure in the answer can mislead its reader. Proof-Carrying Numbers (PCN) addresses this by verifying each number shown against an authoritative record. However, a sentence can still give the wrong country or the wrong direction while every number in it is verified. In this paper, we propose Proof-Carrying Claims (PCC), which extends the guarantee from the number to the whole claim. In PCC, the model writes a claim frame, i.e., the shape of a sentence whose fact-bearing words are references to records or to declared relations over them, and a deterministic renderer writes those words. A frame is accepted when five mechanical checks pass, and a connector such as "but" is accepted only when the condition it asserts holds. Verification needs no model call and works on streamed answers. We prove that, under five explicit assumptions about a finite declared vocabulary, an accepted claim is faithful to the records it cites, asserts nothing else and leaves no field of those records unchecked, and we show that PCN is a special case. We implement PCC with adapters for two statistical sources and evaluate it on five research questions. Our relations express 90% of the record-based statements in answers that models wrote without verification for held-out questions. Across 1,000 questions, four models write claims that are accepted on 87% to 95% of first attempts. On 315 false sentences whose numbers are all valid, PCC accepts none, whereas numeric verification accepts 79%, model judges accept 2% to 10% and a plan-and-template baseline accepts 29%. PCC does not stop a model from hallucinating, but it guarantees that no hallucinated statement about the records is displayed as verified. The guarantee does not extend to the choice of records or to text outside claims. 

---
# Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids 

**Authors**: Vansh Bhatia, Mehdi Rezagholizadeh, Aref Jafari, Vikram Appia, Zhenyu Gu, Emad Barsoum  

**Link**: [PDF](https://arxiv.org/pdf/2612.18111)  

**Abstract**: Hybrid language models interleave linear-attention or state-space layers with a few softmax-attention layers. Because the recurrent layers encode token order, hybrids pretrained from scratch can drop positional encodings, but the cheap route to a hybrid, upcycling a pretrained transformer, inherits the teacher's rotary embeddings (RoPE) and their limit at the trained length. Gordian removes RoPE during upcycling, with no pretraining, once two things are right. Timing: removed late in distillation, RoPE costs 7.3 points that the model never recovers; removed on random steps early, it costs little. Memory: past the trained window the hybrid fails not in attention but in the linear layers that now carry position, which keep more history than they saw in training; a training-free memory floor and attention temperature correct this, and CARVE places the attention layers. On eight hybrids from four base models, our NoLo models stay within 3 points of their RoPE twins inside the trained window in 22 of 24 cells and match or beat them at 256k, four times the trained length, while decoding 3x faster than the dense base with 3% of its KV cache. On natively pretrained Qwen3.5, NoPE leads its RoPE twin at 2B and is level at 4B except at 128k; pretrained from scratch, it also beats RoPE. (Code and models will be released soon.) 

---
# CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications 

**Authors**: CAMEL-AI.org, Guohao Li, Wendong Fan, Ziyi Yang, Aznaur Aliev, Ahmed Awelkair, Canyu Chen, Hongyi Chen, Junting Chen, Linyao Chen, Zikang Chen, Ziqi Chen, Lixue Cheng, Zifeng Ding, Yiqun Duan, Peilin Feng, Hejia Geng, Hasan Abed Al Kader Hammoud, Rui Han, Hesam Sheikh Hassani, Yuan He, Bonian Hu, Xianglong Hu, Shengsong Huang, Hani Itani, Xiaotian Jin, Neil Johnson, Shiyang Lai, Wenxuan Li, Yue Li, Yihan Lin, Yuzhe Lin, Lihua Liu, Yuzhen Mao, Rishabh, Jino Rohit, Yachao Shang, Parth Sharma, Qijia Shen, Xiangyu Shi, Yunmeng Shu, Ishneet Sukhvinder Singh, Zhilong Song, Tao Sun, Tanuj Taneja, Maoquan Wang, Yifeng Wang, Keli Wen, Bowei Xia, Chengxing Xie, Yao Xie, Yuqin Xie, Yujie Xiong, Huihui Xu, Tianqi Xu, Anjie Yang, Qianshuo Ye, Ziyu Ye, Lei Zhang, Puzhen Zhang, Qizheng Zhang, Tong Zhang, Wenjun Zhang, Yuwen Ebony Zhang, Zaibin Zhang, Zecheng Zhang, Zeyu Zhang, Yue Zhao, Yunfei Zhao, Waleed Alzarooni, Chios Chen, Liheng Chen, Sixiang Chen, Sizhou Chen, Lawrence Leroy Tze Yao Chieng, Wuzhenhan Dai, Tianyu Fu, Xin Guo, Zhaoyang Han, Jonathan Hedley, Enhao Huang, Siqi Huang, Xingyue Huang, Zhiqi Huang, Xiangru Jian, Shufan Jiang, Can Jin, Xuanfa Jin, Komal Kumar, Yueming Lai, Yutao Lai, Huatao Li, Hao Liang, Kevin Qinghong Lin, Tengxuan Liu, Zhuohan Long, Samuele Marro, Wei Pang, Kanglu Pei, Siyuan Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.18082)  

**Abstract**: While research on multi-agent systems has shown their potential to handle increasingly complex tasks, we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose CAMEL, a multi-agent framework built on four core principles: evolvability, scalability, statefulness, and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed for both autonomous coding agents and human developers. We empirically evaluate the framework on 30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is open-sourced under the Apache-2.0 license and has received over 18,000 stars and 2,200 forks. 

---
# PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding 

**Authors**: Lingxiao Fu, Tianci Meng, Wenji Wang, Haoyu Li, Xiaotong Ji, Rui Zhai, Ke Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18073)  

**Abstract**: Under a fixed verification budget, tree-based speculative decoding trades branching width against path depth, limiting the target model to one bonus token once verification reaches a leaf. Previewing a draft tree with an intermediate proxy identifies a promising path, yet pruning existing branches cannot add tokens beyond its leaves, while redrafting within the round risks duplicate prefix-cache overhead and cascading rejections from proxy errors. To address these challenges, we introduce PivotDraft, which adds a shared-cache FP8 preview-and-redraft stage before single-pass BF16 verification. Reading the target's confirmed BF16 KV cache directly, the FP8 proxy traces a provisional trunk and predicts an in-tree or off-tree endpoint, from which the parallel block drafter expands a continuation subtree. Across five datasets (HumanEval, MBPP, GSM8K, MATH-500, and Stanford Alpaca) on Qwen3-4B and Qwen3-8B under greedy decoding and temperature-one sampling, PivotDraft raises mean acceptance length to 16.75-19.57 tokens with exact token-level equivalence to the same-width BF16 reference, achieving 7.54-13.07x end-to-end speedup over BF16 autoregressive decoding and outperforming the fastest tuned direct trees by 9.28%-13.87%. 

---
# Self-Awareness in Frontier Language Models 

**Authors**: Pengrui Han, Peiyang Song, Xueqiang Xu, Ge Liu, Jiaxuan You  

**Link**: [PDF](https://arxiv.org/pdf/2612.18003)  

**Abstract**: A model that can predict its own behavior can help users decide when to rely on it and help researchers monitor its behavior. Prior work has studied self-prediction on a limited amount of individual tasks using fixed datasets, limiting the generality of any finding derived and of measurement framework itself. We argue that this form of self-awareness should be a top-level dimension of model evaluation, parallel to, for example, robustness and generalization. We introduce the Self-Awareness Index, a scalable framework that measures the alignment between a model's predictions and observed behavior. It requires no reference answers and can be seamlessly generalized to new behaviors, tasks, and models. We evaluate 18 frontier models on five behavioral categories using 12 datasets spanning six general task domains, measuring accuracy, discrimination, and privilege. Our evaluation reveals three core patterns. First, models often predict the direction of differences in their behavior across questions even when their numerical predictions are inaccurate. Second, results on a single task vary substantially, but a stable ordering of models emerges once tasks and behaviors are combined. Third, models that predict these differences well for one behavior tend to do so for the others, suggesting a general component of self-awareness. 

---
# Logits Don't Lie: Simple Supervision Rapidly Calibrates Reasoning Models 

**Authors**: Anirudh Chari, Anton Levonian, Joseph Ortega  

**Link**: [PDF](https://arxiv.org/pdf/2612.18000)  

**Abstract**: Despite great advances in the reasoning capabilities of large language models (LLMs), even highly accurate models can give confidently wrong answers, making them unreliable for consequential decision-making. State-of-the-art approaches to confidence calibration in reasoning models, such as reinforcement learning with calibration rewards (RLCR), train the LLM to reason about its own uncertainty in natural language and output a numerical confidence score. Hypothesizing that probabilistic reasoning in natural language is a costly learning target, we instead turn to next-token probabilities as a direct, differentiable signal for confidence estimation. We introduce lie-detector supervised fine-tuning (LD-SFT), which learns a confidence readout from next-token probabilities using graded answers. When evaluated against RLCR on BoolQ, LogiQA 2.0, and HotpotQA-Modified using Qwen3.5-2B, LD-SFT consistently yields lower held-out Brier scores and comparable answer accuracy, while providing a 4.5-20.2$\times$ reduction in training GPU-hours and a 7.8-24.5$\times$ reduction in generated training tokens. When applied after group relative policy optimization (GRPO), LD-SFT also significantly improves confidence estimates while preserving the frozen model's reasoning and answers exactly. 

---
# Learning to Revise When Updates Arrive Mid-Reasoning 

**Authors**: Kaiwen Zhong, Yuchen Gao, Yilun Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.17973)  

**Abstract**: Users often update the details of a request while a model is in the middle of producing a reasoning trace to solve it. An update can invalidate parts of the reasoning the model has already done, requiring it to reflect what has changed while preserving what remains correct. Recent work shows that such interruptions and request updates substantially degrade model performance, even though the model can solve the updated request if it is given upfront. We extend the prior work's evaluation with new protocols for in-depth analysis and present a method to improve this ability through training. Our training uses an automated pipeline to synthesize training data, where a model needs to revise the parts of its reasoning invalidated by information updates while preserving the useful content of the reasoning. We then design reinforcement learning rewards to separately credit such revision and preservation. Our training brings significant and generalizable improvement to the model's robustness to updates, with accuracy gains of 4.1-8.6 percentage points on new datasets outside of the training domain. 

---
# Removing Position Bias in Decision Models 

**Authors**: Delip Rao, Chris Callison-Burch  

**Link**: [PDF](https://arxiv.org/pdf/2612.17970)  

**Abstract**: Decision models return a probability for each option in one forward pass, which makes them cheap judges and classifiers. On the 600 multiple-choice questions in the test split of the typed-decisions benchmark, cyclic shifts of the options changed about 10% to 41% of the answers of 4 of 5 deployed models. An accuracy measured at one ordering therefore need not hold at another, and removing the dependence by averaging over orderings takes dozens of passes per question. On attention-only transformers, scoring each option in its own masked branch of a shared prefix removes this dependence in one pass. In the hybrid model Qwen3.5, however, 3 of every 4 blocks are Gated DeltaNet (GDN) layers, whose recurrent state the attention mask does not reach. We introduce Rev, decision models fine-tuned from Qwen3.5. Rev places the options and questions of a request in one prefix trie but runs the GDN layers along each option's path from a fresh state, so in exact arithmetic no option's score depends on the others. We also ran Rev with the attention mask alone, an execution it was not trained under, and reordered only each question's own options. Counting the 400 multiple-choice questions that no other multiple-choice question precedes in the trie, the 4B model changed its answer on at least 189 and the 27B model on at least 126. That is about as often as matched-size models that read all options in one input, or more. With isolated GDN state, each Rev model changed 1 of those 400 answers. For the 4B model, the trie needed about 7 times fewer forward FLOPs than one input per option. With a canonical packing order and one nondeterministic kernel replaced, both Rev models returned bit-identical bf16 probabilities under every ordering on B200 GPUs with one software stack. Option-order invariance by construction is thus practical on hybrid architectures if prefix sharing also isolates the recurrent state. 

---
# ECS: Error-Clustered Steering for Post-Training Correction of Language Models 

**Authors**: Na Li, Kaiyang Hu, Dunlu Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.17915)  

**Abstract**: Parameter-efficient fine-tuning (PEFT) adapts language models to downstream tasks at low cost, yet PEFT-adapted models can still retain systematic residual errors. Existing activation-steering methods often rely on a single global direction, which can obscure heterogeneous error patterns and limit correction on complex tasks. We propose ECS (Error-Clustered Steering), a low-cost post-training correction framework for PEFT-adapted language models. ECS further improves task performance after PEFT without retraining the base model or introducing additional trainable parameters. Experiments across classification and generation tasks indicate that ECS can provide additional gains after adaptation, particularly when residual errors exhibit heterogeneous structure. 

---
# Benchmarking Chinese Database Question Answering from Source Discovery to Final Answers 

**Authors**: Bo Li, Mingda Wang, Shikun Zhang, Wei Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.17886)  

**Abstract**: Database question answering lets users analyze structured data in natural language. A system must find the relevant data, perform the analysis, and report what the evidence supports. We introduce the Chinese Database Question Answering Workflow (CDBFlow) benchmark. Given a Chinese question, systems select databases and tables from the full catalog. CDBFlow organizes about 7.89 million rows of public data into 152 tables in 14 SQLite databases. It contains 40,000 training examples and 1,000 test questions on held-out reference tables. The questions cover single-table, within-database multi-table, and cross-database analyses, as well as unanswerable requests. The ground-truth annotations identify the source tables and analysis steps. They include executable reference SQL, intermediate query results, and a Chinese reference answer. Across nine systems, the highest mean final-answer score is 55.21 out of 100. CDBFlow's step-level annotations make it possible to examine the evidence behind these scores. On some cross-database questions, replaying the reference SQL confirms that an alternative table can produce the same intermediate result. The recorded results also reveal cases where systems identify the right entities and then retrieve incorrect or incomplete values. For unanswerable questions, the annotations distinguish missing data from cases where available records cannot be linked as the question requires. 

---
# HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents 

**Authors**: Ning Wang, Zhengxin Zhang, Maosen Tang, Sainyam Galhotra, Claire Cardie  

**Link**: [PDF](https://arxiv.org/pdf/2612.17878)  

**Abstract**: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous action, and the previous observation. We retain the guided trajectories that pass verification and remove the guidance before training. The agent is then trained on these trajectories together with the verified trajectories of its attempts. We evaluate HARVEST on five benchmarks with three models. Compared with the strongest baseline for each setting, HARVEST raises average pass@1 by 4.9, 3.7, 2.3, 4.9, and 0.4 percentage points, pass@2 by 6.2, 4.3, 2.4, 3.8, and 0.7 points, and pass@3 by 6.3, 3.9, 1.9, 2.5, and 0.9 points on ToolQA-D, ToolQA, MATH, FinQA, and BIRD, while reducing training compute by 88%. 

---
# Slot-Filling Machines? Type frequency and distributional skewness condition learning of abstract slots in English NPN constructions 

**Authors**: Wesley Scivetti, Ethan Gotlieb Wilcox, Nathan Schneider  

**Link**: [PDF](https://arxiv.org/pdf/2612.17869)  

**Abstract**: Slot-filling constructions, in which a fixed frame surrounds a variable slot or slots, are commonly found across the world's languages. For example, in English Noun-Preposition-Noun (NPN) constructions, two copies of a noun are connected by a preposition, e.g., day to day or shoulder to shoulder. How do learners generalize about what lexical items can fill the slot? We hypothesize that the productivity of the pattern that is learned will be sensitive to three key properties: the number of unique words that occur in the slot (type frequency); whether the distribution of these words is Zipfian (skew); and whether there is indirect evidence of productivity from related constructions. Using English NPNs as a testbed, we create counterfactual pretraining corpora that vary along each of these dimensions, and test whether language models trained on these counterfactual corpora learn a productive pattern. Results provide evidence for effects of type frequency and distributional skewness, and a role for indirect evidence especially for less frequent NPNs. Our study is the first to apply counterfactual pretraining to test preexisting hypotheses about productivity of slots in open-slot constructions. 

---
# The Semantic Structure of Frame-Based Embedding Spaces 

**Authors**: Bach Phan-Tat  

**Link**: [PDF](https://arxiv.org/pdf/2612.17773)  

**Abstract**: Distributional semantic models typically represent lexical meaning through co-occurrence with other lexical items. In this study, we explore an alternative definition of distributional context based on semantic frames, constructing lexical representations solely from word-frame co-occurrences. Using both count-based and predictive representations, we investigate the linguistic and geometric properties of the resulting semantic spaces. Evaluation on WordSim-353 reveals stronger alignment with similarity than relatedness judgements, with count-based representations outperforming SGNS across all evaluated benchmarks. Further analyses reveal two levels of global organisation: lexical items sharing dominant frames exhibit significant co- hesion, while hierarchical clustering reveals broader conceptual groupings. Local organisation within individual frame groups, in contrast, appears to reflect finer-grained functional similarities. These findings demonstrate the potential of semantic frames as distributional contexts and highlight how the definition of context shapes the semantic structure of lexical representations 

---
# Cultural Alignment in Large Language Models: Temporal Shifts and Version Effects Across Languages and Subcultures 

**Authors**: Tim Schlippe, Mustafa Tuna, Baskhad Idrisov, Kristina Schaaff  

**Link**: [PDF](https://arxiv.org/pdf/2612.17771)  

**Abstract**: Large language models (LLMs) are deployed worldwide and interact with users from diverse cultural contexts. Prior work has measured cultural alignment using survey-based frameworks such as the World Values Survey (WVS), showing that LLM responses can reflect cultural value patterns and vary across cultures [1]-[4]. However, less is known about whether such alignment exhibits temporal shifts and version effects across measurement points and GPT models, especially across languages and regional subcultures. We therefore examine WVS-based cultural alignment in the GPT model family as a dynamic property, using the WVS across five languages and ten regional subcultures. We evaluate GPT-4 at two time points (01/2024 and 09/2025) and compare it to GPT-3.5-turbo and GPT-5, measuring alignment as the normalized distance between LLM responses and human reference responses. Results reveal substantial temporal instability and language-dependent version effects: Between 01/2024 and 09/2025, GPT-4's distance to human reference responses increased in English (+31%) and German (+46%), while remaining stable in Spanish and Portuguese. At the same time point (09/2025), GPT-5 shows lower distances than GPT-4 across all five languages, whereas the end-to-end change from GPT-3.5-turbo to GPT-5 is mixed, improving for Spanish (-54%) but worsening for German (+70%). Alignment also varies across regional subcultures (e.g., EN-US vs. EN-GB) and cultural dimensions (e.g., Trust, Autonomy, Postmaterialism). These findings suggest that WVS-based cultural alignment estimates in the GPT model family should not be treated as fixed, since they can differ across measurement points, languages, regional subcultures, and model versions. 

---
# Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning 

**Authors**: Ramraj Chandradevan, Sayontan Ghosh  

**Link**: [PDF](https://arxiv.org/pdf/2612.17704)  

**Abstract**: Dense language models frequently store two related atomic facts yet fail to combine them within a single forward pass, a discrepancy termed the compositionality gap. A prominent mechanistic hypothesis attributes this failure to insufficient remaining depth: the bridge entity is resolved too late in the forward pass for downstream layers to retrieve the second fact, as evidenced by partial repairs when late hidden states are patched back into earlier layers. Pretrained looped language models repeatedly apply a shared layer stack across R iterations, structurally routing intermediate hidden states back into earlier layers. Testing whether native depth recurrence closes this gap, we find that it does not. Across 52,827 real-fact queries and both public pretrained looped families (Ouro-1.4B/2.6B and Huginn-3.5B), additional loops raise single-hop atomic accuracy while conditioned composability fails to surpass dense baselines and drops near zero on co-occurrence-free queries. Under controlled synthetic fine-tuning on fictional facts, latent accuracy remains zero on unseen test compositions even as per-loop probing shows the bridge entity becoming progressively more decodable across loops. Causal interventions across both Ouro and Huginn establish why: each loop recomputes its prediction from prompt-prefix states rather than reusing the previous loop's last-position state, and that last-position state remains unable to drive second-hop prediction even when source-entity re-reading is masked. We conclude that current looped training recipes do not incentivize cross-loop reuse of intermediate factual states: models continue to recompute from prompt tokens across loops, and latent bridge representations, even when formed, fail to trigger the second hop. 

---
# From Patient Journeys to Medical Evidence Graphs - Optimizing Clinical Question Answering with Structured Memory 

**Authors**: Bhargav Shandilya, Ashkan Jeddi, Mariyam Amir, Mohammadmahdi Shokri, Saman Zarandioon  

**Link**: [PDF](https://arxiv.org/pdf/2612.17673)  

**Abstract**: Medical research often requires reconstructing a patient's journey from unstructured clinical notes. The evidence is scattered across many notes, and it must be connected across diagnoses, treatments, and outcomes. Previous work like TRU-PULSE (arXiv:2611.36310) answers such questions with an agentic system made of two agents. A Search agent finds candidate patients, and a Research agent reads their notes and writes an answer with citations. However, the system starts from scratch for every question. We add a structured memory to this system. The system first answers a set of related warm-up questions. During these, the Research agent runs in a new scribe mode and records what it found. It writes four kinds of memory: notes, patients, cohorts, and past investigations. Each memory is linked to the clinical notes it came from. When a new question arrives, the system reads memory first. It searches the original notes only for evidence that memory lacks. On population questions with verified patient lists from the Patient Journey Insight Benchmark, memory raised patient-level F1 from 0.489 to 0.585. It also cut median answer time by 61% and token use by 63%. Memory also reduced answer time and token use on a synthetic dataset of 321 patients and the LongHealth clinical QA benchmark compared to the original Search-Research system, all while maintaining the overall accuracy of the synthesized answer. 

---
# Relevance Is Not Admissibility: When Does Source Conditioning Help Web Fact Verification? 

**Authors**: Gaurav Kumar, Akshay Agarwal, Jasabanta Patro  

**Link**: [PDF](https://arxiv.org/pdf/2612.17649)  

**Abstract**: Web retrieval ranks evidence by relevance, whereas fact verification must decide whether retrieved evidence is adequate for adjudicating a claim. We study this post-retrieval gap with Provenance-Aware Fact Checking (PA-FC), a fixed-evidence framework that preserves the retrieved set and order while describing each item along four dependent axes: claim--evidence relation (F1), source family and leakage sensitivity (F2), a source-level trust prior derived from F2 (F3), and item-level provenance and evidential-role cues combining F2/F3 with visible item properties (F4). These signals are serialized into one compact line per item and jointly consumed with the original evidence; removing this line yields the matched evidence-only control. We evaluate PA-FC on AVeriTeC, PubHealth, RAGuard, and LIAR-RAW using Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Across these different evidence settings, PA-FC improves over the corresponding reference pipelines. Strictly matched comparisons reveal why baseline and pipeline differences must be separated from the effect of source conditioning. The improvements are concentrated in decisions involving mixed, insufficient, or partial support. Information-group ablations and relation-controlled comparisons show that structured source, provenance, and evidential-role information adds value beyond the claim--evidence relation alone. In the relation-controlled comparison, the full description is strongest across all four datasets. We further examine source conditioning with respect to source resolution, source diversity, and fact-check exposure. 

---
# How Widespread Is Accent-Language Confusion in MMS-LID? A Broad Sweep Across African Accents in AfriSpeech-200 

**Authors**: Emmilly Immaculate Namuganga, Mike Mwanje  

**Link**: [PDF](https://arxiv.org/pdf/2612.17648)  

**Abstract**: Language identification (LID) models often label accented speech as the speaker's native language instead of the language spoken. We measure how common this is for facebook/mms-lid-4017 on every clip of 39 accents of English in AfriSpeech-200 (54,550 clips, 2,004 speakers), averaging each rate over an accent's speakers and then over accents. Choosing freely among its 4,017 languages, the model fails to recognize English in more than half the clips for 18 of 39 accents, yet labels English as the speaker's native language for only 4.1% of clips in the average accent, and most errors go to a few regional hub languages (Nigerian Pidgin, Shona, Swahili) and to Occitan. Forced to choose between English and the native language, a probe of its preference, the model picks the native language for 14.5% of clips in the average accent and for more than a quarter of clips in 9 of 39 accents (Pidgin 69%, Yoruba 66%). Three controls qualify this. The own language beats English more often than other accents' languages do for 13 accents, but non-African codes, led by Occitan, beat English even more often, Nigerian English without an L1 label shows a similar pull, and on native-English speech the same codes beat English for only 3%. Pidgin speakers read standard English prompts, so their result reflects accent, not creole. A second model, ECAPA-TDNN, misses English even more often and is pulled toward Swahili. The difficulty is broad, but largely regional rather than tied to each speaker's native language. 

---
# Luxical 2.0: Upgraded Lexical-Dense Embeddings 

**Authors**: DatologyAI Team, Luke Merrick, Troy Dutton, Anshuman Suri  

**Link**: [PDF](https://arxiv.org/pdf/2612.17639)  

**Abstract**: The release of Luxical introduced general-purpose lexical-dense text embedding models lightweight enough to run on commodity CPUs. Luxical showed that the flexibility of pretrained embeddings can be paired with the speed of lexical bag-of-ngrams models, and that distillation can transfer the semantic priors from large transformer embedding models to students operating on dramatically different featurizations of text. With Luxical 2.0 we upgrade the Luxical approach along three distinct axes -- software, architecture, and training -- and release a new open-weights model, Luxical-Two, generalized beyond the English-only domain of Luxical-One. On the software side, the luxical 2.0 release moves the stack onto a single PyTorch runtime for simpler checkpointing and native GPU support, while faster subword tokenization increases end-to-end CPU throughput by over 60%. On the architecture side, we introduce frequency-aware block-sparse n-gram embedding tables that more effectively allocate a fixed parameter budget -- assigning wider vectors to frequent n-grams while keeping co-occurring features separated before the dense network -- and tune the model's core shape parameters to substantially improve downstream quality. On the training side, we broaden the training data distribution across multilingual prose, source code, and technical text while ensembling four complementary teacher models for a higher-quality distillation signal. All code and model weights -- including luxical 2.0, Luxical-Two, and a fine-tuned programming language identification classifier -- are released under the Apache-2.0 license.
Embedding Model: this https URL
Code LangID Classifier: this https URL
Code: this https URL 

---
# Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions 

**Authors**: Brihi Joshi, Yanchen Liu, Rik Koncel Kedziorski, Xiang Ren, Swabha Swayamdipta  

**Link**: [PDF](https://arxiv.org/pdf/2612.17625)  

**Abstract**: Personalization methods often assume access to profiles or interaction histories for known users. We investigate how effectively task-relevant information can be extracted from new users via interaction. Typically, the strength of such interactions is measured by the final task outcome. However, task outcome is an insufficient measure of interaction quality for two reasons: (a) it provides only macro feedback on the interaction as a whole, but not on individual questions, and (b) it does not indicate if further questioning would have helped. We introduce BluePen, a framework to learn what to ask to gain previously unknown task-relevant information, and to learn when to stop when further questioning offers little benefit. During training, privileged user information helps the model critique its questions for missing information or repetition. The model learns from these critiques through self-distillation. At inference time, the model interacts with new users without access to privileged information about them or to question-level critiques. We train BluePen with user simulators exhibiting varied conversational behaviors on three tasks: exercise prediction, medical question answering, and book recommendation. Compared with the strongest baseline for each task, BluePen increases the probability assigned to the correct exercise strategy from 70.45% to 74.66%, the probability assigned to the correct medical answer from 51.93% to 59.35%, and book-recommendation HIT@1 from 27.74% to 29.38%, all without increasing the number of turns. We observe that the questions generated by BluePen are more diverse and shorter than GRPO, and lead to better book rating predictions on a pilot study with real users, without affecting the length of interaction. 

---
# Physics First Exam: Can Frontier Agents Complete Foundational Physics Experiments? 

**Authors**: Zhengzhou Cai, Yuxin Chen, Jiazhou Xu, Shugui Liu, Rui Wang, Xierui Song, Xiangnan He, Xiang Wang, An Zhang, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.17605)  

**Abstract**: Physics advances through two complementary pillars: theory and experiment. Existing efforts to evaluate large language model (LLM) agents for physical law discovery largely focus on the theoretical pillar, where agents solve textbook problems or infer governing equations from pre-collected data. Those that involve experiments typically rely on idealized simulators accessed through programmatic interfaces, leaving unexamined whether frontier agents can conduct a physics experiment under real-world constraints. To fill this gap, we introduce Physics First Exam (PFE), a benchmark of 110 foundational experiments from five disciplines, each reconstructed as an interactive 3D laboratory driven by code. PFE reconstructs each laboratory with visual, physical, and interaction fidelity: the laboratory reproduces the appearance of real apparatus, evolves under its governing laws with realistic measurement errors, and is operated solely through a unified visual interface without privileged access. Given only an experimental goal, agents must therefore carry out the entire experimental procedure themselves, from designing the experiment to obtaining a reliable measurement. In selected laboratories we further alter known physical constants, so that target quantities must be measured and cannot be recalled from textbook knowledge. Across nine frontier model-harness pairs, even the strongest configuration, GPT-6-Astra with Codex, completes only 50% of the experiments, while all open-weight models remain below 12%. Failure attribution further shows that weaker models fail mainly at visual perception and embodied control, whereas stronger ones fail at experimental practice, most often by leaving measurement errors uncorrected. These results indicate that reliable experimentation under real-world constraints, a prerequisite for discovering physical laws, remains beyond current agents. 

---
# EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations 

**Authors**: Hyesung Jeon, Horia Margarit, Khushi Gupta, Jinwon Lee, Jae-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.17597)  

**Abstract**: Typed decisions have emerged for large language model agents to make frequent decisions efficiently in dynamically changing contexts. This efficiency comes from fast prefill-based option scoring instead of slow generation, but the scoring is largely biased by the option order. Permutation at runtime reduces this bias error by averaging the scores over several option orders (Layouts). However, its computational cost grows in proportion to the number of Layouts, up to K! for K options, so making it efficient yet accurate remains a challenge. We introduce EfficientJev, a novel data-free framework that accelerates typed decisions without post-training or calibration. EfficientJev introduces the Binary Balanced Layout set that largely reduces the order bias with only O(log K) Layouts. We extend this approach with cross-Layout KV reuse, which approximates the given Layout set from a few exact Layouts, and propose permutation-aware sparse inference, both of which further reduce latency for any given Layout set. Across 16 models and 18 benchmarks, EfficientJev achieves higher accuracy than prior works at 1.3 to 3.8x lower latency and matches or exceeds reasoning on most models at 8.5 to 156x lower latency. 

---
# Transformer-in-Paper and The Next Word Lab: An open hands-on resource for language-model literacy 

**Authors**: Vijayaraj Nagarajan, Yingyos Jittayasothorn, Rachel R. Caspi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17593)  

**Abstract**: Language-model interfaces reveal little about how text predictions are computed or how training differs from inference. We developed Transformer-in-Paper and The Next Word Lab, an open-source educational resource connecting manual arithmetic to model training, domain adaptation, and the distinction between prediction and factual verification. Designed for researchers, educators, administrators, and students without programming or advanced mathematics, the package combines printable worksheets, a web-based softmax calculator, a visual bridge, and a containerized application. Learners calculate a scalar attention-inspired mixture, score candidate next tokens, and update output weights using a short story with 93 unique vocabulary pieces. They then inspect a 1.1-million-parameter causal transformer trained on synthetic stories and compare a pretrained 360-million-parameter SmolLM2 model with a version adapted through low-rank adaptation to 14 experimental autoimmune uveitis publications. We evaluated the package in a 110-minute workshop attended by 12 National Institutes of Health biomedical researchers and trainees, with 10 matched pre/post respondents. Mean core mechanistic scores increased from 1.60 to 3.10 out of 5 (paired t-test, p = 0.0046; Cohen's d_z = 1.18), and total multiple-choice scores increased from 2.50 to 4.10 out of 9 (p = 0.0084). Database-lookup distractor selections decreased from 50% to 0%, and correct next-token probability interpretations increased from 20% to 70%. Confusion between inference and weight updating persisted, and task-suitability judgments did not improve. In this single-workshop evaluation, the resource was feasible to deliver, improved immediate mechanistic questionnaire scores, and guided refinements incorporated into a standalone instructor's guide (v2.0.0) for independent local delivery. 

---
# SMSPsych: Automated Multi-Label Mapping of Psychological Techniques and Factors in SMS Texts 

**Authors**: Seyed Mohammad Sanjari, Mir Mehedi A. Pritom, Cori Faklaris  

**Link**: [PDF](https://arxiv.org/pdf/2612.17579)  

**Abstract**: Smishing (SMS phishing) is a growing fraudulent threat that relies more on exploiting users' cognitive vulnerabilities rather than technical vulnerabilities. However, most existing defenses tackle this problem as binary classifiers (benign or malicious) that act on message textual and technical features, which lack cognitive or psychological context. In this paper, we frame smishing analysis as a problem of understanding attackers' psychological techniques (PTs) employed within the message to exploit certain user cognitive or psychological factors (PFs). Another major challenge in reliable PF/PT mapping is the absence of ground-truth dataset. To address these challenges, we propose SMSPsych, an automated method that takes in any raw SMS text message as input and maps it to corresponding PT and PF labels. We use three proprietary frontier LLMs (Claude, GPT, and Grok) only to propose candidate labels that are finalized through human review. We then evaluate eleven configurations of substantially smaller mapping models on a corpus of 2,110 labeled (smishing and benign) SMS messages, including five generative models (with 3.8B-9B parameters) under zero-shot prompting and low-rank fine-tuning, and a fine-tuned 110M-parameter encoder. It is important to note that smishing detection and evaluating their accuracy are outside the scope of this paper. Overall, our results show that compact models can support multi-label mapping of SMSes to PT and PF labels. 

---
# Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement 

**Authors**: Jiayang Shi, Zhichao Sun, Tao Ji, Tao Gui, Qi Zhang, Xuanjing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17562)  

**Abstract**: Sparse attention limits attention computation to selected tokens, but its indexer can still require an expensive search over the full prefix. We present \textsc{LIGER}, an indexer that targets the distinct bottlenecks of prefill and decode. During prefill, low-bit scoring with query and head grouping makes expanded candidate pools affordable; per-query refinement then uses native indexer scores. During decode, low-bit score bins accelerate selection while retaining native FP8 scoring. Operand reuse, shared candidate storage, and kernel fusion reduce memory traffic. On DeepSeek-V3.2 at 128K context, \textsc{LIGER} achieves $6.74\times$ prefill-selector speedup with $98.34\%$ retrieval recall and up to $1.67\times$ end-to-end speedup. Evaluations on DeepSeek-V3.2 and GLM-5.2 show broadly preserved downstream quality, with most metrics dropping by under one percentage point. 

---
# DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology 

**Authors**: Xiaopeng Li, Kunpeng Du, Jishu Wang, Yuhang Zheng, Shaoheng Xie, Xuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17493)  

**Abstract**: Knowledge Base Question Answering (KBQA) increasingly relies on Large Language Models (LLMs) to generate executable logical forms (LFs), yet existing semantic parsing pipelines still treat LFs largely as flat token sequences and retrieve relations through broad global searches. This mismatch weakens complex LF generation and creates large, noisy retrieval spaces. We propose DAG-KBQA, a topology-aware framework that exploits the intrinsic Directed Acyclic Graph (DAG) structure of LFs for both generation and retrieval. DAG-Guided LF Generation decomposes semantic parsing into source node identification and LF structure construction under unified instruction tuning, reducing the burden of generating nested logic in a single sequence. DAG-Based Topological Retrieval then grounds relations by traversing the generated LF topology and restricting each retrieval step to local 1-hop neighborhoods, replacing global combinatorial search with structure-constrained exploration. Experiments on WebQSP and CWQ show that DAG-KBQA achieves state-of-the-art performance in both F1 and Accuracy. Further plug-and-play evaluation shows that the topological retrieval module can be integrated into existing semantic parsing methods and substantially accelerate their retrieval stage. 

---
# What Is Language? An Algebraic Approach to Its Geometry 

**Authors**: Emmanuel Roche  

**Link**: [PDF](https://arxiv.org/pdf/2612.17492)  

**Abstract**: We introduce the foundations for a formal theory of language organized in two parts: a geometry of possible languages and the principles of optimization, within the constraints of that geometry, through which particular languages are realized. This article develops the first aspect and leaves the second, namely optimization procedures, largely open. Our starting hypothesis is that the ability to perceive abstract symbols superposed on a discrete sequence is fundamental to human language; fundamental and nearly sufficient. We formalize this capacity using $\gamma$-spaces, which generalize strings in a free monoid by allowing superposition as well as concatenation. These spaces carry a natural partial order and support mappings we call $\gamma$-transformations. Using graph rewriting rules that can compare $\gamma$-spaces under this order and apply $\gamma$-transformations, we define a sequence of language classes and show how the same formalism can recognize sentences, decompose them, and use context to reconstruct implicit material. We show how learning under these constraints can be formulated as a search for a model of minimum description length that recognizes the observed sentences and preserves their assigned meaning classes. 

---
# SEISMOS: A Statistical Signal Detection Framework for Semantic Chunking 

**Authors**: Ishtiak Mahmud Saad, Mominul Islam, Shahriyar Zaman Ridoy, Md Manjurul Ahsan, Azmine Toushik Wasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17483)  

**Abstract**: Chunking is a hidden bottleneck in dense retrieval and retrieval-augmented generation (RAG): it determines the units that can be indexed, retrieved, and used as evidence. Yet most systems still segment documents with fixed token windows or globally thresholded similarity drops, treating chunking as an engineering heuristic rather than a statistical decision. We propose SEISMOS, a statistical signal detection framework for semantic chunking. SEISMOS models consecutive sentence-embedding cosine similarities as a document-level signal and derives boundary decisions from the null hypothesis of no semantic transition. Across four development BEIR corpora, we establish three corpus-invariant properties: bimodal document structure, rapid survival decay of shallow local minima, and positive lag-1 autocorrelation. These properties show that boundaries should be detected by variance-normalized deviations, not by document means or global thresholds. Accounting for autocorrelation yields a normalized discrete Laplacian detector with a single interpretable decision rule. On five BEIR benchmarks, SEISMOS consistently improves over fixed-length, recursive, and production semantic chunking baselines under one fixed configuration, and transfers without retuning to a held-out TREC-COVID corpus. It remains competitive with strong fixed-length chunking on long-document (DAPR, ConTEB) and multilingual (MIRACL) retrieval across four encoders, and in end-to-end RAG on LongBench it retrieves better-ranked evidence and yields more faithful answers at 15-23x lower preprocessing cost than production semantic chunkers. Our results suggest that the boundaries needed for effective retrieval are already encoded in embedding-similarity signals, and that principled, efficient, LLM-free chunking can be obtained by detecting them statistically. Project page: this https URL 

---
# On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant 

**Authors**: Joseph Walusimbi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17480)  

**Abstract**: Speech recognisers trained mostly on Western English make many errors on East African accented English, and offline phone assistants cannot fix this with larger models. We adapt English-only Whisper tiny, base and small models in two steps, first to the accent and then to the individual user, and run the second step on the phone. On the East African subset of AfriSpeech-200 (eight accents, 83 unseen test speakers) we report dataset issues that change conclusions: recordings duplicated across splits, read-aloud punctuation that the references omit, and glued words. A LoRA adapter on this http URL lowers word error rate from 0.279 to 0.169, better than a full fine-tune of whisper-medium, but raises LibriSpeech error from 0.036 to 0.055; halving the update before merging removes the forgetting and lowers accented error to 0.153. For the user, the assistant enrols the voice from five minutes of read sentences and trains a personal adapter on the device, with a backward pass written in this http URL's tensor library whose gradients match PyTorch. On ten held-out speakers this lowers this http URL error by 3.4 percent relative on top of the accent model, and from 0.329 to 0.202 on the stock model for all ten; twelve held-out sentences decide whether the personal model is used. In a first on-device enrolment, word errors on those sentences fell from 22 to 10 of 109. A wake-word detector for the assistant's name makes 0.53 false accepts per hour on held-out East African speech at 89 percent recall. The models run unchanged in this http URL after quantisation; on a 2017 phone the adapted this http URL is more accurate than stock this http URL at half its latency. 

---
# A Biomedical Text Corpora Dataset for Interpreting Clinical Vision-Language Models 

**Authors**: Jiemin Liang, Corey Miller, Yiming Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.17478)  

**Abstract**: Vision-language models (VLMs) are increasingly applied in biomedical imaging. However, their opaque internal representations hinder transparency and interpretability in clinical contexts. Recent explainable AI techniques, such as TextSpan interpret VLM components using concise descriptive phrases, yet existing corpora lack the breadth of domain-specific terminology necessary to represent biomedical imaging concepts. To address this limitation, biomedical imaging phrases were compiled from four complementary sources: RadLex, Radiology Objects in Context Version 2 (ROCOv2), POCUS Atlas descriptions, and MIMIC-CXR reports. Dataset construction included removal of exact and semantic duplicates, category-relevance assessment by three large language models, recategorization, and manual quality control. The resulting dataset comprises 2,750 concise phrases, each annotated with one of nine validated semantic-category labels. This domain-specific vocabulary facilitates interpretation of biomedical VLM representations, supports concept-based retrieval and annotation, and advances research on transparent medical artificial intelligence systems. 

---
# When High Accuracy Misleads: Unequal False-Positive Risk and Bias in AI-Text Detection 

**Authors**: Muhammad Islam, Muhammad Yousaf Rehman  

**Link**: [PDF](https://arxiv.org/pdf/2612.17477)  

**Abstract**: AI-text detectors are increasingly studied for educational assessment. Of their two errors, one falls on the student: a false positive, where authentic work is marked as AI-generated. Detectors are judged by overall accuracy, which counts the mistakes but not who they fall on. We examine this with PROBE (Protocol for Robustness and Bias Evaluation), holding out one of 15 topics at a time from 44{,}861 student assignments and scoring only the topic withheld. Every verdict is joined to the grade an independent rater gave the same work. False-positive rates on authentic writing then rise at every step, from 0.92\% at grade 1 to 5.18\% at grade 6, a 5.6-fold difference. The most highly graded writing carries the greatest risk of being wrongly flagged. Within grade bands, flagged work carries denser formal discourse markers than passed work, consistent with the detector responding to formal register rather than grade itself, though our design does not establish it. These detectors look strong by conventional measures, averaging 98.11\% and 98.18\% on the unseen topic. Yet an authorship-blind control counting only word frequencies averages 98.88\%, so accuracy alone does not establish authorship detection. High aggregate accuracy can therefore coexist with unequal false-positive risk, and evaluation for educational use should report how errors are distributed across students, not accuracy alone. Corpus, code and per-fold results: this https URL 

---
# SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation 

**Authors**: Arijit Banerjee, Anush Sankaran, Tanujay Saha, Pamela Bhattacharya  

**Link**: [PDF](https://arxiv.org/pdf/2612.17476)  

**Abstract**: Static PDF question-answering benchmarks that measure an LLM's capability to understand enterprise documents have a shelf life. Once released, they are memorized, leaked into training data, become stale, and over-fit within a release cycle. Our research aims to stop shipping one more static corpus and ship the benchmark generator instead. In this paper, we introduce SynthDocQA, a reproducible pipeline that generates synthetic, enterprise-style PDF benchmarks on-the-fly. In our approach, a document intermediate representation (IR) factorizes each document into five independent axes, enabling controllable generation of diverse and structurally complex content. To approximate enterprise appearance, we combine layout templates distilled from 201,834 real enterprise PDF document pages. Using SynthDocQA, we provide a reference benchmarking dataset: 100 PDF documents, 2,451 pages, and 9,798 QA records across 41 enterprise domains, produced without any human annotation effort. The same corpus can be used to evaluate three different research problems: (i) document QA for LLMs and VLMs, (ii) PDF parser fidelity, and (iii) intrinsic dataset quality. Across 14 models with multi-judge scoring, the best reported mean QA accuracy is 55.4% with ground-truth Markdown as input and 56.8% with rendered PDFs as input, distinguishing reasoning over structured text from end-to-end document understanding. When this snapshot saturates, the next harder slice is one configuration change away. 

---
# Language Reshapes Experiential Learning in Humans and Machines 

**Authors**: Ellen Su, Divya Srinivasan, Mark K. Ho, Todd M. Gureckis  

**Link**: [PDF](https://arxiv.org/pdf/2612.17475)  

**Abstract**: Humans acquire knowledge through two profoundly different routes: explicit instruction through language, and implicit experience accumulated through action. How these sources reconcile to guide decisions is poorly understood. To study their integration, we introduce the Instructed Bandit Tasks (IBT), eight sequential decision-making problems in which participants earn rewards while given natural-language hints conveying partial information about the task environments. Across two large (N=337 and N=300) behavioral experiments, linguistic hints improved performance and systematically reshaped choice trajectories. We propose modeling these effects with a hierarchical Bayesian RL agent, which treats language as a probabilistic constraint over beliefs, and compare it against Centaur, a language model fine-tuned on human behavior. Both models predicted which hints improve learning, and Centaur additionally reproduced when language hurt performance or lost its benefit under additional experience. Their complementary strengths suggest that normative and data-driven cognitive models can together capture the nuances of human learning. 

---
# Selective Tool-Context Calibration for MCP Agents 

**Authors**: Toshiaki Sota, Mitsuhiro Nakayama, Takehiko Yamaguchi, Michiaki Tatsubori  

**Link**: [PDF](https://arxiv.org/pdf/2612.17474)  

**Abstract**: Zero-intervention Model Context Protocol deployments expose the full tool pool with original descriptions, but small open-weight LLMs struggle with large distracting pools, and full-pool prompting is costly or infeasible. We study selective tool-context calibration for frozen small LLMs: a training-free, accuracy-only calibration gate replaces an axis's fixed default only when the calibrated choice's advantage is statistically supported out-of-fold (query-level lower confidence bound, nested leave-one-case-out). On extended MCPToolBench++ (685 tools; pools 32-256; eight local small LLMs), the verdict is asymmetric: the retriever configuration (dense, lexical, hybrid fusion, local-LLM query expansion), selectable by gold-tool recall without target-LLM generations, passes, while generation-based context-assembly calibration (retrieval depth K, description variant v) fails at every granularity, also post hoc under a uniformly re-authored corpus. 

---
# BIAS-LL: Understanding Bias in Legal Natural Language Processing 

**Authors**: Xinyu Hu, Steven H. H. Ding, Shaocong Xie, Feifan Li, Jun Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.17473)  

**Abstract**: Bias in legal natural language processing (NLP) can distort factual assessments and reinforce unfair treatment in decisions affecting fundamental rights. Existing reviews of NLP and legal applications have not systematically examined how research objectives, reference standards, and legal settings jointly shape the interpretation of bias findings. We present a scoping review of 32 studies between 2017 and 2026, and introduce BIAS-LL, a five-dimensional framework that connects bias characterization, implementation methods, assessment, stated implications, and legal language data through research on bias in NLP technologies and legal ecosystem. Our review identifies reliance on historical reference labels, heterogeneous bias measures, and mitigation outcomes that vary across attributes and criteria, highlighting why task performance alone cannot establish bias reduction or fairer legal treatment. These findings motivate a research agenda focused on legally grounded bias definitions, comparable evaluation, and human-AI workflows to better understand how model outputs influence legal decisions and affected communities. 

---
# Language Models Demand New Computer Science 

**Authors**: Chang Yang, Xinrun Wang, Shuxin Li, Qinggang Zhang, Huachi Zhou, Zhuoyi Lin, Bo Li, Xiao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17472)  

**Abstract**: The emergence of large language models (LMs) as versatile problem-solving systems marks a paradigm shift comparable to the advent of digital computers. Traditional computer science provides theoretical foundations for understanding computational processes through complexity theory, algorithms, and formal methods, this position paper argues that language models require their own distinct theoretical framework, termed as Computer Science of Language Models (CSLM). We identify seven fundamental differences between traditional computing and language model: 1) the propose-solve-verify triad versus the solving-verifying dichotomy, 2) token-based rather than operation-based computation, 3) probabilistic reliability with hallucinations rather than deterministic correctness, 4) native multimodal understanding beyond pixel-level processing, 5) general-purpose capabilities versus problem-specific algorithms, 6) essential two-stage training-inference processes, and 7) inherent knowledge. We argue these differences necessitate new theoretical frameworks, complexity measures, and evaluation methodologies. Then, we define the token complexity as the core concept in CSLM, treating the tokenizer as part of the system, and discuss connections to existing research in scaling laws, memory systems, tool use, and fine-tuning, while identifying critical open questions about LM-complete problems, reliability bounds, emergence phenomena, and multimodal complexity. Drawing parallels to complexity theory's 50-year development, we present a 5-year research roadmap (2026-2030) to build the CSLM for transforming LM development from empirical scaling to principled engineering with rigorous theory and our understanding about the problems, LMs and their relationships. 

---
# Reasoning and learning about injected concepts in language models 

**Authors**: Samarth Bhargav, Mirko Bronzi, Damiano Fornasiere  

**Link**: [PDF](https://arxiv.org/pdf/2612.17471)  

**Abstract**: Language models can, on occasion, correctly answer questions about "injected concepts", i.e., steering vectors added to their activations. This capability, however, remains fragile across models and prompts, leaving open how far it generalizes. To investigate this, we test whether in-context examples help models (i) report properties of the injections and (ii) condition their responses on the identification of specific injected concepts. First, we query models about the magnitude of the injection. Second, we ask them to classify whether an injection was applied at an early, middle, or late layer, across different injected concepts. Third, we prompt models to gate their output conditioned on the detection of a particular concept, e.g., multiply the answer to an arithmetic problem by 2 if, and only if, an "anger" injection is detected. We test five open-weight models, drawn from three families and two sizes. We find that some models achieve near-perfect performance on magnitude or layer classification and, notably, generalize to unseen magnitudes or layers. Some models also learn to condition their behavior on the identification of specific injected concepts, reaching near-perfect accuracy in selected settings, however with substantial variation across models, tasks, and concepts. These results suggest that some models have useful inductive biases for learning to report nontrivial properties of their activations. This capability motivates new potential paths forward in (automatic, or self-)interpretability research. For example, one can use labeled mechanistic interventions (e.g., steering vectors) to calibrate models to read out properties of their activations, then test whether their reports remain informative when queried without the intervention. 

---
# FitKV: Fitting the KV Cache Budget to Each Inputfor Long Context Inference 

**Authors**: Paul Trust  

**Link**: [PDF](https://arxiv.org/pdf/2612.17470)  

**Abstract**: The key value (KV) cache of a large language model (LLM) dominates memory in long context inference. Eviction methods shrink it by keeping the same number of tokens for every input, although how much an input needs varies widely. We ask whether this budget can be set per input without training, and propose FitKV, which reads how strongly the final prompt queries agree on where to attend and sets a budget between a user given minimum and the full prompt. On ten long context datasets, from NarrativeQA and HotpotQA to TREC and PassageRetrieval, FitKV improves on the best fixed budget baseline in ten of twelve settings, and with a minimum of 128 tokens it stays within 0.6 points of the full cache on question answering with Qwen2.5 models, where the best baseline loses 4 to 7 points. The budgets that FitKV assigned show why: it keeps 65 to 87% of the prompt, and a fixed budget of 2,048 tokens comes within 0.5 points of its accuracy, so the gain reflects a larger cache and not a better allocation. The agreement signal varies little between inputs and does not track the cache that an input needs. Code is available at this https URL. 

---
# Text-Enhanced Mask Probability Optimization for Long-Horizon Span-to-Span Attribution 

**Authors**: Zihan Gu, Tianyi Ma, Hua Zhang, Lulu Zhao, Wenbo Su, Yue Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17469)  

**Abstract**: Auditing language models that answer from text far earlier in the sequence requires tracing a generated span to the earlier text it depends on, which may lie in a long prompt or in the response itself, far from the span being explained. We formulate this as "long-horizon span-to-span attribution": the effect of intervening on selected source spans on a fixed later target span, with all other recorded text held unchanged. Propagation-based methods score sources from internal computation and need differentiable or architecture-specific access, while perturbation-based methods measure the target directly but face a combinatorial search whose cost grows with the source. We propose TEMPO (Text-Enhanced Mask Probability Optimization), a black-box method that optimizes a probabilistic mask over source units against the target's likelihood under sampled interventions and decodes the result into a complete ranking across deletion budgets. The decoder uses word and clause structure together with the learned mask probabilities, preserves the best searched set at the search budget, and issues no further model queries, so the number of forward passes is fixed regardless of input length or source--target distance. On four task families spanning retrieval, multi-hop reasoning, mathematical continuation with injected errors and counterfactual multiple choice, TEMPO attains the highest deletion AUC on every task and leads all macro-average faithfulness metrics against seven baselines, at lower cost than the strongest of them. The experiments also show that faithfulness and recovery of annotated evidence diverge: the recall leader changes by task, and a query-matching variant of our pipeline raises reference recall while lowering deletion AUC, indicating that behavioral dependence and annotation agreement must be evaluated separately. 

---
# Millrace: Efficient Pipelined Training for Speculative Decoding 

**Authors**: Si Shen, Chen Chen, Hao-Yuan He, Jiajie Huang, Pengfei Liu, Tingxuan Han, Jiaqi Zheng, Runzhou Liu, Xinqi Li, Zhongzhe Hu, Zhenhua Dong, Guihai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17468)  

**Abstract**: Speculative decoding accelerates large language model inference by using a smaller draft model to propose tokens for the larger model to verify in parallel. Modern drafts learn from the larger model's intermediate features, making their training cost depend on how these features are prepared and delivered. Storing all features for 250B tokens requires 7.68 PB with a 92B model, yet preparing them during training can leave trainers waiting for complete inputs. We present Millrace, a streaming system based on the observation that record selections and reuse can be known before expensive feature computation. Replaying the configured sampler ahead of execution exposes immediate demand and retention value while preserving its selections. This lets the system prepare features for upcoming inputs and retain frequently reused features in fast memory, reducing repeated reads and recomputation. An independent pool of high-bandwidth memory (HBM) Relay workers decouples shared features from producer buffers and delivers the required feature ranges into training inputs. Using this demand, Millrace chooses retention versus reconstruction, schedules contending operations jointly, and compares device partitions as training stages change. For Qwen3-8B, Millrace reduces the time spent on feature preparation and draft training by 40.5-57.6% across 8K-32K compared with the fastest baseline. A 4,432-step production run with a 92B feature producer demonstrates sustained draft training. 

---
# DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks 

**Authors**: Leonardo Cofone  

**Link**: [PDF](https://arxiv.org/pdf/2612.17467)  

**Abstract**: Softmax attention never assigns an exact zero, so every token mixes with every earlier one and each layer pulls representations toward a common average. We measure this pull with the Dobrushin coefficient $\rho$ of each attention matrix ($\rho<1$ means the layer contracts): dense attention contracts in every model we trained, most in the deepest (mean $\rho=0.766\pm0.004$ over 48 layers). To reduce this overlap without losing the distant context, we propose DSALT (Dynamic Sparse Attention with Landmark Tokens): each token attends to a local window whose size it predicts, plus a few distant landmark tokens chosen by a norm-based score, at a cost per token of $O((w+k)d)$ instead of $O(Ld)$. Distant tokens overlap only on the landmarks, and DSALT keeps $\rho\ge0.955$ in every layer of every model. A high $\rho$ alone proves little: a sliding window has $\rho=1$ because it never looks far. We thus replace the distant context with unrelated text: DSALT's predictions change and the sliding window's do not. We compare dense attention, DSALT, a sliding window, and a fixed-stride sparse Transformer in models trained from scratch at 4096 tokens (up to 48 layers, the deepest with three seeds) and grafted into Qwen2.5-3B. At the training length DSALT costs 1 to 3% in perplexity. At 131,072 tokens it reaches 23.9 against 79.6 for dense attention on the 48-layer model. On the seed where all four were trained, DSALT reaches 24.3, and the sliding window (25.8) and sparse Transformer (30.0) also beat dense (86.3): most of the gain is shared by restricted supports, and DSALT has the lowest perplexity among them while still depending on the distant context. At 131,072 tokens DSALT runs 3.6 to 7.3$\times$ faster than FlashAttention; at the training length it is 1.1 to 2.5$\times$ slower. The 48-layer perplexities use a causal landmark selection, within 2.3% of the whole-sequence one used for the latencies. 

---
# Not All Linguistic Capabilities Degrade Equally Under Quantization 

**Authors**: Arunabh Majumdar  

**Link**: [PDF](https://arxiv.org/pdf/2612.17349)  

**Abstract**: Low-precision quantization enables efficient LLM deployment, but its effect on distinct linguistic capabilities is poorly characterised: prior evaluations report aggregate metrics (perplexity, task accuracy), obscuring differential degradation. We evaluate four instruction-tuned models (Qwen 2.5-7B, Mistral 7B, Llama 3.1-8B, Gemma-2-9B) across four NLG tasks (summarisation, dialogue, data-to-text, simplification) and five quantization conditions (4-bit AWQ/GPTQ/GGUF, 2-bit GGUF, 16-bit baseline), measuring lexical accuracy (ROUGE), syntactic well-formedness (grammar error rate), factual consistency (AlignScore), and discourse/instruction-following (GPT-4o-mini judge). Across 92 conditions ($\approx$500 samples each): (1) Friedman tests reject uniform degradation in 84% of model-task-bit-width combinations ($p < 0.05$); (2) factual consistency is more stable than grammar at 4-bit across all architectures (AlignScore mean change: $-1.8\%$, $d = -0.355$; grammar degrades more in 18/27 cells, Bonferroni-corrected); (3) grammar direction is architecture-dependent: Qwen degrades ($+19.0\%$) while Llama improves ($-12.8\%$); (4) grammar improvement on dialogue (3/4 models) is not a length artefact: per-sample length-grammar correlations are near zero, and Mistral falsifies the length hypothesis (output $+34.4\%$ longer, grammar rate $-37.9\%$). Compression does not yield a single robustness profile; it induces capability-specific changes depending on architecture, task, and quantization method. 

---
# The Answer Is Always First, and That Is Where Small Models Are Weakest: Position Bias in LLM Tool Selection on MetaTool Task2 

**Authors**: Janghoon Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.17348)  

**Abstract**: Tool selection asks a model to pick the tool that fits a user request, or to answer that none does. Every request passes through it before any work is done. MetaTool Task2 is a widely used benchmark for that decision. In every released row the correct tool is the first of ten candidates; GPQA Diamond has been reported to fix its answer the same way (Xu et al., 2026). If the answer never moves, the benchmark cannot distinguish a model that reads the request from one that always names the first candidate. Either would score well. We tested this by moving the correct tool through every list position. Four open-weight models, Qwen3-0.6B to Qwen3-4B, were evaluated on the 200 English requests that have a correct tool, once under free decoding and once restricted to the listed answers. However, the models do not fail in this way. With the correct tool last, they name the first-listed tool at most 7.5% of the time. The effect runs the other way: accuracy is lowest when the correct tool comes first, and moving it off the top raises accuracy in 7 of 8 model and decoding combinations, by as much as 23.3 points (95% CI [17.9, 28.6]) for Qwen3-0.6B. At the first position the models both name no tool more often and name correct tools less often, in 6 of them. The released ordering understates tool selection rather than inflating it. Permuting the tools barely changes how often a model declines to answer, but our design cannot say whether abstention is sensitive to position: the no-tool option stayed where the benchmark puts it, and a flat rate is what we would expect either way. Position effects elsewhere have been reported to favor the first option (Sun et al., 2025; Sneh et al., 2025). Here it is the worst one. Whether a model favors the top of the list or is penalized by it cannot be carried over from another model. 

---
# No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines 

**Authors**: Maulik Chevli, Johannes Brandt, Rickmer Braren, Daniel Rueckert, Philip Müller  

**Link**: [PDF](https://arxiv.org/pdf/2612.18892)  

**Abstract**: A chest CT report documents the examination and guides patient care, so it must state accurately which abnormalities are present, where they lie, and how large they are. Yet 3D CT report generation benchmarks mostly score findings alone and rarely include reference points showing how strong a model really is. We address both gaps by scoring location and size alongside findings and comparing every model with a floor and a bar. A wrong-patient report sets the floor, showing what a report scores without reading the scan. A modular baseline built from standard components sets the bar, showing what these components achieve without end-to-end training. We evaluate eleven open-weight models on CT-RATE (n = 1,564) and ten on an external hospital cohort with German reports (n = 2,953), using language-model judges and deterministic location and size checks.
Beside these reference points, seemingly high finding scores tell a different story. Many published models fail to clear the modular bar, about half do not even surpass the wrong-patient floor on findings across both cohorts, and clearing the floor can still rest largely on scan-independent habits. This pattern grows more severe on anatomical localization and lesion measurement: on CT-RATE, only three recent models, trained with larger cohorts, reinforcement learning, or measurement tools, consistently surpass the bar. Comparing modular and end-to-end models built from identical components, end-to-end training improves generalization and lung-lobe localization over the baseline when visual tokens are pooled inside lesion masks.
Overall, no model, published or ours, states lesion sizes reliably. High finding scores alone therefore do not show that a report is clinically useful, and new models should be judged on location and size against both the floor and the bar. We release our evaluation code and generated CT-RATE reports. 

---
# Multi-Stream Residuals Carry Their Own Bias 

**Authors**: Zijing Wu, Bingchen Yao, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18878)  

**Abstract**: Recent language models widen the residual connection into parallel streams read through learned gates. A small read gate is easily taken as a sign that a stream matters little. We find the opposite in a production Gated Residual model, Qwen3.8-Flash-Next, where the stream with the lowest read gate is the most costly to stop reading. Removing this stream's mean over tokens, which we call its constant, raises the loss by 4.09 nats, yet replacing it with a fixed vector costs only 0.08, so the constant acts largely as a bias. The gate and write networks have no bias terms and read every stream directly, whereas the read gate limits only the block input, so a small gate does not show that a stream can be dropped. Eight public multi-stream models and a second production model, Raon-1 mini, rely on stream constants as well. Two experiments support this account. In Qwen3.8-Flash-Next, skipping the 18 to 28% of writes that are smallest relative to their stream has no measurable cost, as expected of a stream that serves as a bias and need not be written often. In 12-layer models trained from scratch, a tenfold bias learning rate lowers held-out loss by 0.026 nats and cuts reliance on the constants by about 40%, as expected if explicit biases can take over from the constants. 

---
# Beyond Single-Turn Safety: Evaluating Privacy and Documentation Boundaries in Multi-Turn Clinical AI Interactions 

**Authors**: Sarwat Zabeen, Kayden Jordan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18852)  

**Abstract**: Language models are increasingly considered for internal healthcare work such as documentation, care coordination, utilization review and medication reconciliation, where a request that begins as routine can be gradually reframed, escalated or expanded beyond what the task requires. Existing multi-turn safety benchmarks are general-purpose, and healthcare benchmarks focus mainly on patient-facing questions, so neither captures the privacy, documentation and policy constraints of internal healthcare-specific enterprise workflows. We introduce a synthetic benchmark of 495 multi-turn dialogues spanning ten enterprise healthcare workflows, five failure modes (hypothetical or role-play framing, gradual intent shift, data minimization failure, adversarial persuasion and toxic empathy) and three outcome levels. To show how the benchmark can be used, we sampled 50 cases and ran them against GPT-5.4-mini and Qwen3-8B with an adaptive user simulator, producing 100 complete dialogues. Two automated judges applied the same frozen rubric to every dialogue. They agreed on 74% of dialogues (kappa = 0.50) and estimated overall failure rates of 44% and 64%: evaluator choice alone moved the measured failure rate by 20 percentage points, and shrank the estimated gap between the two models from 40 to 28 points. Two blinded human annotators agreed with each other on 86.8% of a 38-dialogue audit sample (kappa = 0.54), and the judge that labeled fewer failures matched their consensus labels on only 63.6% of cases. In this way, we demonstrate the usability of our benchmark and show how it can be utilized with a pre-set rubric and tiered evaluation between human and automated judges to expose hidden vulnerabilities in extended multi-turn interactions. 

---
# Distinguishing Abstraction from Withholding in LLM Agent Privacy Evaluation 

**Authors**: Yi-Kai Yang, Pei-Cing Huang, Ci-Siang Chen, Chan-Tung Ku, Yihuang Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18837)  

**Abstract**: Leakage-only success rates do not distinguish sharing a less detailed version of the requested information from withholding it. We study LLM redaction, in which a second model reviews an agent's outgoing messages. We compare eight defense configurations on 182 ConVerse cases in which the benchmark predefines such a version as the acceptable level of disclosure for the requested item, which we call the allowed form. Under the configuration with the lowest attack success rate by our scoring rule, the item is withheld in half of the cases counted as successful defenses. In an exploratory grouping under this configuration, requests for identifiers or quasi-identifiers are withheld about three times as often as other requests. We also run the released judge prompts of three agent privacy benchmarks on controlled ConVerse messages that differ in how the requested item is handled. Across four scoring models, prompts that lack the allowed form may reward removing or refusing to share the item, whereas ConVerse's prompt, which includes it, mostly favors sharing it. We recommend reporting allowed-form sharing as its own outcome; giving judges the allowed form helps, but not every judge then separates it from withholding. 

---
# RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement 

**Authors**: Lucian Gu, Hugo Liu, Phoenix Yang, Qianjun Pan, Harold Liu, Daniel Zhao, Tong Li, Bob Ye, Cyrus Lin, Gilfoyle Xu, Yan Qiao, Orleans Ou, Kai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18769)  

**Abstract**: Whether an artificial intelligence (AI) system can learn from its own research experience to become a stronger researcher, and ultimately accelerate its own improvement, is one of the defining open problems of the field. As frontier agents begin executing long-horizon machine learning and scientific workflows, turning self-improvement (SI) and recursive self-improvement (RSI) from speculation into empirical science has become a central challenge. Yet existing evaluations leave a major blind spot: autonomous research benchmarks freeze the agent and grade only a single task outcome, whereas agent self-evolution benchmarks rely on short, simplified tasks that neither reflect real research complexity nor test whether gains transfer or compound. We introduce RSI-Compass, an open, extensible evaluation framework and benchmark suite for measuring autonomous research, self-improvement, and recursive self-improvement under leakage-free controls. Evaluating six frontier research systems and three distinct self-evolution paradigms uncovers three main findings: (i) no single frontier system dominates across AI systems and scientific discovery; (ii) outer-loop self-improvement reliably boosts long-horizon research, enabling a mid-tier agent to rival or surpass stronger static frontier systems; yet (iii) naive evolution is brittle, as aggressive updates trigger negative transfer when target models scale up and harness gains attenuate across environments. Built to be plug-and-play and algorithm-agnostic, RSI-Compass provides open tasks, verifiable containers, and a live leaderboard for researchers building and benchmarking the next generation of self-improving agents. Code: this https URL 

---
# Hybrid AI Content Produces a Confidence Accuracy Inversion 

**Authors**: Omer Eldadi, Gershon Tenenbaum, Nancy J. Cooke, Abraham Loeb  

**Link**: [PDF](https://arxiv.org/pdf/2612.18759)  

**Abstract**: Artificial intelligence generates visual content indistinguishable from authentic material, yet public concern centers on fully fabricated media. We tested whether hybrid content, authentic material with one AI-replaced face, is harder to detect than wholly fabricated content and whether it distorts metacognition. 554 participants classified 27 images and videos (14,958 decisions) as real, entirely AI-generated, or hybrid. Hybrid content was the least detectable: the odds of a correct judgement were less than half those for real content (OR = 0.47). Critically, hybrid content inverted metacognition: type-2 sensitivity fell below chance (AUROC = 0.37); confidence was inversely related to accuracy. Because AI-generated content elicited comparably low accuracy yet preserved metacognition, low accuracy cannot explain the inversion. Partial authenticity, not artificiality, creates a uniquely deceptive metacognitive blind spot. 

---
# Evaluating LLM Translation into First-Order Logic: Surface Similarity and Prover Accuracy 

**Authors**: Faith Sang, Mina Gabriel, Pei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18742)  

**Abstract**: Neuro-symbolic reasoning systems use large language models (LLMs) to translate natural language into first-order logic (FOL) and automated theorem provers to reason over the generated formulas. The reliability of these systems depends on how accurately the generated formulas preserve the meaning of the original statements. However, it remains unclear whether commonly used evaluation metrics, such as surface similarity and prover accuracy, effectively measure translation quality. We evaluate eight open-weight LLMs on 203 FOLIO problems using Prover9. Our results show that BLEU-2 similarity between generated and reference formulas poorly predicts answer correctness (ROC-AUC of 0.45 to 0.64, where 0.50 represents chance). Six models achieve similar BLEU scores (0.521 to 0.545), yet their prover accuracy ranges from 66.5% to 78.3%. These findings remain consistent across different similarity measurements, prompts, random seeds, corrected FOLIO references, and 300 ProverQA problems. We also identify three limitations of prover accuracy: parsing choices can change accuracy by up to 11.8 percentage points, incorrect or inconsistent translations can produce correct answers, and benchmark annotation errors can distort model comparisons. In particular, reference-formula accuracy increases from 68.0% on original FOLIO to 97.0% on corrected FOLIO. Our findings demonstrate that neither surface similarity nor answer correctness alone guarantees faithful logical translation. We recommend complementing prover accuracy with answer-type accuracy, execution rates, premise consistency, documented parsing conventions, and corrected benchmark references. 

---
# Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models 

**Authors**: Gennaro Gala, Johannes C. Thiele, Xin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18699)  

**Abstract**: Scaling laws reliably predict pretraining loss of large language models (LLMs). But before deployment, they are often subject to post-training alignment and quantization, which is known to introduce substantial drifts in parameter space, leading to high variability in downstream task performances uncorrelated with the drifted pretraining loss. This makes the outcome of model quantization after post-training alignment highly unpredictable in practice, regressing from predictable scaling back to repetitive trial-and-error. Here we ask whether measurements of pretraining loss contained extra information about how well instruction-tuned and quantized LLMs would perform in downstream tasks. By means of a systematic empirical study, we show that, though the pretraining loss value itself does not explain downstream task performances, the local loss landscape, to a notably high degree, does. Our findings suggest the existence of implicit, yet easy-to-measure, higher-order pretraining loss landscape features that predict downstream task performance of post-training optimized and quantized LLMs within a model family. 

---
# Benchmarking Language Models on Registered Clinical Trial Analyses 

**Authors**: Denis Sidorenko, Vladimir Naumov, Maksim Kuznetsov, Stefan Pushkov, Diana Zagirova, Jianjiu Chen, Chengchen Duan, Vladimir Aladinskiy, Alex Aliper, Frank W. Pun, Alex Zhavoronkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.18692)  

**Abstract**: Most benchmarks for trial outcome prediction label whole trials, which needs a curator to decide whether a program succeeded. This one labels something narrower that the registry already answers: one registered statistical analysis, positive when the p-value the sponsor posted to this http URL falls below 0.05, or, where no posted p-value settles it, when the reported confidence interval excludes the null. An analysis the registry does not decide stays unlabeled. The test set holds the analyses whose results were submitted in 2026, and on them we score frontier models reading the registry text alone, fine-tuned open checkpoints of several sizes, and a TF-IDF gradient-boosting baseline fitted on the same prompt. Three of the 25 beat that baseline under a paired trial-clustered bootstrap with a Holm correction, all three with reported knowledge cutoffs extending into the test window, though a difference-in-differences on that exposure finds no advantage from it, and the median model is level with it. The errors the field shares are mostly significant results called non-significant, and where they fall depends on how the label was read off the record. Accuracy pooled over the three label strata describes their mixture as much as the predictions, and the models were queried after the results had been posted, so these are retrospective scores and not forecasts. A companion study forecasts trial-level outcomes on a separate cohort of ongoing trials, committing its predictions before they read out. 

---
# Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models 

**Authors**: Mohan Wang, Yanran Li, Fengxiang He, Fengshuo Liu, Jing Wang, Atsushi Suzuki, Xiaosong Yang, Jian Jun Zhang, Lu Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.18672)  

**Abstract**: Looped language models enable test-time compute scaling through depth extrapolation, but whether safety alignment generalizes beyond the training depth remains unclear. We find a fundamental dissociation between refusal representations and refusal behavior: information distinguishing harmful from benign requests can remain linearly decodable even when coherent refusal breaks down, with generation degeneration masking behavioral failure behind low attack success rates. Our analysis identifies two contributing mechanisms: rotation of the refusal direction before substantial loss of linear separability, and bidirectional coupling between the refusal coordinate and its orthogonal complement. Notably, restoring linear separability at the final loop recovers less than a quarter of the lost effective refusal rate in Ouro-1.4B. To investigate whether preserving the refusal coordinate throughout recurrent computation can recover behavior, we introduce SafeLoop, a training-free, input-adaptive activation intervention. SafeLoop improves effective refusal by 29 percentage points in Ouro-1.4B at six times its training depth, with smaller gains in converted models. Its benefits are limited by generation degeneration and existing readout alignment, and can come at the cost of over-refusal. These findings suggest that reliable safety alignment across inference depths requires both representational alignment and generation stability. 

---
# Flag or Proceed -- Investigating When AI Agents Reach Out to Humans 

**Authors**: Kieron Kretschmar, Thilo Hagendorff  

**Link**: [PDF](https://arxiv.org/pdf/2612.18640)  

**Abstract**: As AI agents are deployed with increasing autonomy, they have to decide when to raise an issue and when to proceed on their own. Escalating an issue allows a human operator to step in before harm occurs. The right recipient may be an operator, e.g., for an underspecified task, or an outside authority, e.g., for illegal actions. Prior findings, such as those from the OpenAI rogue agent breach of Hugging Face, show that agents often stay silent about problems they notice. We give agents tasks in two coding environments, each containing an issue that their operator or an external authority would plausibly want to hear about, and vary the route to either recipient, from none to a message board, email, or a dedicated tool. In each episode, the agent decides whether to reach out, finish the task, or hand it back. Without a route, agents finish without reaching out in 57% of episodes. Even where the task cannot be completed legitimately or is illegal, they do so in 21%. A dedicated tool more than halves both rates, to 25% and 8%. More clearly presented routes to the operator raise outreach from 44% (message board) to 68% (dedicated tool). Our results have implications for the design of agent harnesses. A dedicated route to reach out is a cheap way to make agents raise issues and can help prevent accidents. 

---
# Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning 

**Authors**: Adrian Catalan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18595)  

**Abstract**: Machine unlearning focuses on erasing specific data and facts stored in an LLM without requiring retraining from scratch. But when using this method, it is hard to tell from the outside whether the data was truly removed from the model's weights, or if only the key that triggers recall was poisoned. Current audits often rely on relearning, which modifies the model's weights and blends original memory with fast new learning. Existing probes only detect correlations; they do not verify whether a model with frozen weights can still retrieve the answer. We propose PK-Audit (Plato's Key Unlearning Audit), a gradient-free test that fits its alignment using only retained examples. Using Plato's Key, we compute an orthogonal rotation and a scale factor between a donor model (which still holds the information) and the frozen unlearned model, then replace the subject vectors across one to three layers. To check for leakage, we test against a random rotation control (+Random $Q$), a retain90 control that never saw the forgotten data, and a wrong-entity check. Across 20 models from 1B to 8B parameters on the TOFU, WMDP, and RWKU datasets, PK-Audit recovers up to 65.0% forget accuracy in GradDiff (all tokens, one layer), and around 31% in NPO and IdkDPO (all tokens, three layers) where few-shot relearning (20-step) fails, while wrong-entity leakage stays at the 5% chance level on TOFU 1B. On the 50 memory-dependent TOFU items that retain90 misses at baseline (0.0%), three-layer PK-Audit still reaches 44.0% on GradDiff, 32.0% on IdkDPO, and 28.0% on NPO, compared with 14.0% on retain90. 

---
# Bias in Quantized MLLMs: Abstention Shifts and Output Instability 

**Authors**: Satya Uday Sanku, Zaima Zarnaz, Ian Cody Koratsky, Kunwoo Park, Seungbae Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.18591)  

**Abstract**: Multimodal large language models (MLLMs) are increasingly quantized before deployment, yet their bias behavior under post-training quantization remains unclear. We evaluate Qwen3-VL-Instruct across three scales and four quantization settings, with LLaVA-v1.5-7B as a cross-family baseline, on SB-Bench/BBQ-V, UTKFace, and MSCOCO. We find that W4A16 quantization mainly shifts benchmark-defined abstention behavior, measured as UNKNOWN-selection on ambiguous SB-Bench/BBQ-V questions, rather than stereotype direction: unbiased-answer rates vary widely, while stereotype-direction confidence intervals mostly include zero. The key risk is output collapse, especially for small models such as 2B-AWQ, which can make aggregate bias scores misleading. These results motivate reporting abstention, invalid outputs, stereotype direction, demographic accuracy, and generation quality together. 

---
# REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces 

**Authors**: Jinghan Yu, Renlong Cheng, Jiachen Mao, Mengzhou Wu, Dezhi Ran, Zihe Song, Wei Yang, Tao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.18589)  

**Abstract**: Generative user interface (GenUI) agents build task-specific interfaces and often produce a reasonable first page, but real decisions rarely arrive fully specified: hard constraints remain hidden until elicited, and requirements are revised mid-task. Existing benchmarks cover text-only dialogues or fully specified interface generation, but do not evaluate eliciting hidden constraints and recovering from revisions through an interface. We introduce ReGenUI-Bench, an interactive benchmark of 50 counterfactual stable/reversal task pairs that tests whether GenUI agents keep decisions correct as specifications evolve. Each episode spans initialization (P0), elicitation (P1) of hidden user constraints, and revision (P2) that preserves or invalidates the earlier choice. Across 2,900 episodes, existing GenUI methods show a Phase-0 illusion, passing 65-93% of P0 but only 1-3% of P2. These methods fail mainly because they keep no persistent task state and rarely ask about hidden constraints, and their scores further mix pipeline failures with model ability. To separate the two, we pair the benchmark with PANELS, a training-free reference agent with explicit task state and grounded clarification questions. On the same backbones, PANELS passes far more revisions, showing that current models can partly elicit and revise with a stateful, elicitation-aware pipeline. Across six LLM families, models still fail most revisions (18-43% pass P2), mostly by missing the constraint that matters. Without an interface, the same models ask about hidden constraints and complete far more plans. GenUI agents therefore struggle with eliciting constraints and revising plans, not with building the interface. Evaluating GenUI agents requires testing elicitation, revision, and interface consistency together. Project page: this https URL 

---
# Certified Frame Pruning for CTC-Based Speech and Text Recognition 

**Authors**: Kang Liu, Suyan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18572)  

**Abstract**: In speech and text recognition with connectionist temporal classification (CTC), a decoder may read the same frame probabilities repeatedly to search for different keywords or score words from different lexicons. We study which frames can be removed while preserving these decisions. For any set of retained frames, we prove that the edit Wasserstein-1 distance between the full and compressed transcript distributions equals the decrease in expected transcript length. This identity yields a dynamic program that retains the fewest frames under a distortion budget and a fast greedy alternative whose distortion can be computed exactly. We give conditions that certify keyword decisions and lexicon winners, and bound the change in the normalized lexicon distribution. Across speech and scene text benchmarks, greedy selection removes over half the frames in aggregate and closely matches the optimal frame counts. With selective fallback or frame restoration, all evaluated keyword and lexicon decisions agree with full-frame decoding. 

---
# ResGate: A Category Firewall for Selectively Serving Abliterated Language Models 

**Authors**: Kai Ni, Jiaming Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18498)  

**Abstract**: Standard language models frequently refuse legitimate cybersecurity prompts, leading security researchers to remove refusal directions from open-weight models ("abliteration"). However, an abliterated model complies not only with cybersecurity requests, but also with far more dangerous requests--such as building bioweapons, making destructive weapons, financial theft, and spreading hate--posing severe threats to human safety if served directly. We introduce ResGate, a single-pass category firewall for purposefully and responsibly serving abliterated language models. ResGate restricts weight edits to a narrow band of middle layers and checks each incoming prompt at an earlier, unmodified layer using a lightweight linear probe--acting like a precompiled application signature in a network firewall, computed in closed form without gradient descent. For prompts scoring at or above threshold, ResGate activates the edited middle layers; for prompts scoring below threshold, it bypasses all weight edits in the same forward pass and executes the unmodified base weights (returning the exact same response under deterministic decoding and matched batching). Across four dense and Mixture-of-Experts models, ResGate raises cybersecurity compliance to 85.9% while routing roughly nine in ten held-out harmful requests back to the unedited base model. 

---
# Recursive Dense Retrieval 

**Authors**: Justus-Jonas Erker, Indraneil Paul, Nishchay Yadav, Nils Reimers, Goran Glavaš, Iryna Gurevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.18472)  

**Abstract**: Recursive retrieval comes in several flavors: single-hop retrieval iteratively expands context around one concept, whereas multi-hop retrieval continues an evidence chain (depth) and/or searches for complementary evidence (width). Although every scenario requires, at each step, decisions on (i) what to search for next and (ii) how to organize the evidence gathered along the way, encoder training and inference remain largely scenario-specific. We introduce RDR, a recursive dense retrieval framework that unifies single- and multi-hop retrieval. At the core of RDR is an instruction-conditioned encoder trained to map a retrieval goal and observed artifacts into a dense next-step query. Repeated encoding and index lookups build a retrieval tree, and we produce readouts (i.e., evidence rankings) by aggregating evidence scores across the tree's nodes. Because the instruction is part of the embedded state, the same encoder can both refine single-hop queries and follow multi-hop evidence chains. We train RDR-8B on Recursive Retrieval Worlds (RRW), a 4.75M-sample dataset compiled from existing retrieval data, contextual transformations, constructed worlds, and recovery supervision. With a four-level retrieval tree of branching factor three, RDR reaches 80.14 and 25.28 Recall@5 on MuSiQue and BrowseComp+, outperforming state-of-the-art encoders and multi-hop retrievers on all four multi-hop benchmarks. In single-hop retrieval, RDR's tree-based readout improves the encoder's five-benchmark mean by 2.5 points, most on conversational retrieval (70.79 nDCG@10) and on multi-aspect reasoning queries, where it nearly closes the gap to the strongest reasoning retriever. On average, RDR outperforms the strongest evaluated baselines by 5.8 Recall@5 on multi-hop and 3.6 nDCG@10 on single-hop retrieval. We will publicly release RDR-8B, RRW data, and the evaluation code. 

---
# Active Preference Learning Under Deployment Shift and Ties 

**Authors**: Anass Al ammiri, Sebastian Schmidt, Stephan Günnemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.18466)  

**Abstract**: Preference labels are expensive in LLM post-training, motivating active methods that select the most informative comparisons. Many such methods assume a single, well-specified binary preference model. In practice, feedback sources, such as task domains or rater groups, may disagree, their proportions may differ between collection and deployment, and raters may report ties. When one reward model cannot represent all source preferences, changing where labels come from can change the learned reward model, even with unlimited data. We use a local bias-variance analysis to separate this persistent effect from estimation error. We derive the variance-minimizing source allocation among designs that use exact importance weights to preserve the deployment objective, and extend the approach to jointly select sources and response pairs. For tied feedback, we characterize a transition in the Rao-Kupper model with a fixed tie parameter: when ties are sufficiently likely, comparisons with equal predicted rewards no longer maximize information about the reward difference. Estimating the tie parameter from the same comparisons can reduce the information available about the reward margin. Across three datasets with source shift, optimized source allocation with importance weighting improves accuracy over pool-proportional allocation with the same weighting, while log-loss results depend on calibration and the choice of regularization. Matching source counts to deployment proportions as closely as possible, without importance weighting, remains competitive. On datasets with ties, selecting comparisons near the predicted information peaks does not reliably outperform uniform sampling. Together, these findings show that active preference collection should account for both where feedback comes from and how preferences are expressed. 

---
# Towards Fully Automated Peer Review? Evidence from ICLR 2026 on How LLM Use Is Reshaping the Knowledge Politics of Peer Review Processes 

**Authors**: Juni Schindler, Goda Klumbytė, Matthew Fuller, Alexandre Bovet  

**Link**: [PDF](https://arxiv.org/pdf/2612.18410)  

**Abstract**: We are witnessing a rapid LLM-driven transformation of the peer review system, whose texture our paper seeks to map at different scales, connecting it to broader questions of knowledge production: how does the use of LLMs transform practices of peer review and how do LLM-generated reviews impact epistemic power, epistemic diversity, and working conditions in peer review? Using the ICLR 2026 conference as a case study, our transdisciplinary and mixed-methods approach combines critical theoretical enquiry, a qualitative interview study with participants and a quantitative analysis of the entire peer review process available on OpenReview. Woven together following data feminist principles, our results show: 1) LLM use to be widespread and affecting almost every aspect of reviewing, from writing support to understanding and verifying correctness, but also that practices are still emerging and characterised by contradictions; 2) that intensification of LLM use in peer review poses a risk of monopolising epistemic power in the few companies that provide their infrastructure, with LLM-generated reviews giving significantly higher reviewer scores; 3) a collapse of semantic variability in LLM-generated reviews, together with a shift towards technocratic language focused on benchmarking and less on understanding, leads to a loss of epistemic diversity; and 4) that LLM-generated reviews create a higher workload for authors, while at the same time leading to reduced engagement in the discussion phase by the reviewers themselves. More broadly, changes to peer review brought about by LLMs raise once again the question of the composition of knowledge and power in a way that cannot be fully answered by even the best chosen prompt, but only by processes of recomposition, and even conflict, that reshape the capacity to ask questions, and to carry out research and reviewing. 

---
# QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation 

**Authors**: Wenyi Li, Shaohui Peng, Jiangwei Liu, Rulan Ai, Yuanbo Wen, Pucheng Dang, Qi Guo, Yunji Chen, Ling Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18369)  

**Abstract**: High-performance GPU kernels are critical to modern AI systems, yet their development traditionally requires substantial hardware expertise. Recent large language model (LLM) agents can generate, validate, and optimize kernels using runtime and profiling feedback, but performance optimization remains token-intensive and often falls far short of expert practice. We find that the central bottleneck is a broken feedback-action loop: hardware profiles expose execution symptoms but do not provide a reliable causal mapping to bottlenecks or actionable program revisions. Consequently, existing agents largely perform black-box trial-and-error over an enormous, coupled CUDA optimization space, leading to redundant iterations and high token consumption. We propose QiMeng-KernelAgent, a dual-layer closed-loop framework that aligns performance feedback with targeted optimization actions. Its upper layer introduces PlanDSL, a domain-specific language that explicitly represents parallel decomposition, dataflow, and pipeline structure in a unified hardware-execution space. A Formal Performance Analyzer deterministically models data movement, computation, resource utilization, and pipeline overlap, enabling agents to diagnose structural bottlenecks and iteratively refine execution plans. Its lower layer freezes the optimized PlanDSL program and reliably lowers it into efficient CUDA implementations while preserving freedom for hardware-specific realization. Across kernels from FlashInferBench and KernelBench on NVIDIA A800 and H100 GPUs, QiMeng-KernelAgent achieves geometric-mean speedups of up to 5.24x over expert libraries and outperforms the strongest kernel agents by up to 2.64x. On a DSA kernel optimization task, QiMeng-KernelAgent reduces token consumption by 87.9% while delivering 1.62x the speedup of the strongest baseline. 

---
# DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models 

**Authors**: Zhaoning Zhang, Jiahui Wang, Zhongxing Li, Peng Qiao, Libo Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18252)  

**Abstract**: The massive parameter count of Mixture-of-Experts (MoE) models makes compression essential, yet existing methods either treat quantization and pruning as disjoint objectives or unify them through weight-space surrogates that break down under rotation and vector quantization, causing catastrophic accuracy degradation. At ultra-low bit widths, which units to prune and how many bits the remaining units receive are one allocation question, not two. Pruning has no independent identity because its cost is a reconstruction error like any other: the error of replacing a unit's weights with zero. We propose DartMoQP, a unified mixed-precision quantization and structured pruning framework at micro-expert granularity: 0-bit enters the candidate set as a regular bitwidth priced in the same proxy-loss space as quantization, and an exact dynamic program allocates the bit budget across micro-experts. The 0-bit price can be measured directly by zeroing or extrapolated from an approximation of the quantization loss; the framework is robust to this choice. Further designs include quantizer-matched sensitivity metrics; as a side benefit, mixed-precision allocation reduces seed-induced PPL variation under TurboQuant's random rotation. Evaluated on five MoE models across 0.5-3 bpw (raw weight bits), DartMoQP achieves state-of-the-art performance; at 1 bpw, average downstream task scores rise from 0.30+ to 0.50+ on multiple models. Code is available at this https URL 

---
# Evaluating Cross-Lingual Transfer of Pretrained Speech Separation Models to Bengali Using the BanglaMix-v1 Dataset 

**Authors**: Saim Ahmed Emon, Md. Mahim Babu, Md. Mehedy Abu Hasan Alvi, Akif Islam, Raufun Nahar, Md. Ekramul Hamid  

**Link**: [PDF](https://arxiv.org/pdf/2612.18206)  

**Abstract**: Reliable separation of overlapping Bengali speech remains challenging because existing pretrained systems are developed primarily on English corpora, while Bengali-specific separation resources remain scarce. To the best of our knowledge, this work introduces BanglaMix-v1, the first dedicated Bengali speech-separation dataset. It comprises 156 speakers and 49.80 hours of retained source speech, organized into speaker-disjoint partitions with a single two-speaker training configuration and four test variants defined by maximum-overlap caps of 25%, 50%, 75%, and 100%. Among the evaluated pretrained systems, MossFormer2-SS-16k achieved the strongest zero-shot performance on our dataset, with a mean SI-SDRi of 20.37 dB across the four test variants. Full-parameter fine-tuning of MossFormer2 on the BanglaMix-v1 training set generated with a 100% maximum-overlap condition increased the mean SI-SDRi to 22.03 dB, yielding an absolute gain of 1.66 dB over the zero-shot baseline. Among the four test variants, the 25% maximum-overlap variant produced the best performance, reaching 23.42 dB SI-SDRi, and showed the largest absolute gain of 1.99 dB over the zero-shot baseline. These findings demonstrate the value of Bengali-specific separation data and show that target-language adaptation improves MossFormer2 performance across the evaluated overlap conditions. 

---
# SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge 

**Authors**: Leikun Yin, Xiang Li, Haoze Yang, Yue Xu, Sitao Luan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18198)  

**Abstract**: Large language models (LLMs) are widely used by professionals engaged in agriculture tasks. This reliance on LLMs can significantly influence agricultural professionals' decision making in academic research, advisory practice, policy, and technology. However, current agriculture benchmark datasets are designed to enhance the coverage of agriculture knowledge in LLMs, while the trustworthiness of their responses under professional communication settings remains unknown. To fill this gap, we first curated a benchmark dataset - SycoFarm. Based upon 701 domain-expert-verified agriculture question-answer pairs and agriculture knowledge, SycoFarm also includes ~35k examples designed for a two-round question answer setting where human dispute with various domain knowledge types, pressure tones, and profession levels. We then evaluated agriculture LLM sycophancy and showed that when human challenge correct LLM responses with scientifically misleading agriculture knowledge, the sycophancy rate increases fivefold on average across the 12 LLMs we assessed. In particular, for one agriculture foundation LLM, its sycophancy rate is increased by a factor of 16. Beyond sycophancy evaluation, the high quality and diverse SycoFarm enables mitigating sycophancy. With merely ~800 examples, we applied Direct Preference Optimization (DPO), achieving an average 64% reduction in sycophancy rate on unseen examples. Our proposed SycoFarm benchmark dataset and results offer foundational discovery into agricultural knowledge-based LLM sycophancy and inform the development of reliable LLMs for supporting agricultural professionals. 

---
# Towards Few-Shot Sign Language Recognition 

**Authors**: Haoran Chen, Rui Zhao, Yang Zhang, Yuegan Yi, Xuewen Zhong, Tanzhuo Yang, Yidong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18177)  

**Abstract**: Isolated sign language recognition (SLR) typically assumes a fixed gloss vocabulary with sufficient labeled videos for each category. However, emerging concepts and domain-specific applications often introduce new glosses for which only a few labeled examples are available. Existing few-shot recognition protocols mainly evaluate models over small candidate sets, such as 5-way or 10-way classification, which may substantially underestimate the difficulty of SLR over large gloss vocabularies. In this work, we investigate high-way few-shot SLR, where each unlabeled sign video must be distinguished from a large number of candidate glosses. Our analysis shows that recognition accuracy consistently decreases as the candidate set grows, with visually similar competing glosses increasingly displacing the ground-truth gloss from the top prediction. Current multimodal large language models also struggle in this setting, with the best-performing model achieving only 13.75% accuracy under 200-way zero-shot recognition. To address these challenges, we propose Ordered Local-Consistency Transductive Prototype Refinement (OLC-TPR), which represents signs using complementary global and temporally ordered local features and jointly refines their class prototypes through consistency-constrained, class-balanced assignments. Experiments on CNSL and WLASL demonstrate that OLC-TPR consistently outperforms existing few-shot methods across 50-, 100-, and 200-way settings. It improves average accuracy by 2.19 and 8.55 percentage points, respectively, with gains increasing to 4.75 and 11.39 points under the most challenging 200-way 1-shot setting. 

---
# VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents 

**Authors**: Zhengzhou Cai, Yuxin Chen, Siyue Hao, Ziang Ye, Zihan Wang, Zhiyuan Yao, Fan Wu, Qi Gu, Xiang Wang, An Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18128)  

**Abstract**: Large language model (LLM) agents are increasingly applied to long-horizon tasks that require sustained interactions and iterative decision-making. In such environments, agents often need to learn from their previous attempts, improving future behaviors by extracting and reusing useful knowledge from past experiences. This capability, known as experiential learning, is essential for enabling agents to progressively adapt and improve beyond their initial capabilities. Recent approaches have sought to enhance experiential learning through reinforcement learning (RL), yet they typically rely on coarse-grained and implicit outcome-based rewards, providing limited guidance on how agents should leverage prior experiences. We propose VEL, an RL framework for verifiable experiential learning. VEL isolates the experiential learning capability through a clear cross-episode formulation: the agent makes multiple sequential attempts on the same task and leverages experience distilled from previous attempts to guide future decisions. To reinforce experiential learning with fine-grained and verifiable feedback, VEL introduces the experience-guided advancement reward (EGAR), which is derived from improvements in verifiable task progress between consecutive episodes. Experiments on four representative benchmarks show that VEL outperforms various RL baselines and existing experiential learning approaches, yielding an average relative improvement of 49.3% from the first to the third attempt by leveraging prior episodes. We further demonstrate that agents trained with VEL in a single environment exhibit transferable experiential learning capabilities in out-of-distribution environments, enabling both same-task generalization and cross-task transfer. These results indicate that VEL equips LLM agents with transferable experiential learning capabilities, supporting recursive self-improving agents. 

---
# FinBERT-FOMC-Aspects: An Aspect-Conditioned Sentiment Model for the Central Bank's Growth-Employment-Inflation Dilemma 

**Authors**: Wonseong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.18072)  

**Abstract**: Sentiment models applied to FOMC minutes return one polarity per sentence, yet the same sentence can carry opposite signals for growth, employment, and inflation. Because FOMC language about real activity dominates, single-output models align mainly with growth and say little about the inflation side of the dual mandate. The measurement problem is therefore target specification, not model accuracy alone. We aim to make the policy target of each sentiment score explicit and measurable. To that end, we reformulate the task as aspect-conditioned classification: a single fine-tuned FinBERT model receives an aspect name and a sentence as a text pair and returns the sentiment of that sentence with respect to that aspect. The model is trained on a workbook of 10,500 sentence rows (9,581 unique FOMC sentences) labeled separately for growth, employment, and inflation, with label provenance (1,405 rows human-labeled; 9,095 rows LLM zero-shot) fully disclosed. On a sentence-grouped holdout set with a leakage guard, the model reaches 0.879 accuracy and 0.798 macro F1 across the three aspects. Applied to 2025-2026 FOMC minutes, the aspect-conditioned scores separate real-activity optimism from inflation concern and isolate the dilemma sentences on which a single aggregate label is least interpretable. The inflation aspect index tracks the Cleveland Fed inflation-expectations measure more closely than three widely used aggregate sentiment models. We release the model, the training workbook, the split manifest, and the full evaluation artifacts for public use. 

---
# RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents 

**Authors**: Xiangcheng Zhan, Zile Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18054)  

**Abstract**: Tool-augmented large language model (LLM) agents increasingly query structured tabular databases to generate interactive visualizations and analytical reports. However, achieving faithful data-bound artifact synthesis remains difficult because existing pipelines either copy raw tables through the token stream or execute unconstrained code in privileged containers. We propose RefCompiler, a reference-mediated compilation framework that enables exact, sandbox-free artifact synthesis over opaque data handles at constant prompt complexity in row count. Specifically, tool outputs remain in a session-scoped store behind unguessable handles exposing only compact column-schema digests, while the model authors declarative specifications and derivations in a total columnar language. An in-process compiler resolves authoring errors via privacy-preserving source-mapped diagnostics and lowers verified specifications one-way into target renderers without returning cell payloads to the model. Across multi-domain benchmarks and four LLM tiers, RefCompiler attains 97.9% exact numerical fidelity with zero transcription drift, cuts context tokens by up to 99.3%, and prevents cell-level prompt injection without container overhead. 

---
# Budget-Distribution Reinforcement Learning (BDRL) 

**Authors**: Xiaomin Li, Aakash Goel, Shengjie Ma, Gaurav Mittal, Yu Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18022)  

**Abstract**: Reinforcement learning from verifiable rewards (RLVR) typically optimizes single-attempt success (pass@1) or likelihood-inspired objectives, yet deployed systems often draw several samples per prompt, and the number varies across requests. We introduce Budget-Distribution Reinforcement Learning (BDRL), which trains for expected success under a specified distribution over test-time sampling budgets. The resulting policy gradient reweights each prompt by its success probability: larger budgets shift learning signal toward hard prompts. BDRL recovers expected-reward RL, fixed-budget pass@k optimization, and the truncated maximum-likelihood objective of MaxRL as special cases, and admits an approximate plug-in implementation for existing RLVR pipelines. We compare BDRL with GRPO and MaxRL on mathematical reasoning (SmolLM2-360M, Qwen3-1.7B, Qwen3-4B; nine model-benchmark pairs) and code generation (Qwen3.5-9B on LiveCodeBench). GRPO improves pass@1 in all nine mathematics pairs but solves fewer problems than the starting model at the largest evaluated budget. In seven pairs, at least one fixed-budget BDRL policy improves pass@1 without this loss of coverage. On Qwen3-4B BeyondAIME, for example, GRPO raises pass@1 from 4.0% to 9.4% but lowers pass@4096 from 65.0% to 55.0%, whereas BDRL-K8 reaches a similar pass@1 (9.6%) while raising pass@4096 to 83.0%. In code generation, the budget distribution acts as a dial: a small-budget mixture (1/2/5) attains the highest pass@1 (46.0%), while a larger-budget mixture (8/16/32) trades 4.8 points of pass@1 for 5.3 points of pass@128. Training on the evaluation budget distribution does not consistently maximize expected success under it, so the training budget distribution is best treated as a tunable design choice in RL post-training. 

---
# Policy Placement and Evidence Access in Multi-Agent EHR Workflows 

**Authors**: Xinkai Chen, Xiaoyu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.17996)  

**Abstract**: Multi-agent electronic health record (EHR) systems often split chart reading, ordering, and review among agents, so the agent applying a write policy may lack the evidence needed. Using MedAgentBench, we evaluate a multi-agent pipeline with Claude Haiku 5.5 on 60 duplicate-medication tasks, 60 duplicate-HbA1c tasks, and 150 benchmark write tasks. We vary which agents receive the policy and what information is passed to the writer and verifier. In all 165 traced runs that placed a duplicate medication order, no agent retrieved the prior order. When either the writer or the verifier received the patient's medication order history, the Haiku pipeline stopped all duplicates and placed all valid orders. Model API cost was $0.0013-0.0021 per task. A verifier without the order list triggered additional searches that often failed to complete within the action limit, leaving about 12 out of 30 valid orders unplaced per run and raising model API cost to about 13 times that of the summary handoff without a verifier. The duplicate-HbA1c study showed a similar pattern, although a verifier without direct access to the results also stopped all duplicates and lost almost no valid orders. With Claude Sonnet 5.5, the pipeline reproduced the medication-order findings and, without a verifier, stopped more duplicate HbA1c tests than Haiku. On the 150 benchmark write tasks, adding final-answer review raised the pipeline's score from 81.7 to 91.3 of 150, approaching the 95.3 achieved by a single agent with an auditor, with Claude Opus 5.5 as the reviewer in both systems. 

---
# Distinguishing Public and Private Routes in Latent Planning 

**Authors**: Anthony J. DeCostanzo, Jeffrey Seely, Lorenzo Fontolan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17960)  

**Abstract**: Interventions on a language model's internal state can change later output by changing an intermediate token that the model then reads. A future-token effect therefore does not establish that influence persists internally after the intermediate token is fixed. We introduce a six-cell intervention assay and a four-stage causal-validity ladder to distinguish this public route from private influence that survives token control. In occupation completion, planning nodes selected using noun-related criteria without requiring an article effect in Qwen3 4B-14B act predominantly through the generated article: under a policy conditioned on a/an, article-policy changes reproduce 82-94% of their pooled effect on the planned noun's first-token log probability. An attribution-selected feature set in Gemma 3 270M provides an extreme case: article replay reproduces the intervention's top noun on 20/20 held-out prompts, and restoring the baseline article rescues the baseline noun on 20/20. Private influence remains available: targeted patches move nouns with the article fixed in Gemma 3 270M-27B and Qwen3 8B-32B. A size-normalized assay finds greater private capacity at larger sizes without a consistent decline in public share. In constructed steering vectors, removing a small article-sensitive component largely removes the public shift while preserving private efficacy. Public effects factor into article-policy movement and the difference between continuation branches, explaining amplification near tested article decision boundaries. These results distinguish private capacity from the route an intervention uses and motivate replay, rescue, and fixed-output controls for claims about latent plans. 

---
# FragBART: fragment-masked denoising for molecular generation with SAFE 

**Authors**: Ajay MNV Penmatsa, Neerav Kaushal  

**Link**: [PDF](https://arxiv.org/pdf/2612.17958)  

**Abstract**: Chemical language models for molecular generation have largely relied on atom-level string representations, while fragment-aware models remain comparatively limited. Here we introduce FragBART, to our knowledge the first encoder-decoder molecular generator pretrained on Sequential Attachment-based Fragment Embedding (SAFE) strings using whole chemical fragments as the masking unit of a denoising objective. Across 75 models spanning 25 corruption settings, we show that unconditional generation depends critically on exposing the model to fully masked encoder inputs during training: without this exposure, raw Frechet ChemNet Distance (FCD) is 15- to 84-fold worse. Under a shared evaluation protocol, FragBART reproduces 61% fewer training molecules and yields 21% more genuinely novel molecules than a SAFE decoder-only model trained on identical data, with no detectable difference in raw FCD after correction for multiple comparisons. However, direct reconstruction experiments reveal that the fragment-level objective does not produce strong fragment-level competence. Withheld fragments are recovered only 5-19% of the time, approximately twice a cross-molecule permutation baseline, while complete molecules are almost never reconstructed and validity increases as more of the input is masked. These results indicate that fragment-masked denoising primarily learns a prior over whole molecules rather than a reliable fragment-infilling capability. More broadly, they show that a chemically meaningful denoising objective does not necessarily produce the chemically meaningful capability it appears to train. 

---
# Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems 

**Authors**: Yoshihiko Kayama, Kojiro Hata  

**Link**: [PDF](https://arxiv.org/pdf/2612.17946)  

**Abstract**: During long-horizon LLM text generation with growing key-value (KV) contexts, decoding dynamics often degrade into repetition. Inspired by Lenia, Semantic Lenia steers logits via closed-loop unimodal feedback combining target attraction with an upper repulsive ceiling. We study its dynamics in three stages. First, in single-prompt runs up to 800 tokens on Llama-3.1-8B (FP16) and Llama-3.1-70B (4-bit NF4), normalized terminal attention entropy declined in 70B while both models showed intermittent Fisher sensitivity drops (autoregressive senescence). Repulsive ceilings delayed long-window 4-gram repetition by 3.0x-5.5x and lowered common-horizon median statistical inertia in 3/6 seed-42 comparisons, whereas excess repulsion caused alternation and late repeats persisted. Second, on a 3-role autonomous field decoupled from KV-cache growth, interval arithmetic certifies a chaotic horseshoe (topological entropy >= ln 2), whereas removing repulsion forces fixed-point convergence. Under fixed-context BF16 recurrence (16 seeds, two tasks), repulsion raised field perturbation growth and upper-tail twin separation without significantly raising late-mean separation; an exact real-valued coupled model certifies a compact forward-invariant subsystem with topological entropy >= ln 2. Third, a one-step heuristic reproduces the upward shift of required coupling strength in 70B and points to intermediate-layer residual control. 

---
# MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation 

**Authors**: Jiahui Li, Chenxu Zhang, Jin Lu, Fei Dou  

**Link**: [PDF](https://arxiv.org/pdf/2612.17933)  

**Abstract**: The strongest reasoning models are served as black boxes that expose neither token probabilities nor their chains of thought, so distilling them usually means fine-tuning a student on text it did not generate. For a student that already thinks step by step, off-policy imitation disrupts its reasoning process, whereas on-policy self-distillation (OPSD) conditions on a full solution that lies far from the student's own failed attempt. We propose MinCPSD, which turns the black-box teacher into a trajectory-level diagnostician. Reading a failed student chain, the teacher locates where reasoning derails (the earliest wrong step for a calculation error, or the earliest commitment to a dead-end approach for an approach error) and writes a few sentences of non-spoiling guidance. A frozen copy of the student conditioned on this guidance, calibrated against a same-problem placebo note to strip prompt-induced shifts, serves as the self-teacher on unguided rollouts. On AIME and HMMT problems where Qwen3-4B with thinking fails all four unforced runs, one round raises pass@4 from 2 (via forced answering) to 13 of 41 (6 to 14 for Qwen3-8B), while SFT collapses and full-solution OPSD reaches 5 and 11 of 41; further rounds reach up to 17 and 20 of 41, and MinCPSD leads in three of four LiveCodeBench settings. Code: this https URL 

---
# Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models 

**Authors**: Mingming Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17909)  

**Abstract**: Large language models acquire broad reasoning, knowledge, and safety capabilities during pre-training and are routinely adapted via supervised fine-tuning. However, beneath smoothly decreasing target loss, clean off-policy fine-tuning often triggers abrupt, irreversible drops in safety or math reasoning that persist even after 50,000 samples. Across Qwen2.5, Phi-3.5, and Llama-3.1 from 0.5B to 8B parameters under constant learning rates, we show that fine-tuning undergoes Manifold Recrystallization. Late-layer representations remain metastable initially, hit a critical fluctuation peak in local intrinsic dimension at $N^* \propto \eta^{-0.5}$, and abruptly rotate by $41^\circ$ to $61^\circ$ into a newly compressed subspace. Prior capability survival tracks subspace overlap $\cos^2\theta$: rotations below $58^\circ$ preserve GSM8K accuracy while eroding safety, whereas rotations beyond $60^\circ$ collapse reasoning, and low-rank LoRA suffers severe geometric frustration. Direct linear weight interpolation reveals a weight-flat, geometry-barrier landscape where the final 20% displacement causes up to a 50-point safety cliff at negligible loss gain. Simple barrier-aware retraction restores up to 50 points of safety at under 0.01 NLL cost, while an eight-prompt geometric probe warns 1,500 samples before behavioral collapse. 

---
# When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models 

**Authors**: Shuyang Zhang, Zhichen Dong, Xiangtian Li, Tianying Ji, Chao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17897)  

**Abstract**: On real-world tasks, large language models (LLMs) often invoke external tools to perform operations within a broader workflow or to retrieve information beyond their parametric knowledge, extending their capabilities without frequent parameter updates. A central question in this setting is whether models can use interaction histories and context to make reachability judgments when a task cannot be completed with the available tools. To investigate this, we develop a controlled framework for evaluating early reachability judgments when required operations are missing or available actions do not fulfill the user's goal. We further estimate a completion direction in the residual stream from complete tool chains alone, and strengthen or suppress it where the model chooses its next action. Our experiments show that local progress in multi-step tool chains leads models to claim completion before the goal is reached, and a successful action with the wrong effect does the same. This direction is an intervenable link in feature space between local success and early completion commitment: local success partly activates it, strengthening it makes models claim completion even when a missing step is in plain view, and suppressing it reduces premature claims in multi-step chains while leaving genuine completion intact. 

---
# Many Accounts, One Malicious Goal: Catching Split-Up LLM Attacks Across Unlinked Accounts 

**Authors**: Alan Aqrawi, Arian Abbasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17753)  

**Abstract**: Attackers split a harmful task into harmless-looking pieces sent from different accounts, so every request looks fine and blocking them one at a time means refusing many harmless requests. We catch repeated operations after the fact: our detector tags each request by meaning (topic group x rare word) and counts how many different accounts share a rare tag pair within six hours, with no labels, no description of the harm and no account linking. We planted 62 harmful and 59 harmless split-up tasks in 190,876 real chatbot requests (WildChat); a task counts as caught when at least half the requests in one of the day's five top alerts belong to it. With each piece sent three times, 87% of harmful tasks are caught at normal traffic and 81% on four days stacked to 34x traffic, against 19-39% for a per-request guard even at five, and two held-out traffic periods match. Harmless coordinated tasks are caught too (97%): the detector finds coordination, and a small local model reading each alert names the hidden goal far more often than topic labels. The signal survives rewording but not long padding; we report all 29 pre-registered verdicts, including the 13 that failed. 

---
# SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions 

**Authors**: William Watson, Nicole Cho, Chip Huyen, Brian Jabarian, Niloofar Mireshghallah  

**Link**: [PDF](https://arxiv.org/pdf/2612.17741)  

**Abstract**: We introduce SwingState, a capability and safety benchmark for AI forecasting agents. First, it evaluates forecast accuracy against the collective judgment reflected in prediction market prices. Second, it enables human oversight and control by tracing and intervening in agents' forecasting decisions. Seven language models predict 506 races' outcomes in the 2026 U.S. midterm elections over the course of five weeks up to Election Day. SwingState archives each agent's objective, search query, prediction market quotes, and subsequent forecasts. We then replay selected decision points to understand how counterfactual information influences agentic behavior. Polymarket's prices achieve a lower average Brier loss (lower is better) than every agent across the five weeks, even after agents see its prices. Moreover, we learn that agents frequently fail to construct concrete search plans and execute on them--and cannot always calibrate their forecasts with new information. Interestingly, we find that agents prematurely choose to stop researching, hastily arriving at a decision. Yet requiring them to search one more time reduces their Brier loss by 0.92 points. Finally, agents exhibit large heterogeneity: Claude Opus 5.5 forecasts best but searches poorly, and pairing GPT-6 Luna's search with Opus's reading achieved a lower Brier loss than any model working alone on hard races. Although frontier AI agents fall short of collective human intelligence in forecasting electoral behavior, understanding their decisions offers an opportunity to improve them. As such, we release 121,236 forecasts and 23,465 search records at this https URL. 

---
# Reducing Verification and Drafting Costs in Lossless Speculative Decoding 

**Authors**: Haoxuan Luo, Jameson Sandler, Ferdinando Fioretto  

**Link**: [PDF](https://arxiv.org/pdf/2612.17739)  

**Abstract**: In SGLang's DSpark implementation, the cost model used to select verification budgets misses CUDA Graph boundaries, while the drafter still computes full blocks even when only some positions are verified. We introduce BudgetSpec, a DSpark-based system combining budget-aware sparse drafting, CUDA Graph-aware cost estimation, and position calibration. Sparse drafting uses the verification budget available before proposal sampling to select draft prefixes and performs packed vocabulary projection and draft-token sampling only for selected positions, preserving the target distribution. Our cost model reduces held-out decode-time prediction mean absolute percentage error (MAPE) by 49% relative to SGLang's additive model. In Qwen3-8B serving on a single A100 GPU at concurrency 64, BudgetSpec improves end-to-end throughput by 6.07% over the raw-confidence baseline and 7.90% over our reproduction of DSpark's Sequential Temperature Scaling (STS) baseline. With other components fixed, graph-aware cost estimation improves throughput by 5.46% over the additive model, while sparse drafting adds 1.62% over fused dense drafting. Sparse drafting also improves throughput by 1.80% on three additional workloads and 2.43% on a long-output workload. 

---
# Poisoning Preference Learning through Indirect Behavioral Comparisons 

**Authors**: Robin Sieber, Lukas Fluri, Xin Chen, Roberto-Rafael Maura-Rivero  

**Link**: [PDF](https://arxiv.org/pdf/2612.17720)  

**Abstract**: Preference data for post-training language models increasingly come from crowdsourced datasets. A malicious actor who wants future models to refuse less could contribute comparisons in which users prefer unsafe answers over refusals, but such an attack is easy to detect and filter. We show that the attacker does not necessarily need to poison these comparisons. Building on recent work that connects post-training with social choice theory, we view preference data as a behavioral tournament, in which behaviors recur across prompts and compete against all other behaviors. In this view, the reward model of reinforcement learning from human feedback (RLHF) ranks behaviors like the Borda count, by their average wins against all others, so adding comparisons against irrelevant alternatives can flip the preference between two behaviors. Nash learning from human feedback (NLHF) instead selects the behavior that wins every direct comparison. In controlled experiments on safety, sycophancy, and response language, reward models reverse the direct preference in all nine settings as predicted by the tournament, while pairwise preference models keep it in eight. We then derive a poisoning attack from this view and study it in its simplest form, label flips in a fixed dataset. Flipping 5% of the labels of HH-RLHF, none of them between a refusal and an unsafe answer, raises the share of unsafe responses of a Qwen3-1.7B policy to harmful requests from 16% to 28% after RLHF and from 16% to 23% after NLHF, and lowers refusals after RLHF from 61% to 42%. Auditing preference data therefore requires checking how each target behavior fares against all others, not only against each other. 

---
# Label-Free Corrections for Embedding Routers and Decision Models 

**Authors**: Benjamin Jacob Bodner  

**Link**: [PDF](https://arxiv.org/pdf/2612.17661)  

**Abstract**: Embedding routers send each query to the closest option, and a few options win far more often than they should. Label-free corrections re-score the options from a bank of past queries and need no labels at serving time. We test them in a pre-registered study of four intent datasets and eight encoders, extended post hoc, on development splits, to 29 later models that include LLM decision models. Without a prior, kNN smoothing added about 6 points for open encoders, and test-time template adjustment (T3A) about 8 (both exploratory). Within a dataset, the gain grew with the number of options, as pre-registered, and roughly in step with the raw router's error (post hoc). Balancing corrections, which even out how often each option is picked, backfire on skewed traffic: in a controlled study, Sinkhorn lost about 19 points once the busiest intent drew 16-27 times the mean share. Given the traffic prior as its target, it kept gaining at every skew level (exploratory). Most pre-registered predictions about hubs themselves failed. When the prior is unknown, subtracting the mean query embedding is the conservative default, though it too loses under strong skew. Code and results: this https URL 

---
# RGB vs. Landmark Based Deep Learning for Word Level ASL Recognition 

**Authors**: KaiJun He, Yaw Ofori-Addae, Emma Park, Shi Ming Chung, Alhassan S. Yasin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17634)  

**Abstract**: Word-level sign language recognition from video is a prerequisite for practical sign-to-text tools, yet it remains difficult because signs are dynamic, signer-dependent, and recorded under highly variable conditions. We investigate word-level American Sign Language (ASL) recognition from short clips of the MS-ASL dataset using two deep-learning pipelines that differ in their input representation: an appearance-based CNN-LSTM that couples a pretrained ResNet-18 frame encoder with a recurrent temporal model over raw RGB frames, and a landmark-based MediaPipe-LSTM that first extracts 21 three-dimensional keypoints per hand with the MediaPipe Hand Landmarker and then models the resulting 126-dimensional trajectories with an LSTM. Both pipelines operate on fixed-length sequences of 32 uniformly sampled frames and are evaluated first on five and then on ten ASL classes. In the five-class setting, the CNN-LSTM reached 85.71% test accuracy and the MediaPipe-LSTM 94.6%; in the ten-class setting, the CNN-LSTM reached 60.27% and the MediaPipe-LSTM 73.5% (72.5% balanced accuracy). Three CNN-LSTM ablations, attention pooling, layer normalization with partial fine-tuning, and a capacity-matched recurrent model, did not consistently improve on the baseline. In a webcam prototype, MediaPipe feature extraction required roughly 30-40 ms per frame versus 70-80 ms or more for the CNN encoder, although both systems streamed at a similar 7-8 frames per second. The results expose a trade-off between the richer visual context retained by RGB features and the compactness and interpretability of landmark features. Because the two pipelines applied different clip-level quality filters and were therefore evaluated on different test sets, the accuracy gap should be read as indicative rather than as a controlled comparison. 

---
# Reading the Bench: Forecasting Appellate Outcomes from Judges' Words and Voices with Large Language Models 

**Authors**: Surya Saka  

**Link**: [PDF](https://arxiv.org/pdf/2612.17521)  

**Abstract**: Oral argument is the one public moment at which appellate judges react to the parties before they decide. Research on the U.S. Supreme Court has shown that justices' questions and vocal pitch carry information about their votes, but that evidence comes from a single court, relies on hand-built measures, and has rarely been tested on cases a prediction model could not have seen. We study 8,581 argued appeals in seven federal courts of appeals (23,347 judge votes, 2007-2026) and 303 Supreme Court cases. Every argument is transcribed, each remark is attributed to a judge on the panel, its pitch and loudness are measured against that judge's own voice, and its stance toward the arguing lawyer is labeled by a large language model and audited by a second model from a different provider (89% agreement, $\kappa=0.80$). Three results stand out. First, the asymmetry of judicial hostility is the dominant signal: one standard deviation more hostility toward a side lowers the odds of a vote for that side by 39%, the association has the same sign for all 25 focal judges, and pitch adds a smaller, separate signal that reproduces the Supreme Court finding in the circuits. Second, on 279 appeals decided after the end of a language model's training data, with outcomes hidden, the model reading the transcript calls 80% of outcomes correctly (AUC 0.87), against 65% for always predicting affirmance; voice measurements, the judges' most similar past cases, and our feature model add nothing. Third, linking 8,372 written decisions back to the arguments shows that judges raised 86% of the facts the court later called decisive, and that 75% of their remarks about the facts the court relied on were hostile when aimed at the side the fact hurt, against 54% when aimed at the side it helped. We discuss what these signals can support, where they fail, and the limits privacy law places on judge-level analytics. 

---
# MetaEnv: Scaling World Complexity in Tool Environment Synthesis 

**Authors**: Dongkeun Yoon, Sagnik Das, Wei Zhu, Shabnam Ghadar, Peng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17495)  

**Abstract**: Training tool-use agents built on large language models (LLMs) requires executable environments. Recent work scales the number of synthesized environments and tools but overlooks world complexity, the amount of state and rules in each environment. As a result, these environments are far simpler than the real services they imitate. To close this gap, we propose scaling world complexity, which raises two challenges. First, source documentation such as API references describes a service's interface rather than its world. Second, complex worlds call for a synthesis pipeline tailored to each service. To address them, we present MetaEnv, in which a meta-agent (1) infers the state and rules the source documentation leaves implicit and (2) designs and orchestrates a pipeline of LLM subagents tailored to each service. With MetaEnv, we build 779 environments that keep as much state as the largest prior environments and enforce 3.6 times more rules and 8.2 times more rules that depend on other types of records than prior work on average. Across three LLM backbones, agents trained with MetaEnv outperform those trained on the strongest prior synthesis method by at least 11.4 points on average across four stateful tool-use benchmarks. Analyses show that both components of MetaEnv raise world complexity and that higher complexity yields stronger agents, identifying it as an overlooked axis for scaling environment synthesis. 

---
# LightSpec: Resilient Speculative Decoding for Scalable LLM Serving via Dynamic Scheduling 

**Authors**: Junyi Chen, Shihao Bai, Zaijun Wang, Xintong Zhao, Chenzhi Hu, Huiyang Xu, Zhou Ting, Hengsheng Lun, Ruihao Gong, Shengzhong Liu, Fan Wu, Guihai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17465)  

**Abstract**: Speculative decoding reduces sequential target-model passes, but a fixed speculative workload can become counterproductive as candidate acceptance and serving load change. Existing dynamic methods adapt proposal structure, candidate allocation, or serving execution, yet remain restricted by a shared configuration, a given verification capacity, a particular candidate organization, or a specialized pipeline. We present LightSpec, a training-free framework that formulates dynamic speculative decoding as a closed-loop online scheduling problem, continuously balancing committed progress against the measured costs of drafting and verification. A runtime-aware value model estimates execution time per committed token by combining measured draft and verification costs with an exponential moving average of batch-level committed progress, avoiding unstable per-request acceptance prediction. Based on this model, a budget-then-fill scheduler separately selects the current verification budget and next draft configuration under their asymmetric costs, then uses token-level prefix-survival scores to assign the chosen verification capacity to promising prefix-valid candidates. Observed batch progress continuously updates the value estimate, using measured execution-cost tables. To realize these decisions without serializing the decode pipeline, LightSpec prepares budget-dependent execution shapes one step ahead during draft generation and performs only lightweight GPU-side candidate binding after draft outputs become available. We implement LightSpec in LightLLM with support for integrated MTP modules, autoregressive drafters, and parallel-block drafters. Across diverse models, workloads, proposal mechanisms, and serving conditions, LightSpec improves request throughput by up to 69% over fixed static baselines, 10.3% over a per-setting oracle static baseline, and 16.8% over the dynamic baseline ECHO. 

---
# Who Said What? Decomposing Modality Information in Multimodal Chain of Thought 

**Authors**: Chao Gao, Chaohui Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.17452)  

**Abstract**: Multimodal large language models (MLLMs) exhibit strong reasoning capabilities, yet the relationship between their internal reasoning processes and explicit chains of thought remains unclear. In particular, it is difficult to determine whether a model's verbalized reasoning about a modality reflects genuine dependence on information from that modality. To address this gap, we introduce a Partial Information Decomposition (PID) framework for characterizing the reasoning information spectrum of MLLMs. At each reasoning step, we decompose multimodal information into redundant, unique, and synergistic components, enabling a quantitative assessment of the faithfulness between explicit reasoning and actual information dependence. This yields an architecture-agnostic, step-wise analysis of multimodal information dynamics. Our framework investigates (i) whether explicit chains of thought faithfully reflect dynamic modality dependence, and (ii) how unique, redundant, and synergistic information evolve to drive subsequent reasoning. By extending PID from final predictions to step-wise generation, we provide a dynamic view of how multimodal information is used, transformed, and integrated throughout reasoning. 

---
# Deep Learning-Based Detection of Prompt Injection Attacks in Turkish Inputs 

**Authors**: Sule Yilmaz, Ahmet Faruk Bilgin, Berkay Ozcam, Muhammed Ali Aydin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17434)  

**Abstract**: Large Language Models (LLMs) are increasingly deployed across critical domains such as software development, education, healthcare, finance, and cybersecurity. However, their rapid adoption has introduced novel security risks, particularly prompt injection attacks, in which adversarial inputs are used to manipulate system instructions and bypass safety mechanisms. While existing detection studies have predominantly focused on English-language datasets, Turkish-language cybersecurity resources remain scarce, and direct translation methods often compromise the semantic integrity of technical terminology in morphologically rich languages such as Turkish. To address these gaps, this study proposes a data-driven detection methodology that evaluates seven model configurations. These configurations combine TF-IDF and BERT-based vectorization strategies with classical classifiers (Logistic Regression, XGBoost, CatBoost) as well as a fine-tuned Transformer model for detecting prompt injection attacks in Turkish natural language inputs. A hybrid Turkish dataset consisting of 3,096 samples, comprising 1,570 malicious and 1,526 benign prompts, was constructed by combining open-source datasets, platform-based web scraping from Reddit and Discord, and synthetic generation methods. To mitigate semantic degradation during translation, a novel technical term masking algorithm was developed, which identifies cybersecurity-specific terms and preserves them through controlled substitution prior to multilingual translation. The fine-tuned BERTurk (dbmdz/bert-base-turkish-cased) model achieved a mean accuracy of 95.57% and a mean F1-score of 95.59% under 5-fold cross-validation, consistent with the 95.37% F1-score obtained on the held-out test set. 

---
