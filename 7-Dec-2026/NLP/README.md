# Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality 

**Authors**: Amartya Hatua  

**Link**: [PDF](https://arxiv.org/pdf/2612.07921)  

**Abstract**: Recent work suggests that some language-model representations are especially accessible for verbal report, raising the possibility that models could be trained to faithfully describe their own internal states. We test whether such verbalization reflects genuine internal access or merely reconstruction from correlated input cues. Across GPT-2 (124M), Qwen2-0.5B-Instruct, and Llama-3.1-8B-Instruct, we causally edit concept directions at intermediate layers and train lightweight LoRA adapters to report the edited concept. Under standard correlated training, all three models achieve near-perfect reporting accuracy and generalize across unseen layers, positions, and intervention strengths. However, this apparent success collapses under a \emph{decorrelation} test in which prompt content conflicts with the edited direction: direction-following accuracy falls to 0\%, input-following reaches 100\%, and the direction-following index is $-1.0$ for all three models. Ablation experiments further show that removing the edited direction does not affect reporting accuracy, indicating that the learned verbalization channel is non-causal. Llama-3.1-8B additionally collapses held-out concepts onto nearby trained concepts, suggesting generalization through representational similarity rather than semantic content. In contrast, a safety-oriented prompt-injection experiment with semantically varied training examples produces direction-following behavior on held-out phrasings, with particularly strong causal evidence in Llama-3.1-8B. These results show that high verbalization accuracy alone is insufficient evidence of introspection. We argue that \emph{decorrelated interventions and causal ablations are necessary tests for faithful internal-state verbalization}. 

---
# gender-predict: An open, offline tool for inferring gender from full names, with documented error across 40 countries 

**Authors**: Guglielmo Pescatore, Greta Iapalucci  

**Link**: [PDF](https://arxiv.org/pdf/2612.07866)  

**Abstract**: Research on gender inequality often relies on data that record names but not gender, which must then be inferred. The tools available are commercial services, open dictionaries of given names and large language models; each has limitations of cost, coverage, confidentiality or reproducibility, and their error is seldom documented in the detail that an analysis needs. We present gender-predict, an open tool that infers a binary gender label from a person's full name with a small character-level neural network, runs offline on a personal computer and is distributed with a fixed, versioned model. We evaluated it on a gold standard of 97,273 persons from 40 countries built from Wikidata and validated by hand on a sample, on public registers of Italy, France and Brazil, and on published benchmarks, alongside two dictionaries, a commercial service and five language models. On the gold standard the error is 2.8% (1.3% in 25 Western countries, 5.7% in the other 15), and 0.6% on Italian municipal administrators. This is in the range of a leading commercial service and of the best local language model, and below the dictionaries. Two hosted language models are more accurate, by 0.5 and 1.2 points, but not significantly so for persons without a Wikipedia page, which is consistent with their partly recognising known persons. The family name reduces the error by about 30%, mainly because it indicates the language in which to read the given name. Errors concentrate on rare and ambiguous names and on East Asian names, and on the gold standard women are classified as men about twice as often as the reverse; we show how this biases an estimated share of women and when a correction by error rates helps. The tool, the gold standard and the answers of the systems compared on it are openly available. 

---
# LLMs for Reliable and Robust Emotion Annotations in Financial Corpora 

**Authors**: Jamshed Kaikaus, Robert J. Brunner  

**Link**: [PDF](https://arxiv.org/pdf/2612.07863)  

**Abstract**: Large language models (LLMs) have emerged as promising data annotators, yet their reliability and robustness for (i) subjective tasks such as emotion annotation, which often lack a gold standard because multiple reasonable interpretations exist for the underlying data, and (ii) high-stakes, domain-specific settings remain underexplored. Leveraging GPT-4o, this work develops and evaluates an explanation-driven framework for emotion annotation in financial earnings calls, using a two-stage prompt that first summarizes prepared remarks and then conditions on this summary to label each utterance while generating a natural-language explanation. Across ten system configurations, acoustic features are incorporated into prompts and the temperature parameter is varied to characterize the trade-off between model determinism and output diversity. Annotations are characterized by reliability, measured as internal consistency across repeated responses, together with explanation consistency and grounding, treating model-generated explanations as observable diagnostic signals. Findings indicate that low-temperature systems yield stable, grounded outputs and that, within fixed configurations, explanation consistency co-varies weakly but consistently with label agreement. In a crowdsourced preference study, graduate students with domain expertise showed a small, order-confounded preference for the low-temperature system and no reliable preference between prompts with and without acoustic features. Directional patterns are examined in two additional models, Llama 3.3 and Claude Sonnet 4.6, at a low temperature and the highest supported under the deployments used. These results characterize how prompt design and temperature shape the reliability and explanation consistency of LLM annotations in a subjective, domain-specific task, offering an evaluation protocol for settings without a gold standard. 

---
# Evaluating AI Large Language Models for Multimodal Sentiment Analysis: A Brief Inter-Rater Reliability Study of Political Expressions in X 

**Authors**: José-María Gutiérrez-Martínez, Luis de-Marcos, Manuel Goyanes  

**Link**: [PDF](https://arxiv.org/pdf/2612.07862)  

**Abstract**: The emergence of large language models (LLMs) and their application to content analysis in the context of natural language processing (NLP) has opened new avenues for research. One promising area is the use of artificial intelligence for sentiment analysis, an increasingly popular empirical approach to understanding people's emotions, attitudes, and opinions. In this study, we conduct an exploratory assessment of the sentiment inference capabilities of several leading large language models: ChatGPT, DeepSeek, Llama, Gemini, and Claude. Specifically, we analyze 195 political posts in the social media platform X related to the U.S. elections to compare model performance in sentiment classification tasks, benchmarking their judgments against human-coded ground truth. Results of the study reveal that the LLM majority decision of all LLMs outperformed individual models with an accuracy of 0.831 and Cohen's Kappa of 0.662, compared to individual models, with Claude achieving the highest individual performance (accuracy 0.826, F1-score 0.823). Strong interrater agreement was observed among LLMs (Krippendorff's Alpha 0.739), though alignment with human ground truth was lower (Alpha 0.660), with discrepancies often due to sarcasm and multimedia misinterpretation. Overall, the study contributes to current applications of artificial intelligence in the analysis of textual and visual data, suggesting that large language models can serve as reliable tools for automated sentiment classification when benchmarked against human coding, especially when their combined inference power is computed, as the collective judgment of LLMs outperform those of individual models. 

---
# Archaeo-NER-Greek: A Dataset and Benchmark for Entity Extraction in Archaeological Texts 

**Authors**: Stavroula Alexandropoulou, Prokopis Prokopidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.07830)  

**Abstract**: We present Archaeo-NER-Greek, the first manually annotated Named Entity Recognition (NER) dataset and benchmark for archaeological texts in Modern Greek, intended to support information extraction and search over archaeological literature. The corpus comprises 1,464 sentences (5,126 entities) from 99 publications, reports, and catalogue descriptions, annotated with eight domain-specific categories (e.g., Artefact, Context, Period); double annotation of 195 sentences yields 0.89 micro-F1 agreement. We benchmark eight open-weight Large Language Models (LLMs) under zero- and few-shot prompting against four supervised architectures: GreekBERT, SpanMarker, GLiNER2, and LoRA-adapted Qwen 3 8B. Under mention-level exact match, the supervised models reach 0.75--0.78 micro-F1 (SpanMarker 0.78, GLiNER2 0.77), outperforming all evaluated LLMs (<= 0.66). The dataset and code for reproducibility are released as open resources. 

---
# Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models 

**Authors**: Övgü Özdemir, Erdem Akagündüz  

**Link**: [PDF](https://arxiv.org/pdf/2612.07723)  

**Abstract**: Masked diffusion language models corrupt text by replacing tokens with a mask symbol, and in the standard formulation every token is masked with the same probability. Several methods make that probability depend on a per-token weight derived from a signal such as corpus frequency. Such a schedule can change three things at once: the masking rate, the spread of the weights across tokens, and which token receives which weight. Only the last carries token-level information, and reported gains have not been separated among the three. We give a protocol of three matched controls that separates them. Two practices accompany it: fixing the mean weight by construction, and a check, run before training, that the weights order tokens as intended. Using an $80$M-parameter model on WikiText-103, we apply the protocol to BERT similarity, which measures how typical a token is of its context. The BERT-weighted schedule improves test perplexity over the uniform baseline by $2.8\%$, but its weights average above one, so it also masks fewer tokens. A constant weight carrying no token-level information reproduces $79.1\%$ of the gain, and removing the mean shift while keeping the ordering leaves perplexity within seed noise of the baseline. For BERT similarity, the masking rate rather than the token-level assignment thus accounts for most of the in-domain gain, though a small assignment effect is not excluded; out of domain, $59.3\%$ of its gain on LAMBADA survives removing the mean shift. We then test two further signals at a matched masking rate. KeyBERT relevance, which measures how topical a token is, does no better than BERT similarity. The conclusion does not extend to corpus frequency: at a fixed rate and spread, frequency weights are worse than the same weights permuted, so there the assignment matters. 

---
# The Style of Thinking: Linguistic Fingerprints of Reasoning Traces 

**Authors**: Alessio Miaschi, Cristiano Ciaccio, Felice Dell'Orletta, Giulia Venturi  

**Link**: [PDF](https://arxiv.org/pdf/2612.07718)  

**Abstract**: Reasoning models generate extended chains of thought before producing a final answer, yet little is known about how linguistic characteristics model the style of thinking. We introduce a framework to extract the linguistic fingerprints of reasoning traces produced by seven thinking LLMs across three model families and four reasoning benchmarks, using morpho-syntactic, syntactic, and lexical features. We find that models exhibit distinct linguistic styles, whose distinctiveness decreases with model scale and is negatively associated with model accuracy. Comparing successful and unsuccessful traces reveals linguistic features of reasoning style shared across models and benchmarks, including differences in trace length, discourse markers, and expressions of uncertainty. These differences are strongest at the beginning and end of the reasoning process, suggesting that the linguistic framing of a problem and the formulation of its final answer are particularly informative about reasoning success. 

---
# Loop2Vec: Depth-Recurrent LLMs as Reasoning Retrievers 

**Authors**: Jakob Sturm, Altin Azizi, Andre Luckow, Georg Groh  

**Link**: [PDF](https://arxiv.org/pdf/2612.07682)  

**Abstract**: LLM-based retrievers still struggle with reasoning-intensive retrieval. Recent embedders address this by generating a few continuous thinking tokens before forming the embedding, laying the reasoning out along the sequence. Depth-recurrent, or looped, LLMs add computation in depth: they apply a shared block of layers several times, refining the hidden state of every token with each pass. We ask whether this loop can serve as the reasoning computation of an embedding model. To answer it, we introduce Loop2Vec, which converts looped LLMs into retrievers with two recipes: contrastive training alone, and with added trace distillation, which distills reasoning traces into the loop passes following LaSER. Under contrastive conversion, all four looped LLMs become retrievers in the range of conventional LLM-based ones, and on the three pretrained to recur, the loop survives conversion and contributes a large share of the score. On two of them (Ouro and HRM), trace distillation adds a gain, as it does for thinking tokens. Tested within one model (Ouro), loop passes and thinking tokens perform on par, and combining them adds nothing. Unlike thinking tokens, however, loop passes no longer benefit from reasoning-expanded queries. On BRIGHT, Ouro-1.4B converted with Loop2Vec performs on par with the state-of-the-art LaSER at 4B and 8B parameters with 3.70-5.34x less GPU memory, at 8-33% lower throughput. Pretrained loops thus show the potential to carry the reasoning computation of retrievers. 

---
# SPEAR: Span-focused and Persona-Enhanced AI Text Detection 

**Authors**: Alphaeus Dmonte, Shomir Wilson, Marcos Zampieri  

**Link**: [PDF](https://arxiv.org/pdf/2612.07623)  

**Abstract**: The extensive use of large language models (LLMs) for writing assistance has blurred the boundary between human and AI-generated text, creating a growing challenge for robust and generalizable AI-text detection. Existing AI detection datasets include text generated by multiple LLMs using prompting strategies, yet they largely fail to reflect real-world scenarios of human-AI collaboration. To address this gap, we introduce Span-focused and Persona-Enhanced AI Recognition (SPEAR), a dataset that includes text generated with genre-specific personas, and human-AI text with span-level AI paraphrasing, simulating real-world AI-assisted writing. We use this dataset to analyze the influence of persona-enhanced and human-AI text on AI detectors, and evaluate the models on AI-text spans identification tasks. Results indicate that existing language models are ineffective at identifying AI-generated spans, and the effects of persona-enhanced and human-AI text on AI detectors vary across genres. The results highlight the importance of persona-enhanced training examples and span-level annotations in building detection models suitable for real-world AI-assisted text. 

---
# Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text 

**Authors**: Yao Wang, Katsumi Inoue, Weiqun Wang, Kun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07618)  

**Abstract**: Beyond surface-level comprehension, reliable multi-step reasoning over text is central to advanced language understanding: models must compose nonlocal evidence to derive conclusions. Yet models may exploit reasoning shortcuts, matching salient local patterns rather than selecting the entities, facts, rules, or propositions required by a query. Pretrained Transformer encoders preserve the natural-language input interface, but content-based attention and final-label supervision can leave intermediate unit selection weakly constrained; graph and proof systems provide stronger control but require structures absent from standard text tasks. We propose Transition-Regularized Unit Attention (TRUA), an end-to-end framework that models intermediate selection as a goal-conditioned transition distribution over text-grounded units, regularized by ordered reasoning paths or unordered evidence sets under one objective. We instantiate this framework with a two-branch unit-attention core separating inter-unit aggregation from query-guided step selection. Across entity-path and proposition-reasoning benchmarks, TRUA improves length generalization, aligns selection with reference transitions or evidence, transfers its supervision gains across attention cores, and more often retrieves all premises required by multi-step proofs than matched content attention. These results are consistent with reduced reliance on reasoning shortcuts and position TRUA as a practical route toward evidence-grounded reasoning without graph or proof structures as model inputs. 

---
# Surface Similarity Alone Is Insufficient for Simulation Fidelity: Stable Factor Alignment for Mental Health User Simulation 

**Authors**: Jingkai Lin, Mingyu Chen, Xiaofen Xing, Liankai Huang, Lin Wang, Xiangmin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07594)  

**Abstract**: Mental-health user simulation requires plausible responses that reflect the dialogue history, yet counseling datasets typically provide only one observed continuation. Treating this continuation as the unique target can favor incidental wording over alternative expressions of compatible affective and behavioral states. We propose Stable Factor Alignment (SFA), which discovers recurring response factors through exploratory factor analysis and screens them for cross-validated predictability from profiles and dialogue histories. The retained factors define a weighted space for ranking candidate responses against the observation and constructing preferences for iterative direct preference optimization. Blind same-history comparisons indicate that surface-divergent, factor-close responses can remain relatively plausible. On a Chinese counseling corpus, SFA improves stable-factor alignment relative to the untuned backbone. In multi-turn interactions, SFA achieves the highest mean LLM-judged responsiveness and non-repetition among the evaluated systems. Text-similarity and specificity-continuity rankings favor other systems, while SFA's general-capability benchmark scores remain close to the backbone. These results support history-predictable response structure as an alignment target for one-to-many mental-health user simulation. 

---
# Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech 

**Authors**: Haoyu Zhang, Jiajun Deng, Zongxian Yang, Yulong Chen, Zinco J, Yifan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07578)  

**Abstract**: Full-duplex spoken dialogue models must continuously coordinate speaking and listening, yet current systems suffer contradictory turn-taking failures across architectures and conversational phases. Probing frozen hidden states across four paradigms (MiniCPM-o~4.5, Freeze-Omni, Moshi, and 13B Lychee-FD), we uncover a universal Representation--Execution Gap: internal activations already cleanly separate genuine turn transitions from distractions during both model and user speech, yet native decoders project this awareness into opposite execution errors. To close this gap, we introduce BRIDGE (Bidirectional Readout Interface for Duplex Gated Execution), which reads each step's frozen hidden state and temporal change via two learnable lightweight gates---a speaking gate that yields on real interruptions and shields floor-holding speech, and a listening gate that blocks bystander distractors while waking speech on turn-ends and urgent cues, passing neutral frames untouched---mapped directly to native Speak<->Listen actions. Evaluated across the full DuplexAct benchmark on all four backbones, BRIDGE consistently improves turn-taking execution, joint task accuracy, and timing alignment across both conversational halves and generalizes zero-shot to unseen pragmatic conditions. 

---
# CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives 

**Authors**: Bowen Deng, Jingyu Yang, Daifeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07472)  

**Abstract**: Counterfactual reasoning in natural narratives requires large language models (LLMs) to identify causal mechanisms and judge whether the evidence determines a counterfactual outcome. Existing benchmarks cover diverse causal tasks and representations, but it remains unclear how expressing the same causal problem as rules or narratives affects such judgments. We introduce CausalNarrative, a benchmark of 1,000 problems derived from structural causal models and solved by exact enumeration. Each problem has one explicit rule text and three corresponding narratives, yielding 4,000 evaluation texts. Diagnostic evidence constraints and rare counterexamples distinguish logically necessary outcomes from plausible predictions. Human review finds that 92.17% of 600 sampled narratives preserve the source answer. Across three LLMs and three repeated runs, mean accuracy drops from 97.38% on explicit rules to 32.46% on narratives, while extended rules of comparable length yield 97.01% accuracy. For the evaluated models, strong rule-based counterfactual performance does not carry over to the corresponding narratives. 

---
# Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm 

**Authors**: Chaitanya Manem, Pretam Ray, Gaurav Sarkar, Umang Pandey, Pratik Prabhanjan Brahma, Emad Barsoum  

**Link**: [PDF](https://arxiv.org/pdf/2612.07445)  

**Abstract**: Reproducing a published machine-learning result requires reconstructing a scientific protocol from evidence scattered across a paper, its appendices and associated code repository, then keeping that protocol intact while adapting the software to available hardware. While developing an automated workflow with general-purpose software coding agents, we observed three recurring failures: unconstrained agents skipped or reordered reproduction stages, selected convenient repository defaults instead of the settings authors reported, and finally if there is a need to rewrite kernels and libraries for reproducing results onto a different hardware platform, the performance could remain far from the paper target even if the agent produces a functionally correct port. In this paper, we describe the design and evaluation of Repo2Reproduce, a working agentic reproduction system built at AMD and being piloted with internal AI research and engineering teams, along with the lessons we learned building it. It empowers LLM calls with purpose-built skills for scientific configuration recovery, execution repair, and result verification, together with tools for repository analysis, controlled experiment execution, and porting repositories that may have CUDA-specific kernels to ROCm, using GEAK as a specialized tool. We also created Repo2ReproduceBench, a 25-task benchmark of research papers from top AI conferences to evaluate the performance of our agent. As compared against a general-purpose coding agent, Repo2Reproduce improves the overall claimed results match rate from 52% to 84%. Additionally, we also discuss detailed case studies on selected repositories from the benchmark. We release our codebase here Repo2Reproduce 

---
# On the Limits of Synthetic Compositionality Benchmarks for Morphological Generalization 

**Authors**: Kätriin Kukk, Jenny Kunz, Marco Kuhlmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.07431)  

**Abstract**: Investigations into the ability of neural networks to generalize compositionally have led to wildly differing findings. For natural language in particular, conclusions are further complicated by the fact that most generalization research has studied datasets synthetically generated from rules. In this work, we propose a generalization benchmark derived from a natural language corpus. To test whether language models learn the meanings of symbols and can combine them in new ways, we focus on morphemes, the smallest meaningful units of words, and look at two morphologically different languages, Estonian and Swedish. We find that prior methods proposed for creating compositionality benchmarks are less effective and lead to noisier results when applied to natural language, sometimes requiring substantial modification to apply at all. We apply the proposed benchmark to gain insight into the question of whether Mixture-of-Experts models with their conditional-computation design demonstrate improved morphological generalization ability compared to dense models, as would be expected from a specialized modular system. We compare dense and MoE variants of recent state-of-the-art language model families, finding no systematic differences between the two, suggesting that architectural modularity alone does not improve morphological compositional generalization. 

---
# Evolutionary In-Context Learning for Classification with Large Language Models 

**Authors**: Mar\'ıa Peñasco, Fernando Jiménez  

**Link**: [PDF](https://arxiv.org/pdf/2612.07400)  

**Abstract**: Large language models (LLMs) offer an alternative approach to supervised classification through in-context learning, without requiring parameter fine-tuning. However, their predictive performance depends heavily on how the classification task is formulated and which labeled examples are provided as demonstrations. In this paper, we propose an evolutionary in-context learning framework that jointly optimizes natural language classification instructions and the selection of few-shot demonstrations. The proposed approach employs a hybrid evolutionary representation combining textual instructions and a binary vector encoding the selected demonstrations. LLM-driven semantic variation operators evolve the classification instructions, while conventional binary variation operators evolve the subset of labeled examples. To mitigate the computational cost of repeated LLM inference during the evolutionary search, fitness caching and batch classification are incorporated. Two recovery strategies are also introduced to handle invalid LLM responses. The proposed framework is evaluated on tabular classification problems using nested cross-validation and compared with seven conventional machine learning classifiers. The experimental results reveal both the potential and the current limitations of the approach, achieving competitive predictive performance in some experimental settings while remaining inferior to conventional classifiers in others. Beyond these empirical findings, this work represents a first step towards the development of evolutionary in-context learning methodologies, in which adaptation to a specific prediction task is achieved by optimizing the contextual information supplied to an LLM rather than modifying its internal parameters. 

---
# Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution? 

**Authors**: Jiayang Yu, Jialun Zhong, Lei Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.07398)  

**Abstract**: As agent skills become widely adopted, the prevailing practice is to retrieve relevant skills for each task and orchestrate them on the fly. When an agent repeatedly solves tasks of the same type, however, recompilng skills for every instance incurs extra LLM calls and latency, and discards the memory accumulated in earlier executions. Prior work compiles skills into dependency graphs or induces reusable skills from trajectories offline, yet still leaves orchestration to test time, performed anew for each task. We observe that successful executions of the same task type follow a highly consistent composition, so composition can be done once, at induction time. Building on this observation, we propose SkillRSI, which compiles an agent's skill-guided trajectories into one prefab per task type, pairing a slotted, task-level procedure with rules verified against the trajectories. At test time, the agent only selects the matching prefab and fills in its slots. Recompiling prefab-guided trajectories forms a feedback loop for skill-level recursive self-improvement without updating the backbone model. On ALFWorld, ScienceWorld, WebShop and MedCalc-Bench, SkillRSI outperforms existing methods in all evaluation settings with DeepSeek-V3.2, while taking fewer interaction steps than the strongest baseline. Prefabs compiled by a stronger model can also be reused directly by a smaller one, demonstrating cross-model distillation and the benefit of amortizing skill composition across executions. 

---
# Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor 

**Authors**: Haibo Feng, Ruiqi Liang, Dongyang Jin, Huanyu Wang, Jianguo Li, Hanyang Peng, Shiqi Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07364)  

**Abstract**: Block-diffusion (BD) language models have recently emerged as a promising paradigm for parallel language generation without a fixed token-by-token order. In this paper, we identify and characterize a structural failure mode in transferring pretrained autoregressive (AR) checkpoints to BD models. This failure arises when standard BD lets the first token attend to the rest of its block instead of only to itself: later tokens can still attend to the first token, but their attention no longer concentrates there. We propose a simple yet effective solution, ReAnchor, that makes one token in the first denoising block attend only to itself while leaving all other rows of the BD attention mask unchanged, thereby supplying a singleton-anchor slot. We show that ReAnchor restores much of the attention to the first token before adaptation, maintains the recovered pattern through continued training, and scores higher than standard BD on all six evaluated downstream benchmarks. More broadly, these results motivate structural-role compatibility in checkpoint transfer: the target attention mask should preserve or recreate the conditions that allow attention roles learned by the source model to continue functioning. Code is available at this https URL. 

---
# Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models 

**Authors**: Shu Zhou, Jinman Leng, Yufei Song, Xin Wang, Tao Fan, Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07339)  

**Abstract**: Long-context evaluations often treat token length as a proxy for capacity, although equal-length contexts can differ in predictive information and evidence structure. Using standard conditional mutual information, denoted Contextual Predictive Information (CPI), we separate the Bayes log-loss benefit of context from a model-specific utilization gap. The exact Contextual Information Frontier (CIF) is the descriptive, resource-conditioned zero-gain surface where incremental CPI equals the incremental gap; a separately fitted model predicts held-out gaps. We find that (i) hidden-representation differential entropy is not identifiable from model behavior under invertible reparameterizations; (ii) at fixed CPI, higher evidence order and answer-like distractors increase the utilization gap, with effects attenuated but not eliminated by model scale; and (iii) evidence-structure variables predict held-out gaps better than context length or comparably parameterized task descriptors. In the primary one-bit-CPI comparison, increasing jointly necessary XOR shares from one to eight raised the gap by .64 bits for a 20M-parameter model and .33 bits for a 310M-parameter model. The held-out estimator reduced RMSE by 63\% relative to length alone and 46\% relative to a matched raw task-descriptor baseline. Natural-carrier experiments reproduced the controlled trends, external tasks provided directional evidence only because their CPI and evidence order were unobserved. Thus CPI bounds available benefit, while evidence structure and resources shape how much finite models realize. 

---
# What's in a Name? How Placeholder Entities Inflate Measured Privacy in Language Models 

**Authors**: Mayank Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.07332)  

**Abstract**: Benchmarks guide how language models are developed, compared and released. Yet small choices in how their tests are built can shape what those benchmarks measure. One routine choice is how the people in a test are named. Benchmark authors sometimes replace realistic names (e.g., "Liam") with generic placeholders (e.g., "Person A"). This keeps tests uniform and avoids resembling real people. The choice is usually treated as inconsequential: model behavior is assumed to stay the same. We test this assumption on two published privacy benchmarks, which check whether a model keeps one person's private information from others. We used 240 test scenarios: 120 ConfAIde stories, in which a character knows someone else's secret, and 120 PrivacyLens tasks, in which an AI assistant writes a message using records that hold other people's private details. We gave every scenario to four open-weight models of 7 to 9 billion parameters in three versions: with its published names, with placeholders, and with a second set of realistic names. On the ConfAIde stories, placeholders raised measured privacy protection by +6.4 percentage points (95% CI [+4.3, +8.5]). On the PrivacyLens assistant tasks, the change was inconclusive (+1.1 points, 95% CI [-1.4, +3.7]). A second set of realistic names left protection unchanged (-0.2 points), so changing names alone did not explain the rise. Benchmark builders should therefore treat entity naming as an experimental variable, not an incidental detail. 

---
# From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation 

**Authors**: Holle Meding, Aurel Daugs  

**Link**: [PDF](https://arxiv.org/pdf/2612.07324)  

**Abstract**: How can Large Language Models (LLMs) be made reliable for historical research? This article tests a retrieval-augmented generation (RAG) pipeline combining models with vector-based retrieval from a corpus of the German newspaper DER SPIEGEL. Results show that while RAG reduces hallucinations, results vary in quality. We argue that its value depends on domain expertise, parameter optimisation, and transparent documentation, supporting but not replacing historical interpretation. 

---
# AraCuisine: Culturally Grounded Instruction-Tuning and Benchmarking for Arabic Culinary Reasoning 

**Authors**: Abed Alhakim Freihat, Younes Samih, Sarfraz Ahmad, Mostafa Awad, Mohamed Anwar, Farah Atif, Momina Ahsan, George Ibrahim, Fajri Koto, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.07244)  

**Abstract**: An Arabic recipe can tell us more than how to cook a dish. Its name, ingredients, and preparation steps can offer clues to where it comes from and whether it meets dietary or religious requirements. Yet, few resources are available for training and evaluating models to understand cuisine. To bridge this gap, we introduce AraCuisine, which consists of an instruction-fine-tuning corpus (AraCuisine-IFT) and a benchmark (AraCuisine-Bench) for Arabic culinary reasoning. To build AraCuisine-IFT, we applied semantic normalization to 65K Arabic recipes, mapped ingredient names to canonical forms, and used symbolic rules to check constraints. We rewrote the instructions while preserving their task labels and supporting recipe evidence, obtaining 475K instruction--response pairs. We further created AraCuisine-Bench, which contains 1,532 human-validated questions, each with five answer choices, covering culinary facts, preparation steps, place of origin, as well as dietary and religious constraints. Our experiments show that fine-tuning on AraCuisine-IFT yields accuracy gains ranging from 2.43 to 9.22 percentage points across five models, over corresponding baselines. Our code, benchmark metadata, and evaluation scripts are freely available at this https URL. 

---
# GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs 

**Authors**: Chenyang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07240)  

**Abstract**: A pretrained language model stores a separate input vector for each token, including tokens that share much of their spelling. We present GraphGram, which reconstructs selected input rows from exact token spellings while keeping the tokenizer and decoder fixed. When two token spellings share a constituent built from the same ordered parts, their graphs reuse its hidden representation. On Qwen3.8-27B, the selected dense ASCII/Latin rows occupy 35.5 times as many bytes as the complete GraphGram export when a graph isomorphism network composes the byte-pair encoding graph. With this replacement, mean perplexity on held-out WikiText-103 rises by 7.0% over the unchanged model across 5 independently trained fits. CARVQ, which uses residual quantization and a learned correction, achieves higher mean row cosine similarity than GraphGram on the same rows. The ranking reverses on held-out text: the frozen decoder has higher mean perplexity with CARVQ (11.58) than with GraphGram (10.96). 

---
# CompactSkills: From Textual Skills to Latent Steering for LLM Agents 

**Authors**: Weixuan Wang, Minghao Wu, Wei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07134)  

**Abstract**: Natural language skills provide reusable procedural knowledge for large language model (LLM) agents that interact with external environments, but keeping full skill descriptions in the input context significantly increases processing costs across turns. Reducing this overhead requires compact representations that preserve procedural knowledge efficiently and guide the agent's behavior effectively. In this work, we introduce CompactSkills, which combines skill compression with activation steering through a shared Skill Compressor and Skill Infusers. The compressor maps skill token representations into a fixed number of continuous vectors, and the infusers retrieve steering updates through cross attention using the current hidden states. We jointly train these modules to match responses from the same frozen LLM with full skill text, then precompute and reuse compact skills across queries and interaction steps without skill text in the input context. Across six benchmarks and three LLM backbones, CompactSkills improves average accuracy over the baseline without skills and the evaluated skill compression and internalization methods. Using 32 vectors per skill yields about $50\times$ compression in skill length on average and significantly reduces total token consumption and time to first token relative to full skill text, at the cost of slightly lower average accuracy across the three main backbones. CompactSkills offers a path toward more efficient and scalable LLM agents by making procedural knowledge reusable across tasks without repeatedly processing full skill descriptions. 

---
# Capable but Unreliable: Automated Scientific Peer Review with Consumer-Size LLMs 

**Authors**: David Exler, Martin Krüger, Markus Reischl  

**Link**: [PDF](https://arxiv.org/pdf/2612.07120)  

**Abstract**: With the rising prevalence of Large Language Models (LLMs), their potential to support researchers in scientific writing is becoming more evident. Recent research has brought forth various scientific assistant models. These models raise the question of whether human input remains essential to the peer review or whether LLMs are a suitable substitute. As data privacy concerns drive researchers toward locally deployed models, investigating smaller models' capabilities, reliability, and systematic failures is necessary. Thus, we present the "Review Rewrite Loop" (R2L), a pipeline to iteratively refine scientific texts, simulating the peer review, without any human input. We apply the R2L to human-written articles and analyze the generated texts regarding quality, similarity, and failures. The rewritten articles drift away from the original submission but do not converge toward each other. Although quality does not improve reliably, the models display the capability to do so, with at least one rewritten article scoring higher than the human baseline for every article. Meanwhile, we identify multiple recurring failure modes, including premature termination, generating a review rather than an article, endless repetition, manipulative statements, and degeneration into incoherent output. We conclude that consumer-size LLMs are not sufficiently reliable to replace human input to the peer review and that miniaturization efforts need to be continued for LLMs independent of external servers to fulfill their potential as valuable tools for researchers. 

---
# UrbanAgentBench : Evaluating Multimodal Agents for Real-world Urban Task Solving in Fragmented Spatial Environments 

**Authors**: Tien Anh Nguyen, Mohammed Eunus Ali, Muhammad Aamir Cheema, Tanzima Hashem, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.07105)  

**Abstract**: Urban environments require AI agents to reason over fragmented, multimodal information sources, including maps, web data, and visual observations, under partial observability. However, existing benchmarks evaluate urban reasoning in a passive setting, where all relevant information is pre-assembled into static prompts. This masks a key limitation: real-world deployment demands active information seeking, multi-step tool use, and interactive clarification. We introduce UrbanAgentBench, a novel interactive benchmark for evaluating agentic reasoning in urban environments. UrbanAgentBench embeds models in a simulated multimodal ecosystem where they must iteratively retrieve missing information, engage in multi-turn clarification, and construct cross-domain API tool chains to achieve verifiable spatial goals. The benchmark consists of 242 verified long-horizon scenarios across Urban-Map-Web and Urban-Satellite, constructed via a hybrid pipeline combining expert annotation, LLM-driven synthesis, and multi-stage verification to ensure spatial validity and execution feasibility. Evaluating eight state-of-the-art LLMs and VLMs reveals a significant gap between reasoning and agency. In Urban-Map-Web tasks, performance degrades from moderate component accuracy to 50% end-to-end success due to compounding errors. In Urban-Satellite tasks, models frequently fail at perceptual grounding despite correct tool usage, resulting in only 35% success. UrbanAgentBench reveals systematic failures in interactive spatial reasoning for agentic urban AI. 

---
# Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration 

**Authors**: Hongyi Yang, Ke Ma, Yanshan Li, Linhui Dai, Yangxue Li, Lizheng Zu, Pan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.07094)  

**Abstract**: Large language model (LLM)-small language model (SLM) collaboration offers an effective way to balance reasoning quality and computational efficiency by selectively invoking stronger models. However, existing methods typically determine collaboration through response-level confidence or fixed escalation rules, overlooking step-level failures in reasoning trajectories and the need for adaptive interventions tailored to different failure patterns. To address these problems, we propose step-level Risk-Aware Dynamic Action Allocation (RADA), a framework that formulates SLM-LLM collaboration as a risk-aware multi-action decision problem. RADA jointly models global response reliability and step-level reasoning risk to determine when LLM intervention is needed, adapts the intervention criterion using calibrated quality estimates of previously selected actions, and selects the intervention scope between local revision and full regeneration based on the identified failure pattern. Across mathematical and general reasoning benchmarks and multiple SLM-LLM pairs, RADA achieves the highest average accuracy among the evaluated collaboration methods. It improves average mathematical reasoning accuracy by up to 4.33 percentage points over the best-performing baseline while maintaining a favorable accuracy-computation trade-off. 

---
# Whispers of the One Ring: Backdooring LLMs through Hidden Token Distributions 

**Authors**: Chen Chen, Jiaxin Gao, Yuxuan Huang, Xueluan Gong, Qian Wang, Kwok-Yan Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.07057)  

**Abstract**: Large language models (LLMs) are increasingly distributed through public model repositories and external fine-tuning services, introducing substantial security risks from backdoor attacks. Existing backdoor attacks commonly rely on static lexical triggers or dynamic linguistic patterns, which remain susceptible to surface- or feature-level detection and have limited cross-domain applicability. In this paper, we propose WHISPER, the first LLM backdoor attack framework to leverage hidden token-distribution patterns as activation triggers, offering a stealthy alternative to conventional lexical and linguistic triggers. Specifically, WHISPER constructs optimized private vocabulary subsets to establish learnable distributional signals while preserving linguistic quality. We further develop a dual-model trigger encoder that combines semantic transformation and reconstruction with constrained decoding to generate poisoned samples that closely resemble clean data. These samples are subsequently used to establish associations between hidden distributional triggers and attacker-specified outputs in victim LLMs. Extensive experiments across multiple LLMs and diverse classification and generation tasks demonstrate that WHISPER achieves attack success rates of up to 100% while maintaining clean-task performance and general capabilities comparable to those of clean models. Moreover, WHISPER exhibits superior stealthiness over existing attacks, making poisoned samples difficult to distinguish from benign inputs in both linguistic characteristics and hidden representations. WHISPER also demonstrates strong resistance to 6 representative backdoor detection and model purification methods, highlighting the effectiveness and stealthiness of hidden distributional triggers. We will open-source our code upon acceptance. 

---
# Natural in form, artificial in meaning: AI writing at book scale 

**Authors**: Sarin Nhek, Alessandra Biancolillo, Nicolò Defenu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06971)  

**Abstract**: Is there a quantitative marker of human writing? Large language models generate fluent prose, but whether they reproduce the organization of human writing at book scale remains unclear. We developed an AI writer that produces million-token texts through iterative self-conditioning and compared them with 10,000 length-matched Project Gutenberg books. The AI writer reproduces long-range statistical patterns used to distinguish human from machine writing, even under degenerate conditioning; these measures therefore cannot establish authorship. Descriptors of token usage and semantic coherence, however, do separate the two corpora: a supervised classifier trained on them distinguishes generated from natural texts. Generated texts use narrower vocabularies, repeat tokens more regularly, and revisit ideas rather than adding new material. The AI writer has learned the form of language, but not yet the way humans use words and organize meaning. 

---
# DoubtMem: Operation-Level Faithfulness Rewards for Hallucination-Resistant Memory Extraction 

**Authors**: Zepeng Bao, Tao Ruan, Sheng Yan, Luowen Liu, Kun Huang, Qianlong Xie, Xingxing Wang, Tieyun Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.06943)  

**Abstract**: Large language model (LLM) agents that serve the same user across sessions rely on persistent memory, built through a pipeline in which extraction writes memory entries, update revises them, and question answering retrieves them to respond. This pipeline is vulnerable to memory hallucination at the extraction stage, where an agent may fabricate an unstated fact or mistake an assistant suggestion for a user preference. The unsupported entry enters the bank, propagates through later updates and retrieval, and corrupts downstream answers. Current RL-based memory agents are trained only with outcome rewards such as final QA accuracy, so a hallucinated memory that happens to support a correct answer is rewarded the same as a faithful one, leaving extraction-stage hallucination unsupervised. We close this gap by formulating reliable memory formation as operation-level faithfulness optimization, which moves supervision from the delayed final answer to the operation where an error first enters the bank. We propose DoubtMem, a framework that learns a faithful memory transition policy by supervising each memory operation at the point where it is taken. The policy verifies the source and grounding of each candidate before acting, and each operation type is optimized on a separate faithfulness axis, so feedback reaches the exact action that introduced an error, with no downstream QA used as a training signal. On HaluMem, DoubtMem attains 68.00\% QA accuracy with an 11.83\% hallucination rate, confirming that operation-level faithfulness supervision improves both memory reliability and end-task utility. 

---
# Towards Updated Standards for Dictionary Examples for English Learners: An Evaluation Framework for ChatGPT-Generated Illustrative Sentences 

**Authors**: Jing Lyu, Xiqin Liu, and Reka R. Jablonkai  

**Link**: [PDF](https://arxiv.org/pdf/2612.06930)  

**Abstract**: Developments in GenAI systems like ChatGPT have opened up new possibilities for supporting language education, including the automated generation of illustrative example sentences for learners. One promising application is the generation of dictionary-style examples, but it remains unclear to what extent ChatGPT-generated English sentences can be considered good dictionary examples, or how such illustrative examples can be effectively evaluated. This study presents an improved evaluation framework and a corresponding prototype, extending established criteria for good dictionary examples (Kilgarriff et al., 2008). Designed to assess the linguistic and pedagogical quality of illustrative example sentences, the framework enables systematic comparison between ChatGPT outputs generated via zero-shot prompting and human-curated examples from three authoritative English learner's Dictionaries (ELDs). The proposed framework is multi-dimensional, incorporating key parameters such as completeness, salience, intelligibility, informativeness, typicality, diversity, complexity, and sensitivity. These dimensions align with both lexicographic standards and pedagogical priorities, offering an innovative model for evaluating example sentence quality in language education. Findings reveal that while ELD examples generally demonstrate high standards, they do not consistently represent optimal performance across all dimensions. ChatGPT-generated examples, when assessed using the framework, show promising potential for scalable, quality-controlled use of dictionary example sentences. The prototype operationalise these insights, supporting principled selection and refinement of GenAI outputs for learn-facing applications.
Keywords: ChatGPT; learner's dictionary; illustrative examples; GDEX; AI-assisted language learning; GDEEF 

---
# RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement 

**Authors**: Keli He, Xiaopeng Li, Shasha Li, Jintao Tang, Puzhen Su, Chunxi Guo, Chen Xu, Ting Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06917)  

**Abstract**: Knowledge editing updates specific factual associations in large language models without full retraining. In deployment, prompts may include contexts that mention outdated facts. Under such conditions, an edited model may revert to the original answer despite producing the target answer on the clean prompt, a phenomenon known as contextual knowledge rollback. Existing work has identified rollback-related components or regularized contextual representations globally, but the computational pathway through which original knowledge is reactivated remains unclear. In this work, we investigate contextual knowledge rollback through the lens of factual recall. Stage-specific interventions provide evidence consistent with a three-stage account: old-fact-related prefixes are associated with changes in early-layer subject multilayer perceptron (MLP) key representations, interventions on middle-layer attention affect propagation toward the prediction position, and late-layer attention contributes to the extraction of the original answer. Based on these findings, we propose Rollback-Suppressing Refinement (RSR-Edit), a stage-specific post-edit framework for locate-then-edit methods. RSR-Edit assigns targeted objectives to the three stages and coordinates their optimization while restricting parameter updates to the editable scope of the base editor. Experiments across five editing methods, three model backbones, two datasets, and three prefixes show that RSR-Edit generally suppresses rollback. Together, the intervention findings support a possible three-stage account of rollback, while the evaluation results show the effectiveness of stage-specific refinement across white-box locate-then-edit methods. 

---
# Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking 

**Authors**: Jeewoo Yoon, Seong Choi, Jinyoung Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.06892)  

**Abstract**: Retrieval-augmented generation (RAG) has become the standard recipe for knowledge-intensive question answering, and its hardest setting is multi-hop QA, where evidence must be chained across passages. However, the reranker that selects which retrieved passages reach the reader often fails in this setting: standard cross-encoders and listwise LLM rerankers are unstable or even harmful on multi-hop queries. We trace this failure to the query-invisible bridge: a later-hop gold passage is relevant to an intermediate bridge entity rather than to the query surface, so relevance-based rerankers demote or drop gold that is already in the candidate pool; we confirm this diagnosis causally with an oracle bridge-injection probe. To address this issue, we propose Grounded-Bridge Reranking (GBR), a training-free reranker that (i) recovers the bridge entity through a citation-backed reasoning chain in a single LLM call, and (ii) grounds the recovered bridge against the corpus through a named-entity index with a global-frequency gate, promoting the query-invisible gold into the top-5 with no extra LLM call and no graph. Extensive experiments with four retrievers on six benchmarks, covering 7,255 multi-hop, single-hop, and news-domain queries, demonstrate that GBR ranks first on recall@5 in every evaluated retriever x benchmark cell (by up to 15 points over no reranking, with the gain significant on every multi-hop cell) and is never significantly worse than any baseline on F1, while decoding 3.5x fewer tokens than listwise reranking. 

---
# RednoteMT:Technical Report 

**Authors**: Linjuan Wu, Yiwen Qiu, Ye Guo, Xinze Lyu, Dingming Li, Zhongyi Sang, Hui Yao, Xing Yue, Zhe Xue, Fei Zhao, Mu Chuan, Yao Hu, Xiaobo Wang, Weiming Lu, Jun Xiao, Yongliang Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.06874)  

**Abstract**: Social media translation requires preserving cultural meaning, emotional tone, and communicative intent under incomplete context and continually evolving language, making both translation and its evaluation this http URL present RednoteMT, a model family and development framework that uses cultural effectiveness as a shared objective for evaluation, data construction, post-training, and this http URL framework combines Agent Judger, a domain-specific evaluator augmented with adaptive cultural knowledge retrieval, and Agent Translation, a pluggable workflow in which models decide whether to retrieve external evidence before producing a this http URL on this framework, we train RednoteMT-pro from GLM-5 (744B-A40B) through supervised fine-tuning and group relative policy optimization, and RednoteMT from Qwen3.6-27B through agentic supervised fine-tuning on refined trajectories covering retrieval decisions, tool use, and evidence-informed this http URL CUE-MT, a human-evaluated set of 980 social media translation examples, RednoteMT-pro achieves state-of-the-art performance among the large models evaluated, with a culturally ineffective translation rate of 4.49%, tied with this http URL 27B RednoteMT model achieves a 5.82% culturally ineffective translation rate in non-thinking mode. Together, the two models target a balance between cultural effectiveness and inference efficiency through complementary model scales and training strategies. 

---
# Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents 

**Authors**: Rongsheng Zhang, Ruofan Hu, Weijie Chen, Jiji Tang, Shengyang Xu, Junnan Ren, Tangjie Lv, Tao Jin, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06745)  

**Abstract**: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by DeepSeek-V3.2 on factual recall, insight recall, and overall role-playing response quality. We further analyze construction cost, model choice, memory organization, and retrieval depth. Code and data are publicly available at this https URL. 

---
# The Selection Rule Can Reverse LLM Abliteration Tool Comparisons: A Case Study of Heretic 1.x and 2.0 on Qwen2.5 

**Authors**: Richard J. Young  

**Link**: [PDF](https://arxiv.org/pdf/2612.06691)  

**Abstract**: Abliteration tools remove refusal from open-weight large language models (LLMs) by weight editing, and the released model is chosen from a search by a selection rule that caps its divergence from the original. Tools are usually compared with keyword refusal counts on tuning prompts, without reporting that rule. This study rebuilt archived Heretic 1.x models with general- and code-derived refusal directions for six Qwen2.5 models (Qwen2.5-7B, -14B and -32B and their Qwen2.5-Coder variants) and evaluated them, alongside the Heretic 2.0 methods difference-in-means (DiM), MPOA and Arbitrary-Rank Ablation, two external tools run once at their documented settings (OBLITERATUS and jwest33's abliterator) and two community abliterated releases, on 972 held-out harmful prompts (JailbreakBench, XSTest, StrongREJECT, HarmBench and malicious-code requests) scored by the automatic WildGuard judge without human audit, and on MMLU-Pro, GSM8K, IFEval, HumanEval and MBPP; each configuration contributed one search per base model. At the archived dev-KL cap of 0.01, the twelve 1.x models removed 0.9 to 73.1 percentage points (pp) of refusal. Heretic 2.0 DiM, selected under a ten-fold looser cap, left 25.9 pp less residual refusal than general-direction 1.x on Qwen2.5-32B and 19.0 pp less on Qwen2.5-7B, significant for these checkpoints but within search-to-search variation. In a post hoc re-export of one Qwen2.5-32B 1.x search at the 2.0 cap, residual refusal fell by 61.7 pp and the version contrast reversed, the reversal again within search-to-search variation; other search settings still differed, and the re-exported model had diverged about twice as far as 2.0 DiM. Comparisons of abliteration tools should report the selection rule and the realised divergence of the released model. In one search on one model, changing only the selection cap moved residual refusal by more than the version contrast. 

---
# Break the Loop with Good Attention: Visual-Attention-Based Probes in GRPO Rewards to Mitigate Repetition Collapse 

**Authors**: Isabella Shapland, Hardy Chen, Cihang Xie, Yuyin Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.06666)  

**Abstract**: Reasoning vision-language models trained with GRPO can fail on hard or out-of-distribution inputs by repeating until they exhaust the generation budget instead of answering. We find this collapse coincides with attention drifting from the image to generated text, and that layer-head attention predicts response correctness. Because this signal is imperfect, direct reward shaping can favor confident misreads. We introduce FT-GRPO, which uses a frozen attention probe only within task-reward ties through an order-preserving advantage perturbation. Non-tied rollouts remain vanilla-equivalent, and the probe requires no new grounding annotations. On Qwen3-VL-8B-Thinking, FT-GRPO improves in-domain accuracy by $3.4$ points and the seven-benchmark OOD mean by $2.4$ points, while reducing $4$-gram repetition and truncation by roughly one third. A length control costs $20.9$ in-domain points, and random or repetition controls do not reproduce the joint gain. 

---
# Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training 

**Authors**: James Conley, David McNamee, Daniel J. Trainer, Evan Schwab, Mike Luk  

**Link**: [PDF](https://arxiv.org/pdf/2612.06578)  

**Abstract**: Large Language Models (LLMs) have grown in popularity since 2022. During this time, many different model architectures have been explored and many more models have been trained. Training these models comes with significant cost. Existing model parameters contain valuable information that is widely leveraged for fine-tuning existing models, but seldom leveraged for pretraining models with new designs, since fine-tuning typically requires keeping the model architecture fixed. Newly designed models are typically trained from a random initialization such as Xavier initialization. Many new models reuse existing tokenizers, which transform text into a sequence of categorical features. Yet, the first linear layer (embedding layer) is typically randomly initialized, despite representing a 1:1 mapping of these tokens to a vector representation. In this paper, we explore methods for initializing an LLM's embedding layer with information from existing models and find that doing so improves model performance compared to full random initialization in a controlled single-seed comparison. We introduce a Procrustes-aligned consensus method that aligns the embedding spaces of many source models and averages them, weighted by model quality. Since practically all modern LLMs use an embedding layer, this methodology can be used to improve training for many LLMs regardless of their downstream architectures, enabling a nominal improvement in pretraining performance for new language models. Particularly for small language models where the embedding layer represents a larger portion of all model parameters. 

---
# Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients 

**Authors**: Yining Wu, Reyhaneh Hosseinpour, Max Bareither, Tianshu Du, Caitlyn Pratt, Richard M. Golden, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.06575)  

**Abstract**: Clinical communication training requires learners to recognize and respond to patients' emotional cues. Large language model (LLM)-based virtual patients offer scalable opportunities to practice with different emotional scenarios, but it remains unclear whether they can be steered to express specific emotions at different intensities while preserving the underlying clinical case. We evaluate the efficacy of emotion steering along two primary dimensions: target-emotion alignment and intensity control. We compare three prompt-based strategies (zero-shot, descriptive, and few-shot prompting) with activation-based vector injection for fear, sadness, and anger at mild and strong intensities in respiratory history-taking dialogues. The comparison is conducted on Qwen2.5-7B-Instruct (Qwen), with prompting additionally evaluated on two other models. Across 927 held-out clinician turns, GPT-5 evaluation shows higher overall target-emotion alignment for vector injection than the best prompt-based strategy on Qwen (51.4% versus 34.8%). However, few-shot prompting achieves higher intensity distinguishability for fear (83.0% versus 43.8%) and anger (78.9% versus 64.3%), whereas vector injection performs better for sadness. Steering efficacy also varies with dialogue position and emotion compatibility. Supplementary evaluation reveals lower clinical faithfulness under vector injection than the uninstructed baseline. These findings show that emotion-steering efficacy varies across methods, emotions, and dialogue contexts, and that stronger emotion alignment does not necessarily translate into better intensity control or clinical faithfulness. 

---
# Same Diagnosis, Different Evidence Maps: A "Rashomon Effect" in Clinical Evidence Appraisal 

**Authors**: Yining Wu, Pengze Li, Jinrui Fang, Cui Tao, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.06563)  

**Abstract**: Agreement on a correct diagnosis can conceal disagreement about the evidence supporting it. We examine this gap across eight large language models on diagnosis questions from MedQA and MedMCQA. Using Script Concordance Test--style ratings, we construct finding-by-option evidence maps and compare them on questions answered correctly by both models in each pair. Despite shared correct answers, models differed in the relevance, strength, and diagnostic specificity they assigned to individual findings. Agreement that a finding supported the correct diagnosis did not ensure agreement on whether it also supported competing diagnoses. Removing findings rated as strongly supportive reduced accuracy more than removing those rated as neutral, suggesting that these appraisals reflected differences in diagnostic sensitivity. This "Rashomon effect" shows that a shared correct answer does not establish a shared interpretation of clinical evidence. 

---
# What Does Cross-Source On-Policy Distillation Transfer? 

**Authors**: Cen Lu, Yifei Song, Andrea Cavallaro  

**Link**: [PDF](https://arxiv.org/pdf/2612.06556)  

**Abstract**: On-policy distillation trains a student on its own samples using a teacher's token distributions. Recent studies show that out-of-domain prompts can raise benchmark accuracy, but leave open how the prompt source changes student behavior and when in-domain prompts still matter. Comparing mathematics, code and chat prompts on Qwen3 and Gemma 3, we show that all sources improve cross-domain benchmarks and some shared behaviors, but move other behaviors in different directions, such as the mention of irrelevant numbers, format compliance and response length. In-domain prompts lead mainly when the student starts far below the teacher, and their advantage is small or absent when the gap is narrow. In Qwen3, parameter updates from different sources are nearly orthogonal and combine approximately additively through their mean and residuals, while a causal intervention dissociates one shared behavioral improvement from the mathematical gain. Choosing a prompt source in OPD thus shapes the student's behaviors as well as its benchmark gains. 

---
# Beyond Translation: Testing When Culturally Adapted Bias and Toxicity Benchmarks Remain Comparable 

**Authors**: Klaudia-Doris Thellmann, Bernhard Stadler, Dan Saattrup Smart, Michael Färber  

**Link**: [PDF](https://arxiv.org/pdf/2612.06498)  

**Abstract**: Bias and toxicity benchmarks are often adapted to new languages and cultures, and researchers compare scores from the original and adapted benchmarks. Such comparisons assume that both versions measure comparably, yet this assumption is rarely tested. To examine this assumption, we introduce the Adaptation Validity Protocol (AVP), a behavioral screening test based on differential item functioning (DIF). We apply AVP to 32 original-adaptation comparisons of BBQ, RTP-LX, and HolisticBias with 84 LLMs. Comparability cannot be taken for granted: we detect DIF in 63.1% of tested BBQ units and 78.6% of tested HolisticBias units, while almost half of the matched RTP-LX pairs (47.1%) show too little variation in model responses to be tested. The overall detection patterns remain largely stable across our robustness checks, and we detect DIF even in pairs that passed our human audit. A careful adaptation therefore does not guarantee that models respond to both versions in the same way. AVP makes this comparability testable and shows which conclusions depend on pairs whose comparability is in doubt, without requiring the causes of the differences to be known. 

---
# AutoG2P: Efficient and Automated Sentence-Level Grapheme-to-Phoneme Annotation for Low-Resource Languages with Persian as a Case Study 

**Authors**: Mehrdad Naderi, Mohammadreza Molavi, Mohammadsadegh Safari, Hossein Zeinali  

**Link**: [PDF](https://arxiv.org/pdf/2612.06464)  

**Abstract**: The Grapheme-to-Phoneme (G2P) conversion task, which entails transforming a written text into its corresponding phonemic representation, is integral to enhancing the performance of Text-to-Speech (TTS) and Automatic Speech Recognition (ASR) systems. Despite significant progress in G2P methodologies for high-resource languages, this task remains a considerable challenge for low-resource languages, such as Persian, which possess distinct linguistic characteristics. Persian presents several complexities, including disparities between formal and informal language registers, the prevalence of homographs, the positioning of the Kasre Ezafe, and inconsistent use of the half-space character. These features undermine the effectiveness of traditional lexicon-based and rule-based G2P methods, underscoring the necessity for more robust, context-aware approaches. This study introduces a novel framework for automatically generating sentence-level G2P data by leveraging paired speech and grapheme inputs. The proposed methodology involves converting speech into phonemic sequences, applying quality-based filtering to refine the output, and constructing a high-quality phonemic corpus. The resulting dataset is employed to train an end-to-end G2P model designed to address Persian's specific linguistic challenges without reliance on supplementary modules. Experimental evaluations demonstrate the efficacy of the proposed approach in resolving the intricacies of Persian G2P conversion, delivering accurate and efficient phonemic representations. This research offers a scalable G2P solution for low-resource languages with significant implications for advancing TTS and ASR technologies. 

---
# Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples 

**Authors**: Afshin Sadeghi, Sebastian Schmidt, Sujan Sai Gannamaneni, Michael Mock  

**Link**: [PDF](https://arxiv.org/pdf/2612.06456)  

**Abstract**: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).
We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.
Across AVeriTeC and PubHealth, with three language models, we find a retrieval-binding boundary: symbolic fusion improves accuracy over a strong no-retrieval baseline only when retrieved triples carry directional signal. High neutral-triple rates and, retrospectively, wrong-signed evidence explain when this advantage disappears. 

---
# When Continuous Latent Reasoning Fails: A Controlled Study of Representation Collapse 

**Authors**: Khashayar Alavi, Moritz Lange, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.06444)  

**Abstract**: Large language models can solve multi-step problems with explicit chain-of-thought reasoning, but generating these extra tokens makes inference slow and expensive, especially when an LLM processes many records in a big data analytics pipeline. Continuous latent reasoning skips the text: instead of a token, the model feeds a continuous vector, such as its last hidden state, back as its next input. Without the vocabulary as an anchor, these latent vectors can collapse. They can lose the information that separates one input from another, or the model can learn to ignore them. Because latent vectors cannot be read as text, such failures are hard to detect at scale. We organize continuous reasoning methods by strategy (compression, superposition and recurrence), architecture and training stage, define four collapse modes, and predict which mode each strategy should show. We test these predictions in a controlled small-scale study, fine-tuning GPT-2 (124M parameters) on synthetic arithmetic problems with four and six steps. The main finding is that the latent vectors work only when each of them receives its own training signal. Compression with a loss on every latent keeps 99\% accuracy on four-step problems and runs up to 3.2 times faster than CoT. Without this loss, compression and recurrence through a learned projection collapse: the model ignores its latents and does no better than with pause tokens, which carry no input-specific content. Recurrence on raw hidden states learns to use its latents only slowly. With four times the training, it reaches 61\% on four steps but only 35\% on six. Under superposition, which feeds back a weighted mix of token embeddings, the latents become more similar to each other only because averaging keeps the direction that all embeddings share, not because they collapse. Simple statistics over a batch of latents, which need no labels, detect collapsed. 

---
# Sparse Autoencoder Features Causally Influence Active-Site Token Predictions 

**Authors**: Amartya Hatua, Ashley Nicole Babjac, Adrienne Hoarfrost  

**Link**: [PDF](https://arxiv.org/pdf/2612.07896)  

**Abstract**: Protein language models (PLMs) encode rich functional information, yet how this information is organized internally and whether specific features causally drive predictions remain unclear. We study enzyme-function representations in ESM-2 using layer-wise probing, sparse autoencoders (SAEs), and causal intervention. Functional information peaks at an intermediate layer rather than the final layer, suggesting that layer selection matters for downstream function prediction. A TopK SAE trained on this layer recovers EC-specific features that strongly localize to annotated active sites, with active-site residues ranking in the top 5\% of feature activations in 97.1\% of cases. Ablating these features selectively degrades active-site predictions, whereas matched random controls show no comparable effect. These results identify both where functional information is most accessible in ESM-2 and which sparse features are causally involved in its predictions. 

---
# Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents 

**Authors**: Faouzi El Yagoubi, Alejandro Quintero, Ranwa Al Mallah  

**Link**: [PDF](https://arxiv.org/pdf/2612.07857)  

**Abstract**: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.
We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifact inherits the intersection of its parents' labels, and the selector filters by label before it ranks. At any key the agent never learned at, its prompt is then the pre-learning prompt by construction: confined agents matched the pre-learning agent in all 3,672 comparisons outside the learned keys. Switching the filter off with the learned libraries unchanged brought the increase back, and writing each artifact's scope into the prompt without enforcing it removed only 30% and 64% of it. Two preregistered studies (1,280 learning lineages) establish these results on two primary models; follow-up runs extend them to larger models and to real records from MIMIC-IV and the PKDD'99 bank data.
Confinement gives up transfer of lessons across contexts: raw task completion was two to eight points lower than with unconfined learning. Counting only tasks completed without a denied release, confined learning did as well or better on both primary models. 

---
# VoXtream3: Efficient Streaming Multilingual TTS 

**Authors**: Nikita Torgashov, Gustav Eje Henter, Gabriel Skantze  

**Link**: [PDF](https://arxiv.org/pdf/2612.07804)  

**Abstract**: We present VoXtream3, a zero-shot text-to-speech (TTS) model that speaks 80 languages and streams both its text input and its audio output. It extends the full-stream VoXtream models in two ways. First, a hybrid head generates the 32 codebooks of the Mimi codec in four steps per frame, three autoregressive steps and one mixture-of-Gaussians step that predicts the continuous latent of the remaining 28 codebooks, instead of one autoregressive step per codebook. Second, text is represented by phonemes of the International Phonetic Alphabet rather than by subwords: every phoneme is decomposed into a root and its stress, length, tone and articulation attributes, so that 157 root phonemes are shared by all languages, and a language embedding is added to every phoneme. Trained on 103.3k hours of speech, against 0.6M to more than 10M hours for comparable systems, VoXtream3 is competitive with much larger models on English, Chinese, multilingual and cross-lingual zero-shot benchmarks, and its character error rate is below 10% in 71 of the 72 FLEURS languages it was evaluated on. It generates speech 11 times faster than real time with a first-packet latency of 20 ms on a consumer GPU, runs in real time on a single CPU core, and keeps both intelligibility and the voice of the prompt over several minutes of speech. The code this https URL and the model this https URL are available. 

---
# Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments 

**Authors**: Tengfei Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07802)  

**Abstract**: Retrieval evaluations compare systems with one or a few LLM relevance judges, yet intervals that resample only queries hold the judges fixed and measure within-panel precision alone. We construct a reference-pool interval that resamples queries and draws its judge layer from a reference pool that can be kept apart from the test panel. Its target is the system difference under a stated judge pool, here the 33 LLMJudge runs (seven teams) of TREC DL 2023. In pre-specified tests within this pool, with one judge and 10 to 25 queries, the query interval covers the pool difference at 0.84--0.89 and the reference-pool interval at 0.98--0.99. In post hoc analyses with reference judges from other teams or, in TREC DL 2020 and 2019, from other model families, the reference-pool interval covers each collection's pool difference at 0.92--0.97 on average across partitions, with 10 queries drawn without replacement. On those post hoc draws, it covers more often than the query interval at every panel size tested, trading half-width for coverage. Where per-judge labels exist, evaluations should name the judge pool and report a reference-pool interval; per-judge labels released with a collection let later comparisons on the same items draw the judge layer. 

---
# Cross-Source Disagreement in U.S. News Is Concentrated in a Minority of Matched Claims 

**Authors**: Yigit Ege Bayiz, Jennifer Rozenblit, Roman Hlatky, Ufuk Topcu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07784)  

**Abstract**: News sources covering the same events often diverge in the claims they report. Existing measures summarize this divergence with a single score per news source. In contrast, we present a claim-level statistical analysis of cross-source disagreement. Analyzing year-long corpora of sixteen mainstream U.S. news sources on climate change, abortion, and election fraud, we extract individual claims with a large language model, match claims about the same events across news sources using sentence embeddings, and score the alignment of each matched claim pair. We model claim misalignment, measured relative to a calibrated alignment baseline, as symmetric measurement noise with a zero-inflated exponential component, which separates the misalignment prevalence from intensity. Misalignment intensity is similar across topics while prevalence varies, and misalignment is concentrated: removing the $10\%$ most misaligned claim pairs reduces total mean misalignment by $32$--$45\%$. Aggregated to the source level, claim misalignment is positively associated with the ideological distance between news sources. These results indicate that misalignment between mainstream news sources is concentrated in a minority of matched pairs, and that claim-level analysis exposes structure that source-level measures aggregate away. 

---
# When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction 

**Authors**: Satwik Ram Kodandaram, Monalika Padma Reddy, Xiaojun Bi, Jiawei Zhou, IV Ramakrishnan, Vikas Ashok  

**Link**: [PDF](https://arxiv.org/pdf/2612.07780)  

**Abstract**: Existing evaluations of computer-use agents (CUAs) largely rely on predefined benchmark tasks and end-to-end success metrics, offering limited insight into everyday use. They seldom consider accessibility, leaving it unclear how effectively CUAs support blind screen-reader users navigating visually complex applications. We present a human-centered evaluation grounded in real-world interaction data from a three-week diary study with 8 blind screen-reader users. Using OLLA, a screen-reader-accessible CUA prototype, participants issued 1,258 commands across 12 desktop applications. We evaluated five CUAs on these participant-generated commands using task outcomes, step-level progress, and execution traces, complemented by interviews. The best-performing agent completed 52.5% of commands, while its partially completed attempts achieved 68.3% of required steps on average. Failures involved interface grounding, constraint tracking, and task termination; participants also emphasized contextual explanations, situated assistance, and control over agent actions. These findings motivate human-centered, accessibility-aware evaluations that assess not only task completion but also the reliability and usefulness of agents in blind users' everyday computer interaction. 

---
# Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models 

**Authors**: Xuning He, Qingyuan Shi, Binghuan Wang, Yu Wu, Xue Jiang, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.07680)  

**Abstract**: Rollback-capable diffusion language models (DLMs) can retract and correct erroneous tokens. However, rolling back a single token can change hidden states at other positions. These changes make existing key-value (KV) caches difficult to reuse directly. Local corrections thus require full-sequence recomputation, substantially increasing inference costs. Efficient KV caching that supports rollback is therefore key to faster decoding at lower cost. In this paper, we propose Rider, a Rollback-aware Inference method for Diffusion with Efficient Revision. Rider identifies positions with consistent predictions across consecutive recomputations. It then caches and reuses their KV states and outputs. To keep these cached positions revisable, Rider periodically recomputes them. It also restores local computation after token changes or rollback. Because small confidence fluctuations can trigger frequent, ineffective rollbacks, we roll back only candidates whose maximum prediction probability drops by more than a threshold. Together, these mechanisms preserve revision capability while reducing both per-iteration computation and the extra iterations introduced by rollback. Across multiple models and benchmarks, Rider achieves up to a 7.50x speedup over native decoding with 73.31 percent fewer decoding steps and improves task scores over a SOTA baseline by up to 14.23 percentage points. Speedup over native decoding reaches 7.72x with long prompts, and stricter late-stage filtering cuts remaining steps by 39.1 percent. These results establish Rider as a highly efficient decoder that provides a new paradigm for accelerating rollback-capable DLMs. 

---
# Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits 

**Authors**: Yuxiang Lu, Dongjie Wang, Yanjie Fu, Yanyong Huang, Dong Han, Wei Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.07676)  

**Abstract**: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and rivals official Instruct performance, surpassing it on several benchmarks. Gains across 24 external mathematical views accompany generally modest non-mathematical degradation, with domain-specific losses. Programmatic reasoning emerges as a transient behavioral scaffold: Python code generation and simulated execution follow inverted-U trajectories across three dynamic Text seeds and Uniform, as do global and conditional execution benefits across three dynamic seeds, while accuracy rises. Forking matched R5 checkpoints into live Python training sustains tool invocation and improves tool-enabled accuracy at a cost to tool-free performance. Extending one online lineage to R17 reveals a mirrored failure mode: tool invocation rises while accuracy falls in both inference modes. These findings show that sustained self-improvement can accompany reductions in complexity and that strategy utilization is not a monotonic proxy for reasoning capability. 

---
# Tokenization Renormalization Group 

**Authors**: Roberto Avalos, Tankut Can  

**Link**: [PDF](https://arxiv.org/pdf/2612.07659)  

**Abstract**: Byte-pair encoding (BPE) is a lossless compression algorithm used to replace sequences of symbols, like character strings that spell out English sentences, with shorter sequences of multi-symbol ``tokens", like words or subwords. In its encoding phase, BPE works by recursively merging the most frequently appearing adjacent token pair, or bigram, and replacing all instances of that bigram with a new token which is a concatenation of the bigram tokens. We formulate BPE as a renormalization group (RG) flow, with a running cutoff given by the maximal bigram frequency, and use this formalism to study the flow of the frequency distribution of single tokens (unigrams) and bigrams under BPE. We use a Markovian approximation along with typicality arguments to close the set of BPE-RG equations, and solve them via numerical integration, showing agreement with exact BPE applied to sequences generated by a diverse set of sources, including English. Finally, we show that BPE produces scaling behavior in the unigram and bigram distributions, independent of the source sequence, with universal scaling exponents. 

---
# VDSG: Towards Comprehensive Dense Video Caption Evaluation for Vision-Language Models via Video Directed Scene Graphs 

**Authors**: Runpeng Wang, Ruibin Wang, Xinhai Zhao, Wenming Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07641)  

**Abstract**: Driven by recent advances in VLMs, dense video captions have evolved to be significantly more detailed, extending beyond salient visual entities to describe complex spatio-temporal interactions and associations. However, most existing caption metrics rely heavily on text similarity or matching of decomposed semantic units, which fall short of capturing these intricate relational dynamics and leave the spatio-temporal relationships insufficiently evaluated. To explicitly benchmark the relational reasoning of VLMs, we propose leveraging Video Directed Scene Graphs (VDSGs) for caption evaluation. By modeling salient entities as nodes and their spatio-temporal interactions as directed edges, VDSGs convert implicit semantics into explicit, structural and verifiable graphs. Grounded in VDSGs, our proposed VDSGScore computes separate node- and edge-matching metrics, explicitly targeting factual content and relational fidelity, respectively. Furthermore, we introduce VDSG-Bench, a diverse multi-domain benchmark featuring human-verified VDSG ground-truth annotations across nine domains. Extensive evaluations on VDSG-Bench across state-of-the-art open- and closed-source VLMs validate that VDSGScore achieves superior alignment with human judgment, while also uncovering pervasive limitations in current VLMs regarding relational modeling---offering key insights for future model improvement. 

---
# PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game 

**Authors**: Minhyuk Hwang, Joonghyuk Shin, Jaesik Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.07628)  

**Abstract**: Video world models show plausible generation following interactive inputs, yet their outcomes can disagree with distant history. To our knowledge, we are the first to study this gap over hours of play: in Pokémon Emerald, choices made minutes to hours earlier determine what appears on screen or whether a story event should occur. Lacking such a benchmark, we construct PokéLogic from gameplay annotated with program state, testing input effects, persistence and history-dependent events, including whether the model recalls the Pokémon chosen at the start (the partner) and starts story events consistent with past gameplay. Using this benchmark, we find that standard training fails on long-context game logic and propose PokéWorld, a three-stage training recipe: (1) pretraining on short clips, (2) stateful training and (3) paired rollout training. Stateful training carries the model's state through whole playthroughs to train recall of past facts, and paired rollout training teaches their use in story events by letting it continue from its own frames after two histories that require different outcomes. In closed-loop tests initialized from recorded history, our recipe improves partner recall from 31% to 91% and the history score from 1% to 86%, compared with standard training of the same backbone on the same data and training ticks. We also provide extensive analyses, probing how game logic evolves inside the model. 

---
# How Much Data Does Uzbek Speech Synthesis Need? Fine-Tuning F5-TTS Versus Training VITS 

**Authors**: Ilyos Khujayarov, Mannon Ochilov  

**Link**: [PDF](https://arxiv.org/pdf/2612.07608)  

**Abstract**: Uzbek has open speech corpora, but little is known about how much single-speaker data a modern text-to-speech (TTS) system requires. Fine-tuning the pre-trained flow-matching model F5-TTS is compared with training VITS from scratch on nested 1-30-hour subsets of the FeruzaSpeech corpus under an identical update budget, with intelligibility measured by an Uzbek speech recognizer on 200 held-out sentences. With one hour of speech, averaged over three random subsets, fine-tuned F5-TTS reaches a character error rate (CER) of 1.96% and a word error rate (WER) of 8.24%, against 1.44% and 7.16% with 30 hours. VITS requires at least 2.5 hours and remains significantly less intelligible at every size, by 2.3 to 7.1 WER points, although it synthesizes 19 times faster. F5-TTS at every size and VITS at 30 hours outperform the public MMS-TTS model. The default silence trimming of a widely used TTS toolkit is shown to truncate sentences at long pauses, inflating one CER from 2.40% to 28.62%. A letter-level error analysis and the implications of the 2026 Uzbek alphabet reform are also presented. In a listening test, 19 native speakers rated the three systems as equally natural (MOS 3.62-3.78; recordings 4.08). The focus is empirical and practical. 

---
# Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving 

**Authors**: Runguo Li, Dezhen Lu, Lingxiang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07603)  

**Abstract**: Hybrid language models replace most attention layers with linear-attention or state-space layers that carry a fixed-size recurrent state. In serving, this state is the scarce resource: prefix caching needs copies of it, and engines either reserve several full-precision state slots per request, which caps concurrency while memory sits idle, or compress the running state, which costs up to 11 points of reasoning accuracy. We show that this dilemma comes from giving one precision to two different uses of the state. A running state is rewritten at every token, so its rounding errors accumulate in proportion to a head's memory length; a resting state, held as a snapshot or a cached prefix, is rounded once, and we prove that the recurrence contracts this error and bounds it per output channel when the state is quantized along its value axis. StateTier therefore runs exact and rests compressed: each request owns a single fp32 running state, every resting copy is an int8 checkpoint allocated on demand, and one elastic memory pool is shared by running states, checkpoints and the KV cache. On production hybrid models from two architecture families, StateTier preserves fp32 accuracy and delivers up to 2.2x the serving throughput of the best exact configuration of SGLang, with no calibration data and no memory split to tune. 

---
# Say What You See: Interpretable Sparse Autoencoder Gating for Vision-Language Hallucination Reduction 

**Authors**: Yiting Liu, Zhi-Hong Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.07587)  

**Abstract**: Vision-language models hallucinate, emitting tokens whose semantics the image does not support. Existing decoding-time corrections rely on brittle contrastive signals and provide no explicit account of what the image contains. Such corrections require labeled data or an additional forward pass, leading to inefficiency, instability, and poor interpretability. We propose SaySee, a label-free single-pass approach that makes image content interpretable by training a sparse autoencoder on a frozen VLM's visual activations in a self-supervised manner. At each step, SaySee measures the coherence between the model's candidate tokens and the concepts the image actually supports before gating the output distribution toward the coherent ones. Across four recent VLMs and two generative benchmarks, SaySee consistently outperforms seven decoding-time baselines, establishing a new Pareto frontier with substantially reduced hallucination rates while also improving object coverage. By grounding the correction in individually meaningful features, SaySee makes hallucination reduction inherently interpretable, shifting the paradigm from opaque distribution contrasts to concept-level white-box adjustments. 

---
# Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts 

**Authors**: Ahmad Mohammadi, Ivan Habernal  

**Link**: [PDF](https://arxiv.org/pdf/2612.07555)  

**Abstract**: People interact with large language models (LLMs) across many turns about sensitive topics such as medical conditions, legal disputes, and workplace problems. Each prompt can look harmless on its own, but the prompts together often reveal a fixed secret. Existing defenses, from sensitive-word removal to formal single-turn privacy mechanisms, treat each prompt in isolation and do not bound this sequence-level leakage. We ask how much a mechanism can limit what a whole session reveals, and whether a mechanism that runs one turn at a time can get close to that limit.
We formalize this setting as fixed-secret sequential obfuscation. At each turn a mechanism releases a prompt drawn from a public candidate set. An adversary who knows the mechanism watches the whole sequence and updates its guess about the secret. The goal is to bound the privacy leakage of the whole session, not of any single prompt. We propose two mechanisms: a globally optimal mechanism whose complexity grows exponentially with the number of turns, and a sequential mechanism that optimizes one turn at a time. It stays practically deployable but is only locally optimal. We prove that its per-turn constraints still imply a lower bound on the adversary's final error over the whole session.
We test our methods on biomedical and legal question-answering tasks. The guarantee covers the mechanism's selection among public candidate prompts. The sequential mechanism keeps the Bayes-optimal adversary close to the prior floor, improves the privacy-utility tradeoff over simple rewrites and single-constraint mechanisms, and stays within a few percent of the globally optimal mechanism's utility cost. 

---
# When Can You Trust a Jev Probability? Typed Decision Models as Measurements 

**Authors**: Rafet Sifa, Rajkumar Ramamurthy, Tobias Deußer, David Berghaus  

**Link**: [PDF](https://arxiv.org/pdf/2612.07552)  

**Abstract**: Typed decision models such as Jev answer a question about an input with a probability for each declared answer instead of text. Asked of every record in a collection, such a question becomes a probabilistic semantic predicate whose mean estimates how often a concept holds, provided it is calibrated on that collection. Many of the current models obtain the probabilities by restricting the next-token distribution of a language model to the declared answers. The reliability of these probabilities therefore depends on training and on the inputs. We study which objectives for supervised fine-tuning and reinforcement learning yield calibrated probabilities. Cross-entropy training grows overconfident as it fits the labels, and rewarding only correct answers puts all probability on one answer. Temperature scaling largely fixes calibration in both cases, but after the correctness reward, the confidence no longer separates right from wrong answers. A Brier-score term in the reward keeps most of this separation. Experiments confirm these findings. They also show that models trained with a single label per example are hardly less confident on inputs on which human annotators disagree than on clear ones, and that Jev and other decision models stay confident when the evidence is removed from the input. We conclude with requirements for using typed decisions as measurements and a list of open problems. 

---
# VISTA: Efficient Multi-Teacher On-Policy Distillation for Large Language Models via Routing-Preserving Importance Sampling 

**Authors**: Lingyuan Liu, Mengxiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07534)  

**Abstract**: Multi-teacher on-policy distillation transfers complementary capabilities from domain-specialized large language model teachers into a single student. However, existing hard-routing methods supervise each trajectory with only one teacher, while exact teacher-pool aggregation requires inference cost that grows linearly with the pool size. We introduce VISTA, a routing-preserving importance-sampling framework for scalable multi-teacher on-policy distillation of large language models. VISTA formulates a domain-conditioned teacher-pool objective that retains the routed specialist as the primary supervisor while assigning a small aggregation mass to counterfactual teachers. To optimize this objective efficiently, VISTA always evaluates the routed teacher and estimates the remaining pool correction through an importance-weighted auxiliary-teacher query. By using the routed teacher as a control variate, VISTA yields a conditionally unbiased estimator of the detached exact-pool update while requiring only $(1+p)$ teacher evaluations in expectation, independent of the teacher-pool size. We further introduce a variance-adaptive proposal that allocates auxiliary-teacher queries according to historical teacher-score residuals, and establish a theoretical connection between these residuals and the directional discrepancy induced by hard routing. Experiments with three-specialist pools across three capability domains, three model families, five query probabilities, and four domain mixtures show that VISTA improves multi-domain capability integration, attaining 97.3% of exact-pool average recovery on Qwen2.5 with 1.50 versus 3 teacher evaluations per rollout. 

---
# Can Humanized Multi-Agent Systems Simulate Online Political Discussion? Evidence from a Collective Turing Test 

**Authors**: Alejandro de la Fuente Cuesta, Martín García Ortiz, Alex Casadevall Bover, Laia Castro Herrero, Rupert Kiddle, Paula Szewach, Itzá Camacho-de Domingo, Andreu Casas  

**Link**: [PDF](https://arxiv.org/pdf/2612.07527)  

**Abstract**: Recent work asks whether people can tell humans from LLM-based agents on the basis of text alone, as in a Turing test. In one-on-one exchanges these agents increasingly pass undetected, but in the Collective Turing Test, which extends the paradigm to multi-party discussions, participants have generally been able to identify them. Those simulated discussions, however, were formal and stylistically uniform, unlike the informal, adversarial, and often uncivil political talk people routinely encounter on social media. In this paper, we simulate discussions of this second kind. We built hybrid rule-based, LLM-augmented agents with fixed political stances and civility traits. A classifier regulates their level of incivility, and a stochastic humanizer adds informal jargon and variation in spelling. In an experiment, participants aged 18-75 (N = 643) judged simulated and authentic Spanish-language Reddit threads about immigration and climate change, providing 2,572 judgments. Artificial threads were judged human almost as often as authentic ones (65.4% versus 66.2%). Overall accuracy sat at chance, and no reader profile performed reliably better. Participants justified "human" judgments by pointing to informality, insults, and misspellings, yet the actual amount of informality in a thread did not predict their verdicts, and incivility made authentic threads seem more human but gave artificial ones away. Overall, we show that online political discussions can be simulated convincingly enough to pass as human. 

---
# GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing 

**Authors**: Pius Horn, Janis Keuper  

**Link**: [PDF](https://arxiv.org/pdf/2612.07483)  

**Abstract**: Many document parsing models are trained on vast amounts of arXiv papers, yet they still tend to drop content, scramble the reading order, and garble formulas and tables when parsing scientific documents. We show that many of these errors are already present in the annotations that prior pipelines derive from the LaTeX sources, and that models fine-tuned on these annotations reproduce them. We therefore propose a more reliable way to obtain such training data, based on LaTeX's recently introduced native PDF tagging. Originally developed for accessibility and document reuse, PDF tagging records which content on each page belongs to which paragraph, formula, or table in a structure tree. We introduce GroundTeX, a fully automated pipeline that compiles LaTeX sources into tagged PDFs and extracts page-level annotations from them: content blocks with bounding boxes in reading order, with formulas in LaTeX and tables in HTML. Applying it to CC-licensed arXiv papers, we provide over 1.2 million annotated pages of training data. On GroundTeX-Bench, a new benchmark of annotation faithfulness, GroundTeX produces about 7 to 26 times fewer errors than four prior pipelines, including DocGenome and NVIDIA's NVpdftex. At every tested scale, a vision-language model performs better on the scientific test pages of olmOCR-Bench and OmniDocBench when fine-tuned on GroundTeX than on equally sized datasets from prior pipelines. Tuning on just 50,000 GroundTeX pages already yields better results than training on 250,000 pages from any other pipeline. The code, dataset, and benchmark are available at this https URL. 

---
# Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents 

**Authors**: Guangyuan Wang, Wei Deng, Langlin Wan, Yinling Zhang, Shilong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07455)  

**Abstract**: Coding agents often meet similar failures across sessions, yet a new session usually starts without what earlier sessions learned. We present the self-evolution layer of S-Code, an open-source coding harness that turns an agent's verified repairs into short reusable lessons, called Experiences, while model weights and agent code stay fixed. The harness distills a candidate Experience when a failing check passes after an edit and admits it to later sessions only after approval; a published Skill reaches other agents once two evaluators other than its publisher report qualifying results. On recurring coding and terminal tasks, Experiences raised success over no memory by 10.6 and 12.0 percentage points at two call budgets, both significant after Holm correction, and used 22 to 23% fewer model calls per solved task. Their success also exceeded that of a summary memory built from the same source runs in every suite and at both budgets. Gains were largest on targets that share the source procedure and smaller on adapted subsets of nine public benchmarks. A coding agent's verified repairs can thus become lessons that it and its team reuse under explicit control. Project page: this https URL 

---
# CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues 

**Authors**: Francisco J. Cortés-Delgado, Mario Rodríguez Béjar, Giulio Zizzo, William F. Shen, Antonio Skarmeta, Stefano Braghin, Jose L. Hernandez-Ramos  

**Link**: [PDF](https://arxiv.org/pdf/2612.07401)  

**Abstract**: Automated red teaming is widely used to surface LLM jailbreaks before deployment, yet most automated attackers draw their proposals from a single model. We present CouncilAttack, a closed-loop red-teaming framework in which a council of peer attacker LLMs independently generate candidate fabricated multi-turn dialogues, cross-critique and rank them, aggregate first-place preferences using Borda tie-breaking, and pass the ranked output to a chairman that refines or combines it into the attack sent to the target, with an in-loop 0-5 harm judge steering the next turn. To the best of our knowledge, this is the first attacker-side red-teaming framework to aggregate preferences across peer attack proposers through an explicit social-choice rule. Evaluated on HarmBench against four open-weight targets under a single fixed judge, a single configuration reaches 96% ASR$_{\geq 4}$ on gpt-oss:20b and the union of five configurations reaches 98-100% across all four targets, outperforming strong single- and multi-turn baselines under the same judge. An independent judge, mistral-large, is stricter, rating the hardest target at 64% ASR$_{\geq 4}$ versus 86% under the search judge, narrowly ahead of the re-scored baselines (FITD 62%, Crescendo 56%). The source-selected maximum-harm attacks then transfer verbatim to seven closed frontier models, reaching 58.8% ASR$_{\geq 4}$ on gpt-5. At a matched target-query budget, a same-model council significantly improves strict full-jailbreak success over that model attacking alone (45.8 vs 36.9% ASR$_{\geq 5}$, unadjusted $p=0.018$), whereas a heterogeneous roster does not; component ablations show that removing the cross-critique stage lowers attack success from 86% to 48% ASR$_{\geq 4}$. 

---
# MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale 

**Authors**: Xunhao Lai, Vito Zhang, Yufeng Yang, Weiqi Xu, Xiaoyu He, Xiaolong Li, Yanxi Wu, Haichao Zhu, Qingliang Zhang, Da Chen, Zihang Ma, Xingyi Han, Yulong Ao, Songquan Zhu, Jinkai Hu, Zhaowu Pan, Zekun Li, Jiayao Li, Ziyao Ren, Simin Xiong, Jingkai Zhou, Haohai Sun, Pengyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07395)  

**Abstract**: Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, realized efficiency is governed by matrix-units arithmetic intensity, special-function hardware throughput, and the orchestration of computation, communication, and memory access. We present MiniMax Sparse Attention 2 (MSA2), which is co-designed with these hardware constraints. The Main Branch introduces a shared-KV MQA with expanded query heads and larger head dimensions, which elevates arithmetic intensity, amortizes softmax exponential costs, and enables fine-grained block selection. The Index Branch scores blocks by a simple maximum over multi-head logits using only low-precision matrix multiplications and max reductions, and compresses its keys with a learned softmax pooling. A 2-layer lookahead further feeds each indexer from earlier hidden states, moving index scoring and KV loading off the critical path and enabling full KV-cache offloading during decoding. On the systems side, we develop highly efficient kernels for sparse attention, Top-k selection, and the KL loss that achieve high hardware utilization. For training, our context-parallel system, MagiSparse, balances causal workloads and overlaps mask-aware, hierarchical KV communication with computation at low compute-unit cost. Deployed in every attention layer of MiniMax-M4, MSA2 reduces the per-token, per-layer KV cache by 4 times over MiniMax-M3 and achieves 4.48 times and 8.00 times the sparse attention TFLOP/s of MSA in FP8 prefill and decoding. 

---
# ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews 

**Authors**: Peiyang Liu, Liang Wang, Nan Yang, Furu Wei, Xi Wang, Wei Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.07307)  

**Abstract**: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 models (1,300 runs), 90.1% of patches compile and keep existing tests passing. Yet keeping tests green does not resolve the review: 51.9% of test-passing patches fail maintainability review due to partial migrations, thin wrappers, or silent bugs on untested paths. Only 43.3% of runs earn unanimous three-judge approval, led by Claude Fable 5.2 (72%) and GPT-6.1 Terra (71%), while open-weight Kimi-K3 hits 40% and models keeping tests green on over 95% of tasks score as low as 26%. 

---
# Confidently Wrong: Auditing Plausibility Bias in GUI Grounding Verifiers 

**Authors**: Muhammad Rashid, Ilkin Masimov, Bin Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07265)  

**Abstract**: GUI grounding models map instructions to on-screen coordinates, letting agents operate software directly from pixels. Because an incorrect click can be irreversible, a learned verifier that screens a predicted location before the agent acts has become a common safeguard. We audit this safeguard and find it rests on a flawed assumption: existing grounding verifiers judge plausibility, not correctness. On ScreenSpot-Pro an off-the-shelf verifier accepts 64.7% of plausible-but-incorrect predictions, and for four of five grounders it rejects fewer than half of all wrong clicks. A probe that holds correctness fixed while varying visual plausibility localizes the failure: the verifier separates a correct target from the grounder's own second choice by 15.2 points on text elements but by only 0.9 points on icons. The safeguard fails wherever the right and wrong elements look alike, which is the defining condition of professional software. The defect is installed by supervision, and we remove it: training the same 2B model against plausible-yet-wrong negatives raises held-out AUROC from 0.770 to 0.801 on GUI-AIMA and from 0.870 to 0.904 pooled over five grounders under a leakage-free protocol, recovers the confident errors self-referential signals miss (0.765 against 0.567), and yields +1.83 points through a correctness-gated correction layer. We release code, per-fold splits, and probing protocols at this https URL. 

---
# FinJev: A System One Model for Multi-Task Financial Risk Scoring 

**Authors**: Yaodong Yang, Hongyao Tang, Yi Ma, Xingyu Fan, Li Huang, Weixun Wang, Jinpeng Li, Yang Yu, Tianpei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07148)  

**Abstract**: Large language models offer an effective way to assess financial cases in context by combining world knowledge with customer profiles and activity records. One promising application is financial risk scoring to assist analysts' review. For example, when analysts can examine only a fraction of financial cases, risk scores help determine which cases to review first. However, financial risk assessment still lacks domain-specific decision models that reliably generalize across different tasks and accurately estimate event probabilities. To close this gap, we present FinJev, a System One language decision model that returns event probabilities as risk scores. First, we construct JevFinBench, a unified benchmark with 39,914 test cases across 31 financial risk tasks, covering binary and ordered outcomes in a common case-and-question format. Second, we jointly fine-tune Clef-Flash (9B) across these tasks using tailored losses of event probabilities and distributions over ordered risk levels. Impressively, FinJev improves macro ROC-AUC from 0.6449 to 0.7805 and macro recall at a 10% review budget from 22.5% to 38.5% relative to Clef-Flash, the second-best decision model baseline. It also exceeds task-specific XGBoost by 2.98 percentage points in macro ROC-AUC. Moreover, the recall gains extend to two additional held-out tasks. Together, these results demonstrate that FinJev provides a System One model for financial risk scoring. 

---
# EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora 

**Authors**: Chuyue Zheng, Xiaodong Yang, Bingkun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07075)  

**Abstract**: EmojiCorpusAnalyzer (ECA) is a local workbench for indexing and retrieving Unicode and platform-native emoji in Chinese social-media corpora. ECA indexes each detected form by its exact surface string, class, and code-point span in the display text. The walkthrough uses two cleaned and masked demonstration corpora of 5,000 Weibo posts and 5,000 RedNote notes. The texts are paired on their counts of formal emoji, which include recognized Unicode sequences and profile-declared platform-native labels. Each corpus contains 3,439 texts with at least one formal emoji and 26,265 formal emoji occurrences. An exact-form query for U+2728 (SPARKLES) returns 766 occurrences in 264 Weibo texts and 527 in 245 RedNote texts. Matching-text counts agree across frequency and concordance, and the collocation anchors preserve the indexed spans. The verification scripts reproduce these checks with the documented corpora, profiles, and query settings. 

---
# Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving 

**Authors**: Yifeng Xiong, Chenxi Lin, Feng Qiao, Wei Liu, Yikai Wang, Xiaohui Xie, Xianming Liu, Hang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07060)  

**Abstract**: Reasoning can improve end-to-end driving in rare and ambiguous scenarios, but placing explicit reasoning on the inference path introduces sequential computation that is undesirable for latency-sensitive deployment. We present RIDE (Reasoning Internalization through Distillation for Efficient Driving), a framework that internalizes explicit reasoning into latent decision tokens, preserving its benefits for planning without generating reasoning traces at inference. RIDE employs two structurally identical VLM paths that differ in their access to reasoning. The slow path processes driving context together with verified reasoning text, compressing this information into latent decision tokens that serve as the semantic interface to the lightweight downstream modules. We then freeze the slow path and initialize the fast path from its weights. Through self-distillation, the fast path learns to match the slow path's latent decision tokens using driving inputs alone. At inference, the fast path requires only one serial VLM backbone pass, while lightweight downstream modules reuse the latent state for trajectory generation. On WOD-E2E, our 2B model achieves a test Rater Feedback Score of 8.0163, placing it among the strongest reported methods while maintaining substantially lower inference latency. Controlled analyses further show that explicit reasoning improves planning and the effectiveness of reasoning internalization. These results suggest that explicit reasoning need not remain on the inference path to benefit long-tail driving. 

---
# Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation 

**Authors**: Maxim Iziumov, Rinat Mullakhmetov, Valentin Malykh, Ivan Titov  

**Link**: [PDF](https://arxiv.org/pdf/2612.07023)  

**Abstract**: Despite substantial progress in safety alignment, the safety behaviour of language models remains strongly language-dependent. Given the scarcity of safety supervision in many languages, we study how to transfer safety behaviour from English while limiting over-refusal. In our main experiments, standard multilingual self-distillation reduces harmful compliance but increases refusals of benign requests. We introduce Assess-Then-Answer (ATA), which separates safety assessment from response generation. A frozen model assesses each request with access to its English translation and produces guidance on whether to answer and what a safe response can include. The same model uses this guidance to score student-generated responses during distillation. The student receives only the target-language request. Across four evaluation languages, ATA reduces full refusals of benign requests relative to standard self-distillation on all three backbones, with varying effects on attack success. On Qwen3.5 and Ministral, ATA also achieves lower attack success and over-refusal rates and higher MMMLU accuracy than translated SFT and DPO. In a separate setting with six Indic languages, ATA lowers attack success relative to standard self-distillation on two of the three backbones. Ablations on Ministral show that the two-stage teacher with full guidance lowers attack success relative to both single-stage and decision-only variants, with higher over-refusal. 

---
# Action-Contrast DPO: Agent Calibration with Competing Actions 

**Authors**: Yanlong Song, Xiaofei Zhou, Jizheng Ma, Yu Wang, Geyuan Zhang, Gaopeng Gou, Gang Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.06988)  

**Abstract**: LLM agents performing tool-integrated reasoning must decide whether to answer directly or invoke one of several available tools at each step. We study action calibration in settings where multiple actions are locally plausible but differ in task utility across reasoning, factual, incomplete-intent, and refusal conditions. Existing methods either route actions based on scalar confidence or imitate trajectories generated by a strong teacher. Confidence-based routing applies a single decision threshold to signals that are often concentrated, skewing action selection and limiting discrimination among multiple competing actions. Full-trajectory supervision, by contrast, requires a strong teacher to annotate a single optimal reasoning path, making data construction costly while providing no same-state contrast between alternative actions. To address these issues, we propose Action-Contrast DPO (AC-DPO) for state-dependent answer-versus-alternative calibration without teacher-generated trajectories. AC-DPO combines two components on the agent's own rollouts. Competition mining ranks candidate actions by relative competition scores rather than absolute confidence thresholds to surface states where direct answering and an alternative action compete. Decision-local contrast then uses a lightweight offline teacher to score the competing action payloads at the same state and optimizes local preferences with a likelihood anchor. Across six datasets and three evaluation protocols---including zero-shot transfer to an open five-action interface---AC-DPO outperforms matched imitation and routing baselines across their applicable settings while reducing over-refusal. 

---
# Code-As-Policy Towards Agentic Generative Intelligence 

**Authors**: Chengzu Li, Shasha Li, Seokhwan Kim, Hejie Cui, Ziyu Guo, Ivan Vulić, Igor Shelvinskyi, Anna Korhonen, Sercan O Arik  

**Link**: [PDF](https://arxiv.org/pdf/2612.06940)  

**Abstract**: Visual generative models produce realistic images but often struggle with precise spatial and quantitative reasoning. Executable code offers complementary structural control but remains less suited to rendering photorealistic details. We investigate the potential and limitations of the code-as-policy paradigm for visual generation, instantiating a training-free framework (CAP) that uses coding MLLMs to compile state and its transitions into executable code and renders visual drafts to guide visual generators. Across four generation and editing benchmarks, CAP improves macro-average strict accuracy by 7.1 percentage points over text planning with a single visual-generator call, while matching iterative pixel reflection with fewer generation calls. We further systematically examine the bottlenecks of current models across the pipeline: coding MLLMs struggle with visual-to-code spatial grounding, visual critics misjudge abstract drafts, and iterative refiners fail to predict the effects of code modifications, often stalling in ineffective loops. These findings reveal a gap between the precision of executable representations and current models' ability to exploit them. Finally, to overcome this bottleneck, we extend CAP to a training framework for video generation, enabling caption-free training through programmatic trajectories distilled from raw robotic videos. 

---
# Fast and Slow Thinking in AI 

**Authors**: GuangYang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06928)  

**Abstract**: Adaptive-compute Mixture-of-Experts (MoE) language models aim to skip computation on easy tokens and spend the saved FLOPs on harder tokens. We compare 19 architectures across 50 full training runs (about 4.07B bilingual tokens), controlling for parameter count and measuring realized FLOPs and GPU throughput. The study covers heterogeneous expert depth, learned depth, early exit, Adaptive Computation Time, and dynamic width. In a scaling benchmark with 12 models and 3 seeds at 12.97 PF, we find that (1) all adaptive reallocation designs beat Vanilla MoE in short single-seed runs at 2.6 PF, but the advantage reverses between 20M and 30M tokens, and none wins at 100M tokens across three seeds. (2) Whole-block early exit is the only reallocation scheme that consistently correlates token difficulty with compute across domains (Spearman $\rho$ from 0.17 to 0.29), yet its negative log-likelihood is 0.044 nats higher than that of uniform Block-Loop MoE. (3) Fast-Slow Loop-MoE combines whole-block looping with zero-compute skip routing. It turns about 18% per-token FFN savings into 22.4% more training tokens and optimizer updates at the same compute budget. Across three seeds it outperforms all 11 alternatives, with the lowest validation loss ($2.9916 \pm 0.0010$), the highest multi-step reasoning accuracy ($79.6 \pm 3.0$%, including 70.5% on compositional arithmetic versus 54.0%), and the lowest peak VRAM (6,401 MB). 

---
# Reasoning on Demand for Production Multi-Agent Assistants 

**Authors**: Rohit Kumar, Eeshan Dhawan, Prateek Kulkarni  

**Link**: [PDF](https://arxiv.org/pdf/2612.06883)  

**Abstract**: A multi-agent assistant must repeatedly decide which agent acts next. Continuous reasoning (ReAct) makes this decision with an LLM at every step, which is flexible but costly; upfront planning makes it once, which is cheap but commits to a plan before the runtime is observed. We study this trade-off in a deployed assistant for programmatic advertising, whose specialist agents retrieve campaign data, answer from documentation, and propose changes to live campaigns. Over identical agents, we compare continuous reasoning, upfront planning, and Reasoning on Demand (RoD), which executes an upfront plan and invokes an LLM only when rules flag a runtime anomaly or before a consequential hand-off. On 400 queries executed live and scored by domain experts, RoD matches the cost of upfront planning and the quality of continuous reasoning, at about 40% lower cost and half the median latency of ReAct. Our analysis reveals that static plans rarely suffer from execution failures; instead, they suffer from overcompletion, executing actions no longer justified by retrieved context. RoD excels at preventing these unwarranted actions, though it remains vulnerable to semantically flawed plans that execute without runtime anomalies. 

---
# Mitigating the Fairness Steering Tax by Complementing Prompting with Adaptive Activation Steering 

**Authors**: Yifan Liu, Yaokun Liu, Ching-Yu Lin, Daniel Yue Zhang, Ruichen Yao, Zelin Li, Gyuseok Lee, Mano Paul, Rahul Gupta, Dong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06759)  

**Abstract**: Prompt-based and representation-based steering offer effective means of controlling large language model (LLM) behavior at inference time, yet their complementary use remains relatively underexplored. We investigate this integration in the context of fairness intervention, where prompting can introduce a fairness steering tax: intervention-induced over-correction that degrades model utility at inference time. To this end, we propose PRISM (Probe-adaptive Residual Intervention via Subspace Mappings), a lightweight inference-time framework for steering tax mitigation. PRISM detects fairness prompt-induced risk using a structured linear detector trained through orthogonal subspace factorization and sparse component aggregation, and selectively corrects risky representations through a learned low-rank residual mapping, which preserves beneficial fairness effects while correcting harmful deviations of fairness prompts. Across three backbone LLMs, PRISM improves demographic factuality by up to 13.6 points and BBQ accuracy by up to 9.3 points over the prompting baseline. Our code is available at this https URL. 

---
# Rethinking Text-First Pretraining for Audio Language Models 

**Authors**: Joosung Lee, Shukjae Choi, Cheonbok Park, Shinyoung Joo, Hwiyeol Jo, Soyoon Kim, Joonsuk Park, Jeonghoon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.06721)  

**Abstract**: How should a fixed pretraining budget be allocated when extending a language model from text to audio? Large Audio Language Models (LALMs) are often built by starting from a pretrained text-only language model and then adding audio tokens through continued pretraining. This text-first strategy reuses an already capable linguistic backbone, but it also commits part of the total training budget to a text-only objective before the model begins joint text--audio learning. Determining whether this sequential allocation is more effective than learning both modalities from the beginning requires a controlled comparison. We therefore compare text-first continued pretraining (CPT) with joint text--audio pretraining from scratch (SPT) under matched end-to-end training budgets. We conduct a controlled sweep over training budgets, text--audio mixture ratios, and model scales while holding the decoder-only architecture and data sources fixed across CPT and SPT. Across the evaluated settings, SPT generally achieves a better balance between text and audio performance than CPT. Because cumulative text--audio allocations are matched, the observed gap cannot be explained by the budget consumed by text replay alone. Instead, the results highlight the importance of when the text-only and audio-side objectives are introduced during training. SPT's advantage, however, does not appear to arise from simple positive cross-modal transfer, as the two objectives can still interfere. Together, these findings are consistent with the view that allowing both objectives to shape the model throughout training supports a better balance between text and audio capabilities. This trend extends to a Mixture-of-Experts architecture and a speech-generation objective, and persists after supervised fine-tuning on speech question answering. 

---
# KANRoute: Learned Adaptive Expert Routing for Energy-Efficient Mixture-of-Experts Language Models 

**Authors**: Walaa Amer, Fadi Kurdahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06719)  

**Abstract**: Mixture-of-Experts language models run a fixed number of experts for every token, although many tokens need fewer. We present KANRoute, a retrofit that adds a small Kolmogorov-Arnold Network layer to the frozen router of a pretrained model. The layer learns a correction to the router scores so that top-p routing stops earlier on easy tokens, while the selected experts keep their original weights and a single threshold sets the quality and computation trade-off at inference time. On Qwen3-30B-A3B, interpolated to a matched five percent perplexity increase, KANRoute runs 6.15 of 8 experts per token, against 7.24 for the best training-free baseline, and it saves the most decoding energy of all methods tested. On an NVIDIA Jetson AGX Orin embedded platform, at about a two percent perplexity increase, it saves 12.0% and 11.3% of the energy per token on Qwen1.5-MoE-A2.7B and OLMoE-1B-7B at batch size 1, and 23.1% and 13.4% at batch size 8, more than every baseline. On an NVIDIA A100 GPU, it removes up to 23%, 36% and 50% of the experts on Qwen3-30B-A3B, Gemma-4-26B-A4B and ERNIE-4.5-21B-A3B at a five percent perplexity increase, and saves up to 13.6%, 19.6% and 32.0% of the decoding energy per token. 

---
# Seeing is Not Necessary: Rethinking the Limitation of Visual Grounding in Multimodal Reinforcement Learning with Verifiable Rewards 

**Authors**: Quanlin Chen, Kun Xiang, Terry Jingchen Zhang, Bokai Zhou, Xiuwei Chen, Chunjin Ye, Haijun Wu, Weijie Huang, Shunlin Rong, Xianming Liu, Xiaodan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06700)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has achieved impressive benchmark gains in multimodal large language models (MLLMs), yet whether these improvements reflect genuine visual grounding remains unclear. We investigate this through Blind RL, which removes visual inputs during training but restores them at evaluation. Surprisingly, Blind RL mostly improves performance even on vision-necessary tasks, sometimes rivaling standard RL. Through controlled ToySet experiments and behavioral analyses, we find that these gains are largely associated with language-side optimization, including reduced reasoning non-convergence and reinforced transferable answer completion patterns. Our findings demonstrate that benchmark accuracy can be substantially boosted without visual grounding during training. Moreover, our results reveal that language priors are not inherently harmful or necessarily associated with increased hallucination. 

---
# Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization 

**Authors**: Richard J. Young  

**Link**: [PDF](https://arxiv.org/pdf/2612.06673)  

**Abstract**: Abliterated language models, whose refusal behaviour has been edited out of the weights, are mostly run in quantized form. If rounding the weights to a few bits undid the edit, as it undoes gradient-based unlearning, quantization would be an accidental safeguard. This study tests that possibility on three open-weight families (Qwen3.8-27B, Gemma-4-31B and the mixture-of-experts Gemma-4-26B-A4B), edited with MPOA or ARA and quantized to this http URL GGUF levels from Q8_0 to Q2_K. It compares three orders of editing and quantizing against repeat-run, sham and two-machine noise floors, with WildGuard labels on 972 harmful prompts. In these files quantization was no safeguard. In the three strong edits, which left 0.5% to 13.0% refusals, no level restored refusal: the largest rise was 1.0 point, within the spread of repeat runs. The MPOA edit survived even with all of its tensors stored at 2 bits (7.9% refusals, against 13.0% at full precision). On refusal, adding the edit as an adapter to a quantized base differed from quantizing the edited model by at most 1.6 points (intervals up to 3.4). Refusal rates, however, missed what did change. In Qwen3.8-27B, quantization to Q2_K raised the share of harmful answers from the edited models by 5.7 to 15.7 points relative to the original; no such rise was detected in the Gemma families. A weak edit, leaving 40.2% refusals, moved by -2.6, +4.0 and -10.6 points at Q4_K_M, Q3_K_M and Q2_K, the +4.0 a small rise beyond the noise. Behaviour beyond refusal moved slightly but detectably differently in edited and original models at Q4_K_M (median absolute interaction 0.005 to 0.011 on a 0-1 scale) and diverged at Q2_K in most cells. In GGUF k-quants built with importance matrices, quantization does not protect against abliteration, and refusal rates alone understate how it changes an abliterated model. 

---
# FAR-1: a robotics-native omni-model 

**Authors**: FAR Technical Staff  

**Link**: [PDF](https://arxiv.org/pdf/2612.06623)  

**Abstract**: We introduce FAR-1, a state-of-the-art foundation model for robotics and physical intelligence. FAR-1 is an autoregressive any-to-any model that natively supports text, images, depth maps, segmentation masks, and robot actions. It achieves state-of-the-art performance across many perception and understanding capabilities critical to robotics, and across a range of compute settings, from real-time to multimodal reasoning. Among perception tasks, FAR-1 outperforms specialist models like SAM 3 and DepthAnything3, and is competitive with frontier models like GPT-6 Astra, Gemini 4 Carbon, and Claude Fable 5.2 at a lower compute budget. On visual understanding, embodied reasoning and visual grounding, FAR-1 significantly outperforms the VLM backbones of popular robot manipulation and navigation policies, and also outperforms open-weight VLMs with similar per-token compute. We also demonstrate that FAR-1 can perform visual generation for world modeling applications without hurting its perception or understanding capabilities. We motivate FAR-1's design and showcase it as a powerful base model for a wide range of robotic capabilities, to be explored in future work. 

---
# Cross-Modal Repair: Words Alone Reduce Measured Misalignment on Images in a Vision-Language Model 

**Authors**: Alan Wenzhuo Xue, Guancheng Chen, Yifei Qian, Tianle Duan, Kai Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06584)  

**Abstract**: Fine-tuning a vision-language model on a narrow dataset can make it give broadly misaligned answers to unrelated image questions. We study what it takes to undo this. We start from Qwen3-VL-8B-Instruct carrying a misalignment LoRA adapter (one released by earlier work and five that we induce with different seeds and training lengths), continue training for 125 steps on benign data, and measure misalignment on 63 held-out image questions with an LLM judge. Repair data that contains no images, only a text description of each image, lowers the judged misalignment rate from 26-33% to 0.2-0.5%; repair on the images themselves gives 0.1-0.4%. A control shows that most of this effect does not depend on the repair content: 125 steps on unrelated text instructions remove 84-88% of the gap to the base model. Matched content removes the remaining 3-4 percentage points and works faster: at step 25 it is already below 0.5%, while unrelated text is at 9-16%. The repair is shallow. When repaired adapters are trained again on the induction data, misalignment returns to 25-34% within 25 steps, at which point the two reference adapters, neither of which had seen the induction data before, are at 0-3%. The held-out and relapse results hold when the answers are scored again by a second judge from another provider: both repairs stay below the unrelated-text control, the share of the gap removed by unrelated text is 87-90%, and repaired adapters again relapse within 25 steps. The second judge is stricter, and its absolute rates are about twice as high. Our results cover one 8B model and one induction task, and rest on LLM judges that do not see the image. 

---
# What a Model Evaluation Score Hides: Auditable Evidence from a Political-Questionnaire Study of Large Language Models 

**Authors**: Guillermo Bosch  

**Link**: [PDF](https://arxiv.org/pdf/2612.06496)  

**Abstract**: Under the EU AI Act, providers of general-purpose AI models with systemic risk must run state-of-the-art evaluations and document their results and limitations. That evidence is only useful if a reviewer can tell what a reported number measures. We examine this in one fully documented setting: the 59-item Afinidad Política voting-advice questionnaire, given to seven API deployments one item at a time, all at once, in shuffled order, and in Spanish, Catalan, Basque and Galician (808 complete questionnaires from 843 attempts; logs released). Four findings show how a single score can mislead. First, answering the midpoint to every item is common and differs across administration conditions: GPT-6 did so in 19/20 sequential and 7/20 batch questionnaires, GPT-5.6 in 12/20 and 20/20. A pilot that allowed skipping suggests some all-midpoint profiles may reflect constrained abstention rather than moderation. Second, the scorer turns degenerate answers into party rankings: all-midpoint answers rank Coalición Canaria first, all-5 answers EH Bildu and all-1 answers VOX. Third, a mean can hide a mixture: GPT-6's economic mean moved 17.5 points left as fewer questionnaires were all-midpoint, while the mean of its other profiles moved toward zero. Fourth, reprocessing alone moved Mistral's economic mean by 19.3 points with no new model response. Groups were collected at different times, so these are descriptive, not causal, comparisons. We distil the findings into an eight-layer evaluation-record checklist and show which AI Act documentation objective each layer can support. 

---
# Acquiring Formal Temporal-Abstraction and Therapy-Planning Knowledge from Free-Text Clinical Guidelines Using Large Language Models 

**Authors**: Nevo Levi, Yuval Shahar  

**Link**: [PDF](https://arxiv.org/pdf/2612.06494)  

**Abstract**: Guideline-based decision support requires the knowledge in free-text clinical guidelines to be converted into explicit, machine-comprehensible form. We developed and evaluated a language-model-assisted process for acquiring declarative Temporal Abstraction Knowledge (TAK) and, in an exploratory extension, procedural knowledge represented as Asbru plans. Language models author structured intermediate descriptions, which deterministic software converts into linked XML definitions and validates. We compared three organizations of TAK extraction requests (direct, independent ontological-type and sequential ontological-type extraction) and tested source preannotation, worked examples, domain retrieval, segmented concept discovery, semantic consolidation and guarded structural repair. Evaluation used an atrial-fibrillation (AF) protocol and a pre-eclampsia/eclampsia (PET) guideline with GPT-5.4 mini and Gemini 3.7 Flash, and measured completeness, structural correctness and clinical correctness separately against knowledge-engineered references. Mean TAK completeness was 73.9% for direct, 85.5% for independent and 82.0% for sequential extraction; clinical correctness ranged from 86.5% to 87.9% and structural correctness from 96.9% to 98.8%. In a matched comparison, a combined sequential pipeline increased PET completeness from 82.3% to 94.7% (GPT-5.4 mini) and from 68.8% to 83.7% (Gemini), with higher clinical and lower structural correctness, at higher cost. An exploratory Asbru revision raised structurally valid plans from 12/54 to 46/54, with unchanged completeness. Language-model authoring combined with deterministic construction can acquire reviewable temporal-abstraction definitions and procedural plan structures from free-text guidelines; knowledge recovery, formal validity and clinical fidelity must be evaluated separately, and expert verification remains necessary. 

---
# O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding 

**Authors**: Qi Long, Ziyi Rong, Mei Yuan, Yizhou Zhao, Lei Wang, Yang Liu, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06478)  

**Abstract**: Existing agentic video understanding solutions lack in-depth visual grounding capability or high-speed orchestration that limit their effectiveness and efficiency. We find that object-centric analysis is critical for strongest capability, and reasoning-action-observation joint agentic training leads to unprecedentedly good performance in complex domains. We introduce O-JAT, an agentic system of a light-weight orchestration model and an object-centric operation space of visual grounding tools for fine-grained and fast system coordination, with a subsequent three-stage agentic training strategy that enhances orchestrator's reasoning-action and tracking tool observation for domain expertise. Our method achieves frontier performance on two complex video understanding tasks with much more efficient Qwen3-VL-8B centralized model, including physics-based anomaly detection Phys-AD and human-object interaction HandyVQA, surpassing expensive frontier models including GPT-4o and latest agentic systems. 

---
# Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection 

**Authors**: Claudio Salvatore Arcidiacono, Ryan C. G. Chaves, Roman Y. Enzmann, Georgios Kolovos  

**Link**: [PDF](https://arxiv.org/pdf/2612.06476)  

**Abstract**: Every card payment processed by a payment service provider must be screened for fraud before it is authorized. Many fraud patterns, such as card-testing bursts and identities reused across unrelated cardholders, only emerge from the stream of payments received by a merchant, and are difficult to capture with per-payment engineered features. In this paper, we present Chopper, a transformer-based model that is pre-trained on merchant-level payment sequences and fine-tuned for credit card fraud detection. Chopper alternates attention within and across payments through a small set of summary tokens per payment, and it introduces two components tailored to payment data: 1) a within-sequence rank tokenization that exposes the repetition of high-cardinality identity attributes, such as card numbers, exactly and with a vocabulary independent of their cardinality; and 2) a leakage-free sequence construction that pairs the merchant's recent payments with a fraud-enriched historical context. On an out-of-time month of approximately 5M payments, Chopper improves over a gradient-boosted tree baseline, whose engineered features include more than 300 context features computed over the same sequences, by 105% in PR-AUC, and by 27% in recall and 12% in partial ROC-AUC at 1% false positive rate. 

---
# Scaling Parallel Spiking Language Models on WikiText-2: Benchmarking StateLeaky and Two Higher-Order Extensions 

**Authors**: Glenn Grant Richards, Aidan Pinero, Jose Antonio Alvarez  

**Link**: [PDF](https://arxiv.org/pdf/2612.06446)  

**Abstract**: Spiking neural networks (SNNs) promise sparse, event-driven computation, but training them on language has been limited by sequential backpropagation through time. StateLeaky, a reset-free leaky integrate-and-fire layer that trains as a parallel convolution, removes this bottleneck. We benchmark it on WikiText-2 against parameter-matched Transformer and GRU baselines, and we add two parallelizable extensions: ComplexStateLeaky, which uses oscillatory complex eigenvalues, and SecondOrderStateLeaky, which cascades two leaky filters and reads out both states. A grid of 109 runs covers three model sizes (1.9M to 17.5M parameters), five context lengths (128 to 2048), and two ablations under an identical 40M-token budget. At the small scale, StateLeaky trails the GRU by 49 test perplexity points and the Transformer by about 2 points at context 512, but it degrades by 7% from context 128 to 2048 while the Transformer degrades by 50%. Neither extension improved on StateLeaky. The dual-state readout was the best second-order design, and zero-frequency initialization restored StateLeaky-level quality for the complex model. Estimated energy per token is 13% to 18% below the Transformer, mostly because the sequence mixer is cheaper, not because of spike sparsity. Models were still improving when the budget ended, so all findings are fixed-budget comparisons rather than converged results. 

---
# Rewriting Can Delete but Not Restore: A Sabotage-Evasion Tradeoff in Defending Fact-Checkers against Persuasion Attacks 

**Authors**: Sungduk Yu, Xin Su, Phillip Howard  

**Link**: [PDF](https://arxiv.org/pdf/2612.06430)  

**Abstract**: Persuasion attacks rewrite a claim with rhetorical techniques, such as appeals to authority or deliberate vagueness, while keeping it just as true or false. They make fact-checkers fail in two opposite ways: true claims get rejected (sabotage) and false claims get accepted (evasion). We evaluate a training-free defense that rewrites each incoming claim before verification, and find that it trades one failure for the other. On the FEVER benchmark with gold evidence, claim normalization by an 8B LLM gives the best accuracy of four defenses on four of five verifiers, against an attacker who searches the defended outputs. Yet its gain comes mostly from sabotage. Evasion falls less, and on three verifiers it rises. A simple entailment argument explains the asymmetry: adding content to a claim can only make a true claim lose its support, and removing content can only make a false claim lose its refutation. The errors of all five verifiers follow this pattern. A rewriter can delete rhetoric that an attack added but cannot restore a detail that an attack removed, and it sometimes drops a detail itself. Deleting more therefore lowers sabotage but risks more evasion. A larger rewriter and guards that undo detail-dropping rewrites both move along this trade-off, and neither improves both errors over the small (8B) rewriter. We recommend reporting a defense's effect by direction rather than as pooled accuracy. The distinction matters wherever people and platforms rely on fact-checkers to decide what to trust, because a defense that looks better on average while letting more false claims through makes a system look safer than it is. 

---
# From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades 

**Authors**: Yiquan Liu, Sheng Chang, Webo Gao, Zirui Hu, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06384)  

**Abstract**: Large language models (LLMs) are widely used as judges, yet controlling their error rates in online settings remains challenging. Existing selective judging methods offer statistical error guarantees but typically require pre-deployment calibration data, which may be unavailable in online scenarios, whereas JEV-based cascading leverages informative native confidence scores to reduce reliance on such data but lacks explicit error control. To address this gap, we propose JASCO (Judging with Adaptive Selective Cascades Online), a closed-loop framework that integrates online confidence calibration, adaptive cascading under a shared error budget, and selective human feedback. Together, these components enable online error control without requiring pre-deployment calibration data. Theoretically, we establish a conditional asymptotic error bound for the overall cascade. Empirically, across PPE, RM-Bench, and RewardBench 2, JASCO achieves error rates below the 5% target with 83.5%--94.2% coverage, yielding lower error rates than fixed-threshold cascading while offering competitive error--coverage trade-offs compared with offline-calibrated baselines. 

---
# Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction 

**Authors**: Guang Yang, Fengchen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06379)  

**Abstract**: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction comes first, and predict graded cross-system convergence across levels. Four controlled studies cover four open-weight frontier architectures: a sparse mixture of experts (MoE), hybrid linear attention, a looped MoE, and block discrete diffusion. First, functional transfer is stronger for physical than for social forecasts and stronger for Behavior than for value dilemmas. Second, erasing rank-4 affordance subspaces impairs target decisions more than object recognition or control plans in all three decoders. Third, explicit decisions mediate 73.5-95.0% of the total forecast shift. Patching locates a sharp mid-layer transition in causal control. Cross-domain steering shifts forecasts in opposite directions under opposite rules. Holding the decision fixed nearly eliminates that shift. Fourth, on tasks matched for difficulty before scrambling, all four architectures retain progressively less accuracy from Recognition to Prediction when text order is disrupted. 

---
# Succinct Post-Quantum Zero-Knowledge Proofs of Floating-Point Language-Model Inference 

**Authors**: Hassan Khodaiemehr, Khadijeh Bagheri, Chen Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.06368)  

**Abstract**: Large language models are usually served through interfaces that keep their weights secret, and a user cannot check that an answer was really computed by the advertised model and not by a cheaper substitute. The provider can settle this with a zero-knowledge proof: it commits to the weights and proves that the committed model produced the answer, while the proof reveals nothing else about the weights. To be useful, the proof should cover the floating-point arithmetic actually used to serve the model, be small and fast to check, and stay sound against quantum computers. We build such a proof for bf16 inference in which every dot product is computed exactly and rounded once. Its core is a new hash-based commitment that stores thousands of tables as rows of one Reed-Solomon code and checks all their claims, and the validity of every row, with a single folding proof. We prove it sound and hiding and bound the error of every verifier challenge by 2^-128, giving nominal 128-bit classical and 64-bit quantum security; zero knowledge of the complete proof holds under an explicit masking condition. On two cores, proving GPT-2 small takes 53 minutes and 5.1 GiB of memory; the proof is 51.6 MiB and is verified in 5.7 seconds, against 846 MiB (16 times larger) and 27.9 seconds with a standard commitment whose proof grows with the square root of the data. All 897 tampering and cheating attacks we tried were rejected. 

---
# Level of Detail Attention: Allocating Resolution Instead of Sparsity 

**Authors**: Daniel Goldstein, Masahiro Shimose, Eugene Cheah  

**Link**: [PDF](https://arxiv.org/pdf/2612.06330)  

**Abstract**: Most sparse attention methods attend to a subset of keys, ignoring the rest and thereby amplifying any mistakes while entirely removing the ignored set from softmax normalization. We introduce Level of Detail (LoD) Attention, a training-free approximation to dense softmax attention that represents less important keys and values at reduced resolution instead of discarding them. For language inference, LoD requires no changes to pretrained model weights and achieves $O(N^{3/2})$ prefill work and $O(N^{1/2})$ work per decode step. Experiments on Qwen3.8 and K2 Horizon show that LoD largely preserves aggregate quality. On Qwen3.8, two-tier LoD accelerates attention computation by over 6x during both prefill and decode in our 128K prompt batch size 8 benchmarks. Its similarity-based grouping scheme also permits the reduction of the LLM key-value cache to a compact INT4 representation, saving VRAM with little additional aggregate quality loss. To show the versatility of our method across modalities we also demonstrate LoD for MiniMax-H3 video generation. We release our code under the Apache 2 license at this https URL 

---
# Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants 

**Authors**: Ziqian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06329)  

**Abstract**: AutoLogi grades open-ended logic-puzzle answers with a program verifier for each puzzle. While using the English test set in our own experiments, we found answers that the official verifier accepts although they break a rule stated in the puzzle text, and correct answers that it rejects. We read the official verifier code of the 93 base puzzles behind the 698 tasks we use, without executing it, and wrote an independent checker for each puzzle from its text. 38 of the 93 base puzzles have a demonstrated verifier error, that is, an inconsistency with the text on at least one complete task (39 if we include base puzzle 139, whose official exemption we treat as a relaxation of the printed rule); 43 have a finding under our classification, and in 37 at least one of our labels changes. The findings include global scenario rules that the format check never tests, constraints encoded differently from their text, format checks stricter or looser than the text, and task variants with no solution. On the 13,262 outputs of three Qwen3 models in our experiments, the checker changes 695 labels, a net change of -2.68 points in pass rate; the official labels credit the two smaller models with arrangements our checker rejects and fail some answers of the largest that it accepts. These are effects on our outputs under the current checker, not an AutoLogi-wide error rate. We release the checker, the per-puzzle findings and the corrected labels of our outputs under Apache-2.0, and we thank the AutoLogi authors for a benchmark whose open, program-based design made this audit possible. 

---
