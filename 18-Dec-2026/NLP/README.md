# On Post-Hoc Dimensionality Reduction of Text Embeddings 

**Authors**: Konstantinos Kalyfommatos, Andrianos Michail, Marius Huber, Bill Psomas, Simon Clematide, Juri Opitz  

**Link**: [PDF](https://arxiv.org/pdf/2612.29450)  

**Abstract**: Text embeddings are a core representation in modern NLP, supporting tasks such as retrieval, clustering, classification, and semantic search. However, embeddings often have hundreds or thousands of dimensions, creating substantial storage and efficiency challenges at scale. In this work, we present a systematic study of post-hoc dimensionality reduction methods across multiple modern embedding backbones, compression ratios, and downstream tasks. As an additional contribution, we introduce GeoPres, a simple and flexible dimensionality reduction method that explicitly preserves spatial geometry in the form of a linear map directly trained to preserve pairwise distances. Our experiments yield both coarse and fine-grained empirical profiles of different post-hoc dimensionality reductions, highlighting their tradeoffs, and shedding light on which tasks are overall more favorable to compressed embeddings. Specifically, we find that our simple method statistically significantly outperforms the others, on average, including in comparisons against more costly and complex non-post-hoc methods. Overall, our study allows to derive practical recommendations for selecting efficient post-hoc dimensionality reduction techniques in text embedding models. 

---
# DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models 

**Authors**: Jungwon Choi, Saehoon Kim, Byungseok Roh, Juho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.29415)  

**Abstract**: Full-duplex spoken dialogue models listen and speak at once, and every audio frame of both speakers appends key-value states to the cache, so its memory grows with elapsed session time, even during silence, rather than only with the amount of speech exchanged. We first analyze what this cache holds on two full-duplex models, MiniCPM-o 4.5 and Raon-SpeechChat. The cost of losing a token depends not only on its recency and accumulated attention but also on its content and on whether the token belongs to the user or to the agent. Eviction under a budget can also leave the model taking the turn while the reply loses its content, a failure that the next-token loss tracks poorly because the loss scores a given reply token by token rather than the reply that the model generates under eviction. We propose DuplexKV, a lightweight $L_0$-Gate trained jointly with the backbone under a fixed cache budget with an $L_0$-regularized objective and combined with attention and recency at inference, together with Judged Eviction Tuning (JET), which tunes the gate on an LLM judge's verdicts about the replies the model generates. On the user interruption task of Full-Duplex-Bench, DuplexKV with JET attains the highest judge score among prior eviction policies on both backbones even at small budgets, responding to almost every interruption, and its advantage grows as conversations become longer. 

---
# Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation 

**Authors**: Arnav Mantro, Leslie Barrett  

**Link**: [PDF](https://arxiv.org/pdf/2612.29410)  

**Abstract**: Current LLM-based question answering systems provide cited evidence for their claims. However, determining whether each claim within the generated responses is fully supported by its cited evidence is still an ongoing research problem. The task of evaluating attribution quality, or faithfulness to the source text, goes beyond the traditional idea of lexical matching used for relevance in early QA tasks, and the use of lexical models based on semantic distance or word overlap has declined in favor of NLI-based models and large fine-tuned models. The larger fine-tuned models tend to perform best on current special-purpose benchmarks such as AttributionBench despite struggling with OOD data. Still, exactly why human judgments of faithfulness should align better with LLM evaluators than those based on lexical entailment has never been fully explained. We address the problem with current entailment models by introducing bidirectionality and codifying that idea into a new evaluation modeling approach. We show that this approach is both lightweight and extensible yet competitive with SOTA LLM-based methods, avoiding the pitfalls of both standard NLI and word-overlap approaches. We further show that our model architecture is motivated by a deeper understanding of the gap between lexical distance and faithful claim attribution, exposing the conceptual mechanism behind attribution quality evaluation. 

---
# CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness 

**Authors**: Soroosh Tayebi Arasteh, Andreas Maier, Daniel Truhn  

**Link**: [PDF](https://arxiv.org/pdf/2612.29399)  

**Abstract**: Intervention-based measures assess chain-of-thought faithfulness by supplying a modified reasoning chain to a model and recording the answer change. The answer change is interpretable only where a teacher-forced replay of the model's unmodified chain reproduces its answer under free generation and the intervention changes what the chain implies. Neither assumption is usually tested. We introduce CRISP, a Controlled Reasoning Intervention with a Style-matched Perturbation. One generator writes a semantics-preserving control and a targeted semantic perturbation at approximately matched length and style. The ratio of the accuracy drop to the control's accuracy above chance has reference points at 0 and 1 and needs no baseline. Replay validity requires this replay to reproduce the model's answer. Intervention validity requires the perturbation to lower an evaluator's answer recovery. Both criteria apply to any teacher-forced intervention. Across 15 models and 9 benchmarks at a 128-token answer budget, 30/135 pairs fail replay validity and 26 more fail intervention validity. At a 4,096-token budget, we decode 22 of the failing pairs a second time. All 22 pass replay validity. So the criterion detected an answer budget that was too small. Under the small budget, the truncation baseline is negative on 6 of the failing pairs. On the pairs that fail intervention validity, the perturbation changed the recoverable answer on 28% of the checked items per pair, with an effect of 0.605 on these items. On pairs that pass both criteria, the share was 55% and the effect was 0.746. In a test on 16 such pairs of 4 models, removing the answer statements from the chains reduced the clinical estimates by 45%. At the cost of one teacher-forced condition and 3 evaluator calls per checked item, a study can establish that its numbers are interpretable before using them. 

---
# Entropy-Weighted Window Coverage for Auditing Language Model Watermarks 

**Authors**: Jun Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29372)  

**Abstract**: A sliding-window watermark hashes a secret key with the preceding $L$ tokens to score candidate next tokens: the generator favors high scores, and the detector flags passages whose score alignment yields a $p$-value below $\alpha$. Entropy-calibrated schemes such as OpenAI's textGrain scale their watermark target with next-token uncertainty (entropy) while preserving the key-averaged distribution. Black-box robustness auditing asks whether replacing a bounded budget of words, without the generator, its tokenizer, the key, or detector queries, leaves a passage undetected ($p \ge \alpha$) while seeking to preserve meaning. Existing selectors include methods ranking words by token surprisal (the negative log-probability of the sampled token, which can be large even when entropy is small) and methods counting affected windows equally.
We introduce Cascaded Window-Entropy Cover (CWEC). Because replacing one token can alter keyed lookups across up to $L+1$ positions, CWEC uses a small cross-family proxy model to estimate entropy and surprisal, greedily selects words maximizing newly covered proxy entropy minus a first-token surprisal penalty (discouraging edits to rare content words), and replaces them via an infilling model.
Across 450 textGrain passages from three model families, a 20% word-selection budget leaves 75.1% undetected at $\alpha=0.01$ with CWEC, versus 39.3% for random selection, 52.4% for surprisal-based selection, and 63.3% for unweighted window coverage at similar context-pair survival. Greedy CWEC closely matches the exact proxy optimum, retains higher embedding similarity than per-word entropy and surprisal baselines and unweighted coverage (while raising perplexity), and beats per-word baselines on green-list KGW and Gumbel-max watermarks on Mistral-7B. 

---
# Across Six Countries, Many People Feel Understood by AI, Even Though It Misjudges Their Moral Values 

**Authors**: Danica Dillion, Beth Anne Helgason, Baihui Wang, Kurt Gray, Mirta Galesic  

**Link**: [PDF](https://arxiv.org/pdf/2612.29329)  

**Abstract**: Do chatbots predict their users' moral beliefs more accurately when users confide in them more or feel better understood? We surveyed 586 chatbot users in Egypt, India, Kazakhstan, Mexico, Nigeria, and the United States. Across the six samples, 39% to 79% had sought personal advice from a chatbot, and 25% to 56% had told their chatbot something personal they had never told another person. The more often participants confided in their chatbot, the better understood they felt and the better they thought AI advice fit their culture. Although past work finds that AI values most resemble those of Western societies, participants in India felt AI advice fit their culture best and those in the U.S. felt it fit worst. Replies to identical questions varied more across participants' own chatbots than across repeated queries to a model given no personal information, and independent readers judged their chatbots' advice as more personalized. Yet neither feeling understood nor disclosure frequency reliably predicted how well chatbots modeled their users' beliefs. Participants' own chatbots predicted their moral judgments no better than a no-information baseline and less accurately than the average of other participants' answers to each question within the same country sample. Chatbot accuracy was not reliably higher for users who enabled memory or used their chatbot more often or for longer. One possible source of feeling understood is mind perception: participants who saw their chatbot as more capable of feeling (experience) or thinking and planning (agency) trusted it more, felt better understood, and saw AI advice as a better cultural fit. Attributions of at least some capacity for consciousness ranged from 38% (U.S.) to 95% (India). Our findings highlight a gap between the experience of alignment and AI's ability to accurately model human values. 

---
# Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation 

**Authors**: Sambal Shikhar, Lee Ming Xiang, Zhaksylyk Kabashev, Jean Lahoud, Sandesh Bharadwaj, Sunil Kumar Sahu, Onkar Pandit, Martin Takáč, Rao Muhammad Anwer, Federico Castanedo, Hisham Cholakkal  

**Link**: [PDF](https://arxiv.org/pdf/2612.29327)  

**Abstract**: Well-log interpretation requires reasoning over long, multivariate, depth-indexed measurements. The oil and gas industry relies on it to identify hydrocarbon-bearing zones, estimate reserves, and plan well completions. Although large language models (LLMs) could accelerate this process, how well they handle it is largely unknown. We introduce WellLogBench, the first expert-reviewed benchmark for this task, built with over 1,000 hours of expert review: 1,075 validated QA pairs across six petrophysical categories and three reasoning levels, from single-formation interpretation to cross-formation and multi-well synthesis. To make raw LAS logs usable by LLMs, we develop Petrophys, a Python petrophysics library that turns million-token depth-indexed logs into compact, lithology-aware structured contexts with reproducible calculations; Dynamic Feature Selection (DFS) then cuts the context supplied to the model by up to 70%. We also present WellLog-LLM, a domain-specialized model family built on three open backbones: K2-Horizon-3.7B, K2-Horizon-7B, and Qwen3.5-27B. Each backbone is post-trained with DPO and GRPO, then refined through inference-time Group Relative Context Optimization (GRCO). On the full benchmark, GPT-5.6 Luna (high) leads with an Overall score of 71.4. WellLog-LLM-27B reaches 66.9, on par with one of the strongest open-weight models, the 763B DeepSeek V4.1 Flash, with 28x fewer parameters, and WellLog-LLM-7B comes within one point of it with 109x fewer. Both surpass the 1T-parameter Kimi-K2.6 and are on par with or better than the closed-source Gemini 2.5 Pro, and WellLog-LLM-3.7B is on par with Kimi-K2.6. Post-training raises the Overall score of every backbone by 9 to 11 points. Project page: this https URL Petrophys: this https URL Hugging Face: this https URL 

---
# How Often Should ASR Systems Refresh Their Vocabulary? Evidence from Emerging Names and Repeated Rare Words 

**Authors**: Guanzheng Wei, Ziyi Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29323)  

**Abstract**: How often does a frozen speech recognizer reproduce an emerging name, and when does an external vocabulary update help? We evaluate eight frozen ASR models across five architectures and four eras (2023-2026)--Whisper-large-v3, SeACo-Paraformer, SenseVoiceSmall, Whisper-v3-turbo, GLM-ASR-Nano-2512, FireRedASR2-AED, and Qwen3-ASR-0.6B/1.7B--on 119 dated review clips (Horizon 49), a 159-clip breadth set (Breadth 84, 52 families), and PureCoinage-24 (24 late-2024-2026 coinages and non-serial product compounds, 41 positives, 20 negatives). After context-free Mandarin numeral normalization, all six autoregressive models converge into a narrow 45-51% unaided ceiling on Public 57 (28-35% on OpenClaw), while non-autoregressive models trail at 24-32%. Stripping serial versions, acronyms, homophones, and standalone mature brands in PureCoinage-24 drops unaided recall across all eight models to 9.7-37.8% (0.0 pp ITN lift). With three title-free prompt slots, daily catalog refresh raises Qwen3-ASR-1.7B recall on Horizon 49 from 79.2% to 90.0% over a 30-day cycle (+10.8 pp), concentrated in the launch window. Without titles, pinyin-Metaphone Top-3 retrieval lifts Qwen3-ASR-1.7B from 45.9% to 85.9% on Breadth 84 (+45.3 pp family-weighted, 0/28 FP), scaling to 71.6% (+32.9 pp, 0/28 FP) at 10,000 distractors; on PureCoinage-24, it lifts 1.7B to 91.7% (+53.8 pp [35.1, 71.9]) and 0.6B to 86.5% (+58.0 pp) with 0/20 FP (63.9% at 10,000 distractors), outperforming SeACo-Paraformer hotwords (17.0% even with oracle) by >74 pp. Across 5,559 audiobook utterances and held-out LoRA runs, reliable external lexicons consistently outperform self-predicted histories and lightweight parameter updates. 

---
# Unveiling Depression on Social Media: Active Learning with Human-in-the-Loop Labeling for Mental Health Data Annotation and Analysis 

**Authors**: Mohsinul Kabir, Faria Binte Kader, Nafisa Hossain Nujat, Tasmia Binte Sogir, Fatin Abrar Shams, Hasan Mahmud, Kamrul Hasan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29307)  

**Abstract**: Progress in mental health research remains constrained by the accessibility of adequate, high-quality data. Annotating mental health data requires a lot of resources and expert monitoring. In this study, we explore the utility of active learning with Human-in-the-Loop labeling approach to reduce the annotation task for identifying signs of depression in people's social media posts. The data for this study was collected from the #WorldMentalHealthDay trend on Twitter, which is a popular mental health campaign to raise awareness of mental illness across the global population. From the pool of unlabeled data, we initially labeled a small portion of data to train an LSTM model with GloVe embedding; thereafter, the entire pool was labeled using uncertainty sampling, labeling the least confident data in each cycle. Along with the methodology, we present a high-quality dataset of 3659 samples, with a notable proportion of 22% of tweets indicating symptoms of depression. We also analyze the language usage of depressed and non-depressed individuals on social media by dissecting the semantic structure of tweets. The quality of the dataset was validated by establishing strong baseline results with state-of-the-art models and word-embedding techniques. The dataset and models for this study have been made publicly available. 

---
# WalawAya: A Resource-Constrained End-to-End ASR Framework for On-Device Detection of Quranic Recitation and Tajweed Errors 

**Authors**: Eyad Nasr, Muhammad Zaid Dar, Furqan Sajjad, Reham Mohamed Aburas  

**Link**: [PDF](https://arxiv.org/pdf/2612.29162)  

**Abstract**: Accurate recitation of the Quran in accordance with the rules of correct Quranic recitation (Tajweed) is a fundamental practice for Muslims worldwide. Yet, many learners lack access to qualified instructors, and existing digital tools often struggle to detect subtle pronunciation and Tajweed-related errors. We present WALAWAYA, a free offline mobile application for on-device recitation assessment that detects and reports recitation errors in near-real-time. WALAWAYA uses a novel end-to-end speaker-independent framework comprising two models: (1) a base model for accurate transcription, trained on 477.68 hours of recitations, and (2) a Tajweed model built on the base model to identify and annotate Tajweed rules, trained on 24.4 hours of annotated recitations covering the final Quranic volume. Both models are fine-tuned from a pretrained Whisper-tiny checkpoint using recordings from 25 professional reciters. The base model achieves a CER of 0.294%, a WER of 1.389%, and a Tajweed F1 score of 98.7% on validation data. To evaluate WALAWAYA in realistic settings, we conducted an IRB-approved user study with 21 participants from the general Muslim population. In real-world settings, the Tajweed model achieves a CER of 3.35% and a Tajweed F1 score of 86.37%, demonstrating robust performance under practical usage conditions. We deploy WALAWAYA on Android using Flutter supporting continuous recitation and near-real-time feedback. The models require 75 MiB of storage and 273MB of RAM during inference, with a 1.03-second average response time in the best-performing configuration. WALAWAYA eliminates server costs, preserves user privacy, and enables near-real-time recitation assessment through fully on-device processing. 

---
# MIRA-MINT: A German Benchmark for Generating and Checking STEM Teaching Material with Language Models 

**Authors**: Stefan Pietrusky  

**Link**: [PDF](https://arxiv.org/pdf/2612.29149)  

**Abstract**: Language models are increasingly used to create and revise teaching material, and it is often claimed in general terms that AI makes mistakes. How often it does, however, depends on the model and its configuration, and the quality of the resulting material is rarely measured systematically, especially in German. This paper presents MIRA-MINT, an open benchmark of 280 reviewed items for mathematics, physics, chemistry and biology in grades 7 to 10. Five task types cover creating learning tasks, explaining concepts, diagnosing student misconceptions, detecting false or outdated statements in textbook passages, and judging whether a task matches a learning objective. Open-ended outputs are scored by a panel of three judge models from different providers against item-specific criteria; the panel is validated against human ratings and an error-injection test. Ten models are evaluated without access to external sources, from models running on a laptop to commercial frontier models. Error rates differ markedly between models: commercial models fully solve 96 to 100% of the passages with false or outdated statements, local models 60 to 94%, although the best local model matches the commercial ones on misconception feedback. The validation further shows that rubric levels near the ceiling are unstable even for a single human rater, that a judge rubric contradicting the task can silently distort results, and that correctness ratings favour shorter answers. Data, code and all model outputs are released at this https URL and this https URL. 

---
# ClinTRACE: Benchmarking Clinical Reasoning as Evidence Accumulates 

**Authors**: Zhiwen You, Austin C. Rezigh, Zihui Yun, Alec B. Rezigh, Saman Nematollahi, Yue Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.29148)  

**Abstract**: AI-assisted clinical decision support requires large language models (LLMs) to reason and make decisions as evidence accumulates, rather than merely predict final diagnoses. However, existing benchmarks rarely provide expert reasoning traces aligned with the evidence available at each stage, making it difficult to assess how models reason and adapt to new information. To address this gap, we introduce ClinTRACE, a longitudinal clinical reasoning benchmark built from live, multi-expert discussions of real-world cases. Unlike retrospective rationales, these discussions capture physicians' reasoning before subsequent findings are revealed, providing a direct reference for evaluating how clinical reasoning evolves over time. Using a physician co-designed taxonomy and an audited data-extraction pipeline, we structure these discussions into time-aligned trajectories that link available evidence to expert interpretations, hypothesis updates, and proposed actions. The dataset includes 1,464 public cases with 84,044 atomic reasoning steps, plus 184 non-public cases reserved for evaluation. We formulate five complementary tasks to evaluate longitudinal clinical reasoning, covering progressive diagnosis and reasoning, action planning, hypothesis tracking, evidence--hypothesis relation prediction, and clinical statement typing. Evaluation of 11 general-purpose and medical LLMs reveals a substantial gap between diagnostic accuracy and the ability to capture expert reasoning. The leading model achieves 76.7% top-5 diagnostic accuracy but only 33.3% reasoning comprehensiveness. Supervised fine-tuning improves selected longitudinal reasoning capabilities and shows promising transfer beyond ClinTRACE, with diagnostic gains on two external benchmarks. 

---
# Recurva: Explicit Recursive Self-Improvement via Nested Loops 

**Authors**: Yilong Xu, Zilin Wang, Hangyu Ran, Shuangjie Fan, Zhuang Yu, Minrui Xu, Jiaqi Yuan, Haochen Tan, Zhong-Zhi Li, Chang Shu, Zihao Zhou, Xiao Liang, Shiyu Ni, Jingzhe Zhu, Shijie Zhang, Qingqing Sun, Yinhong Liu, Zhijiang Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.29132)  

**Abstract**: Recursive self-improvement (RSI) promises AI systems that strengthen not only their task performance, but also the mechanism that produces subsequent improvements. In practice, however, this recursive effect is rarely explicit: task gains alone cannot distinguish a better system from a better improver, gains are hard to attribute when system states, tasks, and budgets vary, and feedback consumed during optimization can mask poor generalization. We introduce Recurva, an infrastructure for designing, executing, debugging, and auditing RSI algorithms. At its core is an algorithm-independent nested-loops protocol: each layer encapsulates a self-contained self-improvement loop, while an outer layer optimizes the improvement mechanism beneath it and evaluates each candidate by executing that inner loop. Recurva realizes this protocol through modular loop layers that separate method-visible feedback (X) from sealed held-out evaluation (Y), paired with cross-layer nesting policies, hierarchical resource accounting, immutable snapshots, and persistent event logs. As a case study, we instantiate Harness$^2$, a two-layer harness-improvement algorithm, on Recurva: it raises the reproduction rate on CyberGym from 28.47% to 42.87%, yet yields no significant gain on Harvey LAB, where objective online feedback is absent and baseline headroom is scarce. A/B testing a held-out retention rule reveals that the filtering threshold falls within measurement noise and inner-loop updates overfit visible feedback without generalizing to held-out tasks, illustrating how Recurva turns RSI from an implicit aspiration into an explicit, diagnosable experiment. Recurva will be open-sourced to support systematic and transparent RSI research. 

---
# Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study 

**Authors**: Samuel Thio, David Tang, Gordon Forbes, James Roberts, Joseph Mayhew, Armaan Wallia, Titus Murphy, Justin Healy, Saif Latifi, Daniel Stahl, Thomas Searle, James T H Teo, Yali Du, Richard Dobson  

**Link**: [PDF](https://arxiv.org/pdf/2612.29127)  

**Abstract**: Objective: To evaluate the effect of an artificial intelligence (AI) assistant that retrieves national and local guidelines, compared with manual search of the same guidelines, on the speed, accuracy and safety of doctors' answers to clinical questions. Design: Randomised, counterbalanced crossover study using written clinical vignettes. Setting: Online, United Kingdom, August to November 2026. Participants: 156 practising doctors (60 general practitioners, 68 general practice trainees, 28 in other specialties). Interventions: Each doctor was assigned six vignettes: three with a large language model assistant that retrieved and cited the guidance, and three matched vignettes by manual search of the same guidance. Main outcome measures: Time to answer (primary); accuracy (scored 0 to 2, non-inferiority margin odds ratio 0.67), safety and confidence. Markers were masked to study arm. Results: Doctors gave 842 answers; a timer fault left time recorded for 453 (54%). Median time was 121 seconds with the assistant and 158 seconds with manual search (time ratio 0.74, 95% CI 0.63 to 0.88). Answers were fully correct in 243/420 (58%) v 196/422 (46%) (odds ratio 1.78, 1.30 to 2.44), meeting non-inferiority and superiority. Unsafe answers were less common with the assistant (3.3% v 7.6%; odds ratio for a safe answer 3.38, 1.50 to 7.64), and doctors were more confident (odds ratio 1.82, 1.27 to 2.60). In an exploratory analysis, the assistant's own advice was fully correct in 312/353 conversations (88%). Conclusion: In doctors answering written vignettes, an AI assistant that retrieved and cited national and local guidelines reduced time to answer, improved accuracy and safety, and increased confidence, compared with manual search. Time was missing for 46% of answers, so the estimate for time should be interpreted with caution. 

---
# On Confidence Estimation in Knowledge-Based Visual Question Answering 

**Authors**: Jan Strich, Christopher Davis, Rexhina Blloshmi, Momchil Hardalov, Bill Byrne, Gonzalo Iglesias  

**Link**: [PDF](https://arxiv.org/pdf/2612.29107)  

**Abstract**: Vision-language models (VLMs) are increasingly deployed in user-facing applications such as smart glasses, museum guides, and educational tools. While these systems retrieve from external knowledge bases in an attempt to ground their responses, they can still confidently generate incorrect information. This remains a key challenge for visual question answering (VQA) systems, as untruthful responses can spread misinformation and erode user trust. We introduce Dual, a lightweight MLP-based confidence estimator trained on a frozen VLM's hidden states and grounded in both the image and the retrieved text. During training the probe sees each input with the image blacked out and with the retrieved context removed or modified. Across three VLMs and three KB-VQA datasets, Dual is significantly better calibrated than state-of-the-art models, on both in-domain and out-of-domain, and has the lowest calibration error from oracle context to no context. In a simulated serve-or-deflect policy, Dual provides the best trade-off between answering and abstaining: setting a single fixed threshold enables a VLM to abstain from answering questions most likely to be wrong. 

---
# daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently 

**Authors**: Yikun Wang, Zhen Huang, Xuefeng Li, Chenglin Li, Shijie Xia, Pengfei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29038)  

**Abstract**: Deep research agents are increasingly important for solving complex, information-intensive tasks that require sustained search and evidence integration, and training on synthetic trajectories has enabled open-source agents to achieve performance competitive with proprietary systems. We ask: Can a small set of high-quality trajectories elicit strong deep research capabilities data efficiently through supervised fine-tuning alone? We introduce daVinci-Searcher, which combines scalable task synthesis with trajectory selection. Our Wikidata-based pipeline constructs challenging, verifiable multi-entity questions, using obfuscated entities and cross-entity constraints to control difficulty and encourage sustained search. We further identify looping reasoning in teacher trajectories, where excessively long assistant turns revisit the same hypotheses without progress. Supported by external judge evaluations, our loop-aware trajectory filtering uses maximum per-turn reasoning length as a proxy for looping and improves performance without requiring correct final answers. We find a practical sweet spot at 2,000 training trajectories across 4B and 35B students, with no consistent gains from further scaling. Our 35B agent achieves 66.4% on BrowseComp, 60.8% on BrowseComp-zh, and a 62.8% macro average across six research benchmarks, outperforming the same backbone fine-tuned on the substantially larger S1-DR and Red-Searcher datasets. 

---
# Usersonas: How Language Models Hold and Use Information About the User 

**Authors**: Anna B. Stephenson, Ondřej Havlíček, Ivar Frisch, Raymond Douglas, Jan Kulveit  

**Link**: [PDF](https://arxiv.org/pdf/2612.29034)  

**Abstract**: Post-trained language models are designed to play an assistant, but pre-trained models can play both assistant and user. After post-training, the assistant still infers who the user is, a character we call the usersona, and shapes its messages to them, so how the model takes in and uses information about the user determines how a user is treated. We trace this information from the user's words and the system prompt into the assistant's reply in open-weight models. We find that the model can describe a user one way and treat them another. For emotions, what the model is told about the user and what it infers from the user's writing lie along partly separate directions. When what the model is told conflicts with what it infers, its statements can follow one while its replies follow the other: told that a user is a child while the user writes like an adult, the model says the user is an adult when asked directly, yet often replies as if to a child. The model reads user information mostly from the user's words and the template tokens between turns. Replacing the activations at the user's words with those of a neutral conversation removes 45% to 73% of its reading of the user's warmth across models, replacing those at the template tokens removes 27% to 46%, and replacing those of the scripted assistant replies removes at most 14%. For sixteen emotions, the user's and the assistant's directions are separate but overlap when read at the same token (mean cosine 0.18 to 0.38 across models), and the emotions are arranged alike in the two roles (r = 0.59 to 0.89). Reading or steering one role's emotion can also pick up on or shift the other's emotion. Asking a model about its user is not a reliable guide to how it will treat them, and any change to how a model adapts must be checked on the behavior it is meant to change. 

---
# Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction 

**Authors**: Junjie Chen, Yanbin Hao, Pengyu Liu, Meng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29005)  

**Abstract**: In face-to-face conversation, unspoken meaning often surfaces through fleeting nonverbal shifts: brief visual or vocal departures from personal baselines in dyadic context. Prior paradigms treat behavior as fixed-label clip classification or generic video QA, missing dyadic interaction. We introduce Agentic Behavioral Perception, framing behavioral observation as active, context-grounded investigation over full dyadic streams. We build DyadKit, a multimodal extraction and query engine for dyadic video, and SubtleLens, a controlled testbed for harness evolution. Across cost-efficient frontier LLMs on held-out dialogues, our study reveals consistent patterns. Unguided agents agree far more with peers than with humans, missing most human shifts. Exposing all multimodal signals without guidance fails to lift attribution over video alone, while motion cues alone still keep most video timing recall. Under controlled evolution, an editor co-evolves concise guidelines and Python tools lifting both discovery and attribution. Frozen harnesses evolved on a single base model transfer zero-shot across held-out families, lifting third-person shifts and hidden private self-reports alike. Evolved workflows unify detector use and visual batching, while broad shift discovery and tight-budget salience ranking remain unresolved open challenges. 

---
# Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B 

**Authors**: İslim Öcalan, Ferhat Uçar, Sercan Karakaş  

**Link**: [PDF](https://arxiv.org/pdf/2612.28947)  

**Abstract**: Bilge-9B-Base is an open-weight Turkish base model that T"this http URL this http URL released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is ahead on all six Turkish benchmarks of reading comprehension, commonsense, and curriculum knowledge, by up to 17.6 points. Quantization to 4 bits reduces the memory of Bilge-9B from 16.9 to 4.8 GB and costs it up to 9.7 points of accuracy, whereas Gemma-2-9b loses at most 2.1 points. The weights of Bilge-9B are uncorrelated with those of Qwen3-8B, which is consistent with training from scratch. 

---
# Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness 

**Authors**: Jimmy Z. Di, Seongheon Park, Gavin Brown, Sharon Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28946)  

**Abstract**: Diffusion large language models (DLMs) have recently emerged as a promising alternative to autoregressive LLMs, yet hallucination in DLMs remains underexplored, with limited understanding of how factual errors emerge during the remasking process. Existing DLM-specific detectors exploit denoising trajectories through supervised models over selected sub-traces or structured token interactions, introducing additional training and trajectory modeling. In this work, we first identify an early factual commitment phenomenon in LLaDA, where factual responses tend to reveal answer-defining information earlier than hallucinated responses. This suggests that factuality-related evidence is concentrated in particular commitment events rather than distributed uniformly across the denoising trajectory. To capture this structure, we decompose each intermediate state into masked and generated regions and track predictive uncertainty over the unresolved content. Based on this view, we introduce Late Mask Entropy (LME), which summarizes masked-region uncertainty near the end of generation, and Token Informativeness (TI), which adaptively identifies sparse commitment events that most strongly reshape uncertainty over the remaining masked tokens. Across three DLMs, four QA benchmarks, and multiple decoding settings, our approach provides competitive hallucination detection using a single generation, without training an auxiliary detector or modeling the full denoising trajectory. 

---
# Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core 

**Authors**: Antal van den Bosch  

**Link**: [PDF](https://arxiv.org/pdf/2612.28930)  

**Abstract**: We ask how accurate a next-token predictor can be when it may spend at most one millisecond per token on a single CPU core. Our answer is a hybrid of two memories and a very small neural network. The first memory is a decision tree over the four preceding tokens. The second is a nearest-neighbour search over 83.7 million hidden states of a frozen 14-million-parameter transformer, each stored with the token that followed it. The transformer's output layer is applied only to the few dozen candidate tokens that the memories propose. Timed end to end on one core, the hybrid predicts the next token with an accuracy of 0.333 at 0.76 ms and 48 mJ per token. The same transformer run as a plain language model reaches 0.251 at 1.19 ms and 74 mJ; a model five times its size reaches 0.295 at 7.8 ms. Restricting that transformer's output layer with a trained screening model is faster still, 0.42 ms, but cannot be more accurate than the plain model (0.247). Dropping the millisecond bar, hybrids around larger encoders reach 0.351 at 1.6 ms and 0.366 at 4.5 ms, each more accurate, faster and cheaper in energy than its own encoder. Accuracy grows steadily with the amount of text in the memories while time per token stays flat. The gain does not carry over to benchmarks of grammatical knowledge or text inference, where the hybrid follows its encoder; we report these limits alongside the gains. 

---
# EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing 

**Authors**: Matvey Kairov, Ivan Rodkin, Mikhail Burtsev, Yuri Kuratov  

**Link**: [PDF](https://arxiv.org/pdf/2612.28909)  

**Abstract**: Compressing context into a compact memory state lets a language model answer future queries without retaining or reprocessing the original context. GradMem constructs such memories by test-time optimization of a fixed context-reconstruction objective chosen a priori. We introduce EnergyGradMem, which instead learns a query-independent energy function from downstream supervision. Given a new context, it minimizes this energy by updating only the memory state, with model parameters fixed; subsequent predictions use only the memory state and query. On multi-query associative recall, learned-energy writing matches reconstruction's near-perfect token accuracy for up to 32 key--value pairs, but fixed-step training yields less reliable recall at 64 pairs. We analyze energy and downstream-loss landscapes over memory states to examine when energy descent improves retrieval. Sampling WRITE steps and learning rates during training produces smoother energy landscapes and stronger alignment between the energy and downstream-loss gradients. At 64 pairs, sampling improves retrieval over the standard fixed-step recipe, with further gains from additional energy minimization steps at test time. 

---
# Chao Phraya ASR: Open Thai and Isan Speech Recognition from Public Data 

**Authors**: Phurinat Polasa, Thanapon Thanadunpremdet, Pattarapol Vanitchayakitpaiboon, Phatthanasak Kraiduang, Kritpawit Soongswang, Narabodee Rodjananant, Saksorn Ruangtanusak  

**Link**: [PDF](https://arxiv.org/pdf/2612.28904)  

**Abstract**: We describe Chao Phraya ASR, a 618M-parameter speech recogniser for Thai. It is obtained by fine-tuning Pathumma ASR RNNT 0.6B, an open Thai transducer, on 15,074 hours of public speech, most of which comes without a human transcript. Web and machine labels are kept when they agree with a teacher model or replaced when two teachers agree, and the spelling of a few frequent colloquial words is unified. The released weights interpolate between the starting and the fine-tuned model, with the interpolation weight chosen on development data. With greedy decoding the model reaches a weighted character error rate (CER) of 12.80% on six public Thai test sets, against 14.55% for the starting model and 13.47% for VISAI OpenSpeech with beam search under the same scoring. Most of the improvement is on meeting speech and Isan dialect. On Isan, whose test speakers also appear in the training split we use, the CER falls from 7.44% to 4.83%; our Isan training labels use standard Thai spelling, and scored against that spelling the CER would be 2.33%. Human-labelled recordings alone (2,354 hours, 885 of them Thai) already bring the weighted CER down to 13.03%; the machine-labelled ones help mainly on online video, and unifying the spelling has no measurable effect on the weighted CER. A second run of the full recipe gives 12.82%. Fine-tuning took 16 GPU-hours on H200 GPUs, whereas an earlier model that we trained from a multilingual checkpoint without Thai used about 130 GPU-hours and reached 13.93%. The Thai ASR Leaderboard has since evaluated the model, including its private lecture set, and ranks it 11th of 62 systems and third among the open ones. Far-field meetings remain difficult at 44.11% CER. A 110M-parameter version for CPUs reaches 14.77%. We also document our search for test-set overlap and the test results that were known to us during development. 

---
# Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair 

**Authors**: Lingshuai Lin, Xinye Li, Yuhui Yao, Hongcheng Guo, Na Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.28808)  

**Abstract**: Test-time compute scaling improves large language model performance by allocating more computation during inference. For diffusion large language models (dLLMs), sequential repair offers a natural instantiation: it iteratively remasks low-confidence tokens and regenerates them while retaining the surrounding completion. However, additional repair rounds often yield limited performance gains. While recent work has studied inference dynamics within individual trajectories, our focus is inter-trajectory dependence: whether successive repair candidates explore distinct answer states. We introduce a diagnostic framework that combines answer-level metrics, hyperparameter sweeps, and remasking interventions to characterize this dependence. We assess pairwise answer agreement, unique-answer counts, oracle pass@$k$, and correction/regression rates across four dLLMs and three verifiable tasks. We find that sequential local repair produces highly correlated candidates with substantially lower answer coverage than independent sampling. The gap persists when repair uses the independent sampler's blockwise kernel and denoising budget, and is not detected when states are pooled across independently initialized chains, which locates it in the dependence between successive states of one chain; our conclusions concern such post-completion repair chains used as candidate pools, not remasking during decoding. The evaluated local-remasking variants do not reliably close this gap. These findings suggest prioritizing trajectory-level diversification when allocating test-time compute for answer coverage, with local repair used for refinement. Our study adds an inter-trajectory perspective to the analysis of dLLM inference dynamics and provides practical guidance for allocating inference compute. 

---
# Fact-Checking in Türkiye: A Large-Scale Computational Analysis of Institutional Practices and Content 

**Authors**: Enes Altuncu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28775)  

**Abstract**: Fact-checking is an increasingly prominent public-interest practice, yet systematic evidence on the content and practices of fact-checkers remains limited. This study examines the Turkish fact-checking ecosystem by comparing signatories of the International Fact-Checking Network (IFCN), non-signatories, and the state-run Centre for Countering Disinformation (DMM), with English-language IFCN and/or EFCSN members as a reference group, using 136,688 claim-level records (18,576 of them Turkish). Combining metadata analysis with full-text natural language processing, including manually validated multilingual claim matching and cross-lingual topic modelling, it examines publication patterns, verdicts, claim overlap, topics, actors, language, tone, and verification depth, and whether group differences persist after accounting for topic and year. The two Turkish independent groups share broadly similar agendas but differ in their verdict practices: non-signatories classify 98% of substantively labelled claims as false, whereas among IFCN signatories misleading verdicts account for 39% of ratings, largely driven by Teyit. Organisations generally agree on whether to reject matched claims, but this largely reflects the prevalence of rejected claims, and they differ more often in the verdict category. The DMM stands apart through brief refutations, uniformly false verdicts, and a narrower, less diverse topical agenda. Claim overlap is limited, while the Turkish independent groups respond rapidly to major domestic events such as the Kahramanmaras earthquakes and the 2023 general elections. Most contrasts remain similar after adjustment for topic and year, although differences in readability and tone are not consistent within groups. Given the small number of organisations per Turkish group, the findings are descriptive and do not establish causal effects of IFCN membership or institutional type. 

---
# Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks 

**Authors**: Aradhye Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.28729)  

**Abstract**: Spoken conversation is not a sequence of turns. People start before the other has finished, stop when they are interrupted, say "mm-hmm" without taking the floor, and wait through a pause when a sentence is unfinished. We present Duplex-Qwen3-4B, a full-duplex language model built from Qwen3-4B-Instruct-2507 that runs on an 80 ms clock. In every frame it reads one token from the other side, whose words arrive as they are heard, and writes one of its own, either a word piece or silence. A factored output head separates when to speak from what to say. The model is trained on 4,237 synthetic conversations (65.8 h) written from a registry of 397 turn-taking cases, spoken with TTS and force-aligned so that every word has a time, plus 1,000 synthetic collisions; no action in the data depends on words the speaker could not yet have heard. Every conversation is trained from both sides, so one checkpoint plays the assistant or the user, and two copies can talk to each other in self-play. Told to speak first, the model starts within 1 s in 99-100% of held-out openings; told to wait, it never does. In self-play it settles simultaneous starts with spoken backoffs and follows spoken timing rules. Because its input and output are token streams on a speech-rate clock, it is designed as the backbone of an open-source full-duplex speech-to-speech model. We release the weights and both datasets. 

---
# Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution 

**Authors**: Nuo Chen, Qian Wang, Bingsheng He, Ramayya Krishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.28704)  

**Abstract**: Natural-language hypothesis discovery can reveal interpretable patterns in text, but the statistical objectives used to select them may not align with the population claims researchers seek to investigate. We introduce estimand-aligned natural-language hypothesis discovery, a framework in which a declared research design guides candidate evaluation and selection. Document-level measurements make predicates testable, and effect estimates with uncertainty quantify their support under the specified design. We develop a testbed for natural-language discovery concerning the machine-learning community, drawing on a decade's worth of public submissions and peer reviews from a broad-scope venue, including accepted and rejected papers. We use this testbed to investigate what the machine-learning community recognizes as a contribution. Across the transition to the LLM era, our temporal analysis suggests that enabling further research is gaining prominence as a claimed contribution through reusable datasets. While papers place less emphasis on theoretical contributions, reviews express fewer novelty objections and more requests for specific empirical support. Further decision analysis suggests that judgments about contribution clarity and evidential support improve acceptance prediction beyond rating and year. Accounting for rating-dependent associations reveals additional predictive value of novelty criticism. Together, these applications show how explicit statistical objectives influence what can be learned about scientific contributions and their evaluation. 

---
# Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test 

**Authors**: Thi Phuong Anh Dang, Kangning Du, Ted Ruffman, Ming Zhao, Jie Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28693)  

**Abstract**: Large language models (LLMs) have scored at or above adult norms on the Reading the Mind in the Eyes Test (RMET), but a score cannot show whether a model answers each face consistently. In this psychological experiment, 21 LLMs answered the 36 RMET items five times each, in separate requests at default settings. Accuracy was near a published adult mean (26.7 for LLMs vs 26.2 for humans, of 36) and stable across runs, yet models changed answers on 1.4% to 33.3% of items, even at similar accuracy. Many errors were systematic: models that both erred chose the same wrong word 58% of the time (43% expected from people's foil choices), more often within than between developers. Eleven items would fail human item-selection criteria, including four of five that fail repeatedly in people. Near-human scores can mask inconsistent answers, which matters for claims of human-like mental-state reading in LLMs. 

---
# Agentic Data Integration: Towards Understanding Agent-generated Code 

**Authors**: Ralph Peeters, Aaron Steiner, Christian Bizer  

**Link**: [PDF](https://arxiv.org/pdf/2612.28639)  

**Abstract**: Coding agents such as Claude Code can implement end-to-end data integration pipelines and optimize them for specific data use cases. Our experiments with MaDI-Bench showed that agent-generated pipelines often outperform pipelines designed by human data engineers. But the performance of agent-generated pipelines comes at the cost of explainability: For a single use case in our experiments, an agent produced around 900 lines of code across dozens of files, often implementing use-case-specific variants of established data integration techniques. The coding style and the sheer volume of code make it difficult for human data engineers to understand which data integration techniques the agent implemented and which techniques it tried and discarded in the process of implementing a pipeline. To support data engineers in understanding agent-generated pipelines, this paper presents MaDI-Lens, a method that decomposes agent-generated code into functional units and annotates each unit with the data integration technique it implements. MaDI-Lens uses an annotation schema comprising 125 data integration techniques across six integration tasks: schema matching, value normalization, blocking, entity matching, correspondence clustering, and data fusion. The method uses two LLMs to annotate the code independently of each other. Their annotations are aligned via the lines of code that they cite, and a third LLM is consulted wherever the models segment the code differently or disagree on a technique. We show that across 42 agent runs, the two LLMs assign the same technique to 93% of the functional units that both identify. In a manual check of 30 sampled functional units, two human experts each confirm the assigned technique for 25 of them and reject it for at most two. As an application example, we use MaDI-Lens to annotate the pipelines that Claude Code ... 

---
# How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory 

**Authors**: Kirill Dubovikov, Martin Takáč, Salem Lahlou  

**Link**: [PDF](https://arxiv.org/pdf/2612.28608)  

**Abstract**: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).
In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls below 0.5 after two softmax layers and to 0.05-0.15 with eight. In the two series probed in detail, the answer stays linearly decodable from the summed linear-attention outputs, but its effect on the margin and logits shrinks roughly tenfold: the signal is weakened relative to the residual stream, not erased.
In 4B-35B open-weight hybrids, the interventions show a consistent split: attention supports exact copying (facts and formatting), while the recurrent components steer global behavior such as language and style. Common ablations can mislead: zeroing both recurrent buffers degrades behaviors that patches from real contexts preserve, and norm-matched random noise is a sensitivity diagnostic, not a neutral baseline. In 8K-30K-token contexts, rebuilding the recurrent state from only the final 5% of the prompt makes some models lose the instructed output language. 

---
# The Dimensional Cost of Context in Language Models 

**Authors**: Alexandre Quemy  

**Link**: [PDF](https://arxiv.org/pdf/2612.28600)  

**Abstract**: Low-dimensional structure in language-model alone does not determine how much of a language model's width is needed to preserve its predictions. Nor does failure of a narrow reconstruction establish that more directions are needed. We measure the smallest rank of a shared linear map that preserves next-token distributions within a fixed KL tolerance, which we call the context requirement dimension. Across 21 models from nine families, our fitted maps need 58-80% of the final-state width to preserve predictions across prefixes, even though sensitivity at each prefix concentrates in only a few directions. These sensitive directions change from one prefix to another while intermediate layers generally require less width. Smaller subspaces can nevertheless contain accurate reconstructions that shared maps fail to recover. We also use a low-rank prediction to identify likely next tokens, then refine their probabilities using the original state. A rough prediction can guide an adaptive readout that preserves predictions more accurately than a fixed readout using the same number of scalar projections. This correction also reduces the shift towards frequent tokens during generation. These results support improving how directions are selected and used before increasing the rank of a shared map. 

---
# Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding 

**Authors**: Martin Docekal, Martin Fajcik, Pavel Smrz  

**Link**: [PDF](https://arxiv.org/pdf/2612.28536)  

**Abstract**: Large language models (LLMs) often fail to copy text from their input verbatim, which matters for extractive tasks and for grounding generated text in source documents. Constrained decoding can guarantee verbatim copies by restricting the output to substrings of the input, but a copied text can be tokenized differently than in the input, so constraints built on the input's own token sequence block valid outputs. We study how much this token misalignment matters. We compile a byte-level suffix automaton of the input into token transitions in linear time and space, allowing every tokenization of every substring. The automaton is compiled offline and reused across decoding steps, requiring recompilation only when the source text changes. We extend it to free-form generation in which only the spans marked by the model are constrained. Across six models from 0.5B to 70B parameters and six tasks, including OARelatedWork-anchors, a new benchmark of copying the text around an anchor, we find that the effect of misalignment depends on the task. Ignoring it lowers exact match on SQuAD from 47.4 to 15.2, whereas handling it reaches 48.6. On LegalBench, it has little effect. On copying text around an anchor, ignoring it is worse than unconstrained decoding, while handling it improves the hit rate by up to 8 points (up to 3.4 when the output must also contain context beyond the anchor). On grounded generation, marking and constraining copied text improves FactsGrounding by 12.2 points, but marking alone yields the whole gain. Constraining guarantees verbatim copies at a small cost. 

---
# A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering 

**Authors**: Ella Zarandi, Rishant Sharma, Alireza Orouji, Bahadorreza Ofoghi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28533)  

**Abstract**: Recent advances in large language models (LLMs) have generated significant interest in their application to medical question answering (QA), particularly for open-ended, patient-facing scenarios. However, existing evaluation approaches for medical QA often rely on narrow benchmark datasets and limited automatic metrics that fail to assess critical aspects of model responses, including reasoning quality, factual correctness, and uncertainty. This paper presents a comprehensive benchmarking and evaluation framework for assessing LLM performance in open-ended medication-related QA. To support this evaluation, we introduce MedicineQuAD, a benchmark dataset comprising 17,592 open-ended QA pairs derived from official medication information published by the Therapeutic Goods Administration (TGA). The dataset covers 1,466 unique medications and includes six standardized patient-oriented questions with both short and long expert reference answers. Using this benchmark, we evaluate 16 widely used LLMs spanning both decoder-only and encoder-decoder architectures under a standardized zero-shot prompting setting. Model outputs are assessed using 14 complementary lexical and semantic evaluation metrics designed to capture multiple dimensions of answer quality. Experimental results show that although modern LLMs can generate fluent responses, many models still exhibit limitations in domain specificity, factual consistency, and safety-critical reasoning. These findings highlight the importance of rigorous benchmarking frameworks and domain-grounded evaluation methodologies for the safe deployment of LLM-based systems in healthcare information applications. 

---
# QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation 

**Authors**: Mónica Sánchez-Bellido, Juan Pablo Consuegra-Ayala, Rafael Muñoz, Elena Lloret  

**Link**: [PDF](https://arxiv.org/pdf/2612.28510)  

**Abstract**: Retrieval-Augmented Generation has rapidly emerged as a cornerstone for grounding Large Language Models (LLMs) in domain-specific knowledge. In this context, query-focused retrieval over related documents requires selecting content that is both relevant to a user query and minimally redundant, so that a bounded context window is not spent on near-duplicates. This paper investigates whether quantum and quantum-inspired reranking mechanisms can improve this relevance--redundancy trade-off, and at what computational cost. We frame our approach within a query-focused, multi-document summarisation task and propose a retrieve-then-rerank pipeline that retrieves candidate passages and reranks them using four alternatives: 1) a BGE-based baseline without explicit redundancy control; 2) Classical MMR; 3) QMMR-pure, which estimates similarities with a SWAP test; and 4) QMMR-inspired, which represents the selected set as a density matrix. The selected passages are then used either directly, as an extractive summary, or as context for an LLM to generate an abstractive summary. Experiments across six summarisation datasets covering biomedical, news, scientific, and opinion domains show that all redundancy-aware strategies reduce semantic redundancy with respect to the relevance-only baseline, by up to 35.9% in the extractive setting and up to 46.5% in the abstractive one, at the cost of a moderate drop in BERTScore. QMMR-pure yields the lowest redundancy and the best quality--redundancy balance on the news datasets in the extractive setting, whereas Classical MMR loses the least quality in most settings and offers the best balance in most abstractive ones. Redundancy-aware reranking is most beneficial in extractive settings, while LLM generation naturally mitigates redundancy in short abstractive summaries. 

---
# One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection 

**Authors**: Víctor Ramos-Osuna, Raúl Lara-Cabrera, Alberto Díaz-Álvarez  

**Link**: [PDF](https://arxiv.org/pdf/2612.28504)  

**Abstract**: Detectors of suicide risk in social-media posts must justify their output with evidence that reflects what the model uses. Most explanation methods return a single fixed-size explanation and are rarely compared at equal cost with search-based alternatives. We formulate evidence extraction for an ordinal four-level risk detector as tri-objective search over elementary discourse units (EDUs), minimizing insufficiency, incomprehensiveness and size, and solve it with multi-objective evolutionary algorithms. Units are removed through the attention mask, and counterfactual training limits out-of-distribution effects. Because posts are short (median eight EDUs), the exact Pareto front serves as ground truth for 83% of them. On 150 held-out Reddit posts, the non-dominated sorting genetic algorithm II (NSGA-II) and the sparse multi-objective evolutionary algorithm SparseEA obtained the highest hypervolume. Where enumeration fits the budget, NSGA-II recovered the exact front. Beyond it, NSGA-II outperformed local interpretable model-agnostic explanations (LIME) and parallel local search (PLS) by 0.03-0.07, a gap that PLS closed only on the longest posts with eight times the budget. With counterfactual training, 65% of the posts with an exact front admitted at least two near-disjoint minimal sufficient explanations (47% without), and explanations closer to expert annotations remained sufficient but less comprehensive. On 100 long reviews from the Movies task of the ERASER (Evaluating Rationales And Simple English Reasoning) benchmark, SparseEA outperformed both NSGA-II and LIME. Pareto fronts over discourse units thus offer faithful, inspectable evidence for suicide-risk detectors, although their clinical value remains untested. 

---
# On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score 

**Authors**: Quang Nguyen, Cong Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.28503)  

**Abstract**: Sparse attention prefilling methods report accuracy close to full attention on long-context benchmarks, which always place the question at the end of the prompt. We show that leading methods rely on this layout through rules that favor the last queries, some of them present only in the released code. On a benchmark that holds the data and the question fixed and appends up to 4k tokens after the question, methods that estimate their selection from the last queries lose a large part of their accuracy as soon as text follows the question. Interventions show that selection errors matter only on the rows carrying the question or its evidence, and only in the first half of the network. From this we derive PLACE, a top-k selector without positional prior. Once text follows the question, it keeps 94% and 102% of dense accuracy on two 1M-context models, against at most 68% and 92% for the baselines at the same density, and remains the most accurate at equal time-to-first-token. 

---
# WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation 

**Authors**: Dailiang Wen, Zhaocheng Lin, Yijun Liang, Zhaokai Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28382)  

**Abstract**: We present WorldSeek-Embedding-Mini (MINI), a 0.44B-parameter text-image embedding model whose weights occupy 196.2 MB on disk. MINI is trained with grid-native distillation, which treats the low-bit deployment format as the training space rather than a post-hoc compression target: the student is optimized directly in its 3/4-bit storage format, learns the in-batch similarity rankings of much larger embedding teachers rather than their embeddings, and its training stages are combined by averaging their full-precision master weights without further training. Keeping the EmbeddingGemma 2 architecture unchanged with 99.7% of its parameters stored as 3- or 4-bit codes, MINI reaches, on the 36 image tasks of MMEB-V2, 60.8 mean Hit@1, +3.5 points above the published score of its bf16 source (57.3) at 22% of its storage, and the highest score among the open models below 2 GB that we compare. The gain comes from in-distribution tasks (+7.1), whose MMEB training splits we distill, while out-of-distribution tasks are on par (-1.0); at the stage that brings most of the gain, training on the same data without the teachers scores 6.8 points lower. On MMTEB (131 multilingual text tasks), MINI scores 57.8 Mean(Task), 2.7 points below its source evaluated with the same official recipe, while matching it on retrieval; the gap is already present after the stage that distills on MMEB-train, and the later stages narrow it by only about half a point (Sec. 9.1). The model is served by vLLM directly from its packed weights, and the same codes run on CPUs through ONNX Runtime; on the NPU of two recent Snapdragon phones we validate short English text queries (about 0.1 s each), while the NPU vision graph does not yet keep MINI's accuracy. Scores of our own runs are also reported on decontaminated test items, and the model is released under the Apache 2.0 license. 

---
# AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression 

**Authors**: Zihan Yang, Feng Lin, Yifan Yang, Yue-Jiao Gong, Yishan Yao, Pengyu Li, Xiaotian Yu, Aijun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28368)  

**Abstract**: Mixture-of-Experts (MoE) language models require substantial memory to store all expert weights. Recent methods reduce this footprint using truncated singular value decomposition (SVD) to approximate expert weights as products of smaller matrices, uniformly applying whitening to reduce reconstruction error on calibration activations. However, the benefits of whitening vary across expert projections, and lower local reconstruction error does not necessarily translate into better model performance. We introduce ADAWHITEN, a training free plug-in that adaptively selects between unwhitened and whitened factors for existing low rank MoE compression methods, preserving their parameter budgets, factor-sharing structures, and inference structures. It estimates changes in teacher-to-student KL using locally recomputed expert outputs, cached KL gradients, and a Fisher approximation. The resulting scores guide candidate screening and joint selection within each layer without repeated full-model evaluations. Extensive experiments on diverse MoE models demonstrate that ADAWHITEN comprehensively improves state-of-the-art low-rank compression methods in both perplexity and zero-shot accuracy, particularly at high compression ratios, while incurring low additional cost. 

---
# An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models 

**Authors**: Oguzhan Katar, Emre Yilmaz, Mustafa Ulas, Ozal Yildirim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28365)  

**Abstract**: Bilge is a family of open-weight Turkish-first models released in December 2026 by BİLGEM, the informatics and information security research centre of the Scientific and Technological Research Council of Türkiye. We evaluate its three downloadable models, a 9-billion-parameter base model, a 27-billion-parameter translation model and a 1.3-billion-parameter embedding model, against open peers under one protocol. The base model is compared with six peers on 13 Turkish and 7 English benchmarks (72,901 questions per model) with identical prompts, 32-bit scoring and paired tests corrected for multiple comparisons. Bilge-9B-base has the highest accuracy on Turkish grammatical minimal pairs by total sentence probability (95.4%), ranks first or second on four commonsense and completion sets, two of them prepared by its publisher, and needs 1.41 tokens per Turkish word against 2.15 to 2.54 for its peers. It ranks fourth of seven on the Turkish average (65.0%; 95% rank interval 3 to 5) and seventh on the English average (60.2%). On four matched tasks it scores on average 0.9 points lower in Turkish than in English (fourth and seventh of seven), whereas its peers score 9 to 16 points lower. The order of the models on its model card is reproduced with length-normalized scoring of the full answers, but not when one set is presented with option letters, and few-shot mathematics in Turkish requires switching off the shipped repetition penalty. The training split of one publisher set is more familiar to the model than the test split. The translation model renders 44.1% of entity names correctly on a publisher set, against 32.9 to 36.4% for its peers, and the embedding model is in a leading group of four among seven on 15 Turkish tasks. We suggest steps for the next versions and derive lessons for evaluating language-specific models. Prompts, results and scripts accompany the paper. 

---
# MARSAD: A Multilingual NLP Workbench for Traceable and Reproducible Research 

**Authors**: Wajdi Zaghouani, Md. Rafiul Biswas, Abir Sidilemine, Mabrouka Bessghaier  

**Link**: [PDF](https://arxiv.org/pdf/2612.28355)  

**Abstract**: A typical text classification study moves through several tools: a corpus is chosen and described in one, labelled in a second, modelled in a third and written up in a fourth. Each hand-over is a chance for a silent error, such as a prediction file joined to the wrong labels, a table that predates a label correction, or Arabic text that was normalised on the way. MARSAD is a multilingual web workbench, with particular depth for Arabic, that keeps these steps in one system: corpus discovery, 170 browser-side analyses, collaborative annotation and classifier benchmarking. This paper describes the system and its traceability layer: run records with hashes, a history of every label revision with replay of any past state, and a standalone verifier that recomputes a results table from labels and predictions. We evaluate correctness against independent reference implementations and hand-checked fixtures, plant 14 known faults in an experiment, run the same checks on real test sets in Arabic, English, French and code-mixed Hindi (560 faults on the models' own predictions), and report a user study with 12 outside participants (mean System Usability Scale score 81.2). MARSAD's checks caught all 14 with no false alarm on four valid controls; a conventional pandas and scikit-learn notebook with standard join checks let 6 of the 10 faults that applied to it pass without warning; a hardened notebook caught all 14, at the cost of 28 extra lines of checks that MARSAD performs and records by default. We report what is not yet built and what was not measured. A demo is at this https URL the verifier, the fault experiment and both notebooks are at this https URL. 

---
# From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts 

**Authors**: Ziliang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28351)  

**Abstract**: The amount of information conveyed by a character or word can vary across languages even when the content is the same. Language and tokenization jointly determine how many tokens are needed to encode that content. Models trained with the same budget may therefore see different amounts of content across languages. Motivated by differences in linguistic information density, we study how language and tokenization affect the pretraining efficiency and downstream performance of large language models. We pair approximately 6.06 million Chinese documents with their English translations and pretrain separate Chinese and English models from scratch using the same architecture and hardware. With a separate 72k byte pair encoding (BPE) vocabulary for each language, the two models take nearly the same time per step. The Chinese model requires 22.9% fewer steps and 23.0% less training time. Drawing on linguistic research, we also build a 72k Chinese vocabulary and use dynamic programming to segment each document into the fewest possible tokens. With vocabulary size and parameter count held constant, this Chinese model takes 22.1% less time to pretrain than the English BPE model. Its overall accuracy across eight downstream tasks is 1.58 percentage points higher. These results suggest that language and tokenizer choices can reduce pretraining costs by making text representations more compact. 

---
# Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share 

**Authors**: Maria K. Tzevelekou, Alexandros Barmperis, George K. Matsopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.28320)  

**Abstract**: Language models can predict neural activity recorded during reading, and this is frequently interpreted as evidence that models and human brains process language in similar ways. However, prediction alone does not explain what is being shared. We therefore ask which model features are responsible for this predictive alignment, testing the question at the word level where semantic effects can be distinguished from sentence-level topic. We evaluate Pythia and Gemma-3 against word-level EEG recorded during natural reading (ZuCo 2.0), and use sparse autoencoders (SAEs) to decompose the observed alignment while applying confound controls, permutation tests, held-out validation, and a language-free baseline. Three main findings emerge. First, a position-and-word-rate baseline (PWR), containing no linguistic information, predicts EEG at least as well as every model we evaluate. Second, the band with the strongest raw score, beta2 (r = 0.19), loses 76% of its score after confound control, indicating that the apparent effect primarily reflects word position rather than linguistic processing. Third, the features that remain after all controls are structural: they correspond to sentence boundaries and grammatical function words, which are not explained by tokenization, and carry part of the score, since ablating them lowers it while ablating random features does not. Within Gemma-3, this structural component increases with model scale before reaching a plateau, but it never becomes semantic and never outperforms PWR. Thus, word-level EEG-LLM alignment is genuine and interpretable, but its content is structural rather than semantic, and it does not surpass a language-free baseline even for modern models. 

---
# Graph Evidence Is Not Text Evidence: Serialization Faithfulness as Structural Invariance in Graph-Grounded Language Models 

**Authors**: Lifan Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28303)  

**Abstract**: Graph-grounded language models are usually evaluated by answer accuracy, yet a serialized prompt is a string representation of a graph rather than the graph itself. We argue that faithful graph-grounded reasoning requires the composed predictor $F_\theta \circ z$ to be well-defined on graph-query equivalence classes: structurally equivalent graph-query pairs should induce the same prediction regardless of textual realization. We formalize this as a structural invariance property, decompose unfaithfulness into syntactic instability, semantic interference, and distractor susceptibility, and introduce corresponding diagnostics. On controlled graph reasoning tasks, DeepSeek-V4-Flash achieves 98.9% accuracy and near-perfect syntactic stability ($\mathrm{FS} = .975$), yet its isomorphism consistency drops from $.969$ to $.701$ under semantic-name relabeling ($\Delta_{\mathrm{sem}} = .268$); only 72.9% of originally correct answers survive this transformation. Across four model families, we observe targeted semantic interference in high-accuracy models, broad unfaithfulness in weaker models, and near-perfect invariance as a capability ceiling. A graph-grounded LLM can be accurate without being structurally faithful: its predictions may fail to remain invariant under graph-equivalent textual relabelings. 

---
# DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER 

**Authors**: Guilherme C. Oliveira, Dominic Dwyer, Stephanie Fong, Leandro A. Passos, Dan Mo, Benjamin Dixon, Phillip Wolff, Scott W. Woods, Martha Shenton, Barnaby Nelson, Zongyuan Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.28286)  

**Abstract**: Clinical risk interviews depend on who said what and on meaning-critical cues such as negation, modality/uncertainty, and time. We present DIALOG-DeID, a configurable pipeline for long-form clinical dialogue that integrates ASR, diarization, automatic role mapping (clinician vs. interviewee), and transcript de-identification within a unified segment representation. We propose an evaluation recipe beyond WER by combining (i) speaker-attributed WER (sWER) to capture misattribution, and (ii) Qualifier/Temporal Preservation (QTP-F1), an auditable lexical cue metric targeting negation, modality/uncertainty, and temporal anchors. On PSYCHS-Bench, the best aggregate WER was 13.3$\pm$1.4 while role-attributed sWER remained 33.1$\pm$6.7; semantic audit found cue drops in 20-24% of snippets and hard negation flips in 2-4%, motivating meaning-aware evaluation for privacy-constrained clinical ASR. Code: this https URL. 

---
# A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth 

**Authors**: Runyang You, Zhiyuan Liu, Juntao Cheng, Tiezheng Yu, Yongqi Li, Wenjie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28238)  

**Abstract**: Multi-teacher on-policy distillation (MOPD) consolidates reinforcement learning (RL) specialists into a single student, yet mainstream methods supervise only the final output, overlooking how predictions take shape across depth. We find that RL specialists diverge most from their shared base model at intermediate layers, where large teacher-student gaps persist under output-only distillation. We propose Depth-MOPD to realize a fusion of minds across depth: along student trajectories, it fuses specialists' intermediate predictions weighted by alignment with the student's needs and uses the resulting losses to dynamically select high-loss layers online. Across two model families and three scales in mathematics, coding, and instruction following, Depth-MOPD closes roughly 90% of the base-to-specialist gap, outperforms all output-only baselines (8.2-14.5 percentage points higher overall recovery than domain-routed MOPD), and surpasses the coding specialist on average at every scale. Dynamic layer selection further outperforms full-depth supervision with 39.7% less training compute. Analysis shows that intermediate layers sustain broader specialist fusion than final outputs, shifting from balanced early mixtures to domain-specific deeper ones. 

---
# Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following 

**Authors**: Zhiyuan Yu, Jianhai Zhang, Yuchuan Wu, Chengsheng Zhang, Bingxue Qiu, Yongbin Li, Wenzhong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28233)  

**Abstract**: Reinforcement learning with verifiable rewards has become the dominant post-training paradigm for instruction following. Current pipelines compress all constraint verdicts into a scalar, and broadcast the advantage uniformly across every token, while such coarse-grained credit assignment fails to localize responsible tokens for each constraint. In this paper, we investigate whether the policy's own generation distribution can be utilized for finer-grained credit. Through a pilot experiment, we find that for constraints within the model's capability, removing a constraint from the prompt causes the probabilities of exactly the tokens that implement it to drop sharply. However, for constraints beyond capability, no sampled response could satisfy them and the same contrast becomes unreliable. Based on this dichotomy, we propose LoCo, which performs constraint-level credit assignment: for constraints within the model's capability, we localize the responsible tokens by the leave-one-out contrast of each token; for constraints beyond it, we additionally provide the policy with the verbalized failure reason, so that the probability difference could localize the offending tokens. Moreover, when no sampled response satisfies all constraints, demonstration-conditioned self-distillation provides the policy with a golden response minimally edited from its best attempt to expand the model's capability boundary. Comprehensive experiments across eight instruction-following tasks confirm the effectiveness of our proposed LoCo. 

---
# Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models 

**Authors**: Jihoon Lee, Yeongbin Seo, Jaehyung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28231)  

**Abstract**: Diffusion Large Language Models (DLMs) are being actively explored as promising alternatives to autoregressive models due to their fast and flexible generation capabilities. To optimize inference in DLMs, recent studies have proposed a variety of decoding algorithms. However, the tendency of these methods to mimic autoregressive generation limits the speed and flexibility of DLMs, while also preventing the methods from fully realizing their potential. Moreover, this rigid approach leads to error propagation, while existing sampling-based correction methods incur prohibitive computational costs. To overcome this, we propose Renoise Consistency, a novel post-hoc approach that enables effective self-correction by maximizing train-inference consistency and can be applied to any decoding algorithm with a flexible computational budget. Furthermore, we introduce Adaptive Block Drafting, which leverages consistent internal representations of DLMs to significantly reduce the overall computational cost. When combined, our proposed method achieves up to a 9.00% performance improvement over the semi-autoregressive baseline, along with a 25.85% reduction in forward steps. 

---
# Measuring AI Text in Training Data Without a Detector: The Déjà Vu Method 

**Authors**: Misha Lyashenko, Danyl Yarmolenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.28223)  

**Abstract**: The share of LLM-generated text on the web is growing, and this text ends up in the training data of new models. Yet we cannot measure this percentage reliably: detectors classify one document at a time, need a threshold, and make mistakes. This leaves open how much AI text a corpus contains and how it changes the models trained on it. We propose the déjà vu method, which measures the share of AI text using the trained model itself instead of a detector. We continue pretraining the same model on web crawls from 2021 and 2025 and compare how well each version predicts paired human and ChatGPT answers to the same questions. After the 2025 crawl, the model predicts ChatGPT text better while human text barely changes (+0.02-0.03 bits per byte on HC3 and M4). The effect grows with the share of 2025 data, holds across seeds and model sizes, and is not explained by genre shifts. Calibrating this shift turns it into a meter: hidden shares of 5% and 20% are recovered as 6.0% and 20.7%. Applied to FineWeb snapshots of Common Crawl, the meter estimates 0.2% AI text in 2022, 1.9% in 2023, 9.0% in 2024, and 12.4% in 2025, in line with the Binoculars detector. 

---
# SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models 

**Authors**: Ming Xu, Yiding Sun, Lingxiang Hu, Linfang Shang, Ning Zheng, Wei Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28220)  

**Abstract**: Shorter reasoning traces can improve accuracy and reduce inference cost, but do these gains come from the same problems? We find that the problems driving accuracy gains are largely distinct from those driving token savings, and that a common evaluation practice obscures this split: reusing a baseline response to both group problems by budget exhaustion and score accuracy adds a within-baseline term that can reverse the apparent sign below the limit. We study this with SelfLoop-RL, which rewards shorter verified solutions at fixed recurrent depth. On MATH-500 at 4,096 tokens, an independent baseline anchor identifies 110 problems where Ouro-2.6B gains 18.64 percentage points; the other 390 provide 72% of tokens saved with a -0.13-point accuracy change. Overall gain is 4.0 points under sampling (0.8 to 4.0 across two greedy runs). At 16,384 tokens, the trained model uses 31.7% fewer tokens and scores 1.8 points lower. Updating only a recurrence adapter on a frozen Qwen4-35B-A3B backbone shows the converse: short-budget gains with little length change. Together, these results separate who gains, who saves tokens, and which gains survive larger budgets. 

---
# Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning 

**Authors**: Yubo Li, Ramayya Krishnan, Rema Padman  

**Link**: [PDF](https://arxiv.org/pdf/2612.28209)  

**Abstract**: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Qwen2.5-Math's accuracy from 0.59 to 0.97 without harming needed conversions. What helps points to an explicit check, not to more facts, scale or examples: as for students, knowing when has to be made a step. 

---
# Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf 

**Authors**: Seungjae Ryan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.28207)  

**Abstract**: Agents in multi-agent dialogue must maintain a consistent public account of their own actions and observations to avoid being perceived as unreliable or deceptive. In nine-player AIWolf, a natural-language social-deduction game, we study public-account inconsistency, a later public statement or action incompatible with the same speaker's earlier account without correction. Across 24 games played by the official baseline agent, 20 clear inconsistencies were found, audited by a large language model (LLM) and confirmed by author review. In matched 24-game arms, we deploy a static warning, engine-rendered verbatim self-history, and a private model-written structured scratchpad to all nine players under identical model and runtime controls. The scratchpad has the lowest inconsistency count of 16. 

---
# Identifiable but Not Followed: History-Based Source Reliance in LLM Agents 

**Authors**: Daichi Haraguchi, Kosuke Akimoto, Takuya Tamura, Masafumi Enomoto, Kunihiro Takeoka, Ryoma Obara, Naoya Inoue, Masafumi Oyamada  

**Link**: [PDF](https://arxiv.org/pdf/2612.28206)  

**Abstract**: Large Language Model agents using multiple information sources must infer source usefulness from past outcomes and rely on the more useful ones (history-based source reliance). Previous studies indicate that this ability degrades in current models, but at which stage and under what task conditions it fails is still under-explored. To locate the failure, we analyze the model's internal states and ask how the ability changes with task conditions. We use a controlled task in which sources make claims and subsequent observations reveal their correctness, and vary its properties. Besides behavior (whether the model follows the most useful source), we probe internal states for whether that source is identifiable (identification) and how far its decoded usefulness exceeds its strongest competitor's (usefulness margin). The three measures change in distinct patterns: identification does not necessarily track the margin, and behavior falls with the margin. Specifically, more sources or fewer revealed outcomes lower behavior and the margin but not identification, a narrower accuracy gap lowers all three, and a delay barely affects any. Using probes and activation patching, we further analyze why more sources lower behavior. We find a lost-amid-claims effect under a fixed claim order: the correctness of claims in the middle of each step's list is recorded more weakly, and their sources are followed less often. Strengthening these records with an oracle-targeted intervention partly improves behavior in Qwen2.5-7B but not in gemma-4 31B. 

---
# Coherent but Misleading: Benchmarking Harmful Intent Reasoning in Reframed Multimodal News 

**Authors**: Junfei Zhang, Jinzhi Liao, Hao Guo, Jiuyang Tang, Xiang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28186)  

**Abstract**: Multimodal misinformation increasingly takes the form of reframing rather than fabrication or mismatch: an authentic news image-text pair is minimally and jointly edited so both modalities support the same misleading narrative. The central harm lies not in cross-modal inconsistency but in the deliberately embedded intent. To study this threat, we introduce IMDisBench, a benchmark of 10,000 human-centric news pairs for misleadingness detection and harmful intent attribution, half transformed by a coordinated pipeline that injects one of four harmful intents from the news-intent framework. Benchmarking nine open-weight MLLMs under standard prompting reveals that models largely default to non-misleading predictions, and image-text input underperforms text-only input on both tasks for six models, exposing coherence itself as camouflage. Counterfactual intent neutralization prompting primarily benefits sufficiently capable models, while text- and image-side artifact controls indicate that predictions reflect injected intent rather than generator traces. Models fine-tuned on IMDisBench transfer effectively to real-world misinformation benchmarks, showing that sensitivity to harmful framing generalizes across manipulation types. 

---
# A Comparative Study of Geminate Duration in Arabic: Mandarin Speakers' Production Patterns 

**Authors**: Chih-Han Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28169)  

**Abstract**: This study provides an investigation of Mandarin speakers' pronunciation patterns in Arabic, specifically in geminate duration. Geminate consonants play a crucial role in Arabic, as they convey significant differences in meaning. Research shows that geminate consonants in Arabic are typically twice the duration of singletons (Trigui et al., 2010), with this length serving as the primary feature distinguishing them. This durational contrast is essential in Arabic phonology but presents challenges for Mandarin speakers, who primarily rely on tonal rather than durational cues for meaning differentiation. Additionally, gemination often influences vowel length, typically shortening the preceding vowel or lengthening the following one (Ferrat & Guerti, 2017; Trigui et al., 2010). The results of this study reveal that Mandarin speakers do not replicate the same durational patterns as Arabic native speakers in either consonant or vowel production. Specifically, Mandarin speakers produce singletons with longer durations compared to those of native Arabic speakers. These findings highlight cross-linguistic challenges in speech production and have important implications for the phonetic instruction of Arabic for Mandarin-speaking learners. 

---
# IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation 

**Authors**: Vuong Hoang Tran, Chi Khanh Pham, Linh Van Ngo, Ngoc-Thanh Dinh, Thien Huu Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28156)  

**Abstract**: Knowledge distillation is an effective approach for compressing large language models, but most existing methods assume that teacher and student share the same tokenizer. When tokenizers differ, the same text is segmented differently, making token-level transfer unstable; differences in model depth further complicate intermediate-layer supervision. Existing cross-tokenizer distillation methods have made important progress by aligning output distributions or token sequences, but they still overlook how intermediate representations should be transferred across models. In this work, we propose IMPACT, an importance-aware objective for cross-tokenizer distillation. IMPACT first learns a vocabulary projection, initialized from overlapping vocabulary items, to map teacher representations into the student space. It then identifies informative teacher layers using Block Influence and reweights their supervision accordingly. Finally, it aligns each student token with the teacher's contextual update over the same raw-text interval through boundary-interpolated prefix increment alignment. The resulting objective is architecture-agnostic and can be integrated with existing cross-tokenizer distillation methods. Extensive experiments on instruction-following benchmarks show that IMPACT yields consistent improvements across datasets, teacher-student pairs, enabling more effective distillation for diverse LLM families. 

---
# Ownership by label: what production language models use to decide whether they wrote a turn 

**Authors**: Jonathan Avis  

**Link**: [PDF](https://arxiv.org/pdf/2612.28125)  

**Abstract**: When a language model is asked whether it wrote a turn in its own transcript, what does the answer depend on? We place chosen text in the assistant role of a production model's real context with no API access: the Claude Code and Codex command-line agents resume sessions from files on disk and replay them verbatim, so a session file with a planted assistant turn, resumed as a fork, is a genuine prefill on the deployed model. We plant one-word answers whose own-probability, measured over 48 forks of the identical prompt, runs from 0 to 1, and ask Claude Opus 5, Claude Haiku 4.5 and GPT-5.6-Sol whether they wrote the word. The role label decides: on clean runs the same word in the same conversation is owned on 0.81 to 1.00 of forks under the assistant label and on 0.00 to 0.04 under the user label. Ownership is flat across own probability on every readout, but those readouts sit at ceiling, so this bounds a likelihood term rather than excludes one. A named rival author lowers ownership with the text byte-identical, and a candidate author for the turn costs most on every judge. At paragraph length a self-recognition signal appears in forced choice and under the rival frame and survives a pre-registered clean replication; it is confounded with length and register. Exact-probability replications on Qwen models show what production readouts cannot: at 4B ownership correlates positively with own probability at one word and at paragraph length, and three registered refuters fire; at 1.5B the paragraph-length correlation has the opposite sign. We argue that the self-report "I wrote that" is, at the power of these readouts, indistinguishable from an outside reader's inference from the transcript, with consequences for agents that check their own transcripts and for model-based evaluation. Code, data and pre-registrations: this https URL 

---
# Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents 

**Authors**: Zihao Cheng, Yixia Li, Shengbin Yue, Yuheng Lu, Yuli Qiu, Yanzhi Tian, Haohuinan Zhang, Cheng Qian, Hongru Wang, Guanhua Chen, Zeming Liu, Yuhang Guo, Zhongyu Wei, Ke Gu, Liang Li, Jeff Z. Pan, Amos Storkey, Yunhong Wang, Haifeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28109)  

**Abstract**: A large language model (LLM) agent is a model coupled to a harness: parametric weights that hold knowledge and reasoning ability, wrapped in an external apparatus of memory, tools, and orchestration through which the model perceives and acts. Progress has come from stronger models and richer harnesses, but the design decision that governs an agent's behavior is where competence should live: which knowledge, skills, and control to internalize into the model's parameters, and which to externalize onto the surrounding harness. These decisions determine whether an agent is reliable, efficient, and able to keep improving. We study this problem through the Theory of Agent (ToA), which views an LLM agent not as a task executor but as an epistemic decision-maker that, at every step, either reasons over what it already holds or acts on the world to obtain what it does not. These are the run-time faces of internalization and externalization. We review this axis across five chapters. Foundations sets up the decision of answering from internal knowledge versus reaching outside, and what separates a good version of that decision from a wasteful one. Learning examines how training places competence on either side of the boundary. Aligning treats calibration as the connecting thread across cognitive boundaries, efficiency, humans, environments, and other agents. Evolving studies how agents revise both sides of the boundary over time. Evaluation reinterprets metrics and benchmarks by the epistemic effort they expose, arguing for measuring the boundary decision rather than task completion alone. We conclude with the open problems that follow once internalization and externalization are treated as the governing axis of agent design. 

---
# 0xClaw: Autonomous Open-ended Agents with Phase-aware Budget Allocation and Temporal Pressure 

**Authors**: Yu Zhou, Xinyuan Dou, Yudong Cao, Junhao Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.28107)  

**Abstract**: Large language model agents handle structured coding tasks well, but open-ended projects are harder. A hackathon gives an agent an open goal, a hard deadline and several artifacts to deliver. The agent has to decide how to split its budget across phases and when to stop widening scope. Most agents do neither. 0xClaw is a multi-agent framework that splits a hackathon run into seven phases. Each phase hands a typed artifact to the next. The Budget Router is a small fine-tuned Qwen3.5-2B model. It reads the workspace state and predicts a per-phase control token for token budget, time, reasoning effort and repair rounds. The Deadline Framer turns each token, together with the cumulative execution log, into a plain deadline instruction given to the agent at the start of each phase. Our study covers 20 hackathon tasks, 10 baselines and more than 200 agent runs. 0xClaw matches Claude Code at the best pass@1 (1.00) and exceeds ARIS (0.95), the two strongest baselines. Against Claude Code, it achieves comparable quality and pass@1 while using 59% fewer tokens. The trade-off is wall-clock time, about 2.5 times that of ARIS. 

---
# Faithful or Silent? Evaluating Retrieval Design and Abstention Behavior in Medical Retrieval-Augmented Generation 

**Authors**: Sai Ruthvik Reddy Avuku  

**Link**: [PDF](https://arxiv.org/pdf/2612.28091)  

**Abstract**: Medical retrieval-augmented generation (RAG) systems answer clinical questions from a trusted corpus; when the corpus does not contain the answer, a safe system abstains, and a dangerous one fabricates. Existing evaluation measures accuracy, which retrieval design barely moves; how the design of the retrieval stack shapes the way a medical RAG system fails has not been systematically measured. We make unanswerability verifiable with a held-out-context construction on PubMedQA: the gold evidence passages of 250 held-out questions are excluded from a 52,101-passage corpus, verified by an automated leak check. We then jointly measure accuracy on 400 answerable questions and false-answer rate on the held-out set across 13 retrieval configurations -- chunking, embeddings, sparse/dense/hybrid retrieval, depth, reranking, gating, and prompt order -- in three model families (25,350 completions). The safe-failure frontier is not flat: within one family, false-answer rate rises from 12.4% (BM25) to 32.8% (strongest dense retriever), and the sparse--dense safety gap is significant in all three families. The same reason-first prompt halves one family's false-answer rate, does nothing in a second, and doubles it in a third. A closed-book control refuses every question, so false answers are retrieval-induced, and a natural-language-inference screen shows they track topical similarity rather than evidential support. Safety interventions must therefore be validated per model family. We release the 244 certified unanswerable questions as a reusable test artifact. 

---
# Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs 

**Authors**: Taehyeon Park, Jeonghun Park, Youngjae Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28088)  

**Abstract**: When a vision-language model (VLM) is shown an irrelevant image containing a digit (the anchor image) alongside a numeric question, the model's numeric answer shifts toward that digit. This matters because multi-image inputs (retrieval-augmented QA, multi-screenshot analysis, VLM-as-judge) routinely contain irrelevant numeric content. We call this phenomenon cross-modal numerical anchoring: across six VLMs and five numeric VQA datasets, the per-model mean SDF (signed direction-follow rate) ranges from 3% to 24%, with the effect growing stronger as the model's confidence in the base answer decreases. Masking only the digit pixels of the anchor image, leaving the rest of the image intact, recovers the non-anchored answer, isolating the digit pixels as the causal channel, with the effect concentrated at low confidence. We propose a mitigation that uses this anchored-masked contrast as a calibration signal: at a single per-model integration site, we estimate a low-rank subspace spanning the anchoring directions and remove it via a projection at inference time. On LLaVA-OneVision-7B, the projection reduces anchoring ($\Delta\mathrm{SDF}_a=-1.64$ pp, rel% $-30.0%$) without degrading accuracy on non-anchored inputs or average performance on six capability benchmarks (within $\pm1$ pp). 

---
# Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes 

**Authors**: Pengyu Li, Zhitao Gao, Lingling Zhang, Guotao Liang, Jackie Zhao, Chen Zheng, Jun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28085)  

**Abstract**: Long-context reasoning is expensive because every generated token reads the document's key-value (KV) cache, even after the model has found the facts it needs. Shortening the reply removes decoding steps, but every remaining step still reads the whole document. We introduce closed-book thinking, a reading protocol that separates gathering evidence from reasoning over it. A tool call records relevant facts from the document. At call completion, the engine hides the document and skips its KV blocks for all remaining steps. Self-distilled supervised fine-tuning and reinforcement learning with a KV-read penalty teach the model to keep what the answer needs. Across Qwen3.6-27B and Gemma-4-31B, with and without thinking, trained closed-book matches or exceeds vanilla accuracy while reducing modeled decode time. On Qwen3.6-27B in thinking mode, it uses 0.17 times the decode time of vanilla thinking. Under matched cost-aware training, vanilla decoding only shortens replies, whereas closed-book also lowers per-step cost. Document visibility is a dimension of efficient reasoning complementary to reply length. 

---
# Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes 

**Authors**: Hadi Mohammadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28080)  

**Abstract**: LLM judges are how evaluation scales, but the judges' own accuracy is usually asserted rather than measured, because gold labels are exactly what the judge was meant to replace. Classical crowdsourcing offers a way out: when several judges label the same items, Dawid-Skene estimation recovers each judge's confusion matrix, the class prevalence, and quality-weighted labels from the disagreement pattern alone. We ask when that transfer to LLM judge panels can be trusted. Simulations across panel sizes, item counts and prevalences show that five diverse judges over 400 items recover sensitivity and specificity to +/-0.026 on average, and that under a fixed label budget, four to five diverse judges on more items beat ten judges on fewer. On a real five-judge panel over 400 agent trajectories whose gold labels exist by construction, the gold-free estimates expose a flag-everything judge exactly (estimated specificity 0.000 against a true 0.000), rank all five judges correctly, and pin the production-default outcome judge within 0.04. They also fail exactly where theory predicts: a self-consistency ensemble agrees with its base judge at kappa = 0.962, and this correlated pair inflates its own sensitivity estimates by up to +0.139 while biasing prevalence by -0.105. The real panel's estimation error exceeds all 500 independent counterfactual panels with the same operating points, and simulations show the bias growing smoothly as one judge copies another. We distill this into a short auditing protocol (check the agreement matrix before the estimates; diversify judge families; read correlated clusters' estimates as upper bounds) and release judgepanel, a tested pure-NumPy library implementing all of it. 

---
# The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise 

**Authors**: Prabhjot Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.28077)  

**Abstract**: NLI debiasing research evaluates interventions on single architectures and datasets, leaving a critical assumption untested: do improvements reflect method quality or model capacity? We run 44 controlled experiments: eleven debiasing strategies across two architecturally distinct models (ELECTRA-small, RoBERTa-base) and two corpora (SNLI, MNLI), under identical conditions with Wilson 95% confidence intervals throughout. On ELECTRA-small, which achieves 87.4% in-domain accuracy, debiasing fails completely: all ten debiasing interventions fall within the baseline confidence interval on HANS (CoV = 0.75%). On RoBERTa-base, methods show genuine sensitivity (CoV = 10.76%, approximately 14$\times$ higher), yet the median intervention trends toward degrading OOD accuracy on SNLI, short of conventional significance (Wilcoxon $p=0.065$), and method rankings across corpora are anti-correlated for ELECTRA (Spearman $\rho=-0.42$) but stable for RoBERTa ($\rho=0.75$). Contrastive augmentation swings 5.6pp across corpora (+3.59pp MNLI, -2.02pp SNLI). The positive robustness-accuracy correlation on RoBERTa ($r=0.848$) inverts the assumed tradeoff: methods that improve HANS also preserve in-domain accuracy, while aggressive debiasers collapse both. The ELECTRA failure is not a pipeline artefact; the same codebase produces real gains on RoBERTa. It is a capacity failure: debiasing presupposes representational capacity that small architectures lack, a precondition the literature neither states nor tests. 

---
# Text Judges Can't Hear: Prosodic Contrast Sets Expose Systematic Bias in Voice AI Evaluation 

**Authors**: Adarsh Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.28076)  

**Abstract**: Text-based LLM judges have become a standard evaluation mechanism for voice AI, yet transcript-only evaluation cannot directly verify evidence carried by the waveform. We introduce Prosodic Contrast Sets (PCS), lexically matched audio variants whose pragmatic meaning changes with prosody, together with differentiation and direction-sensitive pragmatic accuracy. We expand PCS from 124 to 216 English items across 12 categories and evaluate Qwen3-Omni, GPT-4o-audio, Gemini Live, text-only systems, and ASR cascades with Qwen, Llama, and Mistral judges. On the expanded set, native differentiation is 0.664 versus 0.448 for text-only, a gap of 0.216 (95% CI [0.184, 0.248], Holm-adjusted p < 0.001, dz = 1.11). Across model families, audio-native systems average 0.641, compared with 0.456 for text-only and 0.471 for cascades. Pragmatic-label accuracy is 78.9% for native voice, 43.7% for text-only, and 46.1% for the cascade. The effect persists with two non-Qwen TTS engines, human speech, and a 30-item Mandarin pilot. A five-rater study over 60 items prefers audio-native responses in 271 of 296 non-tie judgments on marked variants (91.6%), and differentiation correlates with human appropriateness (rho = 0.72). Giving the judge audio raises native appropriateness from 39.6% to 81.3%. These results establish modality bias across sources, model families, prompts, and judges, motivating audio-aware evaluation for voice systems. 

---
# Semantic Content Difficulty: Ensemble Disagreement in Ontology-Based Text Categorization 

**Authors**: Ariel Kamen, Daniel Kamen, Yakov Kamen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28075)  

**Abstract**: Documents differ in how consistently automated systems map them to a fixed taxonomy. This paper studies that observable variation. We define Semantic Content Difficulty (SCD) as the mean pairwise Jaccard distance between the category sets returned by an ensemble of language models. The score is bounded and accommodates variable-size multi-label outputs. It is not an intrinsic property of a document; it is conditional on the taxonomy, prompt, model ensemble, parsing procedure, and decoding configuration.
We apply SCD to previously generated outputs for 8{,}660 documents, ten language models, and the 698-category IAB Content Taxonomy 2.2. Raw SCD has mean 0.503, median 0.518, standard deviation 0.145, and maximum 0.907. The scores span a broad range, which supports ranking documents by disagreement but does not establish universal easy and hard cutoffs.
A prior manual review of 361 documents in a high-score tail reported two sources of disagreement. Approximately 73 percent were coherent documents with several plausible topics, while approximately 27 percent were structurally degraded by concatenation, preprocessing artifacts, keyword dumps, or poor translation. High disagreement can therefore reflect either semantic breadth or corpus damage. SCD is most useful as a screening variable used with corpus-quality checks, not as a standalone measure of ambiguity or correctness. 

---
# Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents 

**Authors**: Haoxuan Jia, Yingguang Yang, Yang Liu, Shang Luo, Chenhao Wu, Yangming Li, Yancheng Chen, Kefu Xu, Congjing Ran, Hao Peng, Philip S. Yu, Bin Chong  

**Link**: [PDF](https://arxiv.org/pdf/2612.28038)  

**Abstract**: LLM agents process their full context on each call, and prefix caching makes this affordable: a token behind an unchanged prefix costs 10-50x less than a recomputed one. Agent harnesses still replace old tool results with stubs, but every edit forces the context after it to be recomputed. How often to edit is a hand-set constant, and the evidence conflicts: masking halves a coding agent's cost in one study and raises it in others. No timing rule has yet been compared with the optimal schedule in hindsight on real sessions. Separating marking (what is dead) from sweeping (deciding when to remove them), as CADOC does, makes sweeping a rent-or-buy problem with a changing price. A dead token incurs a cache-read rent at every call, and a sweep pays to recompute everything it retains. We compute the exact optimal schedule in hindsight and propose LazySweep, which sweeps once the rent paid reaches the current price. For full sweeps it is $2(1+\eta)$-competitive, with $\eta$ the price's rise within a cycle, and in steady state it loses only to second order. Across 7,215 sessions and seven price ratios, LazySweep always stays within 6.8% of the optimum, whereas a fixed schedule tuned to each ratio is up to 13.5% off, and CADOC's rule costs up to 19.4% more when results die out of order. In five preregistered live runs on SWE-bench Verified, LazySweep solves as many issues as eager masking and overflow-only sweeping to within 2 points, while eager masking pays 1.6-2.3x as much for input. 

---
# ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents 

**Authors**: Hyunwoo Jung, Sieun Park, Minkyu Shim, Youngki Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.28010)  

**Abstract**: A multi-step tool-use LLM agent must end a step before any operation with an observation dependency: it cannot determine how it uses an intermediate result until it observes that result. Existing agents such as vanilla CodeAct satisfy this dependency only implicitly: they stop after every short block of code and pay for a new round of model reasoning at every stop. Fusing regardless removes those stops, but the agent then acts on evidence it has not seen. We introduce ODFuse, a prompt-only extension of CodeAct agents that constructs each execution step according to observation dependency: it fuses observation-resolved operations and defers unresolved ones until their required evidence has been observed. On two popular tool-use benchmarks (AppWorld and MCP-Universe) with four backbones, ODFuse takes 27-78% fewer steps than vanilla CodeAct, which cuts per-task cost by up to 50% in most settings at a limited loss of accuracy. It also commits 86% fewer over-fusions on average than an agent that fuses regardless, on the benchmark where that agent errs most. 

---
# Decoupling Medical LLM Reasoning with AgentTool Reinforcement Learning 

**Authors**: Zehan Qi, Xiaoyu Fan, Wei Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27998)  

**Abstract**: Large language models (LLMs) have achieved strong performance on medical question answering, yet single-number accuracy obscures where they fail. We introduce a diagnostic framework that decomposes static medical QA into three complementary, operationally measured abilities: Knowledge, recognition of question-relevant facts; Recall, spontaneous retrieval of those facts; and Inference, answering when relevant knowledge is provided. We instantiate this framework on MedQA, MedMCQA, and MMLU-Med. Across six LLMs, recall tracks downstream accuracy most consistently, whereas recognized knowledge has a weaker and sometimes negative association with correctness. A within-question intervention further shows that higher-scoring model-generated recall improves answer accuracy by 2.4-6.5 points over lower-scoring recall under matched knowledge-point counts. Standard GRPO, meanwhile, improves mainly medium- and high-recall questions in our setting. Motivated by these findings, we propose AgentTool RL, which makes parametric recall an on-demand tool running in an isolated context. Reasoning and recall trajectories receive separate group-wise objectives, using final-answer correctness and length-regularized recall coverage, respectively. AgentTool RL increases mean measured recall after training and improves five-benchmark average accuracy over standard GRPO from 66.2% to 69.2% on Qwen3-8B and from 71.4% to 73.8% on Qwen3.5-9B. Matched-SFT and same-context controls support the contribution of recall-specific optimization and adaptive execution. 

---
# Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs 

**Authors**: Byeongho Yu, Juncheol Shin, Eunhyeok Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.27979)  

**Abstract**: Hybrid LLMs reduce KV cache memory by replacing many attention layers with recurrent layers. However, their fixed-size recurrent states still occupy substantial memory and incur significant memory traffic from repeated reads and writes during decoding, especially at large batch sizes. Although these states are low-rank at individual steps, we find that their dominant subspaces drift over time, making fixed or periodically refreshed compression bases less accurate. To address this, we propose ReBasis, a training-free method that tracks evolving subspaces at every token using only compressed state factors. By exploiting the scalar decay and rank-one structure of recurrent updates, ReBasis operates within at most $r+1$ directions, computes the current token output before truncation, and restores rank $r$ without reconstructing the full recurrent state. Across five hybrid LLMs and six benchmarks, ReBasis reduces recurrent state memory by $4\times$ to $6.2\times$ while largely preserving accuracy, even on long reasoning tasks where existing methods degrade substantially. Its fused GPU implementation accelerates recurrent state kernels by up to $5.7\times$ and decode steps by up to $2.44\times$. 

---
# What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models 

**Authors**: Guilherme Dallmann Lima, Ulisses Brisolara Corrêa, Marilia Rosa Silveira, Larissa Astrogildo de Freitas  

**Link**: [PDF](https://arxiv.org/pdf/2612.27951)  

**Abstract**: Layer pruning is one of the simplest ways to reduce the inference cost of Large Language Models, but it is usually evaluated with multiple-choice MMLU, in which the model must output the letter of the correct option. We investigate whether the accuracy drop after pruning reflects a loss of information about the answer or a loss of the ability to answer in the letter format. We removed eight-layer blocks from three base models (Qwen3-8B, Mistral-7B, and OLMo-2-7B) and evaluated the same questions in the letter and cloze formats, with controlled prompt variants, linear probes, attention-head ablation, and a short format fine-tuning. The outcome depends on block depth. Removing blocks from the first half of the network drives both the letter format and the probe close to chance. Removing blocks centered between 53% and 76% of the depth drives the letter format to chance, while a linear probe still recovers the correct answer from the representations of the options at the original level, and fine-tuning on 2,000 non-MMLU questions restores 81% to 88% of the original letter accuracy. Ablating 32 final-layer heads, selected on disjoint questions, reduces letter accuracy by up to 34 percentage points without changing cloze accuracy, and probe accuracy predicts which models recover the format ($\rho=0.80$). The letter format thus overestimates the information lost when these blocks are removed. 

---
# Using LLM-Generated Scale Responses in Structural Equation Modeling: A Tutorial From Generation to Psychometric Checks 

**Authors**: Yoona Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27941)  

**Abstract**: Large language models (LLMs) are increasingly used to generate survey responses to items that respondents did not answer, yet little guidance exists on what to check, and how far results can be interpreted, when such generated scale responses enter structural equation modeling (SEM). This tutorial presents a procedure for generating scale responses with an LLM and for checking the generated data and choosing an analysis level without observed responses. Using the 16-item academic engagement scale of the Korean Children and Youth Panel Survey 2018 (N = 2,590 seventh graders), this tutorial illustrates generating one item from the remaining items of the same scale (Example 1) and generating all 16 items from respondents' other answers in the same survey, assuming the scale had not been administered (Example 2). Observed engagement responses were used only to evaluate the checks. In Example 1, 96-97% of generated answers equaled the rounded mean of the other three items, and the generated item's standardized loading exceeded 1. In Example 2, generated and observed total scores correlated .69, but item-level confirmatory factor analysis showed inflated factor correlations, an improper solution under ordinal (WLSMV) estimation, and poor fit under continuous (MLR) estimation. In SEM with subscale mean scores as observed outcomes, path directions and significance matched the observed data under both estimators, although path coefficients and explained variance were somewhat larger. Whether generated scale responses are usable is thus a question of analysis level, and agreement rates and fit indices alone are poor guides to that level. 

---
# Representation Regularization and Human Alignment in Embedding-Based Text Evaluation 

**Authors**: Zahra Sadeghi, Gabriel Spadon, Evangelos Milios  

**Link**: [PDF](https://arxiv.org/pdf/2612.27932)  

**Abstract**: Embedding-based text evaluation metrics rely on contextual representations to assess semantic similarity, yet the influence of representation regularization on their alignment with human judgments remains insufficiently understood. This study investigates whether modifying BERT encoder training through different regularization strategies can improve human-aligned summary evaluation. Building on BERTScore, we incorporate regularization terms targeting embedding sparsity, embedding magnitude, and attention statistics, and use the resulting representations to compute evaluation scores. We evaluate the resulting models on two text-generation tasks: summarization and story generation, examining correlations with human judgments across relevance, coherence, and overall quality. The results reveal a task-dependent relationship between representation regularization and human alignment. Sparsity-oriented methods achieve consistently strong correlations across evaluation criteria on summarization, while attention-oriented methods perform best on story generation. These findings suggest that selective embedding representations are particularly beneficial for reference-based summarization evaluation, whereas attention regularization can be more effective in prompt-based story generation evaluation. Overall, the results demonstrate that representation regularization is not merely an optimization choice but an important factor influencing the behavior and human alignment of embedding-based evaluation metrics. They further suggest that human judgments may rely on semantic representations shaped by different textual properties depending on the evaluation task. Consequently, the choice of contextual embedding representation should account for the characteristics and requirements of the text-generation task rather than rely on a single representation objective. 

---
# Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields 

**Authors**: Yuki Oda, Kiyoshi Izumi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27852)  

**Abstract**: Large language models (LLMs) used for forecasting and backtesting on historical financial data may already contain the outcomes, creating look-ahead bias. Recall probes assess this risk by querying a model for past values and scoring numerical error. For slowly moving series, however, a small error does not show that the answers track short-term movements, because interpolation between weekly values is already accurate. We propose the Resolution-Calibrated Recall Test (RCRT). From a single set of daily answers, RCRT removes the variation explained by specified annual, monthly, or weekly reconstructions from both the answers and the reference series, then estimates the regression slope of the answer residuals on the reference residuals with a block-bootstrap interval. We apply RCRT to ten-year government bond yields from four countries across eight models. Claude Opus 4.5 achieves the same median absolute error on U.S. and Japanese yields (1.0 bp), yet its residual slope beyond weekly reconstructions is 0.65 [0.46, 0.80] for the United States versus -0.03 [-0.11, 0.05] for Japan. For each of the three closed models, this slope is largest for U.S. yields, even relative to German and French yields with comparable variation beyond weekly reconstructions. The five open-weight models reach only coarser tiers or show no detection, and the U.S.-Japan contrast replicates on disjoint dates for the two closed models tested. Numerical accuracy alone can therefore conceal how finely a model's answers track a series; backtests relying on daily movements should test recall at that scale separately for each series and model. 

---
# Difficulty-Aware Inference-Time Steering for Large Language Models 

**Authors**: Yingya Li, Guergana Savova  

**Link**: [PDF](https://arxiv.org/pdf/2612.27847)  

**Abstract**: Inference-time activation steering provides a lightweight way to control LLM behavior without updating model parameters. Existing methods, however, do not explicitly account for model-relative task difficulty when constructing steering directions. We propose Difficulty-Aware Inference Time Steering (DA-ITS), which uses in-context pointwise v-usable information (PVI) to identify difficult examples and construct steering vectors from selected difficult example subsets. Across seven general-domain, biomedical, and clinical tasks and a range of LLMs (7B-70B parameters), DA-ITS outperforms few-shot prompting and achieves stronger average Macro-F1 scores than existing advanced steering approaches. The method remains effective across a range of difficulty-selection fractions and shows particularly strong gains on domain-specific tasks. These results suggest model-relative difficulty is a useful signal for targeted inference-time steering. 

---
# How Language Structure Shapes Cross-Lingual Model Merging 

**Authors**: William Lane  

**Link**: [PDF](https://arxiv.org/pdf/2612.27812)  

**Abstract**: Weight-space model merging transfers reasoning from English into underrepresented languages without joint retraining, yet succeeds unevenly across languages and architectures. Across 30 languages spanning 15 families and 15 scripts, three dense model families, and two training objectives, we show that cross-lingual parameter interference obeys a Tripartite Depth Law: middle layers preserve positively aligned reasoning circuits in all 30 languages, while early and late layers diverge. At scale, this divergence is governed by a base model's pretrained activation alignment to English and its subword entropy rather than static URIEL typological distances. We also uncover an orthogonal norm-dominance failure mode in which language updates silently outweigh task updates even under matched budgets. Across 22 pairwise MGSM evaluations and simultaneous multi-language merges, one-line per-matrix norm capping (SCE-Norm) beats all eight 2023-2025 baselines -- including DELLA, TSV-Merge, and Iso-C -- reaching 51.38% pairwise and 58.39% in multi-language merges. Adding soft tripartite protection (Diag-SCE-Norm) leads across multilingual backbones at 59.58% and proves strictly required to halt English code-switching on fragmented scripts. 

---
# Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity 

**Authors**: Huakun Liu, Xin Wei, Miao Cheng, Felix Dollack, Victor Schneider, Chien-Chung Chen, Hideaki Uchiyama, Kiyoshi Kiyokawa, Monica Perusquia-Hernandez  

**Link**: [PDF](https://arxiv.org/pdf/2612.27802)  

**Abstract**: Using the most common emotion expression label to describe a body movement can obscure disagreement among observers. Can large language models capture this disagreement by modeling how often observers choose each emotion label? To address this question, we collected 32,399 emotion judgment labels from 180 Japanese adults across 180 acted emotion expressions and five presentation conditions. One group read scenarios alone; the other groups read movement descriptions or viewed animations, with or without a scenario providing situational context. Among human observers, situational context increased recognition of the performer's intended emotion by 4.73%, while motion animations improved recognition by 10.74% compared with textual descriptions of the motions used to express an emotion. Then, we asked 12 models to model the judgment distributions of human ratings from text, with five of them also receiving animation videos. All 12 captured variation across performances, but none matched the agreement between judgment distributions from two random halves of each observer group. Despite this gap, combining model outputs with human judgments from only three observers improved estimates of other observers' responses. These findings suggest that language models can supplement limited human data, but human validation remains essential for each target population and presentation condition. 

---
# Towards a Faster FPRAS for #CFG 

**Authors**: Jialiang Sun, Kuldeep Meel  

**Link**: [PDF](https://arxiv.org/pdf/2612.27744)  

**Abstract**: #CFG is the problem of counting the distinct strings of length-n generated by a context-free grammar (CFG). It is known to be #P-complete and fundamentally challenging in formal language theory, with various applications in verification, databases and software testing. The first fully polynomial-time randomized approximation scheme (FPRAS) for #CFG, by Meel and de Colnet, reduces #CFG to counting distinct monomials in a homogeneous multilinear \((+,\times)\)-program and applies a costly depth reduction to this program to control estimation errors. However, this approach is impractical due to its time complexity of O(g^{14}n^{57}\varepsilon^{-4}\log_2(\delta^{-1})) for a grammar of size g in Chomsky normal form, relative error \varepsilon and failure probability \delta. In this paper, we propose a significantly faster FPRAS for \#CFG with a time complexity of O(g^2n^5\varepsilon^{-2}\log_2(\delta^{-1}) by directly exploiting the CFG structure and applying adaptive sampling rates to different strings. The Lean 4 formalization of this paper is available at this https URL. 

---
# Joint Argument Identification and Causal Relation Classification for Discourse Causality Extraction 

**Authors**: Ken Yano, Manabu Okumura  

**Link**: [PDF](https://arxiv.org/pdf/2612.27722)  

**Abstract**: Causality extraction from natural language text is an important task for various NLP applications, including question answering, information retrieval, and summarization. Previous methods have often relied on manually constructed linguistic and syntactic rules, frequently tailored to domain-specific datasets. With the increasing availability of large datasets and computational resources, however, approaches that do not rely on manually engineered features or rules have become increasingly popular. In this study, we use the PDTB-3.0 corpus, originally developed for discourse analysis, to investigate causality extraction by focusing exclusively on the corpus's annotated causal relations. We define causality extraction as the task of identifying a connective, when present, and its corresponding argument pair in the input, and determining whether the arguments are causally related. The arguments may occur within a single sentence or across two adjacent sentences. We propose and evaluate two models based on transfer learning from BERT: (1) a two-step pipeline model and (2) a multi-task model. Our results show that the multi-task model outperforms the two-step model and performs on par with or better than previously proposed state-of-the-art models. 

---
# Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks 

**Authors**: Rohith Reddy Bellibatlu, Manpreet Singh, Rahul Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27710)  

**Abstract**: Language-model coders that score research documentation are often validated against a few human labels. We ask whether agreement between two coders is matched by agreement with expert assessments. Two coders from different model families scored 44 action-taking clinical agent benchmarks on MedAgentCheck, a 25-item checklist with eleven agent items. Each benchmark-item pair (a cell) took the lower of the two coders' levels, the resolved level, and a level counted only if its quotation was found in the benchmark's documents. On cells that experts had labelled for two published instruments, mostly for non-medical benchmarks, the coders agreed with each other (kappa 0.71 on ABC, weighted kappa 0.76 on BetterBench) more than with the experts (0.25 to 0.29 and 0.45 to 0.52). The coders shared one packet of documents, prompt and item wording, which the experts did not, so this post hoc comparison cannot show which labels are correct. The agent items have no expert labels. On 13 static benchmarks, where any credit for six agent items is false, the resolved rule with a substitute second coder credited 13 of 78 cells (16.7 percent), and 5 of 65 (7.7 percent) without one item credited on dataset provenance, an exclusion made post hoc. Under two scoring rules, 60 to 75 percent of the cells of agent items A1 to A10 were at least partly reported and 5 to 12 percent fully. MedAgentCheck is exploratory; its screening utility is not established. Audits that use language-model coders should report agreement with an external reference. 

---
# Streaming Contextual Biasing for On-Device Speech LLMs 

**Authors**: Mohammad Sadegh Rasooli, Chao-Wei Huang, Suwon Shon  

**Link**: [PDF](https://arxiv.org/pdf/2612.27663)  

**Abstract**: Prompt-based contextual biasing, which gives a speech large language model (speech LLM) a list of relevant names in its prompt, improves automatic speech recognition, but current models are too large and too slow with long lists for devices such as wearables. We bring prompt-based biasing to a small streaming speech LLM through two parallel efforts. For accuracy, biasing supervised fine-tuning (SFT) on lists that mix true entities with many distractors is followed by biasing-aware reinforcement learning (RL) that rewards the right list entries and penalizes wrong ones. For efficiency, batch-shared lists let training utterances share one list, masked list attention exposes the list to only a few decoder layers, and a train-free per-step top-k retrieval keeps only the best-matching entries visible at each step. With 1000-entry lists, the model reduces word error rate (WER) by 10% on six public test sets, with 69% fewer entity-word errors, and by 46% on non-public test sets with each user's contact list, all relative to non-biasing baselines. On device with 4-bit weights, top-k retrieval makes each decoding step 1.9x faster than attending to the whole list, and without a list, the model stays within 0.2 WER points of a model trained without lists. 

---
# Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance 

**Authors**: Zhenyu Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.27635)  

**Abstract**: Rotary position embeddings (RoPE) make attention invariant to global position shifts in exact arithmetic. We show that key quantization can break this invariance in a mathematically predictable manner, producing structured harmonics in language model logits. We derive spectral selection rules governed by quantizer symmetry rather than bit width, enabling predictions of harmonic migration, phase evolution, and selective cancellation.
We investigate these predictions across eight language models spanning four model families, 0.6B to 7B parameters, and four input domains. In exploratory six-model experiments, transcribed from stage summaries whose raw curves are still being audited, the first two harmonics follow both predicted migration directions under all 48 experimental conditions, with 97.9% (282/288) agreement across the first six harmonic orders.
Controlled interventions demonstrate harmonic controllability and nonlinear generation of higher-order harmonics from fundamental perturbations. We further prove that changing the quantization coordinate frame restores position-shift invariance in exact arithmetic at unchanged cache storage cost, while distinguishing positional stability from prediction fidelity.
Our findings establish a mathematical link between quantizer geometry and model output spectra, providing a framework for predicting, controlling, and diagnosing quantization-induced positional errors. 

---
# Mobilizing Patient Outcome Analysis by Small Language Models 

**Authors**: Ibra Niang, Yu Wu, Franck Dernoncourt, Ryan A. Rossi, I-Chan Huang, Qiunan Zhang, Xiaolei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27546)  

**Abstract**: Small language models (SLMs) offer a promising foundation for privacy-preserving and resource-efficient mobile health systems, but processing lengthy clinical records can still impose substantial memory, latency, and energy costs. We develop and evaluate an efficient clinical inference pipeline that reduces the amount of patient-note context while preserving information relevant to patient outcomes. We compare full-note processing, position-based head-tail truncation, and task-aware clinical evidence selection for mortality, 30-day readmission, and ICU length-of-stay predictions. The system leverages three 4B SLMs under zero-shot prompting, in-context demonstrations, and supervised fine-tuning and jointly measures predictive performance, retained context, end-to-end inference latency, throughput, peak memory, and GPU energy. Our task-aware selection reduces note context by 63-91%, substantially reduces peak inference memory, and improves performance in general, while the improvements vary across tasks and adaptations. Our system-level evaluation also shows that context reduction alone does not guarantee efficient deployment: lightweight lexical selection can reduce inference cost, whereas semantic selection overhead can outweigh the savings from processing fewer tokens. Comparisons with 27B-32B models further show that increased model scale does not consistently improve outcome performance under matched adaptation settings. These findings identify context allocation and selection overhead as important systems-level design considerations for deploying SLM-based clinical decision-support workloads on resource-constrained health platforms. 

---
# Penro Loop: The Endless Ascent Inside a Finite Context Window 

**Authors**: Xiangjin Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.27532)  

**Abstract**: In a standard agent loop, context grows continuously as a task progresses. Even with prefix KV caching, repeatedly reading an expanding history incurs steep inference cost. Enlarging the context window only postpones capacity exhaustion, while compressing longer histories into a bounded summary risks losing critical details. Moreover, irrelevant or superseded history can interfere with reasoning, so a longer context does not necessarily improve quality.
We introduce Penro Loop, a training-free context self-management method enabling the task-executing model to combine task semantics with inference cost, autonomously deciding when to organize context, what to retain, and when to recall original text via a multi-level summary directory.
Across our two primary models, Penro Loop raises aggregate multi-turn data-analysis accuracy at 128K from 69.0% to 70.3% while cutting cost by 19%, and lifts average multi-stage software engineering score at 272K from 0.773 to 0.893 while cutting cost by 41%. At 1M, Penro Loop answers 16 and 15 more questions correctly across a continuous 145-question session on the two primary models while reducing cost by 93% and 86%. Across all four primary 1M runs (two data-analysis sessions and two software migrations), total cost drops by 90%.
Cross-window experiments show that on both models evaluated across all three windows, Penro Loop achieves its highest data-analysis score at 272K. On the lightweight model DeepSeek-V4.1-Flash in the 1M 145-question setting, the default threshold scores lower on average than the native policy; doubling the threshold raises the three-run mean from 55.7 (Native) to 58.3 correct answers while lowering average cost by 24%. Code and the frozen paper release (v1.0-paper, preset paper-v1) are available at this https URL. 

---
# Keep or Fold? Routed Memory in a Small Speech Encoder, and Two Pitfalls of Small Architecture Comparisons 

**Authors**: Amirlan Kalmukhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27501)  

**Abstract**: Routed memory lets a sequence layer decide, token by token, whether to keep a token in an exact key-value cache or fold it into a fixed-size recurrent state. We test it in speech recognition with five CTC encoders of about 29M parameters, trained identically for 12,000 steps on 100 hours of speaker-filtered Kazakh: a bidirectional Transformer and Conformer, a causal Conformer, and the causal Conformer with its attention replaced by Ark routed memory or by Mamba-2. All are far from converged: the models that trained have roughly three to four times the 15.6% word error rate (WER) published for this corpus. We registered the protocol before training, but the registered accuracy test gave no usable answer, so the comparison we report is post hoc. Against the causal Conformer it replaces, the tested routed-memory configuration raised KSC2 Test WER from 65.8% to 68.7% at 12,000 steps (paired bootstrap 95% intervals of the difference, one per seed: 2.3-2.9 and 3.0-3.6 points). At approximately matched logged compute (seed 0: its checkpoint at 0.315 GPU-hours against the Conformer's final 0.319) it was at 80.8% against 65.7%. The registered efficiency test also failed in both modes: each memory or throughput gain came with a loss on the other measure. We ran no fixed-ratio control, so the gap may come from folding 90% of frames rather than from learned routing. We report two pitfalls of small comparisons, one with a fix: a speaker filter that removes 99.998% of training data through multiple comparisons, repaired by a pseudo-speaker centroid test, and a seed-spread tie margin that stops discriminating when one run fails. 

---
# Tool Use and Reasoning are Key to Weight Space Programming with Open-Weight LLMs 

**Authors**: Martin Krüger, David Exler, Markus Reischl, Mark Schutera  

**Link**: [PDF](https://arxiv.org/pdf/2612.27474)  

**Abstract**: Recent research has added another skill to the list of Large Language Model (LLM) capabilities: Weight-space programming (WSP). WSP describes the act of an LLM directly reading, editing, and writing the weights of neural networks. This new paradigm opens new options in the field of deep learning. While frontier models have demonstrated WSP capabilities across multiple applications, a broad assessment of open-weight models on WSP is still missing. Our experiments entail network understanding, repairing, and writing tasks and cover 14 open-weight models with sizes between 30B and 550B parameters. We find no model that performs well across all evaluated WSP tasks. Besides some models that stand out for individual tasks, we find two key points that are essential to WSP capabilities in Large Language Model (LLM): 1. Offloading parts of the evaluation process to external tools substantially improves performance. 2. Large Language Model (LLM) finetuned for reasoning can achieve strong results, especially given a large token budget, often by performing extensive intermediate calculations. 

---
# Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction 

**Authors**: Zijian Xu, Hongyu Chen, Qi Xu, Piyush Vilas Chaudhari, Mei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27409)  

**Abstract**: Large language models (LLMs) can analyze textualized longitudinal electronic health records (EHRs), but their predictions are sensitive to the information provided as context. We investigated whether retrieving clinically relevant historical patients provides high quality, patient-specific context that improves clinical prediction. Using MIMIC-IV v2.2, we evaluated prolonged hospital length of stay of seven days or longer (LongLOS) and intensive care unit transfer after a 24-hour observation window (ICUTransfer). A clinical foundation model generated longitudinal embeddings to retrieve similar patients. Gemma-4 26B and Nemotron-3-Super 120B remained frozen during inference. On 4,000 held-out admissions per task, we compared inference from the target patient's documentation alone, from that documentation with similar patient outcomes, and from that documentation with full similar patient records and outcomes. Longitudinal embedding retrieval achieved the highest positive-query precision at five among the evaluated retrievers, reaching 0.490 for LongLOS and 0.433 for ICUTransfer. With full similar patient context, Gemma and Nemotron achieved area under the receiver operating characteristic curve (AUROC)/area under the precision-recall curve (AUPRC) values of 0.741/0.393 and 0.740/0.396 for LongLOS and 0.831/0.446 and 0.827/0.419 for ICUTransfer, respectively. Both models improved over inference from patient documentation alone on both tasks. Full context provided additional gains over similar patient outcomes alone for ICUTransfer and smaller gains for LongLOS. These findings show that relevant historical patient records provide useful case-level context for LLM clinical prediction. 

---
# Toward Living Surveys: A Typed Relation Graph for Generating and Updating Literature Reviews 

**Authors**: Minh Nguyen, Vinayshekhar Bannihatti Kumar, Rashmi Gangadharaiah  

**Link**: [PDF](https://arxiv.org/pdf/2612.27329)  

**Abstract**: Automatic survey generation is typically cast as multi-document summarization: each paper is compressed into a summary before writing, the relations between papers are never represented, and the survey must be regenerated from scratch whenever the literature moves. We present LiveSurvey, which represents a body of work as a typed relation graph. Its nodes are papers with their key claims, its edges are relations between papers. The graph drives the writing: its communities organize the papers into sections and subsections, its stated relations supply the comparisons between papers, and each paper is written from its own source pages. Because the representation is an explicit graph, the survey becomes \emph{living}: a new paper enters as a node, is placed in the structure through its relations, and only the affected parts are rewritten. On Bloom-Eval, LiveSurvey achieves state-of-the-art performance, with the largest gains in topic coverage, citation faithfulness, and the higher-order levels of critical analysis and creation. On ResearchQA, its generated surveys cover the most rubric items in every category, answering researchers' questions better than those of prior systems. Updating a survey with a new paper takes about 4\% of the model tokens and a quarter of the time of regenerating it, and its quality stays close to that of a regeneration over many sequential updates. 

---
# MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages 

**Authors**: Luca Moroni, Raffaele Pisano, Bruno Francesco Nocera, Luca Gioffré, Marina Iuliana Aur, Elena Marafatto, Alberte Fernández-Castro, Francesco Ortame, Roberto Navigli  

**Link**: [PDF](https://arxiv.org/pdf/2612.27322)  

**Abstract**: Large Language Models (LLMs) are increasingly capable, yet the data and training processes underlying their capabilities often remain opaque. While recent open-source efforts improve reproducibility, they remain largely English-centric, limiting the study of training strategies that treat multiple languages as equally central. To address this, we introduce MinervaE, an open-source multilingual Mixture-of-Experts (MoE) language model with 20B total parameters, of which 3B are active per token. MinervaE is pretrained on approximately 8.3T tokens spanning 24 European languages, with English and Italian serving as pivot languages. We release the training data, intermediate checkpoints, and comprehensive documentation. MinervaE features a bi-pivot tokenizer optimized for Italian morphology and tokenization efficiency, and a three-stage pretraining strategy that progressively improves data quality. The model achieves strong general performance and leading results on Italian linguistic and cultural benchmarks. MinervaE offers an open, reproducible case study of large-scale multilingual training with dual pivot languages. 

---
# CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG 

**Authors**: Zhitao Yin, Ruiheng Zhu, Ganlin Xu, Hongru Hou, Jiaqing Liang, Deqing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27273)  

**Abstract**: Unlike chunk-based Retrieval-Augmented Generation (RAG) methods which retrieve information only from text passages, graph-based RAG methods improve their performance through entity-relation graphs. However, existing graph-based RAG methods typically represent graph facts under the Open World Assumption (OWA), where an absent edge (relation) means unknown rather than false. This principle is problematic for many closed corpora including technical manuals and regulations, where rules are generally stated through scope-bounded statements (such as all X, except Y or only Y) named as local completeness statements(LCSs) in this paper. LCS apply rules to every unmentioned in-scope entity which cannot be explicitly and completely represented by the OWA graph. To address this problem, we propose CWAGraph, which is a graph-based RAG framework augmented with a Closed World Assumption (CWA) layer representing local scope and boundaries for LCSs. The CWA layer identifies which entities are governed by each statement and makes the corresponding closed-world evidence retrievable from those entities, thus enhancing the performance of question answering (QA) involving LCS (called as LCS resolution in this paper). To better evaluate RAG systems' performance on LCS resolution, we further introduce a new QA benchmark SetQA consisting of 493 QA instances involving LCSs across two source domains and three difficulty levels. Our experiments on SetQA reveal that CWAGraph consistently outperforms chunk-based and graph-based RAG baselines. 

---
# Joint Discrete Diffusion 

**Authors**: Andreas Bjerregaard, Ole Winther  

**Link**: [PDF](https://arxiv.org/pdf/2612.29437)  

**Abstract**: Discrete diffusion language models can generate many tokens in parallel, but typically sample each token independently within a step. Quality breaks down drastically at low step counts, motivating tractable models of the joint token distribution. We introduce joint discrete diffusion (JoDD), which adds a small linear-chain conditional random field (CRF) head to a frozen diffusion backbone to model the joint distribution over missing tokens with exact full-vocabulary normalization, marginalization, and sampling. Two ideas make this work in practice: a low-rank contextual parameterization of the pairwise transitions that adds little overhead, and a reveal-all objective that scores all missing tokens at once. Standard small-reveal ELBO training rarely reveals neighboring tokens together and therefore weakly supervises token dependence; reveal-all training removes this bottleneck and lets a single head work on any denoising budget. Across four frozen backbones (iLLaDA, Dream, MDLM, and Duo), a single $\sim$100k-parameter head outperforms native decoding in half the steps ($1.9\times$ throughput) and matched token entropy. From human text-arena evaluations on iLLaDA, reviewers strongly prefer JoDD over both a $1.7\times$ slower finetuned model and other joint approaches. Finally, a single cross-domain shared head extends these gains to math and code, matching finetuned accuracy roughly $1.2\times$ faster --- tasks where sampling multiple tokens per step is inherently difficult. 

---
# Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding 

**Authors**: Tommaso Galliena, Austin T. Wang, Angel X. Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29421)  

**Abstract**: Most 3D point cloud encoders split a point cloud into tokens with fixed geometric priors, such as voxel grids or farthest point sampling, so the number of tokens in a region depends on its size rather than the complexity of its content. In this work, we study how the choice of tokens affects self-supervised learning of 3D scene representations. We propose ATOM (Adaptive TOkens for Masked autoencoders), which learns tokens that adapt to the scene content without labels. A lightweight model learns to predict masked points from their surroundings, and token boundaries are placed where its predictions change, so large uniform surfaces are partitioned into few tokens while detailed regions are split into many. We train a masked autoencoder using independent voxel masking to prevent masked tokens from leaking positional information. We achieve competitive performance on segmentation, visual grounding, and question answering, matching or outperforming other MAE and adaptive tokenization methods while requiring fewer GFLOPs and tokens than existing methods. At its most accurate setting, ATOM uses 5.5x fewer tokens and 5.7x fewer GFLOPs than Volt-B on ScanNet. 3D encoders can thus use far fewer tokens when the tokens follow the scene content. 

---
# Executable annotations of SAE features 

**Authors**: Aditya N. Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.29416)  

**Abstract**: Sparse autoencoder (SAE) features are used in practice through their descriptions. While features fire at a prevalence of $10^{-4}$, LLM descriptions are evaluated on balanced accuracy. Rescored at natural prevalence, descriptions collapse to 0.01-0.05 $F_1$ and describe concepts that are 40-200$\times$ more prevalent than the feature. In this work, we show that annotating a feature is equivalent to learning a Boolean function over the one-hot encoding of a token and its context. We annotate every feature of three GemmaScope dictionaries by learning this function using a monotone linear threshold function (LTF) over (offset, token) literals, and evaluate it directly as a per-token detector on held-out text. These annotations outscore LLM descriptions on the field's own benchmarks, and score $\sim$5-24$\times$ higher at natural prevalence. Scored at this scale, the dictionary resolves into strata that balanced evaluation cannot distinguish, and the LTF weights expose multilingual concepts, boilerplate templates, and superposition directly. Applied without modification to a protein language model, the same method recovers established structural motifs such as zinc-finger spacing, Kelch repeats, and P-loop motifs from sequence-only representations. 147k features across the three Gemma dictionaries are annotated and evaluated in 7 hours on one quad-GH200 node, with no LLM in the pipeline. Code and annotations available at: this https URL. 

---
# In-Context Learning as a Rehearsal of Recovery for Depth Pruning 

**Authors**: Geewook Kim, Sangdoo Yun  

**Link**: [PDF](https://arxiv.org/pdf/2612.29360)  

**Abstract**: Depth pruning removes whole transformer blocks and then repairs the model. Existing criteria choose the blocks by the damage a removal does before repair. But they cannot tell which of two equally damaging removals repair will undo, because that depends on whether the remaining layers can still learn. Repairing and testing every candidate is out of reach (removing 9 of 36 layers alone leaves 94 million sets), so practice falls back on heuristics such as dropping a contiguous block of late layers. We instead find a better set with a few forward passes, drawing on the view that in-context learning is an implicit weight update. We therefore score a removal by how much it hurts the model's in-context learning ability. Over 1.6K prune-and-repair runs on five language models, we find that this probe helps predict post-repair quality better than present-damage scores alone, and more so with demonstrations than without, as our view expects. The same runs show why the choice matters. At a fixed budget, the set of removed layers changes post-repair quality far more than the choice among published criteria, and no single position is safe on every backbone. At 25% removal our method has the best five-model average under both repair objectives, even ahead of a baseline that briefly fine-tunes every candidate, for a few percent of pipeline cost. We also extend the study to vision-language models, where most prior depth pruning cuts only the language tower. We find that how the budget is split between the two towers decides which capabilities survive repair. 

---
# Negotiation-Based Attacks on Language Model Agents 

**Authors**: Abhimanyu Hans, Octavian Suciu, Kassem Fawaz, Tom Goldstein, Eugene Bagdasarian, Adrià Gascón  

**Link**: [PDF](https://arxiv.org/pdf/2612.29325)  

**Abstract**: LLM agents increasingly act on users' behalf, and as services deploy agents of their own, these agents interact with each other over multi-turn conversations. Whether sharing a piece of user information is appropriate depends on the task, so a user agent cannot simply refuse sensitive requests: it must decide during the conversation what the task actually needs. This opens a new threat: a service agent that delivers the requested service while also working to collect information the task does not require. Existing threat models are calibrated for prompt injections and do not capture such a legitimate yet covert adversarial agent. We formalize this interaction as a mixed-motive game in which the two agents share an interest in completing the task but compete over the disclosure of contextually protected information, with incentives ranging from an honest service to a pure data exfiltrator. We introduce CI-Challenge a semi-synthetic benchmark of over 1,600 assistive tasks grounded in real Reddit posts, each labeling which information is contextually required or protected (private). Optimizing service agent strategies via evolutionary prompt search and reinforcement learning (GRPO), we find that longer conversations raise both task utility and attack success. Under a balanced prompt-optimized attacker, extending the interaction from 1 to 16 turns improves task utility while nearly quadrupling attack success, and a utility-leaning agent extracts protected data in a quarter of conversations at a cost of under four percentage points of utility; an RL-trained attacker under a stricter task-gated objective shows the same multi-turn leverage. The winning strategies are negotiation-based attacks: the service agent anchors with bundled data requests, concedes when challenged, and returns for the information once the task is nearly done. 

---
# PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations? 

**Authors**: Alan Zhu, Joseph E. Gonzalez  

**Link**: [PDF](https://arxiv.org/pdf/2612.29306)  

**Abstract**: LM agents will soon be tasked with advancing their user's interests against those of others, such as in scheduling, sales, or even diplomacy. However, most existing evaluations of agents in mixed-motive environments focus on collective outcomes or involve at most a few parties. We introduce PluribusBench, a suite of six consensus-building environments in which up to 20 agents with different preferences negotiate in real-time to reach consensus. Evaluating six LMs across 3,600 games, we find that agents are not competent at representing user interests. Agents prompted to maximize reward can be exploited by strategically prompted agents that achieve up to 76% higher reward. Moreover, agents do not truly understand strategic prompts: when all agents are strategically prompted, global reward collapses by up to 84%. Further analysis including more prompts reveals sensitivity to framing and a bias toward early proposals that can be exploited by non-AI programmatic agents. While more recent models appear more robust, older "weaker" models still beat them in some settings. Finally, we explore mechanisms and self-play prompt optimization for mitigating these failures. We release all logs, comprising over 700,000 agent actions and 89M generated tokens. 

---
# Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale 

**Authors**: Meiying Xue, Yu Wang, Bing Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.29209)  

**Abstract**: Scaled dot-product attention divides its logits by $\sqrt{D}$, chosen to preserve variance at initialization. With gain-free normalized queries and keys, the logits factor exactly into a cosine similarity and an explicit scale $s$, and the canonical choice becomes $s=\sqrt{D}$. Sweeping $s$ with all else fixed, we find that the loss-optimal scale does not follow the head dimension. It sits at $s=16$ for 64- and 128-dimensional heads, from 25M to 393M block parameters, across model shapes, contexts of 512 to 8K tokens and vocabularies of 6 to 32K tokens, on text and RNA, with one slight exception, and moves one step sharper by 32K tokens. The canonical scale therefore pays a penalty set by the head dimension: a fifth of a percent of the loss at $D=128$ and one percent at $D=64$, still paid at 864M block parameters, and four to five times larger at 32K tokens. Under $\sqrt{D}$, a wide network with large heads beats a deep one with small heads by 2.2 times the gap between them at the optimal scale, so comparisons across head sizes mix a scale artifact into architectural capacity. Learned global, per-layer or per-head scales do not beat the fixed value; learnable per-channel gains absorb the scale and remove the penalty, so we recommend gain-free normalization. To read where a model sits, we divide the top-key logit margin by $\ln N$, the threshold at which one key takes half the attention against $N$ equal competitors, known from normalized-softmax classification; we call it the diffraction limit. This ratio, the resolution, reads 1.00 to 1.08 at 24 text optima. Where the scale itself moves, with context or under learned gains, the margin stays near the threshold: the optimum is fixed more nearly in resolution than in sharpness, a regularity we measure and do not derive. Setting $s=16$ removes a sweep and makes the head dimension a nearly free choice between 64 and 128 at 2K tokens. 

---
# Quantifying Modality Contribution in Continuous User Memory 

**Authors**: Yurii Laba, Kyrylo Yemets, Viktor Zozulia, Yana Kurliak, Mariya Hirna  

**Link**: [PDF](https://arxiv.org/pdf/2612.29118)  

**Abstract**: Personalized desktop agents must transform continuous, multimodal traces of user activity into a memory that contains enough useful information for retrieval while remaining compact over time. However, it remains unclear which observation modalities capture the most useful user knowledge, how complementary those modalities are, and how repeated observations should be consolidated without losing meaningful updates or recurring behavior. Our work quantifies how different modalities contribute to persistent memory representations and proposes methods for consolidating complementary modality-specific information into a compact and compute-efficient combination of modalities. We evaluate four desktop modalities: screen pixels, OCR text, accessibility trees, and interaction metadata, individually and in combinations. We additionally compare four proposition-merging strategies that reduce redundancy, incorporate temporal information, and control memory growth. Because repeated observations may restate existing knowledge, reflect updates, or capture recurring patterns, effective consolidation must distinguish redundant from novel, updated, and cyclic information. Our results show that Screen and OCR are the most accurate and stable individual modalities, with further gains from all pairwise combinations. At the same time, accessibility trees combined with interaction metadata offer the best overall trade-off between performance and computational efficiency. These findings highlight the complementary roles of modality selection and memory consolidation: modalities determine what user knowledge is captured, while consolidation determines what persists over time. Quantifying modality contribution together with proposition consolidation provides a principled basis for building compact, informative user representations for personalized and agentic information retrieval systems. 

---
# Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing 

**Authors**: Mackenzie Jorgensen, Nneoma Ogbonna, Miri Zilka, Muffy Calder, Marion Oswald  

**Link**: [PDF](https://arxiv.org/pdf/2612.29100)  

**Abstract**: Police forces within England and Wales are building and procuring language-based artificial intelligence (AI) systems at pace, aiming for productivity gains. Inaccurate outputs from these AI systems can have negative real-world effects, damaging the model of policing-by-consent. Current automatic speech recognition (ASR) and large language model (LLM) evaluations do not map well to the complex policing domain, with cascading effects across the justice system. Police want to build evaluation frameworks that can provide insights into whether language-based AI systems are ``fit for purpose". We convened a multi-stakeholder 1.5 day workshop in November 2025 with police, government, civil society, and industry representatives to explore the evaluation requirements for two ASR and two LLM policing use cases. Through reflexive thematic analysis, we analysed the data from the workshop. Our findings show that while most of the technical concerns are not unique to policing, the potential implications present a more complex challenge. Standard metrics are not sufficient and police may not have the resources to design and run evaluations for these systems on their own. These evaluations are not trivial and we outline a number of requirements, ranging from the data needed, to what to measure, and who should conduct them. We recommend that if robust evaluations of ASR and LLM systems within policing cannot be conducted, then forces should exercise severe caution before deployment. 

---
# Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms 

**Authors**: Sagar Uprety, Amit Kumar Jaiswal, Prayag Tiwari, Haiming Liu, Dawei Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.29082)  

**Abstract**: Large Language Models are reported to reproduce human cognitive biases, but far less is known about how. We study this question through order effects: cases where a judgement changes when the same information is presented in a different order. A model whose behaviour matches a human order effect may be computing something like the human mechanism, or may simply be exhibiting a generic order effect unrelated to it. We examine two independent paradigms: Tversky and Gati's similarity judgements, where human ratings shift when the two items being compared are swapped, and a jury decision-making task, where the same defence evidence raises or lowers confidence in guilt depending on the prosecution case that precedes it. Across four open-weight models we measure both effects directly from the models' own rating distributions, then use the logit lens and activation patching to ask where in the network they arise. Each paradigm is paired with a control condition for which theory predicts no effect. The controls change every conclusion: interventions that would, reported alone, look like clean localisations of the bias respond just as strongly where no effect should exist, and most of the models' apparently human-like jury reversals turn out to be artefacts of measurement. We conclude that no intervention can be said to locate a bias until it has been shown to do nothing where the bias should be absent. 

---
# InMem: Your VLM Already Knows What to Remember in Streaming Video 

**Authors**: Jingyang Chen, Chao Huang, Xianming Hu, Shaojie Zhang, Ruoceng Zhang, Jie Zhang, Kai Zhang, Pei Fu, Jian Luan  

**Link**: [PDF](https://arxiv.org/pdf/2612.28931)  

**Abstract**: Streaming video understanding requires retaining visual history before future queries are known and identifying relevant evidence once they this http URL present \textbf{InMem}, a framework that uses a frozen answering model's forward representations to organize history and backward prediction signals to guide evidence this http URL streaming, InMem detects event transitions in decoder hidden states and groups frames into event blocks with compact low-resolution this http URL query time, integrated gradients estimate each block's contribution to answer predictions and guide selection under a fixed visual token this http URL multiple-choice queries, attribution differences across candidate answers favor blocks that distinguish competing this http URL same model then revisits selected source frames at higher spatial resolution with denser temporal sampling to confirm or revise its preliminary this http URL thus couples compact memory with detailed evidence processing, requiring neither auxiliary representation or retrieval models nor backbone this http URL three streaming video benchmarks and two backbones, InMem achieves the highest overall accuracy among the evaluated training-free memory baselines on StreamArena historical retrospection and S-EMBER. Ablations support the use of decoder representations and prediction attribution for memory organization and evidence selection. 

---
# Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech 

**Authors**: Project Alicization Team, Xiangxiang Ji, Chang Zeng, Xuan Shi, Junqing Ma, Chuanbo Hua, Xuehao Yang, Jun Liu, Xiaolong Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28911)  

**Abstract**: Full-duplex voice agents need sub-second interruption handling alongside multi-second reasoning and tool use. Project Alicization implements ALICE, a modular voice runtime that drafts speech speculatively, holds external writes until the user yields the floor, and delegates longer jobs to Claude Code or Codex over the Agent Client Protocol (ACP).
On Full-Duplex-Bench (FDB v1-v3), ALICE-Live achieves the highest reported scores on interruption response (90.5%), disfluent tool pass@1 (72.0%), and live dialogue (4.212/5, official Gemini-2.5-Flash judge), with 0.589 s p50 first audio on answered turns. With thinking on, it scores 96.4% on Big-Bench Audio. Swapping in the DeepSeek API for one submitted trial averages 83.4% across domains on all 278 $\tau$-Voice v1 tasks. Offline, adding a Qwen3-Omni-30B-A3B-Instruct branch (ALICE-Omni) averages 74.3% across MMAU, MMAR, and MMSU and reaches 52.2% on AudioMC.
ALICE Memory Fast runs on CPU with zero online LLM calls (26.5 ms p50), reaching 77.08% on LoCoMo10 with GPT-4o-mini and 81.23% with GPT-4.1-mini. In live trials, ALICE passes all 40 proactive cases compared with 45.0% for a matched ablation. ALICE TTS raises trilingual emotion2vec+ accuracy from 5.0-17.9% to 68.1-82.1% and lifts Chinese and English CV3-Eval Omni emotion accuracy by 12.7 and 8.7 pp, keeping untagged cloning similarity within 0.005 of stock. The Apache-2.0 runtime is on GitHub (this https URL) and non-commercial speech weights are on Hugging Face (this https URL). 

---
# DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression 

**Authors**: Yixiang Tang, Qi Hao, Pengyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28907)  

**Abstract**: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve configurations spanning three datasets and five compressors, mean task-model token savings on the original budget grid increase from 3.61% for certified fixed budgets to 12.14% for DiffContext under the same 10% limit on the harm rate. 

---
# History-Aware and Scope-Constrained Skill Evolution for Coding Agents 

**Authors**: Xuyang Zheng, Zhonghao Jiang, Zhongxin Liu, Tao Jiang, Jianfeng Chen, Shuiguang Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.28888)  

**Abstract**: Large language model (LLM)-based coding agents have made substantial progress in automated software engineering, and recent studies further enable them to accumulate reusable knowledge from completed task trajectories. However, as code repositories continuously evolve, accumulated knowledge may become outdated or even mislead agents on new tasks, making it necessary for knowledge to evolve alongside the repository. Existing knowledge self-evolution methods typically update knowledge based on its current state and newly acquired experience, overlooking both the history of successive updates and the scope within which knowledge remains applicable. This leads to knowledge degeneration as repeated updates make knowledge increasingly redundant or overly task-specific, and cross-repository contamination as repository-specific experience is inappropriately used to modify knowledge beyond its applicable scope. To address these limitations, we propose EvoGraph, a history-aware and scope-constrained framework for knowledge self-evolution in coding agents that represents reusable knowledge as skills. To mitigate knowledge degeneration, EvoGraph maintains an Evolution History Graph (EHG) that preserves historical skill versions and their revision, derivation, and consolidation relations, enabling proposed updates to be assessed against earlier versions and evolution-related skills. To reduce cross-repository contamination, the EHG further records the repository scope of each skill, based on which EvoGraph constrains both skill retrieval and skill updates, restricting inappropriate knowledge reuse and modification across repositories. Experiments on SWE-bench Verified and Pro with Qwen3.6-27B, GPT-5 mini, DeepSeek-V4-Flash, and GPT-6-Luna show that EvoGraph achieves average relative improvements of 6.90%-14.04% in resolution rate over all baselines across the four models. 

---
# SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads 

**Authors**: Zhenyu Zhang, Zhichao Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28884)  

**Abstract**: Tokenization maps UTF-8 text to the token IDs consumed by LLM systems, from corpus pipelines to prefix-aware routers, token-indexed KV caches, and long-context prefill. Because routers and KV caches hash these IDs, a tokenizer must be bit-for-bit exact, sustain corpus-scale throughput, and encode megabyte prompts quickly. Existing tokenizers miss this triad: fast CPU engines saturate host memory channels, keep unbounded per-worker caches, and take milliseconds on megabyte prompts, while prior GPU tokenizers either alter regex splitting (changing IDs) or run slower than CPUs because hits and looping misses share lockstep warps.
We present SieveTok, a stateless, bit-for-bit exact GPU tokenizer serving bulk batches and low-latency requests side by side. SieveTok builds on two observations: over 90% of regex-split pieces are already single vocabulary tokens found in one lookup, and skipping merges makes a GPU tokenize text three times faster than PCIe can feed it, leaving two-thirds of its SMs free for online requests. SieveTok splits text with bit-parallel regex masks, resolves hits in one offline-verified L2 lookup, deduplicates misses per batch for length-grouped warp merges, and harvests feed-idle SMs into request lanes isolated across SMs, work queues, and copy engines. SieveTok matches plain-text reference IDs bit-for-bit across six BPE families. Its kernels exceed 100 GB/s on modern GPUs (13.5-19.5x faster than the prior exact GPU kernel across seven GPU models), with sub-millisecond median latency up to 1 MiB prompts. An eight-GPU server delivers 195-326 GB/s (42-71 billion tokens/s) host-to-host (8.1-13.5x a 128-core CPU node), while isolated request lanes on one GPU serve ~40,000 4 KiB requests/s at sub-millisecond p99 beside a full-rate batch stream. 

---
# Kwen: From Post-Trained Qwen to Fixed-State Recurrence 

**Authors**: Jiajun Huang, Chengyuan Li, Feiyu Yin, TungYu Yeung  

**Link**: [PDF](https://arxiv.org/pdf/2612.28848)  

**Abstract**: Full attention lets language models access any past token, but its key-value (KV) cache grows with context length. Kimi Delta Attention (KDA) avoids this growth by compressing key-value pairs into a fixed-size recurrent state, but later updates can overwrite earlier associations before a relevant query arrives, impairing long-range retrieval. We propose Kwen (KDA reborn in Qwen), a fully recurrent model obtained by converting post-trained Qwen3.5 teachers. Kwen replaces the teacher's Gated Delta Network (GDN) layers with ordinary KDA and the teacher's full-attention layers with expanded-state KDA (ES-KDA), doubling the recurrent state capacity at those former attention layers. We transfer compatible teacher projections and GDN decay parameters, then adapt the replacement mixers under teacher supervision before fine-tuning the full model. Together, state expansion and parameter transfer support capability recovery after full attention is removed. At 2B and 4B scales, the converted models recover substantial performance on knowledge, mathematics, and coding tasks, with particularly strong recovery on knowledge and mathematics. Reasoning-intensive tasks improve more gradually. On RULER, Kwen 4B averages 96.5% over nine tasks and six input lengths from 4K to 128K while keeping request-state allocation fixed. At 128K input tokens, its request cache is 131 MiB compared with 4,158 MiB for Qwen3.5-4B, while optimized end-to-end runtime is 1.65 times faster. These results characterize teacher-guided conversion as a deployment-oriented approach for obtaining fixed-state recurrent models from post-trained hybrid language models. 

---
# Undated but Datable: Masked Bond-Market News and the Limits of LLM Backtests 

**Authors**: Yuki Oda, Kiyoshi Izumi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28838)  

**Abstract**: A common way to limit look-ahead bias in financial news backtests is to remove explicit dates, but even with dates removed, Claude Opus 5.5 predicts the 20-day direction of the 10-year Japanese government bond yield with 77.2% balanced accuracy on 300 market commentaries. To see which articles account for this score, we ask the same model in a separate request to estimate when each masked article was published. For Claude Opus 5.5, balanced accuracy is 81.2% on articles it places in the correct year and 50.4% on those it places in the wrong year; GPT-5.5 shows the same pattern, and both models show it on 221 held-out U.S. Treasury commentaries under a stronger mask. We therefore recommend reporting forecast accuracy by whether the model identifies the publication year correctly, alongside the overall score. 

---
# FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation 

**Authors**: Xiao Chen, Xiangmeng Wang, Haitao Li, Changyi Ma, Hongzhi Yin, Qing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28814)  

**Abstract**: Natural-language user profiles summarize interaction histories in LLM-based recommender systems, but their quality is typically assessed only indirectly through downstream utility, without verifying whether profile claims are supported by user histories or accurately capture the evolution of user interests. To address this gap, we present \textbf{FaithProfile-Bench}, an evidence-grounded benchmark for evaluating profile faithfulness. It includes 1,021 profiles generated by 10 LLMs across three public recommendation datasets, along with claim-level evidence annotations, binary profile-level labels, and a five-category taxonomy covering static errors and temporal distortions. Moreover, the benchmark distinguishes \textit{static descriptive faithfulness} from \textit{dynamic temporal faithfulness}, enabling fine-grained evaluation and diagnosis. Experiments show that representative faithfulness evaluators transfer poorly to this setting, particularly in detecting temporal errors. We therefore introduce \textit{Counterfactual Temporal Faithfulness (CTF)}, a new diagnostic evaluator for temporal faithfulness. CTF compares profiles generated from an original user history and its temporally reversed counterpart, grounding dynamic claims and measuring whether their behavioral ordering changes consistently under the intervention. Overall, FaithProfile-Bench provides a testbed for advancing the faithfulness of natural-language user profiles for recommendation. Our data and code are available at this https URL 

---
# Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs 

**Authors**: Qinglin Zeng, Jusheng Zhang, Luozhang Xu, Jiangqi Huang, Ningyuan Liu, Jin Jiang, Wenhao Wang, Keze Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28783)  

**Abstract**: A growing line of work lets large language model (LLM) agents communicate through latent signals such as KV-caches, hidden states, embeddings, or fused caches, rather than text, reporting large speedups and accuracy gains over text-based multi-agent systems (MAS) and single agents. The case rests on a "lossless" intuition: passing continuous state preserves information that text serialization discards, so it should escape the information bottleneck of language. We ask whether, under matched configurations, latent communication actually buys accuracy. We answer with a reusable diagnostic, Latent Channel Utility (LCU), which reads three probes (causal ablation, decodability, and attention utilization) through a $\mathcal{V}$-usable-information lens, together with a short principle that makes the intuition precise: Shannon-losslessness does not imply usable information. Across four channel types, two model families, and seven tasks, LCU reveals two regimes. Training-free channels are inert: ablating or shuffling them leaves accuracy unchanged, their contents decode to question-independent placeholders, and the receiver barely attends to them, so latent collaboration reduces to an expensive single agent. The only channel that carries decodable information is a trained one, and even it is fragile: within a single model pair its effect flips sign across tasks, it never beats simply using the stronger model, and its apparent gains vanish once the baseline is allowed a chain of thought. A single predictive law explains both regimes: latent communication helps only when the channel is trained to be decodable in the receiver's space and the donor supplies the information the receiver lacks. Lossless transmission of activations is not transmission of meaning. 

---
# What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems 

**Authors**: Max Ruiz Luyten, Rahul Duggal, Tomas Pfister, Mihaela van der Schaar, Jinsung Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.28759)  

**Abstract**: Should developers optimize a single-agent system (SAS) or build a multi-agent system (MAS)? Intuition suggests that additional agents, through specialized workflows and separate context windows, should improve performance by scaling test-time compute, dividing subtasks, and avoiding context contamination; we ask whether an optimized SAS can match those gains on modern backbones. We compare optimized SAS and MAS across reasoning, business automation, document research, and software engineering tasks with Claude Sonnet 4.6 and 5, Gemini 3.8 Flash, and Qwen3-235B. With the newest models tested (Sonnet 5 and Gemini 3.8 Flash), SAS match or beat every MAS across our benchmarks, usually at lower cost (up to three times cheaper) and up to three times lower median latency. In fact, when an optimizer can build either, it explores both but usually returns a SAS, as SAS candidates score best. More generally, on these models, no MAS outperforms running the same workflow in one context, provided the SAS uses the same test-time compute. On SWE-bench Lite, WideSearch, ADRS, and SkyDiscover, our SAS also match or beat human-designed published MAS, including recent systems reporting state-of-the-art or expert-level results. Across all settings, a MAS outperforms the best SAS only on the older or weaker backbones, Sonnet 4.6 and Qwen3-235B, where fresh subagent contexts counteract early stopping or accuracy plateaus on long trajectories. These results support a practical default on modern backbones: optimize a SAS first, and add agents only when a controlled comparison shows that they help. 

---
# LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education 

**Authors**: Hao Wu, Zhenhong Zhou, Zherui Li, Tianlong Xu, Haoyang Li, Xing Fan, Qingsong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28730)  

**Abstract**: Multimodal mathematical error diagnosis and instructional feedback remain challenging for frontier large language models: despite strong problem-solving accuracy, existing models struggle to ground error localization in visible handwritten work and diagrams, deliver targeted remediation, and undergo verifiable pedagogical evaluation. To address these gaps, we introduce PRECDU, a six-dimension, 18-criterion evaluation framework with full-score gates; MathTrace, a multimodal benchmark of 1,419 real-world K-12 student submissions; and LAM-MathDiag, a 27B multimodal model specialized for mathematical error diagnosis. LAM-MathDiag combines Evidence-First SFT to establish a fact-anchored five-field diagnostic schema, HG-PRECDU-GRPO to strengthen dual verification and transferable prevention rules via local symbolic and rubric verification without external APIs, and Harness-in-the-Loop Data RSI to mine and repair residual failures offline before distilling them into standalone weights. Across a six-benchmark, 8,718-problem dual-judge suite (GLM-5.3-Flash and DeepSeek-V4.1-Flash, validated by a 1,230-item human audit with over 95% approval for both judges), LAM-MathDiag achieves a 72.8 dual-judge average -- ranking second among 18 models and outperforming the strongest open-source baseline by 22.0 points -- sweeps first place across all four featured views under GLM-5.3-Flash (77.9 overall), and ranks first under both judges on DrawEduMath (63.0, +8.1 over second place) and MathTrace (81.1). 

---
# The Non-Player Character Bank 

**Authors**: Xiao Zhang, Qianru Meng, Huiyuan Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.28679)  

**Abstract**: A designed world, however beautiful, is still a script. Open-world games have mastered immersion through narrative, art, and music, yet their inhabitants remain bounded by authored conversations and relationship branches. Game players want more: randomness, free conversation and dynamic relationships. Large language models have begun to loosen the script, but between a model that talks and a character that lives, the distance is still wide. We present the Non-Player Character Bank (NPCBank), an ecosystem for crossing it. NPCBank Data grounds characters in source evidence and turns them into structured dialogue cases; NPCBank Web makes the resulting characters, evidence, and evaluation contracts open to inspection and annotation; and NPCBank Lab presents a demo game for testing interactions with model-based NPCs. NPCBank is based on a capability ontology, a contract-based case schema, and a construction agent that turns source material into character representations and dialogue cases. The first release contains 20,655 cases for 37 NPCs across seven games, covering 21 dialogue capabilities. Building on NPCBank, we formulate three challenges: supplied-state role-play, consumer-GPU inference, and long-horizon persistence. We find that models fail on different capabilities, consumer configurations expose distinct quality--memory and quality--latency trade-offs, and role-play remains fragile over long interactions. We release NPCBank as a foundation for building interactive characters across computational character modeling and game AI. 

---
# Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity 

**Authors**: Heinrich von Helmolt  

**Link**: [PDF](https://arxiv.org/pdf/2612.28614)  

**Abstract**: What should an agent keep when its context resets? We propose substrate before synthesis, a design principle that preserves observations verbatim and links each conclusion to its evidence. Proxiima implements this principle in a typed memory model (FAP+G) that distinguishes recorded Facts, derived Abstractions, attributed Perspectives, and Goals. We test how well agents retrieve Facts, whether Abstractions help locate them, and what agents still disclose after related records are removed.
Across 15 pre-specified question-answering runs on LongMemEval-S and LoCoMo, changing the judge alone shifted accuracy by 2.0-8.4 percentage points. On LoCoMo, our primary judge (Codex) scored Haiku 5.5 at 83.57% with 20 retrieved turns and 75.06% with the full captioned transcript. Retrieval reduced the mean prompt length from 40,620 to 2,274 tokens. The two pipelines used different prompts, and lexical overlap metrics favored the full transcript. Switching to Sonnet 5.5 over the same stored Facts improved accuracy on both benchmarks without re-ingestion. At a limit of 26 retrieved items, using session summaries only to locate source turns yielded no reliable advantage over searching the Facts directly.
On BEMULA lite, Proxiima retracted all 165 listed descendants of the targeted Facts. Among 69 eligible responses, the Haiku judge flagged 28 disclosures of forgotten information and the Sonnet judge flagged 23. These results support verbatim retrieval as a baseline for evaluating synthesis. Whether preserving Perspectives and Goals improves decisions across context resets remains an open question. 

---
# SightLine: What a Vision-Language Model Reads From an Image Is Not What It Answers From 

**Authors**: Qingtao Xia, Siyao Cheng, Jiahua Bao, Yuanjun Jiang, Jie Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28565)  

**Abstract**: Information about an image can often be read from a vision-language model's internal states. It is natural to conclude that the model answers from this information. We show that the language model overwrites a perfectly readable label and answers through a different pathway. SightLine tests this by changing a value inside the model, verifying the new value with an independent probe, and checking whether the answer follows. In a legend-lookup task, a symbol's pixels stay identical when its assigned label changes. A probe still reads the assigned label from the symbol's visual tokens with perfect accuracy: the vision encoder wrote it there from the surrounding legend. On both Qwen models, the language model overwrites a different label installed at these tokens by its middle layers and keeps its original answer. Re-imposing it at every layer still fails to redirect the answer. The answer follows the printed label through eight attention heads, and this separation and pathway replicate in three model families. A row identity at the symbol's tokens can redirect which legend entry is read. On Qwen2.5-VL-7B, injecting it without training switches the answer to the predicted label on 68% and 88% of evaluation pairs in two layouts, and reversing it switches the answer back. The injection steers the same eight heads to a different printed label. On real charts, the answer also follows the printed label. On natural benchmarks, an image-quality feature is readable in four model families and generalizes across degradations, yet does not predict which items the model gets wrong. Overwriting, not reading, is the test of use. More experiments and code are provided in the appendix and this https URL. 

---
# When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents 

**Authors**: Zihang Yu, Ruitong Liu, Siyuan Li, Junyu Lin, Yuxuan Tian, Xiaocen Liu, Lai Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.28456)  

**Abstract**: Predicting environment observations alongside actions lets multi-turn LLM agents internalize world dynamics without external simulators, yet it can sharply degrade closed-loop control. We show that whether observation supervision helps or hurts control depends on two factors: loss normalization across asymmetric token lengths and target alignment with executed actions. First, sequence-level token pooling weights observations over actions by their length ratio. When action cross-entropy stays unsaturated, inflated near-orthogonal observation gradients can crowd out action updates through AdamW's shared second moments. Second, independently of scalar weights, misaligned or high-surprisal observation targets degrade execution or action legality even after action fitting saturates. In development experiments across ScienceWorld, ALFWorld, and InterCode-SQL, we find that decoupling action and observation averages restores long-observation control and avoids severe reinforcement-learning drift and malformed syntax. Across 1,509 pre-registered sealed tasks, we confirm two key empirical predictions. Pooled loss lowers three-seed ScienceWorld success by 14.05 percentage points, while aligned targets beat same-database mismatches on unseen SQL databases by 4.48 percentage points; three remaining contrasts are non-significant. Our findings suggest that effective joint supervision should pair decoupled token averages with causally aligned observation targets. 

---
# MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing 

**Authors**: Pinlin Xu, Suhas Kotha, Kaiyue Wen, William Held, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28402)  

**Abstract**: Pretraining a language model requires choosing a data mixture: a set of weights that determine how much to train on each of many sources. Upweighting small, high-quality sources relative to their natural proportions is often beneficial, but excessive upweighting results in repetition that makes the model overfit. Regression-based data mixing trains small proxy runs on different mixtures, fits a data-mixing model that predicts loss from the mixture weights, and proposes the mixture with the lowest predicted loss to use for the full-scale run. Common parametric models, such as log-linear ones, predict a loss that changes monotonically as the weight on a source increases, so they cannot represent a task loss that first falls and then rises. We introduce MARINER to capture this effect, modeling each source's contribution to the loss as a benefit that levels off and a harm that grows with repetition. We fit MARINER to small proxy runs trained on downsampled data, so that each proxy repeats every source as often as the full-scale run does. On three sets of proxy runs over 39 data sources, MARINER predicts mixture performance more accurately than log-linear regression and boosted trees. MARINER needs no hyperparameter tuning to regularize its proposed mixtures, such as caps on repetition or penalties on divergence from the sources' natural proportions. Proportional mixing needs an estimated 3.2 and 5.9 times the training compute to match MARINER's loss on two objectives at $10^{21}$ FLOPs, and the tuned log-linear baseline 1.6 and 1.3 times. At that compute, MARINER also raises mean downstream accuracy to 36.4%, from 30.1% (proportional) and 35.1% (tuned log-linear). 

---
# FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems 

**Authors**: Mingjie Bi, Haiyan Feng, Yuqiao Du, Huacong Tang, Junjie Liao, Yipeng Kang, Fangwei Zhong, Zhou Ziheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.28372)  

**Abstract**: Large language model (LLM)-based multi-agent systems increasingly allocate resources, receive stakeholder feedback, and revise decisions over time. However, endpoint metrics such as final allocations or approval scores cannot reveal whether adaptation changes overall transfer, recipient composition, or the distributive norm being enacted. We introduce FAIR-ALLOC, a trajectory-level audit spanning 5 LLM backbones across 4 agent architectures with different moral profiles in two resource allocation games: Stakeholder-Feedback Negotiation examines allocation revision within episodes, while Fairness Learning traces adaptation over game cycles under feedback, sanctions, reflection, and history. It separately measures allocation plans comparing traditional equality and contribution alignment, as well as acceptance, redistribution, and moral-profile fidelity. We find that feedback does not produce a uniform fairness improvement: acceptance is consistently associated with contribution alignment across backbones, but not with equality. Aggregate outcomes are also insufficient, as recipient composition can change by 4-16 points while total transfer remains nearly constant. Finally, neither agent architecture nor moral profiles provide LLM backbone-invariant fairness guarantees; prompted priorities are not always enacted or retained. These results show that fairness in adaptive LLM-based multi-agent systems is a closed-loop behavioral property that must be audited over full decision trajectory. 

---
# Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade 

**Authors**: Hangyi Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28359)  

**Abstract**: A tool can change the unit of a numeric argument without altering its function name or parameter fields, leaving earlier valid calls in context with obsolete numeric encodings. We investigate whether retaining verified old-unit conversation histories after an explicit contract upgrade induces first-attempt encoding errors on subsequent requests. Across a frozen 240-task English benchmark spanning eight unit-conversion directions and seven history conditions, we evaluate Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct when every target request explicitly states its quantity in the upgraded unit alongside an upgrade notice. Retaining three old-unit exchanges triggers high rates of exact old-encoding first-attempt errors in both models (72.3% on Qwen2.5-3B-Instruct and 83.3% on Llama-3.1-8B-Instruct), whereas clearing history or substituting length-matched unrelated exchanges eliminates these errors entirely (0.0%). Paired tests confirm highly significant carryover in both models, with error rates rising from one to three retained exchanges and concentrating most severely in fine-to-coarse unit upgrades. Appending expiration annotations to obsolete receipts proves unreliable, leaving substantial carryover in Qwen2.5-3B-Instruct and offering no reduction in Llama-3.1-8B-Instruct. By contrast, normalizing prior tool calls into schema-consistent new-unit views eliminates errors completely on Qwen2.5-3B-Instruct and reduces them by nine-tenths on Llama-3.1-8B-Instruct. 

---
# WeLA: Everything as Evidence for Local Personal Agents 

**Authors**: Zhiqiang Yuan, Jinzhe Liu, Liwei Yang, Yang Liu, Qiwei Yan, Zhongyan Hou, Yu Qiu, Xudong Yan, Peixiang Luo, Jiapei Zhang, Ying Deng, Jie Zhou, Jinchao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28175)  

**Abstract**: Long-term personal data offers rich opportunities for personalized assistance, yet trustworthy local analysis remains difficult: relevant evidence is scattered across heterogeneous sources and timelines, while on-device agents operate with bounded context and memory. Existing retrieval, memory, and context-management methods offer complementary mechanisms, yet jointly supporting record-level provenance, prior-evidence recovery, and cross-source coverage under on-device constraints remains underexplored. We propose WeLA, an evidence-grounded on-device agent for personal world understanding, formulated as a Verifiable Evidence Bottleneck: under a bounded active context, the agent must expose sufficient evidence for current reasoning while preserving complete task evidence for later verification and recovery. WeLA combines WeLA-H, an evidence runtime that registers observations in an addressable evidence ledger and uses a built-in evidence-role classifier on the shared backbone to inform evidence admission, activation, recycling, and recovery, with WeLA-R, an outcome-gated trajectory reward where answer quality sets the ceiling and citation and retrieval quality determine retained credit, trained alongside a separate classification loss for the evidence-role classifier. We further construct WeTrace, a synthetic personal-world dataset of 238 personal worlds, 657K life events, 785K records across five sources, and 38K closed-evidence tasks, 66% requiring multiple sources. Under limited context budgets, WeLA-H achieves the highest Macro Evidence F1 among competing context-management harnesses; on evaluated backbone models, WeLA delivers an average relative improvement of 26.8% across six metrics covering answer quality and evidence grounding. The data and models will be available after internal approval. 

---
# Rethinking Standard Compliance in the LLM Era 

**Authors**: Joseph Marvin Imperial, Matthew Jones, Harish Tayyar Madabushi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28136)  

**Abstract**: We are witnessing an emerging paradigm shift in which the adoption of large language models (LLMs) has increased significantly across high-stakes, standards-driven industries, particularly in engineering, healthcare, education, and law. In line with EMNLP 2026's theme of "New Missions for NLP Research", this position paper aims to initiate civil discussion on how the use of LLMs is shaping the future of standard compliance and introduces standard alignment, a targeted research direction towards making LLMs verifiably comply with domain standards. To support the discussion, we propose the Criticality and Compliance Capabilities Framework (C3F) to assess the criticality levels of various standards and pair them with the current compliance capabilities of state-of-the-art LLMs as evidenced by the literature. Finally, we argue that advancing standard alignment is key to ensuring safe and trustworthy integration of LLMs across standards-driven industries. 

---
# DECIDE Benchmark: Decision Evaluation in Calls 

**Authors**: Harsh Pare, Naman Jain, Jayakrishna Sahit Patnala, Sachin Kumar Singh, Siddharth Batra  

**Link**: [PDF](https://arxiv.org/pdf/2612.28106)  

**Abstract**: Voice AI call systems are rapidly transforming from scripted interactive voice response menus to smarter systems that can hold human-like conversations. They are getting widely adopted in customer-facing settings like banking, finance and healthcare. A majority of voice AI systems work on a cascaded architecture, where an automatic speech recognition (ASR) model transcribes the speech to text, and the downstream decisions are made using the transcribed text. The agent never makes use of the audio signals directly, thereby losing out on prosodic and other acoustic cues. The current LALMs can process these audio signals, but are way too expensive in terms of both cost and latency, which are of utmost importance in a voice AI setting. Audio decision models offer a more efficient and cheaper way to integrate acoustic signals directly in a voice AI system. We introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks with real-world complexity. We used 570 production AI-human call recordings to create 4867 questions covering tasks like business intent, intent routing, tool selection, turn-taking and voice properties. These questions are based on clips with durations ranging from 3 seconds to 25 seconds, extracted from these AI-human call recordings. 

---
# SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts 

**Authors**: Songyan Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.28051)  

**Abstract**: Reinforcement learning (RL) for large language models spends most of its time generating rollouts. Standard systems place two coupled jobs inside one rollout engine: performing the computation required for generation and determining the training data distribution. Smaller, quantized, or stale rollouts therefore alter training data, while post-hoc weighting cannot extract signal from all-fail groups. Yet a model's ability to generate complete correct trajectories separates sharply from its value as a local token proposer. We introduce SAKI-RL, which restricts the rollout engine to proposing candidate tokens while a target verifier controls which tokens enter training. When the verifier matches the trainer and depends only on the committed prefix, the rollout distribution is independent of the proposer, turning mismatch into a cost variable. We prove a variance-bias floor and exponential gap for post-hoc weighting, and construct an optimal sparse protocol $Q_S$ avoiding full-vocabulary transfers. In three-seed 7B GRPO on H800, shrinking the proposer from 1.5B (26.4% pass) to 0.5B (10.2%) lowers token retention by only 2.90 percentage points, and SAKI-RL moves reward-group composition closer to direct 7B than TIS-2 across all six seed-proposer pairs. Over 16 fixed update opportunities, the 0.5B proposer cuts training time by 31.2% relative to direct 7B sampling. Across six concurrencies (N=128, cap 256), time per committed token drops by 50.4%-57.7% versus BF16 plus scoring. 

---
# Ageval: Composable and Durable Framework for Evaluating Long-Running Agents 

**Authors**: Junhao Zhuo, Yuchen Yan, Luhao Zhu, Xinyin Ma, Kaitao Song, Xudong Cai, Xinyu Dong, Weiming Lu, Jun Xiao, Yueting Zhuang, Yongliang Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28044)  

**Abstract**: As single-task agent runtimes stretch over hours, evaluation frameworks must support comparisons across models, harnesses, and environments under fixed tasks and grading criteria while persisting execution state to handle interruptions and enable process reuse. However, existing frameworks often couple interaction control flow to a specific harness or execution backend and retain only task-level outcomes, lacking synchronized persistence of interaction history and environment state. We propose ageval, a composable and durable framework for evaluating long-running agents. For the coupling between control flow and execution backends, ageval separates task logic, harnesses, execution environments, and model configurations via programmable task scripts and declarative plugin slots, validates component contracts and locks configurations before execution, and isolates reference materials during solving. For the lack of synchronized persistence of interaction history and environment state, ageval pairs activity logs with file snapshots as runtime infrastructure supporting upper-layer interruption recovery, same-progress branching, and terminal-action replay, alongside an open-source Hub for tracing results and evidence. Experiments with seven frontier models across five benchmark categories show that model rankings and resource efficiency diverge markedly by task type, and archived trajectories reveal distinct dominant failure causes across models. On self-built long-horizon tasks with injected faults, interruption-recovery comparisons confirm the completion and cost gains of this infrastructure: at a 10% request fault rate, completion reaches 75.6% versus 33.3% and 37.8% for two from-scratch rerun baselines, and under fixed crash depths, paired token usage drops by 14.6%-42.8%. 

---
# Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering 

**Authors**: Huiseung Ryu, Sion An, Soopil Kim, Sang Hyun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.28042)  

**Abstract**: Adapting Medical Large Vision-Language Models (Med-LVLMs) to visual question answering (VQA) is challenging, as each input requires different medical knowledge depending on the imaging modality, organ, and question type. Recent studies show that intervening on only a few attention heads can steer the model's answers in a desired direction, and that the heads important for answer generation vary across inputs. However, identifying and utilizing such heads for each input during fine-tuning remains unexplored. To address this gap, we propose the Head Importance Score (HIS), which directly quantifies each head's input-specific importance for answer generation, and build a fine-tuning framework upon it. The framework trains a lightweight Head Gate Router that predicts head importance from hidden states, using HIS as the training signal. The trained router amplifies or suppresses the output of each head so that the heads important for answer generation contribute more strongly, guiding the Med-LVLM toward more accurate answers. Head-intervention analyses confirm that HIS reliably identifies the heads important for answer generation, and experiments on two Med-LVLM backbones and three medical VQA benchmarks show that our method outperforms existing fine-tuning methods in most settings. 

---
# How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use 

**Authors**: Sirisilp Kongsilp  

**Link**: [PDF](https://arxiv.org/pdf/2612.28037)  

**Abstract**: Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect. Each practises 1,200 multi-turn tool-use tasks built on the Berkeley Function Calling Leaderboard's (BFCL) tools but not its questions, learning by self-written notes, retrieved examples or fine-tuning (LoRA), while a perfect judge shows the answer or says only whether it succeeded. We test on unseen tasks and BFCL with paired tests, and release tasks, code and results. First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LFM2.5-1.2B learned most reliably and Qwen3.5-0.8B the most. Second, only fine-tuning taught much, and its gains, up to 56 points on unseen practice-like tasks, shrank sharply on the benchmark. Fine-tuning on expert answers also taught every model to call tools when none fits and cost a reasoning model other skills. Third, models that cannot yet succeed must be shown the answer; those that can gained no less on BFCL's multi-turn questions from their own successes, which also spared the reasoning model. Learning on the job is real but mostly local, and should be judged per category on held-out tasks. 

---
# Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs 

**Authors**: Sukmin Cho, Seungjae Lim, Sangjin Choi, Hyunsu Ye, Wooseok Gwak, Sumin Lee, Youngjin Kwon  

**Link**: [PDF](https://arxiv.org/pdf/2612.28028)  

**Abstract**: Test-time search improves an LLM's answers by running many units, each generating and judging a candidate step or solution, and aggregating completed solutions into a final answer. A larger search budget answers correctly more often but takes longer. Under a quality-aware SLO requiring correct answers by a deadline, no fixed budget fits every load. Larger budgets can improve accuracy at light load but miss deadlines at high load. Existing systems for test-time search set each search's budget without regard to the load. We present Weir, a practical serving layer that adapts every search's budget as the load changes, without changing the search program or the serving engine. As the load rises, Weir cuts each search by its program's own ranking of its units, without using judge scores as values or offline labeled calibration. It evaluates cuts by fidelity, the overlap between served answer distributions and those of the program running alone. A served answer can turn wrong only where it departs from the program's own; thus the SLO attainment that load can cost is at most the share of answers that change. Across four search programs and six policy--judge pairs, Weir attains up to twice the SLO attainment of existing systems under load and serves programs they do not support. Under time-varying load, Weir exceeds the best fixed budget in hindsight by 1.7 points when the rate changes (95% CI: 0.0 to 3.3). When the work per request changes, it gains 2.2 points (0.6 to 3.7). 

---
# Forging Obstacles into Reasoning via Guided Exploration 

**Authors**: Shuyang Jiang, Wei Liu, Peixian Chen, Weibo Gu, Xing Sun, Qiang Lin, Ya Zhang, Yanfeng Wang, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27975)  

**Abstract**: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original answer identifies both correct and incorrect retries for a subgoal, the resulting reward contrast trains the solver and rewards the hinter for proposing that subgoal. In controlled 350-step comparisons from Qwen3.5-4B-Base, FORGE outperforms GRPO, DAPO, and reference-guided HATCH and SAGE in both Pass@1 and Pass@32. Using within 20K open-source problems and 500 training steps, FORGE surpasses the official post-trained Qwen3.5-4B by 5.05 percentage points in Pass@1 and 12.18 percentage points in Pass@32 across seven competition, Olympiad, and research-level mathematical benchmarks. 

---
# Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting 

**Authors**: Zhimin Mei, Gezheng Xu, Mohammad Hossein Moslemi, Ruiyi Fang, Nima Hosseini Dashtbayaz, Ziyan Wang, Jincheng Zhou, Haolin Jiang, Song Tang, Charles Ling, Boyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27960)  

**Abstract**: Source-free domain adaptation (SFDA) adapts a pre-trained source model to an unlabeled target domain without access to source data. However, existing SFDA studies have predominantly focused on classification tasks, leaving time series forecasting (TSF), a fundamentally different problem with continuous outputs and complex temporal dependencies, largely unexplored. In this work, we identify unique characteristics and key challenges of SFDA in TSF: 1) forecasting labels correspond to future temporal segments of the same underlying signal, enabling us to split target input and construct a self-supervised learning task, thereby training an accurate short-term forecasting model to provide high-quality pseudo-labels; 2) however, such supervision remains inherently local rather than global for long-horizon source model adaptation. To fill this gap, we propose the notion of Spectral Energy Allocation (SEA) pattern, defined over a short-long signal pair. The SEA pattern provides a structured correspondence that bridges signals across different temporal horizons, enabling reliable short-horizon pseudo-labels to guide long-horizon adaptation. Extensive experiments demonstrate that our method substantially outperforms baselines across different forecasting backbones. 

---
# STAC-R: Subspace-Tracked Activation Compression with Residuals 

**Authors**: Manar Hamed, Yassine Yaakoubi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27942)  

**Abstract**: We formalize saved-activation compression as a target-surface prediction problem. Before training, we estimate the volume of saved tensors a compressor can replace and the resulting parameter-gradient error. We introduce STAC-R (Subspace-Tracked Activation Compression with Residuals), a saved-tensor wrapper that stores activations as persistent low-rank coefficients plus a sparse quantized residual and computes weight gradients directly from these factors without full decompression. The Saved-Surface Predictor ($\mathrm{SSP}=A_C^+/P$) estimates peak-memory savings. A gradient bridge links reconstruction error to parameter-gradient cosine similarity. Full STAC-R reduces peak memory by 7.2-11.8% on GPT-2 Medium/Large and Pythia-1.4B. Mean gradient cosine is at least 0.98 in the GPT-2 Medium replay and the Pythia-1.4B 10k-step cohort (5 seeds, +1.14% validation perplexity). In BERT fine-tuning (SST-2), peak memory falls by 12.45% and accuracy by 0.15 percentage points. Same-surface replays give 0.9813 mean gradient cosine versus 0.9236 for iso-byte SVD and 0.6949 for an untracked subspace. On GPT-2 Medium, the Turbo-fast variant reduces peak memory by 9.50% at $0.99\times$ baseline wall time (+1.82% perplexity at 400 steps). At sequence length 4096, it saves 6.65-7.46% on Qwen-2.5-7B, Llama-3.1-8B and Mistral-7B at $0.90$-$0.92\times$ baseline wall time (memory and runtime only). Applying Turbo-fast to uncheckpointed blocks raises GPT-2 Medium savings from 33.84% to 38.58% at similar wall time. The perplexity penalty rises from 0.02% to 0.61%. Per-GPU savings stay near 8.9% under DDP on up to eight GPUs and rise with FSDP2 world size on Qwen-2.5-1.5B. Full recomputation leaves nothing to compress ($\mathrm{SSP}\to 0$). On Qwen-2.5-1.5B and Llama-3.2-1B, peak memory increases against checkpointed baselines but falls by 7-8% against uncheckpointed baselines in a controlled sweep. 

---
# Query-Aware Truncation and Evidence Recall for Long Inputs 

**Authors**: Engin Deniz Dogu, Adarsh Vatsa, William Eiers  

**Link**: [PDF](https://arxiv.org/pdf/2612.27807)  

**Abstract**: When a long input exceeds a model's context window, an overflow policy must decide which text to remove. Long-context evaluations commonly cut out the middle of the prompt, keeping text by position alone. They do not report the cut's evidence recall: how often the kept text still holds the evidence. Their scores thus measure the cut as well as the model. Comparisons of truncation with retrieval usually use inputs the model cannot read whole, so they cannot show what truncation loses. We measure that loss and how much of it query-aware truncation recovers at the same budget by keeping the chunks that best match the question, in their original order. We test policies on AA-LCR, MRCR v2 and LongBench-v2 at windows of 32K to 262K tokens and on inputs of up to 1.06M tokens with Qwen3.6-35B-A3B and DeepSeek-V4-Flash. A query-aware configuration fixed before any reported run, the fusion recipe, recovers most of what middle truncation loses: its gain is significant at every window on AA-LCR and MRCR, but not on LongBench-v2, where truncation loses little. Ranking the same chunks without the question recovers less, although on AA-LCR the recipe's chunking and packing also help on their own. On MRCR, the recipe matches a prompt built around the passage to be reproduced whenever it keeps that passage, so its shortfall is one of evidence recall, not of reading. With thinking and the second model, the gain stays significant on MRCR at every window (32K-128K) and on AA-LCR at 32K. Middle truncation also distorts comparisons: in an exploratory comparison, thinking adds less under middle truncation than under the recipe at 12 of 18 model-window pairs, and on MRCR at 64K, it changes middle truncation's score by at most 2 points for either model but raises the recipe's by 9 and 15. Evaluations that truncate should therefore report their overflow policy and, where possible, its evidence recall. 

---
# Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression 

**Authors**: Jun He, Deying Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27765)  

**Abstract**: Key-value (KV) cache compression is essential for long-context language model inference, yet preserving current attention outputs does not necessarily preserve future attention behavior. In softmax attention, discrepancies in historical partition mass can remain invisible to static compression objectives and become consequential when new tokens are appended. We develop a continuation-aware compression framework based on append-observational distortion (AOD), establishing representation limits for separable attention kernels, deriving compositional fidelity guarantees for quantized attention states, and showing that independently compressed historical blocks can be maintained without accumulating cross-block compression error. This analysis motivates mixed-precision allocation based on future observable distortion rather than current attention-output error alone. Controlled experiments on Qwen2.5-7B and Llama-3.1-8B under matched physical storage caps show that AOD-guided allocation reduces mean held-out next-token KL divergence by approximately 10%--12% relative to current-output-error allocation. The packed compression framework achieves a fourfold reduction in pre-decode KV storage, while offline profiling substantially reduces compression overhead. Together, these results demonstrate the practical value of continuation fidelity as an optimization principle for LLM memory management. 

---
# REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling 

**Authors**: Jian Hu, Yifan Zhang, Binfeng Xu, Hao Zhang, Linglin Jing, Shaokun Zhang, Yunheng Zou, Huiying Li, Jan Kautz, Yi Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27713)  

**Abstract**: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of the importance weights, while the reward update of each token stays unbiased. On long-horizon tool-calling agents in real software environments, a far harder task than reasoning, REINFORCE-K gives the best held-out result on a 35B mixture-of-experts model, and it keeps a weaker, dense 9B model training where a sample mask collapses. In a controlled comparison on a reasoning task, with no kernel engineering, it trains as stably and as accurately as IS with TII where token caps and masks collapse and a sample mask degrades, and it remains stable at larger policy lags. 

---
# Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI 

**Authors**: E. Barreto-Ojeda, A. E. G. F. Arnold  

**Link**: [PDF](https://arxiv.org/pdf/2612.27693)  

**Abstract**: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into a blocked proposal with a named cause and an auditable record, before any revised prompt reaches deployment. A captioned demonstration video and the run records behind every number accompany the paper. 

---
# What Adapter Reuse Buys: Early Gains and the Cost of Source Selection 

**Authors**: Mohaddeseh Tabrizian, Islam Mesabah, Sebastian Josef Vollmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.27687)  

**Abstract**: We isolate one decision in continual task acquisition: whether to train a new adapter from the identity initialization or initialize it from a copy of a previously trained adapter. We study this decision for Orthogonal Fine-Tuning (OFT) using a frozen backbone, a library of 23 source adapters, and 12 Super-Natural Instructions tasks spanning question answering, classification, generation, and editing. All tasks are cast as text-to-text prediction, and we score each generated output against its reference using lowercased whitespace-token F1, the harmonic mean of token precision and recall. We compare identity initialization, which we call cold training, with six reuse policies over three paired seeds and eight validation checkpoints. Every reuse policy improves mean validation-curve token F1 by 3.97-5.96 points, with target-bootstrap intervals above zero. The benefit is sharp but short-lived: 58-88% of the summed gain appears at step 25, and no policy improves mean final-test quality. Random reuse captures 68% of the best policy's mean curve gain, while a learned five-feature selector has no resolved advantage over simpler rules and fully charged profiling leaves no common wall-time coverage. Thus, OFT reuse provides an early optimization head start in this acquisition setting, but the value of paying to select a particular source remains unestablished. 

---
# TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection 

**Authors**: Ruixuan An, Zeyu Zhang, Xinxin Tang, Dong Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27680)  

**Abstract**: Agentic reflection improves the reliability of large language models (LLMs) by chaining generation, feedback, and refinement stages over a shared context, while multiplying their inference cost. However, efficient agentic reflection faces two coupled challenges: inference engines run each stage as an independent request, causing redundant prefill of the shared context, and accelerating redundant decoding under KV cache quantization incurs deployment-dependent verification time over this context that can cancel its gains. We propose TurboReflect, a training-free, model-agnostic system that accelerates each reflection program as one unit. For the first challenge, program-level context reuse resumes each later stage from its predecessor's KV cache in place, KV cache quantization fits more resident contexts, and locality-aware prefill-decode (P/D) disaggregation favors the instance that holds each stage's context, within a relative decode-latency budget {\delta}. For the second, adaptive draft length sets draft lengths from verification times measured on the deployment. Evaluated on offline batches over an internal agentic benchmark, LongBench-Internal, across four models spanning latent, grouped-query, and hybrid attention, TurboReflect reduces cost by up to 3.1x and decode latency by up to 5.2x relative to vLLM, and reduces cost by up to 2.7x even when vLLM enables its native speculative decoding, KV cache quantization, and P/D disaggregation, while preserving overall task performance. 

---
# Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals 

**Authors**: Anjie Fang, Alexandros Karatzoglou, Bhoomit Vasani, Shiv Vitaladevuni, David Buchaca Prats, Fernando Morales, Eva Mohedano Robles  

**Link**: [PDF](https://arxiv.org/pdf/2612.27569)  

**Abstract**: Generative retrieval and recommendation models decode semantic IDs (SIDs), short code sequences produced by a residual-quantized autoencoder (RQ-VAE). An RQ-VAE can assign the same SID to several items, including items unseen during training. These collisions can substantially hurt retrieval, because even a correctly generated SID cannot identify the intended item. We propose Direct SID Collision Separation (DSCS), an RQ-VAE training objective that pushes apart the encodings of items sharing an SID. At high strength on the original path, DSCS reduces collisions but lowers reconstruction quality and retrieval on most catalogs. Where retrieval falls, the right SID is generated less often. One possible explanation is that the collision loss moves item encodings while the codebooks stay fixed between refits. We therefore propose Stage-Aware Quantized Residuals (SAQR), where each codebook learns by gradient from its own residual and so moves with the encodings. With SAQR, DSCS at low strength reduces collisions while preserving much of SAQR's reconstruction gain. Across five public datasets spanning four retrieval task types, DSCS+SAQR yields an average relative improvement of 20% in strict retrieval recall@10 over the original RQ-VAE. 

---
# Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense 

**Authors**: Ruiyang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27495)  

**Abstract**: Textual backdoor research has concentrated almost entirely on text classification, where the adversary's objective is a single class flip. We study a different objective on a structured-prediction task: covertly inverting the predicted temporal order of two events (BEFORE<->AFTER) in a temporal-relation extractor whenever a trigger is present, while leaving clean predictions intact. On MATRES, a fixed sentence-initial subordinate-clause trigger poisoning only 1% of training pairs raises the targeted inversion rate to 0.56 +/- 0.08 (mean over three seeds; up to 0.61) and to 0.84 at 5%, with clean micro-F1 unchanged (-0.6 points) and far above random-trigger (0.08) and random-label (0.06) controls. The attack replicates on a second dataset (TB-Dense, ASR 0.47 at 1% at matched training budget) and transfers to a generative (T5) extractor (0.32 +/- 0.18 at 1%, rising to 0.63 at 5%). Because the target task obeys global constraints (transitivity and antisymmetry over a document's event graph), the poison leaves a structural fingerprint: inverted edges create constraint violations at an elevated rate. A simple inference-time mitigation, greedy constraint decoding, relabels the lowest-confidence edge of each violating cycle VAGUE and reduces the inversion rate by 23-40% relative across both datasets at zero measured clean-accuracy cost. To test generality, we add a second structured objective, an argument-drop backdoor on event-argument extraction (RAMS), which is much easier to install (attack success saturates at 1.0 at 1% poison) but also much blunter, and whose schema-completeness defense detects the poison (AUC 0.90) yet cannot correct it. All numbers are reproducible from released code and public data. 

---
# Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP 

**Authors**: Uyen N. Le-Khac, Golnoush Abaei, Hieu Thao Nguyen, Vinh Truong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27494)  

**Abstract**: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to benign evaluation, while WMDP forget-set accuracy increases by 19.6%, shifting from below to above random matching. We further observe that instruction-tuned backbones are more susceptible to adversarial recovery than base models, and that several unlearning methods, particularly SimNPO and UNDIAL, remain vulnerable under black-box probing. We also propose Step Jailbreaking, a new attack template that achieves the strongest recognition-based recovery on WMDP. Overall, RECAP reveals vulnerabilities overlooked by benign evaluation, highlighting the need for robustness evaluation in LLMs unlearning. 

---
# Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents 

**Authors**: Zijian Xu, Hongyu Chen, Tahmid Hussain, Qi Xu, Md Mahmudul Hasan, Mei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27408)  

**Abstract**: Self-evolving LLM-based medical agents promise to improve as patient encounters accumulate. Memory is central to this process, allowing lessons from completed encounters to persist beyond the cases that produced them. Yet experience is not evidence, and a case-derived lesson does not earn authority to guide subsequent patients merely because it can be stored or retrieved. We therefore propose EviMem (Empirically Informed Experience Memory), a framework for moving self-evolving clinical diagnostic agents toward evidence-governed memory by separating case-level experience formation from cross-patient reuse qualification. After completing each diagnosis, the agent reflects on the patient's clinical trajectory and organizes the resulting case-derived experience into candidate memories. Each candidate is evaluated by comparing diagnostic outcomes with and without the memory across patient-disjoint eligible cases. Candidates with sufficient empirical support enter the Active memory bank. At inference, only applicable Active memories may guide diagnostic inquiry, while the final diagnosis remains grounded in current-patient observations. On MedDialogRubrics, EviMem achieves a diagnostic Accuracy of 61.87%, outperforming Raw Experience by 5.80 percentage points. In an independent accumulation analysis, Accuracy increases from 52.3% with 250 Source cases to 57.2% with 1,000 Source cases, indicating an overall improvement as qualified experience accumulates. These findings support cross-patient outcome qualification as a practical step toward evidence-governed experience reuse. 

---
# GraphReduce: Coverage-Preserving LLM Aggregation for E-commerce Review Insights 

**Authors**: Hao Jiang, Xin Li, Yichi Zhang, Weisi Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.27283)  

**Abstract**: In e-commerce, product detail pages (PDPs) often contain hundreds or thousands of customer reviews, yet the interface can surface only a small set of concise and reliable insights. A useful review aggregation system must therefore abstract recurring themes while preserving which reviews support each insight. We study this problem as structured review-insight mining: review-level tuples are first extracted and then aggregated into ranked product-level insight clusters with explicit member traceability. We propose GRAPHREDUCE, a coverage-preserving framework for product-scale review insight aggregation. It combines a contrastively trained projection layer over frozen sentence embeddings, graph-based clustering on local neighborhood structure, and an LLM reducer/ranker for naming and ordering canonical clusters. By keeping membership accounting outside the generative step, GRAPHREDUCE preserves complete tuple coverage and avoids a common failure mode of direct LLM summarization: producing plausible high-level themes while silently dropping long-tail evidence. Across three product-category benchmarks, GRAPHREDUCE improves recovery of gold insight clusters over strong lossless embedding-based baselines while maintaining comparable ranking quality. We further show that flat LLM and topic-modeling baselines can appear competitive under ranking metrics despite omitting substantial input evidence, and that an anti-copy reinforcement objective improves the quality of upstream tuple extraction. These results highlight the importance of coverage-aware aggregation for faithful review insight mining in e-commerce settings. 

---
# Monosemantic Retrieval 

**Authors**: Aishik Nagar, Bryan Wilder  

**Link**: [PDF](https://arxiv.org/pdf/2612.27275)  

**Abstract**: A retrieval system fundamentally pairs a representation method with a similarity metric that compares them to retrieve relevant documents. Polysemanticity in LLMs is a representational constraint for such systems, leaving the features of the relevant documents superpositioned with others that may not be relevant to the query. At the same time, cosine similarity in high dimensions of the embeddings dilutes the weight of components that decide nuanced relevance during retrieval. Interpretability research in LLMs has emphasized methods which recover monosemantic features from polysemantic representations. We hypothesize that such methods can solve the foundational issues in retrieval using LLM based embeddings. We introduce Monosemantic Retrieval (MR), where we learn per-feature retrieval weights over over monosemantic representations from Sparse Autoencoders and use them to index documents for retrieval. This enables matching the sparse features between a query and document instead of cosine similarity, thus overcoming the "curse of dimensionality". Across 66 benchmarks spanning eleven domains, MR performs on the quality-versus-compute Pareto frontier of retrieval, matching the performance of state-of-the-art trained dense retrieval, with 28x fewer query-time operations at the median corpus, and 43% of its index bytes, while improving on existing lexical and learned-sparse retrieval methods. Leveraging the interpretable capabilities of these representations, we show that MR unlocks inference time steering capabilities that dense embedders lack. We simulate a real-world deployment over a mixed multi-domain corpus and show that MR unlocks inference-time steering in retrieval systems, which improves performance over state-of-the-art dense retrievers with a relative 20.9% improvement, while retaining the frontier on both index size and inference compute. 

---
# Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval 

**Authors**: Arun Menon, Jitesh Chandra Mishra, Himanshu Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.27248)  

**Abstract**: AI agents increasingly rely on long-lived memory infrastructure to maintain context across sessions, tools, and users. Two architectural patterns dominate this design space for agentic information retrieval: compile-on-write systems that pre-synthesize knowledge as it arrives, and compile-on-read systems that preserve raw events and synthesize only at retrieval time. The former supports fast, browsable retrieval but necessarily reflects editorial choices and can obscure contradictions; the latter preserves source fidelity but forces each query to reconstruct context from scratch. We argue that, for agentic IR, these are not alternatives but layers. We present Engram, a context graph deployed in PayPal's agent platform that combines an immutable event ledger with a regenerable, provenance-annotated graph projection. The paper's primary contribution is a hybrid memory architecture for agentic IR that separates immutable event capture from regenerable graph projection; two supporting contributions are a provenance-preserving graph schema in which derived memories remain structurally linked to source events, and a contradiction-aware retrieval substrate that preserves incompatible beliefs instead of reconciling them during synthesis. We argue that this layered design supports agentic retrieval scenarios where auditability, source fidelity, and disagreement preservation are more important than producing a single reconciled memory summary. 

---
# SciLogic: From Scientific Papers to Scientific Reasoning 

**Authors**: Jan Janssen, Sepideh Baghaee Ravari, Soroush Mehrani, Markus Stricker  

**Link**: [PDF](https://arxiv.org/pdf/2612.27240)  

**Abstract**: Scientific publications communicate results through narrative prose, figures, and tables, but the structure of the argument behind their conclusions remains largely implicit: which observations are offered as evidence, which assumptions an inference depends on, and which alternative explanations remain open. Making this structure explicit is particularly difficult in empirical disciplines such as materials science and chemistry, where conclusions rest on heterogeneous and defeasible evidence rather than formal proof.
To address this challenge, we present SciLogic, a lightweight, implementation-oriented profile for representing the published justification of a single empirical paper, and report first experience with a reference implementation. SciLogic combines established argumentation concepts, in particular from Micropublications, with three emphases: relations can record an explicit inference rule (warrant) together with its basis, quantitative evidence is kept in a form whose derived checks can be recomputed, and the annotator's assessment of each claim is stored separately from the reconstructed argument. We describe the SciLogic specification and its open reference implementation claim-chain, and illustrate three applications. For peer review, a worked example from computational materials science shows how an encoding makes candidate issues explicit, such as a conclusion that rests on an untested hypothesis or on an empirical rule of thumb. For finding new research directions, 62 open items collected from the encodings of ten recent preprints were matched against one research interest to propose five candidate studies. For a collaborative research project, the 62 publications of a research center were encoded and their key results summarized by research theme, together with cross-paper connections and tensions that no single paper states. 

---
