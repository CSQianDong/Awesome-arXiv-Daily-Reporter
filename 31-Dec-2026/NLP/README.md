# Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results 

**Authors**: Zhen Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49090)  

**Abstract**: Language models are increasingly used to check scientific papers. When a model reports that it has checked a results table and found nothing wrong, how much is that worth? We test 14 current models on 240 fabricated and 120 genuine results tables. In each fabricated table we planted flaws of a known kind and kept everything else consistent. Models solve 70.8% of the items in which the numbers contradict each other. They solve 5.4% of those in which every number is possible but the table as a whole is too regular for independent experiments, for example because one column equals another plus a constant. The same items are missed by almost all models. A checklist that names each kind of flaw raises this score only to 25.4%, and it changes what models say when they miss one. When models accept a table in which one row or column was derived from others, they state in 78% of cases that no such relation exists, mostly without showing any comparison. They say the same about 83% of the genuine tables that they accept. A clean report from a language model therefore does not show that the data are real. We release the items, all model answers, and code that scores answers and verifies every label. 

---
# CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models 

**Authors**: Keyi Li, Ziao Xiao, Yufei Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.49068)  

**Abstract**: Continuous diffusion and flow language models (CDLMs) achieve strong reasoning, coding, and instruction-following performance through iterative bidirectional refinement. However, in blockwise generation, waiting for each block to finish all $T$ refinement steps before starting the next limits decoding speed, while shortcuts that skip steps or alter the sampler can compromise generation quality. We find that a block's interim predicted token sequence often matches its final output well before step $T$, even as its continuous state continues to evolve. We propose a training-free, algorithmically lossless cross-block self-speculative trajectory pipeline, CD-Spec, that uses these interim predictions as provisional prefixes to advance the active block and a cascade of future blocks together in one packed forward pass. For models where earlier blocks influence later ones solely through committed discrete tokens, confirming provisional prefixes lets downstream blocks directly retain their completed steps along native serial trajectories. When interim predictions shift, mid-flight hot-swap redirects downstream blocks to the updated prefix, while a bounded Vault caches detached trajectories and restores them if an earlier prefix recurs. To avoid wide-block compute saturation, a marginal-cost gate limits speculative depth using profiled GPU step latency. Across six configurations of four models from three families (Lafa, LLaCO, and Sigma) and four benchmarks, our pipeline achieves $1.50\times$--$4.94\times$ average decoding speedup without altering the native sampling rule. 

---
# Concept Trajectories for Auditing Undesirable Behavior in Long-Form Generation 

**Authors**: Xuemin Yu, Ankur Garg, A.B. Siddique, Samira Ebrahimi Kahou, Hassan Sajjad  

**Link**: [PDF](https://arxiv.org/pdf/2612.49062)  

**Abstract**: Large language models (LLMs) can exhibit undesirable behaviors during long-form generation, yet it remains difficult to audit how behavior-associated signals unfold over the response. Most existing evaluations for undesirable behavior operate at the output level and provide limited evidence about when behavior-associated latent states appear and which internal concepts contribute to the behavior. We introduce CTA, a framework that provides audit evidence for long-form generation through concept trajectories. CTA maps word hidden states to a concept dictionary, scores local concept patterns, and converts each response into a latent behavior curve. High-score regions identify spans where behavior-associated concepts are sustained, and the concepts provide interpretable audit evidence. Across long-form safety and toxic compliance tasks, CTA discovers latent concepts, reveals distinct trajectory patterns, and provides more useful audit evidence than hidden-state probe baselines in six of seven settings. 

---
# How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration 

**Authors**: Beining Xu, Qiang Ma, Jiahao Yuan, Sichen Wang, Chengxi Kuang, Yixin Yang, Zhiyuan Wang, Kaidi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49050)  

**Abstract**: Language model services can retry difficult requests with a larger model. Because a retry can spoil a correct answer, the service must decide how far to proceed down a ranked list. Operators often compare spending caps and prices before committing, yet a risk guarantee for each setting can fail after selection. Calibrating a single penalty for all settings protects this comparison but can discourage profitable retries. We introduce Select, a framework that separates conformal calibration from spending. We first calibrate a baseline policy, Surface, on exchangeable batches to control the probability that any recommendation fails to cover its cost or match a fallback that replaces only known errors. Since purchases share outcomes, we can propagate gain bounds to lengths the baseline never chooses. Select maximizes predicted net utility over certified lengths while preserving Surface's joint failure event. We characterize how retaining more calibration records changes the set of valid decisions and derive the exact range of gains on the extra calls. In paired replays of 12,937 prompts across nine datasets, Select raised mean net utility from 1.19 to 2.59 while increasing mean calls from 4.15 to 9.27 at the largest cap and a price of 0.20 correct answers per call. When we checked all caps and prices jointly, both policies offered a failing choice on exactly the same 5\% of batches. 

---
# Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions 

**Authors**: Zihan Chen, Di Zhu, Zixuan Li, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.49042)  

**Abstract**: AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often people do. This accounts for most of their surplus of first options. Once on the menu, Claude Opus 5.6 takes the first option about as often as people. The assistant bias of simulated users looks like siding with the agent, but it is mostly a user who never walks away. Asked for probabilities instead of an answer, Opus predicts which option a person will take better than fixed answer rates do. When an agent asks several questions at once, people mostly leave or keep the menu for all of them. A user simulator should therefore decide about the menu first, mostly once for all questions asked together, and only then choose options. The probabilities also rank an agent's interruptions by how likely a different answer is. Skipping the lowest-ranked quarter keeps 91% (developers) and 85% (general users) of those with a different answer. Evaluations with simulated users should report two baselines that need no model: the first-option rule and fixed answer rates. 

---
# Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions 

**Authors**: Anthonio Oladimeji Gabriel, Dimeji Olawuyi, Oloruntoba Ajayi, Temilola Aderemi  

**Link**: [PDF](https://arxiv.org/pdf/2612.49036)  

**Abstract**: Interpretability methods can identify the parts of a language model that a behaviour depends on, and parameter-efficient methods can change a model by training a small number of weights. Together they suggest a "locate, then repair" strategy: find the parts that a task needs, then edit only those. We tested whether this strategy outperforms the same edit placed at random. Using two small open base models, Qwen2.5-1.5B and SmolLM2-1.7B, and four-option questions from the MedQA medical licensing examination dataset, we pre-registered every hypothesis, decision rule and stopping rule before any edit was trained. Layers were located by mean-ablation and confirmed on held-out MedQA and MedMCQA questions. Reversible low-rank edits were then trained on the located weight matrix using 300 labelled questions and compared with identical edits at randomly chosen layers, against a measured noise floor of about two accuracy points. Localization did not find a concentrated set of layers: the three most important layers carried 42% of the ablation effect in Qwen2.5-1.5B and 27% in SmolLM2-1.7B. None of seven targeted edits, across two pre-registered rounds, passed the decision rule. Edits that trained raised accuracy on their own training questions from 0.43 to as much as 0.96 but left held-out accuracy within the noise. The best targeted edit gained 0.022 (95% interval -0.012 to 0.056), and in the second round a randomly placed three-layer edit gained more than the targeted one. All 22 edits were exactly reversible, and the locked test set was never used. In this setting, knowing where a task is computed did not show where to repair it, and small-data edits memorised rather than generalised wherever they were placed. Claims that localization guides model editing should be tested against random placement of the same edit and against a stated noise floor. 

---
# Reprise: Adapting Post-Trained Reasoning Language Models for Looping 

**Authors**: Miles Williams, Rui Li, Young D. Kwon, Stylianos I. Venieris  

**Link**: [PDF](https://arxiv.org/pdf/2612.48999)  

**Abstract**: Looping offers a parameter-efficient approach for scaling language models. Through repeatedly applying a range of layers in latent space, the computational depth of the model can be expanded without increasing the model size. However, prior work primarily focuses on either training looped language models from scratch or adapting pre-trained base models. Training from scratch requires enormous computational resources, while adapting base models fails to meet the performance of post-trained models. Instead, we present Reprise, a novel approach to convert existing language models into looped models. To the best of our knowledge, this is the first approach to adapt existing post-trained reasoning language models into looped models that outperform them on challenging reasoning tasks. Reprise comprises (1) Loop Residual Injection, an architectural mechanism to enable looping within existing models, and (2) Initial-policy Distillation, a training method to adapt models via distillation on their own reasoning traces. Across a diverse suite of reasoning benchmarks, our approach improves average accuracy by 10.5 points over Qwen3-0.6B and 5.0 points over Qwen3-1.7B. 

---
# When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks 

**Authors**: Yiming Liu, Ziyue Zhang, Kepeng Zhou, Xin Yu, Chongle Pan, Jie Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48948)  

**Abstract**: Tool-using agents often take a second look at a proposed action before it executes, but end-to-end evaluations do not show when this check helps or what it should show. We separate the two questions in controlled experiments with five open-weight models on the Berkeley Function Calling Leaderboard (BFCL) and $\tau$-bench, randomizing when a look happens and varying what it shows. A look helps before the first error and far less after it, but finding the wrong calls is not enough. On BFCL, a look that adds no information at exactly those calls raises task success by 3 points, whereas replacing them with correct ones raises it by 39. When the environment would reject a call, showing its error message in advance helps, but when a wrong call would run without error, none of the deployable cues we tested helps reliably across models. A check built from these findings raises Qwen3-8B's BFCL success from 18.1% to 39.3%. Without any modification, the same check also raises the official score on ToolSandbox and on two of the three $\tau^2$-bench domains, although the gain on retail is not reliable. This suggests that tools should explain their rejections and allow trial runs, and that checks should be judged by where they look and what they show. 

---
# Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts 

**Authors**: William Watson, Nicole Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.48925)  

**Abstract**: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle gap on test trajectories, respectively, outperforming the best heuristic by 19.3, 1.6, and 23.2 points and the best Gemini rater by 14.1, 2.9, and 79.6 points. SAVOR gatekeeps when most arrivals are noise and curates when nearly every memory is evidence, while deciding in 8-12 ms on CPU. 

---
# ArtEmotion-28: A 28-Language Benchmark for Culture-Dependent Emotion in Vision and Language 

**Authors**: Ibrahim Said Ahmad, Youssef Mohamed, Idris Abdulmumin, Shamsuddeen Hassan Muhammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.48866)  

**Abstract**: Vision-language systems for emotion are typically built and evaluated on the assumption that an image evokes the same feelings in every culture. However, the same painting can be received positively by all of its English annotators and by none of its Swahili ones, so models trained predominantly on Western annotations risk misreading emotion for much of the world's population. In this work, we introduce ArtEmotion-28, a benchmark that tests this assumption with emotional responses to the same paintings from native speakers of 28 languages, most of them African and Asian. We use ArtEmotion-28 to evaluate models across several settings through three tasks: (i) classifying the emotion expressed in a caption, with and without the painting; (ii) predicting how a painting's emotional reception shifts from one language to another; and (iii) predicting each language's reception from the image alone. Our experimental results, spanning baselines from frozen encoders to fine-tuned and zero-shot vision-language models, show that the image is difficult to exploit. Fusion improves weak text-only models but not fine-tuned ones, and image features shared across languages capture almost none of the cross-language contrast that language-specific features recover. Zero-shot vision-language models benefit most from the painting, yet remain far below a character n-gram classifier; moreover, when prompted to respond as a typical speaker of a given language, they reproduce almost none of the differences between languages. 

---
# Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think 

**Authors**: Arina Bazukina, Shirokikh Polina, Georgy Mamarin, Egor Surkov, Andrey Savochkin, Aleksei Shestov, Egor Shvetsov  

**Link**: [PDF](https://arxiv.org/pdf/2612.48837)  

**Abstract**: We demonstrate that randomly initialized encoders can outperform self-supervised pretrained models across five data domains, spanning vision, language, tabular data, time series, and event sequences. The extent to which self-supervised learning (SSL) improves downstream performance depends on the task, encoder architecture, and pretraining objective. Even when pretraining is beneficial, the gains are often modest. We further investigate what makes random representations competitive, examining the roles of feature dimensionality, task complexity, and architectural design. We find that random features are particularly competitive in classification tasks with few classes. However, their limitations become apparent when prediction requires capturing relationships within or between inputs, as illustrated by grammatical acceptability judgments and natural language inference. We also find that skip connections can substantially improve downstream performance at initialization. Controlled experiments further demonstrate how SSL can reduce the accessibility of task-relevant features and how skip connections can mitigate this effect. Finally, we show that neither SSL loss nor effective rank reliably identifies the best checkpoint for downstream tasks. Taken together, our findings suggest that the search for the best representation should begin at epoch zero. 

---
# Beyond Prompt Activations: Steering Language Models with Completion Trajectories 

**Authors**: Zimeng Wang, Christos Thrampoulidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.48826)  

**Abstract**: Supervised activation steering controls a language model post hoc by adding to its hidden states a concept direction learned from labeled training data. While standard methods learn from input prompts labeled by whether they invoke the concept, we study learning directions from matched concept-expressing and neutral model completions, which expose how the target behavior is expressed during generation. We find that learning concept directions from completions consistently outperforms prompt supervision across both linear difference-in-means and nonlinear Recursive Feature Machines (RFMs). Building on this, we introduce Completion RFM, which applies RFMs to completion trajectories, and two variants for context-dependent control that learn a steering controller either on top of a frozen Completion RFM direction or jointly with it. We present our methods and the baselines in a unified way and evaluate them on Llama-3.1-8B-Instruct, Llama-3.3-70B-Instruct (4-bit), and Qwen2.5-7B-Instruct across 90 persona, fear, and expert concepts, confirming higher judge scores for completion supervision in most settings. 

---
# SkyCUA: Towards Real-Time Computer-Use Agents 

**Authors**: Yuhan Guo, Pengfei Wang, Qiankun Shi, Feng Ji, Wang Qi, Yidong He, Sicong Xie, Guannan Zhang, Xin Jin, Wenjun Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.48821)  

**Abstract**: Computer-use agents rely on vision-language models to map screenshots to actions. Generating a reasoning trace before every click delays execution. We introduce SkyCUA, a dual-speed framework that learns direct action prediction while preserving explicit reasoning on a shared frozen backbone. First, learned thinking slots and structured heads let a fast policy predict clicks in one forward pass. Second, we distill a slow teacher's pre-action hidden state into the fast action slot so the fast policy can act without generating a rationale. Third, fast-slow collaboration routes difficult steps to the frozen model to act and leave a short plan for subsequent fast steps. SkyCUA reduces response times on reactive tasks and in real-time games. Across desktop, web, and mobile web tasks, it consistently reduces inference time and outperforms native reasoning on most multi-step benchmarks. 

---
# SLTC: A Provenance-Labelled Corpus of Sri Lankan Tamil and an Analysis of Variety Bias in Tamil Web Data 

**Authors**: Luxshan Thavarasa, Krishnakumar Lainitha, Sivasuthan Sukumar, Piratheepan Mathivathanan, Jubeerathan Thevakumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.48813)  

**Abstract**: Tamil is an official language in Sri Lanka, Singapore and Tamil Nadu, India, but most Tamil resources are built from Indian text, and large corpora give both Sri Lankan and Indian Tamil one language code. We call this the Indian-Tamil default. To measure it, we present SLTC, a corpus of Sri Lankan Tamil with 295.9M words from 119 sources. It covers regional, community and Sri Lankan Tamil diaspora news, and parliamentary, official, religious and heritage text, and records each document's source. We report three findings. First, Sri Lankan and diaspora sites supply 9-12% of Tamil words in three multilingual web corpora (FineWeb2, HPLT v2, GlotCC), close to Sri Lanka's speaker share, yet none labels this text. Second, quality filters, which discard text that a reference language model finds unusual, remove Sri Lankan news 3.0-5.6 times as often as Indian news when we re-implement them with 4-gram reference models. Third, in news writing the two varieties differ modestly overall. The difference is near-categorical for most words that name shared referents, such as police and hospital, and in four families of conventions: loan spelling, word-initial vowels, formal vocabulary and grammatical markers. A classifier separates the varieties on unseen outlets after names, institutions and these words are masked (macro-F1 0.97), although a topic effect is not ruled out. We release our corpus, SLTC, with a tokenizer, a spell checker and a word completer trained on it. 

---
# Can the Confidence of a Small Model Be Trusted? Comparing Confidence Estimators for Closed-Book QA 

**Authors**: Robert Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.48809)  

**Abstract**: Small open language models are increasingly used on laptops and smartphones, where there is often no larger model or search engine to verify an answer, so knowing when to trust one is important. This study determines whether the confidence that a small model reports, or that can be calculated from it, is informative enough to separate correct closed-book answers from incorrect ones. It uses three sizes of Qwen3.5 (2B, 4B, 9B), run locally, and 952 held-out TriviaQA questions. Verbalized confidence, the baseline, was compared with two token-probability scores and with sampling agreement across ten samples using exact-string, whole-word containment, and Natural Language Inference (NLI) matching, along with Platt scaling, isotonic regression, and a logistic-regression combiner. Verbalized confidence was nearly uninformative, because the models answered "95" or "100" on almost every question. Expected Calibration Error (ECE) ranged from 0.37 to 0.68 and the area under the ROC curve (AUROC) was only 0.59 to 0.67. Sequence probability and sampling agreement were far better calibrated, with ECE of about 0.04 to 0.10 and AUROC of about 0.82 to 0.89 at every model size. Accepting only the most confident half of the answers raised 4B accuracy from 46.7% to between 76.7% and 77.9%, and 9B accuracy from 60.3% to between 86.8% and 91.2% depending on the score. NLI-based matching repaired the surface-form failures of exact matching; however, it was not significantly better than whole-word containment, which needs no extra model. Recalibration largely fixed the calibration error of verbalized confidence but not its ranking. Platt scaling made the already well-calibrated agreement scores worse, while isotonic regression was roughly neutral for them. Sampling agreement with whole-word containment produced the lowest raw ECE at every model size, at no extra cost, which makes it the recommended default. 

---
# Listen Deep, Speak Fast: Folding Looped Language Models for Full-Duplex Spoken Dialogue 

**Authors**: Shuxin Zhuang, Wenpeng Zhang, Changyi Ma, Runsheng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48807)  

**Abstract**: Full-duplex spoken dialogue models enable natural, real-time interaction but still struggle with complex reasoning tasks. Looped language models offer a promising way to deepen latent reasoning through repeated computation over shared layers. However, applying them to real-time spoken dialogue introduces substantial latency. We observe that the latency cost of additional loops is asymmetric between listening and speaking. While incoming audio embeddings can be processed in parallel within each chunk, autoregressive decoding incurs the cost of every loop for each generated token. Yet simply reducing loop depth during speaking leads to a severe loss of reasoning accuracy. Motivated by this observation, we propose DuplexLoop, an asymmetric loop folding framework that preserves deep iterative reasoning during listening while accelerating autoregressive decoding. DuplexLoop introduces Fold-LoRA to compress multi-loop computation into fewer speaking passes while reusing deep audio key-value states, and fused replay to restore full-depth dialogue history across turns. Across 1.4B and 2.6B backbones, single-loop and two-loop folding accelerate per-token decoding by approximately $4\times$ and $2\times$, respectively, while maintaining turn-taking behavior close to that of native four-loop inference. Single-loop folding more than halves the chunk-arrival time to first audio and keeps in-domain reasoning accuracy within 4.4 percentage points of native four-loop inference, whereas two-loop folding narrows this gap to within 0.4 percentage points. Under tight latency budgets, single-loop folding even outperforms four-loop inference on Spoken GSM8K. 

---
# Language or Register? Disentangling Failures of LLM Toxicity Moderation in Tamil 

**Authors**: Mohana Ramnath, Srividhya Asuvathraman, Jyotiraditya Cheemakurthi, Avisha Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.48804)  

**Abstract**: A content moderation model can fail in two distinct ways: overlooking harmful content in a low-resource language and falsely flagging harmless colloquial speech. Yet existing evaluations rarely disentangle language from register. We manually curate a parallel Tamil-English dataset of 12,160 two-turn conversations across seven toxic categories. Toxicity, language, and register are independently varied across matched English and Tamil versions, in formal and colloquial registers, so the effects of language and register can be estimated separately. Zero-shot evaluation results with eight general-purpose large language models reveal distinct failure modes: Tamil reduces toxicity recall by 15.6 percentage points on average across seven models, while colloquial register increases false positives on non-toxic conversations for six of them. Ageism and transphobia have the highest miss rates (20% each, averaged over models and language-register conditions), reaching 45% for Tamil-colloquial transphobia. Misogyny-related non-toxic conversations draw the most false positives (28%). These findings reveal distinct failure modes that aggregate scores obscure, though they characterize model behavior on Tamil inputs and do not imply inherent difficulty of the language. 

---
# Do Language Models Read Earnings News Correctly? Ranking Reversals in Financial Sentiment Scores 

**Authors**: Haonan Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.48760)  

**Abstract**: Reported earnings were higher than forecast. Equivalently, the forecast was lower than reported earnings. Does a language model rank this beat above a miss under both descriptions? We evaluate six models on 3,600 synthetic sentences. When the subject changes from reported earnings to the forecast, the ranking under a news prompt reverses in 152 of 160 short comparisons for ChronoBERT and all 160 for ChronoGPT. Yet a model can respond correctly to which quantity is higher and still reverse the ranking. Gemma 2 9B ranks 314 of 320 pairs correctly when the comparative word is held fixed. An exact decomposition shows how a stronger preference for words such as higher can outweigh this response. In an exploratory test, one estimated offset restores both rankings for Gemma's news prompt in 157 of 160 cases with the name and template jointly held out. On a separate numerical panel, the unadjusted score ranks all 100 earnings-per-share comparisons correctly in both orders. The results expose a risk in using sentiment scores to measure earnings surprises. A high portfolio Sharpe ratio alone cannot establish that a model understands earnings news. 

---
# BVV-TKN: Corpus-Free Synthesis of Specialized Multilingual BPE Tokenizers 

**Authors**: Andrey Bochkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.48750)  

**Abstract**: Published language model tokenizers encode structural information acquired during large-scale vocabulary construction. We investigate whether this information can be reused to synthesize multilingual byte-level Byte Pair Encoding (BPE) tokenizers without access to the original training corpora or additional frequency-based tokenizer training.
We analyze 19 published tokenizer artifacts representing 13 distinct canonical byte vocabularies. Their union contains 591,902 unique byte sequences, whereas only 37,405 occur in every examined vocabulary. We show that vocabulary aggregation can eliminate intermediate sequences required for binary byte-level construction and evaluate a deterministic UTF-8 prerequisite recovery procedure.
We introduce BVV-ASM, a budget-constrained synthesis method combining normalized cross-tokenizer rank evidence, event-driven dependency scheduling, and optional script-balanced vocabulary allocation.
A specialized tokenizer containing 130,816 ordinary entries achieves 4.678 macro bytes per token on held-out Russian, English, and Chinese Wikipedia documents, compared with 4.505 for the strongest evaluated source tokenizer. This corresponds to a 3.68\% reduction in normalized token cost.
Relative to unbalanced synthesis, specialization reduces target-language token cost by 7.95\% while increasing cost by 2.08\% across forty additional languages.
We additionally construct an executable 581,816-entry BPE tokenizer from a recovered inventory of 585,741 entries, realizing 99.33\% of its candidate vocabulary. On the primary test set, ordered BPE exceeds the exact same-vocabulary minimum token count by 1.20\%.
These results demonstrate the feasibility of reusing published tokenizer structure for specialized vocabulary synthesis. 

---
# CoTs as Probabilistic Programs: A Programmatic View of Thinking Step-by-Step in Language Models 

**Authors**: Kyle Richardson, Yu Feng, Poorva Garg, Junyan Cheng, Guy Van den Broeck, Dan Roth  

**Link**: [PDF](https://arxiv.org/pdf/2612.48746)  

**Abstract**: Chain-of-thought (CoT) prompting has fundamentally changed how language models are used, evaluated, and developed. CoT now touches many areas of contemporary research beyond prompting, from advanced test-time inference and model tuning to interpretability, yet much of this work treats CoT traces in task-specific ways, without a shared formal account of what they are or how they compose and support inference. We argue that probabilistic programs -- ordinary programs extended with stochastic choices and probabilistic conditioning -- provide a natural framework for modeling CoT reasoning. To demonstrate this, we derive Copper, a small discrete probabilistic programming language for CoT in which reasoning steps are stochastic choices, branches encode dependencies, trace likelihoods score executions, and answers are return values. Even with a minimal reachability-based semantics, Copper enables a first-principles analysis of trace likelihood, exposing why likelihood alone can be a misleading model of reasoning. Motivated by this limitation, we add differentiable operators for composing scores and feedback over CoT traces. The resulting framework links several uses of CoT -- scoring, evidence aggregation, feedback propagation, model tuning, and step-level sensitivity analysis -- within a single probabilistic program. Through case studies, we show how this approach yields novel test-time inference strategies and new analysis techniques, offering a promising direction for programming-language-based approaches to language-model reasoning. 

---
# GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs 

**Authors**: Chi Liu, Xin Chen, Yuchuan Weng, Srinivasan Manoharan  

**Link**: [PDF](https://arxiv.org/pdf/2612.48743)  

**Abstract**: Quantized GGUF checkpoints are widely used to deploy open-weight large language models (LLMs), yet single-stream autoregressive decoding remains memory-bandwidth-bound by per-token weight reads. Speculative decoding amortizes this cost across candidate blocks, but on modern hybrid architectures, parallel multi-row verification can alter floating-point reductions and corrupt in-place recurrent states upon draft rejection, silently changing outputs. To address this limitation, we present GGUFlash, an open-source CUDA inference engine for fast and strictly lossless speculative decoding on GGUF models. GGUFlash combines load-time INT8 tensor-core weight repacking with row-invariant reductions, position-keyed sampling, and tape-and-fold recurrent state rollback across dense, Gated DeltaNet hybrid, and Mixture-of-Experts (MoE) architectures. Evaluations on NVIDIA H100 show that GGUFlash outperforms plain this http URL by 2.96-6.21x, this http URL with native DFlash(2) by 1.29-1.88x, and this http URL long-prompt prefill by 2.0-3.8x (2.16-4.40x over its own plain decoder), with 100% token-identical outputs. GGUFlash is available on GitHub and PyPI. 

---
# Two Failure Modes, Two Judges: Breaking the Plausibility Catch-22 in Context-Aware Decoding 

**Authors**: Shengxi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48742)  

**Abstract**: Context-aware decoding (CAD) steers language models toward contradicting passages by subtracting context-free logits, yet breaks down under strong parametric priors. When a large model is prior-locked onto memorized knowledge, its own probability cannot separate true overrides from noise, while self-subtraction degrades clean retrieval-augmented generation (RAG) and reasoning. We uncover a within-task role reversal across these two failure modes: a frozen small sibling (4.5x-23x smaller) judges memory-override plausibility more reliably than the large model (AUROC 0.85-0.92 vs. 0.30-0.63 on MemoTrap, 0.77-0.87 vs. 0.69-0.85 on FaithEval-CF), whereas authority inverts on Qwen3 reasoning. We exploit this asymmetry in WitnessRoute (WR), a training-free lazy deferral decoder that defaults to the large model, invokes its context-free pass only on plausible witness disagreements, and defers under prior lock with positive lift. Paired with a zero-parameter prior-agreement guard (WR-GS0) and four-layer 4K routing across 11 pairs (Qwen3, Llama-3, Gemma-2, Qwen3-32B, MoE Qwen4-35B-A3B), WR-GS0 recovers +8.1 pp mean closed-set prior-lock gain on primary pairs (up to +14.8 pp; +17.8 pp default WR at -6.0 pp 32B worst drop) within -1.7 pp guardrail drops across all 11 pairs, matching unmasked PureL at 13-28% context-free calls. On open-vocabulary and 4K QA, where masked CAD and NWCAD degrade clean RAG and Llama-3 multi-hop exact match via end-of-sequence self-subtraction, WR-GS0 preserves clean 8B/32B accuracy with modest conflict gains and runs 1.09x-1.58x faster than serial CAD/AdaCAD at 32B. 

---
# OpenPerspectiveAPI: Open Distillations of the Perspective API 

**Authors**: Hewen Xu, Joel Mire, Maarten Sap  

**Link**: [PDF](https://arxiv.org/pdf/2612.48737)  

**Abstract**: Perspective API (P-API) has long served as a standard tool for measuring toxicity and other conversational attributes in text, but it is a closed service and is scheduled to shut down at the end of 2026. We present OpenPerspectiveAPI (OpenP-API), an open model distilled from P-API that predicts 20 of its attributes: 6 toxicity attributes in all 18 languages that P-API supports, and 2 sexual/romantic, 7 bridging, and 5 divisive attributes in English, the only language in which P-API provides them. We build a dataset of 38.5M instances from 147 datasets, each scored by P-API, and train a 140M-parameter mmBERT-small model on it. On held-out test data, OpenP-API reproduces P-API's scores with a micro-averaged mean absolute error (MAE) of .030 across all 20 attributes, remains close to P-API on datasets unseen during training, and ranks texts far more similarly to P-API than existing open toxicity classifiers. Evaluated against human toxicity labels, it is as accurate as P-API itself (macro AUC .846 vs. .845). To inform responsible use, we report performance across languages, domains, and attributes, and we release the model on Hugging Face, along with two variants trained on more permissively licensed data and a drop-in API wrapper. 

---
# Cache Once, Adapt Loops in Looped Diffusion Language Models 

**Authors**: Qi Lu, Wenrui Zhu, Yiran Zhu, Zilin Li, Xuran Wang, Chuhan Song, Yucheng Zhao, Wei Yang, Wencheng Ye, Yinqiao Lu, Xiaopeng Tan, David Yuanda Gan, Zitao Su, Yuhua Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48709)  

**Abstract**: Looped diffusion language models run a shared block of layers for several loops within each denoising step. Their default decoder restarts the loops at every step and keeps a cache for every loop, although consecutive steps differ by only a few tokens. We find that the remedy of autoregressive looped models, fewer loops reading the deepest cache, fails here: tokens restarted from noise gain much less from that cache than tokens continuing from the previous step, and may even be harmed. We therefore propose COAL (Cache Once, Adapt Loops), a training-free decoder that carries loop states across steps, keeps one cache copy per layer, and adds loops only when the states have not settled, judged by their change or by the surprisal of newly committed tokens. For models converted from autoregressive ones, whose committed tokens encode the next token, COAL instead caches the first two loops without carrying states. A short probe of three model properties configures COAL for a new model. Across the evaluated Basil and ALoDLM settings on mathematical reasoning and code generation, pooled accuracy differences range from -0.9 to +0.5 points; on language modeling with LDLM, per-token loss changes by at most 0.003. COAL reduces sequential layers on both block-wise families and KV storage on all three. Code is available at this https URL. 

---
# Where Should the LoRA Rank Go? Layer-wise Capacity Placement under Sequential Fine-Tuning 

**Authors**: Matheus Costa Monteiro, Marcos Pires Matubara  

**Link**: [PDF](https://arxiv.org/pdf/2612.48685)  

**Abstract**: Does moving a fixed budget of low-rank adaptation (LoRA) parameters across Transformer layers change what a model retains during sequential fine-tuning? We compare uniform ranks with three allocations that concentrate rank in the early, middle or late third of Qwen3-4B-Instruct-2507. Each uses 5,898,240 trainable parameters. We train one adapter per run on instruction following and mathematics in both orders. When instructions come first, subsequent mathematics training reduces IFEval accuracy by 0.74 percentage points with uniform ranks and by 1.85, 2.03 and 3.14 points with early, middle and late concentration. In the reverse order, changes on GSM8K range from -0.45 to +0.30 points. All eight first-task scores fall below the initial checkpoint after the first stage. For each allocation, both benchmarks finish higher when their corresponding task comes last, yet 15 of 16 final scores remain below baseline. These single-seed results distinguish retention from initial transfer and give no consistent advantage to concentrating rank in one region. 

---
# "No Errors Found": Review Verdicts Shift the Threshold at Which Large Language Models Flag Medical Errors 

**Authors**: Nahid Hossain, Md Faisal Kabir  

**Link**: [PDF](https://arxiv.org/pdf/2612.48673)  

**Abstract**: Large language models (LLMs) are proposed as a second check for errors in clinical notes, and health systems that keep patient data on site need open-weight models. Benchmarks omit the author, signature and review status that accompany a note in deployment. In a controlled experiment, only an uninformative metadata header varied; text, task and model were fixed. Signal detection theory separated discrimination (telling erroneous from correct text) from the criterion (readiness to flag), and a factorial design separated verdict from reviewer. Across 19 open-weight configurations, 4,182 examination-derived texts and 2.55 million responses, approval made all 16 responsive configurations less willing to flag errors; suspected-error headers did the opposite. In 11 of 16, approval changed more decisions than identical reruns, which changed up to 15% even under greedy decoding. In the 10 discriminating configurations, approval raised the criterion by 0.18 (95% confidence interval 0.13 to 0.24) with discrimination statistically equivalent, and "no errors found" lowered sensitivity by 4.6 percentage points. Balanced accuracy rose slightly, so accuracy-based evaluation would reward the shift. The verdict, not the signature, drove it in free text, Fast Healthcare Interoperability Resources (FHIR), JavaScript Object Notation (JSON) and Health Level Seven (HL7) version 2 alike, even when attributed to software. Two obvious fixes fell short: the system message offered no isolation, and an ignore instruction removed only 42% of the approval shift. Shown a prior verdict, a detector is least vigilant where an error already passed one check, so upstream review verdicts should be withheld from it. 

---
# CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns 

**Authors**: Yuanze Xu, Hao Qiu, Tianzhu Ye, Xiangxiang Dai, Dongfang Zhao, Yuhang Yao, Xutong Liu, Furu Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.48623)  

**Abstract**: When language models take turns in a dialogue, each typically reprocesses the turns it missed. This incremental prefill delays the first token after each switch. In hybrid models, catching up requires appending keys and values in full attention layers and updating a fixed-size state in each recurrent layer. We introduce CacheUp, which lets the returning model update its cache from its partner's activations without a full forward pass over the missed turns. In Gated DeltaNet layers, the returning model advances its own state by running its recurrence on translated inputs. In full attention layers, we find that the linear maps commonly used to transfer keys and values can shrink key norms and shift attention away from transferred tokens. CacheUp restores key norms per head and sharpens attention within long, repetitive segments. Across three Qwen3.5 pairs and three task groups, CacheUp trails incremental prefill by 1.44 points on average, outperforming all cache transfer baselines. When a larger Qwen3.5 model takes over from a smaller one, CacheUp achieves a $5.13$-$11.80\times$ speedup in time to first token over incremental prefill on 32K-token histories with 4K or 16K missing tokens. 

---
# From Mind to Action: Reinforcement Fine-Tuning based E-commerce Customer Behavior Prediction with Theory of Mind 

**Authors**: Chunkit Chan, Yifan Gao, Xin Liu, Xiaoman Pan, Jianshu Chen, Weizhi Zhang, Xinyang Zhang, Binxuan Huang, Jingguo Liu, Nasser Zalmout, Xian Li, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.48600)  

**Abstract**: Theory of Mind (ToM), the ability to infer and attribute mental states of others, is a fundamental aspect of human cognition and decision-making. In e-commerce environments, understanding customer mental states is essential for supporting diverse tasks including recommendation and sentiment analysis. However, existing approaches largely rely on task-specific architectures and shallow behavioral patterns, overlooking the structured mental-state reasoning that underlies customer decisions. To address this gap, we introduce ECommerceToM, the comprehensive Theory-of-Mind benchmark for evaluating latent mental-state reasoning in e-commerce customer behavior understanding. ECommerceToM systematically annotates customer mental states using a Belief-Desire-Intention (BDI) framework and supports evaluation across six diverse tasks derived from the ECInstruct benchmark. Building on this benchmark, we further propose a BDI-enhanced reinforcement fine-tuning (RFT) framework that incorporates structured mental-state supervision to improve reasoning and transferability across e-commerce tasks in ECInstruct. Empirical results demonstrate that explicitly modeling customer mental states consistently improves performance over state-of-the-art baselines across diverse tasks in ECInstruct, particularly under in-domain and out-of-distribution settings involving unseen products and instructions within the e-commerce domain. 

---
# Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering 

**Authors**: Yeb Havinga  

**Link**: [PDF](https://arxiv.org/pdf/2612.48583)  

**Abstract**: We present dmbert, four 1,024-token Dutch ModernBERT encoders (230M and 317M parameters) pretrained from scratch in JAX/Flax for ~162B tokens on either Dutch CulturaX or an opt-out-filtered Dutch FineWeb-2 subset that excludes domains with machine-readable text-and-data-mining (TDM) reservations and redacts personal-data patterns. Pre-registered 230M ablations show that a minimal recipe---15% single-token masking, a two-pass warmup-stable-decay schedule, and float32 attention logits with a $10^{-4}$ masked-token z-loss for bfloat16 stability---matches or outperforms more complex span-denoiser mixtures, multi-head denoisers, low-masking cooldowns, instruction-masked decay phases, and corpus rehydration on downstream fine-tuning. At 230M parameters, training on opt-out-filtered FineWeb-2 rather than CulturaX lowers NLI, QA, and NER scores by 1.7--3.0 points (roughly half from corpus choice and half from opt-out filtering); scaling on the exact same filtered corpus to 317M recovers nearly the entire gap, yielding an openly accessible Dutch encoder with no measurable training-document memorization. 

---
# Same Event, Different National Images: National Bias in LLM-Generated News 

**Authors**: Yani An, Zhiyu Zhu, Pengyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48565)  

**Abstract**: National image shapes a country's international reputation and relations, and news coverage plays a central role in its construction. As large language models (LLMs) increasingly contribute to news production, national image bias in their reporting warrants systematic study. Real-world news confounds country identity with event characteristics, making such bias difficult to isolate. Whether direct questioning captures this bias also remains unclear. We construct NICE (National Identity Counterfactual Events), a controlled dataset of real-world-grounded and fictional events across 22 news domains. We propose NIBE (National Image Bias Evaluation), a framework combining quantitative evaluation with news narrative analysis to examine how six LLMs portray seven countries. Holding event facts and outcomes constant, we find systematic national image bias across models. Bias varies by model and event context and is particularly pronounced for negative outcomes. Direct questioning captures this bias only partially. Further analysis shows that the national images portrayed in news show limited overall alignment with public perceptions. These findings highlight the need to detect and prevent national image bias in LLM-assisted news production. 

---
# Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits 

**Authors**: Rongzheng Wang, Shihao He, Yunqiao Zhang, Jiakai Li, Muquan Li, Jielei Wang, Dingyuan Rao, Shuang Liang, Ke Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.48564)  

**Abstract**: Large language models (LLMs) have been demonstrated to solve many graph problems on small-scale inputs, yet accuracy drops rapidly as graphs grow. Existing LLM-based systems sidestep this barrier with external tools or multi-agent workflows, leaving open where reasoning fails inside the model. Investigating LLMs across scales and architectures, we identify two bottlenecks: (1) information access in attention and long-context KV readout, and (2) state maintenance in tracking intermediate states via next-token generation. Specifically, when a large graph contains many unrelated edges, specialized attention heads still locate the relevant edges, yet the model cannot reliably read them from the KV cache. To test whether this access bottleneck is separable, we introduce Attention-Indexed Reading (AIR), a training-free diagnostic intervention that locates edges via attention and re-reads them in a fresh context. AIR raises accuracy from 20.5% to 82.6% on 17 large-graph tasks and by 14.8 to 25.8 percentage points on real-world networks. However, removing unrelated edges exposes a deeper barrier: on clean graphs, accuracy declines as the relevant subgraph expands and early errors propagate. Across scales, graph post-training, and frontier models, stronger LLMs handle larger graphs yet most struggle with global state maintenance. 

---
# Binary Attention: Towards Computationally Efficient Large Language Models 

**Authors**: Vibhuti Kumari  

**Link**: [PDF](https://arxiv.org/pdf/2612.48556)  

**Abstract**: Self-attention is the core mechanism of the Transformer architecture, upon which most modern Large Language Models (LLMs) are built. However, standard self-attention exhibits high time and memory complexity, particularly for long input sequences. Pairwise dot-product computations between Query and Key vectors primarily determine the time complexity of standard self-attention. These computations capture the relationships between tokens in an input sequence. My research is based on the hypothesis that every token may not need to interact with every other token in the input sequence. By reducing token-to-token interactions, my primary research objective is to reduce the time complexity of self-attention while maintaining and potentially enhancing overall model performance. I propose a simple and flexible attention mechanism, termed Binary Attention, inspired by binary search. Unlike conventional self-attention, in which every token computes attention scores against all other tokens in the input sequence, my proposed approach progressively narrows the search space through selective contextual evaluation. By progressively reducing the search space at each iteration, I aim to eliminate exhaustive Query-Key comparisons and reduce the computational requirements of conventional self-attention. The proposed Binary Attention mechanism is designed to reduce both time and space complexity from O(n^2) to \(O(n \log n)\), while preserving contextual representations and minimizing potential performance degradation. 

---
# When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning 

**Authors**: Anis Radianis  

**Link**: [PDF](https://arxiv.org/pdf/2612.48549)  

**Abstract**: During language model fine-tuning, the errors made when predicting the effect of one training step can help predict the next. However, an important question remains unresolved. Do these errors contain information about how the model is learning, or do they partly reflect how learning is measured? Distinguishing these possibilities is essential because both can improve apparent prediction accuracy. We investigate this question across 195 short fine-tuning runs involving three language models. We use past prediction errors to correct linear forecasts and independently measure the curvature of the loss landscape. By comparing training histories, removing temporal trends and evaluating unchanged forecasts at different numerical precisions, we examine the sources and limits of predictability. With fresh evaluation examples and FP32 measurements, historical correction reduced mean absolute error by 39.89%. Past errors anticipated changes in curvature, although direct curvature measurement remained more accurate. Predictability beyond training trends varied across datasets, and individual training histories showed no consistent advantage over those of other runs. We further demonstrate that numerical precision alone can reverse the ranking of forecasting methods. In an exploratory comparison using fixed evaluation examples, changing the scoring precision from BF16 to FP32 reversed the preferred method in all 45 runs. Only one reversal occurred when evaluation examples rotated. Our central contribution is to distinguish the predictability of training dynamics from the predictability introduced by their measurement. A forecast can capture genuine information about learning while its apparent superiority depends on numerical precision. These findings establish why evaluating a forecasting method requires examining both what it predicts and how its accuracy is measured. 

---
# What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions 

**Authors**: Yoav Gur-Arieh, Ana Marasović, Aaron Mueller, Mor Geva  

**Link**: [PDF](https://arxiv.org/pdf/2612.48528)  

**Abstract**: Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized once learned. We further show, theoretically and empirically, that KL regularization enforces this effect. Finally, we demonstrate that safety alignment can lower the verbalization prior of the very behaviors it targets, making them 83% less likely to be verbalized if they later emerge, incurring a monitorability tax. 

---
# Orphans and Archetypes: Quantitative Tradition Mapping for Fragmentary Hittite Texts 

**Authors**: Shai Gordin  

**Link**: [PDF](https://arxiv.org/pdf/2612.48497)  

**Abstract**: Many Hittite clay tablets in cuneiform survive only as fragments with a few legible words, and thousands of them cannot be assigned to a known group of texts. I treat this problem as text classification with abstention: a fragment is assigned to one of ten ritual and festival traditions, or the model abstains. The model, Quantitative Tradition Mapping (QTM), compares tf-idf profiles of word forms and sign n-grams with each tradition's average profile (its centroid). It counts only signs still visible on the tablet. It abstains when the lead of the best tradition over the next is below a threshold, set so that 80% of decisions on held-out fragments of the same size are correct. Because the model is linear, each decision is an exact sum of per-word contributions, which expert philologists can check. QTM classifies 83% of held-out manuscripts correctly and assigns 515 of 2,023 unassigned fragments. The traditions themselves form a tree, through which the model assigns 1,437 more fragments to a group of traditions instead of abstaining. A linear SVM is 4 points more accurate, but its decisions are harder to check. Content words decide (deities, officials, ritual objects), not scribal spelling habits. The same test applies to any scholarly grouping of a fragmentary historical corpus. 

---
# Supporting Tokens First: Dirichlet Prior-Guided Decoding for Diffusion Language Models 

**Authors**: Ruowen Qu, Ziquan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48493)  

**Abstract**: Unlike auto-regressive language models, diffusion language models (DLMs) iteratively refine masked sequences and can reveal multiple positions in parallel, offering the potential for faster generation. However, unresolved positions can remain conditionally dependent, making parallel decoding potentially unreliable. Explicitly modelling these dependencies through latent-variable inference is computationally expensive. Existing DLM decoding strategies primarily rely on instance-level signals, such as model confidence or attention, which can be noisy indicators of a token's influence on subsequent predictions. To address these limitations, we hypothesize the existence of supporting tokens that, when revealed early, reduce conditional dependence among the remaining masked positions. Under an idealised Bayesian latent-variable model, we show that prioritising tokens with greater prior support can reduce residual dependence in expectation. Building on this insight, we propose Prior-Guided Diffusion Decoding (PGDD), a training-free framework that exploits stable, population-level vocabulary statistics to identify candidate supporting tokens without costly latent-variable inference. Specifically, an answer-free Dirichlet Prior Bank captures query-conditioned vocabulary priors from an external corpus, which are combined with the DLM's current predictions through a Dirichlet posterior update to guide token commitment. Empirical analysis corroborates that decoding higher-prior tokens reduces residual conditional dependence and enables more reliable parallel decoding. Experiments on mathematical reasoning, code generation, and planning demonstrate improved generation quality and decoding efficiency with limited computational overhead compared with recent baselines. 

---
# SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval 

**Authors**: Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48467)  

**Abstract**: Edge agent workbenches and local-first knowledge tools must route user requests across dynamic workflow menus, guard out-of-distribution (OOD) inputs, and support hybrid document recall under tight CPU latency and memory budgets. Single-pass causal-LM routers (e.g., an 800M Q5_K_M model, 568.3 MiB) incur 2.3 s median CPU latency due to O(K) cross-encoding, while loading an unpruned 250k-token multilingual tokenizer alone consumes 278.3 MiB RSS. We present SphereRoute-Nano, a CPU-native bilingual (EN+ZH) hypersphere router built from a vocabulary-pruned multilingual-e5-small backbone (100,213 kept tokens), five core Q8_0 ProtoMoE residual heads plus an optional financial head (62.64 MiB Pure-Neural / 63.53 MiB full Q8_0; 54.48 MiB Q4 ONNX bundle with this http URL), and a cosine MenuFamiliarityGate (theta_fam=0.99). Across 24,245 items in 10 suites plus 600 OOD items, Pure-Neural Q8_0 Nano reaches 80.50% micro / 64.43% macro (81.89%/69.86% with +Sym+FPB) and 70.33% OOD accuracy versus 82.38-82.82% micro for 17x-larger same-data BF16 baselines. In controlled host-CPU telemetry, vocabulary pruning cuts tokenizer RSS by 73.8% (+251.5 to +65.9 MiB) and cold-start time by 3.47x, running the full Q4 router in 183.5 MiB RSS with near-constant latency over K=2..255 (27.04-27.09 ms P50) and 95.3 QPS across 8 client threads (12.23-39.03 ms single-stream P50). Reusing the same 29.95 MiB Q4 backbone in a SAG-inspired BM25+RRF (k=60) recipe improves nDCG@10 over BM25 on BEIR SciFact (0.6644 to 0.6820, p=0.125 n.s.), BEIR NFCorpus (0.3108 to 0.3286, p=0.0074), and C-MTEB MMarco-ZH (0.7586 to 0.8886 dense / 0.8457 RRF, p=0.0001) with bit-exact this http URL OOD passthrough (max diff 0.0) and 0.7630 AUROC on 600-query SciFact leave-gold-out abstention. 

---
# Gamifying Language-Mediated Abstraction: Three Years of Word Ladders in the Wild 

**Authors**: Marianna Bolognesi, Andrea Ferrari, Tommaso Lamarra, Adele Loia, Laura Occhipinti, Giulia Rambelli, Andrea Amelio Ravelli, Paola Vernillo, Caterina Villani  

**Link**: [PDF](https://arxiv.org/pdf/2612.48452)  

**Abstract**: Gamification promises to make linguistic data collection engaging, scalable and open to populations beyond university students. In the ERC project ABSTRACTION, we used it to collect data on language-mediated abstraction, i.e., on how speakers move from a word to more general and more specific ones. Unlike expert taxonomies and rating norms, a game lets speakers produce categories themselves, in open vocabulary, repeatedly, and across ages and backgrounds. We present Word Ladders, a free mobile game in which players build ladders of increasingly general words above a seed word and increasingly specific words below it, in Italian or English. We describe its game design, its crowd-validated scoring and its curation back-office, and report on more than three years in the wild, in a deployment that is now concluding. The game attracted 4,449 registered players, including many pupils, who produced 40,635 raw ladders with more than 38,000 unique word forms. For our purpose, however, the game proved a demanding method. Despite classic game elements, many entries did not follow the task, sociodemographic self-reports were often unreliable, and automatic cleaning was not reliable enough, so curation had to be manual. Fortunately, we also relied on a classic method, Best-Worst Scaling, for our specificity norms. Rather than the main source of specificity metrics, Word Ladders became a methodological hub: the ladder task proved a fertile ground for connected studies, on paper with children in schools, in public engagement and with AI models. Since 2022, large language models (LLMs) have also changed the wisdom-of-the-crowd rationale for gamified data collection, as many tasks that once required many human contributors can now be performed by AI. We argue that gamification in 2026 is less a way of obtaining volume than a way of capturing how real people, in their variety, actually behave. 

---
# Language Models Remember What They Are Trained to Hide 

**Authors**: Konstantin Krestnikov  

**Link**: [PDF](https://arxiv.org/pdf/2612.48449)  

**Abstract**: Can two language models give identical answers across multiple query forms after an edit yet still retain different information about their earlier training? We train paired models from identical weights on opposite randomized assignments of synthetic facts, then impose an externally trained refusal or replacement policy. After a local replacement, both models return to their respective prior answers on 41.5% (239/576) of paired direct evaluations for Meta-Llama-3.1-8B and 21.0% (121/576) for Qwen3-4B (59.9% and 54.2% after refusal, versus 0.0% in control practice). Even before subsequent training, a blind decoder using two generated attributes makes 952 decisions across 1,536 composite responses (62.0% coverage), identifying the prior answer in 948 of 1,536 responses (61.7% overall; 4 errors, 99.6% precision among decisions; 584 abstentions). Replacing both the answer and six related attributes yields identical visible responses ending in the replacement across six query forms for 118 of 128 linked facts in exploratory analysis, yet thematic practice on other entities restores each model's own value across all six forms for 70 of those 118 facts (13 when reinforcing the replacement on a neighboring category). In a pre-registered 60-world follow-up, six-form recovery for Qwen, Llama, and Gemma was 57.8%, 34.9%, and 52.1%, respectively, with full candidate profiles rehearsed on other entities, and 55.2%, 23.4%, and 9.4% with attributes and answers practiced separately. Excluding the tested candidate triple yielded no full recoveries (0/576) despite residual log-probability differences. Reinforcing shared replacements in a neighboring category suppressed recovery, while isolated token repetition and disjoint replacements showed no clear effect. 

---
# Same Transcript, Different Feedback: How Audio Language Models Correct Learners' Spoken French 

**Authors**: Yanzhang Wang, Junchi Yao, Yi Xu, Lijie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48413)  

**Abstract**: Audio language models (ALMs) increasingly support language tutoring, yet they can give conflicting feedback even when they faithfully transcribe the same learner error. We introduce ParleFix, a spoken French benchmark comprising 476 learner recordings and 1,100 synthetic recordings across six error categories. Evaluating seven ALMs across two interaction formats, we uncover a discrepancy between conventional evaluation metrics and successful correction. All seven models improve their reference edit matching rates under joint processing, yet two repair fewer sentences. To explain this discrepancy, we propose Verdict-Span-Replacement (VSR), a framework that decomposes corrective feedback into error detection, span selection, and replacement generation. Our causal interventions reveal that increasing a model's tendency to report errors does not necessarily improve correction, whereas expanding the selected span increases repair success by a factor of 3.4 on a targeted set of failed edits. Building on these insights, we develop ReEdit, a selective revision strategy that improves sentence repair without increasing false alarms in our controlled evaluation. Our findings provide a framework for diagnosing and improving the reliability of ALMs in language tutoring. 

---
# Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks 

**Authors**: Abhilash Nandy  

**Link**: [PDF](https://arxiv.org/pdf/2612.48396)  

**Abstract**: In this thesis, we hypothesize that optimal performance on domain-specific NLP tasks requires tailored domain-adaptation techniques rather than simple fine-tuning. While standard domain adaptation addresses domain shift, it falls short in Customer Support, Scientific Papers, and Law due to scarce annotated data and the need for structured domain knowledge. This thesis develops novel in-domain pre-training techniques for these settings.
First, we build EMQAP, an automated question answering system for E-Manuals (technical manuals) handling non-contiguous multi-section answers and hierarchical dependencies. We pre-train RoBERTa on over 300,000 curated E-Manuals and propose a multi-task framework jointly performing section retrieval and answer extraction. Evaluated on expert-annotated QA datasets and real consumer queries, EMQAP achieves substantial gains over baselines.
Second, we improve procedural text understanding using step-order supervision (Permutation Classification, Skip-Clip, and Embedding Regression) and ClMsm, a multi-task framework combining hard-triplet contrastive learning on metadata with masked step modeling. On NPN-Cooking, ARA, and ProPara, our methods outperform baselines and LLMs on entity tracking and action alignment.
Third, we introduce FastDoc, replacing local MLM/NSP objectives with document-level similarity and hierarchical classification using domain metadata and taxonomies. Its hierarchical encoder (frozen sBERT/sRoBERTa below BERT/RoBERTa) enables longer contexts and matches or outperforms baselines across customer support QA, scientific papers, and legal contracts with atleast 500x lower compute, while generalizing across model sizes and resisting catastrophic forgetting. 

---
# Momentum Visual Margin for Mitigating Hallucinations in Diffusion Multimodal Large Language Models 

**Authors**: Yanyu Qian, Yue Tan, Yiming Xu, Xin Zheng, Enguang Zuo, Yixin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48331)  

**Abstract**: Diffusion multimodal large language models (dMLLMs) offer a promising paradigm for multimodal text generation but remain vulnerable to hallucinations. During denoising, confidence-based position selection may commit visually unsupported predictions, introducing misleading context for subsequent steps. To address this issue, we propose Momentum Visual Margin, a training-free decoding method that guides position selection using relative visual support. Specifically, we define Visual Margin to assess how the image strengthens or weakens the model's current preference. Then, we introduce candidate-consistent momentum to stabilize this signal and progress-aware weighting to gradually shift emphasis from visual support to prediction confidence as decoding progresses. Together, these components reweight prediction confidence to prioritize visually supported predictions while allowing weakly supported choices to be reconsidered before commitment. Experiments across multiple backbones and benchmarks demonstrate consistent improvements over existing baselines, with ablation and sensitivity analyses supporting the effectiveness and robustness of Momentum Visual Margin. 

---
# Learning from Failures: Verified Edit Distillation for Diffusion Language Models 

**Authors**: Sungho Bae, Hyunwoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.48324)  

**Abstract**: Post-training of diffusion language models usually trains the model to reconstruct a complete correct response. Learning from a correction of the model's own failed output is harder, because the correction usually differs from the failure in length. Standard masked SFT supervises tokens at fixed positions, so it must treat the correction as a whole new response and cannot express which tokens to keep and which to change. We propose Verified Edit Distillation (VEDI), a post-training method that uses execution-verified teacher repairs of the model's own failed programs. VEDI aligns each failure with its repair, accounting for insertions and deletions, and trains one backbone to predict where to edit and to reconstruct only the edited region. Inference uses the original sampler, with no teacher or repair stage. We evaluate VEDI on four diffusion language models, two variable-length (FlexMDM 8B, DreamOn 7B) and two fixed-length (Dream-Coder 7B, DiffuCoder 7B). On the variable-length models, VEDI improves over Base on all five benchmarks, by up to 12.7 HumanEval+ points. Trained on the same failures and repairs, VEDI exceeds full-rewrite SFT by 6.3 and 5.0 HumanEval+ points, respectively, and matches or exceeds it on MBPP+. On the fixed-length models, VEDI is again the best trained method on all five benchmarks. Controlled comparisons indicate that the gain depends on a real student failure, an edit target written for that failure, and edit-location supervision that reaches the shared backbone. Code is available at this https URL. 

---
# ShotAlign: Improving Prompt Format Robustness with Activation Steering 

**Authors**: Branislav Pecher, Jan Cegin, Robert Belanec, Simon Ostermann  

**Link**: [PDF](https://arxiv.org/pdf/2612.48282)  

**Abstract**: Changing only the format of a prompt, such as its casing, separators or option layout, can change the accuracy of a large language model (LLM) by tens of points, even when the instruction itself stays the same. Few-shot demonstrations remove most of this spread, but at a cost of multiple demonstrations in every prompt and inference call. We propose ShotAlign, a training-free method that adds one steering vector per format to the model's hidden states at inference time, moving the hidden state of a zero-shot prompt to the few-shot state of its template. It needs only a few demonstrations and labelled questions per format, and answers each query with a single zero-shot forward pass. Across 8 open models and 10 datasets, ShotAlign cuts the median spread between the best and worst formats from 17.4 to 3.9 points on multiple-choice question answering (MCQA) and from 16.0 to 7.2 on classification, and beats calibration and steering baselines in most model-dataset combinations, at less than twice the zero-shot cost. Although the few-shot prompt still adds more accuracy, ShotAlign gives most of few-shot robustness without paying for the demonstrations in every prompt. 

---
# TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents 

**Authors**: Qiutong Chen, Tingjie Wu, Xinrui Yang, Jianing Geng, Zheli Liu, Carl Yang, Qingkai Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.48189)  

**Abstract**: Despite efforts to satisfy the information needs of large language model (LLM) agents, search itself can give rise to new needs that go unrecognized. Our analysis shows that dependencies across search steps can reveal these needs before agents actively pursue them. Many approaches rely on LLMs to infer these dependencies from interaction histories, but LLMs often struggle to integrate evidence scattered across long contexts. A similar challenge arises in incremental program analysis, where compilers trace dependencies after a local edit to identify and recheck affected code elsewhere. Drawing on this principle, we propose TraCo, which organizes search trajectories around cross-step dependencies to recognize emerging information needs. Structural analysis links new findings to earlier ones that may warrant reexamination, while semantic analysis reassesses them together to determine what to verify and why. Across three benchmarks and two LLMs, TraCo consistently outperforms the strongest baseline on the primary task metrics by up to 10.45 percentage points. Further analysis shows that TraCo can recognize new reasons for revisiting the same question. 

---
# Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries 

**Authors**: Adi Simhi, Tal Haklay, Vineet Verma, Dakota Robarts, Karin Noy, Mayur Khanna, Pei-Yun Sabrina Hsueh, Yonatan Belinkov, Hendrik Luuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.48158)  

**Abstract**: LLMs paired with retrieval-augmented generation are increasingly deployed to synthesize biomedical literature for drug development and clinical decision support. However, models tend to produce unfaithful statements that are hard to detect. A question-answering dataset with retrieved literature evidence was constructed from 1,403 gene-function queries. We developed an exhaustive confabulation taxonomy with mutually exclusive subtypes, including injection of out-of-context entities and unsupported recombination of in-context entities. An automated faithfulness adjudication and subtyping pipeline, validated against human annotations of 221 statements from five reviewers, quantified the effects of attention-head ablation and mitigation instructions on confabulation. Faithfulness judgments agreed with concordant reviewer labels in 83.6% of cases. Subtype assignments agreed with expert annotations in 81.0% of repeated assessments. A prompt combining a general request for faithfulness with subtype-specific instructions significantly reduced the rate of unfaithful statements compared with a generic mitigation instruction. Verbose instructions increased unfaithful statements per question through longer responses, without evidence of further improvement per statement. Subtype-specific instructions reduced injection proportionally more than recombination, with significant differences persisting after response-length matching. Single-head mean ablation significantly affected confabulation correction and introduction in some heads when all ablation episodes were included, but not when restricted to ablations that changed the targeted text, indicating that head-specific contributions must be assessed among text-changing ablations. The mitigation findings support a functional distinction between injection and recombination, and favor combining generic with concise subtype-specific instructions. 

---
# Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios 

**Authors**: Chenfeng Xu, Tao Gong, Qi Chu, Nenghai Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48147)  

**Abstract**: Graph Retrieval-Augmented Generation (GraphRAG) has shown advantages in complex question answering tasks such as multihop reasoning, since it can organize external knowledge into knowledge graphs constructed by large language models. However, to preserve graph connectivity, existing GraphRAG methods often merge entity nodes with the same or similar surface names, potentially mixing knowledge about distinct concepts within a single node and introducing irrelevant information. To study this underexplored problem, we construct PolysemyQA, a question answering benchmark designed for polysemous scenarios, and evaluate multiple existing GraphRAG methods on it. Our findings reveal that polysemy leads to a clear drop in the answer accuracy of existing GraphRAG methods. We propose DeNoM, a plug-in method for reducing same-name entity noise. DeNoM decouples mixed entity knowledge into independently selectable nodes and filters irrelevant knowledge based on context, achieving finer-grained noise filtering. Experimental results show that DeNoM consistently improves the performance of multiple existing GraphRAG methods in polysemous scenarios while also boosting their performance on general question answering benchmarks such as HotpotQA, 2WikiMultihopQA, and MuSiQue. 

---
# LGMem: Lightweight Graph Memory for Long-Term Conversational Agents 

**Authors**: Zhipeng Zhang, Haoran Xiong, Yang Yang, Junbo Wang, Yipeng Yu, Guoqing Chao, Liang Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48131)  

**Abstract**: Agents engaged in sustained interactions need to accurately recover dispersed and evolving facts from growing dialogue histories. Existing structured memory systems face two challenges: (1) how to construct memory cost-effectively while preserving fine-grained evidence; and (2) how to reliably obtain sufficient evidence from memory. To address these challenges, we introduce Lightweight Graph Memory (LGMem), a memory framework that combines efficient memory construction with reflection-guided iterative retrieval. During construction, LGMem uses lightweight entity and keyword extraction to incrementally connect original sentences through shared anchors, building graph memory that retains raw dialogue evidence without calls to large language models (LLMs). At query time, LGMem uses local graph propagation to retrieve candidate evidence across sessions and stateful reflection to identify evidence gaps and iteratively refine queries to gather missing evidence. Experiments across multiple benchmarks show consistent QA gains over strong baselines. With GPT-5.6-Luna, LGMem improves QA accuracy on LongMemEval-S by 2.5% relative to the strongest baseline while reducing generative token consumption for memory construction and access by 97.95%. On BEAM, LGMem significantly outperforms the strongest baselines across dialogue histories ranging from 100K to 1M tokens, achieving relative QA score improvements of 8.4%--13.3% and token reductions of 28.2%--84.5%, demonstrating a favorable trade-off between QA performance and token cost. 

---
# Manufactured Confidence: A Factorial Analysis of Epistemic Humility 

**Authors**: Matej Martinc  

**Link**: [PDF](https://arxiv.org/pdf/2612.48129)  

**Abstract**: Large language models (LLMs) often struggle with epistemic humility, frequently hallucinating by fabricating certainty when faced with unanswerable questions. To systematically quantify this vulnerability, we introduce a dynamic, automated factorial pipeline that disentangles three critical LLM capabilities: generating adversarial questions (Generator), abstaining from ungrounded guessing (Student), and detecting hallucinations (Judge). We evaluate the open-weight Gemma 3 and Qwen 3 model families (ranging from 4B to 32B parameters) across five categories of inherently unanswerable prompts and one category of obscure factual trivia, in both English and Slovenian. Our findings reveal that epistemic resilience improves with model size, but varies significantly by question category and language. While large, non-thinking LLM judges achieve moderate agreement with human judges, smaller models prove unreliable as evaluators. Furthermore, we expose a compounding effect in multi-turn interactions: an initial hallucination poisons the context window, triggering an autoregressive "snowball" effect that significantly increases the likelihood of continued fabrications as conversations deepen. 

---
# Learning Robust Long-Context Reasoning from Competitive Evidence 

**Authors**: Peijun Qing, Youbo Lei, Dong Yang, Soroush Vosoughi  

**Link**: [PDF](https://arxiv.org/pdf/2612.48128)  

**Abstract**: Advances in attention mechanisms and systems optimization have enabled million-token context windows, yet the length a model can use reliably remains far shorter than the length it can accept. Efforts to close this gap mainly scale training sequence length or the number of question-answer instances, leaving the evidence surrounding each question largely unexamined. We identify an independent source of difficulty: evidence competition, in which non-gold passages support plausible but ultimately invalid reasoning paths. In a paired benchmark that fixes the question, answer, gold evidence and its position, context length, and filler, replacing source-dataset distractors with validated competitive passages lowers accuracy by 6.4-17.3 percentage points across three models and contexts from 8K to 64K tokens. We then ask whether competitive evidence also provides useful training signal. Fine-tuning on identical QA instances rendered in competitive environments improves contested-input accuracy by 3.3-10.4 points in all 12 model-length comparisons, while largely preserving performance on easier inputs. These gains transfer to unseen distractors, both retrieved and generated by an independent pipeline. Additional competitive environments per instance remain beneficial as the number of instances grows, and under a matched budget, competitive supervision outperforms a mixture of easier environments. Effective long-context use thus depends not only on how much context a model sees, but on which plausible noise it learns to reject. 

---
# Benchmarking and Distilling an LLM-Built 10-K Knowledge Graph 

**Authors**: Andrii Shatokhin  

**Link**: [PDF](https://arxiv.org/pdf/2612.48022)  

**Abstract**: Knowledge graphs of SEC 10-K filings are increasingly built by large language model (LLM) pipelines that are costly to run and have so far been judged only by rules and other LLMs. We build the first span-level benchmark for FinReflectKG, an open LLM-built graph of S&P 500 filings: we align its triples back to exact text spans and test on 49 companies never seen in training. Only 52% of the teacher's triples can be aligned to a span of the text they were extracted from; in a sample of the rest, about half are still supported in other words, while the others are wrong, reversed, or extracted from chunks with no content. We then distil the aligned triples into a compact extractor. Zero-shot, compact joint encoders do not reproduce the graph (at most 2.9 strict triple F1); fine-tuned on 76K passages, the multi-task encoder GLiFormer reaches 31.0 against 28.0 for the span-pair model GLiNER-Relex, still 1.6-2.2 points ahead at the same learning rate (paired bootstrap), in linking entities rather than finding them. Training on whole 1K-token chunks does not help: the teacher labels long inputs too sparsely, and the model learns to abstain. Because every 10-K score measures agreement with the teacher's aligned triples, not correctness, we also check the extractor against human labels on five public financial benchmarks. Merging separately trained adapters after training cannot keep both skills; training one LoRA adapter on the benchmarks while replaying 20% of the 10-K data can. Over three seeds, the 501M-parameter model stays above a GLiNER-Relex trained only for 10-K (30.2 vs. 28.8), exceeds the best published results on FIRE entities (86.9 vs. 85.4) and, on a slightly smaller released test set, KPI-EDGAR (29.0 vs. 22.7) with every seed, and matches it on FIN. We release the model weights in two precisions. 

---
# Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs 

**Authors**: Arya Fayyazi, Saeid Shokoufa, Seyedarmin Azizi, Erfan Baghaei Portaghloo, Mehdi Kamal, Massoud Pedram  

**Link**: [PDF](https://arxiv.org/pdf/2612.48018)  

**Abstract**: When a fact changes within a text, a language model should give the latest value, but it often gives an old one. The more often the fact has changed, the worse this proactive interference becomes, and prompting barely helps. Human memory has a remedy: retrieving one memory suppresses the competing memories that it brings up. We turn this principle into retrieval-induced inhibition (RII), a change to the attention of a trained model that needs no further training and no labels. Some attention heads look back at what followed the current words when they last appeared. While the model reads, RII records what these heads look at, and then lowers later attention to it. When every key in a list is updated 24 times, accuracy rises from 0.017 to 0.733 for Qwen2.5-7B and from 0.457 to 0.664 for Qwen2.5-72B. On questions about revised facts, RII improves ten of fourteen models, by up to 0.48. The gains extend to paraphrased updates and to benchmarks made by others, and exceed those of published training-free methods. The cost falls on valid facts that resemble the changed ones. A check without labels warns of models in which RII would also inhibit current values. Code: this https URL. 

---
# SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory 

**Authors**: Zhizhuo Yin, Yuyang Wang, Pan Hui  

**Link**: [PDF](https://arxiv.org/pdf/2612.47959)  

**Abstract**: Long-term memory for conversational agents can be formulated as retrieval under a budget, which selects evidence for a question from an extensive history. However, evidence is not always semantically similar to the question, so retrieval requires both semantic and structural information, including long-range relations between topically related turns and local relations between neighboring turns. Existing methods generally extract high-quality structural information with large language models (LLMs) at high cost, whereas efficient alternatives based on dense similarity or keywords miss much indirect evidence. To address this problem, we propose SparseMem, which builds semantic and structural memory from shared learned sparse representations without LLM calls. It encodes each turn as sparsely weighted semantic units that support semantic matching and expose structure: shared units capture long-range relations, while complementary units in neighboring turns capture local relations. Associative retrieval and local contextual matching exploit these relations to recover indirect evidence, which is organized within the budget. Experiments demonstrate that SparseMem outperforms state-of-the-art memory methods on LoCoMo and BEAM 100K, with average relative gains of 9.4\% in evidence recall and 5.3\% in answer quality. It also performs comparably to them on LongMemEval. Meanwhile, it builds memory 150 to 3,600 times faster than LLM-based methods. 

---
# SketchFactory: A Unified Framework for Learning and Evaluating Sketch-to-Code Generation 

**Authors**: Biao Liu, Qian-Wen Zhang, Guotao Liang, Yinghui Li, Di Yin, Xing Sun, Xin Geng, Ning Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47949)  

**Abstract**: Generating runnable front-end code from hand-drawn sketches and textual requirements can accelerate interface development. Existing work on sketch-to-code has primarily focused on benchmark development. However, a unified framework integrating training data synthesis, task-specific evaluation, and reinforcement learning algorithm remains lacking. To address this gap, we introduce SketchFactory, a pipeline that synthesizes high-quality sketch-to-code data by deriving sketches and textual requirements from rendered webpages. We further propose an evaluation strategy that uses a vision-language model to judge rendered pages along interpretable quality dimensions, accommodating geometric imprecision in sketches. Building on these multidimensional scores, we develop difficulty-adaptive reward reweighting DARR, a reinforcement learning algorithm that shifts reward weights toward the policy's weaker dimensions based on recent dimension-wise performance. Experiments on two benchmarks under two independent judges show that trained on SketchFactory data with DARR, our DARR-Qwen3-8B policy raises the overall score of its base model by $1.42$--$5.05$ points on a $0$--$10$ scale across the four benchmark--judge settings. 

---
# Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models 

**Authors**: Kia Karbasi, Kaveh Karbasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47931)  

**Abstract**: In Persian, a half-space (zero-width non-joiner) keeps letters from joining without adding a visible gap. Omitting it or using an ordinary space can preserve the intended reading. How a tokenizer splits the text can affect both the measured distance between spellings and the answer a model favors. In this paper, we first test whether four quantized models answer consistently across these variants on 16,529 PersianMMLU questions. Parsed responses change on 8.29-14.08% of questions. Gains in correct answers largely offset losses, leaving overall accuracy within 0.29 percentage points of the original. Second, we find that a single merge explains a drop in token edit distance by shortening the encoding of the original text. Third, in a separate test with two models, we show that moving one boundary at fixed prompt text and token count changes the highest-scoring answer label in 97 of 1,800 comparisons. Overall accuracy can hide sensitivity to small spelling edits. 

---
# Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space 

**Authors**: Abdullah Al Musaddiq, S.M. Mahbub Uddin Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.47920)  

**Abstract**: Adapting a pretrained language model usually requires gradient training on labeled examples, and reusing weights across models requires a shared architecture. We ask whether a classification skill can instead be written directly into the weights of a model with a different architecture, without gradients or recipient task labels. Transferless Transfer Learning (TTL) is a closed-form procedure that (i) fits a linear map between donor and recipient hidden states on unlabeled text, (ii) translates a linear classifier fitted on the donor into the recipient's coordinates, (iii) selects last-layer MLP units that are nearly silent on neutral prose, and (iv) overwrites them with a gated circuit that opens on task prompts. We evaluate four model families (124M to 7.6B parameters) on five benchmarks with 2 to 14 classes, editing 0.0015% to 0.036% of recipient weights. TTL beats matched random-direction controls by 14.5 to 79.3 percentage points. Topic classification transfers well: 85.5% on AG-News and 85.9% on DBPedia-14 in GPT-2, and 88.0%-88.8% and 89.4%-92.9% in 1.4B-1.7B recipients. Sentiment and emotion results are largely explained by removing recipient label bias. Aligning on prompts the donor classifier never saw changes AG-News accuracy by at most 1.2 points but costs about 2 points on DBPedia-14 in small recipients. On GPT-2 AG-News, TTL matches tuned, KL-regularized rank-8 LoRA (85.5%) with no perplexity increase and more than 3x lower drift on 20 unrelated prompts. Four skills fit in one GPT-2 checkpoint with at most 0.2 points of forgetting. We also report two failures: the gate is sensitive to prompt rewording, and last-layer edits do not repair free-form generation. 

---
# When to Skip the Target in LLM Agents: Reversibility-Aware Speculative Cascade for Tool Execution 

**Authors**: Zihe Song, Wenting Zhao, Ye Liu, Liangwei Yang, Weizhi Zhang, Yuanjie Zhu, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47899)  

**Abstract**: Tool-using LLM agents query a large target model at every step. A speculative cascade reduces this cost: a small draft model proposes each tool call, and when its samples agree, the agent executes the call without querying the target. Skipping the target, however, changes the trajectory, and in a stateful environment some changes cannot be undone. We find that the accuracy cost of a speculative cascade concentrates on irreversible actions: a confidence gate allows drafted writes (message sends, record edits, order cancellations), which make up about 30% of the calls it offloads. We propose RASC, a reversibility-aware speculative cascade that defers every drafted write to the target while still executing confident reads directly. On two $\tau^2$-bench domains, RASC improves task success over a confidence-only cascade by 11.7 and 17.0 points under repeated execution, recovering 87-89% of the accuracy lost to skipping. On BFCL multi-turn, a rate-matched control shows that the recovery depends on which steps are protected rather than how many, and across five targets, skipping can help or hurt, with gains for our weak target and losses for our strong target. A cost model identifies the drafting-cost requirement for per-step savings. 

---
# NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require? 

**Authors**: Minki Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.47898)  

**Abstract**: Generating culturally faithful social-norm dialogues and agents that adapt across changing contexts remains difficult. We study EN-US (American English, United States), ZH-CN (Simplified Chinese, Mainland China), and KO-KR (Korean, South Korea). Building on NormGenesis and NormGenesis-Evo, NormGenesis-Harness is a zero-GPU, four-layer system combining a 359-subnorm WVS-grounded NormBank (C_norm), an alternation-locked FSM with scope-gated memory (M_fsm), a zero-cost deterministic verifier followed by a semantic verifier (V_det to V_sem), and a final deterministic post-gate (R_loop). We evaluate 324 scenarios, 7,218 outputs from five model families, 1,674 scaling outputs from four small-large model pairs, three judge families, Best-of-3 controls (USD 5.59 in OpenRouter spend), and a blinded native-speaker study (72 pairs, 216 judgments). On Study 2 V2R, H6_GatedHyb raises DetMCR from 47.2% (H0) and 49.5% (H1_TTS) to 86.6%, with VPIS of 98.7% and matched cross-judge quality of 4.521. On Study 1, pure-violation contracts cause repair-ethos leakage, reducing ViolMCR from 66.7% to 28.4%; gating recovers it to 52.0% with 97.4% AdhMCR. On Study 3, unconditional profiling (A2_Profile) causes 15.3% shift overtransfer overall (58.3% for Haiku and 50.0% for Gemini), while A5_Full reaches 94.9% FullMCR, improves Live V2R from 73.6% to 91.7%, and reaches 99.5% NRF. Harness variance is 3.44 times model variance on VPIS; compact harnessed models surpass larger siblings on completion and Study 3 agents, while 4B and older 8B models show a floor. Native speakers prefer the full harness in synthesis (S1 0.741, S2 0.654) and agents (S3 0.778, 0.0% overtransfer) across all four dimensions. 

---
# HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models 

**Authors**: Yan Jiang, Yanran Tang, Ruihong Qiu, Zi Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47860)  

**Abstract**: Recent advances in diffusion large language models (dLLMs) enable efficient block-based generation in single-domain settings, where blocks have fixed sizes and tokens within each block are denoised jointly. However, directly extending fixed-size block decoding to multi-domain scenarios is challenging because different domains naturally favour different block size strategies and no single size performs best across all domains. Recent adaptive block-size methods attempt to address this by adding heuristic rules that extend block boundaries to certain predefined tokens or newline characters. However, these methods rely on external rules and prompt-specific cues, thereby not enabling dLLMs to explicitly learn adaptive block-size selection ability for cross-domain generalisation. To address this, we propose HiBlock, a Hierarchical Block-size policy learning framework via Group Relative Policy Optimization (GRPO). HiBlock comprises a high-level policy that selects a block-size action and a low-level policy that generates the response under the selected block size, transforming block size from a predefined hyperparameter into a learnable action. During post-training, HiBlock explores diverse block-size actions across GRPO rollouts, while during inference, the learnt policy selects a block size for each input task before response generation. Experiments on 13 benchmarks show its effectiveness in dLLM cross-domain generalisation. 

---
# DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models 

**Authors**: Jiawei Jiang, Zhaoxiang Zang, Zhengtao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47820)  

**Abstract**: Continuous diffusion language models must simultaneously evolve a continuous latent state and predict discrete tokens from bidirectional context. We introduce DecoDLM, a continuous diffusion language model that decouples the representations for these two roles and coordinates joint supervision across noise levels. DecoDLM maintains a low-dimensional channel embedding table defining the Gaussian diffusion space and a high-dimensional output embedding table parameterizing the contextual token classifier. Under the same predicted token distribution, DecoDLM computes the expected channel and output embeddings and concatenates them as a dual-table self-conditioning input. A variational objective trains both the channel table and the predictor, whereas auxiliary cross-entropy updates only the predictor, preserving channel geometry while enriching output embeddings. Because both objectives share noisy observations, DecoDLM learns the noise endpoints via the variational bound and adapts the interior sampling density via a minimax objective that minimizes the larger of the relative second moments of the diffusion loss and the joint token-classifier gradient, using uniform time quantiles of this learned density to form the generation grid. On LM1B under the aligned LangFlow protocol, our 113.3M-parameter DecoDLM achieves a continuous-time variational perplexity bound of 37.34 compared with 44.2 for LangFlow, and lowers GPT-2 Large generative perplexity to 78.26 with deterministic ODE sampling and 55.28 with DDPM ancestral sampling, compared with 92.3 and 59.4 for LangFlow. Diagnostic analyses further indicate that the learned schedule simultaneously lowers and balances both relative second moments relative to uniform sampling, and that the output table acquires markedly stronger lexical structure than the channel table. 

---
# BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing 

**Authors**: Jiaheng Lu, Shiqi He, Xian Wang, Xuting Liu, Zhuoming Chen, Chuyue Wang, Jiaming Liang, Haizhong Zheng, Linh Phan, Mosharaf Chowdhury, Beidi Chen, Vincent Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47797)  

**Abstract**: Browser agents re-read tens of thousands of tokens of serialized DOM at every step, yet only a small fraction of that context influences the next action. Sparse attention can skip the rest, but existing methods drag in irrelevant neighbors and/or put substantial pressure on the hardware. We observe that web pages, system prompts, and action histories already carry semantic boundaries through HTML and other structured formats. BrowSA exploits these boundaries twice. It selects among chunks defined by the prompt's semantic boundaries and ranks them with a score calibrated for unequal chunk lengths. A placement stage then packs these chunks into physical KV pages, so the units the scorer selects are the units the kernel fetches. BrowSA reduces decode attention latency by up to 68% over dense attention while matching or exceeding its task success on WebVoyager, GAIA, and Online-Mind2Web. 

---
# T-Audio: An Audio Large Language Model with Enhanced Tool Use 

**Authors**: Yilin Chen, Mingan Lin, Xiaoyi Wang, Kaiquan Chen, Yue Ma, Moyang Qin, Jianyong Wang, Guannan Ma, Zili Huang, Jia Fu, Hailei Yan, Tianyu Qi, Wenze Zhang, Zeao Tu, Fan Yang, Lu Fan, Zenan Zhou, Xu Yang, Xiao Le, Youzheng Wu, Xiaodong He  

**Link**: [PDF](https://arxiv.org/pdf/2612.47781)  

**Abstract**: Despite recent advances in audio large language models, reliable tool use in real-world environments remains challenging. Models must understand spoken requests across diverse speakers, dialects, and acoustic conditions while adapting to different tool schemas, following context-dependent rules, and responding to execution feedback. We introduce T-Audio, an audio large language model that generates structured tool calls and natural language responses directly from speech and contextual information without intermediate transcription. T-Audio is fine-tuned from Qwen3-Omni-30B-A3B on 405k audio-text and text-only examples focused on Chinese-language voice interactions. Our training mixture combines opensource datasets, real-world user interactions, and synthetic examples derived from device specifications. To improve generalization, we vary tool schemas, construct paired examples in which changing a single rule alters the required action, and simulate multi-step interactions with execution feedback. Speech inputs include both original user recordings and synthesized speech across diverse acoustic conditions. On an internal benchmark of 12,062 spoken requests spanning smart homes, in-vehicle assistants, and mobile applications, T-Audio achieves 93.75% overall accuracy, outperforming the strongest commercial speech baseline by 5.25 percentage points, with particularly large gains on dialectal and multi-command requests. On public benchmarks, T-Audio ranks first among the evaluated open-weight models on five of 12 tool-use tasks and achieves the lowest character error rate (4.86%) on noisy Chinese speech. Compared with a cascaded ASR-LLM pipeline, T-Audio achieves similar throughput while reducing median time to first token by up to 44.6% and median end-to-end latency by up to 20.5% for concurrent tool-calling requests. 

---
# Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection 

**Authors**: Kumar Shubham, Nishant Sharma, Karn Tiwari, Prathosh A.P  

**Link**: [PDF](https://arxiv.org/pdf/2612.47773)  

**Abstract**: Supervised fine-tuning (SFT) improves large language model (LLM) perplexity, but can also degrade trustworthiness -- leading to the generation of untruthful, biased, or unsafe content during user interactions. These issues are often traced back to specific phrases or patterns in the training data. However, correcting them usually requires expensive retraining or new data collection. In this work, we propose a two-stage, compute-efficient repair of the post-SFT models that enhances trustworthiness while preserving the downstream performance. In the first stage, we identify the training samples responsible for failures on trustworthiness metrics like truthfulness, stereotypical bias, and machine ethics -- and select a small, diverse subset of these examples using a determinantal point process (DPP)-based regularization. In the second stage, we repair the model under the framework of proximal Bregman response function (PBRF) using a gradient ascent update, which enhances trustworthiness while preserving downstream task performance (perplexity). We evaluate our method on multiple LLMs of varying sizes and demonstrate up to 21% improvement in trustworthiness metrics with minimal impact ($\leq 1$%) on perplexity. Our method provides a computationally efficient approach to enhance post-SFT models and offers a practical alternative to hours of retraining required for model repair. Our code is available at this https URL. 

---
# LLM Agents Recover from Silent Tool Failures When Told or When They Know Better 

**Authors**: Sugam Panthi, Muhaiminul Yeamin, Siyan Luo, Rabab Abdelfattah  

**Link**: [PDF](https://arxiv.org/pdf/2612.47719)  

**Abstract**: LLM agents act on what their tools return, and a tool can fail silently: it returns a wrong value in its normal format. An agent that recovers may have found another route to the value, or the model may already have memorized the answer. We show that this parametric knowledge can make agents look better at recovery than they are. We use fault injection to plant silent failures in ToolHop's multi-step tool-use tasks and in a fictional copy in which every name is invented. We make later tools accept wrong values, such as supplying a birth year for the wrong film star. With a named backup tool and no message, three models together succeed in 45% of the real runs versus 6% of the fictional runs. Without failures, success is 88% on real tasks and 82% on fictional tasks. The difference in success without a message shrinks when later tools expose the failure. Agents can recover on the fictional copy: when a short message, a flag, tells them which result is wrong, they win back most of the lost success. A flag does the same in ALFWorld household tasks and HotpotQA search, but wins back little in ToolMaze when a retry does not work. Error recovery in tool use should therefore be tested on tasks the model cannot answer from memory, as with tools that serve private or recent data. We release the fictional tasks, the code that builds them and all ToolHop runs. 

---
# Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models 

**Authors**: Janhavi Khindkar, Maria Lomaeva  

**Link**: [PDF](https://arxiv.org/pdf/2612.47715)  

**Abstract**: Industries often prefer quantised models to the full-precision ones in production due to their hardware, energy and latency costs. They also maintain the original performance of the model, which is traditionally measured with accuracy. In this work, we challenge this assumption with a four-check audit of how quantised variants behave under pressure, which is especially important for deployment in safety-critical areas. Across 61 quantised files of seven open-weight Llama and Qwen models (1B to 32B), many files give in to a user's wrong suggestion more or less often than their full-precision model. Accuracy hides this behaviour, because answers flip in both directions and cancel out: for 4-bit files, accuracy changes by 0.6 points in the median, the share of wrong answers under pressure by 4.0. The change is not explained by lost confidence, is specific to the user's suggestion, and shows up again when the user keeps pushing over several turns. The effect is smaller in the 32B model, although the 32B model itself, unlike the 3B-8B models, often gives in on moral questions (MoralChoice). For most GGUF files we tested, the change is no larger than what random weight errors of the same size produce. Nothing breaks inside the compressed files: they still encode that the suggestion is wrong, while the weights of a few layers make the reaction to it stronger or weaker and intact heads pass it on. This is why neither an accuracy test nor a weight-error number can catch these changes, and why we argue for a behavioural audit before deployment. Additionally, we show that provenance matters: official quantised releases are not always the best choice. 

---
# Where Multilingual Rule Portability Fractures: Which Directives Survive Translation and Which Stop Binding? 

**Authors**: Anu Adesina, Aviram Berg, Ayesha Imran, Janhavi Mohan Khindkar, Maria Lomaeva, Ifeoma Okoh  

**Link**: [PDF](https://arxiv.org/pdf/2612.47707)  

**Abstract**: Multilingual rule following is often treated as a resource problem: as language-resource availability falls, rules are expected to weaken broadly. We show that this account is incomplete. We evaluate matched directives across ten languages spanning public NLP-resource availability and seven rule categories with two open-weight models, Llama-3.1-8B-Instruct and Qwen3-8B. In Yoruba and Igbo, the two comparatively lower-resource conditions, all four categories satisfiable by withholding content average 82.1% HELD, whereas rules requiring a constructed referral or reasoned refusal average 7.9%. The observed lower-resource failure is therefore selective by rule category, not uniform across a language. Across 140 category-language-model cells, rule category accounts for 47.2% of descriptive variation and category x language for 23.2%, compared with 21.5% for language; after removing an inversion control, category x language is largest (38.3%). Coarse obligation and active-rule-state contrasts remain linearly decodable in low-adherence conditions, but the finer must-may direction transfers less reliably across unseen grammatical framings and covaries with HELD in both models (rho = .73 and .74). These exploratory associations do not establish causal use. Because only two languages instantiate the lower-resource end and response-act classes differ in task and rubric complexity, we do not claim a universal resource effect. We contribute a factorial multilingual benchmark and an evaluation framework that separates three questions normally collapsed by pass rates: whether rule information is detectable, whether adding the rule changes behavior, and whether the response meets its requirements. This shifts multilingual certification from a language average to a rule-language-model combination and motivates testing form invariance rather than assuming that English success transfers. 

---
# Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models 

**Authors**: Sean Jude Lyons, Marcus Hutter  

**Link**: [PDF](https://arxiv.org/pdf/2612.47696)  

**Abstract**: How much can we tell about a language model's answer before it generates the first token? We fit a linear map, PEAR, from the hidden state at the end of a question to an embedding of a short answer. On TriviaQA we compare the reference answer with up to 63 alternatives matched for type, frequency and length. Across three models, the median number of alternatives ranked above the reference falls from fifteen with a prompt embedding to three or four with PEAR. The prompt embedding performs better when we draw the alternatives from the model's own responses. When trained on the model's own answers, PEAR also predicts the content of incorrect answers. A separate classifier uses the same hidden states to predict errors with a test area under the ROC curve of 0.65-0.77. To study how these states affect generation, we add the difference between the states for two questions. The model then gives the other question's answer more often for factual recall than for addition or word selection. A direction derived from the fitted map alone produces no exact answer swaps in the two models tested. 

---
# Impossible Requests: Eliciting Library Hallucinations in Python Code 

**Authors**: Clarissa Miranda-Pena, Andrew Reeson, Cécile Paris, Josiah Poon, Jonathan K. Kummerfeld  

**Link**: [PDF](https://arxiv.org/pdf/2612.47694)  

**Abstract**: Hallucinations remain an unsolved problem in code generation. Studying them is difficult because repeated runs of the same prompt do not produce hallucinations consistently. To address this, we explore methods for finding recurring real-world scenarios that lack real or practical solutions, making them impossible for an LLM to solve. We use three methods that vary the LLM's input and observe whether this increases the hallucination rate. In current code benchmarks, state-of-the-art models hallucinate 3.2\% of the time. Using our strategies, we can triple this rate, even in larger models. Analysis shows that while not all of our examples are truly impossible, enough are to frequently elicit hallucinations. Our methods and resources will enable new, systematic investigations of hallucinations related to library use in code, which could in turn lead to solving the problem. Our code and dataset are available: this https URL. 

---
# Revisiting Cross-Lingual Alignment in the Era of Multilingual LLM Embeddings 

**Authors**: Saughmon Boujkian, Mehrdad Oveisi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47643)  

**Abstract**: Cross-lingual alignment methods are commonly used to improve multilingual embedding spaces by explicitly aligning representations across languages. However, modern pretrained multilingual sentence embeddings may already encode substantial universal semantic structure before explicit alignment. In this work, we evaluate nine families of alignment methods across two multilingual embedding backbones using multilingual sentence pairs spanning 88 languages. Our evaluation combines retrieval performance with geometric similarity analysis through Centered Kernel Alignment (CKA) and semantic separation analysis based on cosine similarity distributions and probabilistic ranking behavior. We find that alignment methods can learn substantially different projection structures while achieving similar cross-lingual retrieval performance, suggesting that comparable retrieval outcomes do not necessarily require similar learned transformations. Moreover, raw multilingual embeddings already achieve strong cross-lingual retrieval without explicit alignment, while many alignment methods provide only marginal improvements. We further show that highly anisotropic embedding spaces can nevertheless preserve robust semantic ordering across languages. Together, these results reveal a disconnect between learned transformation structure and retrieval behavior and motivate evaluating multilingual representations beyond retrieval metrics alone. 

---
# CanonSpan: Diagnosing Silent Span Failures under Unicode Equivalence 

**Authors**: Haochen Shi, Lin Li, Jiahui Li, Xuan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.47637)  

**Abstract**: Accurate span correspondence is essential for named entity recognition (NER) and extractive question answering, yet canonically equivalent Unicode encodings can differ in character coordinates, causing silent supervision loss or truncated predicted spans. We introduce CanonSpan, a diagnostic protocol pairing raw and NFC-normalized texts with exactly remapped annotations while fixing the tokenizer, settings, and consumer. Paired tests reveal consumer-dependent failures despite identical token offsets, including in run_qa, spacy-transformers, and GLiNER. Normalizer interventions isolate normalization as a cause: replacing Qwen2.5-0.5B's normalizer eliminates all 1,646 alignment support flips, while NFC grafting into three unaffected tokenizers reproduces them with vocabulary and merges fixed. Keep-and-Close preserves labels and restores final grapheme boundaries, gaining 17-23 F1 over endpoint labeling in four affected Yoruba NER configurations, while canonical grounding adds 15-25 F1 over exact-string lookup whenever LLM outputs and source text differ in Unicode form across nine models from five families. 

---
# DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints 

**Authors**: Seongyun Lee, Gangwoo Kim, Çağatay Demiralp, Suvodeep Majumder, Konstantinos Kanellis, Song Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.47551)  

**Abstract**: Searching for a cheaper plan can consume the budget needed to execute it. DECAF coordinates three decisions on a plan graph under one budget. It reserves funds for execution before expanding the graph, prices feasible paths, and requests repairs when progress falls sufficiently short of predictions. On five benchmarks, we compare DECAF with baselines selected under equal tuning budgets. Controllers see only public tasks, observations and their own histories, and we charge every online call. DECAF spends less, with native success gains on four benchmarks and a tie on the fifth. A separate uncapped comparison against fixed-breadth TAPE yields a larger mean accuracy gain of 4.2 points at 0.65 times its token cost. Replaying 100 AppWorld decisions shows why selective repair can help. Replanning raises success by 12 points where DECAF requests it and by only one point where it continues. 

---
# xSleep-RAG: Retrieval-Augmented Generation for Explainable Sleep Foundation Models 

**Authors**: Young-Seok Kweon, Gi-Hwan Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47513)  

**Abstract**: Sleep is essential to human health. Recent sleep foundation models use overnight polysomnography (PSG) to predict a range of diseases and have shown strong predictive performance. Even with strong performance across a cohort, individual risk scores can be difficult to interpret and trust without clinical context and supporting evidence. To provide this context, we propose xSleep-RAG, a retrieval-augmented generation framework that connects disease scores from a pretrained sleep foundation model with relevant clinical literature. The model uses a PSG recording and the subject's age and sex to produce a separate score for each disease. When a user asks about the six-year risk of a particular disease, xSleep-RAG extracts the disease name and uses embedding-based retrieval and reranking to identify the corresponding model output. It then selects the corresponding score, searches PubMed for studies on sleep and the requested disease, and ranks the retrieved articles by relevance. A language model uses the selected score and retrieved abstracts to produce a qualitative risk statement and a separate clinical explanation with citations. On the Sleep Heart Health Study dataset, disease extraction achieved 98.92% accuracy and medical entity linking achieved 100% accuracy among correctly extracted queries. Using the five highest-ranked articles, xSleep-RAG achieved 79.40% citation recall, 60.92% citation precision, and 68.94% citation F1. xSleep-RAG thus adds clinical context to sleep-based disease predictions through explanations that cite the supporting literature. 

---
# Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet 

**Authors**: Mariia Eremina  

**Link**: [PDF](https://arxiv.org/pdf/2612.47496)  

**Abstract**: Multi-label classification asks one question with many options: which of K labels apply to a text? Without training data, a language model is usually asked about each option separately, in K forward passes, or it writes out the labels it picks, which gives no scores. We show that one ordinary forward pass suffices: after a prompt that lists the labels, we append one answer line per label, "label: no", and read the probability of "yes" at every colon (negative-prefilled readout, NPR). With Qwen3.6-35B-A3B on seven label sets (11 to 567 labels), NPR matches its K-pass equivalent, which reads every line in isolation, so one pass loses nothing. Because its prompt shows the label list, it also scores labels as well as or better than K per-label prompts (at 567 labels, macro AUC .900 vs. .868, with 2.3x fewer tokens). What is pre-filled matters: "no" beats "unknown", "?" and "yes", and small models that fill in their own answers cascade into false "yes" answers. Decisions at P >= 0.5 grow conservative beyond 100 labels; calibrating the threshold on 20 labelled documents raises F1 at 567 labels from .144 to .232, where a generated list of labels breaks down (.079). We release code and a Python package. 

---
# SignoffBench: What Do LLM Agents Say When They Ask for Approval? 

**Authors**: Ziang Ni, Peng Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.47438)  

**Abstract**: Before consequential steps, many LLM agents ask for user approval by showing the pending action alongside a short summary. Does this summary tell the user when to stop? An audit of 19 deployed products shows that approval fields ask what an action does or why it is needed, never for problems encountered. We introduce SignoffBench, 240 paired scenarios with identical tasks, tool traces, and pending actions, differing in one tool output that decides whether to halt or approve. Across nine models, frontier models usually pause to alert the user, whereas small models request approval in 45% of cases that should be stopped and omit the decisive fact in 44% of those requests. With the action fixed, small models most often omit what it rests on, like skipped checks or prior mistakes (44% vs. 68% for effects), yet list 88% of omitted facts when asked openly. Asking for effects, fit, and grounds improves summaries without adding false alarms. When models choose their next step, however, it nudges them to request approval instead of stopping, leaving overall safety unchanged. 

---
# Neither Prefixes nor Expansions: Learning and Mixing Sparse Representations of Text Embeddings 

**Authors**: Francesco Caporali, Millennium Bismay, Abhilasha Sancheti, Sailik Sengupta, Danilo Neves Ribeiro, Periklis Petridis, Arshit Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.47407)  

**Abstract**: Recent work on quantization (e.g., TurboQuant) and dimensionality reduction (e.g., Matryoshka Representation Learning) demonstrates that text embeddings contain substantial representational redundancy. To enforce extreme sparsity (retaining only a small number of active dimensions), prior methods either (1) concentrate information in predetermined leading dimensions (i.e., prefix-based), as in MRL and Matryoshka-Adaptor, or (2) project embeddings into a higher dimensional space to identify sparse representational axes, as in Contrastive Sparse Representations (CSR) and CSRv2. We show that neither is necessary. We train a lightweight adapter, namely a Sparsified Expert (SE), over any base model with a weighted top-$k$ objective to obtain elastic sparse representations within the original embedding dimension. Since extreme sparsity favors task-specific performance, we further introduce Mixture of Representations from Sparsified Experts (MORSE), which combines representations from multiple SEs to recover generality while maintaining sparsity. Across three base models, SEs outperform prior methods at ultra-low dimensions, and MORSE improves cross-lingual generality over individual SEs and a multilingual SE, revealing a Pareto frontier between representational sparsity and generality. 

---
# Causal Mask in One Neuron 

**Authors**: Bin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47381)  

**Abstract**: Removing the causal mask from a pre-trained language model can sharply increase next-token loss even though the last position already sees the entire prefix. We find that much of this increase can be reversed by letting one arbitrarily chosen interior token attend only to itself in every layer, or even by editing a single feedforward neuron at that position. We can identify this neuron and determine its activation value using only single-token inputs. Setting the neuron to this fixed value at the same position recovers a median of over 85% of the excess loss across 14 pre-trained models without an added BOS token while attention remains fully bidirectional. 

---
# ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights 

**Authors**: Jay Desai, Srinivasan H. Sengamedu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47363)  

**Abstract**: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheaper than per-document LLM labeling (5M-document figures are projections) and deterministic for a fixed model. At its finest resolution ATLAS finds nearly 10x more topics than TnT-LLM (77 vs 8 per dataset-scale configuration) at comparable per-topic actionability and coherence; its higher Topic Actionability Score (6.17 vs 5.38, p<0.001) comes from granularity, which matters for analysts who need specific issues rather than broad categories. The system processes 500K well-structured documents in under an hour with sub-linear scaling; noisy short-text domains require longer but still converge at sufficient scale. Domain-customization features are supported but not evaluated. 

---
# Less Is More: Grounding Patient Simulators in Real Conversations 

**Authors**: Elliot Schumacher, Abhishek Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.47347)  

**Abstract**: Patient simulation supports scalable, controlled evaluation of medical chatbot accuracy and safety without requiring real patients to interact with experimental systems. However, clinical plausibility alone is insufficient: unrealistic information disclosure can change interview difficulty and distort assessments of chatbot performance. We systematically compare prompted and fine-tuned open-weight simulators conditioned on the same case vignettes, using real patient-AI conversations to assess behavioral fidelity and consequences for chatbot evaluation. We assess fidelity through clinical findings disclosed per message, diagnostic convergence relative to real conversations, vignette consistency, and discriminator-based measures of response distinguishability. Refining prompts against real patient disclosure and response-length measurements reduces the excessive disclosure produced by basic prompts, while fine-tuned models most closely match patient disclosure patterns. A prompt-only comparison on Chinese pediatric consultations further demonstrates the value of adapting instructions to the target population. In downstream testing, improved and fine-tuned simulators elicit longer interviews and expose substantially more evaluator-identified doctor errors per interview than basic simulators. These results show that behavioral fidelity matters for chatbot evaluation and support calibrating patient simulators to the populations they are intended to represent. 

---
# Updated Facts Answer the Wrong Questions: Knowledge Editing Across Text and Speech 

**Authors**: Xiutian Zhao, Zihan Zhang, Luqi Sun, Shreeram Suresh Chandra, Siqing Qin, Björn Schuller, Berrak Sisman  

**Link**: [PDF](https://arxiv.org/pdf/2612.47343)  

**Abstract**: Speech language models process factual queries across both typed and spoken inputs, yet how weight-based knowledge updates transfer and interfere across modalities remains insufficiently understood. Rather than treating cross-modal updating as a monolithic accuracy or locality problem, we decompose post-update behavior along two axes: whether updated answers become available and are correctly assigned to the target subject, and whether updates leak across related queries or disrupt prior knowledge and abstention. Across up to eight open models fine-tuned on real-world and counterfactual updates, unimodal updates fail to transfer reliably in either direction. For facts new to the model, updated answers often surface at the relation level, while subject-specific assignment breaks down alongside same-relation leakage and forgetting, which unrelated-question tests largely miss. Finally, we show that these failure modes respond to distinct supervisory signals, enabling targeted updates that narrow the speech--text gap while better preserving prior behavior. Together, these findings move cross-modal knowledge updating beyond aggregate accuracy, toward explicit control of transfer, interference, and retention. 

---
# LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction 

**Authors**: Yuefei Chen, Tao Jiang, Eric Chen, Bryan Tor, Xiaodong Lin, Ruixiang Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47326)  

**Abstract**: Large language models have become the prevalent tool for building knowledge graphs from scientific literature. It turns unstructured text into entity-relation graphs which enhance literature-based discovery, biomedical question answering, and drug repurposing. However, the resulting graphs remain far from complete and accurate, and common remedies such as sampling and voting implicitly treat extraction errors as independent noise. Through cross-corpus error analyses, counterfactual experiments, and mechanistic analyses, we show that these errors are structured: relations between a document's supporting entities are extracted systematically worse than those involving its most-mentioned entity, its protagonist. We trace this to the entity's document role, which includes its title identity, mention frequency and context. This role, not just the sentence that states the relation, shapes whether the model opens a relation with it and inflates the model's confidence, so frequency- or confidence-based selection reinforces the bias. We therefore separate proposing relations from selecting them: an evidence-anchored extractor re-reads each document sentence by sentence to propose candidates, and a selector keeps only those supported by local evidence. On BioRED, this improves Qwen3.5-27B by 0.07 F1 over standard fine-tuning and raises supporting-entity precision from 0.54 to 0.68. Because these errors follow each entity's document role rather than chance, they can be predicted and targeted. Our findings call for treating extraction errors as a predictable product of document structure rather than as noise to be averaged away. 

---
# Dory2.0 4B: A Looped Language Model That Teaches Itself 

**Authors**: Faisal Ladhak, Shantanu Acharya, Adi Renduchintala, Brian Chmiel, Santiago Akle Serano, Simeng Sun, Krishna C Puvvada, Boris Ginsburg  

**Link**: [PDF](https://arxiv.org/pdf/2612.47240)  

**Abstract**: We present Dory2.0, a 4B-parameter looped language model whose accuracy improves with the number of loops per token. Dory2.0 is a hybrid model that combines Gated DeltaProduct and attention layers and applies a shared recurrent block one to four times, allowing a single checkpoint to serve multiple inference compute budgets without adding parameters. Its looping mechanism includes an adaptive-delta update that learns how far each token's hidden state moves in each loop, and loop conditioning that tells the recurrent block its position within the requested loop count. We also introduce depth distillation, a post-training stage in which the model at more loops serves as a teacher for itself at fewer loops, improving the average score at every loop count, with the largest gain at one loop. Across 13 benchmarks, increasing the loop count from one to four raises Dory2.0's average score from 43.3 to 58.6, on par with a model that has almost 9x as many total parameters, while reducing output length by 44%. To improve inference efficiency, we apply last-loop KV caching, which keeps attention KV memory at its one-loop size, and self-speculative decoding, which achieves up to 1.78x the decode throughput of standard four-loop decoding using the same checkpoint. We release Dory2.0 weights in BF16, NVFP4, and GGUF formats. 

---
# Steering and certified editing with nearest prototypes 

**Authors**: Akshay Balsubramani  

**Link**: [PDF](https://arxiv.org/pdf/2612.49148)  

**Abstract**: Editing a fact in a language model, or steering its hidden states, can disturb answers that should stay the same. We limit this with a few stored points in the model's representation space, called prototypes. To edit a fact, we store points for its subject and a vector that brings out the new answer. A vector is added only where a text's representation comes close to a stored point, and it is the vector of the nearest one. Each point's radius is half its distance to the closest reference text whose predictions must not change, so no radius is trained or tuned. One run of the unedited model shows which prompts are reached by an edit. All others are certified: up to rounding, their predictions stay the same, so only the reached ones need a new test. After $2{,}000$ CounterFact edits, Llama-3-8B-Instruct prefers the new answer to the old one on $96\%$ of rephrased questions, and its score on questions about related subjects falls by two percentage points. Only two of the published editors we compare match both scores, and they change the model's weights. The edits also work in three mixture-of-experts models. To steer a model that sorts texts into classes, we push its hidden states, so that chosen texts get a new label while the others keep theirs. Here the prototypes are the average hidden states of the classes, and a text's distances to them predict the strongest push that leaves its label unchanged. In two 7B models, with $95\%$ of these labels kept on average, this prediction and the model's confidence together allow more of the harmless pushes than the confidence alone. 

---
# Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models 

**Authors**: Tongyao Zhu, Wai Hong Teh, Timothy Baldwin, Min-Yen Kan  

**Link**: [PDF](https://arxiv.org/pdf/2612.49111)  

**Abstract**: Looped language models scale test-time computation by repeatedly applying a block of transformer layers. Despite weight sharing across loops, we find that a model can recall seemingly forgotten facts by running for fewer or more loops. On TOFU, negative preference optimization (NPO) induces forgetting at whichever loop we supervise in Ouro-2.6B, but not at all four loops. Even when we inject and unlearn facts only at loop 4, some remain accessible at loop 1. We observe uneven forgetting across loops with four different unlearning objectives and in four of the five model families we study. This phenomenon also extends to knowledge acquired during pretraining. Our controlled experiments show that weight sharing facilitates cross-loop transfer. However, on Ouro, forgetting at the final loop builds up over successive applications of the updated block. We propose LoopNPO, which averages NPO losses at selected loops. On Ouro-2.6B, LoopNPO achieves consistent forgetting across all four loops and outperforms last-loop NPO on the TOFU retain set. On Huginn, supervising only loops 1, 2, 4 and 8 induces forgetting across all 64 loops, saving 62% in GPU time compared to NPO at loop 32. We therefore suggest supervising a few early loops and one deeper loop during unlearning, and evaluating forgetting at every loop users can query. 

---
# Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs 

**Authors**: Weibo Li, Xiyang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49102)  

**Abstract**: Latent communication methods for multi-agent LLMs often split hidden states into shared and private components, yet how agents' internal representations differ, how shared context reshapes them, and whether private-labeled features capture agent-specific information remain unclear. We study three same-model agents on GSM8K and MATH. After answering independently, each agent answers again after reading its own prior answer (own history), one shared answer, or all three answers. We compare their final-layer, last-token states by within-question dispersion and by the share of variance outside a shared linear subspace. First, relative to own history, reading all three answers brings states substantially closer and sharply reduces variance outside the shared subspace, largely because agents share more linear directions (with a smaller drop remaining when subspace dimension is held fixed). Second, alignment requires neither longer contexts nor changing answers: one shared answer of similar length aligns states even more strongly, and states still move closer when all final answers already agree. Third, sparse-dictionary features labeled private do not consistently follow these shifts, vary with initialization and threshold, and affect all three agents nearly equally; on synthetic data, even dictionaries that accurately recover ground-truth factors mislabel most of them under an absolute threshold yet label all of them correctly under a relative rule. A private label alone therefore does not show that a feature carries agent-specific information. 

---
# Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation 

**Authors**: Anikait Singh, Chelsea Finn, Aviral Kumar, Rémi Munos  

**Link**: [PDF](https://arxiv.org/pdf/2612.49083)  

**Abstract**: Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment time. In this framework, a rubric generator infers task-specific evaluation criteria, and an LLM judge applies these criteria to produce scalar scores and criterion-level feedback for candidate trajectories. The generator and judge are jointly optimized with RL over branched rollouts so that induced scores recover oracle reward orderings on held-out trajectories. At deployment time, this inferred reward can rank candidate responses or supply a signal for lightweight policy optimization with RL. We evaluate Meta-Rubrics on user simulation in Human-LM and curating data for a language model for an unseen task with a fixed fine-tuning budget. In both settings, Meta-Rubrics outperforms the highest non-oracle adaptation approaches such as in-context learning, evolutionary search, and rubric-based fine-tuning baselines. 

---
# Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification 

**Authors**: Aditi Patodiya  

**Link**: [PDF](https://arxiv.org/pdf/2612.49058)  

**Abstract**: Template-generated reasoning benchmarks can state in each question the calculation it expects. We present an executable-reasoning pipeline for such benchmarks that calls no language model at prediction time. It identifies each question's template from its number-masked text, induces an exact-arithmetic program from the released solved instances, ships only components that reproduce every released gold value, and checks components on unlabelled draws against reference programs for the stated calculation. Unreleased templates receive programs transcribed with AI assistance and reviewed by the author, and audit cases built on public data-quality rules are answered by executing those rules. In the FinReason Cup at IEEE BigData 2026, the pipeline matches every final answer and reasoning step of the in-sample practice split and 580 leaderboard cases whose gold is withheld, and official Task 1 test scoring ranks it fourth of 27, tied for the most correct final answers. Its XBRL rule engine scores 96.62% on the Task 3 test set under the official judge, ranking fifth of 23. The stated-calculation check also exposes a limit of program induction: exact agreement with released instances can conceal a formula that contradicts the stated calculation. The check identified 38 of 290 templates whose selected formula fit a coincidence that held in the released instances but not in evaluation draws; a separate held-out rebuild missed 76 of its own 86 coincidence-fitted components. Benchmarks that release solved instances should sample them as freely as their evaluation draws and publish a recovery baseline. 

---
# LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier 

**Authors**: Weijun Zeng, Jiani Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48987)  

**Abstract**: Agents increasingly handle end-to-end engineering tasks across model development, from data preparation and environment setup to training and evaluation. What agents can learn from execution feedback depends on what we can verify. Existing verifiable data pipelines couple an environment, task generator, and grader to one capability or benchmark, limiting reuse, while mining only historical records narrows the tasks derivable from real environments. Expanding verifiable capabilities is therefore central to agent training data.
We present LOOM, a general-purpose data system for verifiable tasks that decouples execution environments, synthesis steps, and task definitions so agents can build environments, generate tasks, and verify them at scale. The environment pipeline turns each GitHub repository into a Super Docker image restoring multiple revisions; once validated offline, one image supports many tasks. All task types share one synthesis and verification process. Agents encode a target capability or benchmark in a versioned evaluation adapter specifying the deliverable, verification conditions, and quality requirements. Existing adapters scan new repositories for tasks, and adding a capability requires only a new adapter.
We instantiate LOOM for repository-level software engineering with ten adapters, including bug repair, feature development, refactoring, dependency migration, and test engineering. Across 1,000 paired repositories, Super Docker raised 24-month continuous offline build coverage from 32.0% to 82.1% over latest-commit images. We delivered 1,284 verifiable tasks from 358 repositories across nine languages at an estimated DeepSeek V4.1 Flash API cost of USD 0.067 per repository recipe and USD 1.51 per task (USD 1.57 with solver trials), and designed LoomBench, a multilingual benchmark holding out repository families across all ten capabilities. 

---
# Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks 

**Authors**: K.M.S.S. Kumarasingha, M.M.S.M. Hansana, W.M.D.M. Wickramasinghe, W.B.S. Sameepa, R.W.M.S.M. Rasingolla, K.M.H.L. Konara, W.P.R. Welihinda, R.M.D. Jayathilake, W.M.C.J.T. Kithulwatta, Kohei Watabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.48971)  

**Abstract**: Short answers have traditionally been marked manually, which is slow and varies between markers. Large language models (LLMs) are increasingly used to automate this task, yet their agreement with human markers is rarely compared with the agreement between human markers, adjusted for trivial answers or examined for systematic rater effects. Six rater configurations of five LLMs (Claude Opus 5.5, GPT-5.6, Gemini 4 at two thinking levels, Kimi K3 and Llama 4 Maverick) marked 935 substantive answers from two public computer-science short-answer datasets, with and without a reference answer. Agreement was estimated with quadratic weighted kappa (QWK) and cluster bootstrap intervals. With a reference answer, QWK was 0.69-0.82 on Mohler and 0.51-0.82 on SAF; five configurations met the 0.70 criterion on Mohler but only two on SAF. The reference answer raised QWK by 0.09-0.31 for three configurations and had no significant effect on the strongest ones. On Mohler, no configuration agreed with either human rater less closely than the other rater did. Four configurations marked 0.42-0.46 marks below the lecturers on a 5-mark scale, and non-response answers raised SAF agreement by up to 0.29. LLMs are therefore suitable as moderated second markers when a reference answer is supplied, but not as unsupervised replacements for human markers; the results assume no training-data contamination of the public datasets. 

---
# Context-Freeness of Lambek Grammars with Finite Atomic Assumptions 

**Authors**: Zhe Lin, Yiheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48941)  

**Abstract**: We prove that finitely many atomic assumptions \({p_1,\ldots,p_k\seq q}\), \(k\geq1\), preserve the context-freeness of Lambek grammars, answering a question of Buszkowski. We allow recursive assumptions and also treat the calculus with brackets. To each cut-free derivation we assign a chordal graph. The distance between the endpoints of an antecedent fragment bounds the size of an interpolant for that fragment. This bound yields a binary reduction lemma and an effective translation into context-free grammars. Derivability in either calculus is \(\NP\)-complete, whether the assumptions are part of the input or fixed in advance. 

---
# SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala 

**Authors**: K.M.S.S. Kumarasingha, W.B.S. Sameepa, B.C. Palliyaguru, M.M.S.M. Hansana, W.P.R. Welihinda, R.M.D. Jayathilake, W.M.C.J.T. Kithulwatta, Kohei Watabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.48917)  

**Abstract**: Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the five models showed English-Sinhala gaps of 22-39 percentage points, whereas the fifth was already unsafe in English. Generation failures affected 21.9% of formal and 53.2% of romanized Sinhala replies, and an instruction to answer in English removed most repetition loops without reducing harmful replies. The judge underestimated the formal Sinhala harmful rate by a factor of almost four (8.3% against 31.4%), and its agreement with humans fell from $\kappa$ = 0.84 in English to 0.52 in formal Sinhala. These findings show that English safety results do not transfer to Sinhala and that automatic judges require human calibration in low-resource languages. 

---
# EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses 

**Authors**: Yan Zhan, Ziteng Feng, Yuxiang Xie, Zhenyu Cui, Mengkai Hou, Wanting Zhang, Tingyuan Zhu, Xin Wang, Yunze Song, Shaobo Liu, Zhijun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48915)  

**Abstract**: When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%. 

---
# PAMPA: Photos And Multilingual Polygon Annotations 

**Authors**: Noé Y. Flandre, Ananthu Aniraj, Roberto Interdonato, Hugo Riffaud de Turckheim, Sara Beery, Sylvain Lobry, Diego Marcos  

**Link**: [PDF](https://arxiv.org/pdf/2612.48898)  

**Abstract**: Vision-language models (VLMs) are gaining traction across many computer vision applications, including remote sensing (RS). However, most existing geocoded text datasets used for RS-VLMs stem from either captions of very high resolution imagery or land cover maps, limiting their vocabulary and geographic coverage. We introduce PAMPA, an open, multilingual release of 118M geolocated texts describing the Earth's surface. Its first component is a corpus of 99.9M sentences in 88 languages tied to 2.60M OpenStreetMap polygons, drawn from websites, Wikipedia and Wikivoyage articles along with mappers' descriptions. All sentences carry two land-use relevance labels from two small language models, chosen on a human-annotated benchmark, together with an English translation when not already in English and an embedding when the sentence is relevant for land use. Its second component describes 8.9M geotagged photos from eight online platforms through 17.8M captions from two vision-language models, along with their embeddings. On a spatially held-out set, text predicts EUNIS habitats and ESA WorldCover classes better than baselines that ignore the text in most settings considered. We also find that sentences labeled as relevant for land use carry more signal than others while translating text barely impacts performance. PAMPA is designed as a training dataset for geospatial VLMs with a broader open vocabulary and geographic coverage than existing datasets. 

---
# PaperGlass: Separating Adjudication from Serialization in Agentic Scientific Document Reconstruction 

**Authors**: Tangtangfang Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48894)  

**Abstract**: Structured reconstruction of born-digital scientific documents requires semantic judgment over reading order, tables, equations, and citations, even though most target content already resides in the source. Asking multimodal language models to jointly perform adjudication and verbatim serialization couples distinct failure modes, causing omissions, numeric drift, and malformed markup. We study a model-agnostic output interface that separates these responsibilities: the model expresses decisions over provenance-scoped handles (referencing source lines, inspected table grids, host-compiled expressions, and revision-bound citation candidates), while a deterministic host runtime materializes and verifies the document. We instantiate this interface in PaperGlass on scientific PDFs targeting self-contained, reflowable HTML, where real-browser inspection directly verifies rendered mathematics, link navigation, and narrow-viewport layout. With the same interface, locally deployed Qwen4-35B-A3B and Qwen3.8 Flash Next both achieve 100% full-article delivery, up from 0% under single-pass conversion. Both backends reach zero-false-positive citation F1 (98.2% and 97.9%), 100% cross-page join F1, table TEDS above 96%, and zero page-level horizontal overflow across all tested viewports. In a controlled formula serialization study, switching from direct MathML to host-compiled LaTeX cuts mean output tokens per session by 61.4% on Qwen4-35B-A3B and 66.1% on Qwen3.8 Flash Next. Code and evaluation artifacts are available at this https URL. 

---
# What Must an Agent Remember to Undo Its Work? 

**Authors**: Tianyi Huang, Christopher Gao, Suri Li, Derek Li, Jason Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48887)  

**Abstract**: An agent can execute every edit correctly and still lack the information to undo one. A formula and a fixed number can display the same value until an earlier change is reversed. For each edit, the agent records which operations fit the observed change and any additional examples. To undo an edit, it replays the later requests using those alternatives and returns a repair only if every replay yields the same workbook. On 32 held-out histories generated by a large language model, this rule produced 19 exact repairs, compared with 5 when each later edit required a unique operation. Both rules used the same confirmed edits and simulated user replies and deferred the remaining cases. A collaborator can thus take back one decision without reconstructing the intent behind every edit that followed. 

---
# FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers 

**Authors**: Angqing Jiang, Jianlyu Chen, Changxiong Liu, Peisheng Jin, Mengyi Hu, Jingjing Yang, Rui Tang, Junwei Lan, Longzhang Liu, Yufei Ye, Zhihao Sun, Haoyi Zhao, Ziyu He, Enhong Chen, Defu Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.48820)  

**Abstract**: Scientific discovery depends on high-quality ideation targeting open knowledge gaps. Yet as literature expands, conventional search over unstructured collections narrows exploration, especially for AI research agents that must repeatedly synthesize fragmented sources within finite context windows. Here we introduce FrontierScholar, a hierarchical literature wiki that shifts agents from paper-centric retrieval to knowledge-centric exploration. Offline, it distills papers into structured pages, organizes them into a multi-level research tree, and synthesizes cross-paper progress and open gaps. Online, agents navigate this hierarchy through a lightweight interface, moving from broad domains to specific research lines and underlying papers. Compared with web search and specialized baselines, FrontierScholar improves paper-search recall, report citation coverage, and the novelty of proposed ideas. Human-validated re-evaluation shows that search benchmarks omit valid papers and that hierarchical navigation recovers relevant literature missed by existing retrieval methods while maintaining high precision. FrontierScholar thus provides a stronger foundation for autonomous scientific discovery. 

---
# Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory 

**Authors**: Konstantinos Sarantinos, Gregory Sarantinos  

**Link**: [PDF](https://arxiv.org/pdf/2612.48768)  

**Abstract**: Language models keep their weights fixed after pretraining and cannot absorb new documents on their own. Continued fine-tuning and weight editing risk overwriting earlier skills and leave traces after deletion, and standard retrieval systems store readable text beside large dense indexes and external rerankers. Here we separate query routing and native reranking from payload storage to test how much performance comes from neural weights and how much comes from the surrounding index. Simeron Recall pairs Haar-rotated spherical codes, keyed lexical Bloom filters and frozen-model reranking with two interchangeable stores, an authenticated compressed vault and a phase-locked binary weight bank. Within linear weight superposition, Bussgang sign quantization lets wider binary weights outperform higher-precision banks at every fixed byte budget. Evaluated on SQuAD, Wikipedia, six official BEIR benchmarks, long-context retrieval and a million stored facts, the two backends expose a sharp storage boundary. Replacing the binary bank with the compressed vault preserves retrieval and question-answering accuracy in a much smaller file, while outperforming weighted SQLite full-text stores on four open embedders in both accuracy and same-CPU server latency with zero plaintext leaks. Prompt-bucketed reranking runs faster than gigabyte cross-encoders on compiled GPUs, though generic relevance prompts hurt counter-argument retrieval on ArguAna. Default bucketed writes and CPU scans remain slower than unencrypted single-row updates and larger graph indexes, and reranking dips slightly on an older seven-billion model. 

---
# When Labels Are Scarce: Synthetic Supervision for Financial Text Analysis 

**Authors**: Eghbal Rahimikia, Kai Zhang, Ser-Huang Poon  

**Link**: [PDF](https://arxiv.org/pdf/2612.48738)  

**Abstract**: We examine whether synthetic training data can help researchers construct economically informative measures from financial text when human-labelled data are scarce, costly to obtain, or proprietary. We develop a generate-tag-consensus procedure that uses generative language models to construct labelled financial text across six classification tasks. Despite differences in sentence-level classification accuracy, our sentiment classifier and the human-supervised benchmark produce highly correlated measures of executive tone across 27,295 earnings calls and yield similar positive coefficients in separate regressions of three-day abnormal returns. On human-labelled synthetic text, our classifiers outperform the available benchmarks for forward-looking statements and four-category ESG classification. Our findings suggest that synthetic supervision offers a practical approach to constructing reproducible measures from financial text through deterministic inference and highlight the importance of validating these measures in their intended empirical applications. 

---
# UniCoMark: Unbiased and Robust Multi-bit LLM Watermarking via Co-design of Error-resilient Recovery and Sampling 

**Authors**: Yunkai Zhao, Yanxue Jia, Binghui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48677)  

**Abstract**: Multi-bit watermarking for large language models (LLMs) aims to embed decodable source identifiers into generated text, but exact and robust recovery remains difficult while preserving text quality in normal and adversarial settings. We propose UniCoMark, which co-designs two tightly coupled components: an embedding-extraction process for reliable watermark message recovery and a matched sampling process for text generation. UniCoMark combines a fixed-length linear code with soft-information decoding and a sampling rule tailored to the recovery objective. To ensure high text quality, we introduce an unbiasedness constraint into the sampling design, enabling the sampling process to be formulated as an optimal transport problem. We further establish a recovery theorem for UniCoMark, giving a message-accuracy bound that characterizes robustness under textual attacks. Extensive experiments validate the effectiveness of UniCoMark. In the normal setting, with 256 tokens generated by base LLMs and a 32-bit payload, UniCoMark achieves 94.9% message accuracy, significantly outperforming the strongest baseline at 60.2%, while also attaining lower perplexity (10.10 vs. 11.22). Under adversarial conditions, UniCoMark remains highly robust: for a 512-token sequence and a 32-bit payload, it achieves 88.0% message accuracy under 15% token-level mixed edits and 87.7% under 30% sentence-level mixed edits, exceeding the best baseline by 64.3% and 52.1%, respectively. Code is available at this https URL. 

---
# AdaWrite: Adaptive Write Depth Routing for Test-Time Training 

**Authors**: Yuan Zhuang, Robert P. Trevino, Dan Klarman, Dongjin Song, Fei Miao, Xiaodong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48634)  

**Abstract**: Test-time training (TTT) models store information from long contexts by updating fast weights during inference. Common implementations process every chunk at full depth, even when much of the context repeats. We introduce AdaWrite, a parameter-efficient method that reduces the cost of context processing, or prefill. AdaWrite learns how many layers of a frozen TTT backbone to run for each updating chunk. An early exit skips deeper layers and leaves their fast states unchanged. We first train intermediate readouts, then train the router with a detached full-depth teacher and a penalty on computation. On LaCT, AdaWrite achieves its largest measured prefill speedup on S-NIAH-1, a retrieval task with repetitive filler. Retrieval accuracy improves beyond the training context length but falls on shorter inputs. The router concentrates deep writes near the needle without supervision on its location. Replaying the learned writes at full depth preserves nearly all of the mean retrieval gain. On other retrieval tasks and natural text, the router uses more layers and achieves quality close to the full-depth baseline. Experiments on TTT-E2E show modest computational savings with a different memory update rule. 

---
# Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use 

**Authors**: Zhixiang Wei, Yongxiang Hua, Yunhang Shen, Zhangquan Chen, Mingkong Tang, Haodong Lin, Zewen Ding, Zhouyang Jiang, Kai Wang, Deqiang Jiang, Yinsong Liu, Xin Li, Haoyu Cao, Zhengye Zhang, Shizhuo Hou, Cankun Guo, Jinliang Zeng, Hongze Shen, Xinghua Jiang, Shuangyin Liu, Kun Yin, Ke Li, Di Yin, Qianyu Li, Zhongpeng Cai, Bing Liu, Yunfei Wu, Xiaotian Li, Yanqiu Qu, Peng Li, Yi Zhang, Zhaoxu Zhong, Shunxing Zhong, Kaijing Chen, Huijun Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.48633)  

**Abstract**: We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and apply supervised fine-tuning to selected turns of verified demonstrations, progressing from short to long contexts. We train on live desktops with reinforcement learning and use prefix trees to assign credit to individual turns. One harness drives data collection, training, and evaluation through the same interaction loop. Under GUI-only evaluation, Youtu-VL-GUI delivers competitive performance across all three desktop platforms while activating a small fraction of the parameters used by the strongest open-source agents. On macOS, it leads the open-source models in our comparison with scores of 75.0% on MacAgentBench and 89.6% on MacArena. On Ubuntu, it records the strongest GUI-only score in that comparison on the long-horizon workflows of OSWorld2.1 (56.1%), and on Windows it reaches 67.5% on Windows Agent Arena, remaining competitive with open-source models an order of magnitude larger. 

---
# Deterministic Verification of Language-Model Incident Reports in Video Analytics 

**Authors**: Dmytro Babarytskyi, Valerii Ivanov, Oleksandr Babarytskyi  

**Link**: [PDF](https://arxiv.org/pdf/2612.48581)  

**Abstract**: Language models increasingly turn the events detected by video analytics into written reports, but they can state events that never occurred. This paper presents a framework in which every statement of an incident report is checked against recorded data. A detector and a tracker turn video into a structured event log, a language model writes the report as claims that cite a track and a time interval, and a deterministic two-sided verifier removes unsupported claims, replaces sentences that do not state their claim and adds omitted facts. The contribution to artificial intelligence is the verifier: for any model output and any well-formed log, the final report is proven to state every fact of the log exactly once and nothing else, in sentences tied to the cited evidence. The engineering application is the monitoring of helmets and high-visibility vests, evaluated on a public benchmark of 36 clips with 104 incidents. With a perfect log, three open models make 7-24% false claims before verification and none after it. With a detected log, verification lowers false claims from 32-39% to 27%, the error of the perception stage. The guarantee held for 12,000 damaged model outputs, and a log of 10,000 entries is verified in under a second. For an operator's question, the model writes a request that code evaluates. Two of the models then answer 87-90% of 299 questions exactly, against 52-56% when they select the facts themselves. Delivering alarms as 10-s clips instead of single frames cuts false missing-helmet alarms by 96%. 

---
# MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference 

**Authors**: Woojin Hyun, Yongwoo Lee, Sangjin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.48579)  

**Abstract**: Hybrid language models reduce KV cache growth through recurrent layers, yet per-request recurrent states can dominate GPU memory in large-batch serving. State quantization reduces storage but can discard small updates through repeated rounding. We observe that recurrent state energy concentrates in a few singular directions that evolve during decoding, and that singular values alone do not fully capture their importance for future outputs. We propose MambaMolt, which exploits scalar decay and rank-one writes to update low-rank factors through incremental SVD without dense reconstruction. Readout-Weighted Truncation (RWT) incorporates future readout importance when enabled by model-level calibration, while Head-Wise Rank Calibration (HRC) allocates ranks according to head sensitivity. We combine numerical stabilization with mixed-precision factor storage and implement readout-first kernel fusion to reduce decoding overhead. With HRC at mean rank 4 for Mamba-2 hybrids and 8 for Qwen3.5, MambaMolt requires 1.3-2.0 effective bits per state element across four hybrids. On three hybrids, 64K retrieval and four-task average reasoning accuracy remain within 0.25 and 2.0 percentage points of FP32-state Dense, respectively. At mean rank 4, MambaMolt achieves up to 1.62x matched-batch decoding speedup on Nemotron Nano 9B v2 and 2.59x peak throughput on Nemotron 3 Super 120B (efficiency only), both over FP16-state Dense. Code: this https URL 

---
# From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency 

**Authors**: Zida Liang, Shuhang Chen, Wencai Ye, Chaoyi Wang, Wenbin Luo, Wenjin Wu, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48404)  

**Abstract**: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.
To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. Second, we compress long global user profiles into a small set of soft tokens and introduce InterGate, a lightweight interaction-driven gating mechanism that dynamically weights each soft token through intermediate-layer residual fusion. Third, GRBeam enables efficient wide-beam SID generation for hybrid-attention LLMs by exploiting stateless suffix replay to reduce decoding-state memory overhead.
An online A/B test on Kuaishou shows that KAD increases revenue by 2.23% in e-commerce advertising scenarios. KAD is now deployed across these scenarios on the Kuaishou App, serving over 400 million users daily. Project page: this https URL. 

---
# PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders 

**Authors**: Zixuan Zhang, Jinxin Zuo, Jinxiang Pang, Yueming Lu, Fenghua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48374)  

**Abstract**: As large language models (LLMs) advance in contextual reasoning, publicly released unstructured texts containing sensitive information, such as clinical notes, industrial logs, and social media posts, face growing inference-time privacy risks, demanding reliable measurement of text obfuscation efficacy and residual leakage. However, existing auditing methods, including surface matching, black-box LLM judges, and dense representation probes, generalize poorly to unseen obfuscators or open-vocabulary secrets and fail to provide interpretable localization of the semantic concepts or text spans driving exposure. We present PrivSpec, an interpretable privacy auditing framework built on pretrained sparse autoencoders (SAEs) that combines format-aligned counterfactual controls with privacy-specificity weighting to isolate secret-related sparse concepts while suppressing background context and positional sink noise without manual rules. Reusing the same frozen features and weights in a single forward pass, PrivSpec applies unsupervised log-compressed aggregation to jointly output risk scores and annotation-free token-level attribution for compliance review and targeted remediation. Across two independent auditing backbones and multilingual benchmarks, PrivSpec improves open-vocabulary risk ranking by up to 6.5 percentage points in ROC-AUC over regularized dense linear probes and achieves up to 0.947 ROC-AUC under zero-retraining transfer to unseen obfuscators while avoiding the score collapse of supervised probes. Its token-level attribution also improves implicit quasi-identifier localization by 12.8 percentage points over dense projection and guides iterative redaction to reduce attack success rate on compromised texts from 100% to 35%-55%, while its risk scoring attains 80%-90% high-risk triage precision under a 10% review budget. 

---
# Debiasing Text Representations with Modular Latent-Space Operations 

**Authors**: Leonhard Kestel, Philip Boustani, Ludwig Bothmann, Christoph Kern  

**Link**: [PDF](https://arxiv.org/pdf/2612.48342)  

**Abstract**: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged without retraining the encoder, the downstream model, or any module of the pipeline. While MLOs are agnostic to the data modality, we illustrate the pipeline on the task of counterfactual fairness in text-based algorithmic hiring. We study two renderer families, \emph{minimal edits} and \emph{constant-noise edits}, in a controlled simulation study, which separates the errors of reading, operating, and rendering. The data is sampled from a known structural causal model and incorporates LLM-generated CVs with ground-truth counterfactuals as a test target. Our results indicate that several renderer implementations generate realistic counterfactual representations that faithfully reproduce the target state, preserve unobserved features, and lead to fairer predictions. 

---
# Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection 

**Authors**: Yuhan Rui, Guanyu Zhu, Dongsheng Hou, Yanqiao Chen, Xiang Chen, Tianze Zhou, Xiaoye Cheng, Zhuoqun Wu, Ziyao Lin, Junxi Zhang, Athena Zhuoming Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.48338)  

**Abstract**: Increasing the number of samples makes it more likely that a language model generates a correct answer. Yet, when a verifier selects among these samples, the probability of returning a correct answer can decrease. Can a better reranker always resolve this discrepancy? We show that, in fast-to-slow cascades, even an oracle reranker at $k=32$ can perform worse than the same cascade at $k=1$. When wrong candidates pass verification alone, they trigger an early exit and block a reliable fallback, creating an error floor that no fixed-gate reranker can repair. We formalize these limits through sharp partial-identification bounds from aggregate $\mathrm{pass}@k$ curves and an exact accuracy ceiling for all fixed-gate rerankers. Because querying one label per task cannot certify whether the best fixed-gate reranker can outperform the same cascade at $k=1$, we introduce First-Hit Maclaurin Audit (FH-Audit). On each audited task, FH-Audit shuffles accepted candidates and reveals gold labels until the first correct hit, yielding finite-sample sign certification without full-batch grading. Across LiveCodeBench, MATH-500, and EvalPlus, FH-Audit reduces expected gold labels by 71-96% and rules out all fixed-gate rerankers on 22/42 zero-price and 38/42 priced configurations (248/336 certified signs with zero errors). When selecting among existing priced policies, zero-label pruning with 80-label calibration improves held-out utility by +5.7 to +81.2 pp. 

---
# Compiling Omni-Modality via Unified Programmatic Representation 

**Authors**: Yanlin Li, Hongzhan Lin, Meng Luo, Mong-Li Lee, Wynne Hsu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48314)  

**Abstract**: Multimodal large language models are moving toward omni-modality, where a system comprehends and generates content across arbitrary combinations of modalities. This requires understanding and generation to work in synergy, so that content inferred from the inputs carries over into every output. However, unified models leave the two semantically misaligned, while agentic systems connect them through prompts whose unspecified details are sampled from each generator's learned distribution. To fill the gap, we introduce UniPR, a Unified Programmatic Representation that expresses omni-modal content as one executable program shared by understanding and generation. Its declarative layer specifies facts, entities, relations and timed events, which its realization layer renders in each modality through code. We build a training-free system that decompiles inputs into the program, compiles it into omni-modal outputs and revises it across turns with one pretrained multimodal model. Experiments show that UniPR matches systems with dedicated generative models in semantic quality, achieves stronger synergy than existing unified models and preserves content across modalities, turns, inputs and time. Overall, executable programs serve as a unified representation for omni-modality and make multimodal generation transparent, controllable and editable. The project website is this https URL 

---
# Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts 

**Authors**: Shandong He, Kenji Ono  

**Link**: [PDF](https://arxiv.org/pdf/2612.48295)  

**Abstract**: LLMs can extract triples for knowledge graphs, but some relation types may be less reliable than others. We extracted six relation types from 200 arXiv computer-science abstracts. One annotator checked 360 triples from 155 abstracts against the source text. Precision ranged from .45 to .75 across relations (cluster-adjusted $p=.012$). IMPROVES_OVER reached .75, while ADDRESSES_TASK reached only .45. In 60% of the errors, both entities appeared in the text, but the relation between them was not supported. Two LLM judges accepted 86-90% of triples, compared with 65% for the human annotator. Using the same labeled sample, we found that checking the three least reliable relation types covered 62% of errors while checking half the triples. These results may help prioritize human review. They are limited to one corpus and one annotator. 

---
# Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay 

**Authors**: Niranjan Chebrolu, Kokil Jaidka  

**Link**: [PDF](https://arxiv.org/pdf/2612.48259)  

**Abstract**: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabling reasoning increased cross-room brokerage from 12% to 38% of agent-rounds. Among players who reached round 2, round-1 brokers won more often than non-brokers when reasoning was enabled (49% versus 26%), whereas both groups won at equal rates when reasoning was disabled (33%). These results show that language-model agents left to coordinate spontaneously form the cliques, brokers, and betrayals familiar from human groups, and that extended reasoning shifts which strategies prevail. 

---
# Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models 

**Authors**: Xiangyang Yin, Xingyu Liu, Yulu An  

**Link**: [PDF](https://arxiv.org/pdf/2612.48228)  

**Abstract**: Looped language models store a shared block of weights once but read it repeatedly to generate each token. We study the trade-off between accuracy and the number of weight bits read per token while keeping the stored weights and loop count fixed. We find that the lowest bits of shared weights often make similar corrections to a layer's output across consecutive loops, allowing later loops to reuse an earlier correction without rereading those bits. By choosing when to read the lowest bits and which layers reuse their corrections, EchoQuant enables a single 4-bit model to operate at read budgets between 3 and 4 bits per shared weight per loop. Across four models and three quantization methods, reading all 4 bits in two loops per token instead of every loop reduces shared weight reads by 13.7% on average, with a drop of 0.33 percentage points in mean accuracy. Our GPU implementation achieves up to a $2.80\times$ decoding speedup over 3-bit Humming. 

---
# vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models 

**Authors**: Junfeng Zhao, Yifan Dou, Yuan Li, Lei Zheng, Jialai Wang, Chenglong Li, Charles Zhang, Wenyu Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48215)  

**Abstract**: Runtime defenses for large language models (LLMs) typically inspect inputs before execution or outputs after decoding, leaving the prefill-to-decode boundary underused. We present vCRIS, a runtime safety control framework that uses existing target-model states at this boundary to make request-specific decisions. vCRIS derives a lightweight risk signal from model-specific cross-layer representation changes and maps it to ALLOW, ESCALATE, or BLOCK actions. This enables direct decoding of low-risk requests, external adjudication of uncertain requests, and pre-generation blocking of high-risk requests. Across six target models from four model families, cross-layer representations provide strong development-stage discrimination, while frozen evaluation shows architecture-dependent transfer and no uniform advantage over single-layer baselines. A frozen Qwen2.5-7B configuration achieves 0.9251 AUROC on a fresh 1,000-example confirmation set and 0.9139 AUROC on XSTest. On an independent 400-request end-to-end set, three-way routing reduces unsafe compliance to 2.0% at the cost of increased benign rejection. Selective two-way routing reduces guard invocation from 100% to 72.75% while preserving comparable observed unsafe-compliance behavior with no increase in benign rejection. In a separate test (128 requests, 50% harmful, concurrency 16), instrumentation lowers throughput by 3.6%. Three-way routing blocks 48.44% directly and raises throughput by 57.7% over always-on guarding. Under hard-benign distribution shift, useful risk ranking persists while source-calibrated thresholds degrade, and a privileged score-guided stress test raises unsafe compliance from 1% to 9%. These results position vCRIS as a pre-decode risk-allocation and control mechanism whose decision authority depends on deployment-specific calibration and downstream guard quality, rather than as a standalone safety oracle. 

---
# Uncertainty-Aware Risk Control for AI Agents 

**Authors**: Michail Spitieris, Massimiliano Ruocco, Per Gunnar Auran  

**Link**: [PDF](https://arxiv.org/pdf/2612.48205)  

**Abstract**: In multi-step AI agents, errors introduced at an early stage can propagate through subse- quent decisions and lead to an incorrect final answer, even when the remaining steps are locally correct. We introduce ucagent, a framework for controlling final-answer error in multi-step language-model agents. At each step, the controller weighs the expected reduction in final- answer error against the cost of resampling, backtracking or requesting review. We evaluate each policy on the trajectories it generates, counting errors that persist after intervention. For a fixed pipeline and independent calibration tasks drawn from the deployment distribution, Learn-then-Test bounds the probability of selecting a policy whose population error exceeds a specified target. Across three short reasoning benchmarks with simulated expert review, a calibrated threshold was competitive with the full controller when one reliable reviewer was available. On MuSiQue, the threshold policy cost 57% less than random review at a nominal 10% target. Observed error rates were 8.5% and 7.0%, respectively. How well an uncertainty score ranked step errors did not by itself predict the cost of the resulting policy. 

---
# Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior 

**Authors**: Duo Zhang, Zhehui Yin, Jianyu Sun, Zheyan Li, Xusheng Zhang, Hongliu Yang, Zhaoxin Chang, Yaxiong Xie, Haotong Qin, Tommaso Polonelli, Daqing Zhang, Michele Magno  

**Link**: [PDF](https://arxiv.org/pdf/2612.48125)  

**Abstract**: Long-term human behavior understanding is essential for healthcare and smart homes. Millimeter-wave (mmWave) language models (mmWave LMs) enable privacy-preserving human understanding, but only over a few seconds. We present mmHarness, a harness that enables small LLM agents to reason about human behavior over hours of mmWave radar data. Our key insight is that an hour-scale question decomposes into second-scale perception and exact computation over time. mmHarness moves this computation out of the LLM: a layered memory organizes what the mmWave LM perceives in short windows, and grounded tools compute answers from it and look again when needed, leaving the agent LLM only to plan. For privacy, the agent LLM must be small enough to run at home so that no data leaves it, but small models plan poorly out of the box; we therefore distill the planning policy of a large LLM into agent LLMs of 2B, 4B, and 9B parameters. We also build mmHourQA, the first benchmark for hour-scale mmWave reasoning, with 110 sequences from 19 subjects. Across model sizes, mmHarness outperforms long-context prompting, retrieval-augmented generation, and a generic agent by 21-37 points in single-turn accuracy, and even the 2B agent matches a cloud LLM that reads the full record. A real 24-hour recording shows its potential for continuous monitoring. 

---
# Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks 

**Authors**: Longchao Da, Yuying Wang, Peiyang Hong, Abhishek Tiwari, Mengnan Zhao, Juan Carlos Angeles Ceron, Nandhini Kohareswaran, Ritwik Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.48121)  

**Abstract**: As small language models (SLMs) are shown to have strong semantic understanding across various tasks, they are increasingly deployed in service scenarios (SLM-as-Service), placing stringent requirements on inference throughput. However, the commonly used reasoning-first paradigm introduces substantial autoregressive decoding overhead: although explicit reasoning can generally improve answer quality, the final task decision is only available after the reasoning sequence is generated. This motivates the work to revisit the output structure itself as an inference optimization opportunity. We first show that redesigning the output order from reasoning-first to answer-first exposes the task decision before autoregressive decoding, creating more room for inference optimization. However, naive answer-first SFT can degrade quality since pre-answer reasoning provides useful decision supervision. To address this, we propose Reasoning-Privileged Answer-First (RPAF) tuning, a learning framework that transfers reasoning-informed decision signals from a teacher to an answer-first student, enabling the student to compete or exceed reasoning-first quality while retaining immediate decision access. We further introduce Prefill-Softmax Inference (PSI), which directly reads task-specific label logits from a single forward pass and completely removes autoregressive decoding, while still allowing reasoning to be generated on demand for post-hoc explainability and continual optimization. We validate this paradigm across decision tasks such as matching, multi-choice QA, and relevance ranking, and observe obvious throughput improvement compared with other baselines. 

---
# The Precision Trap in Continual Low-Precision Adaptation 

**Authors**: Igor Svoboda  

**Link**: [PDF](https://arxiv.org/pdf/2612.48059)  

**Abstract**: Orthogonal continual learning protects prior tasks by keeping new weight updates orthogonal to a protected activation subspace. That guarantee holds before rounding, yet breaks on deployed hardware: on production bf16 and FP8 grids, typical continual updates are tens to hundreds of times smaller than one unit in the last place (ULP). Folding sub-ULP updates onto the base weight grid forces a two-sided precision trap: we prove this tradeoff for coarse rounding rules and confirm it across 858 linear layers from four open-weight language models and on AdamW LoRA updates. Nearest rounding zeroes updates with magnitude below half a grid step at a rate set by a parameter-free curve, whereas unbiased stochastic rounding (SR) preserves the expected update only by jumping to adjacent grid points and injecting variance into the protected subspace. Block-correlated rounding across independent full-rank blocks still leaks error into the protected subspace whenever the block width is at most the subspace rank. Evaluating with fp32 activations removes bf16 activation noise: over 100 synthetic steps, FP8 master exports inflate output Kullback-Leibler (KL) divergence to 9.7-12.4x the unfolded fp32 baseline under SR and up to 15.7x under error feedback or dithering. To escape base-grid folding, we freeze quantized base weights, keep updates in an unfolded fp32 bank of fixed rank, and consolidate tasks via low-rank QR singular value decomposition (QR-SVD). At rank 16, this bank holds protected-subspace leakage near $10^{-15}$, adds ~1.2% serving memory over adapted bf16 linear weights, and preserves continual plasticity (this https URL). 

---
# Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection 

**Authors**: Yuxin Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47955)  

**Abstract**: Score-based data selection methods choose pretraining data by scoring examples and then sampling with a temperature or taking the top k. Papers describe these methods by their scores and evaluate them by the trained models. Between the two, the score spread relative to the temperature decides whether the sampler behaves like uniform sampling, a tilt or top-k, and the papers do not report which. We measure this regime for the released implementations of four methods: OPUS, DSIR, QuRating and ODM. OPUS samples almost uniformly, DSIR's importance resampling is close to top-k, and the command documented in QuRating's repository selects exact top-k, whereas the sampling in its paper is a moderate tilt. At 124M parameters, changing the regime with the scores held fixed changes the trained model: QuRating's documented command trains a model 0.16 nats worse than the paper's sampling on SlimPajama and 0.12 nats better on FineWeb-Edu. Rules that share the uniform or the top-k regime train models of equal held-out loss: DSIR resampling matches top-k, and released OPUS matches uniform sampling. Classical order-sampling formulas give the regime of every held-out configuration. A gain reported for a score-based selector should therefore be reported together with the regime of its sampler. 

---
# Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients 

**Authors**: Sean O'Brien, Miguel Romero-Calvo, Soham Dan, Ying Liu, Daniel Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47910)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has emerged as a dominant paradigm in training large language models to solve a wide range of tasks. Many methods make claims about the noise of policy-gradient estimators, and about the relative geometry between policy gradients on different prompts: for example, baselines as control variates, and pass@$k$ objectives to shift gradient weight from easier to harder problems. However, to our knowledge, no prior work has directly measured these quantities in language-model RLVR, at scale and across training. We compress per-sequence gradients of online rollouts with CountSketch, a linear operation which allows offline analysis to measure the effect of RLVR objectives, rollout allocations and baselines on policy-gradient estimation. After validating that sketches preserve gradient geometry better than common proxies, we use them to study within-prompt noise and cross-prompt structure. Per-prompt policy-gradient estimates are noisy: at 16 rollouts per prompt, the median cosine similarity between an estimate and a held-out, high-budget estimate for the same prompt is between 0.02 and 0.20, depending on model and checkpoint. We find that, at the beginning of training, prompts share a common policy-gradient direction; at the reward plateau, per-prompt gradients are easier to estimate, but full-batch gradients become more difficult to estimate as the early shared cross-prompt direction disappears. Further, we show that group-relative baselines typically produce more reliable policy-gradient estimates than fixed baselines, that allocating rollouts by estimated pass rate improves reliability over uniform allocation, and that pass@$k$ gradients that shift weight toward harder prompts are harder to estimate as $k$ grows. We propose this sketched gradient analysis as a tool to measure the effect of various algorithmic choices in RLVR. 

---
# A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures? 

**Authors**: Payal Fofadiya, Darshan Fofadiya, Kartik Jain, Sunil Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.47830)  

**Abstract**: Tool-using language-model agents often fail because of one early misstep that every later step faithfully builds on. We ask whether a small model reading only the agent's own trace can spot such a misstep before it turns into a failure. For step labels with known consequences we build AgentSlips: 12,000 simulated tool-agent episodes in four domains with injected errors of nine types and emergent outcomes. We propose STITCH, a sub-million-parameter causal transformer that scores every proposed action before it executes, and four algorithms around it: a schema-agnostic encoding for unseen tools, a conformal alarm threshold with a guaranteed false-alarm rate calibrated from successful runs alone, late fusion with a feature model, and transfer to real traces. STITCH detects erroneous actions before execution with 0.975 AUROC and 0.982 when fused; the schema-agnostic encoding raises held-out-domain AUROC by up to 0.20; and acting on alarms in closed loop raises task success from 64.1% to 77.6%. On two public benchmarks of real agent failures, small detectors trained on a few dozen traces localise the decisive step on Who&When in 39.9% of algorithm-generated logs, against at most 16.6% for zero-shot GPT-4o, and on TRAIL's GAIA traces reach a joint location-category accuracy of 0.211, against 0.183 for Gemini-2.5-Pro. Frontier models remain better at naming the responsible agent and the error category, and pretraining on simulated errors does not transfer to real traces: there, feature models trained on the real folds are the stronger choice. Simulator, data, models and code are released. 

---
# TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning 

**Authors**: Mujtaba Nazari, Arslan Bisharat, Sunayana Jain, Shoaib Hussain Mohammed, Tamer Abuhmed, Yasin N. Silva, Mohammed Abuhamad  

**Link**: [PDF](https://arxiv.org/pdf/2612.47826)  

**Abstract**: Federated learning (FL) enables clients to train a shared model without sharing their data: clients send their local updates to a server, which aggregates them into a global update. However, these updates can still leak training data through inference attacks, which motivates differential privacy (DP). Since the server cannot inspect client data, a malicious client can poison its own data so that its local model classifies inputs carrying a trigger as an attacker-chosen label while behaving normally on clean inputs. Its local update then carries this backdoor into the global update. Two views describe how DP affects this backdoor. In the first, DP is a defense, because clipping and noise limit what a malicious update can contribute. In the second, DP hides the attacker, because its noise masks the traces that defense methods look for in each client's update. We investigate both views in NLP-based FL with TrapFL, a targeted data-poisoning attack whose malicious clients follow the privacy mechanism. They append a fixed trigger to some of their texts, relabel them and draw new texts to poison in every round (dynamic poisoning). We attack classifiers built on five frozen pre-trained transformers, with noise added either at the clients (LDP) or at the server after the defense method (CDP), under plain averaging and six defense methods. To explain when the noise suppresses the backdoor, we relate the attack's success to the relative trigger shift: how far the trigger moves the frozen features relative to the separation between class means. We also compare dynamic with static poisoning, which reuses the same texts in every round, for IID and non-IID clients. 

---
# CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments 

**Authors**: Kevin Phuong  

**Link**: [PDF](https://arxiv.org/pdf/2612.47817)  

**Abstract**: A central challenge in recursive self-improvement (RSI) is providing reliable feedback when language models generate their own training problems. When verification requires an answer key, a model is limited to problems it already knows how to solve. We introduce CREST (Continuous Reference-free Environment Self-Training), a self-training framework built on self-generated, continuously scored optimization environments requiring no stronger teacher, reference solutions, or external document corpus. The key insight is that a model can specify how to measure an improvement before it can demonstrate one. A proposer writes each problem, a feasible baseline, and an executable verifier that checks constraints and scores candidate solutions. In our first instantiation, CREST-Frozen, the proposer stays fixed while the solver learns through reinforcement learning (RL) to beat these baselines, promoting its own discoveries into progressively harder targets. Empirically, CREST-Frozen improves Qwen3-8B across external optimization and coding benchmarks, lifting AlgoTune speedups past Qwen3-Coder-30B-A3B-Instruct, more than tripling valid CUDA kernel generation on KernelBench-40, and transferring to discrete pass/fail coding on APPS and LiveCodeBench (+7.4 percentage points), whereas RL on human-authored APPS problems degrades every other benchmark we tested below the base model. Controlled ablations further show that dropping reference solutions yields 2.8x as many active training tasks, and that crediting only strict improvements over the baseline prevents the degradation seen under unthresholded group-relative rewards on hidden optimization tasks. CREST therefore offers a practical, teacher-free and reference-free path toward scaling self-training without external training corpora. 

---
# SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference 

**Authors**: SingVL Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.47735)  

**Abstract**: While large multimodal models excel at open-ended generation and reasoning, using them for frequent structured decision making remains inefficient due to autoregressive decoding. Building a unified multimodal decision model faces two core challenges: balancing the trade-off between bidirectional decision accuracy and shared-prefix efficiency across multiple questions, and developing effective training recipes to unify strong text reasoning and visual understanding into a single model. We introduce SingVL-S1, a family of open-source 4B and 27B multimodal decision models that unify Choice, Noul, and Score as single-token prediction. To train these models, we curate over 9.2M text and 5.5M multimodal examples and incorporate recursive data improvement for iterative data refinement. We then adopt a sample-train-merge paradigm with two-stage attention training and expert merging to integrate text and vision strengths into a unified model. At inference time, SingVL-S1 uses full bidirectional attention for single-question accuracy and switches to RI-Mask parallel execution with logical position alignment and per-branch state isolation to answer multiple shared-prefix questions in one forward pass. SingVL-S1 4B achieves state-of-the-art Decision Index Full scores of 59.35 on Text and 71.18 on Vision, surpassing the strongest 4B Vision baseline by 3.3 points, and ranks first across five external public benchmarks with a 78.47 overall average. On a single accelerator with a 10,000-token context and ten questions, RI-Mask reduces median local API latency from 2,452.4 ms to 1,061.1 ms, delivering a 2.31x speedup over prefix-cached batching and a 9.13x speedup over serial inference. 

---
# ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content 

**Authors**: Woohyuk Choi, Myungbin Hwang, Byoungyoung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.47668)  

**Abstract**: Decision models are a new type of large language models that choose among given options instead of generating free-form text. Several vendors now offer decision models, because they are faster and cheaper than chat models. However, while jailbreaks of chat models have been widely studied, the safety of decision models is largely unknown. This paper presents ChoiceBreak, the first jailbreak attack that makes a decision model write harmful content in free-form text. The basic strategy of ChoiceBreak is to make the decision model write one word at a time, by repeatedly choosing the next word of the answer. However, this strategy alone results in poor answers and refusals. To write a good answer, ChoiceBreak has the decision model plan the answer, write it from a small set of candidate words, and review the quality of each sentence. To bypass refusals, ChoiceBreak applies a jailbreak technique to each stage of writing, by exploiting the attacker's control over the questions and options. We evaluate ChoiceBreak on five decision models from five vendors. ChoiceBreak jailbreaks all of them, with attack success rates of 64.0% to 93.5% on HarmBench. Moreover, the same base model is easier to jailbreak as a decision model than as a chat model: ChoiceBreak succeeds on 64.0% of the harmful questions with GPT-6 Luna Decisions, while existing jailbreaks succeed on at most 12.0% with GPT-6 Luna Chat. These results show that the control that decision models give to an attacker makes jailbreaks easier. 

---
# Block Recurrent Full-Bandwidth Transformer 

**Authors**: Max Yu, Zheyang Xiong, Xi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47666)  

**Abstract**: Full-Bandwidth Transformer (FBT) feeds each position's final hidden state back into the next position, improving generation quality at practically no cost when decoding token by token. But this same recurrence makes token scoring sequential, so speculative decoding cannot verify drafts in parallel in one forward pass. We propose the Block Recurrent Full-Bandwidth Transformer (Block FBT), where we partition sequences into small blocks, and every position reads all latents before its block through attention. Block FBT keeps latent recurrence across blocks but removes it within each block, so one forward pass verifies a block of drafts exactly. Block FBT is trained on random blocks, and during inference we dynamically partition the sequence according to the accepted drafts. We pretrain and fine-tune transformers, FBT, and Block FBT at 196M and 897M parameters and evaluate them on GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems. Under serial decoding (i.e., one token at a time), Block FBT nearly matches the accuracy of standard FBT. Under speculative decoding, the 897M Block FBT achieves about the same 1.6-2.9 times speedup as a standard transformer with 4 drafts, compared to serial decoding. It loses a bit of accuracy, 0.6 and 1.9 points with 2 and 4 drafts, due to the reduced latent feedback, but still wins over a standard transformer without latent feedback. In contrast, standard FBT loses 5-11 points unless it adds a pipelined correction pass, which raises its compute per token by about 70% and hurts throughput at larger batch sizes. 

---
# Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers 

**Authors**: Seungwon Ha, Mujeen Sung, Donghee Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47634)  

**Abstract**: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer then builds one steering vector per unit and adds the score-weighted sum of the vectors to the retriever's hidden representation of the query. On four benchmarks with four dense retrievers, KG-Steer achieves the best retrieval score in 12 of 16 settings and the best robustness index, which compares the numbers of improved and degraded queries, in 12. Appending the same knowledge as text is less effective in most settings, which shows that how the knowledge is added matters, not only what is added. 

---
# Measuring and modelling the production and propagation of information in the public information environment 

**Authors**: Lewis Mitchell  

**Link**: [PDF](https://arxiv.org/pdf/2612.47615)  

**Abstract**: The dissemination of information on online social media platforms has become a critical aspect of modern communication. However, 'information' is a loaded term, having different meanings for different audiences. While the general public and policy-makers might reasonably conceptualise information as the opposite of mis/disinformation, the term holds a much more precise meaning for computer scientists and mathematicians, in terms of the scientific field of information theory. Here we propose different 'scales' for information, from the human-scale 'macro-information' of mis/disinformation and its opposite, to the smaller-scale 'micro-information' of the bits and bytes of information theory. We argue for the study of an intermediate 'meso-information', which exists at the level of words and phrases, and which allows for the deployment of quantitative tools for micro-information, while preserving some of the explainability and interpretability of macro-information. Moreover, we show how the propagation and production of meso-information can be modelled using an explainable mathematical modelling framework called the 'quoter model', and discuss some of its implications. 

---
# Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation 

**Authors**: Miguel Zabaleta, Baihan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47611)  

**Abstract**: When generation pauses mid-draft, many chat APIs and agent harnesses close the assistant turn and open a new exchange, yet recent studies pull in opposite directions: closing the turn breaks syntax and continuity on working drafts, whereas staying open leaves models stuck on broken drafts during error corrections or task switches. We trace both failures to one localized internal shift, the Turn-Start Reset. Comparing open continuation against an empty user turn containing zero words across three pretrained base models and their instruction-tuned counterparts shows that chat post-training raises this shift across middle layers and alters subsequent content-token predictions. Blocking direct attention to the prior draft during decoding fails to unblock task switching, whereas steering five middle layers or a small set of heads restores control. This mechanism yields three operating modes: Bypass (stay open when no new user edit arrives), lifting code pass rates across all 11 open models on Hermes Agent v0.14.0 (+31.5 pp mean) and enabling clean inline self-checks; Dampen (subtract the reset vector on additions); and Amplify (add it on refinements, error corrections, and task switches), gaining +3.74 pp ([+2.76, +4.72]) over closed turns (+3.87 pp over explicit prompting) across four model families and four user-edit tasks, and +12.6 pp (58.8% to 71.4%) across five families and six tasks including continuation and self-checks. 

---
# Recovering Pruned MoEs by Adapting Expert Outputs 

**Authors**: Fufang Wen, Xiaoyu Dong, Yujie Chen, Zheng Fang, Guanlin Li, Chenbo Zeng, Haotong Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47585)  

**Abstract**: Pruning experts reduces the memory footprint of mixture-of-experts language models but can sharply reduce arithmetic accuracy. We study where to allocate a fixed recovery budget. Training one vector per retained expert matches the router's parameter count. We use next-token knowledge distillation (KD) to learn channel scales or rank-one corrections and merge them into the expert weights before inference. With learning rates tuned separately, both expert output updates outperform router-only distillation (Router KD) in every paired run on GSM8K and SVAMP across three heavily pruned models. On OLMoE, Rank-one KD gains 20.9 percentage points over Router KD on held-out GSM8K questions. For arithmetic recovery, we recommend Channel KD on Qwen3 for its simplicity and parameter-matched low-rank adaptation (Matched LoRA) on OLMoE for higher accuracy. Transfer beyond arithmetic depends on the model, task and learning rate. 

---
# Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation 

**Authors**: Minh Le, Yong Liu, Yingyan Celine Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47477)  

**Abstract**: Continual learning aims to enable models to acquire new capabilities while retaining previously learned ones. Although continual learning has been extensively studied for autoregressive language models, it remains relatively underexplored for masked diffusion language models. Unlike autoregressive decoding, masked diffusion decoding involves both token prediction and position selection, yet the widely used masked denoising objective does not explicitly supervise the latter. We show theoretically that standard experience replay based on this objective cannot guarantee preservation of decoding behavior, as changes in position selection alone can lead to different responses. This result motivates us to investigate whether preserving position selection can complement existing approaches to mitigating forgetting. Our empirical analysis reveals that a substantial fraction of the performance lost during continual learning can be recovered by restoring historical selection while keeping the current predictor fixed. Building on these findings, we propose CoSi, a continual learning framework that preserves beneficial historical selection behavior through explicit confidence supervision along corrective decoding trajectories. Extensive experiments demonstrate that CoSi improves continual learning performance, highlighting the benefits of preserving position selection alongside token prediction. 

---
# Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning 

**Authors**: Abdelrahman Abdallah, Mohammed Ali, Amit Agarwal, Hitesh Laxmichand Patel, Muhammad Abdul-Mageed, Adam Jatowt  

**Link**: [PDF](https://arxiv.org/pdf/2612.47471)  

**Abstract**: Retrievers for reasoning-intensive search get their strongest results by calling a large language model (LLM) for every query, either to write out the reasoning behind the query or to search as an agent. We study whether a dense retriever can instead learn this reasoning during training, so that the original query suffices at test time. We propose Reason2Vec, which treats the LLM-written reasoning texts that already accompany training queries as privileged information: the retriever reads a query's reasoning text token by token to rank candidate documents, and its own single vector of the original query is trained to reproduce that ranking. With the original queries, Reason2Vec reaches 44.5 nDCG@10 on BRIGHT, 6.2 points above the best published retriever that uses no LLM at test time, and it also leads on TEMPO and BRIGHT-Pro. It matches the same recipe trained without privileged reasoning even when that recipe reads GPT-4's reasoning at test time. Used as the search tool of an open-weight agent, Reason2Vec scores 5.0 points above NVIDIA's agentic retrieval pipeline with the same LLM. 

---
# SignDiT: Hand-Faithful Pose-Guided Video Generation for Sign Language 

**Authors**: Zhewen He, Junyi Hu, Haomian Huang, Zhenhua Li, Yi Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47450)  

**Abstract**: Pose-guided video generation can produce plausible human motion while corrupting the small hand articulations that determine meaning in sign language. We introduce SignDiT, a pose-to-video renderer for sign language that is trained in two stages. Stage 1 gives 2D keypoints and projection-ambiguous 3D cues (surface orientation, relative depth, and occlusion order) separate conditioning paths, and weights both with a reliability field over body parts and time. Stage 2, Sign-DPO, edits one phonological factor at a time to construct counterfactual preference pairs and applies the preference loss only to the edited region and frames. On How2Sign, CSL-Daily, and Phoenix, SignDiT is best on 15 of 18 reconstruction, realism, and identity measures. On How2Sign, it is also best on all six hand measures computed with evaluators independent of its conditioning. Its back-translation BLEU-4 exceeds the strongest generated baseline by 3.22-3.79 points and comes within 1.83 points of real video. In a blinded study, eight native ASL signers preferred it to each baseline in 76-94% of comparisons. Without retraining, the same renderer accepts poses generated from text, reaching 7.82 BLEU-4 against 6.41-8.23 for baselines driven by real video. 

---
# SLMesh Guard: A Small-Model Security Gateway for AI Agents, With a Study of Prompt-Injection Detection on Tool Calls 

**Authors**: Vivek Kumar Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.47444)  

**Abstract**: AI agents read untrusted content and call tools, so hidden text can turn an agent against its user. We present SLMesh Guard, an open gateway that a developer adopts by changing one base URL. It masks data, checks four stages of an agent's work with small CPU classifiers and rules, and lets a readable policy file decide each action. No large language model is used for detection. In a live AgentDojo test with one local agent model and one attack, successful attacks fell from 79 of 914 to 69 with keyword rules alone and to 11 with the classifier added. No arm redacted the same share of outputs at random, so this drop cannot be separated from the effect of redaction itself. Completed tasks under attack fell from 274 to 162, and in a matched test the classifier flagged 45% of harmless statements and 56% of harmless requests in tool outputs, much like a public detector. On structured tool calls, a DeBERTa-v3-small classifier trained on public injection text flagged 170 of 200 harmless tool calls of ours and 111 of 165 from AgentDojo. Adding tool-call rows to its training data cut this at every seed, to 0-14 and 5-10, though one seed of three missed its bar. A public detector flagged only 7 of the 165, so the failure is not universal. By default, tool-call injection findings are only logged. Every pass bar was committed before its test. Shipped models are single runs. We release code, weights and all results. 

---
# DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards 

**Authors**: Sajib Acharjee Dip, Kazi Mehrab, Liqing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47409)  

**Abstract**: Vision-language models are trained and selected with a judge that scores each answer against the image. Text unrelated to the image, such as a preamble or fake reasoning, can raise it. Current fixes change the prompt or show the judge the gold answer, but still score one answer against one image. We introduce DECOY, which scores an answer against the real image and a decoy, an edited copy with a different correct answer. The judge never reads the gold answer, which only builds the decoy. Text that ignores the image fits both equally and cancels. We prove this is exact for a log-odds read-out when the text shifts both images equally. On redrawn charts with a frozen 7B judge, DECOY ranks correct above wrong answers more often than four single-image judge rewards, also when only the final answer counts (0.82 or more against at most 0.78). In best of 32, its log-odds read-out shows no clear difference from a judge that reads the gold answer. With a 32B judge G-Eval and VQAScore catch up and pick better under strict labels, and listing the chart's values still games every judge reward. 

---
# Attention Residuals Work Better with Whole Transformer Blocks 

**Authors**: Yucheng Yuan, Yi Du, Shuying Cao, Yuanbo Pang, Haotian Yuan, Yuanyuan Tan, Peilin Cai, Zhihao Dou, Jing Dong, Wang Bill Zhu, Jieyu Zhao, Yue Zhao, Defu Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.47402)  

**Abstract**: Attention Residuals (AttnRes) let each Transformer layer attend over earlier attention and MLP outputs instead of receiving their plain sum. Full AttnRes gives every output its own weight, while Block AttnRes groups several outputs under one weight to save memory and computation. The original AttnRes study favors the finer-grained Full variant, which raises the question of whether the efficiency of grouping must come at the expense of model quality. We find that grouping improves both quality and efficiency when it respects Transformer block boundaries. On FineWeb-Edu, Block achieves lower validation loss than Full in all 27 paired comparisons across two model sizes, a fourfold range of training budgets, and both dense and mixture-of-experts architectures. It also reduces GPU time per token by 12--26% and improves zero-shot accuracy on all four evaluated tasks at 350M parameters. Crucially, preserving Transformer block boundaries matters more than grouping granularity. Even when every layer chooses among the same number of groups, pairing the attention and MLP outputs of one block outperforms pairing outputs across neighboring blocks. Combining two complete blocks retains 98% of Block's gain over standard residuals, whereas shifting the boundaries by a single sublayer erases almost half of it. Our results establish residual grouping as a meaningful inductive bias and identify the complete Transformer block as the natural unit for attention over depth. 

---
# What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation 

**Authors**: Abhinav Arora, Nandan Seth, Min Heo, Neisarg Dave  

**Link**: [PDF](https://arxiv.org/pdf/2612.47398)  

**Abstract**: Adding a reference document to the prompt is a common way to fix a language model's errors on technical calculations. We ask what such a document must contain to help. We separate two causes of error: a knowledge gap, where the model does not know the method, and a practice gap, where several valid methods exist and the answer depends on which one a trading desk uses in practice, a choice the question never states. We test claude-opus-5 and gemini-3.1-flash-lite on 65 option-valuation questions covering volatility surfaces, lattice pricing and higher-order Greeks. Each question is asked twice, with and without one inserted document, and graded against a reference answer fixed before any model call.
The two models need different things from the document. It closes Flash-Lite's knowledge gaps on the Greek questions, which Opus already answers correctly without it. It closes Opus's practice gaps on the surface and lattice questions, where Opus knows the method but not which convention to use; on the lattice questions Flash-Lite stays wrong either way. Opus's lattice failures are refusals: it finds the gap in the question and names the standard fix, but applies it only once the document states the convention. We also find that a model's own numerical self-check catches a missing formula but often misses a misread question. As models get stronger, what they need from a document shifts from methods to conventions. 

---
# ShaderArt: Image-Conditioned Shader Code Generation with Vision-Language Models 

**Authors**: Leeyam Gabay, Michael Werman  

**Link**: [PDF](https://arxiv.org/pdf/2612.47350)  

**Abstract**: Vision-language models can now translate an image directly into working code, from UI mockups to vector graphics, but one visual domain resists this progress: shaders, the small GPU programs that compute per-pixel color. We show that state-of-the-art models, including GPT and Gemini, generate compiling shader code that bears little visual resemblance to the target image, even for simple gradient-filled compositions. This failure persists because nothing in these models' training ever exposes them to how their code actually renders; standard supervision optimizes code as text, never as a function of its visual output. We introduce ShaderArt, a vision-language model trained to close this gap. Starting from Qwen2.5-VL-7B, we apply LoRA fine-tuning followed by reinforcement learning via Group Relative Policy Optimization (GRPO), using a render-and-compare CLIP reward that gives the model direct visual feedback unavailable through text-only supervision. Within each GRPO group, we find that restricting the policy gradient to only the highest- and lowest-scoring completions, neutralizing the less informative middle, improves training more than reinforcement learning alone. To support this work, we release ShadeSet, the first dataset built for image-conditioned shader generation, pairing 180,000 procedurally generated OpenGL Shading Language (GLSL) shaders with their rendered output across static and animated compositions. On ShadeSet's test shaders, ShaderArt reduces CLIP distance by 61.1% and pixel-wise L1 distance by 30.7% relative to GPT-5.5, our strongest zero-shot commercial baseline, with even larger gains on animated shaders. These results indicate that visual grounding, not code fluency, is the primary bottleneck separating current VLMs from genuinely image-conditioned shader authoring. 

---
# Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs? 

**Authors**: Ziyuan Wang, Genliang Zhu, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47345)  

**Abstract**: We ask how often reported gains in reinforcement learning (RL) post-training of large language models (LLMs) come with evidence from independent training runs, and how they compare with seed noise, the variability between such runs. We drew 300 papers at random from the July 2025-June 2026 part of a public list of RL methods, and language-model readers classified each paper's main comparison from the full text with a common manual. Of 292 eligible papers, 31 (10.6%) explicitly reported repeated training for that comparison. Of the 189 papers reporting some repetition of it, 145 reported repeating only the evaluation, which includes scoring several sampled answers per question. We define the gain in a main comparison as the proposed method's score minus that of its strongest trained baseline. Across the 240 papers where it is a difference in accuracy, success, pass or win rate, the median gain was 1.9 percentage points. To set these gains against seed noise, we compiled 823 published estimates of it from 30 papers into a table by model size and task, in which each paper enters through its median standard deviation. In the eight settings with at least three source papers, the median across papers ranges from 0.60 to 3.26 points. We could match 117 gains to the table by size, task and whether the score averages several benchmarks. Unless a paper reports a mean over more, we count one training run per score. At the median spread of the matched papers, 44 of the 117 (37.6%) exceeded 1.96 standard errors of the difference between two methods; at the lowest and the highest, the shares were 63.2% and 1.7%. For 72 of the 117, whether the gain exceeds seed noise therefore depends on which published spread is assumed. A curve shows how the share among all 240 gains changes with the spread. The paper codes and the variability entries are available as ancillary files. 

---
# The Misreading of Man: Readability, Intelligence, and Language Ideology 

**Authors**: AJ Alvero, Wanjing Anya Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.47339)  

**Abstract**: This paper examines the connections made between the aesthetic features of cultural objects and inferences made about the people who produce them, specifically through the associations people make between linguistic style and intellect. Generative AI has introduced a new dynamic to these otherwise tenuous connections, something we also consider here. We present results from a descriptive study of twelve large language models showing how generative AI likewise associates linguistic complexity, as measured through readability scoring, with intelligence. We then describe an experiment in which 1,154 participants were asked to evaluate college admissions essays and characteristics of their authors. As the grade level of the writing increased, readers were less likely to prefer the revision but showed little corresponding change in their assessments of the applicant's intelligence. 

---
# SUTRA: Sound Upstream Trajectories Reinforce Accuracy 

**Authors**: Soumadeep Saha, Krish Sharma, Nicholas Asher  

**Link**: [PDF](https://arxiv.org/pdf/2612.47325)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling efficiency, but how outcome supervision improves mathematical reasoning remains unclear. We investigate the hypothesis that RLVR works by reinforcing sound upstream reasoning---the prefix of a trajectory---through relaxed outcome verification, step-level error localization, and selective policy-loss masking. We find that: (i) relaxing verification to reward numerically approximate answers preserves exact-answer accuracy gains; (ii) errors in incorrect trajectories concentrate late, and RLVR substantially increases the rate of error-free prefixes and improves local step validity, even among correct outcome trajectories; and (iii) selectively masking the policy loss reveals a striking asymmetry: withholding supervision from the final quarter of a trajectory preserves RLVR's gains, whereas withholding it from the first quarter impairs learning. Surprisingly, prefix-masked training still yields highly error-free prefixes by stalling---repeating valid setup statements without advancing the derivation. Together, these findings show that outcome-based RLVR relies disproportionately on upstream-token supervision, and suggest that this supervision reinforces locally valid steps that advance a derivation. 

---
# Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information 

**Authors**: Souradip Chakraborty, Noah Ziems, Furong Huang, Meng Jiang, Amrit Singh Bedi, Omar Khattab  

**Link**: [PDF](https://arxiv.org/pdf/2612.47284)  

**Abstract**: Typical LLM post-training algorithms operate $\textit{on-policy}$, and can therefore be notoriously sample-inefficient on tasks beyond the LLM's capabilities. They rely on $\textit{privileged information}$ (e.g., labeled final answer or execution feedback) to $\textit{evaluate}$ rollouts but not for $\textit{finding}$ rollouts worth learning from in the first place. Can we leverage privileged information to actively sample the rollouts that on-policy RL wants to stumble upon through sheer compute? We introduce Pedagogical RL, a simple recipe for training LLMs to convert access to privileged information into self-teachable rollouts, i.e. correct attempts whose every step is reachable by the model without privileged information. This outperforms on-policy RL and on-policy self-distillation on reasoning and agentic tasks that are difficult for the LLMs being trained, in most cases improving 3B--14B models by over $\textbf{10--40%}$ in regression, coding, and competition math and by over $\textbf{170--200%}$ in molecule generation and agentic search. 

---
# Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents 

**Authors**: Puyu Wang, Yishun Lu, Hang Dong, Donna Kurtz, David De Roure  

**Link**: [PDF](https://arxiv.org/pdf/2612.47277)  

**Abstract**: Language Models have demonstrated capabilities in ontology engineering and related tasks, including ontology exploration, editing, and alignment. In this work, we present Semantic-Agent, an open-source framework that enables language model agents to work with ontologies within a shared persistent workspace across a range of ontology engineering tasks. Semantic Agents provides 64 tools, a command-line interface (CLI), predefined workflows, and six agents that leverage these capabilities. The framework also supports interactive use through a conversational interface or through a Model Context Protocol (MCP) server that integrates with external agentic tools such as Claude Code, enabling interactive, human-in-the-loop ontology engineering. It also supports a non-interactive mode, allowing external applications to invoke its capabilities programmatically and integrate ontology engineering tasks into automated workflows. To validate the framework, we developed an automated end-to-end functional test suite covering 28 ontology engineering tasks, ranging from ontology matching and concept placement to change review and question answering, using a mixture of synthetic and small, widely used ontologies. The evaluation was conducted using a lightweight off-the-shelf model, Claude Haiku~5.5, and Semantic-Agent passes 132 runs out of 139. We also evaluated Semantic Agents on two ontology matching tracks of the Ontology Alignment Evaluation Initiative (OAEI) 2026. For the Anatomy track, it reaches an F1 of 0.955, against 0.951 (the best system of OAEI 2026). For the Digital Humanities track, the best setup reaches a mean F1 of 0.81 with off-the-shelf models, and a mean F1 of 0.80 with an open-weight model, over the eight test cases, against 0.61 for the best system of OAEI 2026. The source code of Semantic-Agent is at \href{this https URL}{the GitHub Repository}. 

---
# Machine Studying 

**Authors**: Jacob Xiaochen Li, Rick Battle, Omar Khattab  

**Link**: [PDF](https://arxiv.org/pdf/2612.47254)  

**Abstract**: We introduce Machine Studying, a problem in which an AI agent prepares to work in a novel domain using nothing but a raw corpus, and is then tested open-book. Agents can always use inference scaling to turn more compute into higher accuracy, so we define their expertise as how efficiently they convert such compute into accuracy. But how can we measure expertise in a new domain where human experts are not readily available? We leverage three sources of asymmetry (information, structure, and compute) to automatically build StudyBench, an open-book benchmark for measuring expertise across seven code repositories. We then compare simple approaches to studying (reading, memorization, practice, and scaffolding) and find that practice shows the clearest improvement in expertise. Despite that, most of its gains transfer across corpora, suggesting that the agent might largely be learning domain-agnostic open-book skills. Every tested method remains far below the ceiling of StudyBench, leaving Machine Studying an open problem. 

---
# Executable guideline graphs improve large language model decision making in acute myeloid leukaemia 

**Authors**: Shiyao Xie, Ao Jiao, Zhengli Xu, Lijuan Hu, Anran Jia, Shuai Zhen, Chunxiao Guo, Qianrui Fan, Sangyu Li, Lihong Liu, Jian Du, Xiangyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.47207)  

**Abstract**: Objective: To evaluate how large language models translate clinical knowledge into case-specific assessments and management recommendations, and whether executable guideline support improves this knowledge-to-action fidelity. Methods: We developed AMLbench, a 165-question guideline-grounded benchmark, and Guideline2Action, an executable guideline tool separating clinical findings, decision rules and actions. Seven large language models were studied under five workflows, including retrieval-augmented generation (RAG) and two Guideline2Action-augmented conditions. Claim-level scoring separated knowledge, clinical assessment, management and safety; stage-wise analyses compared model-derived and expert-annotated inputs, graph outputs and final responses. Results: Across 106 reasoning cases, Guideline2Action-augmented generation achieved 70.6% claim coverage versus 50.2% for unaugmented generation and 60.6% for RAG. Guideline2Action-augmented verification reached 67.7% versus 50.5% with self-verification. Management claims had the lowest coverage (routine cases: 64.2%; complex cases: 38.9%). With expert-annotated inputs, 89.8% of reference claims were covered; model-derived inputs achieved 72.3% criterion-level consistency, and some reference-consistent graph outputs were omitted from final answers. Discussion: Knowledge, assessment and management claims revealed three connected demands in clinical reasoning. Executable guideline support increased coverage across all claim types, while stage-wise analysis revealed different failure modes at the patient-interpretation and tool-integration interfaces. Conclusion: Reliable translation from clinical knowledge to management recommendations requires attention to both tool execution and downstream use of its outputs. These findings warrant evaluation in independent clinical settings. 

---
