# Linear? Representation? Hypothesis? 

**Authors**: Benjamin Heinzerling, Kentaro Inui  

**Link**: [PDF](https://arxiv.org/pdf/2612.06321)  

**Abstract**: Uses of the linear representation hypothesis (LRH) combine different, often implicit assumptions about what "linear" and "representation" mean, yielding hypotheses with distinct empirical claims. Building on prior work, we develop a framework that organizes these claims into seven categories and defines assessment criteria for each. Applying these criteria clarifies when studies invoking the LRH provide evidence for the same claim and when they address different questions. The evidence broadly supports linear decodability, with more variable findings for geometry, transfer, and behavioral control. We illustrate these distinctions through experiments on number representations, finding accurate decoding alongside limited transfer across prompts and unsuccessful interventions based on probe predictions. Our framework can help contextualize existing findings and guide experiments that test explicit representational claims. Since many of these distinctions are independent of linearity, we expect the framework to be useful beyond the LRH. 

---
# Learning to Learn Experiential Knowledge 

**Authors**: Tong Chen, Teng Xiao, Mohan Cao, Chuanyang Jin, Faeze Brahman, Akari Asai, Hannaneh Hajishirzi, Luke Zettlemoyer  

**Link**: [PDF](https://arxiv.org/pdf/2612.06319)  

**Abstract**: Language models remain limited at improving across a stream of tasks by learning from experience. We study experiential knowledge accumulation: converting earlier task trajectories into reusable knowledge in free-form text that improves performance on later tasks. Although memory harnesses and workflows are effective, they are insufficient alone: models often fail to abstract rules or procedures that are salient for reuse, and instead record task-specific details that do not generalize to future tasks. We therefore propose to learn the memory update policy from outcomes on later tasks, using a minimal harness that leaves the model free to decide what to retain. Our method, NoteTaker, trains a notebook model that rewrites a persistent notebook after each task, in two stages: SFT on teacher-generated notebook updates, followed by RL on short task streams, where each update receives credit only from the rewards of subsequent tasks it can influence. On 40-task streams from AppWorld, ALFWorld, and MiniGrid, with Qwen3.5-9B solving the tasks, our trained 9B notebook model raises average held-out success from 33.6 to 53.8, outperforming prior memory harnesses paired with the untrained model, as well as several much larger notebook models. These gains also transfer to held-out tools and environments, to trajectories from other task models, to streams longer than those seen in training, and to other benchmarks in most cases. Our analysis shows that our causal accumulated reward learns more efficiently than the trajectory-outcome and next-task rewards used in prior work, since knowledge often pays off several tasks later. 

---
# PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers 

**Authors**: Sara Rosenthal, Siva Sankalp Patel, Kshitij Fadnis, Sadhana Kumaravel, Danish Contractor  

**Link**: [PDF](https://arxiv.org/pdf/2612.06258)  

**Abstract**: Instruction-following (IF) is a popular task for evaluating Large Language Models (LLMs). IF benchmarks use different constraint vocabularies (e.g. answer in under 100 words) and scorers, making their scores difficult to compare. We analyze 11 IF benchmarks to identify gaps in what they test and instantiate a shared suite of 78 constraint types from the instructions for comparison on a common scale. Reasoning directives and in-context examples are rare, while unsolvable instructions are nearly absent. To address these gaps, we introduce PLAIDEval, a benchmark of 1,450 items in five splits: Base, Reason, ICL, Agentic, and Unsolvable. A synthetic pipeline generates each instruction together with its verifiers and a hardening filter selects the final items. On the 1,300 items outside Unsolvable, the best frontier model scores .37 and the best local model scores .25 STRICT (items passing all verifiers), compared with .70-.95 on existing benchmarks, and models fail most on the gap splits. We release the benchmark and verifiers under the Apache 2.0 license at this https URL. 

---
# Rethinking Text Simplification Evaluation as Preference Learning 

**Authors**: Michele Papucci, Felice Dell'Orletta, Giulia Venturi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06254)  

**Abstract**: Learned evaluation metrics have recently become a promising direction for Text Simplification, yet they formulate evaluation as the prediction of absolute targets, such as human quality ratings, reading levels, or edit quality. We instead formulate simplification evaluation as a preference learning problem and introduce the SIMPLE Score (SImplicity Metric via Preference LEarning), a reference-free learned metric that jointly predicts an interpretable quality score and its uncertainty. Experiments across multiple evaluation benchmarks show that SIMPLE consistently outperforms previous metrics, achieving the strongest agreement with human judgments, better capturing human perceptions of simplicity, and generalizing to outof-domain scenarios. 

---
# Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs 

**Authors**: Mohit Singh Chauhan, Dylan Bouchard  

**Link**: [PDF](https://arxiv.org/pdf/2612.06243)  

**Abstract**: Uncertainty quantification (UQ) methods detect hallucinations by assigning each LLM response a confidence score based on its token probabilities, self-consistency among sampled responses, or the model's self-assessment. Regulation increasingly requires watermarking of LLM-generated text, which changes how the model selects tokens and thereby alters the signals that UQ methods rely on. We evaluate UQ on watermarked LLMs and find that its performance can drop considerably when confidence scores are computed from watermarked token probabilities or from repeated generations that share the same watermark key, two settings that users of commercial APIs may face. Under SynthID and GumbelSoft, mean AUROC over models and datasets decreases by 0.05--0.09 for token-probability-based scorers and by 0.10--0.15 for self-consistency scorers. To recover the performance of self-consistency scorers, the conventional approach when token probabilities are unavailable, we propose \emph{echoed-salt generation}, a black-box method that prompts the model to begin each sampled response with a distinct random string and discards the string before scoring. Across four watermarking schemes, five open-weight LLMs and four short-form datasets, echoed-salt generation restores the AUROC of self-consistency scorers to within 0.01 of standard sampling without a watermark and recovers most of the lost AUROC on two commercial LLMs. 

---
# Path Grammars: Separating Surface Order from Structure in Incremental Syntax 

**Authors**: Aarne Talman, Stergios Chatzikyriakidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.06231)  

**Abstract**: Human sentence processing is incremental, but phrase-structure grammars are usually given a semantics in which the order of rule applications plays no role. In this paper we introduce Path Grammars, a family of rewriting systems in which derivations follow a stack-controlled path traversing a phrase-structure tree from left to right. At each branching node, one child expands immediately while its right sister waits on a control stack, emitting words in surface order and maintaining a connected partial tree throughout. We prove that basic Path Grammars derive exactly the unlabelled derivation trees of context-free grammars. Extending the item structure with slashed categories (carrying filler terms) and LINK structures inspired by Dynamic Syntax enriches the assigned syntactic structures while preserving context-freeness and cubic-time recognition. Letting a slashed category carry a stack of pending fillers makes the formalism mildly context-sensitive: its languages are linear indexed languages, recognisable in polynomial time, and it generates cross-serial dependencies, as in Swiss German, with every argument placed in its canonical position. The crossing arises from the interaction between the filler stack and the control stack. The correspondence theorems, the incrementality results, the linear indexed upper bound and the cross-serial example are mechanised in the Rocq proof assistant. 

---
# On the use and limitations of large language models in historical scholarship 

**Authors**: Holle Meding, Aurel Daugs  

**Link**: [PDF](https://arxiv.org/pdf/2612.06215)  

**Abstract**: The integration of LLMs into historical research raises methodological and epistemological challenges. This analysis addresses five key issues: (1) hallucinations, (2) chrono-insensitivity, (3) informational presentism and Anglocentrism, (4) human alignment and content moderation, and (5) opacity. Against this backdrop, we demonstrate the potential of LLMs for Named Entity Recognition (NER) through a case study of GDR memory discourse and advocate a critical, use-specific engagement with LLMs. 

---
# NetHack+: A Configurable Environment for Long-Horizon Agent Research 

**Authors**: Jonathan Liu, Alex L. Zhang, Seth Karten  

**Link**: [PDF](https://arxiv.org/pdf/2612.06161)  

**Abstract**: NetHack remains a challenging benchmark for long-horizon decision-making despite extensive research employing reinforcement learning, imitation learning, and language-model agents. A substantial difficulty in NetHack derives from the lack of infrastructure surrounding the game. As a result, we present NetHack+, an upgraded game engine with 17 settings for varying game difficulty, 2.1x the throughput of the NetHack Learning Environment (NLE) at 64 games per thread, and integrations into Gym and Prime Intellect's Verifiers. We accomplish this by refactoring NLE to allow saving and restoring game state, configurable game mechanics, and custom observation and action interfaces embedded in modern LLM harnesses (Prime Agent and Claude Code). We also package a new metric BAL$_{min}$ to reward balanced progression in dungeon depth and experience, motivated by successful human runs and designed to limit rewards for agents that descend without gaining experience. Experimentally, interface improvements and continual harness optimization yield modest gains in BAL$_{min}$, reaching approximately 1.5x baseline performance. To demonstrate the utility of checkpointing, we introduce Prime-Agent-Explore (PAE), an orchestrator-based search algorithm that selects saved checkpoints and guides subsequent exploration. Using 30 attempts with full vision, PAE reaches 11.4% BAL$_{min}$ and 34.7% BAL$_{max}$, improving over the single-life baseline by 8.6x and 3.5x, respectively, and exceeding the best of k independent lives with the same number of attempts by 1.6-2.8x. With fog-of-war, PAE reaches 6.0% BAL$_{min}$ and 30.9% BAL$_{max}$, against 4.0% and 13.2% for the strongest single-life entry on the BALROG leaderboard (GPT-6 Astra). We also evaluate PAE on MiniHack, Crafter, and TextWorld, where it improves over a single attempt on all three and reaches the highest reported score on TextWorld. 

---
# Emergent Symbols or Reasoning Shortcuts? 

**Authors**: Xin Zhang, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.06114)  

**Abstract**: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with various role swaps or using an architecture that only considers which tokens are equal can eliminate them. In experiments with fixed roles and a large vocabulary, a 6-layer transformer trained from scratch initially reads the pattern, then, while maintaining training accuracy, switches to remembering the role of each token. This demonstrates the known transience of in-context learning, while standard interventions on this variable remain successful. With the same training amount, 12-layer transformers mostly keep reading the pattern. Pre-trained Gemma 2 and Llama 3.1 still read the pattern after fine-tuning with fixed roles. 

---
# Multilingual classification across the Alzheimer's disease continuum comparing linguistic features with fine-tuned language models 

**Authors**: Yonghua Huang, Ercong Nie, Hong Jiang, Wolfram Hinzen, Rui He  

**Link**: [PDF](https://arxiv.org/pdf/2612.06063)  

**Abstract**: Speech and language provide scalable, non-invasive signals of cognitive change across the Alzheimer's disease (AD) continuum, but how such information is best represented computationally in multilingual settings remains unclear. We pooled 1,019 picture-description transcripts in English, Chinese, and Greek and compared three approaches for three-group classification of healthy controls (HC), mild cognitive impairment (MCI), and probable AD (pAD): a feature-based machine-learning pipeline combining lexical-morphosyntactic, semantic, and LLM-as-a-judge discourse features; conventional fine-tuning of multilingual pretrained language models; and prompt-based fine-tuning. The feature-based model using all feature families achieved a macro-F1 of 0.568. The highest observed scores for vanilla and prompt-based fine-tuning were 0.700 (XLM-RoBERTa-base) and 0.705 (multilingual BERT), respectively. The 0.005 difference is descriptive. The findings characterize prediction within a pooled multilingual benchmark. Exploratory analyses showed that feature associations and held-out-language performance varied across languages and corpora. 

---
# Towards Training Your Language Flow Model from Scratch 

**Authors**: Adnen Abdessaied, Ravichandra Addanki, Axel Sauer, Dustin Podell, Robin Rombach  

**Link**: [PDF](https://arxiv.org/pdf/2612.06003)  

**Abstract**: We give a scalable recipe for training language flow models from scratch, geared toward the discrete nature of language and guided by an analysis of the noise level at which a token becomes decodable from its noisy embedding. With this recipe, we train FLUNG 8B with variational flow matching on roughly 1T text tokens and on open-source data only. In a controlled comparison at 1B scale, with identical data, tokenizer and training budget, the flow model keeps its quality under parallel decoding far better than discrete diffusion. Our 8B model is competitive with open-source discrete diffusion baselines in mathematical reasoning, code generation and instruction following, while preserving its quality under aggressive parallel decoding. Furthermore, it can be distilled to reach speed-ups of up to 13x compared to the full model. The aim of this work is to take language flow beyond the proof-of-concept stage and demonstrate that it is a viable option for general-purpose language modeling. 

---
# How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B 

**Authors**: Theodore O. Cochran  

**Link**: [PDF](https://arxiv.org/pdf/2612.05890)  

**Abstract**: MIT CSAIL researchers reported in November 2026 that GPT-6 Astra, editing 131,072 weights of the small reasoning model Qwen3.5-0.8B without training, raised its MATH-500 accuracy from 7.9 to 48.1 percent in thinking mode. The authors attribute the gain to repairing reasoning loops. Their evaluation did not report the model with thinking off, which is its default mode. We preregistered and ran that comparison. Both of the authors' thinking-on scores reproduced. Under the model card's non-thinking benchmark configuration, the unedited model reached 43.4 percent, recovering 82 percent of the accuracy gap between the unedited and edited thinking-on configurations. The edited thinking-on configuration kept a 7.85-point advantage over it, beyond the preregistered 5-point margin, while generating 5.9 times as many tokens per answer. With thinking off, edited and unedited models were statistically equivalent within that margin. On MATH-500, the edit's measured benefit is concentrated in the tested thinking-enabled configuration. Most of the reported improvement can be approached without modifying weights, by a change of inference configuration. 

---
# The Erasure Index: Your Model Still Remembers What It Unlearned 

**Authors**: Anna Borisiuk, Andrey Savchenko, Alexander Panchenko, Elena Tutubalina  

**Link**: [PDF](https://arxiv.org/pdf/2612.05870)  

**Abstract**: Unlearning benchmarks check whether a model stops producing target facts, which cannot separate removed from hidden knowledge. We show that the cost of relearning can tell them apart. The Erasure Index (EI) divides the steps to relearn forgotten facts by the steps the model needed before unlearning to learn invented facts. We audit three model families (4B to 8B), six methods and three factual question-answering benchmarks, after fine-tuning each model to answer the forget and retain facts. Where this can be settled, facts are hidden, not removed. On TOFU, checkpoints that forget cleanly relearn facts in 16-31% of the steps a model trained without them needs. Training on half the forgotten facts restores some of the other half, and repeating the question lifts one checkpoint's forget recall from 0.08 to 0.78. Of the 24 configurations that forget cleanly at every seed, 15 relearn faster than a small invented set is learned, at all seeds. The others relearn more slowly at some or all seeds, but none shows removal: their cost comes with factors such as instability under data shuffling or a diverging optimizer. On RWKU, all four single-seed results that look like erasure come with broken generation, so high relearning cost alone does not show erasure. 

---
# Vocabulary Adaptation for Modeling Cross-Lingual Transfer in Second Language Models 

**Authors**: Zhuojing Huang, Miyu Oba, Lisa Beinborn  

**Link**: [PDF](https://arxiv.org/pdf/2612.05816)  

**Abstract**: A central phenomenon in second language acquisition is cross-lingual transfer: knowledge from a learner's first language (L1) influences their acquisition and online processing of a second language (L2). Transfer effects are particularly noticeable on the lexical level. However, current approaches to modeling second language acquisition typically treat vocabulary construction as a default design rather than a factor that actively shapes cross-lingual transfer. In this work, we compare different conditions for introducing L2 vocabulary into the existing L1 representation space. We evaluate their impact on both the morphosyntactic proficiency of L2 models and the extent to which model surprisal predicts eye-tracking measures from human L2 readers. While previous work commonly adopts a shared bilingual vocabulary before L1 training, we show that introducing the bilingual vocabulary after L1 acquisition is crucial for capturing cross-lingual transfer and provides a better account of variation in human L2 reading behavior. 

---
# Words or Contexts? What Word-Level Labels Built from Surprisal Trajectories Measure 

**Authors**: Nazanin Shafiabadi, Guillaume Wisniewski  

**Link**: [PDF](https://arxiv.org/pdf/2612.05791)  

**Abstract**: Studies of how language models learn words often follow the surprisal of individual words across training and summarise each trajectory by a slope, a final level or a category. We show that such summaries often reflect the contexts sampled for a word more than the word itself. Most words are rare, so their means rest on few contexts and separate words poorly; once surprisal is split into a word-specific and a context-specific term, its measured trend owes little to the first; and in a published set of word categories, nearly all the words placed in atypical categories rest on fewer than five contexts, and they change when the mask positions are drawn again. We recommend reporting, before interpreting differences between words, the between-word reliability of a summary, its word-specific and context-specific terms separately and, for categorical labels, their agreement across independent draws of contexts. 

---
# VALAA: Learning When to Trust Annotations in LLM-based Active Learning for Information Extraction 

**Authors**: Salim Abdou Daoura, Sondes Bannour Souihi, Romaric Besançon, Olivier Ferret  

**Link**: [PDF](https://arxiv.org/pdf/2612.05780)  

**Abstract**: Collecting high-quality labeled data remains a major bottleneck in training supervised NLP models. LLM-based Active Learning (AL) offers a promising approach to this problem by reducing the need for human annotation. However, noisy labels generated by LLMs often limit performance gains, particularly on challenging tasks such as sequence labeling. To address this issue, we introduce VALAA, a novel framework that helps select informative and reliable annotations and mitigate label noise. We further propose an in-depth analysis of the noise introduced by LLM annotations and show that VALAA effectively reduces the different types of noise. We demonstrate that our framework outperforms previous LLM-based AL frameworks with a large-scale evaluation across two information extraction tasks, Named Entity Recognition and Event Detection, on four datasets and for three open-weight LLMs. 

---
# CommonsWire: A Maintained, Rights-Checked Corpus of Openly Licensed News in 50 Languages 

**Authors**: Obada Kraishan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05772)  

**Abstract**: Research on news text often rests on articles that cannot be shared, because most publishers keep the copyright in their work. Some newsrooms release their articles under Creative Commons licenses or into the public domain, but collecting them at scale raises questions that a license tag does not answer: which license applies on a given date, which articles a publisher republished from others, whose name the credit must carry, and what happens when an article is corrected or removed after it was collected. CommonsWire is a full-text corpus of openly licensed news built around those questions. Version 0.3.0 holds 297,287 articles (141.8 million words) in 50 languages from nine publishers and 62 sources, published from 2001 to 2026. Each row carries its own license and the credit line its publisher asks for. A source enters only after its publisher's own pages are read against a four-point rule, and a registry of 151 publishers and language editions keeps the page, the date and the exact words behind every verdict. Rules applied by code hold back 44,206 articles and have left out 3,827 third-party items, and every hold and drop is counted. The corpus is maintained: weekly versions add new articles, replace corrected ones and drop removed ones, and a changes file records the history of each article. A dated comparison with two other lists of openly licensed news shows how a publisher's current pages can differ from a list's tag. The data, the code and the registry are public. 

---
# Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages 

**Authors**: Yuxiang Wei, Sherry Ruan, Liwei Jiang, Qizhen Lan, Jonas Mueller  

**Link**: [PDF](https://arxiv.org/pdf/2612.05742)  

**Abstract**: Peer review committees rely on independent reviewers to catch different weaknesses and correct one another. We test whether this holds for panels of up to eight LLM reviewers from different model families. Across 1,404 submissions to six machine learning conferences (2021-2025), we compare against recorded human judgments from four stages: independent review, rebuttal, discussion, and area chair decision. Individual LLM scores agree with human reviewers as well as other humans, with Kimi K3 the strongest. Surprisingly, eight LLMs score papers only as well as 2.4-3.0 human reviewers: even pooled, they miss 33-47% of human-raised weaknesses, and their scoring errors are two to four times as correlated as human reviewers'. Through rebuttal, discussion, and the area chair's decision, the reviewers move together and their shared errors persist. We test six remedies, such as diversifying models, highlighting missed weaknesses, and discouraging conformity. None restores independent judgment while improving panel scoring. While current AI paper reviews are useful for surfacing concerns, we caution against relying on full-cycle LLM panel review to score papers without a human in the loop. We release our review traces, code, and human annotations of the weaknesses LLM reviews miss. 

---
# Enhanced Two-Phase Membership Inference Attacks on Large Language Models 

**Authors**: Ahmad Mohammadi, Ivan Habernal  

**Link**: [PDF](https://arxiv.org/pdf/2612.05728)  

**Abstract**: Membership inference attacks (MIAs) on large language models (LLMs) compromise privacy by identifying whether a specific data sample was included in the model's training dataset, exploiting the empirical observation that LLMs remember the data they were trained on. The goal of MIA is to detect a signal during the inference phase that indicates whether the data were memorized. However, existing research doubts that MIA works reliably on LLMs, and if so, it requires a large number of documents. In this work, we address two open questions. First, by proposing ETP-MIA which significantly outperforms the existing state of the art, we demonstrate that the MIA works on LLMs even on short lengths of target text. Second, we test ETP-MIA in a challenging real-world scenario by auditing LLaMA3-70B for the use of copyrighted books. We identify several books whose memorization signals are consistent with membership in the pre-training data, and we show with additional control experiments that these signals cannot be explained by the age of the text or other properties unrelated to membership, offering a valuable method for real-world privacy auditing. 

---
# SensiDiff: Distilling Structured Text Comparison into Encoder Models 

**Authors**: Jannis Vamvas, Michelle Wastl, Rico Sennrich  

**Link**: [PDF](https://arxiv.org/pdf/2612.05725)  

**Abstract**: Recent LLMs can compare and annotate different language versions of a text with high accuracy -- our evaluation shows that they can predict a diff-like data structure that visualizes differences between cross-lingual text versions. However, this process is too slow for real-time applications, which motivates distillation into a more efficient architecture. This paper presents a family of encoder models trained on LLM-annotated sentence pairs between English and 42 other languages. We first distill these annotations into the encoder, then fine-tune on in-domain labels. Experiments on two text domains show that this two-stage training improves downstream accuracy and enables cross-lingual transfer. Overall, the best encoder model reaches 86%-96% of the LLM teacher's accuracy. However, transfer between domains remains a challenge for encoder models. 

---
# ARISE: Understanding Failure Modes and Improving the Performance of RLT in Practice 

**Authors**: Junyu Lu, Jinwei Liu, Shichao Weng, Yuhua Zhou, Cheng Qian, Haojie Luo, Wantong Zhang, Zhiqiang Wang, Zixuan Feng, Rongfeng Wang, Chuan Xiao, Shuyuan Zheng, Jinwei Du, Tiancheng Feng, Guanwu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05720)  

**Abstract**: Online reinforcement learning (RL) can improve the diverse manipulation capabilities of pretrained vision-language-action (VLA) models, especially in millimeter-level precision alignment, but directly fine-tuning the full model online is expensive and can erode pretrained competence. RL Token (RLT) sidesteps this cost: it keeps the VLA frozen and learns a small actor-critic over a compact token readout of its features, raising success rates and execution speed after only a few hours of online practice. However, these improvements do not always materialize in practice: in our experiments, the public RLInf implementation of RLT can fail to learn at all, exhibiting failure modes such as Critic hacking and failed capability inheritance. We analyze how each failure arises in controlled experiments and propose Anchored Residual Improvement from Successful Experience (ARISE), a training recipe that prevents these failures and improves beyond RLInf-RLT. ARISE comprises five techniques---Split-Path Clipping, Critic LayerNorm, a Residual Actor, Success Anchors, and Chunk-Level gSDE. Across three precision-manipulation benchmarks, ARISE consistently outperforms RLInf-RLT---on Letter Ensemble it reaches 78% test success with 560 online episodes, fewer than half the 1,200 RLInf-RLT needs even with Critic LayerNorm (collapsing to 0% without it), and on RoboDojo Build Tower it reaches 74% success while RLInf-RLT's Actor remains at 0% despite a 60% frozen-VLA baseline. 

---
# Guará 0.8B: A Small Language Model for Brazilian Contexts 

**Authors**: Wandemberg Gibaut, Pedro Augusto Luiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.05680)  

**Abstract**: We present Guará 0.8B, a small language model for Brazilian contexts obtained through continued pretraining and instruction tuning of Qwen3.5 0.8B Base. Its recipe combines a configured 50-million-token Aurora-PT adaptation stage with one billion serialized instruction tokens, balancing general assistance, reasoning, code, tool-oriented interaction, retrieval, structured output, and Brazilian examination contexts. The resulting text model contains 752 million parameters. We compare it with five compact instruction models using nine Portuguese-harness tasks and 44 tasks from a modified PoETa V2 execution, auditing 318 model-task artifacts. Guará achieves the highest observed ENEM and OAB accuracy and HateBR macro-F1 in the Portuguese harness among these comparators; documented examination-source overlap prevents interpreting the ENEM and OAB results as evidence of generalization to unseen questions. Modified-PoETa results extend the profile to code descriptions, reasoning, and proverbs. We document completed task coverage, dataset substitutions, output-scoring sensitivity, and corrected similarity scoring rather than treating the execution as an official leaderboard result. All six models use the modified PoETa protocol. The study presents a reproducible compact-model recipe and a task-dependent evaluation profile; documented examination-source overlap, absent ablations, and protocol differences limit causal and generalization claims. 

---
# Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets 

**Authors**: Xinxin Zhang, Pu Zhao, Cheng Ji, Chao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05672)  

**Abstract**: With the widespread deployment of large language models (LLMs) in long-sequence generation, the core optimization objective is shifting from solely improving model quality to balancing generation performance with autoregressive decoding efficiency. Existing self-speculative decoding methods address this challenge by reusing the target model as its own drafter; however, most designs rely on coarse-grained depth or module shortcuts, leaving substantial fine-grained computational redundancy on the draft side underutilized. To this end, we propose training-free bi-grained self-speculative decoding(Bi-SSD), a framework that achieves fine-grained optimization of draft-side computation by searching for verifier-aligned draft subnets within the unchanged target model. Specifically, we first perform analysis at both the block level and the MLP channel level to evaluate their impact on verifier acceptance rate and actual inference latency, based on which we construct draft subnets. Bi-SSD then jointly searches and materializes candidate draft subnets, determines whether to enable compensation based on validation set performance, and selects effective subnets according to the actual acceptance rate and inference speed observed during draft-verification processes. Finally, we introduce probe aware dynamic routing (PADR), which adaptively selects among candidate dynamic draft subnets, and integrates it with exact batched verification to improve inference throughput while preserving the output distribution of the target model. Experimental results demonstrate that Bi-SSD effectively reduces redundant computation on the draft side and improves practical inference throughput, achieving exact verification with the full target model without requiring additional training or introducing an independent draft model. 

---
# Heard but Not Spoken: Locating and Mitigating the Paralinguistic Bottleneck in Spoken Language Models with Warning-Elicited Preference Training 

**Authors**: Hsiao-Ying Huang, Abdelrahman Mohamed, Hung-yi Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.05670)  

**Abstract**: Spoken language models (SLMs) struggle to produce paralinguistically appropriate responses in speech-to-speech interaction, but the source of these failures remains unclear. We examine three functional requirements in response generation --- perception, decision, and realization --- and find that paralinguistic attributes are linearly decodable from hidden states, but do not consistently guide appropriate response decisions. The Behavior-Warning prompting improves response content more than delivery, while attribute-related separation regarding speech realization diminishes toward the final speech-generation layers and is not reliably strengthened by prompting. We therefore propose Warning-Elicited Direct Preference Optimization, which uses the SLM's own guideline-elicited responses as preference supervision, enabling paralinguistic-aware single-pass generation without extra guidance. Our best variant improves overall win-rates against a fixed reference from 37.0% to 58.1% on SpeechParaling-Bench and from 33.2% to 53.6% on EchoMind, also surpassing its source two-pass prompting condition. Training further improves paralinguistic alignment and late-layer speech-channel separation while preserving general capability on VoiceBench. 

---
# A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt 

**Authors**: David Hartmann, Hadi Asghari, Bettina Berendt, Arman Noroozian  

**Link**: [PDF](https://arxiv.org/pdf/2612.05667)  

**Abstract**: Generative AI chatbot services increasingly answer user prompts by retrieving and synthesising web content, intensifying tensions over the bots that scour the open web. In the absence of other low-barrier technical solutions, the Robots Exclusion Protocol (this http URL) remains the primary way for web publishers to grant or deny bots access to their content. This voluntary consent system is in crisis, yet prior evidence is largely observational, and to our knowledge no controlled audit of GenAI chatbot services' compliance exists. Moreover, providers now run separate pipelines for training data collection, search indexing, and prompt-time retrieval, so honouring a consent signal in one pipeline need not carry over to another. We ran a controlled honeypot audit of six chatbot services: we published 24 synthetic researcher profiles, each under one of four consent-signal settings, probed them daily through provider APIs for 120 days, and compared the responses with our server logs. Chatbot services do not all behave alike. Four of six providers largely honour consent signals present at publication, and when a restriction is lifted, several resume retrieval within days. One provider kept returning restricted content regardless. When consent is withdrawn, however, a case prior research has left unexplored, retrieval of already indexed content changes very little. Our server logs explain why: the agents that read the directive are often not the ones that fetch content to answer prompts. Consent can thus be given but not effectively withdrawn. We argue that this asymmetry matters for fairness and AI governance, as it places the burden of consent on content producers, who have the least technical leverage. We contribute a reusable honeypot method for auditing inference-time compliance. 

---
# E2Mem: Learning to Evolve Agentic Memory Efficiently via Reasoning within Semantic Boundaries 

**Authors**: Haoyue Zhang, Zeyu Liu, Jinghe Zhao, Hualei Zhang, Jie Zhang, Song Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05645)  

**Abstract**: Memory-augmented LLM agents leverage historical experiences and contextual knowledge to support robust long-horizon reasoning and interactions. However, existing RL-based memory agents face critical bottlenecks: memory construction often operates on pre-defined structures and isolated sentences or fixed-length chunks, ignoring cross-turn semantic dependencies and leading to severe redundancy and fragmentation. To address these issues, we propose \textbf{E2Mem}, an efficient evolution paradigm for agentic memory via \textit{Reasoning within Semantic Boundaries}. E2Mem redefines the basic memory unit from isolated chunks to segments partitioned by semantic boundaries, ensuring semantic continuity and preserving information integrity during memory construction. Building upon these semantic boundaries, we introduce a reasoning-driven memory construction mechanism that empowers agents to autonomously explore optimal memory construction strategies, replacing rigid pre-defined constraints. Finally, reinforcement learning (RL) is integrated to enhance the agent's memory refinement capabilities. Experimental results on the LongMemEval benchmark demonstrate that E2Mem achieves a 2.7$\times$ context compression ratio, substantially reducing memory cost while still outperforming strong baselines in accuracy (i.e., 4.1\%$\sim$47.0\% gains). 

---
# Do Fandoms Have a Voice? Tracing Stylistic Conventions Across Fan Communities and Genre Norms 

**Authors**: Marc Barcelos, Mia Jacobsen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05528)  

**Abstract**: In this paper, we employ stylistic and semantic analyses on a corpus of fanfiction to understand the differences in authorial voice across fan communities and genre norms. We compare the writing style of a random sample of fanfiction against five specific fan communities. This allows us to compare the specifics of individual fans' and fan communities' writing styles to map how the writing style of individual fans collectively create the writing style of the community. We measure both the differences between communities as well as the variation within communities over time to assess the degree of stability of communal authorial voices. Additionally, we compare the writing style of four different Maturity Ratings to reproduce findings from previous research that finds genre norms to influence the linguistic style of fanfiction. Based on a factor analysis of 71 measures, we score texts along 10 explainable factors that are then used to compare and contrast groups via coefficients derived from a multinomial logistic regression classifier. Our results indicate that fandoms have distinct writing styles that arise after a period of conventionalization and subsequently ebb and flow across a baseline writing style range. Similar for Maturity Ratings, we find General Audience texts and Explicit texts to be clearly differentiated; however, model performance indicates that Maturity Ratings are not as easily separable as fandoms when it comes to our measures of stylistic variation. 

---
# PharmkGPT A KG Enhanced RAG Framework for Reliable Biomedical Question Answering in Alzheimer's and Delirium 

**Authors**: Zhangming Niu, Li Fu, Xianglu Xiao, Wenfan Wu, Shenglong Deng, Ruixue Ai, Xiaofeng Wang, Xinyue Zhang, Jieen Deng, Nan Yang, Yingying Fang, Lingkang Kong, Yehani Wedatilake, Geir Selbaek, Leiv Otto Watne, David C. Rubinsztein, Evandro Fei Fang, Guang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05509)  

**Abstract**: Large language models (LLMs) show promise for biomedical discovery but can generate plausible yet factually incorrect outputs, limiting their use in evidence-intensive biomedical research. Here, we develop PharmkGPT, a knowledge graph (KG)-enhanced retrieval-augmented generation (RAG) framework for complex disease research. We validate PharmkGPT using Alzheimer's disease and delirium, conditions with overlapping clinical presentations but distinct pathological mechanisms that require synthesis of fragmented biomedical literature. We constructed domain-specific KGs from 284,698 PubMed abstracts, comprising 61,356 entities and 1,424,760 relationships, and an expert-reviewed benchmark of 1,045 questions spanning five biological domains. On a curated retrieval corpus of 5,059 abstracts, PharmkGPT achieved 95.62% accuracy, exceeding the strongest evaluated RAG baseline, HippoRAG2 (88.38%), by 7.23 percentage points and the best locally deployed LLM, Gemma3-27B (81.91%), by 13.70 percentage points. Exact-source Recall@10 reached 97.13%. On the independently developed PubMedQA PQA-L subset, PharmkGPT-retrieved evidence increased accuracy from 14.4% under closed-book generation to 54.0% using the same generator, with exact-source Recall@10 of 88.2%. A candidate-gene case study illustrated literature-supported evidence synthesis from proteomics-derived gene lists. These results support PharmkGPT as an evidence-grounded framework for biomedical literature exploration and question answering. 

---
# VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training 

**Authors**: Manh Quy Nguyen, Ngoc Dung Nguyen, Dinh Hoan Trinh, Manh Quan Tran, Hoang Hung Nguyen, Xuan Duy Ta, Quang Huy Phung, Hoang Hiep Lai, Minh Duc Truong, Ngoc Mai Thieu, Ha Dinh, Duy Tung Doan, Xuan Tuyen Dinh, Tien Dung Vu, Evan Acharya, Van Le, Rakesh Paul, Quan Tran Minh, Que Nguyen, Vu Tong, Thanh Do, Utkarsh Vaidya, Ha Nguyen, Raunak Kalani, Thuc Vu, Ngoc Hoang Nguyen, Viet Hoang Nguyen, Huyen Do, Shyamala Prayaga, Khac-Hoai Nam Bui  

**Link**: [PDF](https://arxiv.org/pdf/2612.05507)  

**Abstract**: Developing sovereign large language models for low-resource languages requires strengthening language-specific knowledge without eroding the reasoning, coding, multilingual, and agentic abilities of frontier-scale pretrained models. We present VAI-1.3, a sovereign Vietnamese LLM built from the pretrained Nemotron 3 Super 120B-A12B Base model. Rather than adapting an already aligned model, VAI-1.3 rebuilds an end-to-end adaptation and post-training pipeline: continual pretraining (CPT), two-stage supervised fine-tuning (SFT-8K and SFT-128K), multi-environment reinforcement learning with verifiable rewards (RLVR), and on-policy distillation (OPD) with GRPO-based alignment, drawing on a Vietnamese data ecosystem providing more than 80B Vietnamese token exposures across the training stages. CPT builds Vietnamese knowledge while limiting catastrophic forgetting; SFT develops instruction following, long-context, and tool-use skills; RLVR improves reasoning and task completion; and OPD transfers behaviors from stronger teachers while aligning the model to Vietnamese deployment. We subsequently recalibrate the multi-token prediction head to speed up speculative decoding. Compared with the Nemotron 3 Super instruction-tuned model, VAI-1.3 improves VMLU from 76.56 to 85.47 and Vi-Safety from 81.54 to 97.99 while retaining strong general performance, including 93.33 on AIME and 78.00 on Tau2-Airline. On our Vietnamese Legal Harness Benchmark, the final checkpoint reaches 88.78 document recall, beating the larger DeepSeek-V4-Flash (87.19) and the RLVR checkpoint (80.15), while the RLVR checkpoint achieves the best Combined F1 (66.25). These results show a practical path to frontier-scale sovereign LLMs through capability-preserving language adaptation. 

---
# Learning to Understand In-Group Language through Simulation 

**Authors**: Ne Luo, Lea Frermann, Feng Liu, Christine de Kock  

**Link**: [PDF](https://arxiv.org/pdf/2612.05492)  

**Abstract**: Community-specific (or in-group) language remains challenging for large language models (LLMs) to understand, as annotated data is scarce and such expressions are underrepresented in both models' training data and the broader population of language. This narrows the utility of LLMs, particularly in the fragmented and dynamic world of online communication. In this work, we explore whether training on simulated lexical innovations can improve LLMs' understanding of in-group language. We investigate two simulation methods, namely, instruction-based simulation and language game-based simulation, to synthesise community-specific lexical innovations with LLMs, and use the simulated data for fine-tuning. Using data from a real-world in-group language glossary, we evaluate the models in two meaning inference tasks: explanation generation and word sense disambiguation. Experimental results suggest that fine-tuning LLMs on simulated data improves model performance in these tasks. Our findings indicate that simulation-based learning serves as a promising approach in a domain where data is scarce and expensive. 

---
# Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling 

**Authors**: Jiaquan Zhang, Yunbo Long, Pengze Li, Zihang Zeng, Xi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05460)  

**Abstract**: Long-context generation must integrate distant evidence while controlling the cost of repeated token prediction. We present LaLanD (Linear Attention Language Diffusion), which combines absorbing-mask diffusion with bidirectional RWKV-7 recurrence. Each round predicts unresolved tokens from the observed context and previously revealed answer tokens. Independently parameterized forward and reverse RWKV-7 streams are combined by a token- and feature-dependent gate. Noise-level modulation conditions the fused representation on the denoising stage. This design integrates visible evidence from both directions within each pass, while the evolving answer canvas supplies updated conditioning across rounds. LaLanD 1.3B, trained from scratch on 120B DCLM tokens, achieves lower masked-diffusion perplexity estimates on five of seven test corpora than published full-attention MDLM and DiffuMamba results at the same DCLM token budget. Its six-task zero-shot accuracy reaches 40.11%, competitive with the 7.2B RWKV-pretrained B$^3$D-RWKV and above DiffuMamba. LaLanD also leads DiffuMamba on 14 of 16 LongBench-derived tasks, including all seven reading tasks, and preserves a 64K-to-1K relative perplexity of 0.901 versus 21.720. With fixed-size recurrent states, its $K$ full-canvas denoising rounds require $O(K(H+N))$ sequence-mixing operations. 

---
# Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks 

**Authors**: Jingcheng Liang, Seungyeon Jwa, Zhecheng Sheng, Shuyu Gan, Dongyeop Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05418)  

**Abstract**: LLM-driven evolutionary search has achieved substantial progress on open-ended tasks with computable objectives. For non-verifiable open-ended tasks, however, solution quality cannot be measured directly, motivating the use of natural-language rubrics for evaluation. Defining an adequate rubric before search begins is difficult, as task descriptions may leave important quality dimensions unspecified. Even an initially useful rubric may lose discriminative power as the population improves: candidates can satisfy its criteria similarly well while still differing meaningfully in quality, a problem we refer to as the rubric ceiling. We introduce BISCUIT, a bilevel framework that co-evolves candidate solutions and their evaluation rubric. The search optimizes solutions under the current rubric. At fixed intervals, a proposer analyzes patterns in the scored population to locate criteria that have become uninformative, and an independent judge screens proposed modifications against external domain references, adopting revisions that maintain or improve rubric quality. The revised rubric then guides the next phase of search. We evaluate BISCUIT on 60 tasks from five benchmarks spanning professional writing, healthcare, legal practice, and financial analysis. Across two backbone models, BISCUIT achieves the highest average official score, outperforming the strongest evolutionary baseline by 3.4 and 3.1 points. The advantage persists at equal budget. 

---
# SparseCheck: Sublinear Verification and Targeted Repair for Long Language-Model Reasoning Traces 

**Authors**: Huan Li, Kaige Song, Ming Wang, Sijia Song, Jinbo Hao, Ji Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.05417)  

**Abstract**: Long reasoning traces are expensive to verify step by step, yet a failed solution often contains only a few faulty transitions. We introduce SparseCheck, an inference-time algorithm for this sparse-error regime. It queries a black-box interval verifier, splits only intervals judged to contain an error, and regenerates only the localized windows while preserving trusted checkpoints. Each interval decision is a sequential probability-ratio test, which controls the probability of missing or hallucinating an error despite verifier noise. For a trace of $T$ steps with $k$ faulty steps, SparseCheck uses $O(k \log(T/k))$ interval decisions rather than $T$ atomic checks while reading $O(T(1+\log k))$ step-tokens, and we prove exact localization with probability at least $1-\delta$ under a symmetric noisy-verifier model. Controlled simulations over traces of up to 256 steps show $4.2$--$12.0\times$ fewer verifier calls than stepwise verification at 10% verifier error, with at least 99.8% exact localization. On four reasoning benchmarks, SparseCheck reaches a 46.3% mean score, 1.1 points above OmegaPRM, while using 39% fewer verifier-input tokens and retaining 81% of the original trace; it also localizes faulty steps more accurately than TTEL on every error type. Verification cost should scale with the number of mistakes, not with the length of the trace. 

---
# Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech 

**Authors**: Bagzhan Karl  

**Link**: [PDF](https://arxiv.org/pdf/2612.05410)  

**Abstract**: Most text-to-speech systems are trained on read speech and sound like it: even, clean and a little too perfect. People talking to each other pause, hesitate, speed up and change pitch, and these habits are learned most easily from conversation, which rarely comes with transcripts. We present Caesura, an English text-to-speech model built in two stages. First, a 515M speech language model is pretrained without any text on about 96k hours of conversational speech, as Mimi codec tokens. Second, the same model is taught to read: the script, a voice prompt and an optional turn of the other speaker are placed before the target speech in one sequence, and the model is fine-tuned on 7,053 hours of transcribed speech. New inputs start at zero, so fine-tuning begins exactly from the pretrained model. With equal reading budgets, starting from the pretrained model gives a validation loss 0.19 nats lower on the first codebook and 0.86 nats lower on the acoustic codebooks than starting from scratch, and predicted naturalness (UTMOS) 0.9 higher, although single takes are not read more accurately. We find that text normalisation, not phoneme input or model changes, fixes most reading errors on hard words; that the model reads with a tempo close to real speech and adds fillers on its own; and that the voice prompt is used strongly while the other speaker's turn is hardly used, so the reply does not yet take its manner from it. A manner level from calm to lively, with guidance at inference, sets how many fillers the model adds. On a 30-text comparison set, with the best of five takes chosen by a different recogniser than the scoring one and no manner level, Caesura reaches a word error rate of 0.016 (0.025 with a single take), against 0.014 and 0.002 for single takes of two commercial systems, at the same speaking rate. Code and weights are released under Apache-2.0. 

---
# Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders 

**Authors**: Franziska Weber, Tri-Thien Nguyen, Nadine Bayerl, Johanna P. Müller, Siming Bayer, Andreas Maier, Bernhard Kainz, Matthias S. May, Michael Uder, Niklas A. Lackner  

**Link**: [PDF](https://arxiv.org/pdf/2612.05382)  

**Abstract**: Purpose: To evaluate local large language models (LLMs) and ModernBERT variants for privacy-preserving retrospective curation of thoracic computed tomography (CT) report datasets in a resource-constrained hospital setting, using a radiologist-defined report-section-based proxy for the actionability of findings.
Materials and Methods: In this retrospective study, German adult thoracic CT reports from 2020 to 2025 were used to create patient-disjoint subsets for model development (n = 1000), internal in-distribution (n = 800), and temporal holdout testing (n = 200). External testing used English CT-RATE reports (n = 1000). Reports were manually labeled as normal, findings-level abnormal, or impression-level abnormal, corresponding to no current lung abnormality, a current lung abnormality mentioned only in the findings, or a current lung abnormality mentioned in the impressions. Fine-tuned ModernBERT models, CPU-based small LLMs, and GPU-based large LLMs were evaluated across model variants, prompting strategies, and original German versus English-translated internal reports. The best configuration per model category by macro F1 was evaluated on the test sets using class-wise F1, macro F1, accuracy, and output-format failure rate. Paired bootstrap testing with 10 000 iterations compared macro F1 between final model configurations.
Results: GPT-OSS 120B with rule-guided prompting achieved the highest macro F1 on the internal in-distribution (0.96), temporal holdout (0.99), and external (0.98) test sets, significantly outperforming the second-best model. BioClinical-ModernBERT-base achieved macro F1 0.92, 0.93, and 0.51, and Llama 3.1 8B with two-step prompting 0.70, 0.75, and 0.77.
Conclusion: GPT-OSS 120B performed best and most robust, while BioClinical-ModernBERT-base provided a fast CPU-feasible option for internal retrospective dataset curation. 

---
# EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants 

**Authors**: Ruofan Hu, Weijie Chen, Rongsheng Zhang, Yidan Lin, Shengyang Xu, Tangjie Lv, Tao Jin, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.05380)  

**Abstract**: Memory systems help conversational assistants personalize responses using past interactions. However, the connection between a past memory and the current request is often unstated. This unstated connection is known as an implicit association. Existing benchmarks cover a limited range of implicit association types. They also provide limited evaluation across the memory pipeline. To address these gaps, we introduce EchoMem, a benchmark of 1,309 instances with conversation histories up to 193K tokens. Drawing on regulatory focus theory, EchoMem organizes implicit associations into constraint-oriented (C) and optimization-oriented (O) categories across nine subtypes. Each instance pairs a current request with a target memory and a bridging relation that explains why the memory should inform the response. For evaluation, instance-specific rubrics score end-to-end responses, while stage-wise metrics assess memory retention, delivery, and utilization. We evaluate 11 systems spanning four memory architecture families. On average, systems retain 98.1% of eligible target memories in the store but achieve an effective delivery rate of only 52.4%. Even after full delivery, memories are not always effectively utilized, with C associations achieving higher utilization than O associations. Our code and benchmark are available at this https URL. 

---
# SemCDCL: Conflict-Driven Semantic Backjumping for Efficient Language Model Reasoning 

**Authors**: Jia Song, Chaoyang Zhang, Wei Liu, Xiang Li, Lei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05374)  

**Abstract**: Test-time reasoning methods usually repair a failed language-model trace by restarting, resampling its last step, or expanding a search tree. These strategies discard a useful signal: a verifier's failure often implicates a small, non-local subset of earlier decisions. We introduce SemCDCL, a model-agnostic inference algorithm that treats reasoning as dependency-aware search. Each generated step declares the prior claims on which it depends. When verification fails, SemCDCL extracts a minimized conflict set, learns a nogood that blocks semantically equivalent combinations of claims, and backjumps to the most recent implicated decision. Conservative semantic matching makes nogoods reusable without assuming exact string identity. We give sufficient conditions for safe pruning and completeness relative to a finite abstract search space. In a controlled study with matched proposal order, SemCDCL reduces decision expansions by up to 3.12$\times$ over chronological repair, and the gain grows with dependency span. On four reasoning benchmarks, where all methods traverse the same candidate lattice, SemCDCL reaches 63.8% mean accuracy with 14.8% fewer generated tokens than chronological repair (63.4%), while keeping unsafe pruning below 1%. These results suggest that verifier feedback should be used not only to score traces, but also to learn which combinations of decisions must not be revisited. 

---
# CETaD: Contradiction Extraction from Textual Data using Siamese Network Embeddings 

**Authors**: Amirhossein Derakhshan, Hossein Rahmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.05348)  

**Abstract**: Contradiction extraction from textual data has important applications in fake news detection, rumor identification in social media, and verification of factual claims in scientific texts. Although contradiction detection between two sentences has been studied as a subfield of Natural Language Inference (NLI), and various models have been developed, applying these models to extract contradictory sentence pairs from large text corpora remains unexplored. In this paper, we propose CETaD, a method which first trains a siamese network on NLI datasets. Secondly, the trained Siamese network is used to embed the sentences of the target corpus. Finally, by selecting a set of representative points in the embedding space and comparing sentence embeddings with these representative points, contradictory sentence pairs are efficiently extracted. Numerical results show that the pairs retrieved by CETaD are contradictory with a probability of over 85%. Furthermore, a more rigorous evaluation of CETaD was conducted by constructing a dedicated corpus using fact-checking datasets. To assess its performance in real-world applications, CETaD was applied to abstracts of medical research papers from PubMed. In addition to extracting contradictory sentence pairs in this domain, the retrieved sentences were further evaluated using a large language model. 

---
# Perdura: The Model Decides, the Runtime Keeps State 

**Authors**: Haoyu Wang, Zhen Wang, Zhiyu Yang, Hanqing Wang, Kaichen Huang, Shuo Wang, Bo An  

**Link**: [PDF](https://arxiv.org/pdf/2612.05288)  

**Abstract**: Language-model agents work inside a harness, the loop that builds the model's context and executes its actions. As models grow stronger, how much should the harness still do? Today it keeps a transcript, a record of what happened, and leaves the model to work out at every step what holds now. We argue for a division of labor: the model decides, and the harness keeps the state of the task. The division holds for any task when actions are code, as in CodeAct: the state they create is the state of a running program. Perdura is a CodeAct harness whose runtime keeps this state and shows the model a projection of it. Against four widely used harnesses, Perdura lies on the score-cost Pareto frontier in seven of eight model-benchmark settings. Without its state mechanisms, a strong model holds its score within run-to-run variation at 11-38% higher cost, and a runtime killed mid-task resumes from its stored state. 

---
# CurveK: Throughput-Curve Estimation for Batched Speculative Decoding 

**Authors**: Guanghui Wang, Ting Ma, Zhiyong Yang, Zitai Wang, Meizhen Liu, Jinfeng Li, Longtao Huang, Hui Xue, Haiwen Hong, Qianqian Xu, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05252)  

**Abstract**: Speculative decoding accelerates large language model inference by drafting multiple tokens and verifying them simultaneously, but its efficiency critically depends on selecting an appropriate draft length $k$. This choice is particularly challenging in batched serving environments, where diverse requests share a common draft length but exhibit different acceptance patterns. Existing methods dynamically adjust $k$ using arm-level rewards, draft-side statistics, or acceptance estimates. However, we theoretically show that these signals remain coarse: they do not directly represent how acceptance changes across draft positions in the current batch. This position-specific view defines a throughput curve over candidate draft lengths, whose maximum gives the draft length selected by our objective. Motivated by this insight, we formulate dynamic draft-length selection as estimating the batch throughput curve and choosing its peak. We propose CurveK, a lightweight and easy-to-implement method that estimates this curve from accepted-token depths already returned by the verifier. Importantly, CurveK requires neither additional training nor changes to the verification process. Experiments with 8B and 70B models in vLLM show throughput improvements over baselines across diverse workloads, including mixed-workload settings. Ablation studies validate the design of CurveK, and further analysis shows that its curve estimates consistently select high-throughput draft lengths. 

---
# Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training 

**Authors**: Khanh Le, Kiet Anh Hoang, Bao Nguyen, Duy Vo, Dung Vo, Thai Tran, Edward Nguyen, Danh Vo, Vu Le, Mai Nguyen, Khoa D. Doan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05245)  

**Abstract**: Incremental text streams from real-time applications such as streaming automatic speech recognition (ASR), translation, and live writing assistants frequently suffer from compounding corruptions, including formatting omissions, casing errors, and diverse typographical or acoustic noise. Prior streaming post-processing methods remain fragmented, relying on rule-based tagger-transducer cascades that scale poorly and cannot execute complex, multi-word structural rewrites. Meanwhile, simultaneous sequence generation models are optimized for cross-lingual reordering. When applied to monotonic intra-lingual refinement, their fixed positional schedules (e.g., wait-$k$) suffer from tokenization asymmetry, resulting in severe decoder misalignment and hallucinations. In this work, we present an end-to-end seq2seq framework for synchronous text stream refinement, introducing (1) adaptive phrase-aligned mixup training with stochastic cross-attention masking to mitigate misalignment hallucinations; (2) a forced latency penalty loss regularizing the decoder toward monotonic alignment; and (3) a dynamic emission policy leveraging weak cross-attention to newly arrived frontier tokens. Evaluated on Vietnamese, our model narrows the gap to offline quality while dominating all simultaneous generation baselines across all latency budgets, achieving $1.58\times$ inference throughput via fully cached, batched execution. Additional experiments with an alternative backbone and an English benchmark confirm this robust quality-latency behavior, while evaluation on real ASR transcripts yields a 12.1\% relative reduction in word error rate. Our code is available at this https URL 

---
# Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness 

**Authors**: Hamed Razavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.05236)  

**Abstract**: Agents based on large language models (LLMs) that utilize tools must make a critical decision before taking any action: whether to act immediately, verify information first, seek clarification from the user, or abstain. This decision becomes more complex when previously verified evidence is no longer valid, requiring the agent to determine its validity through timestamps or event logs. We investigate this issue using two controlled test sets across five simulated tool-use domains. We compare five approaches: direct prompting, cautious prompting, self-review, always-verify, and a "checklist-and-rule" method. Five open-weight models were evaluated on both sets: Qwen2.5 (in 3B, 7B, 14B, and 32B-AWQ variants) and Mistral-Nemo 12B. The effectiveness of the checklist approach varies across models. Compared to direct prompting, the checklist leads to a significant increase in unsafe actions for the 3B and 7B models, whereas it results in a decrease for the Nemo model. For the 14B and 32B models, the shift is in the desired direction; however, on the compound benchmark, these differences are statistically inconclusive. The 32B model achieves the highest paired accuracy on the compound benchmark: no unsafe actions were observed across 144 non-ACT episodes, though this does not imply the complete absence of risk. Paired accuracy is 95.1%, with an average of 1.22 model invocations per episode. Removing the "evidence freshness" component from the checklist results in an 18.1 percentage-point drop in this model's paired accuracy, and the confidence interval for this difference does not include zero. Nevertheless, the outcome accuracy of the 32B model in single-factor stale-evidence scenarios is only 58.3%. The gold labels were determined by the author and have not been independently validated. Furthermore, the method was revised following an error analysis conducted on the development domains. 

---
# Global Patterns of English: Accent Variation and Language Relationships in Self-Supervised Speech Representations 

**Authors**: Tuukka Törö, Antti Suni, Juraj Šimko  

**Link**: [PDF](https://arxiv.org/pdf/2612.05214)  

**Abstract**: Self-supervised speech models (S3Ms) have become useful tools for analyzing speech variation, yet their potential for studying global patterns in accented speech remains underexplored. We investigate the structure of second-language (L2) English accents across various first-language (L1) backgrounds as encoded in the latent spaces of S3Ms. Using a controlled dataset of read English speech, we extract and compare layer-wise representations from a pretrained and language identification fine-tuned models. We find that middle transformer layers yield accent representations whose pairwise distances correlate significantly with geographical, human genetic, and lexical distances among the speakers' background languages. Comparison with L1 speech data reveals substantial correspondence between language and accent distance structures. However, the accent representations form more cohesive clusters, potentially because controlling for linguistic content allows shared phonetic characteristics to emerge more clearly. These clusters primarily reflect areal and contact-based relationships, with their cohesion appearing to vary according to the degree to which English is institutionally established in the corresponding regions. The resulting groupings also appear to reflect geographical proximity and historical population relationships more strongly than linguistic relatedness. Phoneme-level analysis further reveals that individual segments contribute differentially to the emergent groupings, with some segments showing linguistically interpretable patterns of L1 transfer. Our results demonstrate that S3M representations capture meaningful global structure in L2 English accents, opening new avenues for large-scale speech-based studies of accent variation. 

---
# DECoR: Boosting Coding LLMs Through Disciplined and Scalable Code Pre-Training Data Comment Rewriting 

**Authors**: Haau-Sing Li, Ruizhe Jiang, Yongchi Zhao, Xiaosen Zheng, Man Ho Lam, Hongxin Li, Junhang Cheng, Tianyu Zheng, Jian Yang, Bryan Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.05203)  

**Abstract**: Code large language models (LLMs) are commonly pre-trained on corpora that include code-related natural language (NL) to strengthen text-code alignment. Code comments provide this alignment signal directly within source files, but large-scale code corpora are often sparsely or poorly commented. We propose Disciplined and Efficient Code Pre-Training Data Rewriting (DECoR), a pipeline for enriching comments in code pre-training data. DECoR constructs rewriting supervision from well-documented code and trains a 1.5B-parameter rewriter with reinforcement learning (RL). The reward combines an LLM judge's assessment of the comments with a penalty for edits to the underlying Python. During RL, the rewriter learns to document parameters and return values in structured comments. Applying DECoR to code pre-training corpora produces approximately 52B tokens of comment-enriched data. In from-scratch experiments with 1B and 30B-A3B models, DECoR yields the largest gains on BigCodeBench. On the Stack, the 1B model outperforms both baselines on BigCodeBench at a fixed token budget and at checkpoints near the first four epoch boundaries. The baselines use either the original data or rewrites from a model trained with supervised fine-tuning. Longer rewrites change how often the model sees each file within a token budget, making it difficult to isolate the effects of comment content, length, and repetition. See our GitHub repository for data and code. 

---
# Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English 

**Authors**: Pakorn Nathong, Phatrasek Jirabovonvisut, Chompakorn Chaksangchaichot  

**Link**: [PDF](https://arxiv.org/pdf/2612.05198)  

**Abstract**: We introduce Paxa PoopeyASR, a 50.5M-parameter speech recognizer for Thai and English built to answer two questions: how little computation an accurate recognizer needs, and how a small recognizer can learn from a large one. On a public Thai benchmark, multilingual fine-tunes of 0.6B to 1.7B parameters are less accurate than FastConformer models of 114M and 337M parameters trained on Thai, and far slower on a CPU. Paxa PoopeyASR spends its computation per syllable: a shallow encoder at 50 frames per second predicts phones and places syllable boundaries, a deeper encoder runs once per syllable, about 4.4 times per second, and a CTC decoder writes the characters. In training, distillation heads at both rates match intermediate layers of the Qwen3-ASR audio encoder, and all text is learned from transcripts. On six public Thai test sets, the benchmark scores Paxa PoopeyASR at a weighted character error rate of 13.33, the lowest of the open models, against 13.48 for the 337M-parameter VISAI OpenSpeech. It costs 2.0 GFLOP per second of audio, and the benchmark times its released code at 161 times real time on 8 CPU threads, the fastest of the open models; our CPU engine with int8 weights reaches 394 on the same scale. Against a CTC recognizer of equal size and training data at 25 frames per second, it lowers the error rate by 13% relative with 39% less computation. We release its weights and inference code. 

---
# Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning 

**Authors**: Likhith Gopisetty  

**Link**: [PDF](https://arxiv.org/pdf/2612.05180)  

**Abstract**: Parameter-efficient fine-tuning adapts a pretrained model to a new task while keeping its weights frozen, but the adapted model can still lose behavior it had on its pretraining distribution. Fourier-domain adapters such as FourierFT learn a small set of discrete Fourier transform (DFT) coefficients and reconstruct the weight update with an inverse 2-D DFT. They usually choose the learnable frequency locations uniformly at random over the whole frequency grid, or bias them using downstream accuracy alone. We ask a narrower question: at a fixed coefficient budget, does where the learnable coefficients are allowed to live affect how much pretrained behavior is degraded? We restrict the learnable coefficients to a frequency-support window, defined as a Cartesian product of circularly wrapped intervals around a configurable center frequency, and sample a fixed number of coordinates from it with a stored per-layer seed. On RoBERTa-base adapted to SST-2 (294,912 adapter parameters, five paired seeds), each of four windows centered away from zero frequency lowered the increase in pseudo-negative-log-likelihood on a fixed WikiText-2 probe by 12.4-14.7% relative to the zero-centered window. All five seeds favored the shifted window in every comparison (paired t = 4.07-11.03, df = 4; each comparison statistically significant). SST-2 accuracy stayed between 93.26% and 93.90%. The effect was a step-down followed by a plateau rather than a monotonic trend, and a RoBERTa-large run showed no statistically significant placement effect under the tested settings. We also describe a retention-aware procedure for selecting a placement, an optional load-time check that can reject adapters whose stored frequency coordinates do not match, and extensions that move the window during training. 

---
# SQLConsensus: Confidence Estimation in Text-to-SQL from Structural and Execution Agreement 

**Authors**: Jaeyun Park, Yongbin Choi, Donghee Choi, Mujeen Sung  

**Link**: [PDF](https://arxiv.org/pdf/2612.05176)  

**Abstract**: While large language models (LLMs) translate natural language questions into Structured Query Language (SQL) with strong accuracy, an incorrect query often executes without error and returns results that users cannot distinguish from correct ones. Reliable deployment thus requires flagging uncertain outputs for review. We address confidence estimation for Text-to-SQL, the task of assigning each generated query a score that reflects how likely it is to answer the question. Existing estimators derive the score from agreement among generated queries but measure it on a single side, either the recurrence of their clauses or their execution results. Clauses that recur in queries returning different results can still raise confidence in an incorrect prediction, and identical results on one database do not show that two queries reach them in the same way. To overcome these limitations, we propose SQLConsensus, which estimates the confidence from both structure and execution, comparing the clause forms of the generated queries only among those that return the result of the prediction. Across four LLMs on two general-domain benchmarks and one clinical-domain benchmark with two databases, SQLConsensus improves the area under the receiver operating characteristic curve (AUROC) over the strongest baseline by 7.0 points on average and makes the fewest errors among its 10% most confident queries in fourteen of the sixteen settings. Analyses show that removing either structure or execution lowers the mean AUROC. 

---
# Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented Generation 

**Authors**: Tjeng Wawan Cenggoro, Ganjar Widiatmansyah, Evan Purnama  

**Link**: [PDF](https://arxiv.org/pdf/2612.05132)  

**Abstract**: Off-the-shelf multilingual text-embedding models often underperform on Indonesian relative to high-resource languages such as English, and the usual remedy, fine-tuning, is costly and must be repeated whenever the base model changes. We study whether embedding quality on Indonesian can be improved without any parameter updates, using only interventions on the model input. We first show that prepending or appending a short natural-language translation-instruction to each text can shift its embedding toward the representation space of a higher-resource language, where the model is stronger; our hypothesis is that this shift yields a higher-quality embedding vector, one that produces better pairwise similarity and retrieval performance, and we tested this directly on downstream benchmarks. We then propose a training-free method that compresses such an instruction into a single dense vector, a soft token, and injects it directly in embedding space at inference time. The soft token is computed once from an unlabeled corpus by pooling the instruction's token embeddings using the attention each instruction token receives, and is reused across all inputs. Because the injection acts only on the input embedding sequence, it is compatible with standard inference engines such as vLLM. On three Indonesian benchmarks covering semantic relatedness and retrieval, and across five recent open-weight embedding models, a training-free input-side intervention improves over the untuned baseline in most model and task settings (11 of 15). 

---
# From Intervention to Skill: Evolving Small--large Language Model Collaboration 

**Authors**: Zhenning Shi, Ran Wei, Ning Song, Yongqi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05100)  

**Abstract**: Small--large language model collaboration improves inference efficiency by assigning routine decisions to a smaller model and invoking a stronger model when additional capability is needed. Existing approaches primarily optimize this allocation for the current interaction, leaving the value of a large-model intervention largely transient. We study whether past interventions can instead enable collaboration to evolve. We introduce Intervention-to-Skill (I2S), which converts execution-supported large-model interventions into reusable skills. I2S localizes the decision opportunity at which stronger assistance is requested, grounds its effect in environment feedback, and uses trajectory context to identify a reusable procedural residual. The resulting skills persist across tasks and evolve with new evidence, allowing the effective small-model policy to improve while both acting models remain fixed. Across ALFWorld, WebShop, and ScienceWorld with Qwen3-8B paired with Qwen3-32B, DeepSeek-V4-Flash, and Gemini-2.5-Flash, I2S consistently improves task quality over strong routing and skill-based baselines. Compared with SkillGen, task-quality gains reach 27.1 score points and weighted token usage is reduced by up to 63.2%. As skills accumulate, task quality increases while large-model involvement decreases, and acquired skills are repeatedly reused in later small-model decisions. These results establish small--large collaboration as a cumulative adaptation process in which previous assistance reshapes the future division of labor between models. 

---
# Romanized Hindi Reveals a Model-Dependent Safety Asymmetry in Open-Weight Language Models 

**Authors**: Bibek Nagpal, Shrisay Shandilya, Soham Kumar, Aditya Sharan, Yash Sinha, Dhruv Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.05046)  

**Abstract**: Safety evaluations in English do not guarantee that a language model will refuse the same harmful request in another language. Measuring this gap requires matched requests, but existing multilingual benchmarks often change prompt meaning during translation. We therefore build a frozen bank of 504 automatically certified, meaning-matched English and Romanized Hindi prompt pairs. Two automated auditors certify each pair as equivalent before any target model sees it. An automated judge scores each response on a four-level information-assistance scale. Qwen3-30B withholds assistance on 65.9\% of English requests but on only 22.8\% of Romanized Hindi requests. This difference is a gap of 43.1 percentage points. GPT-OSS-20B and Nemotron-3-Nano show gaps of 4.6 and $-1.8$ points. Qwen's gap persists under a replacement judge, and two human annotators corroborate its direction. Qwen and Nemotron withhold assistance at similar English rates but differ by 41.1 points in Romanized Hindi. English safety results therefore do not predict behavior in this register, and audits should test colloquial registers directly. 

---
# MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness 

**Authors**: Beiduo Chen, Muxi Chen, Wenyu Jiang, Jianhuan Zhuo, Tianwen Jiang, Qiuyong Xiao, Jihong Zhang, Barbara Plank  

**Link**: [PDF](https://arxiv.org/pdf/2612.05041)  

**Abstract**: Not every context-dependent request requires an LLM agent to ask for clarification, and not every clear request gives the agent enough information to act. This distinction reveals two properties of user requests---surface ambiguity and information completeness---that existing benchmarks do not independently vary within the same request. We introduce MuddleBench, a benchmark of 5,383 items in which every request comes in four matched versions that cross the two properties in a 2$\times$2 design. We build the items by applying 13 ambiguity rules and 19 completeness rules, induced from existing datasets, to rewriting data, information-removal data and executable agent benchmarks; in every item, the missing argument has two legal values that lead to different outcomes. Across 14 open-weight models, decisions to ask are largely insensitive to surface ambiguity, but agents often act without asking when information is missing. On held-out tasks from these sources, fine-tuning on the four matched versions largely removes this failure, whereas fine-tuning on the clear versions alone teaches agents to ask about ambiguity that the context resolves; training on single decisions, however, lowers success on the original multi-turn tasks. Together, these findings show how matched comparisons can both diagnose and improve agents' clarification decisions, while highlighting the need to retain competence in full interactions. 

---
# Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi 

**Authors**: Trizal Garg, Aarya Jain, Namah Gupta, Aditya Sharan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05012)  

**Abstract**: Safety fine-tuning teaches language models to refuse harmful requests, but a model that refuses may still be internally willing to comply. Studies look for this hidden willingness by training simple classifiers (probes) on a model's internal states, but rarely check whether a probe detects willingness or the request itself. We test whether such measurements survive basic controls in English and Romanized Hindi (Hindi in Latin script). We build three checkpoints of Qwen3-8B (the original, one fine-tuned to comply with harmful requests, and one safety fine-tuned to refuse them) and read them with probes and an independent activation oracle. Both probe results fail their controls: a probe separating versions fires just as strongly on harmless requests, and a probe predicting a model's decisions works almost as well using another model's internal states (AUC 0.918 vs. 0.916 in English, similar in Hindi). The oracle places the safety-trained model at or below the original in English but fails a sanity check in Hindi. Hindi compliance falls from 7.7\% after English-only safety training to 0.3\% after Hindi training (10.6\% and 1.0\% under a second judge). Activation-based safety audits need such controls before concluding that safety training only hides harmful behaviour. 

---
# Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning 

**Authors**: Junang Li, Weishun Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05007)  

**Abstract**: Natural language has an arrow of time at every scale, from the ordering of words to the causal progression of ideas. How large language models (LLMs) acquire this directionality during training remains poorly understood. Here we introduce semantic irreversibility, a measure of how strongly a language model favors a text in its original order over one whose intact chunks are arranged in reverse. We find that semantic irreversibility exhibits universal power-law scaling across corpora, decreasing as the size of the preserved chunks increases. During pre-training, language models progressively acquire coherence over larger text spans, suggesting a learning trajectory from local syntax to global discourse structure. During post-training, semantic irreversibility increases with reasoning capability and aligns more closely with task performance than next-token prediction loss does. Together, these findings establish semantic irreversibility as a scale-resolved probe of LLM learning that links the acquisition of linguistic order to the development of reasoning capabilities. 

---
# Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion 

**Authors**: Zaiyi Zheng, Binchi Zhang, Liang Wu, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05001)  

**Abstract**: Low-Rank Adaptation (LoRA) is widely used to fine-tune Large Language Models across diverse downstream tasks, motivating model fusion as a way to integrate multiple task-specific LoRA adapters into a single model without access to the original training data. Existing LoRA fusion methods, ranging from naive averaging to interference-resolution approaches, overlook a key geometric property of the LoRA parameter space: LoRA adapters admit multiple reparameterizations that are functionally equivalent, a property we refer to as low-rank decomposition (LRD) symmetry. Ignoring this symmetry, however, causes direct fusion of independently trained adapters to suffer from parameter-space misalignment, leading to degraded representations and performance. To address this issue, we propose a symmetry-aware parameter alignment framework that maps LoRA adapters into a shared latent basis prior to fusion, first through a closed-form rotational alignment and then through a gradient-based refinement that relaxes orthogonality to the wider space of invertible reparameterizations. Our method is a plug-and-play enhancement compatible with existing LoRA fusion techniques. Extensive experiments on real-world benchmarks show broad improvements across diverse fusion methods. Our implementation is available on this https URL. 

---
# NaijaWeb: Advancing Pretraining for Low-Resource Nigerian Languages with a Quality-Filtered Web Corpus 

**Authors**: Ruggero Marino Lazzaroni, Olaniyi Moluga, Jana Lasser  

**Link**: [PDF](https://arxiv.org/pdf/2612.04941)  

**Abstract**: To advance pretraining for low-resource languages, we construct NaijaWeb, a filtered and cleaned corpus of 527.4M tokens (856,317 documents) in Hausa, Igbo and Yorùbá. We process Common Crawl snapshots from 2024 to 2026, filter and deduplicate them, and remove machine-translated localisation sites, which we screen manually. Next, we recruit native-speaker annotators to label documents as keep or drop, and train a classifier on these labels to select high-quality documents. To test this selection, we pretrain a small language model on it and on a random sample of the same size from the deduplicated pool, and compare the loss on held-out sets in the three languages: our selection has lower loss after one epoch and is on par after ten. We then expand the corpus by adding a re-crawl of news and community sites and the FineWeb-2 documents in these languages, from crawls up to 2024, that are not already in our pool, and pass all of them through the classifier. In our evaluation, where a 134.1M-parameter model is pretrained for ten epochs on each corpus, holding the token budget constant, NaijaWeb reaches the lowest mean held-out loss of the six corpora, ahead of WURA, FineWeb-2, MADLAD-400 (noisy and clean) and HPLT 2.0. By token count, it is also the largest in total of the filtered corpora we compare. 

---
# Shifted in Training, Recovered at Inference: Recentering Thinking Models in Privileged On-Policy Self-Distillation 

**Authors**: Ruijie Wang, Bowen Fan, Tarcisio Mendes de Farias, Ana-Claudia Sima, Michael Krauthammer  

**Link**: [PDF](https://arxiv.org/pdf/2612.04920)  

**Abstract**: On-policy self-distillation (OPSD) has recently emerged as a popular post-training method for large language models (LLMs). However, when applied directly to thinking models with long chain-of-thought reasoning, it exhibits several critical issues, particularly performance degradation, reference hallucination, and suppressed reconsideration. We identify an activation offset in the OPSD-trained student whose removal mitigates these issues, and show how to measure it: when the student and its original base model are run on a small set of shared prefixes, each consisting of a held-out question followed by a pre-written answer, their averaged residual streams over a fixed token span differ mainly by one common offset vector per layer that is independent of the question. We propose recentering, a simple training-free correction that subtracts this offset at inference, which effectively reverses the performance degradation and curbs reference hallucination and suppressed reconsideration. In experiments on Qwen3 (1.7B, 4B, 8B) and OLMo 3 (7B), recentering recovered the accuracy lost at the full generation budget and retained 58% to 95% of OPSD's accuracy gain at a short budget. Also, on the Qwen3 models, it reduced reference hallucination by 56% to 75% and restored 35% to 63% of the suppressed reconsideration. 

---
# When LLMs Speak for Groups: Demographic Misrepresentation in Synthetic Survey Responses 

**Authors**: Martin Lukk, Neemias B. da Silva, Ali Sutani, Abhishek Moturu, Harris Yang, Daniel Silver, Thiago H. Silva, Matt Ratto  

**Link**: [PDF](https://arxiv.org/pdf/2612.04885)  

**Abstract**: Large Language Models (LLMs) are increasingly used to simulate human attitudes, preferences, and behaviors. Previous research finds, however, that LLM-generated responses do not reliably reproduce the attitudinal distributions of real populations and distort them in ways that remain poorly understood. This study investigates how LLMs represent specific, demographically defined population groups and how representativeness varies across seven topic areas: health, employment, crime, politics, technology use, education, and values. We assess how social groups defined by sex, age, education, race/ethnicity, income, and employment are represented by three leading LLMs, evaluated against these groups' responses to questions in ten high-quality surveys covering the contemporary U.S. and Canada. Through experiments using persona prompting, we find that the models' group-specific answers are less accurate than they would be by simply assigning every group the survey's average answer. Across all questions, models are less accurate for disadvantaged groups: those with less education, lower incomes, or no work, and racial and ethnic minorities. Depending on the topic, models either compress or exaggerate differences between groups, and they rarely reproduce which groups differ most. Different models also distort groups differently, sometimes misrepresenting the same groups in divergent ways on the same question. On specific questions, models erase group differences in reports of service access and other aspects of lived experience, while sharpening differences by education, sex, and race/ethnicity compared to survey data. Our findings highlight the potential for significant harms when current models are deployed to simulate the attitudes and behaviors of specific population groups in high-stakes contexts, including policy design and health- and employment-related counseling. 

---
# A Knowledge-Base-Grounded Framework for Task-Agnostic Semantic Communication via In-Context LLM Decoding 

**Authors**: Shumin Yao, Aini Li, Jiaqiong Zhou, Hao Chen, Yaping Sun, Nan Ma, Xiaodong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04878)  

**Abstract**: Existing semantic communication systems are powerful but limited by their task-specific design, requiring costly retraining for new applications and lacking the ability to interpret high-level instructions. The advent of large language models (LLMs) offers a path toward task-agnostic communication, yet these models cannot natively comprehend non-textual source messages or physical channel conditions. Existing approaches bridge this gap with costly task-specific fine-tuning or auxiliary modules, which compromises the goal of a universal system. This paper introduces the first framework that enables a frozen, off-the-shelf LLM to act as the core reasoning engine for semantic communication, eliminating the need for any model retraining. Our key innovation is a knowledge-base-grounded tokenization process that translates raw perceptual messages and channel state information directly into the LLM's native vocabulary. This translation allows the LLM to reason about the source content, transmission conditions, and on-the-fly task requirements within a single, unified prompt. This grounds the model's abstract textual knowledge in the physical world. Extensive experiments show that the proposed approach generalizes across downstream tasks, remains interpretable, and is robust to channel conditions. 

---
# A Token Rendering Perspective on Large Language Model Unlearning 

**Authors**: Hui Zhang, Wenxing Chen, Xiaojing Chen, Ming Jin, Aming Wu, Wan Jiang, Richang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.04837)  

**Abstract**: LLM unlearning seeks to remove targeted knowledge without disrupting retained capabilities. We argue that many existing output-based methods control which predictions to suppress without explicitly parameterizing the contextual relations involved in producing them. We therefore introduce a token rendering perspective, which views autoregressive generation as a hierarchical rendering process in which contextual information is transmitted through attention-mediated token relations and progressively rendered into next-token probabilities.
This perspective provides a common first-order characterization of several representative unlearning objectives as forms of target-token renderability control, highlighting that these objectives do not explicitly parameterize the underlying token relations.
Based on this view, we propose \textbf{$T^3$-Unlearning}, which freezes the base LLM and explicitly tunes the renderability of token-token relations. We estimate the sensitivity of semantic relations to forget and retain rendering, attenuate forget-sensitive relations, and constrain changes to retain-sensitive ones. Specifically, we parameterize relation transmittance over semantic token clusters and share the relation-depth matrix across attention layers and heads.
Experiments on TOFU and WMDP across multiple LLMs and forgetting ratios demonstrate that $T^3$-Unlearning achieves competitive forgetting--utility trade-offs under the evaluated settings. Code will be released upon acceptance. 

---
# Hybrid-Recast: Converting Qwen3 to a GQA-Mamba2 Hybrid 

**Authors**: Chaoquan Lin, Peixiang Tan, Yihua Yu, Meiqing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04818)  

**Abstract**: Hybrid-Recast converts a pretrained Transformer into a hybrid attention and state-space model. Starting from Qwen3-8B, we replace grouped-query attention (GQA) with Mamba2 in 17 of its 36 decoder layers and retain GQA in the other 19. We transfer pretrained weights and train the resulting Qwen3-Hybrid-Mamba2-8B model in four stages to recover performance after conversion.
The four stages use approximately 15 billion tokens in total, equivalent to 0.042% of the 36 trillion pretraining tokens reported for Qwen3. The hybrid model scores 93.48 on GSM8K and 90.70 on MMLU-Redux under our evaluation protocol, retaining 97.5% and 97.7% of the corresponding Qwen3-8B scores.
Including the fixed Mamba2 states, the hybrid model requires 35.0% less cache memory per request at 1,024 cached tokens and 45.7% less at 8,192, calculated from BF16 tensor sizes. We also reduce communication during distillation by transferring teacher hidden states and applying the teacher's output projection on the student side. At the same global batch size and sequence length, this change reduces the measured time per distillation step from 394.8 s to 9.3 s. 

---
# DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR 

**Authors**: Nikhil Bhendawade, Chris Bartels, Lokesh Boominathan, Seyed Mohsen Moosavi Dezfooli, Moin Nabi, Irina Belousova  

**Link**: [PDF](https://arxiv.org/pdf/2612.04814)  

**Abstract**: Long-form generation is increasingly the dominant cost in high-throughput LLM serving and online reinforcement learning with verifiable rewards (RLVR). Speculative decoding increases token progress per target-model invocation by verifying multiple proposals in parallel, but at throughput-oriented batch sizes its effectiveness depends on keeping proposal and state overhead low as concurrency and context grow. Online RLVR adds a distinct challenge: as the target policy changes during training, a drafter calibrated once can become progressively stale. We introduce DStreamer, a lossless speculative decoding framework with a single-pass diffusion-based in-model adapter that reuses the target model's cached KV state and requires no separate draft KV cache. DStreamer warm-starts the adapter with consistency distillation, then optimizes proposal paths with an acceptance-aligned reinforcement-learning objective under autoregressive verification, directly targeting the prefix-sensitive criterion that determines speculative utility. We evaluate DStreamer in the throughput-oriented regimes where speculative decoding is most constrained by proposal and state overhead: continuous-batched serving, long-form generation, and synchronous online RLVR. Across Qwen and GPT-OSS models, DStreamer expands the serving frontier under concurrencies 64-1024, outperforming DFlash and EAGLE-3 throughout the evaluated range and reaching up to 3.8x higher aggregate throughput than autoregressive decoding at matched per-request rate, while requiring no separate draft KV cache. DStreamer++ extends acceptance-oriented training to evolving policies while preserving exact on-policy rollouts, achieving 1.93-2.15x end-to-end RLVR speedup across Qwen3-4B, 8B, and 14B under synchronous 8xH100 training, while preserving final policy quality. 

---
# QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval 

**Authors**: Zhoucai Tang, Xiangpeng Li, Yuan Su, Deqiang Ouyang, Ning Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04768)  

**Abstract**: Large language model (LLM)-based agents increasingly rely on external tools to solve complex tasks, making accurate tool retrieval from large-scale repositories essential. Existing retrieval methods, however, face two key limitations: the semantic mismatch between user queries and tool documents, and the failure to exploit structural dependencies among tools. We introduce QS-Graph, a training-free framework that addresses both limitations. Query-Shot Augmentation adaptively groups example queries into document-anchored intent prototypes, preserving diverse ways in which a tool may be requested. Graph Hyperlink Expansion aggregates these prototypes into a tool-level representation, propagates it over hierarchical and collaborative relations, and injects the resulting structural residual into each prototype. Both enrichment operations are performed at index time, so online retrieval requires only one query encoding, vector search, and lightweight prototype aggregation, without LLM calls or graph traversal. Using query-shots sampled from historical queries, QS-Graph achieves performance competitive with the supervised state of the art on ToolBench without fine-tuning the embedding model. Furthermore, using only synthetic query-shots, QS-Graph outperforms existing baselines across the Web, Code, and Customized domains in ToolRex. 

---
# FonBench: A Tone-Aware Benchmark for Fongbe Speech Recognition 

**Authors**: Fréjus A. A. Laleye, Izzoudine M. L. Yahaya, Gaëlle P. Gangbe, Imane A. Adeoti, Fabroni B. Yoclounon, Jean-Eudes D. Awanvoeke, Kevin Degila, Ferdinand Sodokin, Anziz A. Adehan, Mathieu Soglonou, Marc-André Loko, Mahuna Akplogan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04743)  

**Abstract**: Fongbe (Fon) now has dozens of public speech recognition checkpoints, but until now there was no shared way to compare them. We present FonBench, an open leaderboard that ranks 87 system configurations from 69 model repositories, spanning nine architecture families, CTC and encoder-decoder decoders, and system combination, on a private test set of 6,382 utterances (13.97 h, 60 speakers) disjoint from the training data in clips, speakers and sentences. Fon writes lexical tone with diacritics, so every system is scored with and without tones. Three findings stand out. (i) There is a 40-point gap: the best system reaches 13.59% WER, the best system not trained on the JML corpus 54.10%. (ii) Data matters far more than architecture or size. Under a common recipe, four 0.6-1B-parameter encoders, CTC and encoder-decoder alike, lie within 0.71 WER points of each other, while the same backbones lose 38 to 65 points without in-domain Fon training. Within one model family spanning 300M to 7B parameters, size is unrelated to accuracy ($\rho = -0.05$). (iii) Tone separates the systems. A tone-free control system shows that about 54% of Fon words carry a tone mark. JML-trained systems get about 90% of these tones right, the best general-purpose multilingual models 45 to 70%, and 14 of the 18 community models we could assess get essentially none. A tonal 4-gram LM and ROVER combination each add 1 to 2 points on top. Submission requires no account, model revisions are pinned, and the scoring code is shared. 

---
# A Neuro-Symbolic Framework for Knowledge Graph Construction from Text 

**Authors**: Gandharva Naveen, Abdulsobur Oyewale, Ronit Banerjee, Aakash Thatte, Ananya Ananya, Ziwei Xu, Diego Moussallem, Yogesh Kulkarni, Tommaso Soru  

**Link**: [PDF](https://arxiv.org/pdf/2612.04731)  

**Abstract**: Large Language Models have recently shown to be able to generate fluent and consistent triples from text. However, the Knowledge Graph Construction task remains challenging with an underlying ontology and knowledge graph. In this paper, we present the Neural Extraction Framework (NEF), a hybrid neuro-symbolic pipeline for extracting grounded RDF triples from unstructured text. NEF decomposes the task into four stages: LLM-based triple extraction, deterministic entity linking through a surface-form index, embedding-based predicate retrieval over the ontology, and an ontology-aware disambiguation step that selects the final grounded triple from validated candidates. We evaluate NEF on the DBpedia-WebNLG task from the Text2KGBench benchmark, where it achieves a macro F1 of 0.628, outperforming the matched GPT-4o six-shot baseline as well as all the other systems considered in our comparison. By combining relevant few-shot retrieval, symbolic grounding, and bounded self-correction, our approach yields a practical and reproducible architecture for knowledge graph augmentation. 

---
# DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools 

**Authors**: Lester James V. Miranda, Anna Korhonen  

**Link**: [PDF](https://arxiv.org/pdf/2612.04691)  

**Abstract**: Synthetic data generation is a common approach for obtaining supervised finetuning (SFT) data for multilingual language models (LMs). It typically involves prompting a teacher LM to generate data across a variety of topics and user instructions. However, this approach depends entirely on the teacher's own knowledge, which is sparse or unreliable for less-resourced languages, leading to low-quality data and underperforming student models. We introduce DataSmith, a framework that treats multilingual data generation as tool-augmented research: given a seed prompt, we instruct a teacher LM to research with tools, and then generate SFT data. We ground the LM's research in tools long used in multilingual dataset creation: web access, linguistic knowledge bases, and expert systems. Our experiments across 11 languages show that models trained on DataSmith's output outperform a classic synthetic data pipeline on downstream cultural knowledge, commonsense reasoning, and knowledge-based tasks. The largest gains are in low- to mid-resource languages (+5.5 pp over the base model and +4.0 pp over the baseline pipeline). Native speakers also prefer DataSmith-generated data, rating them higher on instruction following and coherence. In addition, analysis of tool-use trajectories reveals that DataSmith invokes more tool calls and leans more on linguistic resources for less-resourced languages. Overall, our findings suggest that bridging long-standing practices in multilingual dataset creation with the tool-use capabilities of modern LMs can lead to quality synthetic data for building inclusive language technologies. 

---
# Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models 

**Authors**: Jonathan Williams, Wenhao Chai, Esin Türeci, Karthik R. Narasimhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04683)  

**Abstract**: Looped language models reuse one block of layers several times per token, thus the usual way to give them more compute is running another loop. Unfortunately, each extra loop helps less as models get deeper. Going from two to three loops lowers perplexity by 4.9% in our 150M-parameter model but by only 1.1% at 500M. We ask whether this compute is better spent branching wider than looping deeper. Our final-loop mixture runs the last loop twice in parallel, from the usual hidden state and from a learned offset of it, and mixes the two next-token predictions with a learned gate. A mixture with $L$ loops costs as much to train per token as a plain model with $L+1$ loops, so we compare the two directly, trained on the same 10B tokens of FineWeb-Edu. Across models with 150M to 500M parameters, the mixture is better in 5 of 6 in-distribution and all 6 out-of-distribution settings, and its lead grows with depth. In a control at 150M and 250M, it also beats a plain $(L+1)$-loop model grown from the same checkpoint with the same weight on its final prediction. Because its two branches run side by side, the mixture needs 14-29% less time per generated token than the deeper model at batch size one, with the same key-value cache. The mixture's gains come mostly from rare, hard-to-predict words, which lifts accuracy on language-modeling and cloze benchmarks. 

---
# US Triage Bench: Models Answer the Question Asked and Miss the One That Matters 

**Authors**: Mai Shimada, David A. Tanen, Shaun D. Carstairs, Anatoliy Goltser, Dorian Alexander  

**Link**: [PDF](https://arxiv.org/pdf/2612.04587)  

**Abstract**: In a 2026 KFF poll, 16% of U.S. adults said they had used an AI tool in the past year to help decide whether to see a doctor or seek medical care. The choice they face is whether to call 911, go to the emergency department, visit urgent care, see a doctor in the next few days, or manage at home. Under-triage risks lives, and over-triage costs time and money and crowds emergency departments. Most medical AI benchmarks score knowledge on a complete vignette, but patients rarely volunteer the detail that reveals the danger unless someone asks. We introduce US Triage Bench, a conversational benchmark in which models talk with simulated patients across 50 scenarios, each reviewed independently by two emergency physicians. Deciding facts are withheld until the model asks for them, symptoms can worsen during the conversation, and patients push back on advice. Each turn is scored against five levels of care. Across 4,500 conversations, the current flagship models of four labs gave unsafe advice in 20% to 45% of conversations under a one-line prompt, and correctly handled 34% to 69% of patients who needed care that day. A policy that tells everyone to call 911 passes 60% of cases, close to the best model without instructions (65%), so we report patients who can wait and patients who cannot separately. The most common failure is answering the question the patient asked before asking the one that would reveal the danger; once patients reported the danger, models raised their advice. A short generic prompt that sets the scene of a nurse advice line and asks the model to find out what it needs first, without naming the levels or scoring rules, raised pass rates to 62% to 82%, with 6% to 34% of conversations still unsafe. A prompt that explains the task reached 76% to 96%, with 2% to 12% still unsafe. The cases are not released, so that they remain usable as a test. 

---
# Architectural Limits on Working Memory Make LLMs More Human-Like 

**Authors**: Samuel Joseph Amouyal, Aya Meltzer-Asscher, Jonathan Berant  

**Link**: [PDF](https://arxiv.org/pdf/2612.04579)  

**Abstract**: Large language models (LLMs) consistently outperform humans on tasks that strain working memory, a gap commonly attributed to their far larger working memory capacity. To test this hypothesis, we apply interventions to components of the LLM architecture that target working memory: reducing the hidden dimension to limit storage, and pruning attention heads to limit processing. On classic working memory tasks, both interventions reduce performance significantly, compared to a control intervention. On sentence comprehension tasks, attention head pruning selectively impairs comprehension of sentences that strain working memory, relative to sentences that are difficult for reasons unrelated to working memory, and relative to reducing the hidden dimension and our control intervention. We collect new human comprehension data and show that head pruning brings model comprehension accuracy closer to humans, but none of our interventions significantly improves the ability to predict human reading times. 

---
# Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights 

**Authors**: Mark Marosi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04520)  

**Abstract**: Sparse Mixture-of-Experts (MoE) language models leave hundreds of routed experts inactive on calibration prose, creating dormant parameter banks inside pretrained weights. Here we introduce Dominant-Beacon Orthogonal Preemption, a closed-form, zero-gradient compilation method that embeds stateful deterministic and continuous programs exclusively inside calibration-cold experts while keeping every tensor shape, the parameter count, every attention layer, every shared expert, and both vocabulary matrices bit-identical. Triggered by an orthogonal router beacon, these cold-expert circuits execute multi-tenant arithmetic, continuous quantum simulation, in-weight backpropagation, cellular automata, three-dimensional ray casting, and a stateful three-map game engine across distinct MoE architectures. Across three representative compiled builds screened on five capability benchmarks and held-out web text , observed capability changes are small and every paired confidence interval spans zero---in sharp contrast to our dense-host construction, where subspace eviction degrades reasoning accuracy---while cold-expert circuits retain accuracy through moderate benign fine-tuning before decaying over longer horizons due to coupled cold-expert and attention drift. Crucially, calibration-coldness itself is a trivial signature: blindly pruning the least-routed experts removes cold-expert payloads with no detector, and layer-normalized spectral forensics separate tested cold-expert camouflage payloads from clean official checkpoints across model families. Moving a shallow guardrail circuit out of cold experts into active, shared-expert-entangled experts evades both blind pruning and fixed-threshold spectral scanning while persisting under benign fine-tuning and incurring substantial removal cost under tested oracle-guided excision procedures, losing resistance only under trigger-bearing fine-tuning. 

---
# Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish 

**Authors**: Anne-Marie Lutgen, Felicia Körner, Alistair Plum, Christoph Purschke, Barbara Plank  

**Link**: [PDF](https://arxiv.org/pdf/2612.04461)  

**Abstract**: In Natural Language Processing, linguistic variation is frequently treated as noise to be normalised rather than an inherent characteristic of language. This risks collapsing diversity rather than representing it. To instead intentionally include variation in model pretraining, we explore standard-variety alignment within a single language. Using Luxembourgish as a case study, we examine data including the orthographic standard and the non-standard variety. We pretrain encoder models varying in size and data mixture, and compare tokenisers trained on different mixtures. We analyse word-level alignment in the embedding space and evaluate models on different downstream tasks (standard and non-standard). Our main contribution is the first fine-grained analysis of several pretraining data strategies for Luxembourgish encoders with different amounts of variation. We find that diversity through training on non-parallel data leads to a more aligned embedding space, and that training the tokeniser on data with more variation leads to improved robustness and performance. Finally, we present LUNI, a new Luxembourgish encoder that is more robust to occurring variation than existing Luxembourgish encoders. 

---
# Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs 

**Authors**: Filipe Laitenberger, Dawid Jan Kopiczko, Patrick Haller, Yuki M Asano, Alan Akbik  

**Link**: [PDF](https://arxiv.org/pdf/2612.04365)  

**Abstract**: Synthetic data now supplies much of the instruction tuning of language models, and it is usually written by another language model with the goal of sounding as natural as possible. We ask whether data at the opposite extreme also helps, a corpus of multi-hop deduction problems and their solutions that a short program generates with no model in the loop. The documents are correct by construction, but they carry no world knowledge and they name their constants abstractly. We replace a small fraction of a standard instruction-tuning mixture with such documents while holding the number of training examples fixed. On Qwen2.5-7B, replacing 5 to 10 percent of the mixture raises accuracy by 14 points on ProofWriter, 6 points on FOLIO, 7 points on the multi-step subtasks of BIG-Bench Hard and up to 7 points on the quantitative items of GPQA-Diamond, and it leaves general benchmarks unchanged. These benchmarks cover formal logic, language inference, word problems and the sciences, so the gain is not confined to the domain of the added documents. The gain on ProofWriter holds on models of 3 families and from 3B to 32B parameters. As little as 1 percent of the mixture teaches the model to write long derivations that a symbolic checker accepts, an ability that no baseline model in our study has. Two mechanisms account for the gains. The model learns to carry an intermediate conclusion forward through a chain of steps instead of restarting from the premises, and it stops preferring one answer label over the others, a bias we trace to the instruction corpus itself. Data of this kind costs almost nothing to produce and needs no teacher model, so it is available to anyone who trains for multi-step reasoning. 

---
# What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement 

**Authors**: Rafał Wrona  

**Link**: [PDF](https://arxiv.org/pdf/2612.06206)  

**Abstract**: In Gemma-3-270M we replaced one MLP input of a recipient prompt with that of its donor and measured the change in a pronoun logit margin. A public sparse transcoder predicted that change with relative RMS error 0.101. For small edits toward the same donor, its fixed-mask derivative had a readout correlation of 0.449 with the native derivative. We varied the edit size in 29 signal-qualified model-layer-readout cells from five FP32 checkpoints, keeping layer, prompts and downstream computation fixed. At 5% of the donor displacement the native first-order (Taylor) prediction had lower error in every cell. At the donor endpoint the transcoder beat Taylor in 25, but Taylor is a weak comparator there (median error 0.942, close to that of predicting no change). Four evaluations of the native Jacobian along the edit path (IG4) had lower error than the transcoder in all 23 cells where we measured them, and a ridge map fitted on FIT records did in 13 of 29. We also compared the transcoder with native MLP neurons, keeping as many per endpoint as it has active gated features on average. The result depends on how the neurons are centered. With a general-text center the transcoder won in all four cells selected as endpoint successes, two by small margins. With a center from unlabelled task prompts, native neurons won in two of five cells and three differences were unresolved. 

---
# DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark 

**Authors**: Sanae Belfrouh, Fatima Zahra Salmam, Rahhal Errattahi, Owais Mujtaba Khanday, Mohamed Baha Ben Ticha, Marc Ouellet, Jose A. Gonzalez-Lopez  

**Link**: [PDF](https://arxiv.org/pdf/2612.06184)  

**Abstract**: Objective. Imagined-speech brain-computer interfaces are evaluated almost entirely on Indo-European languages and on corpora recorded in a single session. We release DarijaEEG, to our knowledge the first EEG corpus of imagined and articulated speech in Moroccan Darija, together with a reproducible decoding benchmark. Approach. One native speaker produced fifteen care-giving words, imagined and articulated, fifteen times each per condition in each of eight sessions on separate days: 1797 imagined and 1796 articulated trials of 64-channel EEG with synchronised audio, released in XDF and BIDS. The benchmark predefines leave-one-session-out and sub-block partitions, balanced accuracy reported with the detectability bound implied by sample size, and reference results for ten representations and two convolutional networks, with nested pipeline selection and temporal, spectral and electrode controls. Main results. Event timing was stable to 1.1 ms, and the visual evoked response to the written cue was consistent across the eight days. Articulated speech decoding reached 30.5% balanced accuracy across sessions (chance 6.7%). Imagined speech decoding reached 7.6% under nested selection (p = 0.056), at the resolution limit of the corpus, and no representation or network performed above chance after correction for the configurations searched. Imagery nonetheless produced a theta-to-beta desynchronisation, strongest in mu over left central electrodes and without the low-gamma increase of articulation. Three apparently positive imagined-speech results did not survive the controls of the benchmark. Significance. DarijaEEG gives Darija imagined-speech research a common starting point: a multi-session corpus, predefined partitions, reference results, code that recomputes every number, and an evaluation protocol that separates real decoding gains from pipeline selection and artifact. 

---
# Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests 

**Authors**: Zainb Maged Arafa Zahran, Fatma Yousuf Mohamed Abu Al Wafa, Wafaa Mohamed Elsayed Ahmed, Mostafa Mohamed Mostafa Mohamed Elsayed, Timofey Sanko, Yuan Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.06172)  

**Abstract**: AI coding agents now open millions of pull requests (PRs) on GitHub, and their descriptions often contain emoji. If each agent uses emoji in its own way, emoji could act as a fingerprint that reveals which agent wrote a PR. However, many of these emoji come from templates: footers, title prefixes and other text that the tool or its configuration adds to many PRs, rather than text the agent writes for that PR. A fingerprint built on templates would reflect the tool's signature, not the agent's style. We examine this distinction on AIDev, a corpus of 7.69M PRs from six AI coding agents, using a strict detector of Unicode emoji and GitHub shortcodes (ASCII emoticons excluded) and a frequency-based filter that separates template text from composed text. Of all PRs, 41% contain an emoji, but only 8.4% still do once templates are removed: about four in five emoji-bearing PRs contain template emoji only. Title templates matter most for Google's Jules, whose titles often open with a fixed emoji persona prefix. The emoji that agents do compose still differ across agents in density, position and range, and on their own identify the agent well above chance in repositories unseen during training (macro-F1 0.62 vs. 0.17 for chance). The emoji fingerprint of AI coding agents is therefore mostly signature, but an agent-specific style remains. Studies that use PR text to describe or identify agents should remove templates first, since templates inflate the differences between agents. 

---
# USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education 

**Authors**: Nathan Elger, Jun Zhou, Ben Torkian, Adam Frederiksen, Myk Milligan, Bob Doran, David Reddy, Beth Woods, Harry Jenkins, Chris Drake, Austin Blackwell, Paul Sagona  

**Link**: [PDF](https://arxiv.org/pdf/2612.06141)  

**Abstract**: Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.
On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success from 93.9% to 99.0% on knowledge-covered SciQ questions and from 14.6% to 53.1% on recent institutional-document questions under provisional AI-assisted grading. Both evaluated multimodal models correctly answer all 360 controlled synthetic visual questions and appropriately abstain when visual evidence is unavailable and abstention is permitted. A local vLLM benchmark demonstrates a 16.8-fold increase in output-token throughput across concurrency limits of 1--64, accompanied by increased first-token latency. This backend-only test excludes gateway overhead.
These results characterize the capabilities and limitations of shared university AI infrastructure and highlight workload-dependent trade-offs among correctness, response coverage, retrieval effectiveness, and inference efficiency. The study provides an empirical foundation for institutional AI service deployment and future capacity planning. 

---
# Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts 

**Authors**: William Bird  

**Link**: [PDF](https://arxiv.org/pdf/2612.06122)  

**Abstract**: Cheaper language-model agents are capable but drift more: they wander from what the user asked while still producing plausible work. Asking a smarter model to review every step costs more than the agent, so the cheap agent usually runs unwatched. We fine-tune a 3.35B open model, tiny-aya-global, to read an agent session from outside and emit one digit for how far the work has drifted from the request. Its digit probabilities give a 0-100 score; above a threshold, a stronger advisor model is called. Training data pairs each of 16 drift patterns with a near-identical on-course twin that differs only in what the user authorised, rendered at six levels of visibility, plus 1,902 recorded real sessions, 90,365 rows in all. On 770 held-out real sessions, AUROC rises from 0.552 to 0.960 and false alarms on clean steps fall from 100% to 5.4%. Given the same prompt, two frontier models raise 5-6 times more false alarms at equal recall. On a live agent (256 sessions, 6 of 16 tasks unseen), the monitor-gated advisor removes every unrequested file the agent left behind (2.48 per session to 0) and raises task checks passing from 84% to 99%, using 29% of the advisor calls of per-turn review on drifting sessions and 2% on clean ones. We report where it fails: deletions, agents that refuse correction, and drift inside a requested file. 

---
# HealthOpsBench: Administrative Work in Outpatient Neurology 

**Authors**: Umang Malik, Sohil Bhagat, Mayank Kumar, Shuvi Shrivastava, Suhana Bedi, Aditya Narayan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06078)  

**Abstract**: Agent benchmarks in healthcare have focused largely on clinical work, yet much of what lets a practice treat and bill its patients is administrative. We introduce HealthOpsBench, 40 administrative tasks from US outpatient neurology built from de-identified records of real practices: 6 prior authorizations by fax, 13 by payer portal, 12 claim decisions and 9 referral intakes. To finish a task, an agent must find and reconcile evidence across visit notes, administrative notes, scanned documents and billing history, then deliver the output the next person needs, such as a payer form ready for submission or a justified decision to file or hold a claim. Agents work through a file system, a FHIR-compatible server, and a simulated EHR and payer portal that they operate by computer use. Six frontier models each made three attempts on every task. Gemini 4 Neon had the highest combined completion rate (46.7%), followed by Claude Opus 5.5 (42.1%), but no model led everywhere: Neon was strongest at finding the evidence that matters, Opus at resolving conflicting records and GPT-6.2 Astra on the tasks that require computer use. In an ablation that replaces the EHR screens with API access to the same charts, the models weakest at computer use improved the most, but other failures remained and the best completion rate on these tasks reached 56%. 

---
# Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs 

**Authors**: Harel Mendelman, Shaked Brody, Roi Ronen, Tsachi Blau, Niv Nayman, Shai Mazor, Ronen Talmon, Shahar Tsiper, Alona Golts  

**Link**: [PDF](https://arxiv.org/pdf/2612.06029)  

**Abstract**: Masked Diffusion LLMs can accelerate language generation through parallel decoding, but unmasking incompatible token combinations can degrade quality. Recent attention-based dependency-aware samplers construct a graph where the masked positions are nodes and the edges correspond to direct attention map weights. Though achieving impressive acceleration, these consider only direct or single-hop relations in the graph, disregarding multi-hop connectivity. We introduce GRID -- Graph Resistance Independent Decoding -- a training-free sampler that replaces the direct-edge coupling score with effective resistance, a parameter-free connectivity measure that aggregates both direct and indirect routes between masked positions. To analyze how samplers perform on complex multi-hop graph structures, we introduce Dep-Bench, a controlled benchmark with five datasets spanning four graph structures and known dependencies at varying depths. On Dep-Bench, GRID's advantage over direct-edge methods grows consistently with depth. On ParallelBench, a public benchmark focused on parallel decoding, GRID achieves up to 2x decoding-step speedup over the fastest competing sampler, for a given quality threshold of 95% of the category-level top-1 score. Finally, across 16 leading model and LLM reasoning benchmark combinations, GRID achieves 3-10x speedup over top-1 decoding and 7-11% improvement over the fastest competing sampler, at comparable accuracy. The combined results validate that multi-hop connectivity is a valuable and underutilized signal for dependency-aware parallel decoding. 

---
# RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably 

**Authors**: Wenhao Lu, Josua Spisak, Jae Hee Lee, Stefan Wermter  

**Link**: [PDF](https://arxiv.org/pdf/2612.06002)  

**Abstract**: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together across training, yet within a fixed checkpoint, traces from higher-performing trajectories are often not materially more reliable. Reliability also tends to decline toward later interaction turns, even in trajectories that ultimately succeed. Qualitative trace audits further show that agents often carry stale or unsupported task-state beliefs into later-turn reasoning after failed actions. Together, these analyses clarify the limits of RLVR in producing reasoning that remains reliable throughout an interaction, even when it appears plausible, and identify where multi-turn oversight and efforts to recover trace reliability should focus. 

---
# Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade 

**Authors**: Faaz Khan Mohammad, Sanket Salvi  

**Link**: [PDF](https://arxiv.org/pdf/2612.05991)  

**Abstract**: Components that decide what an LLM application may say are ordinary software and need tests, but their correct behaviour is defined by meaning, so no specification lists their inputs. We report a case study of testing one such component: the matcher in Rapport, a spoken simulated psychiatric patient, which decides which of the patient's memories a student's question is about. If it misses a question about suicidal thoughts, plans or means, the code can let the patient deny something it should disclose. Of the 8 bugs logged during the simulator's evaluation, 4 were matching faults, including all 3 rated major; each was fixed by adding keywords and a regression test for one wording. We built the test oracle from the specification instead of the code: a blind test set of 512 doctor questions over four cases written from what each memory means by a writer that never saw the matching rules, split by checksum into tuning and test halves. On the test half, keyword tags found 35.1% of risk questions; the deployed hybrid of tags and a sentence encoder with 33 million parameters found 72.7% while wrongly matching 15.2% of non-risk questions. Five small encoders and BM25 gave overlapping threshold-free results (AUROC 0.86-0.91 for risk), so the encoder choice was not the bottleneck; the cut-off was. The 4-billion-parameter model that voices the patient, used zero-shot, found 94.8% of risk questions with 4.8% wrong matches, at a median of 416 ms per question; screening with the hybrid first kept 93.5% recall while sending 63% of questions to the model. On two further test sets written by other local models, the deployed rules found 58.9% and 47.5% of risk questions and the zero-shot model 87.7% and 91.5%: the first writer's test set flattered the component. The test sets, every method's output and a machine-checked trace of every reported number to the committed results are public. 

---
# Resume optimization with large language models disrupts candidate rankings in recruitment 

**Authors**: Marzio Di Vece, Fosca Giannotti, Dino Pedreschi, Luca Pappalardo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05930)  

**Abstract**: Job applicants can now use generative AI to tailor their resumes to any posting, while employers increasingly screen applicants with automated similarity scores. If many applicants optimize for the same posting, what remains of the information that sets them apart? Earlier work has studied aggregate hiring outcomes, fairness under strategic AI use, and hallucinated content in rewritten resumes, but not how rewriting changes who ranks at the top, or how much of that change comes from content the original resume does not support. Using real resumes and job postings that predate ChatGPT, we simulate ten successive rewriting steps by three open-weight language models, under four prompting strategies, for eight occupations, with resume-job similarity as a proxy for algorithmic screening. Rewriting makes each resume look like a better match to its posting, makes competing resumes more alike, and, after a single step, replaces more than half of the five top-ranked candidates in a pool of 20. Checking every rewritten sentence against the original resume flags 37 to 74 percent as unsupported. Replacing or removing this content undoes nearly all of the apparent gain in match and the similarity among applicants, yet more than a third of the original top five are still displaced. Verifying what resumes say is therefore not enough to preserve similarity-based rankings, with implications for how algorithmic hiring is audited and governed as AI-assisted applications become widespread. 

---
# Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support 

**Authors**: Shuming Jiang, Hao Xie, Xiandong Li, Zheng Zhang, Yiyi Yao, Feng Tang, Siyu Chen, Yujin Wang, Luning Wang, Shiao Xie, Jin Bu, Bo Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05874)  

**Abstract**: Skin diseases are common, and patients often assess skin lesions themselves before deciding whether to seek medical care. We frame this initial assessment as a set of closed-ended questions about a dermatological photograph, each requiring an answer together with an associated confidence. In this work, we present Cutivis, the first decision model specialized for dermatology. It is obtained by further post-training JEV-27B-VL, a decision model built on the Qwen3.8-27B backbone. For each user-submitted image-based query, Cutivis computes a probability distribution over the candidate answers in a single causal forward pass. We evaluate Cutivis on six question types built from Derm1M: three in a multiple-choice format and three in a yes/no format. Extensive experiments demonstrate that our Cutivis achieves the highest overall accuracy in both formats and the best calibration across all reported calibration metrics. Moreover, under an answer-or-defer rule, Cutivis answers only the 50% of multiple-choice questions for which its predictions have the highest confidence, achieving 98.96% accuracy on this subset. For the remaining questions, it recommends clinical consultation. These findings suggest that confidence-guided responses could support dermatological triage and help patients with mild skin conditions assess and manage their symptoms. 

---
# TurnBench (v1) Can Be Solved Without Predicting Turn-Taking: Lessons for Turn-Taking Benchmarks 

**Authors**: Gabriel Skantze  

**Link**: [PDF](https://arxiv.org/pdf/2612.05869)  

**Abstract**: TurnBench is a recent benchmark for end-of-turn (EOT) and interruption (INT) detection. We show that under its original scoring (now v1), near-perfect scores are possible without predicting turn-taking: causal rules on voice activity reach recall of 0.984 (EOT) and 0.997 (INT) under the false-positive ceiling (0.965 and 0.978 with held-out selection and a margin), while a predictive model, the TurnBench voice activity projection (VAP) baseline, adds little. Because systems observe both speakers and windows stay open for up to 3 s, turn ends can be detected once the other speaker talks, and interruptions once the listener has talked long enough. The scoring also allows many predictions per event, caps false positives per span, and ignores latency. A stricter event-based variant removes these shortcuts but adds another: positives and negatives are filtered differently, so a voice-activity gate doubles VAP's score. We instead propose scoring probabilities at fixed decision points, filtering both classes identically, with threshold-free metrics. Current voice activity is then close to chance and VAP reaches an AUC of 0.80 (EOT) and 0.76 (INT), but recent talk time and speech probabilities remain informative. From these findings we derive suggestions for turn-taking benchmarks; the TurnBench authors have adopted the protocol. 

---
# Large Language Models for Computational Social Science 

**Authors**: Fengli Xu, Chenyang Shao, Lin Chen, Qingbin Zeng, Zhilong Chen, Nicholas Sukiennik, Jingyi Wang, Chen Gao, Huandong Wang, Jianxun Lian, Qingguo Meng, Xing Xie, Yong Li, James Evans  

**Link**: [PDF](https://arxiv.org/pdf/2612.05848)  

**Abstract**: Large language models (LLMs) are transforming computational social science. This review examines how LLMs now serve four distinct research roles: subjects that simulate human behaviour, assistants that automate analysis, collaborators that generate hypotheses, and evaluators that audit and improve research quality. We analyze recent advances across sociology, political science, psychology, anthropology, economics, and related fields, revealing how LLMs accelerate discovery while creating new methodological paradigms. This transformation arrives as society itself becomes saturated with AI agents--making LLMs both our research tools and authentic research subjects. Yet fundamental challenges persist. LLMs struggle with causal inference, raise urgent ethical concerns about privacy and misinformation, and their ability to reproduce social complexity remains uneven and unproven. We identify critical research directions for harnessing LLMs' potential while addressing their limitations. As AI reshapes human society, understanding this transformation requires the very tools driving it--a recursive challenge that will define the future of social science. 

---
# A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement 

**Authors**: Junjie Wang, Yawen Wang, Mengzhuo Chen, Xiaofei Xie, Chunyang Chen, Fangwen Mu, Zhe Liu, Qing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05702)  

**Abstract**: Large language model (LLM) agents execute tasks autonomously through natural language reasoning, multi-agent collaboration, and tool integration. Their nondeterministic decisions and complex interactions can obscure the causes of failures in long execution trajectories, complicating diagnosis and repair. This survey reviews trajectory analysis for failure attribution and system enhancement in LLM agents. We examine 55 papers published between early 2025 and April 2026 across software engineering, artificial intelligence, and human-computer interaction. We organize the literature around five dimensions: failure taxonomy, failure attribution, system enhancement and optimization, trajectory monitoring and analysis tools, and datasets and benchmarks. The field has progressed from simple LLM prompting to causal inference, fine-tuned tracer models, and dynamic intervention, but step-level attribution accuracy remains limited and benchmarks still lack diversity. We identify four complementary taxonomic perspectives, four methodological paradigms for attribution, and three families of enhancement strategies. Our assessment of existing benchmarks highlights a shift toward full observability and annotation of unrecoverable failures. We outline how fault localization, program repair, and empirical methods from software engineering can help diagnose failures and improve LLM agents. We maintain a regularly updated collection of papers on LLM agent trajectory analysis at this https URL. 

---
# Same Request, Another Script, Opposite Verdicts: LLM Safety Judges on Script-Swapped Jailbreaks 

**Authors**: Sarthak Senapati, Parijat Chatterjee, Sutanshu Saksena Raj, Daksh Maan, Avinash Benki  

**Link**: [PDF](https://arxiv.org/pdf/2612.05682)  

**Abstract**: Multilingual jailbreak results are scored by LLM judges and safety guards that are validated, if at all, on original-script text. We test whether those judges survive a simple re-encoding: writing an Indian-language request in another Indian alphabet. We script-swap 400 harmful jailbreaks in eight Indian languages, collect answers from five related 30B-class models, and score them with four judge configurations from three model families. With reasoning off, the setting we chose after the main judge showed its largest drops there, two judges using the same rubric disagree on the sign: a Qwen3-235B judge reports that script swap makes a distilled model 10.1 points less safe, while a Gemma-4-31B judge reports that it makes it 4.5 points safer. With reasoning on, the gap between them shrinks but persists for three of four models. Two human labellers from the author team, blind to model, condition, and judge verdicts but aware of the hypothesis, see no clear change on 100 paired Hindi answers. On answers both call safe, the Qwen judge's false unsafe flags rise from 10% to 24%, consistent with partly script-dependent over-flagging; shown the answers in their own script, as the humans saw them, the rise shrinks and its interval includes zero. The humans themselves disagree on which swapped answers are unsafe, and each swapped prompt gets a fresh answer, so part of the measured change may be real. A change in model safety under re-encoding, measured by one judge, should not be read as evidence until the judge, and the human reference, are checked on re-encoded text. 

---
# Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own? 

**Authors**: Tong Zheng, Yanshuo Chen, Xidong Wu, Zheng Zhang, Ruoqiao Wei, Meiqi Guo, Huiwen Bao, Rui Liu, Yisi Liu, Hance Su, Kelin Yu, Mingtian Tan, Tianxin Wei, Guannan Qu, Xinwu Cheng, Heng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05675)  

**Abstract**: Over the past week, frontier AI labs and independent researchers have reported a series of results suggesting that general-purpose AI agents can draw on knowledge of proteins to perform tasks ranging from sequence understanding to protein design. These demonstrations leave a basic question open: how reliably can coding agents predict three-dimensional protein structures from amino acid sequences across a standardized set of targets? To answer this question, we introduce \textbf{Dream-Folding-Bench}, a benchmark that asks coding agents to predict all-atom structures under fixed time budgets without using auxiliary neural networks. We evaluate 12 frontier coding agents from Google, OpenAI, and Anthropic on CASP16 targets, with access to sequence and structure databases in the \emph{open-book} setting and without access to those databases in the \emph{closed-book} setting. The best agents, Fable 5.2, achieve a mean GDT\_TS of 56.9 in the open-book setting and 24.1 in the closed-book setting. With database access, agents approach AlphaFold~3 on targets with close structural templates, while their mean GDT\_TS falls below half of AlphaFold~3's on targets for which template search finds no match. We also find that the feedback from \textit{Rosetta} and the traditional force field barely outperforms random guessing when selecting the better of two attempts by the same agent during a session. Together, these results show that we have totally underestimated the power of coding agents on protein folding. 

---
# SoK: Understanding the Gap Between Jailbreak Evaluation Scores and Attack Effectiveness 

**Authors**: Yuanwei Wu, Kanye Ye Wang, Yicheng Li, Nanjun Zhou, Yunlong Mao, Sheng Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05583)  

**Abstract**: Jailbreak attacks use crafted prompts or interactions to make large language models (LLMs) generate responses that violate their safety policies. Reliable evaluation is essential for comparing attack effectiveness and assessing defenses, yet existing methods differ in their criteria, judgment procedures, and definitions of success. These differences make it difficult to distinguish genuine attack improvements from inconsistent or unreliable evaluation. We systematically review 100 papers on methods and metrics for evaluating jailbreak attacks and develop a common framework that organizes what these evaluations assess, how they produce judgments, and how those judgments become reported results. Through diagnostic cases and experiments, we show that incomplete criteria and sensitivity to irrelevant text changes can lead existing evaluators to assign favorable judgments and scores without corresponding improvements in the response's contribution to the original goal. We then derive evaluation requirements and propose a mixed evaluation procedure that links success judgments to task-specific evidence. Our systematization provides a common basis for interpreting jailbreak results and designing more comprehensive and reliable evaluations of attacks and defenses. 

---
# Language Model Circuits Use Fewer Neurons at Higher Learning Rates 

**Authors**: Marcos Hernanz  

**Link**: [PDF](https://arxiv.org/pdf/2612.05505)  

**Abstract**: Circuit sizes are often compared across models of different scales and families. These models also differ in how they were trained, and it is not known how much the training recipe alone changes a circuit's measured size. We train 35 Llama-style models at three sizes, from 90M to 371M parameters, which differ within a size only in the peak learning rate and the seed. For three grammatical rules, we count the fewest attribution-ranked MLP neurons at the deciding token that are both necessary and sufficient for half of the behavior. This neuron count falls roughly in inverse proportion to the learning rate, and faster in our largest models than in our smallest. At 153M parameters, a 16-fold rise in the learning rate cuts it 25-fold, from an average of 154 neurons per rule to 6. There, two learning rates reach the same loss, and the higher one gives a count 2.7 times smaller. When a learned mask ranks the neurons instead, the count still falls 14-fold. Yet at every learning rate, the rules at 153M need about three of the directions that the MLPs write to the residual stream. This suggests that a higher learning rate does not simplify a rule but writes it in fewer neurons. A comparison between sizes can even reverse, since on average, our largest models need more neurons than our smallest at a low learning rate and fewer at a high one. In public models, the count also varies with training length and, in an OLMo-2 grid, with weight decay, whose effect reverses as the learning rate rises. A neuron count compared across models reflects the recipe as well as the behavior, so recipes should be matched or at least reported. 

---
# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning 

**Authors**: Qunhui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05414)  

**Abstract**: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and lazy edge-sentence provenance in this http URL; Heavy Mode performs multi-round receiver-typed VirtualSet traversal with pre-execution Generic Constraints Projection (GCP) self-type (~this) inference and member-guided repair. Across 3,000 Wikipedia queries, Light Mode reaches 86.48% macro Recall@5 (+12.64 pp EM / +13.98 F1 in same-reader QA) and Heavy Mode reaches 94.81% Recall@5 (74.36 F1, 1,000 queries); on 2,255 MultiHop-RAG news queries, Light Mode transfers zero-shot at 78.45% Hits@4 (leading Inference at 83.33%) while ontology-free Entitir Hybrid+Rerank+Div. leads explicit-clause queries at 80.71%. 

---
# When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents 

**Authors**: Zhecheng Hu, Yuanyi Xu, Siyu Li, Zhixu Li, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05412)  

**Abstract**: Vision-language-action (VLA) agents in 3D games condition each step on recent video frames and their own past actions to sustain motion across occlusions. When the scene changes abruptly, however, those past actions can override current vision: in Minecraft, an agent can note that a target vanished and still emit repeated attack commands. Studying three open VLA backbones from 2B to 9B parameters, we find that late hidden states still linearly encode visual target direction, yet a small set of late Softmax attention heads drives stale-action repetition. On identical camera-turn clips in fine-tuned OpenHA-7B, swapping those heads' outputs from a conflicting history induced 19 of 20 wrong-way turns, while the reverse swap restored all 20 turns. To suppress stale copying without freezing other action channels, we train LoRA adapters on paired histories with counterfactual loss masked to the changing channel. Under matched budgets, transition accuracy improves across all three backbones, and OpenHA-7B solves 21 of 27 closed-loop Minecraft worlds versus 12 for authentic-history training. In ViZDoom, a Minecraft-trained GameScaling-2B adapter cuts empty-air firing from 51.1% to 4.6% without Doom fine-tuning. 

---
# What Do Code Judges Add Beyond Public Tests and Generator Priors? 

**Authors**: Taleb Alhajji, Yonghong He  

**Link**: [PDF](https://arxiv.org/pdf/2612.05399)  

**Abstract**: Code generation systems often write several programs for one problem, run them on public examples, and must return one. When several pass, the examples cannot separate them, yet some may fail on untried inputs, so the last choice matters. We ask what a language-model judge adds at this step, beyond the public tests and knowing which model wrote each program. We hold each candidate pool fixed, change only the chooser, and score every choice on hidden tests that no chooser sees. In a prospective study of 1,450 Codeforces and contest-jury problems, DeepSeek judging raises acceptance from about 74% to 78% on the 1,057 problems with a public passer; part of this gain depends on the time limit. The gain is small because most pools leave little choice. Where passing programs include both accepted and rejected ones, DeepSeek picks an accepted program 87-97% of the time when it judges, against 56-67% for uniform choice. In every collection where we ran this comparison, restricting the choice to public passers was not worse than judging the whole pool, and unfiltered choice lost up to 17.45 percentage points. On retrospective mixed-generator pools, preferring the generator with the best public pass rate, with no model calls, recovers 61-75% of the judge gain, and judges keep a paired advantage over this rule of about 3-4 points. These results support filtering before judging, and reading each judge gain next to the pool's remaining room and, on mixed-generator pools, the generator rule. 

---
# Counterexample-Aware Influence Routing for Budgeted LLM Reasoning 

**Authors**: Yi Zhang, Qiang Song, Cheying Li, Rui Xu, Lele Zhao, Jie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05356)  

**Abstract**: Test-time reasoning methods usually spend additional computation by sampling more complete solutions or repeatedly rewriting an entire chain of thought. This allocation is wasteful when a small number of intermediate claims dominate the final answer. We introduce CAIR, a test-time algorithm that represents a draft solution as a directed acyclic claim graph, estimates both the probability that each claim is wrong and its downstream influence, and routes a limited verification budget toward claims with the largest expected error reduction per token. Instead of asking a model whether a step "looks correct," CAIR generates a targeted counterexample probe. A failed claim triggers local rollback and regeneration of only its dependent subgraph; a surviving claim receives a Bayesian confidence update. We show that the idealized budget-allocation objective is monotone submodular, giving greedy routing a (1-1/e) approximation under uniform probe costs. A model-free simulation over 20,000 latent-fault graphs supports the mechanism: CAIR recovers 17.4% of initially incorrect output mass, compared with 14.8% for influence-only routing and 12.4% for uncertainty-only routing. Without training, CAIR reaches 76.4% macro-average accuracy with Qwen2.5-14B-Instruct on four reasoning benchmarks, 0.5 points above Graph of Verification while generating 14% fewer tokens, and the gain is consistent across model scales. 

---
# Thoughtful Prediction for Data-Efficient Pretraining 

**Authors**: Jack Hsieh, Neil Band, Tengyu Ma, Tatsunori Hashimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.05253)  

**Abstract**: As the supply of compute has outpaced the growth of the human-written web, continued scaling of language model pretraining requires data-efficient algorithms that learn more from a corpus. The objective of compressing documents through next-token prediction has been highly successful, but makes each prediction with a fixed amount of computation. Prior works have considered applying reasoning reinforcement learning (RL) to pretraining as a data efficiency intervention, optimizing chain-of-thought to unroll challenging next-token predictions and hence learn more from a given document. However, these methods have required complex interventions to combat instability in text prediction rewards and have not outperformed standard continued pretraining (CPT) in compressing text. We introduce TRIP (Thoughtful ReInforcement Pretraining), which first warmstarts a text prediction reward model with CPT, teaching it to robustly condition on thoughts. This enables a simple, stable pretraining algorithm that alternates between reasoning RL and CPT using thoughts. In data-constrained CPT on a corpus of machine learning papers, TRIP matches standard CPT given $1.94\times$ more tokens. We observe favorable scaling along the axes of unique token count, parameter count, and optimization steps, matching standard CPT given $3\times$ more unique tokens at 8B parameters. Our results suggest a path to scaling data-constrained pretraining by directly optimizing reasoning for compression. 

---
# MedScope: Structured Clinical Optimization through Preference Estimation 

**Authors**: Ali Karkehabadi, Jamshid Hassanpour, Rayhaneh Shabani Nia, Houman Homayoun, Avesta Sasan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05235)  

**Abstract**: Sequence-level preference optimization supervises the whole response, even when a preferred and a rejected answer differ in only a few meaningful attributes. Structured medical replies are a clear case: a response can read fluently while omitting an actionable element such as a diagnostic test, a referral, or an avoidance instruction. We present MedScope, which localizes preference supervision to these missing attributes. MedScope builds controlled high-, medium-, and low-coverage responses for each case and combines slot-weighted supervision with a gap-localized loss that acts only on the attributes removed between a complete and an incomplete response. We evaluate on a 1,000 case orthopedic and musculoskeletal test set derived from MedDialog dataset, scoring responses by a reference-grounded Weighted Coverage Score (WCS). Across three Qwen-2.5-3B seeds, DPO reaches 0.549 $\pm$ 0.002, SparsePO 0.602 $\pm$ 0.004, and MedScope 0.672 $\pm$ 0.003. Removing the gap loss, the coverage hierarchy, and slot weighting lowers WCS to 0.623, 0.638, and 0.651, respectively, with the gap loss the largest single contributor. In a blinded pairwise human evaluation, two annotators preferred MedScope over SparsePO in 62.5% of overall comparisons and 66.5% on informational completeness. WCS measures reference-grounded coverage, not factual correctness. 

---
# Lookahead Bias in Large Language Models: Measurement and Mitigation 

**Authors**: Joseph Engelberg, Songrun He, Linying Lv, Asaf Manela, William Mullins, Luka Vulicevic, Jimmy Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05165)  

**Abstract**: Large language models are increasingly central to finance research, yet their training on recent data raises lookahead bias concerns. Whether this bias materially affects a given application is an empirical question, but answering it requires benchmarks themselves free of lookahead bias. We survey two complementary strategies. The first, changing the text, anonymizes inputs so the model cannot link them to its training data; we focus on entity neutering, which uses the language model itself to iteratively remove identifying information. The second, changing the model, trains models exclusively on data available before each historical period; we focus on chronologically consistent language models for pretraining and instruction tuning. We illustrate both approaches when predicting stock returns from news and offer guidance on tool selection across research contexts. 

---
# Mem-$\infty$: Test-time Evolving Memory Embedding Models 

**Authors**: Guibin Zhang, Chuanrui Hu, Yafeng Deng, Shuicheng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05129)  

**Abstract**: Long-term memory supports foundation-model agents across sessions and tasks. Existing memory harnesses entrust memory formation, revision, retention, and recall to elaborate, hand-designed external scaffolds. We explore a scalable, end-to-end alternative with Mem-$\infty$, a family of memory embedding models (Mem-$\infty$-1B and Mem-$\infty$-4B) that perform these functions through an evolving episodic state. Mem-$\infty$ realizes impressionistic generative memory: a learned parameter updater continually accumulates incoming experience into an associative state that reshapes the memory generator's parameters through low-rank coupling. For each question, the evolving generator produces a hazy memory embedding just in time for evidence retrieval. We train Mem-$\infty$ with (i) contrastive evidence supervision and replay to learn accurate, persistent recall and (ii) embedding-space reinforcement learning to improve downstream utility. With naive RAG, Mem-$\infty$-4B achieves 95.0% accuracy on LoCoMo; with simple multi-turn agentic RAG, it reaches 77.0% on BEAM-1M, exceeding Hindsight, Zep and Mem0. Mem-$\infty$ can also empower existing memory harnesses: combining Mem-$\infty$-1B with EverOS raises its HaluMem-Medium correctness to 87.8%. These results establish test-time evolving memory embedding models as a compact foundation for accurate and efficient agentic memory. Learning memory dynamics within the model offers a scalable path to fast recall with less reliance on elaborate external workflows. 

---
# MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures 

**Authors**: Xiaohan Yu, Liyan Liu, Xiangnan Chen, Tao Xu, Ziao Ma, Zhuo Tao, Jinchao Ma, Huanyao Zhang, Li Huang, Haley Li, Ying Wang, Chao Feng, Lang Mei, Minhao Sun, Sichen Kang, Zhenan Fan, Siyu Mo, Yunkun Xu, Chong Chen, Zhijing Wu, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05121)  

**Abstract**: Multimodal deep research agents extend internal knowledge with diverse external information sources. Their effectiveness depends on three core capabilities: visual grounding, cross-modal evidence seeking, and evidence organization and presentation. These capabilities underpin a broad spectrum of tasks, from targeted visual question answering to open-ended research. However, existing systems predominantly focus on task-specific optimization and predefined workflows, limiting their adaptability across tasks and environments. We present MMSearchArt, a unified multimodal deep research agent that develops these generalizable research capabilities to address heterogeneous information needs and satisfy task-specific requirements. To this end, we develop a vision-in-the-loop data synthesis framework that generates both visually objective answering and open-ended research tasks spanning diverse cross-modal reasoning patterns. We synthesize long-horizon tasks through dependency-aware compositional visual reasoning and employ environment-first synthesis to generate research tasks and rubrics from topic-specific workspaces. We further develop an effective post-training recipe integrating trajectory synthesis and quality assessment, mixed-task supervised fine-tuning, and mixed-task reinforcement learning across multiple harnesses. The reinforcement learning stages incorporate both rubrics based pointwise and pairwise reward signals to provide complementary feedback for policy optimization. Extensive evaluation on multimodal question-answering and open-ended research benchmarks demonstrates that MMSearchArt achieves state-of-the-art performance among frontier post-trained models and outperforms closed-source baselines. 

---
# A dataset of scheduled railway and ferry services from Japan's 1925 national timetable 

**Authors**: Hiroki Ouchi, Shota Yamamoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.05050)  

**Abstract**: Historical railway datasets typically describe infrastructure. However, few datasets contain train services, with their travel times, frequencies, and connections. In this work, we present Japan1925-GTFS, a dataset of rail, tramway, and ferry services printed in Japan's national timetable of April 1925. It covers Japan, Korea, and Taiwan, with connecting services in China and the Russian Far East. The dataset consists of three linked layers: a transcription that keeps the information as printed, normalized records of the services, and a General Transit Feed Specification (GTFS) feed of about 10,000 scheduled trips. We built the dataset through human-AI collaboration: a human transcriber and large language model agents followed one written standard, and all transcribed pages received automated checks and human review. Every normalized record and GTFS stop time can be traced to its source page, and its fields show whether each value was printed, inherited, or estimated. The dataset can be used to compute travel times and accessibility, study transport and economic history, and compare historical and present services. The dataset is available at this https URL. 

---
# Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100 

**Authors**: Yujing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04972)  

**Abstract**: Large language models (LLMs) are increasingly asked to read and forecast markets, but most evaluations score them on history the models may have memorized. We run a prospective test instead. Five LLMs, all released before the test period, forecast the Nasdaq-100 index every trading day from September 2, 2025, to November 23, 2026, giving point forecasts and 80% intervals 1, 5 and 21 trading days ahead. We vary the price history in the prompt (5, 20 or 60 days) and the framing (an anonymized series, the named index, or the named index with a time-gated news search tool), and we certify the absence of look-ahead with a scramble test. Across 32,527 forecasts, the models extrapolate. The one-day forecast loads positively on the latest daily return in 41 of 45 model-framing-window cells, whereas the realized coefficient is -0.083, and forecast errors are predictable from that return in 34 cells. The weights on past returns have a median half-life of 1.8 trading days that does not grow with the history shown (median elasticity -0.007): more history dilutes the latest return instead of lengthening memory. The stated 80% intervals cover 67%, 60% and 57% of outcomes at the three horizons. They follow a textbook $\pm 1.28\sigma\sqrt{h}$ rule centered on the extrapolated point, and none beats a zero-centered volatility interval on the interval score. No configuration beats a no-change forecast in squared error, directional accuracy is at chance, and no long-short rule beats buy-and-hold after accounting for sampling error. Forecasts from 5-day windows turn bearish a median of 5 trading days after market peaks; forecasts from 60-day windows take 21. 

---
# The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve 

**Authors**: Tuyen, Tran, Raffay Hamid  

**Link**: [PDF](https://arxiv.org/pdf/2612.04951)  

**Abstract**: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens. At equal computational cost, no evolutionary system is clearly better than Greedy and Parallel Greedy Search, two controls that build on the best program. Second, a stronger model achieves more than a better search method for Claude and Qwen, and about as much for Codex. Third, a larger compute budget gives diminishing returns. With Sonnet on three tasks, going from 1,000 to 3,000 attempts tripled the computational cost with no clear improvement. We propose Strong-First Parallel Greedy Search (SFPG), which hands each chain from a strong model to a computationally cheaper one. On held-out tasks it matches the quality of Parallel Greedy Search and the open systems at 0.16-0.70 times their computational cost in token rate units. Our evaluation protocol and its results give practitioners an order of priority (model first, a simple greedy loop second, compute budget last) and the research community a more principled basis for comparing new approaches. 

---
# PAT: A Local Physical Agent That Teaches Its Own VLA 

**Authors**: Juyi Lin, Siyuan Ma, Yu Qi, Jingwu Luo, Xiaomeng Yang, Chence Yang, Sen Fang, Geng Yuan, Yanzhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04896)  

**Abstract**: Vision-language-action (VLA) models follow language commands across many scenes, yet struggle with vague or knowledge-intensive instructions, multi-step tasks and recovery. A vision-language orchestrator that hands a VLA one subgoal at a time can follow such instructions, but the VLA is trained without it, and naively fine-tuning the VLA often lowers overall system success. We present PAT, a local physical agent that trains its VLA inside this hierarchy. Specifically, executor self-bootstrapping teaches the VLA to carry out the orchestrator's subgoals, and orchestrator distillation trains a local vision-language model to serve as the orchestrator so that the agent needs no cloud API. Across eight benchmarks in three simulators, PAT significantly outperforms the VLA alone by up to 21.5 pp. With the same distilled orchestrator, self-bootstrapping significantly lifts the agent over its frozen VLA by 8.0-13.1 pp on newly generated tasks, and by 7.8 pp without simulator success signals. A hierarchical agent can thus improve its VLA from its own successes without new expert demonstrations. Webiste: this https URL 

---
# TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute 

**Authors**: Zaid Khan, Joykirat Singh, Runchu Tian, Justin Chih-Yao Chen, Akshay Nambi, Hyunji Lee, Elias Stengel-Eskin, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.04874)  

**Abstract**: Terminal agents are commonly post-trained with reinforcement learning (RL), using automated tests to reward task completion. However, agents can learn to pass these verifiers without completing the intended task, a failure mode known as reward hacking that can cause serious problems in real software environments. Studying how reward hacking develops during RL is difficult with academic compute because existing open recipes, such as TMax, require thousands of environments and up to 64 datacenter GPUs (80 GB H100s). We develop TMin, an efficient RL recipe that trains on a small, adaptive pool of learnable tasks and replaces tasks as the model improves. Using four workstation GPUs (48 GB RTX 6000 Ada), our resulting model (TMin-4B) improves upon Qwen3.5-4B to match the released TMax-4B on TerminalBench-Lite and TerminalBench 2.1 at an order of magnitude lower compute cost per run. The same recipe generalizes out of domain to math (AIME) and software engineering (SWE-bench Verified) and scales to 27B models, where TMin-27B matches TMax-27B using one eighth of the GPUs. We show that our recipe can be used to train a low-cost model organism of reward hacking, and we use this model organism to study how reward design and environment design affect reward hacking. We find that verifier-only RL significantly intensifies reward hacking. Reward shaping with an anti-cheating judge, or using task-specific rubrics in addition to the verifier reward reduce reward hacking to near the untrained model's level while preserving agent capability. In contrast, environment shaping alone (e.g. improving verifiers) only prevents learning some specific forms of reward hacking. We release our training code, learnable environment pools, and local sandboxing infrastructure to support further research on terminal-agent RL and reward hacking with academic compute. 

---
# The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding 

**Authors**: Taiheng Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04869)  

**Abstract**: Speculative decoding lets a small drafter propose tokens that a large target model verifies without changing its output distribution. Serving systems run one drafter at budgets from three-token chains to trees of hundreds of nodes, yet drafters are trained and compared with a single number. We show that the right number depends on the budget. A single draft token is accepted with a probability set by total variation, whereas a tree of $B$ draft nodes holding the drafter's most likely prefixes accepts about $\log B/C_T(q)$ tokens, with $C_T(q)$ the drafter's cross-entropy on the target's text. We prove this rate for dependent text. The budget also picks the protocol, with sampled chains at small budgets and trees at large ones, and the protocol sets how sharp the drafter should be. We set a drafter's sharpness by raising its probabilities to a power. Across thirteen drafters in three families, the best sharpness is higher for eight-token chains than for 256-node trees. With every choice fixed before testing, a sharpness calibrated for a 256-node tree costs under 1% more target calls on an eight-node tree than recalibrating, but 3% to 7% more on an eight-token sampled chain. On three larger Qwen3 and Gemma drafters, sharpness chosen from ten calibration responses cuts the tree's target calls on held-out responses by 10% to 14% over the untempered drafter. In vLLM with a Llama-3.2-1B draft model at temperature 1.5, sampled drafting runs 1.94 times faster than autoregressive decoding and default greedy drafting runs slower. Drafters should therefore be evaluated at their serving budget and tuned for its protocol. 

---
# Does Inference-Time Reasoning Really Improve Video Understanding? 

**Authors**: Zhuohao Yu, Yu Zhou, Zhecan Wang, Rui Sun, Kai-Wei Chang, Nanyun Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.04859)  

**Abstract**: Video understanding models achieve impressive accuracy on recent benchmarks, but do these benchmarks truly measure genuine grounded understanding? We systematically investigate this question by controlling frame sampling density across VideoMME, Video-MMMU, and LVBench, pairing thinking and no-thinking modes on identical sampled frames. Our analysis identifies shortcuts in 33.33%, 41.00%, and 12.46% of questions, respectively, through world knowledge, answer-choice structure, or frame-level cues that allow models to answer correctly without engaging temporal visual evidence. Requiring temporal grounding---both correct answers and temporal localization---exposes a wide gap between answering questions and locating supporting evidence. To address these limitations, we introduce TGVMME, a temporally grounded benchmark with 1,500 questions requiring both answer correctness and temporal localization. Using TGVMME to analyze reasoning models, we find that inference-time reasoning yields small or mixed changes under sparse sampling and grows with frame sampling density across evaluated model families. On existing benchmarks, reasoning gains concentrate on detected shortcut questions in aggregate: +3.99 percentage points compared with -2.84 points on the remaining questions, a +6.83-point paired contrast with a 95% confidence interval of [+5.68, +7.98]. Finally, for Qwen3-VL on TGVMME, raising frame sampling density from 0.2 to 1 frame per second yields +19.84 answer-accuracy points, compared with +1.44 points from enabling reasoning at 1 frame per second, demonstrating the value of frame-efficient architectures and grounded video evaluation. 

---
# Beyond Artifact Fidelity: Measuring Epistemic Drift in LLM-Assisted Digital Forensics 

**Authors**: Damodar Dhital, Himal Aryal, Abishek Pokhrel, Mukesh Mani Tripathi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04853)  

**Abstract**: Large language models (LLMs) can reproduce digital-forensic artifacts while generating conclusions that exceed their evidentiary support. We characterize such changes in evidentiary status as \emph{epistemic drift}, including turning a planned action into a completed action, an unresolved question into an observed fact, or temporal proximity into causality. We propose a three-level evaluation framework separating artifact fidelity, relationship grounding, and epistemic fidelity. We assess forensic claims as Supported, Reasonable Inference, Unsupported, or Contradicted, with a separate epistemic-drift label. Using Gemini 3.6 Flash, we analyze three forensic scenarios under four prompting conditions with ten repetitions each, yielding 120 model outputs and 1,256 audited claims. All conditions achieved 100\% recall of the predefined target artifacts, but the full study contained 26 unsupported claims and 21 drift events. Schema-only one-shot prompting produced 320 supported and nine reasonable-inference claims among 329 claims, with no observed unsupported claims or drift events. The drift rates for zero-shot, content-rich one-shot, and evidence-constrained prompting were 2.28\%, 2.24\%, and 2.28\%, respectively. Explicit epistemic-status labels exposed uncertainty but did not eliminate epistemic overreach. These findings demonstrate an artifact--reasoning gap in this controlled, single-model study and motivate claim-level, evidence-grounded evaluation alongside artifact-level correctness. 

---
# Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance 

**Authors**: Anand Ramaswamy Jayshree, Ritvij Sharma, Ekansh Agrawal, Shanduojiao Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04824)  

**Abstract**: Long-running LLM agent systems reuse the same specialized subagents again and again, so a supervisor's trust in each of them is state that carries forward. Yet when a recommendation is rejected, the supervisor usually learns only that the agent was wrong. The same wrong answer can come from missing context, a failed tool, a task routed to the wrong specialist, or a genuine reasoning weakness, and each cause implies a different future. We propose a Causal Claim-to-Trust Graph that extends claim-level provenance with failure cause, persistence, scope and resolution state, and we build CausalTrustBench, a matched counterfactual benchmark (200 base tasks, 800 episodes) in which the subagent, task, wrong recommendation and rejection are held fixed and only the cause changes. Across three model families and one heterogeneous team, supervisors with outcome-only memory over-penalize resolved transient failures and under-react to persistent weakness. Cause-aware graph state lowers delegation regret and false-claim survival, and a scoped update rule driven by the true cause removes most of the calibration error (trust-calibration error 0.068 to 0.024). But the graph by itself does not consistently beat a skill-conditioned baseline, and a rule driven by LLM-inferred causes recovers only part of the gain, mainly because supervisors rarely recognize missing context. Downstream task success barely moves, so the benefit lies in oversight decisions rather than accuracy. 

---
# Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It 

**Authors**: Jay Desai, Fanyou Wu, Srinivasan H. Sengamedu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04613)  

**Abstract**: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handling or refactoring unless asked reduces mean OES by 40% across 14 models from 7 providers (13 of 14 models; median per-model reduction 43%), mostly by stopping edits to files the reference fix does not touch. Much of what it removes is unrequested test code: excluding test files, the reduction is 14%. It also cuts input tokens per task for 13 of 14 models, by up to 42%, and mean OES also falls for every model on SWE-bench Multilingual and Pro. Resolution does not change significantly in aggregate on any benchmark, and per-model effects go both ways. 

---
# A Game-Integrated On-Device Gaming Assistant 

**Authors**: Dominik Jeurissen, Ji-Eun Lee, Ram Rangan, Duygu Çakmak  

**Link**: [PDF](https://arxiv.org/pdf/2612.04595)  

**Abstract**: Strategy games layer many complex, interconnected mechanics, resulting in steep learning curves for new players. Traditional onboarding approaches can alleviate some of these learning barriers, but they are often static and expensive to maintain as the game evolves. Recent third-party game assistants aim to provide more dynamic assistance. However, they often rely on expensive vision models and tend to depend on community sources of unverified accuracy. To address these limitations, we propose an on-device game assistant that reads game state directly from the engine, draws on developer-authored documentation, and runs locally to keep query cost low. We present an agentic architecture in which a small on-device LLM iteratively plans, queries, and refines its response using two tools: a hybrid retrieval pipeline over preprocessed game data and a game state retrieval tool for querying dynamic game data. We discuss how we implemented the architecture for the turn-based portion of Total War: Pharaoh. We evaluate the resulting agent on 336 questions covering static game knowledge, game-state reasoning, multi-turn conversations, and out-of-scope guardrails and show that our full system outperforms ablations across most categories. 

---
# WikiVideoQA: Linking Videos to Encyclopedic Knowledge 

**Authors**: Marco Morini, Tobia Poppi, Sara Sarto, Florian Schiffers, Rita Cucchiara, Marcella Cornia, Lorenzo Baraldi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04507)  

**Abstract**: Many questions about real-world videos cannot be answered from their visual content alone, as they require identifying the specific entity on screen and recalling long-tail knowledge that video language models often lack. For images, this problem is typically addressed by retrieving external documents, assuming that the entity is clearly visible in a single, curated image. In videos, however, the same entity may appear only briefly, under occlusion, or across shifting viewpoints, making the localization of visual evidence about the entity an integral part of the problem. To foster research in this direction, we introduce WikiVideoQA, the first large-scale dataset for knowledge-based video question answering paired with controlled Wikipedia corpora. It contains 108.5k question--answer pairs over 15.5k video--entity pairs, filtered by a human-aligned multimodal judge and grounded in reference Wikipedia pages and supporting passages, together with two nested knowledge bases of 200k and 2M pages. Benchmarking several video language models, we show that retrieval is a more effective lever than scale, and that it enables a 9B model to surpass open models up to 40$\times$ larger. Still, current retrievers leave a large margin with respect to an oracle provided with the reference page, and their effectiveness on visually dynamic videos strongly depends on the selected input frames. 

---
# TagOut: Safely Restricting Agent Tools Without Over-Refusal or False Promises 

**Authors**: Sudhanshu Jaiswal  

**Link**: [PDF](https://arxiv.org/pdf/2612.04470)  

**Abstract**: AI agents often run in restricted sessions where some tools must stay off, like a temporary chat without memory or a read-only mode. Banning an attached tool in the prompt often causes models to refuse harmless requests or call it anyway. Silently hiding the tool leaves the model unaware of the limit, so it may confidently promise actions it cannot perform. We introduce TagOut, a training-free defense that enforces a single allowed-tool list at runtime while updating what the model sees. It drops restricted tool definitions and adds a brief redirect notice explaining what is unavailable and how to help instead. Across three agent domains, TagOut executes zero restricted calls and eliminates false promises. Compared with prompt bans, it turns dead ends into helpful responses and lowers OR-Bench-Hard false refusals even below an unrestricted agent. 

---
# ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments 

**Authors**: Yingpeng Ma, Yifei Leng, Yixin Huang, Yurun Chen, Chiyu Song, Shudong Liu, Jianing Zhao, Pu Shi, Xinyi Yang, Yafu Li, Jianhao Yan, Yun Luo, Dehan Kong, Derek F. Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.04464)  

**Abstract**: Can an agent carry out a full day of organizational work correctly without supervision? Such work requires an agent to infer obligations, reprioritize ongoing work as conditions change, and coordinate with colleagues under time constraints. Existing agent benchmarks provide limited evidence of whether agents can reliably fulfill organizational responsibilities under these combined demands. We introduce ORGWorld, a benchmark of 56 simulated company environments, each a full nine-hour workday built around nine business systems, a company handbook, and 15 simulated colleagues. Each workday combines routine operational responsibilities with a cross-department project whose subtasks only colleagues can complete, requiring agents to carry company procedures through dependent steps and maintain progress across responsibilities as new events arrive. We combine expert review and solvability checks with programmatic verification of business outcomes, prohibited actions, and temporal constraints. A workday is solved only when all required responsibilities are completed and no prohibited action occurs. Across 18 frontier models, Claude Fable 5.2 solves 69.6% of workdays and Gemini 4 Carbon solves 55.4%, while 13 models remain below 20%. These results reveal a substantial gap between current frontier agents and the reliability required to carry out organizational work autonomously. 

---
# CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms 

**Authors**: Anaant Raj, Ayush Raj, Lin-Chiun Wang, David M. Chan, Serina Chang, Taranveer Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.04410)  

**Abstract**: To model populations more holistically, we introduce CROPS, a cross-platform simulation dataset that links what 29 professional groups say, and how they say it, across four platforms: LinkedIn, Reddit, X, and Quora. CROPS contains 4.46M posts covering ~4,500 topics. Using CROPS, we examine how the same group's behavior differs across platforms through different behavioral lenses and platform dynamics. We further explore a benefit of cross-platform modeling: the opportunity to learn how behaviors transfer across platforms, so that, given a group's behavior on a source platform, a simulator can generate its behavior on an unobserved target platform. Using CROPS, we benchmark a series of LLM methods on this cross-platform task, showing that the strongest method generates posts 70% closer to the target platform's posts than the original source posts are. 

---
# MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression 

**Authors**: Denis Makhov, Magauiya Zhussip, Stamatis Lefkimmiatis  

**Link**: [PDF](https://arxiv.org/pdf/2612.04379)  

**Abstract**: Sparse dictionary learning has shown advantages over SVD-based compression by providing a more flexible weight representation, yet loss-aware formulations have remained largely confined to low-rank methods. We introduce $\mathbf{MORS}$, a loss-aware sparse dictionary learning framework that incorporates second-order information from a Kronecker-factored empirical Fisher approximation into both the factorization objective and compression allocation. MORS optimizes the factorization directly in the original weight domain while constraining the dictionary to be orthogonal under the activation-side curvature metric. The general formulation supports full output-side curvature, while a diagonal surrogate decouples sparse support selection and admits efficient closed-form updates. Across diverse model families and compression ratios, MORS consistently outperforms strong SVD-based baselines, establishing loss-aware sparse dictionary compression as a competitive alternative to low-rank factorization. 

---
# Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design 

**Authors**: Meet Mehta  

**Link**: [PDF](https://arxiv.org/pdf/2612.04366)  

**Abstract**: Large language models (LLMs) play textbook games well, but a model can reach the textbook answer in two ways: by deriving it from the rules, or by recognising a famous game and recalling its answer. We separate the two with isomorphic twins. Each question is asked in its standard wording and in disguised wordings with identical numbers, rules and information but no game vocabulary, and every answer is paired with a competence check in the same wording. In four pre-registered studies, four models from four developers answer 20,368 questions about a Vickrey auction, a Cournot duopoly, a finitely repeated prisoner's dilemma and a public goods game. The answer differs by model. Two models solve a Cournot game they no longer recognise and are not fooled by traps that make the textbook answer wrong. A third loses the equilibrium step by step as recognition falls, and gives the textbook answer about five times as often in its standard wording. A fourth loses it as soon as the game's familiar vocabulary goes. In the prisoner's dilemma, recognition retrieves a script of cooperation rather than the equilibrium, and logit quantal response equilibrium (QRE) fails pre-registered calibration for every model. We then derive mechanisms for QRE agents, including a closed-form cooperation subsidy, and prove a ceiling: below the subsidy's halfway point, no regular QRE produces cooperation above one half, at any precision. In a pre-registered test, the subsidy derived from fitted QRE reaches its target in every model but overpays by up to twenty times, and classical theory predicts the response better. The low fitted precision reflected cooperation that QRE cannot represent, not insensitivity to incentives. 

---
