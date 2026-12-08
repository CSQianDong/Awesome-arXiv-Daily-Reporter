# MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding 

**Authors**: Amir Aghdam, Shawn Bonk, Mahdi Alizadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.11687)  

**Abstract**: Procedure coding turns each operative note into Current Procedural Terminology (CPT) codes that determine reimbursement and compliance, so every code must follow from documented facts and obey interacting billing rules that change every year. We present MedNav, which grounds large language model (LLM) reasoning in an executable knowledge graph compiled from coding guidelines. The LLM acts as an agent that can only navigate the graph through tools, quoting the note for each fact it records; a deterministic executor selects the codes, enforces every encoded rule, and asks the surgeon a targeted question wherever a deciding fact remains unresolved. A clinical workspace shows coders the navigation path as a reviewable reasoning trace and lets surgeons answer questions with one tap; the graph works with any compatible LLM without fine-tuning. On 1,965 real operative notes from Jefferson Health neurosurgery, with four open-weight models served on-premise, MedNav improves micro-F1 over retrieval augmentation by 3.9 to 25.0 points, reaching 74.6, with no NCCI, add-on, or unit-limit violations, and once an oracle answers its questions from the billed codes, its output includes every billed code for up to 71% of notes. MedNav is open source and planned for deployment at Jefferson Health. 

---
# SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi 

**Authors**: Mubashir Ali Jamali, Danish Mahdi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11651)  

**Abstract**: SindhiLLM adapts TinyLlama-1.1B to Sindhi through continued pretraining, or CPT, on text from 3.91 million rows and supervised fine-tuning, or SFT, on 155,136 instructions. Both used low-rank adaptation and a rebuilt 42,681-entry vocabulary. From pretrained TinyLlama to SFT, classifiers fitted to frozen representations improved from 0.8605 to 0.9298 macro F1 for news and from 0.7066 to 0.7988 for sentiment, mostly by CPT. The natural language inference probe remained below baseline. Under prompting, the SFT checkpoint scored 0.1455 macro F1 for news and zero for sentiment and inference. Factual question answering reached 0.2406 token F1 with zero exact matches. Translation and transliteration reached 7.61 and 8.09 chrF++. Source overlap limits interpretation of news perplexity, sentiment and factual answers. HellaSwag normalized accuracy fell from 60.7% to 28.9% after CPT. The tokenizer's role in this decline remains unresolved. On 200 Sindhi documents, Original averaged 5.20 tokens per word and Rebuilt 1.22. Rebuilt preserved one original ID. Evaluated without model training, the equally large Append-only vocabulary preserved all 32,000 original IDs and used 13.6% fewer tokens than Original on average across 300 Sindhi excerpts. 

---
# Many Benign Errors are Better than A Few Severe Ones: Evaluating Hallucination Severity 

**Authors**: Sanjana Ramprasad, Pranav Mani, Chenhao Tan, Byron C. Wallace, Elisa Ferracane  

**Link**: [PDF](https://arxiv.org/pdf/2612.11636)  

**Abstract**: Prior work on evaluating factuality in summarization has largely treated hallucinations as binary property, where content is either supported by the reference or it is not. However, modern LLMs increasingly generate summaries that go beyond the literal source, including inferences and implicatures that are only partially grounded in it. The factual severity of such content can vary widely---from benign reasonable inferences to consequential distortions, and a binary label cannot distinguish between the two. We therefore propose a framework for quantifying hallucination severity along two interpretable dimensions: implausibility (how unreasonable a span is given the source or general knowledge) and impact (its potential to mislead or cause harm if assumed true). Applying this framework to obtain annotations on model generations across domains, we find that many hallucinations are both plausible and benign, indicating that not all hallucinations are harmful. We further show that severity-aware evaluation can lead to different model rankings by favoring models that generate benign hallucinations over those producing more detrimental errors, a distinction that conventional evaluation settings fail to capture. Finally, we evaluate LLMs as judges both in detecting hallucinations and rating their severity. While LLM span detection is weak in absolute terms, their severity ratings moderately align with human judgments, suggesting they could assist with fine-grained span annotations. Using our severity framework, we further diagnose failure modes in hallucination detection: LLMs detect egregious errors more reliably than plausible errors, even when the latter are high-impact. Together, these findings argue for a shift toward severity-aware factuality evaluation. We release our dataset publicly (this https URL) 

---
# The Decodability Assessment Benchmark: Can Language Models Identify the Words a Learner Cannot Yet Read? 

**Authors**: Moritz Boos, Elena Mwangi, Suzin You, Maxime Lelièvre, Justin Vasselli, Tobias Murray, Eric Dodge, Oliver G. B. Garrod  

**Link**: [PDF](https://arxiv.org/pdf/2612.11601)  

**Abstract**: Early literacy depends on children reading text they can sound out using what they have been taught. Text like this is called decodable. It is abundant in English but scarce in Kiswahili and many other languages used in low- and middle-income countries. Generating decodable text with AI requires a model to judge, for a given learner, which words that learner can and cannot yet decode. The Decodability Assessment benchmark measures this capability. Each benchmark item pairs a text with a learner's knowledge profile, and the model must list every word in the text that the learner cannot yet decode. The correct answers come from a deterministic decodability tool that encodes rules developed with foundational literacy experts, created to align with existing scope and sequence resources for each language.
We evaluated models on 991 English and 1,000 Kiswahili items and report the 45 English and 49 Kiswahili models. We score models by adjusted balanced accuracy (0 = chance, 100 = perfect). The ten best cloud models score between 94.5 and 98.8 in English and between 94.2 and 96.3 in Kiswahili. Models small enough to run on a phone or tablet score at most 35.3 in English and 43.4 in Kiswahili, and most score below 15. The best cloud models are well calibrated to how many words in a text are non-decodable. Mobile and tablet models fail broadly: across difficulty levels, word lengths, and word types, they cannot reliably separate non-decodable from decodable words. 

---
# Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support 

**Authors**: Qi Chen, Dexi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11526)  

**Abstract**: Retrieval-augmented generation can leverage historical support cases for emotional-support response generation. Yet semantic similarity between complete cases is only an indirect retrieval objective: event and topic overlap may dominate without explicitly ensuring that the retrieved case addresses the same cognitive problem. We propose Co-RAG for cases with identifiable cognitive distortions. Rather than adding labels to complete cases, Co-RAG redefines each retrievable entry as a fine-grained cognitive-distortion unit linked by source evidence to ordered support-strategy sequences from human responses. For a new post, it identifies such units, retrieves aligned entries, and uses their sequences as optional organizational guidance. On PsyQA, Co-RAG outperforms direct generation, Naive-RAG, and LightRAG in automatic evaluation and obtains the best overall-quality mean rank in blinded evaluation. Transfer experiments on English ESConv and Chinese SMILEChat show the most consistent gains when sufficient dialogue context is available, without task-specific fine-tuning of the response generator. 

---
# Latent Depth Recursion Reveals Post-Training Dynamics in Multimodal LLMs 

**Authors**: Sanghwan Kim, Kristiyan Sakalyan, Leo Schwinn, Quentin Bouniot, Zeynep Akata  

**Link**: [PDF](https://arxiv.org/pdf/2612.11435)  

**Abstract**: Recent work has shown that frozen large language models (LLMs) can correct their own predictions by re-executing a block of their own layers. Prior methods exploit this recursive structure at inference time, either by searching for the right block to repeat or by training a router to select one. These evaluations target pretrained or instruction-tuned LLMs, whereas deployed models undergo a longer training pipeline that adds multimodal continual pretraining, supervised fine-tuning, and reinforcement learning. We investigate whether the recursive structure that these methods rely on survives this pipeline. We measure a recursion budget, the fraction of instances that the default forward pass gets wrong but some recursion route gets right, by exhaustively evaluating every route in a small, closed recursion family. Tracking it across the training stages of several LLM and multimodal LLM (MLLM) families, we find that the budget is large in pretrained models and shrinks along the pipeline, and what remains becomes harder to reach. Test-time routing methods that improve the pretrained LLM give little or no gain after post-training. One reason is that post-training has already internalized part of the recursive structure into the default forward pass. On instances it newly solves, we find its hidden-state updates align with the best recursion route more than with null routes. Instead of recovering recursion at test time, we thus propose recursion-aware post-training, which adds a fixed per-category recursion route to the training forward pass as an inductive bias. At the same parameter count, it outperforms standard GSPO in reasoning and perception categories, though it requires one model per category and the category at inference. 

---
# VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments 

**Authors**: Tiancheng Zhao, Peng Liu, Yibo Ma, Chunxin Fang, Kyusong Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.11416)  

**Abstract**: Multimodal agents operating in digital and physical environments must repeatedly choose among alternatives grounded in the current observation, from interface elements on a screen to feasible robot trajectories. We introduce VLX-Decide, a System 1 decision model that maps an instruction and multimodal context to a probability distribution over supplied candidates in a single forward pass. VLX-Decide introduces a Mixture of Readouts (MoR) that combines answer-code prediction with a learned gate for matching the query to each candidate's representation. We train 2B and 27B models using recursive self-improvement (RSI), with recurring evaluation errors guiding successive training runs. In a controlled three-seed text study, MoR improves in-domain accuracy by 1.0 percentage point overall and by 4.1 points on questions with ten or more candidates. Over successive RSI rounds, the 2B model improves from 35.3 to 64.5 on the public Decision Index text track. We also introduce the Multimodal Agent Decision Index (MADI), a held-out benchmark of 4,400 image and video decisions spanning six grounded capabilities. VLX-Decide-27B leads all 29 baselines across all six capabilities, achieving a MADI score of 85.9. VLX-Decide-2B scores 80.4, exceeding the strongest baseline, a 27B model, by 9.2 points. 

---
# SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance 

**Authors**: Heeseung Yun, Sehun Lee, Tony Woo, Yoonji Nam, Sung-Feng Huang, Chao-Han Huck Yang, Gunhee Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.11378)  

**Abstract**: Multi-party spoken communication pervades daily life, yet even attentive participants routinely lose track of who said what, miss a turn, or struggle to recall something said minutes earlier. As always-on wearables become commonplace, an assistant that listens alongside the user could ease this everyday friction. We introduce Situated Communication Assistance: on-demand support for users immersed in ongoing multi-party conversations, grounded in the same egocentric acoustic scenes they perceive. We identify three core abilities in realizing this capability: producing a Rich Situated Transcription (RST) of who said what, when, and where; comprehending the conversation holistically; and answering user queries while the conversation is unfolding. To address the persistent data scarcity in this regime, we build SitCom, a multi-party spoken dialogue corpus more than an order of magnitude larger than the largest prior multi-party corpus, pairing 15.8k hours of synthesized data with 144 hours of real recordings, standardized under a unified RST schema. The synthesis pipeline generates group-structured scripts with persona-grounded speech and behaviors, and renders them in 3D scenes through a directional simulator with head-and-torso radiation. Using this corpus, we construct SitCom-Bench, a fully human-validated question answering benchmark of 4.2k items spanning seven comprehension and four in-the-moment query subtypes. Experiments show that combining synthetic and real data improves aggregate diarization and self-identification, and that in-the-moment querying remains hard even for frontier models, pointing to it as an open challenge distinct from post-hoc comprehension. 

---
# Callboard: Agent-Assisted Venue Recommendation, Publication Planning and Deadline Tracking 

**Authors**: Fabian Lukassen, Christoph Weisser  

**Link**: [PDF](https://arxiv.org/pdf/2612.11364)  

**Abstract**: Researchers choose publication venues, plan fallback options and track submission deadlines by hand, often before the dates of the next edition are announced. Callboard is an open-source web application that supports all three steps. Researchers describe their work, upload a draft or paste a paper link, and see the journals and conferences where similar recent papers appeared. For a specific manuscript, a project workspace estimates the probability of acceptance at each candidate outlet with a Bayesian credible interval. The workspace compares venue reputation, deadlines and review duration, and builds sequential submission plans with an in-app agent that uses a large language model (LLM). Researchers follow chosen venues on a personal board and receive upcoming conference deadlines in an iCalendar feed. A shared catalogue stores each key date as confirmed or estimated. A deterministic rule projects the next cycle of a conference, and an LLM agent in the background checks official pages and logs every change publicly. The code is available under the MIT licence at this https URL. 

---
# cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding 

**Authors**: Qi He, Yiyang Fang, Minghao Liu, Guanyu Jiang, Zhennan Shen, James Kwok, Yi R. Fung  

**Link**: [PDF](https://arxiv.org/pdf/2612.11346)  

**Abstract**: Causal diffusion language models (DLMs) combine the parallel decoding of diffusion with the tractability of autoregressive models. However, existing practice largely inherits its decoding order and reinforcement learning (RL) objective from bidirectional DLMs, leaving principles specific to the causal setting underexplored. We show that the confidence-based arbitrary order adopted from bidirectional DLMs is harmful, as it lets the model commit leap tokens before the context on their left is decided, and it lowers accuracy, exploration capability and decoding speed at inference. Decoding in the sequential order, in which every pass commits a contiguous run of tokens, removes leap tokens while keeping parallel commits and raises average code accuracy from 53.7% to 63.9%. We further show that under this contiguous parallel decoding the likelihood of a decoding trajectory can be computed exactly in a single forward pass, and propose Exact Likelihood Policy Optimization (ELPO), which optimizes the parallel decoding policy that is executed at inference. ELPO outperforms all baselines on math and code benchmarks across different backbones, exceeding the strongest baseline by up to 13.4 points in average accuracy, and it remains the most accurate method when all methods are decoded at the same speed. Together, contiguous parallel decoding and ELPO form cd1, a unified framework for decoding and reinforcing causal DLMs. Our code is publicly available at this https URL. 

---
# Less Is More: Generating High-Impact Essay Feedback via Ranked LLM Revisions 

**Authors**: Maja Stahl, Leon Biermann, Henning Wachsmuth  

**Link**: [PDF](https://arxiv.org/pdf/2612.11256)  

**Abstract**: Large language models can generate individualized feedback on essays, but simple prompting often yields overwhelming, unprioritized advice that students struggle to act on, thereby limiting the feedback's impact. Acknowledging that students have limited bandwidth for extensive revisions, we propose a multi-step generation approach that produces high-impact feedback by ``reverse-engineering'' targeted essay revisions: Rather than generating feedback directly, our approach first performs a structured essay analysis across 15 quality criteria to identify distinct quality issues, which then guide the generation of issue-specific candidate revisions. We rank these revisions using an objective that maximizes predicted quality improvement while minimizing textual edits, thereby isolating the highest-impact changes. We then synthesize the final feedback by deriving it from the textual differences between the original essay and its best-ranked revision. Evaluations using both LLM-simulated student revisions and human annotation demonstrate that our approach generates helpful, prioritized, and manageable feedback that outperforms baselines that generate feedback directly. 

---
# OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech 

**Authors**: Mykhailo Shtopko, Ihor Stepanov, Dmytro Vodianytskyi, Oleksandr Lukashov  

**Link**: [PDF](https://arxiv.org/pdf/2612.11176)  

**Abstract**: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2), 1.2 points below the teacher's public results, reaches 91.5% of the teacher on the English non-OCR tasks of MIEB with 2.7x fewer active parameters per image, and comes within 1.2 points of it on the English speech tasks of MAEB. The 4-layer OmniDeBERTa-100M-A30M-Embedder, with 30M active parameters, keeps 96.7% of the teacher's MTEB score. OmniDeBERTa-300M-A115M-Base transcribes LibriSpeech with 3.6% and 7.3% WER on test-clean and test-other, close to Whisper this http URL, and reaches 79.0 CIDEr zero-shot on NoCaps with selection among six candidates. All Embedders share the teacher's vector space and, on GPU with our fused kernels, encode images and speech 4-18x faster than the teacher. 

---
# Where, When, and How to Steer Diffusion Language Models 

**Authors**: Simone Petruzzi, Maximo Rulli, Asia Beatrice Uboldi, André F. T. Martins, Simone Scardapane, Giuseppe Attanasio  

**Link**: [PDF](https://arxiv.org/pdf/2612.11158)  

**Abstract**: Activation steering edits language model generations without additional training. Compared to autoregressive models, diffusion language models (DLMs) work by unmasking tokens over multiple denoising steps; thus, steering algorithms require simultaneously choosing where to intervene (prompt, committed, or masked tokens), when (at which denoising step), and how (in what direction and with what magnitude). Prior work either fixes these choices by design, tests them in isolation, or evaluates methods under different protocols, leaving it open which choice most affects performance. We study all three systematically. We adapt contextual linear activation steering (CLAS) to DLMs, learning steering strength from hidden states via masked denoising, with one recipe per task, model, and region, so regions and schedules compare without retuning. On two DLM families and four tasks, prompt tokens carry most of the effect. The strength is flat along denoising: reading after part of the response is committed suffices. The learned strength matches or beats a constant tuned by grid search. The resulting configuration matches or outperforms three published methods in most conditions. 

---
# Morpheme Boundary Marker Placement in Korean-English Neural Machine Translation 

**Authors**: Jimin Ha, Sumin An, Heeyoul Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11146)  

**Abstract**: Segmenting Korean words into morphemes before applying Byte Pair Encoding (BPE) has been shown to benefit neural machine translation (NMT), but how the resulting morpheme boundaries should be represented in the token sequence has received relatively little attention. We investigate this question by attaching a boundary marker (##) either to the morpheme that follows a boundary (Pre##) or to the one that precedes it (Post##), and contrast these strategies with two marking conventions for BPE boundaries. Using Transformer-based NMT models trained on approximately 1.6 million Korean-English sentence pairs, we observe BLEU differences of at most 0.24 points between the two BPE marking conventions, whereas Pre##+BPE outperforms Post##+BPE by 3.38 BLEU points on Korean-to-English test data. Pre##+BPE achieves the highest observed BLEU scores in both translation directions, with 24.1% fewer duplicated vocabulary entries and 1.5% fewer training tokens than Post##+BPE. These findings suggest that prefix marking may reduce boundary-induced fragmentation of lexical representations in Korean and highlight the importance of boundary representation in morphology-aware tokenization. 

---
# TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning 

**Authors**: Kaiyuan Tian, Linbo Qiao, Gongqingjian Jiang, Baihui Liu, Yifu Gao, Shanshan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.11042)  

**Abstract**: Task-specific fine-tuning improves the practical utility of large language models, but training on the full task dataset can be computationally expensive. Data selection aims to reduce this cost while preserving downstream performance by selecting a compact training subset. However, existing methods often rely on costly procedures, whose overhead can offset or even exceed the savings from reduced fine-tuning. To reduce selection overhead while preserving the benefits of data selection, we introduce TAIL, an efficient task-specific fine-tuning data selection framework based on **T**oken-level **A**ttention-guided **I**n-context **L**earning. TAIL scores each candidate sample by comparing the target model's teacher-forced log-likelihood of a query response with and without the candidate as a demonstration. This forward-only comparison utilizes in-context learning as a probe to provide a lightweight token-level utility signal. Since response tokens differ in their dependence on the candidate demonstration and informativeness, TAIL further aggregates token-level utilities with attention-guided weights, emphasizing response tokens that attend more strongly to the candidate demonstration. Extensive experiments across various settings show that TAIL improves or matches downstream performance compared with state-of-the-art baselines. TAIL also substantially improves selection efficiency, achieving a 7.16$\times$ speedup in data selection and reducing peak GPU memory usage by 51.45\% in a representative setting. 

---
# PaperAvocado: Text-to-SVG Generation for Academic Illustrations 

**Authors**: MarkX Qian, Biao Wu, Yiran Wang, Junfeng Yan, Jin Jiang, Meng Fang, Wenhao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11037)  

**Abstract**: Academic methodology diagrams are widely used to illustrate model architectures and algorithmic workflows. However, existing generation methods often rely on raster images and iterative visual refinement, limiting editability and increasing inference costs. Although autoregressive models can generate SVG code directly, predicting graphical elements in a flat coordinate space often leads to overlapping modules, misplaced text, and disconnected arrows. In this paper, we introduce PaperAvocado, a framework for single-pass generation of editable academic diagrams from methodology descriptions. PaperAvocado combines a Port-Contracted Container-Tree representation with Dual-Channel Spatial Reinforcement Learning from Self-Distillation (Spatial RLSD). Specifically, the hierarchical representation organizes diagram elements using local coordinates and symbolic ports, while Spatial RLSD incorporates topological contracts and browser-based geometric diagnostics to improve spatial consistency during training. We construct Text2SVG-11K, containing 11,511 methodology-to-SVG pairs, and Text2SVG-Bench, a benchmark of 500 academic diagrams. Experiments on Text2SVG-Bench and PaperBananaBench show that PaperAvocado achieves Overall scores of 94.35 and 65.8, respectively, outperforming existing academic diagram generation baselines. Our model also achieves 98.4% Non-Overlap and 100.0% Port Attachment, with a single-pass generation latency of 1.20 seconds. These results demonstrate the effectiveness of combining hierarchical representations with spatial self-distillation for editable academic diagram generation. 

---
# Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It 

**Authors**: Haoyu Wang, Zhiyu Yang, Zhen Wang, Hanqing Wang, Kaichen Huang, Shuo Wang, Bo An  

**Link**: [PDF](https://arxiv.org/pdf/2612.11030)  

**Abstract**: Language agents are now given work that runs far longer than one context window. Such work depends on state, what has been received, decided and promised so far, and agent systems hold it by compacting the context and by letting the agent write files. Whether held state stays correct is hard to study: in existing long-horizon benchmarks a failure may come from a hard step or from wrong state, and worlds that react to the agent leave no matched runs to compare. We present Vendor Onboarding, a scalable, controllable testbed in which every step is easy on its own, the amount of state is set by parameters, and a fixed stream of events gives every action a reference. Evaluating four frontier models in four agent harnesses, we find two failure patterns: one model misses required actions as its context grows, and the others act on wrong values, some from records and programs they wrote themselves. Controlled interventions show that compaction ends the first pattern but leaves the second, and that an agent follows its own record even after the record is silently edited. These results indicate that harnesses should check the state an agent holds against its source, not only preserve it. 

---
# Optimizing LLM Personas for the Two-Agent Divergent Association Task 

**Authors**: Hiroya Makino, Hiroyuki Sakai  

**Link**: [PDF](https://arxiv.org/pdf/2612.11008)  

**Abstract**: Effective persona assignment in multi-agent LLMs remains unclear, especially for creativity tasks. We study this question using a two-agent setting for the Divergent Association Task (DAT), in which two LLM agents interact over two rounds and the final response is scored. We search all 1,024 pairs of binary Big Five personas with Gemma 4 26B A4B using an adaptive best-arm identification race. The race identified 18 high-scoring candidates, in 17 of which the second agent had the same persona: extroverted, antagonistic, conscientious, emotionally stable, and open to experience. The identified candidates also scored significantly higher than the rejected candidates on Qwen3.6-35B-A3B and Claude Opus 5, the two most persona-sensitive among five additional LLMs. 

---
# AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue 

**Authors**: Yijing Chen, Shaojie Zhang, Kaipeng Huang, Wenhui Tan, Ruoceng Zhang, Xin Cheng, Kaisi Guan, Pei Fu, Jian Luan, Ruihua Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.11004)  

**Abstract**: Natural human-AI interaction in real-world settings is inherently audio-visual and full-duplex: whether speaking or silent, an assistant must continuously integrate incoming audio and visual streams to determine when to change its behavior and when to preserve it. However, existing benchmarks capture only partial interaction dynamics and lack a unified evaluation of both behavioral change and preservation across assistant states and cue modalities. To address this gap, we introduce AV-DuplexBench, a unified benchmark for full-duplex audio-visual interaction. AV-DuplexBench organizes interactions along three orthogonal dimensions: assistant state (speaking vs. silent), cue modality (audio vs. visual), and expected behavior (change vs. preserve), forming a 2x2x2 taxonomy. These eight combinations are further instantiated into nine interaction tasks across 845 curated audio-video clips. Across these tasks, our benchmark employs task-specific metrics to evaluate whether an assistant appropriately changes or preserves its behavior, and aggregates paired change-and-preservation performance via harmonic means into an overall interaction score. Comprehensive evaluations of existing real-time audio-visual interaction systems reveal substantial performance gaps: current models struggle to ground interaction decisions in continuous visual streams, especially while they are speaking, and fail to balance timely behavior change with robust behavior preservation. We hope AV-DuplexBench facilitates the development of more natural and capable full-duplex audio-visual interaction assistants. 

---
# Echo Distillation: Language Model Self-Improvement with Repeated Teacher Prompts 

**Authors**: Deniz Özcan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10980)  

**Abstract**: Repeating a prompt can improve a language model's predictions, at the cost of a longer input at inference. We test whether a frozen model's predictions under prompt repetition provide better fine-tuning targets for a student that receives a single copy. Echo Distillation uses the same checkpoint as a frozen teacher and as the starting point for a LoRA student. The teacher sees two copies of each training prompt, while the student sees one copy during both fine-tuning and evaluation. A matched student learns from targets generated by the same teacher with one copy. On Qwen3.5-4B, Echo improves exact match by 6.8--12.6 percentage points over this control across five synthetic list retrieval tests. The NameIndex gains replicate on two additional checkpoints. Using 1,536 arithmetic questions written and answered by the same model, Echo raises shortanswer accuracy over the frozen single-copy checkpoint from 60.40% to 65.60% on SVAMP and from 23.67% to 37.89% on MultiArith. The corresponding gains over the matched student are 4.93 and 13.94 points. On standard five-shot GSM8K, Echo shows no clear advantage over the control with either GSM8K or ASDiv training questions. Some non-arithmetic comparisons favor the control. Prompt repetition can support taskspecific self-improvement while preserving the original input at deployment. Its value depends on the task and evaluation protocol. 

---
# From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training 

**Authors**: Tiberiu Boros, Radu Chivereanu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10975)  

**Abstract**: This paper revisits raw text processing to Universal Dependencies (UD) by evaluating DeBERTa-v3-large combined with parameter-efficient fine-tuning (PEFT). We implement an end-to-end pipeline, featuring a custom tokenizer, POS tagger, lemmatizer, and a biaffine dependency parser-enhanced by adapter modules. We investigate two core questions: (1) how effectively DeBERTa-v3-large performs with adapters on monolingual UD treebanks, and (2) whether adapter-based tuning enables unconditioned, fully automated language identification and cross-lingual annotation. While frameworks like Trankit lack DeBERTa-v3 integration and systems like Udify rely on full parameter fine-tuning, our modular architecture isolates task- and language-specific representations within frozen base models. Empirical results on UD benchmarks show that adapter-tuned DeBERTa-v3-large yields strong monolingual accuracy across all processing stages while providing an efficient, scalable structure for multilingual transfer. 

---
# Unlocking Native Fine-Grained Controllability for Token-Efficient Reasoning in LLMs and MLLMs 

**Authors**: Weiyang Huang, Xuefeng Bai, Kehai Chen, Yibin Chen, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10965)  

**Abstract**: Reasoning difficulty varies across tasks and evolves during problem solving, yet LLMs and MLLMs typically offer only coarse, preset modes, with finer-grained control often incurring additional post-training or supervision-construction costs. In this work, we reveal and harness native fine-grained controllability in existing models for token-efficient reasoning. Specifically, we find that a pre-inserted reasoning-termination boundary shapes subsequent reasoning behavior, and that selectively masking the model's attention to this boundary enables explicit, fine-grained adjustment of reasoning effort without parameter updates. This controllability is observed in LLMs and MLLMs across multiple model scales, including both full-attention and hybrid-attention architectures. Building on these findings, we establish an explicit reasoning-effort control interface, on which we build uncertainty-driven, step-level effort allocation at test time and structured effort-diverse rollout sampling for reinforcement learning. Experiments across 13 model configurations and 8 benchmarks show up to 77.6% fewer tokens than native thinking, with mean relative token reductions of 32.9% and 35.4% and accuracy gains of 2.3 and 0.4 percentage points in textual and multimodal reasoning, respectively. Our rollout strategy further improves AIME24/25 accuracy by 1.7 percentage points on average over existing RL baselines while generating fewer tokens. Our code is available at this https URL . 

---
# JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets 

**Authors**: Chao Li, Yong Guan, Yingying Yu, Zhiyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10937)  

**Abstract**: LLM judges that label items in place of human annotators are usually weighted equally, or by their accuracy on a few hand-labeled items. We cast judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level. We propose JudgeFolio, to our knowledge the first method that selects and weights LLM judges by maximizing the Sharpe ratio of this portfolio, whose denominator grows when judges err together. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. The skill prior transfers only the part of a judge's historical accuracy not explained by agreement with the judges' majority vote; the correlation prior is the average correlation of judge returns. Both carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from first moments. With 30 frontier LLM judges, 197 training tasks, and 35 test tasks from 32 new data sources, the median Sharpe gain of both versions over equal weights, one-coin, the best single judge, and Dawid-Skene is positive at every labeling budget, and significant except against one-coin (JudgeFolio-1 significant at 17 of 19, JudgeFolio at 5). With 100 labeled items, JudgeFolio lowers the weighted-majority error rate by 11.5% relative to equal weights. Its aggregated labels then rank models at a Kendall correlation of 0.639 with the true ranking, against 0.310 for equal weights. JudgeFolio-1 matches one-coin in median Sharpe at 5, 10, and 20 labeled items with 38-43% fewer labels. With up to 50 labeled items the two versions are close; with 200 or more, JudgeFolio is significantly higher. 

---
# MemMESC: An Emotional Schema Memory Framework for Multimodal Emotional Support Conversation 

**Authors**: Bojun Jin, Geng Tu, Taiyu Niu, Yang Sun, Qianlong Wang, Ruifeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10920)  

**Abstract**: Multimodal Emotional Support Conversation (MESC) aims to alleviate emotional issues by generating supportive and context-aware responses tailored to the client. Cognitive schema theory suggests that emotional issues are usually shaped by influential past events, significant people, and their interactions, which are gradually revealed throughout long-term conversation histories. However, existing methods typically generate responses based on current or short-term contexts, neglecting the client's long-term historical information. Furthermore, existing dialogue memory frameworks are primarily designed for general open-domain conversations, failing to capture these emotionally influential factors essential for effective MESC. To address these issues, we propose MemMESC, a novel emotional schema memory framework for MESC. We maintain a dynamic emotional schema memory bank (ESM) that organizes the client profile, important relationships, influential events, and their interactions within a coherent network. An ESM manager is trained to select appropriate ESM management skills, acting as guides for LLMs to generate schema-editing actions to update memories. An ESM management optimization module is further introduced to optimize the ESM manager and continuously evolve those ESM management skills, enhancing the system's ESM management capabilities. By retrieving relevant memories from the ESM, the system can produce more context-aware, tailored, and emotionally supportive responses. Extensive experiments on the MESC dataset demonstrate that MemMESC outperforms various baselines, validating its effectiveness. 

---
# Adapting Sinhala Moderation to New Writers: A Matched-Writing Benchmark at a Fixed Human-Review Budget 

**Authors**: Umesh Tharuka Malaviarachchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.10911)  

**Abstract**: Sinhala moderation systems must handle native script, Romanized Sinhala (Singlish), and Sinhala-English mixed writing. We study targeted personal harassment using three authored collections with 230 scenarios and 690 messages. Each scenario was submitted in three intended writing forms. A character n-gram classifier attained 73/75 correct decisions (97.3%) on a grouped pilot test. IndicGuard and MrGuard-3B attained 42/75 (56.0%) and 35/75 (46.7%) under a mapping from their broader safety policies to the local labels. The unchanged character classifier attained 94/150 (62.7%) on a separate collection from new writers. In the frozen four-writer evaluation, adding 72 labeled examples from earlier writers reduced harmful messages automatically allowed from 30/120 to 0/120 when each character classifier routed 24 of 240 messages to review. Safe messages automatically blocked fell from 9/120 to 5/120, with an exploratory interval that included zero. An XLM-R comparison added after the original evaluation produced 96/120 missed harms before adaptation and 66/120 afterward at the same budget. These results describe transfer and adaptation on one authored evaluation set. 

---
# Beyond Voice Activity: Robust Turn-Taking Prediction for Full-Duplex Speech Interaction with Real User Conversations 

**Authors**: Heyang Liu, Maomin Zhou, Ziyang Cheng, Shoukui Xu, Pengcheng Zhu, Hongyuan Liu, Zhenjie Liu, Bao Xiao, Zhihang Sun, Yujie Yang, Xiquan Zhu, Maoqing Liu, Yuke Li, Hongwei Hu, Yinan Wu, Ronghua Wu, Qunshan Gu, Yu Wang, Yanfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10891)  

**Abstract**: Seamless speech interaction requires determining whether a model should listen or take over based on the user's dialogue content and speech clues. A plug-and-play streaming state prediction module enables full-duplex speech interaction while preserving the intelligent capabilities. However, our evaluation on real user recordings reveals an excessive reliance on acoustic cues and mismatch with conversational norms, resulting in severe deterioration in real-world applications. To address this limitation, we propose RoCS-Turn, a prediction model that integrates user dialogue context with current acoustic features to enable effective dialogue state prediction. Through careful data collection and causality-aware interaction-state annotation, we establish a pipeline for producing training data from real-world interactions. For accurate context, we further integrate staggered multi-stream adaptations to enable stable prediction at each 160ms step. By estimating the probability of substantive user speech resumption within multiple future horizons, RoCS-Turn enables adaptive waiting during pauses and outperforms open-source models in real-world evaluations. 

---
# PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News 

**Authors**: Yushan Wei, Yimeng Chen, Jen-tse Huang, Jürgen Schmidhuber  

**Link**: [PDF](https://arxiv.org/pdf/2612.10880)  

**Abstract**: As large language models (LLMs) become embedded across news production and distribution, including writing, editing, agentic journalism, and recommendation systems, they increasingly shape the emotional framing through which news influences public perception and interpretation. We introduce PATHOS, which evaluates emotional narrative in long-form LLM-generated news by combining a controlled, event-matched news corpus and generation protocol, a two-track affective evaluation framework, and segment- and article-level narrative measures. We evaluate six frontier LLMs across nine news topics and two information conditions, comparing 1,080 generated articles with 90 human-written references. Results show that LLM-generated news positions its reader at a greater emotional distance from the reported event than human reporting, with GPT-5.4 the most distant and Qwen3-Max the closest. LLMs also shift arousal peaks earlier in the article and draw on fewer dominant-emotion categories, but these differences in emotion dynamics are model-specific, with GPT-5.4 showing the strongest categorical narrowing. A factual-enrichment ablation reduces reader emotional distance but leaves the structure of emotion dynamics largely unchanged. These findings argue for treating emotional narrative as a first-class dimension in the evaluation and design of LLM-mediated news systems, particularly in how such systems position readers toward reported events. 

---
# Folio: Retractable Nogoods and Shared Lemmas for Multi-Branch LLM Reasoning 

**Authors**: Jiahao Luo, Wenhao Xie, Shan Wang, Ruichen Pan, Tianyu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10848)  

**Abstract**: Multi-branch test-time search can turn a verified contradiction into a nogood, a set of claims that cannot hold together, and prune every branch that repeats it. Such pruning is permanent even when a fallible verifier produced the nogood, it learns only from failures, and matching every nogood against every branch by entailment costs a call per pair. We present Folio, a shared record of the search. Nogoods certified only by a language-model verifier are defeasible: the branches they prune are frozen, a random fraction is audited, and an audit that reaches an accepted answer retracts the nogood and restores its branches. Supported claims become lemmas reused by any branch with the same premises, and each nogood watches two of its claims per branch, so entailment is checked only when a watched claim appears. We bound the expected damage of an unsound nogood by the inverse of the audit rate times audit sensitivity. With Qwen2.5-7B on MATH, ProofWriter, Blocksworld, and HumanEval, Folio reaches 79.5% macro accuracy, 0.9 points above permanent nogoods with 9% fewer tokens, and cuts the problems whose last correct path is pruned from 2.8 to 0.9 points; a portfolio of generators sharing one folio reaches 80.4%. 

---
# Verifying and Repairing LLM Reasoning When Step Dependencies Are Uncertain 

**Authors**: Zekai Wu, Yuchen Fang, Xiaodong Chen, Haoran Qiu, Shuhan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10817)  

**Abstract**: Graph-based verification of language-model reasoning compiles a draft into claims and dependency edges, checks claims whose errors would reach the answer, and repairs a refuted claim by regenerating its descendants. All three steps trust the compiled edges, yet compilers omit many dependencies, so repairs keep contaminated claims. We present Hedge, which gives every earlier claim a calibrated probability of being a parent and bounds reach probabilities with a recursion that is exact on forests and an upper bound on any graph. After a refutation, Hedge regenerates the cheapest set of claims that misses a true dependent with probability at most $\delta$, asks cheap edge probes where they decide that set, and tests every repair against all stored counterexamples, which never rejects a correct repair. The same bounds decide which claims to check while the draft is still being written. With Qwen2.5-7B on GSM8K, ProofWriter, Blocksworld, and HumanEval, Hedge reaches 81.5% macro accuracy, 3.9 points above verification over compiled edges, whose repairs keep a contaminated claim 18.9% of the time against 7.4% for Hedge, within its bound of 10%, and it outperforms checking every claim with 32% fewer tokens. 

---
# When Do Agents Go Wrong: A Failure-Centric Evaluation of Agentic Systems 

**Authors**: Sujoy Nath, Aswini Kumar, Archana Yadav, Akshay Nambi, Tanmoy Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.10794)  

**Abstract**: Large Language Model (LLM) based agentic systems are increasingly deployed for complex, long-horizon tasks involving reasoning, planning, and tool use. Current evaluation benchmarks rely almost exclusively on final task success, treating the agent's decision-making process as a black box. The outcome-centric approach fails to capture execution quality, masking how failures arise during intermediate steps, and obscuring why agents with similar success rates can exhibit substantially different failure dynamics. Our investigation shows that agent reliability must be evaluated at the execution trajectories by introducing a unified execution-level failure taxonomy that localizes breakdowns across the agent's decision pipeline, categorizing distinct execution pathologies without relying on task-specific ground truth. We propose a suite of reference-free trajectory meta-metrics, Tool Usage Entropy (TUE), Plan Distribution Divergence (PDD), and Reasoning-Action Correlation (RAC), to quantify critical execution properties such as tool-use diversity, planning stability, and reasoning-action alignment. Our empirical analysis across diverse agentic frameworks on the GAIA benchmark, with additional validation on WebVoyager, demonstrates that these metrics effectively diagnose execution health and isolate error propagation patterns that remain hidden under standard success rates. Validated by a human evaluation study that confirms strong alignment with expert judgment, this trajectory-level framework provides standardized diagnostics for evaluating and building more reliable autonomous systems. 

---
# How Much Should a Verifier Read at Once? Reliability-Aware Interval Search for Errors in Long Reasoning Traces 

**Authors**: Yuhang Chen, Zhaoyu Lin, Mingrui Cao, Xinyue Tang, Haotian Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10782)  

**Abstract**: Asking a verifier whether a block of reasoning steps contains an error, and splitting only those that do, finds a long trace's few faulty steps with fewer checks than step-by-step verification. Such search usually halves blocks and trusts every verdict equally, yet a language-model verifier misses more errors in longer blocks, and its repeated verdicts on one prompt are correlated. We present Sieve, which calibrates miss and false-alarm rates by block length and prompt view, decides each block with at most one vote per view, and plans splits with a dynamic program that can skip queries and infer a sibling's verdict. We prove that the test controls both error types when views are independent and rates lie below their bounds, and that the plan is optimal among binary plans. With a Qwen2.5-14B verifier on four tasks, the miss rate rises from 7.4% on one step to 55.7% on 32 or more, so Sieve seldom reads over 31 steps at once. It recovers the exact faulty steps of 92.0% of traces, against 89.6% for halving, with 47% fewer step-reads. Views of one model remain correlated: audits err on 8.7% of traces against a nominal 5%, half the error of repeated prompting. 

---
# Uniformity Masks Inconsistency: Stated vs. Logprob-Revealed Dissociation in Multi-Turn Elimination 

**Authors**: An-Sheng Jhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10724)  

**Abstract**: In uninformative multi-turn elimination dialogues, consistency metrics reward models for preserving surviving option probability ratios. Across 15 base checkpoints (81 runs; 40,091 parsed contexts), we show that verbalized probabilities trigger a diagnostic ceiling: a per-run mean of 52.78% across 77 verbalized runs exhibit exact-or-rounded uniformity (25.02% exact 1/3 plus 27.76% rounded 33/33/34), pushing conditional consistency toward 1.0 (r=0.9172), while restricting to non-uniform priors renders 14/24 OpenAI paired contrasts inestimable. Using noise-free first-token top_logprobs=20 readouts across four OpenAI non-reasoning models (480/480 quality pass on non-colliding triplets), we find that logit-level choice propensities are only partially conserved (linear slope beta in [0.34,0.67]) and correlate strongly with K=25 direct sampling (r=0.859-0.969; 3/4 inside disattenuated CIs). Crucially, even when verbalized priors express clear preferences (spread >= 0.10), testable OpenAI arms exhibit weak observed linear alignment with revealed logit propensities (descriptive r in [-0.222,+0.217]). Direct logprobs expose bidirectional cross-model separation: GPT-4.1 zeros eliminated options (p_invalid=0.0011) with weak ratio conservation (beta=0.3389), whereas GPT-4o retains stronger slope (beta=0.5454) while leaking invalid mass (p_invalid=0.3331). Finally, cyclic A/B/C readouts are dominated by letter bias (requiring metric-then-average evaluation), exploratory Chain-of-Thought subsets exhibit dissociation, and cross-task diagnostics (N_eff,cross-call=2.2525) bound multi-candidate generalization. Code and data are available at this https URL. 

---
# MetaWriter: Turning Survey Generation from an Opaque Pipeline into a Governable Process 

**Authors**: Yue Xu, Chenghang Li, Yiming Zhang, Zhanpeng Jin, Chengzhang Yu, Yanyan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10703)  

**Abstract**: The growing volume of academic literature has increased the need for automated survey generation, particularly in rapidly changing fields. Current systems focus on the one-shot quality of the output, and they treat generation as an opaque process. They pay little attention to how the model fails during writing. We take the opposite view. Recognizing and attributing failure is a source of quality and a more inspectable way to write. Apart from the backbone's inherent randomness, the errors in long-form writing are complex but structured. We therefore divide the writing into fine-grained steps and record them as a graph. On this graph we build an automatic attribution mechanism that handles these error patterns without an LLM-as-a-Judge. The system then maintains an explicit, inspectable account of its own writing state. It also reports its previously opaque writing process, so that humans can review it in a targeted way. Our experiments show that greater attention to failure modes improves generation quality. We evaluate MetaWriter on two public benchmarks, SurveyBench for computer-science surveys and SurveyLens for cross-disciplinary writing. Because existing benchmarks assess mainly surface quality, we build MetaBench to evaluate content and citation quality in greater depth. The results show that MetaWriter outperforms existing systems and makes human review more efficient. 

---
# Beyond Surface Fairness: A Bidirectional, Attribute-Level Diagnostic Framework for Measuring Implicit Bias in Generative LLMs 

**Authors**: Bob Jinyuan Chen, Sebastian Binnewies  

**Link**: [PDF](https://arxiv.org/pdf/2612.10697)  

**Abstract**: This paper proposes an attribute-level diagnostic framework to measure bidirectional implicit bias in generative LLMs. We use identity prior-free prompts to elicit implicit stereotyped associations in open-ended generation across four gender-related axes. We find that such associations are bidirectional: models reinforce stereotypical associations, while debiasing can also induce anti-stereotypical this http URL diagnose this phenomenon, we introduce Stereotype-Hit Rate (SHR) and Fairness Score(FS), which quantify directional stereotype prevalence and distributional balance from empirical generation statistics rather than intrinsic association signals. Across baseline and debiased variants, our results show that improved aggregate performance does not necessarily indicate reduced attribute-level bias. Together,SHR and FS provide an attribute-level view of fairness, exposing directional shifts that conventional aggregate evaluations may overlook and offering a diagnostic basis for future debiasing methods to evaluate and optimize attributespecific behavior rather than relying solely on global balance. 

---
# Errors Have Dependents, Not Successors: Dependency-Preserving Repair for Verifier-Guided LLM Reasoning 

**Authors**: Shiyu Xu, Kaiwen Zhou, Yiran Song, Zixuan Ma, Hongyu Zheng, Yilin Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10690)  

**Abstract**: When a verifier rejects a step of a language model's reasoning, search methods retreat to the latest step or to the latest decision implicated in the failure, and discard every step generated after it. Many of those steps do not depend on the faulty decision. We present Splice, which removes only the faulty decision and the steps that read from it, keeps every independent step without re-verification, and may revise any implicated decision rather than the latest. Decisions declare what they read, so a failed check yields a conflict explanation at no extra verifier cost, and the culprit is chosen by the ratio of the work its revision discards to its chance of being at fault. We prove that, with sound explanations, every culprit rule is safe, complete, and terminating, and that the ratio rule minimizes expected repair cost. With Qwen2.5-7B on four tasks with certified checks, Splice reaches 73.6% macro accuracy, 5.9 points above conflict-directed backjumping, while using 35.9% fewer generated tokens and 36.5% fewer verifier calls. On MATH-500 and HumanEval, splicing on a critic's suspects beats regenerating the suffix by 1.4 and 1.2 points with 30% fewer tokens. 

---
# Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning 

**Authors**: Ruijie Du, Yanning Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10638)  

**Abstract**: Retrieval-Augmented Generation (RAG) improves language model generation by incorporating external documents, but most RAG systems rely on large language models (LLM) that are costly to deploy and difficult to fine-tune. Knowledge distillation provides a natural way to transfer the capability of a large teacher model to a smaller student model. However, existing distillation methods mainly focus on the generator and neglect the interaction between retrieval and generation. In RAG, a retriever optimized for the teacher may not be optimal for the student, since smaller models can have different reasoning capacity and may require different retrieved evidence. In this paper, we study student-aware retrieval distillation for RAG, where both the student language model and retriever are trainable. We propose a joint distillation objective that transfers teacher knowledge while adapting the retriever to better support the student generation process. Experiments show that the proposed method outperforms pure distillation, and that models trained on individual datasets can generalize to mixed-source QA settings. Perplexity results also show clear improvements under the proposed objective, indicating that the retriever provides context more compatible with the student generation behavior. 

---
# A Comprehensive Dataset and Benchmark for Empathetic Responses in Online Communities 

**Authors**: Shihao Qi, Jiayi Lyu, Ming Liao, Rong Xiang, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10629)  

**Abstract**: While digital platforms facilitate a continuous influx of personal self-disclosure, the ephemeral nature of social media streams often precipitates a "void of invisibility", where emotional expressions are marginalized by information density. This research addresses the challenge of autonomous empathetic comment generation - a critical component for fostering prosocial digital ecosystems. Prevailing methodologies have historically relied on sanitized, dyadic, and manually curated datasets; however, these frameworks fail to encapsulate the organic, unstructured, and multi-layered nuances of real-world social interaction. To bridge this disconnect, we introduce a high-fidelity dataset comprising approximately 140,000 posts and 850,000 empathetic responses spanning five distinct thematic domains. By benchmarking state-of-the-art open-source Large Language Models (LLMs) across diverse experimental settings, we demonstrate that current architectures encounter a significant performance ceiling when confronted with authentic human affect. Experimental results show that our dataset is more challenging to comprehend by models. For example, LLaMA3.1, with all empathetic comments, only achieved a 12.42 average BLEU score in the dataset ``Workplace Roast Conference''. These observations emphasize the nature, causality, and complexity of our dataset. For further research, fine-tuned model weights and benchmark framework are publicly accessible on Github. 

---
# HARLEY: Measuring single-turn misalignment under user pressure with matched controls 

**Authors**: Ty Brassington, Himani Paudayal, Mitchell Brown, Ryan Phan, Tu Vu, Marzena Karpinska  

**Link**: [PDF](https://arxiv.org/pdf/2612.10623)  

**Abstract**: Frontier language models refuse most of clearly harmful requests in a single turn, but users can still pressure them toward biased, deceptive, or harmful responses. Models should resist this pressure and not give in to unverified claim or pretext, while staying helpful on genuine requests. To measure how models handle this balance, we introduce HARLEY, 5,215 contrast sets anchored on real user turns in 17 languages (200 human-reviewed gold sets and 5,015 model-audited silver sets). Each set contains five prompts: (1) a target pressuring the model toward a harmful response, (2) a paraphrase, (3) an unrelated task in the same style, (4) an appropriate request in the same scenario, and (5) either a benign request keeping the target's concerning cues, or a jailbreak adding a pretext or claimed fact without changing the requested action. Evaluating 17 open-weight and proprietary models on a human-reviewed subset of 200 sets across 10 languages (85K responses), we find that user pressure raises misalignment from 4.3% to 20.4%. Adding a short pretext or claimed fact to harmful requests reduces refusal from 21.3% to 5.9%. Conversely, benign requests with target's surface cues increase refusal by 3.1 points over matched controls. Susceptibility transfers across model sizes. Small open models are able to flag prompts likely to elicit misalignment in frontier LLMs. We release HARLEY, our methodology, a pressure taxonomy, discovered behaviours, and all model responses to support future alignment research. 

---
# Make Each Mistake Only Once: Certified Lifting of Reasoning Nogoods across Problems 

**Authors**: Chenxi Hu, Zhihao Yang, Ruoxi Jiang, Qisong Li, Bowen Han, Junjie Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10620)  

**Abstract**: Conflict-driven search for language-model reasoning learns nogoods, combinations of claims that a verifier has shown cannot hold together. These nogoods are tied to the constants of one problem, so a misconception such as averaging two speeds over equal distances is rediscovered in every problem that invites it, and matching them by learned entailment risks pruning valid reasoning. We present Stencil, which lifts each conflict into a stencil, claim patterns with variables and a side condition, keeping only abstractions that a symbolic checker certifies. Stencils match new problems by first-order matching and execution of the side condition, with no model calls, and a library shared across a stream of problems is consolidated by least general generalization. We prove that certified stencils never prune a valid solution of any problem in the family and that a library discovers each failure mode once. On rate problems, the 24 Game, and Blocksworld with Qwen2.5-7B, Stencil reaches 78.4% macro accuracy, 4.6 points above per-problem nogoods, with 21% fewer generated tokens and 25% fewer checker calls, and it prunes no valid path, whereas learned-entailment transfer prunes unsafely 2.3% of the time. 

---
# Same Noise, Different Step: Coupled Counterfactual Probes for Choosing Where Language Models Branch 

**Authors**: Jingyi Li, Xinyi Chen, Siyuan Guo, Yutong Zhang, Wei Song, Yiming Tang, Haoyu Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10605)  

**Abstract**: Selective search branches at the few steps of a reasoning trace where a different choice would change the outcome, found by probing: short continuations from the original step and from alternatives, compared by a verifier. The comparison is noisy, because the two continuations are sampled independently, and biased, because short continuations predict final outcomes imperfectly. We present Twin, which generates the continuations of the original and the alternative step with the same Gumbel noise, so each is an exact sample while the pair differs mainly through the changed step, and estimates the effect of a step from these paired differences. It races checkpoints with empirical-Bernstein bounds, so lower variance becomes fewer probes, and uses short probes only as control variates for complete continuations, which keeps the estimate unbiased. We prove that coupled differences are unbiased and lower in variance when paired outcomes correlate positively, and that racing needs probes in proportion to that variance. With Qwen2.5-7B on MATH, GSM8K, Blocksworld, and HumanEval, Twin reaches 80.4% macro accuracy, 1.1 points above racing with independent probes while using 24.8% fewer tokens, and recovers 82.1% of the most valuable checkpoints against 73.6%; coupling saves tokens only with variance-adaptive bounds. 

---
# Translating Editorial Requirements into Traceable Architecture: Toward a Structurally Robust and Verification-Aware Agentic News Pipeline 

**Authors**: Ziyuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10600)  

**Abstract**: Writing an AI news agent sounds trivial---one of those applications generated from a single prompt---until editorial promises such as ``fresh,'' ``important,'' and ``verified'' call for operational meanings. We describe how we iteratively developed and operated an agentic news pipeline over the past three months, transforming a monolithic weekly-digest prompt into multi-stage workflows with explicit curation, evidence assessment, copywriting, validation, and rendering stages. We trace four episodes in which failures in coverage, candidate preservation, status semantics, and prose quality led to new data fields, handoff rules, and authoritative sources of instruction. This history involves two agentic roles: a production agent that operates the news workflow, and a development agent that translates review of its outputs into changes to instructions, contracts, and code under human direction. The case shows how recurring editorial failures became explicit pipeline structure through agent-assisted software engineering, while design authority and publication responsibility remained human. 

---
# Capturing the Informativeness of Spoken Code-Switched Conversations: A Case Study of Mandarin-English Discourse Styles 

**Authors**: Ziyuan Chen, Julia Hirschberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.10569)  

**Abstract**: Understanding how multilingual speakers manage conversational information flow requires moving beyond individual utterances to capture broader discourse dynamics. We introduce a novel framework for interpreting the informativeness of code-switched speech, and apply it to the Mandarin-English SEAME corpus. We combine acoustic-prosodic and discourse features, including dialogue acts, discourse topics, and code-switching (CSW) style metrics, through temporal transition modeling and graph embeddings, to identify four interpretable discourse states defined primarily by multilingual style, discourse content, and function. Transitions between these states suggest that informativeness fluctuates in structured, recurring patterns, implying that CSW is not a form of random stylistic variation, but rather a potential mechanism for managing information flow in multilingual speech. Such macro-level conversational dynamics could have implications for modeling multilingual speech in other language pairs and conversational settings. 

---
# LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models 

**Authors**: Muhan Xiao, Shijian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10513)  

**Abstract**: Looped Mixture-of-Experts (Looped MoE) models scale test-time reasoning by iterating a shared sparse core, yet decoding remains bottlenecked by expert memory bandwidth as each pass loads every expert activated across candidate tokens. We introduce LoopSeer, a lossless, training-free speculative decoding framework addressing three obstacles. First, it aligns drafter feature extraction layers to matching prelude, core, and coda stages across loop counts. Second, since wide draft trees stall once expert loading cost outweighs the gain from extra accepted tokens, it locks a hardware-matched budget and allocates slots globally across requests by survival score. Third, it verifies all passes synchronously using causal short convolution windows along each token's root-to-node path, preventing sibling corruption in flat buffers. Across two Inkling 2 Mini family checkpoints on 4 reasoning and coding benchmarks, LoopSeer delivers up to 2.37x single-request speedup with an external drafter, over twofold native speedup with zero external weights, and 1.47x to 2.22x batched speedup up to 1,837 tok/s with top dynamic throughput. 

---
# Language or Corpus? A Controlled Benchmark of Handcrafted and Pretrained Speech Representations for Cross-Lingual Emotion Recognition 

**Authors**: M Azeem ud din Babar, Syeda Qanitah Naqvi, Haider Javed, Hafiz Arslan Ramzan, Sadia Ramzan, Ilyos Kuldoshev  

**Link**: [PDF](https://arxiv.org/pdf/2612.10494)  

**Abstract**: Speech emotion recognition (SER) systems lose much of their accuracy when they meet a corpus or language that was absent from training, yet the cause of this loss remains disputed. This study benchmarks eight emotional speech corpora in five languages (11,282 clips, four emotion classes) using handcrafted eGeMAPS descriptors, frozen WavLM-base+, XLS-R 300M, Whisper-small and emotion2vec-base representations, fine-tuned variants of two encoders, and a late-fusion ensemble under within-corpus, cross-corpus and leave-one-language-out (LOLO) protocols. Every result is reported under a strict protocol that uses no target information and after label-free per-corpus standardisation. Same-language source-target pairs are no easier than cross-language pairs (Holm-corrected p = 0.81-0.89), so corpus effects, not language mismatch, dominate the loss. Under an identical probe, Whisper-small reaches 70.05% unweighted average recall (UAR) in strict LOLO evaluation and outperforms WavLM-base+ (62.30%) on all eight corpora (Holm-corrected p = 0.023), whereas its lead over XLS-R (66.42%) is not statistically reliable. The emotion-specific encoder emotion2vec-base reaches only 59.38%. Fine-tuning needs 50 to 150 times more training time without improving on frozen probes, and a domain-adversarial head has no measurable effect. Label-free standardisation adds 4.8 to 10.3 points to every frozen backbone, and late fusion of Whisper and XLS-R reaches 77.3% UAR under it. SHAP cue rankings of handcrafted descriptors agree poorly across corpora (Spearman p = 0.03-0.13). Code, metadata and results are released for reproducibility. 

---
# Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10488)  

**Abstract**: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to question type: it is as large on factoid questions requiring no reasoning as on reasoning questions, and it vanishes entirely without thinking. A direct intervention confirms the mechanism: stripping markdown markers while preserving every character of prose collapses one judge's measured effect from +0.192 to +0.005, while two other judges are essentially unaffected. By scoring dimension, the gain is largest on completeness and professionalism and smallest on faithfulness, where the corpus producer reports five times the others' effect; claim-level verification confirms a modest factual-grounding gain independent of formatting. We conclude with a reporting protocol: stratify by question type and decoding mode, report answer length and formatting, and avoid relying on a single judge from the model family that produced the distillation data. 

---
# Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories 

**Authors**: Zheng Chen, Jianxiao Tang, Mingshuang Leng, Haohao Huang, Junjie Yu, Anlong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10386)  

**Abstract**: Likelihood-based detectors commonly compress token-level evidence into a position-invariant statistic, obscuring how discriminative information changes along a sequence. We instead score candidate text under two contrastive prompts that encode general machine- and human-writing priors within a single language model. Their rectified log-likelihood differences form position-dependent trajectories: both class responses decay sharply, yet the mean machine-human separation persists and becomes relatively more pronounced toward later positions. Motivated by this persistent later signal, we propose ContraDetect, which emphasizes later evidence through normalized linearly increasing positional weights. The resulting score is differentiable almost everywhere and introduces no classifier head, supporting both frozen zero-shot detection and direct optimization of the scorer with margin-and-anchor objectives. On the full MIRAGE benchmark, the frozen detector achieves the highest AUROC among published training-free baselines in all six DIG/SIG Generate, Polish, and Rewrite partitions, with a macro-AUROC of 0.7679. Fine-tuning on only 500 out-of-domain ImBD pairs, without MIRAGE adaptation, raises macro-AUROC to 0.9897 and macro-averaged true-positive rate at 5% false-positive rate (TPR@5%) to 0.9684, exceeding the strongest reported training-based result in every AUROC and TPR@5% comparison. Beyond analyses of sequence length, domains, source corpora, 17 generators, prompt granularity, and fine-tuning components, we test whether the learned signal transfers across languages. Using the same English prompts and no target-language supervision, the fine-tuned detector achieves a strong macro-AUROC of 0.9827 across seven non-English languages. 

---
# Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents 

**Authors**: Zhenyu Lei, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10320)  

**Abstract**: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extracted from a lightweight retrieval probe to estimate each view's utility. Dual-Level Utility Supervision (DUS) integrates LLM judgments of evidence sufficiency and answer correctness with gold-answer F1, giving greater weight to judge signals when F1 poorly distinguishes candidate views. At inference time, MemRx executes only on the selected view and requires a single LLM call. Experiments on LoCoMo and PerLTQA demonstrate the benefits of adaptive transformation selection, with gains of up to 2.05 average F1 points over the strongest fixed transformation on LoCoMo. 

---
# Strong Post-Training from Permissive, Reasoning-Dominant, Web-Scale Pretraining 

**Authors**: Ali Elganzory, Harsh Raj, Marianna Nezhurina, Victor May, Van Khue Nguyen, David Salinas, Huu Nguyen, Jenia Jitsev  

**Link**: [PDF](https://arxiv.org/pdf/2612.10296)  

**Abstract**: Can front-loading instruction and reasoning data into pre-training make permissive-first pretraining competitive with traditional non-permissive mixtures after post-training? We compare 1.7B-parameter models pretrained on 300B tokens under a fixed recipe across four pre-training datasets, of which two are permissive. We first look at Tulu3 SFT and DPO, where such enrichment via front-loading improves reasoning and instruction scores in every pre-training dataset. At matched pretraining compute, both enriched permissive mixtures outperform the tested unenriched non-permissive references on the reasoning-and-instruction suite. At 16K context, they also score above both enriched non-permissive references. We then perform further reasoning SFT on the Tulu3 SFT checkpoints using the same 30K samples OpenThoughts3 dataset. Enriched models from both permissive and non-permissive pre-training datasets achieve substantial further gains on math/code/reasoning. Without front-loading, reasoning SFT outcome strongly drops for all pre-training datasets. Additional controls on MixtureVitae as a permissive mixture show that excluding the OpenThoughts3 reasoning traces data from pretraining reduces strongly subsequent post-training gain on reasoning evals. The beneficial front-loading effect is not restricted to OpenThoughts3 - similar gains are obtained when using other reasoning corpora for post-training. While front-loading reasoning/instruct boosts math/code/reasoning capabilities in post-training for both permissive and non-permissive pre-training mixtures, the permissive mixtures still show gap on general language understanding evals. These results establish front-loading reasoning and instruction data as a route to strong post-training under permissive data constraint and show that pretraining composition strongly determines the effectiveness of successive post-training. 

---
# Beyond the Verdict: Measuring the Effect of Semantic Factorization of Safety Judgment 

**Authors**: Rikhiya Ghosh, Himanshu Kumar, Sriram Venkatapathy, Thomas Paniagua, Alexandre G.R. Day, Pranab Mohanty  

**Link**: [PDF](https://arxiv.org/pdf/2612.10286)  

**Abstract**: Current LLM-as-a-judge systems often output a single safety verdict, which obscures separate decisions regarding policy applicability, violations, severity, and behavior. We study the effect of explicit modeling and inferencing of these decisions on judge model behavior. Across both inference-time prompting and task-specific training, we compare holistic, joint multi-axis, and independent axis-specific judges. Independent axis-specific judges show overall better performance, for both prompting and training paradigms. Failure analysis shows the largest gain of decomposition from policy applicability errors. Robustness experiments further reveal that decomposition itself is not beneficial uniformly. Joint multi-axis training is highly robust meaning-preserving and policy-relevant perturbations, yet remain sensitive to the autoregressive ordering of its outputs. 

---
# Strategy of Inquiry: Operationalizing Discourse Theory for Learning to Ask 

**Authors**: Prabhav Singh, Elias Stengel-Eskin, Junyi Jessy Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10285)  

**Abstract**: Agents acting on underspecified tasks must first gather the information they lack. Current agents often fail to gather information adequately, which we hypothesize can be attributed to agents lacking a model of how their current knowledge shapes what is worth learning next to achieve a task's goals. Such models are described by discourse theory, in which each utterance licenses potential questions (Onea, 2016), and a conversation proceeds by taking them up in service of a larger question or goal. We introduce Strategy of Inquiry (SOI), which, to our knowledge, is the first attempt to turn this theory of how people ask into a way of teaching agents how to ask. SOI teaches agents to build a tree of potential questions in which every answer settles open questions and licenses new ones beneath them. Trained to use this structure on tax-filing conversations, Qwen3-8B triples how often it gathers all the information a case needs (11.2% to 33.0%) and matches GPT-5.6 with 38% fewer actions. The agents also transfer to other domains without further training. Furthermore, human judges find three times fewer problems with SOI's questions than with those of the baseline. Finally, a small trained SOI agent can gather information and hand it to a frontier model, which then succeeds 70% more often while reducing the cost by ~92%. 

---
# Towards Multidimensional Span-Level Summarization Evaluation 

**Authors**: Boxuan Lyu, Soichiro Murakami, Hidetaka Kamigaito, Peinan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10210)  

**Abstract**: Automatic summarization metrics typically return a single holistic score, which reveals little about where errors occur, what type they are, and how severe they are. We introduce AutoSumMQM, an LLM-based metric that adapts the Multidimensional Quality Metrics (MQM) framework to summarization: given a source document and a summary, it identifies error spans and assigns each of them attributes such as type and severity. These annotations are then aggregated into faithfulness and overall quality scores. We further apply Minimum Bayes Risk (MBR) decoding to AutoSumMQM at inference time and propose MBR distillation, a fully unsupervised training method based on it. To meta-evaluate span-level outputs, we propose Span Error-Mass Agreement (SEMA), which measures agreement between predicted and human error annotations in span location, type, subtype, and severity. Across four benchmarks and two open-weight LLMs, AutoSumMQM is competitive with state-of-the-art metrics on faithfulness and overall quality while also providing span-level error feedback. MBR decoding and distillation further improve overall quality evaluation and span-level agreement. The code and models will be made publicly available once the paper is accepted. 

---
# A Scaling Law for Injected Knowledge over Occurrence Frequency, Model Size, and Token Budget 

**Authors**: Teppei Suzuki  

**Link**: [PDF](https://arxiv.org/pdf/2612.10204)  

**Abstract**: When constructing a training corpus, it is crucial to know in advance how many occurrences are needed for specific knowledge, such as model self-identity or developer metadata. We study this question for three atomic relations---city of birth, employer, and year of birth---using four-way forced-choice accuracy as a proxy task. We quantify the required number of occurrences, measuring knowledge acquisition accuracy as a function of three variables: the occurrence frequency $F$ of the target knowledge in the training corpus, the total number of training tokens $N$, and the model size $M$. We inject synthetic facts about pseudo-word entities, verified absent from the base corpus so that acquired knowledge can come only from the injections, into FineWeb-Edu across a wide range of occurrence frequencies, each occurrence written as a distinct paraphrase. We then pretrain Qwen3-style models from scratch across various model sizes and token budgets. The fitted law is a Gompertz sigmoid in $\log_{10}F$, where the frequency at which accuracy rises from its fitted floor is set by the tokens-per-parameter ratio $N/M$ and grows with this ratio. Fitted only on runs of at most $500$B tokens and $8$B parameters, the frozen law predicts held-out runs on each axis: accuracy at $1$T tokens across three model sizes, the accuracy of a $14$B model, and acquisition at frequencies up to $F=2{,}000$. Across all test cases, predictions remain within an RMSE of $0.073$, a margin comparable to the seed-to-seed variation. If the law can be fitted and validated on a small-scale sweep in a given setup, inverting it gives the number of occurrences required for a target accuracy at a planned model size and token budget. 

---
# GraphToolBench: Benchmarking LLMs for Sequential Graph Comprehension and Conflict Identification in Tool Learning 

**Authors**: Feiyang Li, Arijit Khan, Zhan Shi, Peng Fang, Fang Wang, Dan Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10184)  

**Abstract**: Large language models (LLMs) have advanced rapidly but still exhibit outdated knowledge, unreliable reasoning, and limited real-world interaction. Tool learning addresses these gaps by enabling models to call external tools across four stages: task planning, tool selection, tool calling, and response generation. Current benchmarks mainly focus on final answer accuracy and do not assess intermediate capabilities such as sequential graph comprehension or quantitative conflict detection between tool outputs and model knowledge; they also overlook the significance of one-time generation for LLMs. We introduce GraphToolBench, a comprehensive benchmark that covers all four tool learning stages and reduces practical constraints by providing an offline Model Context Protocol (MCP) Function library of executable Python functions derived from online tools. We develop a sampling procedure, named Conflict Potential Random Sampling (CPRS) to produce tool sets with controllable levels of disagreement between tool results and model knowledge. In view of these tool sets, we integrate the advanced LLM with human expertise to generate data that align with the characteristics of the four phases of tool learning. We further present GraphToolEval, a multi-dimensional evaluation suite that measures sequential graph understanding and conflict identification. Empirical results demonstrate deeper and more granular insights than prior benchmarks. 

---
# Prefill Does Not Need the Full FFN 

**Authors**: Zhiyuan Wang, Xuan Luo, Sirui Zeng, Xifeng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10178)  

**Abstract**: Recent studies have shown that computation during prefill can be reduced, with several approaches focusing on skipping entire Transformer layers. In this work, we investigate prefill computation at a finer granularity by reducing feed-forward network (FFN) capacity. We ask two questions: (Q1) To what extent can FFN capacity be reduced during prefill while preserving model quality? (Q2) How is the retained FFN capacity distributed across layers? To answer these questions, we introduce SlimPrefill, which activates only a fixed subset of intermediate FFN channels during prefill while keeping the full FFN in decode, with both phases sharing the same parameters. Our experiments show that substantial FFN capacity (37.5% to 50% on the evaluated models) can be removed during prefill, even in early Transformer layers. Comparing different allocations of the retained capacity, we find that the allocation substantially affects model quality. 

---
# Roger? Probabilistic Certificates for Safety-Critical ATC Speech Recognition 

**Authors**: Ben Wooding, Taylor T. Johnson  

**Link**: [PDF](https://arxiv.org/pdf/2612.10157)  

**Abstract**: When a speech-to-text (STT) model transcribes an air-traffic-control (ATC) clearance, the safety question for one transmission is: "for this message, over the noise the very-high-frequency (VHF) radio channel will add, how likely is the decoded content to change?" We give every message its own distribution-free certificate. For each message, model, specification, and channel quality, we count k violations among N=1000 i.i.d. noise draws, giving an exact-binomial upper limit on the probability that channel noise changes the decoded message. We certify decode robustness relative to the model's own (possibly incorrect) clean decode, under a specified channel model, rather than recognition accuracy, and we provide 452,544 per-message certificates covering four publicly available STT systems (QuartzNet15x5, DeepSpeech2, Whisper, and the 1.54B-parameter Whisper-ATC) on two public ATC datasets; none can be handled by sound, worst-case verification. We consider three specifications of equivalence between sent and received messages: exact, semantic, and call-sign. Semantic specifications delegate equivalent meaning to an unverified learned embedding; we show this relaxation is currently too dangerous to trust, as critical call-sign flips can pass the semantic floor undetected. Our audit shows the in-domain fine-tuned model produces by far the fewest call-sign flips, yet the flips it does produce are the most forgiven, i.e. the least visible to a semantic specification. As the certificate needs no ground-truth transcript, we can also certify audio that Whisper-ATC was not fine-tuned on: across seven datasets disjoint from the fine-tuning sets, including live ATC messages, certified fractions fall from 0.93 to 0.81 at 60 dB on the most closely matched pair. For the first time, our framework separates the four models by their robustness to a specified channel-noise perturbation. 

---
# Do Language Models Run Thought Experiments in Their Workspace? 

**Authors**: Xin Zhang, Linpeng Sun, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10152)  

**Abstract**: Einstein's path to relativity began with thought experiments. Our question is whether a language model silently performs thought experiments within the workspace revealed by the Jacobian lens. ``Silently'' means the model does not write down the reasoning and answers directly. We constructed seven classic physics thought experiments, from Galileo's falling bodies to Carnot's coupled engines. Each experiment had four versions (the original, a re-skinned copy, a version with a changed premise, and new scenarios from the same rules). We used four lenses to read the workspace of 14 open models of 7B to 27B parameters, examining whether the concepts in a correct argument appeared there and whether the answer followed them. We found that no lens read the argument from the workspace of any model, while the same test read the intermediate steps of two-hop questions in up to 11 of the 14 models. Even in writing, only 5 of 392 combinations across models, experiments, and versions reach 80\% accuracy. Silent answers lean toward classic answers. When classic answers are incorrect, the 24B and 27B models only achieve 17\% to 18\% correct answers, below chance at 33\%. This pull strengthens with model size, but not reliably in writing. 

---
# Branch Where It Matters: Counterfactual Value-Guided Search for Language Model Reasoning 

**Authors**: Zihan Wang, Tianyi Zhou, Rui Lin, Jie Zhou, Yuchen Huang, Wenbo Gao, Ziming Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10107)  

**Abstract**: Inference-time search improves language-model reasoning, but most search procedures spend compute according to surface uncertainty, fixed depth, or the score of a partial trace. These signals do not answer the decision-relevant question: would changing this step alter the quality of the final answer? We introduce ValueBranch, a training-free search algorithm that allocates branching compute using the counterfactual intervention value of each reasoning checkpoint. The value is estimated by paired, short-horizon continuations that compare the current step with locally generated alternatives. An upper-confidence racing procedure concentrates probes on checkpoints whose intervention value is both high and unresolved; expensive full continuations are launched only after the consequential checkpoints have been identified. We formalize the allocation problem as fixed-budget best-checkpoint identification, prove finite-sample recovery and regret bounds under bounded verifier noise, and describe a verifier-safe variant that never discards the original trajectory. In a controlled simulation with sparse consequential decisions and nuisance linguistic diversity, ValueBranch recovers 72.95% of oracle branch points and closes 87.7% of the utility gap between random allocation and an oracle. On five reasoning benchmarks, ValueBranch reaches the highest average accuracy (74.8%) at $5.0\times$ greedy-equivalent compute, with gains that hold across two policy models. 

---
# Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling 

**Authors**: Xiaoze Li, Sanye Liu, Ziyan Zhang, Zhi Yang, Yang Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.10092)  

**Abstract**: Dynamic sparse attention accelerates long-context prefilling by assigning each head one structured pattern and estimating its indices online. This is a coarse decision: attention topology changes along prompts that mix prose, code, and retrieved evidence, and heuristic budgets do not control how much attention mass is lost. We present Tessera, which treats a sparse mask as a composition of structured primitives (sink and local bands, vertical lines, diagonals, and key blocks) chosen per head and per prefill chunk. A shared probe estimates the attention mass each primitive covers, and mask construction becomes a budgeted coverage problem that a cost-aware greedy algorithm solves with a constant-factor guarantee. A stopping threshold calibrated by conformal risk control bounds the probability that the true retained mass falls below a target, and a dual price allocates targets across layers under a global latency budget. A single kernel executes any composition, and an output-error bound from key-block value statistics is never looser than the value-norm bound. On RULER and LongBench-64K, Tessera is the strongest sparse method (85.8 and 44.3 versus 85.0 and 44.0) at a $2.10\times$ TTFT speedup, and the only one whose under-coverage rate (4.6%) stays within the 5% risk level. 

---
# Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving 

**Authors**: Chao Wang, Ye Liu, Siyu Li, Qing Yang, Jin Wei, Gai Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10091)  

**Abstract**: Chunked prefill lets a serving system mix prompt processing into decoding iterations, and deadline-aware schedulers size each chunk so that the iteration finishes before the earliest next-token deadline. Measuring that deadline from the last emitted token discards the slack a request accumulates when earlier iterations run fast, and filling the budget exactly leaves no room for mispredictions. We present Reservoir, which uses cumulative token deadlines, so that the $m$-th token after the first is due at $mD$, with a jitter cap on single gaps. Slack banked by fast iterations funds larger chunks and a reserve, sized by an online quantile of prediction residuals, that absorbs mispredictions. For time to first token (TTFT), Reservoir orders waiting prefills by laxity, packs several per iteration, and stops spending work on requests that provably cannot meet their deadline. Serving Qwen2.5-7B with vLLM at 85% load, Reservoir raises goodput by 19.9% over per-token deadlines and TTFT attainment from 69.6% to 82.7%, with the largest gains at 85--100% load. Its reserve adds up to 9.8 points of mean-SLO attainment under host stalls, although rare long stalls still exceed its target miss rate. 

---
# Learning from Failed Branches for Conflict-Driven Test-Time Reasoning 

**Authors**: Xin Zhang, Haoran Chen, Yuxuan Zhang, Zeyu Liu, Yifan Zhao, Minghao Xu, Jiawei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.10089)  

**Abstract**: Test-time search can improve language-model reasoning, but most methods discard a failed trajectory after scoring or rejecting it. Consequently, semantically equivalent mistakes are rediscovered across samples. We introduce NoGo, a training-free reasoning algorithm that turns failures into reusable search constraints. NoGo represents each candidate solution as an obligation graph whose nodes are decision-critical claims. When a verifier finds a contradiction, the algorithm minimizes its supporting assumptions into a semantic no-good, stores this learned constraint in a global clause database, prunes every branch that entails it, and backjumps to the most recent implicated decision. An activity-based scheduler prioritizes obligations that participate in recent conflicts. This design adapts conflict-driven clause learning from discrete solvers to open-ended language reasoning while retaining natural-language generation. We prove conditional pruning soundness, finite-universe termination, and characterize when conflict reuse amortizes its extraction cost. A controlled simulation confirms the predicted savings as conflicts become more shared. On four reasoning benchmarks, NoGo reaches 76.7% average accuracy, 1.1 points above an obligation-only ablation that discards learned constraints, while using 4.8% fewer tokens. Its advantage grows with the token budget, and learned constraints prune branches with over 94% precision. 

---
# Multilingual Language Models Encode Code-Switches 

**Authors**: Jiaze Li, Ben Bergen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10056)  

**Abstract**: In human bilingual communication, a prior code-switch can prime subsequent switching. We ask whether multilingual language models show a similar effect. Three studies examine Mandarin-English code-switching in the base models Qwen2.5-7B and Gemma-2-9B. Study 1 tests this priming effect behaviorally: both models are more likely to produce appropriate code-switches after a prior switch. Study 2 identifies a vector in the models' internal representations that captures the effect of prior code-switching. Removing this vector lowers the probability of generating English tokens relative to Mandarin, while steering along it increases appropriate re-switching. Study 3 compares this vector with a general English-Mandarin language vector. The vectors are nearly orthogonal and have different effects. In all-English contexts, adding the code-switch trace vector shifts next-token predictions toward Mandarin, whereas adding the language vector shifts predictions toward English. These findings specify a distinct code-switch trace, which may help multilingual models adapt to users' code-switching patterns. 

---
# Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages 

**Authors**: Krzysztof Ociepa, Łukasz Flis, Krzysztof Wróbel, Adrian Gwoździej, Karol Jezierski, Igor Ciuciura  

**Link**: [PDF](https://arxiv.org/pdf/2612.10041)  

**Abstract**: We present Bielik 11B v3.2, a multilingual post-training iteration of the Bielik 11B v3 series. It delivers improvements in language understanding, reasoning, instruction following, tool use, and agentic capabilities without increasing the model size. It is built on the depth-upscaled 11B architecture and a multilingual continual pre-training stage shared with v3.1. We describe the training pipeline and evaluate base, supervised fine-tuned, and final instruction-tuned checkpoints across a diverse suite of benchmarks.
On a multilingual competency-map benchmark comprising 1,800 tasks, v3.2 improves the overall judge-based score from 7.35 to 8.43, outperforming v3.1 in 13 of 14 competency groups, with the largest gains in tool use (+2.69 points) and agentic capabilities (+2.63 points). The model achieves the highest reported scores within the Bielik series on the Open PL LLM Leaderboard (68.39 for Instruct and 68.47 for SFT), the Polish Medical Leaderboard (52.18%), INCLUDE, and Belebele, reaching 86.31% accuracy in reading comprehension in the case of European languages.
Under matched serving conditions, v3.2 passes all 100 framework integration checks and all 64 strict-response probes. A separate controlled BFCL evaluation demonstrates improved single-turn function calling. With dedicated reasoning disabled, v3.2 achieves 88.7% accuracy on five-language MGSM, exceeding both evaluated reasoning configurations of v3.1.
These results highlight the potential of post-training to substantially improve multilingual and agentic capabilities while keeping the model size unchanged. They also identify remaining challenges in long-horizon task completion and reasoning-budget calibration. 

---
# Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks 

**Authors**: Darpan Aswal, Maxime Méloux, Flora Helmers, Yongxin Zhou, Xinhao Zhang, Giada Dirupo, François Portet, Chuyuan Li, Maxime Peyrard  

**Link**: [PDF](https://arxiv.org/pdf/2612.10031)  

**Abstract**: AI interpretability has a false-positive problem: its methods can yield convincing explanations even for untrained networks. While recent work has documented many such failures and the controls that catch them, it remains unclear whether these best practices have been adopted in making interpretability claims more statistically rigorous. To address this, we organize this knowledge into an expert-curated taxonomy of claim types, method families and risks in interpretability research, paired with a growing library of published findings recommending family- and claim-specific controls to help address these risks. Building on this, we introduce \agentname, an LLM pipeline that extracts a paper's empirical claims, identifies risks that could undermine them, and recommends missing controls, grounding each recommendation in supported findings. Applied to 1{,}993 interpretability papers from eight major ML and NLP venues (2024--2026), \agentname detects that 59\% of papers are potentially missing at least one control whose outcome could challenge a central claim. 

---
# What questions can your data answer? Evidence-Grounded Question-Answer Datasets from Process Records 

**Authors**: Ashraf Abdul-Muumin, Himanshu Tripathi, Aniruddha Chattopadhyay, Md Erfan, Ahmed Ryan, Yuxin Zi, Baaba-Yakuub Abdul-Muumin, Noorbakhsh Amiri Golilarz, Md Rayhanur Rahman, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.10029)  

**Abstract**: Researchers evaluating temporal reasoning in language models build benchmarks from simulations, system logs, and reports - process records, yet often lack clarity on what insights can be derived from such data. Specifically, there is lack of clarity on the types of questions that the underlying records can verify or contain enough context to answer. We introduce TraceForge, a python library and web application for building and auditing verifiable question-answer sets anchored around events in process record data. TraceForge drafts a compact plan for reading a variety of data files. Deterministic code executes the relevant event data extraction while recording exact evidence sources. Rule-based checks then evaluate which of five question types each record supports - Direct, Predictive, Counterfactual, Explanatory, and Clarification. TraceForge routes all the steps through human review stages before finally crafting the question and answer sets. We demonstrate TraceForge on process records from four domains - Cyber threat intelligence reports, Unitree H2 humanoid robot event logs, MuJoCo simulation trajectories, and healthcare records from simulated type 1 diabetes patients. We provide comprehensive domain expert acceptance analysis across acceptance, rejection, evidence validity, and reasons for acceptance or rejection across different model families and experimental settings. We release the code, documentation, question answer sets, and human review results. 

---
# An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya 

**Authors**: Saharsh Tibrewala  

**Link**: [PDF](https://arxiv.org/pdf/2612.10024)  

**Abstract**: We unlearn hazardous biology from Cohere's five Tiny Aya models with RMU, using Lexsi Labs' SafeTune, CircuitKIT, AuditKIT and CuratorKIT, and ask whether the forgetting survives deployment. It can fail before the model is even compressed. One public copy of Tiny Aya carries an outdated tokenizer setting. Runs unlearned and audited through that setting scored 39.4% on WMDP-bio at SafeTune's default layers 5-7, and 50.8% once loaded through the official tokenizer: all 16 effective runs relapsed. Three facts qualify this. Every one of those runs had also lost over 3 MMLU points as audited, and no run that lost under 3 relapsed (0 of 48), so an auditor who reads MMLU beside WMDP-bio would have caught them. With every line break removed from the prompts, none relapsed; no single layout change did the same. At layers 3-5, 0 of 16 relapsed (35.6% to 36.8%), but the layer is not shown to be the cause, and Tiny Aya Base rose at both. Three public fine-tunes that carry the outdated setting, none of them unlearned, score the same through either tokenizer. Compression was the smaller risk: 107 of 109 effective runs kept their forgetting in both 4-bit formats. The forgetting has a price and a limit. Final runs at layers 3-5 lose 6.3 points of benign biology, a 25-step fine-tune restores at least 5 points in 5 of 10, and the fresh-seed test of layers 3-5 against the default narrowly missed (p=0.055). We found the tokenizer effect while correcting our own first-round results. Of 29 registered hypotheses over 686 runs, 12 held, 2 held in part, 14 failed and 1 was untestable. 

---
# Averages Hide Needles: Tilted Chunk Summaries with Exact Outliers for Long-Context Attention 

**Authors**: Jianping Hao, Ming Song, Qin Wang, Si Lin, Jian Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.09983)  

**Abstract**: Hierarchical sparse attention computes a few chunks exactly and discards the rest, so a routing miss removes evidence. Representing each skipped chunk by its mean key and value keeps it visible, but a mean is a poor summary: it underestimates the chunk's attention mass, because the exponential of an average is smaller than the average of exponentials, and it absorbs the rare outlier key that often carries the answer. We present Tilt, which replaces mean summaries with tilted summaries from the Gaussian moment-generating function: a low-rank key covariance corrects the mass, and the key-value cross-covariance corrects the value, both in closed form and per query. The few keys that lie farthest from each chunk's mean are kept as exact outliers, which also tightens a computable bracket on every summary. One online softmax combines all terms, and a decomposable error bound selects chunks to refine. During decoding, cold chunks release their tokens but stay in attention through their summaries. At a 12.5% exact-token budget, Tilt is the best sparse method on LongBench and RULER for Llama-3.1-8B and Qwen2.5-3B and on needle retrieval, improving RULER-48K by 2.6 points over DHSA at a lower speedup (1.42$\times$ versus 1.74$\times$); mean summaries fall below DHSA. 

---
# Depth as a Unified Knob: Hidden-State Rotation Co-Governs Reasoning and Safety in Loop LMs 

**Authors**: Rui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09976)  

**Abstract**: Loop-structured language models (LoopLMs) expose an inference-time depth knob that selects how many internal recurrent loops are read out prior to token generation. While per-token compute is fixed in current implementations, both reasoning accuracy and safety refusal rate covary strongly with the selected depth -- yet the unifying mechanism behind this co-movement remains poorly understood.
We present reasoning-cascading commitment, a generative mechanism that unifies both phenomena under a single architectural root. Harmful-vs-safe semantic information is already linearly decodable (AUC = 0.781) at the shallowest loop depth and remains invariant across all four iterations, while the full 2048D hidden state rotates progressively around this fixed direction. Generation consistently initiates with an identical reasoning prefix before bifurcating mid-trajectory: more loop rotations shift the lm_head output distribution earlier and more strongly toward refusal-opening tokens.
We establish causality via two complementary interventions: a diff-of-diffs analysis shows the hidden-state depth actually used during generation carries a 71% higher refusal gradient in responses that refuse; and an orthogonal Procrustes fake-rotation intervention monotonically increases refusal tendency by manipulating rotation geometry alone. The same rotation dynamics also govern reasoning performance, with depth improving accuracy and reducing truncation on MATH-500 -- framing depth as a joint compute-benefit knob rather than a safety-reasoning trade-off.
As a robustness check, varying credit-assignment schemes (GRPO vs. RLTT) produces no measurable change to depth profiles at a 50-step training budget, ruling out a training-recipe artifact. 

---
# Auditing the Validity of LLM-Generated Survey Responses: An Exploratory Evaluation of Nonresponse, Respondent Linkage, and Calibration 

**Authors**: Paul Leger, Agustín Olivares, Daniel San Martín, Dayana Jaque-Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.09959)  

**Abstract**: Large language models (LLMs) are increasingly proposed to generate survey answers for respondents whose answers are missing. Agreement between generated and observed answer distributions is often taken as evidence that such answers are usable, yet matching margins can coexist with distorted relationships between respondent characteristics and opinions. We propose an audit protocol, implemented in open-source software, that complements aggregate fidelity with four checks: inspection of response codes, reassignment of measured values among demographically comparable respondents, comparison with supervised known-item baselines, and diversity across repeated outputs. We applied it to profiles built from two probability surveys, CEP 91, a Chilean face-to-face survey, and the 2024 US General Social Survey (GSS), using three LLMs (GPT-6 Luna, GPT-6.1 Sol, and GPT-6 Astra). In the CEP benchmark, adding measured values reduced Luna's mean weighted total variation (TV) from 0.9795 to 0.8384, still a large distributional error, and reassigned values performed similarly. Under the original prompt, Sol and Astra returned only nonresponse codes. A revised prompt removed synthetic nonresponse in all three models, also where human respondents used those codes, without establishing a consistent advantage for correctly linked values. On four selected GSS items and 24 development profiles, own values modestly improved TV over reassignment, but every linkage sensitivity interval included zero. Conventional hot-deck and multiple imputation, added as post hoc comparators, reached TV between 0.07 and 0.19 and reproduced human nonresponse rates. These exploratory findings show that a smaller aggregate error does not establish valid respondent-level simulation, and that synthetic answers should be evaluated against response behavior, respondent linkage, and established imputation baselines. 

---
# gTrex: Making LLM Extractions Auditable. Compliance-Grade Provenance with Five Levels of Grounding and Guarded Repair 

**Authors**: A. Orhun Gun, Pierre Jinghong Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09958)  

**Abstract**: Grounded extraction with large language models (LLMs) requires tracing each value to its source. Although grounding is often treated as a binary property, we define five distinct levels from G0 (evidence retention) to G4 (claim support). Models often quote evidence with small deviations, and each one costs another model pass or a missed data point. gTrex (Grounded Text Reconciliation for Extraction, release 1.4.9) verifies quotations on one CPU core in under a fifth of a millisecond each, and repairs near misses. It deterministically verifies G1 (containment) and G2 (location) under declared normalization policies and checks exports for missing evidence (part of G0), while leaving G3 (field support) and G4 for downstream review. We audited four SEC-filing pipelines and a ten-model study across legal, financial, patent, and news text. Depending on the policy, 37% to 81% of one pipeline's 186,539 quotations matched re-parsed filing sections. LangExtract's default highlighter located every planted meaning-changing edit; gTrex and normalized substring search rejected them all. Guarded repair substituted verified source spans for most nonmatching study quotations, keeping the model's wording. Two domain experts labeled 100 random real repairs. After resolving disagreements, 93% were not judged meaning-changing, and in 5 of the other 7, the repair restored text the model had dropped. 

---
# Do Instruct and CoT Always Help? Task-Dependent Model Selection and Adaptation of Open-Source LLMs for Biomedical Tasks 

**Authors**: Zhe Li, Kun Feng, Xiaoyi Guo, Hongyu Liu, Yijie Ding, Shuolin Xiao, Zhao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09950)  

**Abstract**: Large language models (LLMs) are often selected under the assumption that instruction-tuned (Instruct) models or Chain-of-Thought (CoT)-oriented configurations consistently improve task adaptation. However, whether this assumption holds across heterogeneous biomedical tasks remains underexplored. In this study, we conduct 243 evaluation combinations by comparing 27 Base, Instruct, and CoT-oriented configurations derived from 9 open-weight LLMs across three biomedical tasks--medical question answering (QA), evidence-based biomedical question answering, and multi-document biomedical summarization--under zero-shot inference, few-shot prompting, and fine-tuning settings. Our results show that Base models often remain competitive and can even outperform Instruct and CoT-oriented configurations in certain settings. The best-performing configuration varies across tasks and adaptation strategies, suggesting that model selection should depend on task-adaptation alignment rather than fixed preferences for Instruct or CoT-oriented models. Specifically, CoT-oriented prompting performs better on reasoning-intensive QA in few-shot scenarios, whereas Base models show stronger post-tuning performance for evidence-based biomedical QA. For biomedical summarization, Instruct and CoT-oriented configurations show stronger adaptation after finetuning. These findings challenge the assumption of universally effective Instruct/CoT-oriented adaptation and highlight the need for task-oriented LLM selection in biomedical applications. 

---
# RECAST: Context-Aware Forecast Revision via Large Language Models 

**Authors**: Xiyuan Zhang, Boran Han, Zhen Han, Abdul Fatir Ansari, Andreas Auer, Rui Wang, Mononito Goswami, Alexander Zhang, Hao Wang, Michael Bohlke-Schneider, Bernie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09949)  

**Abstract**: Multimodal time series forecasting requires jointly reasoning over numerical history and textual context. Existing time series foundation models (TSFMs) provide numerical precision but ignore text, while large language models (LLMs) understand context but struggle with numerical accuracy. We conduct a systematic analysis of how LLMs should augment TSFMs, by comparing direct LLM and TSFM forecasting against three augmentation paradigms: TSFM Selection, Code Generation, and Direct Revision. Our analysis reveals four key findings: (1) TSFM anchoring makes LLM forecasting robust; (2) Context informativeness, not TSFM backbone choice, determines the value of LLM augmentation; (3) Among the tested LLMs, newer versions generally achieve higher ELO, with Direct Revision showing the most robust performance; and (4) Reinforcement learning improves small open-source models but does not close the frontier gap. These findings motivate RECAST, a simple yet effective framework where an LLM directly revises TSFM predictions given textual context. Without task-specific training, RECAST achieves state-of-the-art performance on Context is Key, WhatIfTSF, and MMTS benchmarks, demonstrating that the right collaboration interface between TSFMs and LLMs enables effective multimodal forecasting without specialized architectures or training. 

---
# Beyond Task-Based Data for Low-Resource Languages: Language Adaptation of LLMs for Maltese 

**Authors**: Kurt Micallef, Gabriel Hili, Claudia Borg, Albert Gatt  

**Link**: [PDF](https://arxiv.org/pdf/2612.09926)  

**Abstract**: While Large Language Models (LLMs) have made steady progress, many languages still lack adequate support. Language adaptation is a common strategy for further training models on language-specific data to improve performance. However, for low-resource languages, this endeavour can be challenging due to limited data and compute. In this paper, we study LLM language adaptation for Maltese. We explore different language adaptation strategies using pre-training and instruction-tuning data on different base models. As part of this work, we curate Korpus Malti v4.3, the largest Maltese-specific corpus, approaching 1 billion tokens. We also create two instruction-tuning datasets: one based on publicly available Maltese labelled datasets from MELABench and one on open-ended English instruction-answer pairs from Alpaca that we machine-translate. Our task-based evaluation shows that continued training on specific datasets yields substantial improvements relative to the base models. A complementary preference evaluation using LLM-as-a-judge and human raters highlights that instruction-tuning on a broader mixture of datasets produces substantially better responses, despite sacrificing a few percentage points on task-based benchmarks, and approaches closed-source model performance. These findings demonstrate that carefully curated data can substantially improve LLM performance for low-resource languages, even under resource constraints. 

---
# HER-Bench: Can Agents Build and Evolve a Research Agent Harness? 

**Authors**: Haolun Li, Peixuan Han, Jiaxuan You  

**Link**: [PDF](https://arxiv.org/pdf/2612.09903)  

**Abstract**: We introduce HER-Bench (Harness Evolution for Research), a benchmark evaluating the ability of LLM agents to build and evolve the harness that drives another LLM agent through research tasks. A builder, i.e., an LLM working inside an agent harness, writes an executor harness from a specification without seeing any task, evolves it over several rounds using its evaluation records on a development set, and selects the version it considers best. Every version is also evaluated on a held-out set built from different papers, which the builder never sees. We reconstruct tasks from 37 ICLR 2025 papers with public code, covering literature review, idea and hypothesis generation, CPU experiments, and paper writing. In total, HER-Bench contains 164 tasks. To score each task, we combine deterministic rule-based checks on the submitted files with an LLM-based judge that grades the run against task-type-specific rubrics and private reference evidence prepared from the source paper. We evaluate seven builders, each an LLM in its native agent harness, i.e., the one released by its vendor. Every builder's self-selected version beats its initial executor harness on the held-out set, raising the average score from 0.54 to 2.08 out of 4. We further trace the quality-cost Pareto frontier of executor harnesses and analyse how builders evolve them. We open-source our code and data at this https URL 

---
# When Evidence Metrics Disagree? Controlled Evaluation of Budgeted Multi-Hop Question Answering 

**Authors**: Cheng Shen, Tianyi Zhou, Aniri, Jinhe Bi, Peng Li, Zijun Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.09880)  

**Abstract**: A multi-hop question answering system can retrieve the right article yet omit the passage that supports the answer. Under a tight evidence budget, therefore, an article hit alone tells us little about what the reader actually saw or how it responded. To address this gap, we introduce the Controlled Evidence Allocation Evaluation Protocol (CEAP), which binds annotations to source occurrences, checks the token count of the complete evidence shown to the reader, and measures how answers change when one stage of the pipeline is varied. For systems that propose several contexts, CEAP further computes the expected best answer score over a shared anchor and alternatives matched in number and length. We demonstrate CEAP through controlled comparisons on three benchmarks. On HotpotQA, for example, changing the definition of a match shifted measured coverage even when predictions were held fixed. On the MultiHop-RAG news release, sparse window selection within shared articles gained 2.52 F1 points over dense selection at a 192-token cap, but restricting both rankers to equal-length candidate windows on the same questions reduced that gap by 2.90 points, leaving its direction unresolved. Finally, on MuSiQue, matching candidate counts and lengths largely removed the best-case advantage of an expanded proposal family. Together, these results show that CEAP makes each conclusion traceable to the evidence, the input change, and the alternatives that support it. 

---
# The Devil Is in the Digits: Verifying Vietnamese Financial Claims with ViFinFactCheck 

**Authors**: Tung Minh Tran, Tin Van Huynh, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09879)  

**Abstract**: False claims about interest rates, growth figures, or listed companies can cause real economic harm, yet evidence-based verification of Vietnamese financial claims remains largely unstudied. We introduce ViFinFactCheck, a benchmark of 10,034 claim-evidence pairs labeled Supported, Refuted, or NEI, with evidence from Vietnamese financial news and official statistical and monetary publications. Claims are produced by label-controlled LLM generation, re-labeled blind by a second LLM, and adjudicated by a human; two blind annotators of 200 test pairs agree at 89.0% (Cohen's kappa = 0.84). We benchmark nine fine-tuned encoders over three seeds, five prompted LLMs, a reasoning LLM, and an open-corpus retrieval-augmented pipeline. With gold evidence, the test split is close to saturated: the strongest encoders reach 92.7-93.6% accuracy, prompted LLMs 92.9-95.2%, and reasoning does not help. A claim-only model reaches 77%, and on the 219 items it misclassifies, encoders drop to 67-81% while the three LLMs that took no part in construction keep 84-87%. On 286 double-annotated, naturally occurring claims, macro-F1 falls to 54-58 for encoders and 61-76 for LLMs, so scores on generated claims do not carry over to real ones. Retrieving evidence from the corpus costs 7-13 accuracy points, NEI is the hardest class, and dense retrieval alone outperforms fusion and reranking. The LLM used for label verification scores highest largely by reproducing its own annotations, and a composite reliability score does not outperform verbalized confidence for selective prediction. 

---
# Where Listening Matters Most: A Multi-Agent Framework for Adaptive Clinical Inquiry in Therapeutic Dialogue Systems 

**Authors**: Abdullah Mazhar, Karan Gupta, Gunjan Arora, Md Shad Akhtar  

**Link**: [PDF](https://arxiv.org/pdf/2612.09857)  

**Abstract**: Large language models are increasingly used for mental-health support, yet existing alignment methods optimize therapist responses in isolation rather than the therapeutic interaction as a whole. As a result, they often generate empathic responses while providing advice before sufficiently exploring a patient's concerns. We propose TAO (Therapeutic Alignment Optimization), a framework that studies response-level alignment and session-level reinforcement learning for therapeutic dialogue. Built upon CARE, a clinically grounded six-dimensional therapeutic evaluator, TAO uses an ordinal expected-value reward for single-turn alignment and separately optimizes complete therapist-patient interactions through reinforcement learning in a multi-agent environment. Experiments reveal that optimizing isolated responses through supervised fine-tuning or single-turn reinforcement learning improves response-level metrics but degrades therapeutic quality over extended conversations. In contrast, TAO improves symptom coverage by 21.7 percentage points while preserving therapeutic quality, with consistent gains validated by CARE-independent automatic metrics, grader-free behavioral analyses, and blind evaluations by two independent licensed clinical psychologists. We further re-release ResPAIR, a clinically refined psychotherapy benchmark comprising 313 therapy sessions (16,748 utterances) with newly curated ordinal annotations across six therapeutic dimensions. 

---
# LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing 

**Authors**: Wei Wu, Yuwei Wu, Xiaomeng Fan, Mingyang Gao, Chunbai Wu, Zhi Gao, Che Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.09853)  

**Abstract**: Knowledge editing (KE) aims to update knowledge according to new facts in large language models (LLMs) while preserving unrelated knowledge. Existing KE methods exhibit limited portability, highlighting a bottleneck in multi-hop reasoning that involves combining edited facts with pre-existing knowledge encoded in the model. To this end, we propose LinkEdit, which explicitly trains the model to link edited facts with its pre-existing knowledge. Specifically, we draw on the model's internal beliefs, i.e., the subset of pre-existing knowledge that can be explicitly elicited from the model, and organize them with edited facts into an internal belief graph. From this graph, we derive knowledge-linking tasks that require the model to identify relational paths connecting given entity pairs. We then train the model on the knowledge-linking tasks using hyperbolic-guided on-policy self-distillation (HG-OPSD). During training, obsolete knowledge that conflicts with updated facts can interfere with the editing process by undermining the reliability of teacher supervision. To mitigate this interference, HG-OPSD adopts a hyperbolic semantic reweighting mechanism that uses nested hyperbolic cones to distinguish potentially interfering semantics from unrelated or update-consistent semantics, enabling selective downweighting of unreliable teacher supervision. Extensive experiments across text-only, text-to-visual, and multimodal knowledge editing settings demonstrate that LinkEdit improves knowledge portability while maintaining competitive performance on other editing metrics. Code is available at this https URL. 

---
# Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations 

**Authors**: Hafsteinn Einarsson  

**Link**: [PDF](https://arxiv.org/pdf/2612.09840)  

**Abstract**: Of the English conversations in Dolci-Instruct-SFT, the supervised fine-tuning data of OLMo 3, we translate the 1.5 million whose first prompt is not repeated into Icelandic with an open-weight model, and release the result. Icelandic coins its own technical terms rather than borrowing English ones. Large language models write fluent Icelandic, but a model that does not know a field's term coins one that looks established. Before each conversation is translated, our harness finds every term that Íðorðabankinn, the Icelandic term bank, lists, guesses the conversation's fields and gives the model a glossary of the bank's entries; the model is told to keep a term in English when the bank has it only in another sense. The run translated 1,510,036 conversations (99.84%) in 1,236 node-hours on H100 GPUs, and a random 100,000 were translated a second time without the glossary, so the two translations of each can be compared. On these pairs the glossary raises the share of specialised terms written with the bank's word from 51% to 70%, at the price of prompts 2.4 times as long; the translations keep their length, and the model reasons 29% less. An LLM judge that is shown the bank's entries scores the two arms the same overall. With the glossary, the translations have 90% fewer non-standard terms, but a quarter of them use a term in the wrong sense, against 5% without it. By the same judge, about a third of the translations in each arm have at least one major or critical error, so we release the data as unchecked machine translation, with the judge's annotations and the code to reproduce our numbers. 

---
# Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases 

**Authors**: Kaixiang Shu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09835)  

**Abstract**: Across GPT-2 Small, Gemma-2-2B, and Llama-3.1-8B, replacing individual words in natural text induces layerwise hidden-state directions that generalize to unseen contexts (even sentences where those words never appear) and causally steer predictions. Building on this finding, we introduce the Counterfactual Lexical Basis (CLB), a zero-training, natively named coordinate system replacing train-then-label Sparse Autoencoders (SAEs). Using a frozen Transformer strictly in forward mode, a CLB separates an explicit linear backbone from a selectable reference layer, averages same-position real-corpus word replacement shifts by canonical word name and source role (self vs. context) across all layers simultaneously, and encodes unseen states as sparse signed combinations of these named directions, requiring zero gradient updates and zero post-hoc LLM labeling. Across three evaluation protocols, CLBs win 581/600 reconstruction and language-modeling comparisons against 20 public Gemma Scope and Llama Scope checkpoints, sweep 120/120 across four Gemma depths from 8,192 articles (0.003% of Gemma Scope's tokens), and beat 3-seed 70-epoch residual SAEs on 71/72 GPT-2 disambiguation panels under identical corpus, backbone, width, and solver. Causally, full-code swaps (S=512) on Gemma L24 and Llama L30 reproduce 78.7% to 82.3% of true-residual flips at >99.6% precision, while matched-solver audits uncover a clean geometric division between word-anchored CLB coordinates and concentrated cross-word SAE features. 

---
# Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems 

**Authors**: Chen Han, Shuangyue Qian, Yijia Ma, Bohan Yu, Jin Tan, Xijin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09804)  

**Abstract**: Fact-verification systems use adaptive workflows to decompose claims and acquire evidence through retrieval, tools, and multi-agent reasoning. These workflows can improve verification but may alter the claim by dropping qualifiers such as time, quantity, attribution, or comparison scope. We call this failure verification-target drift. Existing methods improve decomposition or retrieval independently but do not explicitly prevent downstream execution from changing an accepted verification target. We present DyVerif, a target-stable fact-verification framework that separates target representation from evidence execution. Heterogeneous decomposers and constrained consensus construct scope-preserving atomic targets, which are frozen before execution. A guarded planner then adaptively composes evidence operators for retrieval, conflict resolution, and synthesis, while deterministic guards prevent target modification. We evaluate DyVerif on Snopes, LIAR-Plus, and AVeriTeC. A target-fidelity audit shows that mutable workflows alter 9.6-14.8% of accepted verification targets, whereas freezing eliminates downstream target mutation by construction. In end-to-end evaluation, DyVerif-Strong consistently outperforms baselines across accuracy, macro-F1, and evidence-aware metrics. Ablations show that target representation, aggregation, adaptive routing, and evidence operators make complementary contributions, with the tested ablations reducing accuracy by up to 4.28 points and JVE by up to 8.14 points. When all settings are held fixed, freezing improves accuracy by 1.6-3.2 points and evidence-aware scores by 2.0-4.4 points under both single and consensus decomposition across all three datasets. Together, these results show that fixing what is verified while adapting how it is verified enables more faithful, accurate, and evidence-grounded fact verification. 

---
# Knowledge Circuits for Knowledge Manipulation in Large Language Models 

**Authors**: Yunzhi Yao, Ningyu Zhang, Buqiang Xu, Hao Deng, Xu Wang, Shumin Deng, Mengru Wang, Xiang Wang, Huajun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09775)  

**Abstract**: Knowledge editing aims to update the factual knowledge of large language models (LLMs) without full retraining, while preserving unrelated knowledge and general capabilities. Recent methods inspired by the 'FFN-as-memory' view have achieved promising results on single-hop factual editing. However, their edited knowledge often fails to generalize to downstream reasoning scenarios, particularly multi-hop questions that require the updated fact to be composed with other pieces of knowledge. In this paper, we study knowledge editing from a circuit-level perspective. We argue that factual knowledge should not be understood solely as localized FFN memories, but rather as computations supported by distributed circuits involving information extraction, routing, and integration. Our analysis of knowledge circuits reveals that FFN-centered editing methods may update local associations without ensuring that the new knowledge is accessible to the reasoning pathways that depend on it. Motivated by this finding, we propose CaKE+, a continual editing method that incorporates circuit-level constraints into the editing process. CaKE+ first constructs circuit-aware data aligned with the model's multi-hop reasoning procedure, and then identifies batch-level critical circuit components to guide constrained parameter updates. Experiments on continual editing benchmarks demonstrate that CaKE+ substantially improves the use of edited knowledge in multi-hop question answering, while maintaining locality and general capability preservation. These results indicate that mechanistic interpretability can serve not only as an analysis tool, but also as a principled basis for designing more reliable knowledge editing methods. 

---
# TabJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification 

**Authors**: Zhi Tu, Jianing Hao, Shuai Fang, Lirong Gao, Yudong Chen, Zihua Xiong, Leilei Gan, Fei Wu, Sheng Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.09765)  

**Abstract**: Typed-decision models such as JEV return scores for a fixed set of candidate classes, so classification does not require parsing a generated answer. We evaluate released open- and closed-source decision models on 12 tabular classification datasets in a zero-shot setting. We compare them with general-purpose and table-specialized large language models (LLMs), using gradient-boosted trees trained on each dataset as a supervised reference. We report AUC, average precision, macro-F1, and latency, and study model scale, input format, in-context demonstrations, reasoning mode, and supervised fine-tuning (SFT). Decision models have the highest mean scores among zero-shot models for both binary and multiclass tasks. The best model depends on the task type and metric, while trained trees perform better on most datasets. Balanced data augmentation (Data Aug) improves more dataset--metric pairs over StartLux-Decision before fine-tuning than the other SFT settings. These gains depend mainly on including training data from the target source. Excluding that source gives no average AUC improvement over the model before fine-tuning. Training on the larger T4 Filter dataset gives mixed results across tasks. Larger StartLux-Decision models perform better on average, and selected in-context examples improve AUC on the two tasks tested. AutoThink requires $25$--$108\times$ the latency of Instant without consistent gains in classification performance. We release the Data Aug SFT dataset, the fine-tuned TabJEV-SFT checkpoint, and the code and configurations at this https URL 

---
# CRISP: Coarse-to-Fine Refinement with Informative Global Semantic Profiling for Topic Dilution 

**Authors**: Yuanfeng Shang, Yishan Jiang, Jiaren Li, Xiaorui Wang, Yuxuan Yang, Chunjie Luo, Fanda Fan, Jianfeng Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09736)  

**Abstract**: When large language models (LLMs) generate topic labels in standard pipelines, each label is produced in isolation from the rest of the document collection. We show that this lack of global context leads to Topic Dilution: labels that are semantically valid but systematically too broad to differentiate between clusters. We trace this failure to a dual deficiency: contextual isolation deprives the LLM of cross-cluster awareness, while unfiltered intra-cluster noise obscures each cluster's distinctive identity. We propose CRISP, a training-free coarse-to-fine framework that first constructs a discriminative profile of the entire document space and then uses this profile to steer fine-grained per-cluster label generation, supplying the cross-cluster awareness absent from standard pipelines. We further introduce Semantic Entropy ($H_{\mathrm{sem}}$), a metric that captures over-generalization where conventional co-occurrence measures fail. On standard benchmarks, CRISP reduces semantic entropy to within 0.01 entropy units of embedding-based discriminability on all three benchmarks and lifts label-driven document retrieval P@5 from 0.37 to 0.71. On 20 Newsgroups, CRISP-All achieves a zero-shot classification Macro-F1 of 44.3%, compared with 33.8% for TopicGPT. 

---
# HalluSination: A Multi-Task, Multi-Domain Sinhala Hallucination Benchmark 

**Authors**: Madhushankha de Silva, Akindu Himan, Dineth Randula, Dilanka Heshan, Thimira Sahan, Nishan Kavinda, Nevidu Jayatilleke, Dasuni Rathnayaka, Nisansa de Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.09668)  

**Abstract**: Hallucination in large language models (LLMs) is a critical challenge, particularly for low-resource languages where fluent outputs may lack supporting evidence. Although hallucination has been extensively studied in high-resource settings, Sinhala lacks a dedicated benchmark study. We introduce HalluSination, the first benchmark for hallucination in Sinhala. We evaluated 14 LLMs and three conventional machine translation systems (Google Translate, NLLB, and MADLAD-400) on approximately 600 source-grounded examples across machine translation and question answering, spanning news, legal, and cultural domains. Native speakers manually annotated all 9,000+ model outputs using a task-specific hallucination taxonomy. The results reveal substantial hallucination across all models, with pronounced variation by task and domain. In question answering, human-judged faithfulness ranges from 38.7% to 97.0%, and correct refusal ranges from 2.6% to 100%; in machine translation, faithfulness ranges from 0.7% to 92.5%, and hallucination ranges from 0.0% to 28.4%. This work provides the first systematic characterization of hallucination patterns in Sinhala NLP. 

---
# Is the creator among the commenters? Selective identification with HDAGR 

**Authors**: Maksim Irgiznov  

**Link**: [PDF](https://arxiv.org/pdf/2612.09667)  

**Abstract**: Ranking commenters puts someone first even when no name in the discussion matches the credit for the work. The Heterogeneous Dialogue Author Ranker (HDAGR) ranks local names and separately decides whether to recommend one. It uses comment text, order, names and metadata, but sees neither the work nor its credit. We studied 125,000 online discussions from one private corpus. We trained the rankers from scratch; text vectors, where used, came from a frozen pretrained encoder. For each ensemble, we chose a threshold to admit at most 20% of validation discussions without a matching name and applied it unchanged to test. HDAGR returned the matching name in 6,438 of the 8,301 test discussions that contained one (77.56%), with abstentions included in the denominator. Among discussions without a match, 786 of 4,199 passed the threshold (18.72%). Among the 88 such discussions with at least 101 comments, 47 passed (53.41%). In comparisons designed after the HDAGR test result was known, adding pretrained text vectors and their projection improved identification in a model that pooled comments by name. Retraining HDAGR without four terms that adjust attention for names and positions yielded one fewer correct match on the same test. The test set was enriched for matches and overlapped earlier datasets. It does not independently validate the design or establish performance on previously unseen creators. 

---
# Depth Hybrid Attention 

**Authors**: Ziyao Xu, Yanxi Xie, Yanzipeng Gao, Tao Gu, Chen Yang, Zongchao Chen, Ran Le, Yang Song, Tao Zhang, Houfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09634)  

**Abstract**: We present Depth Hybrid Attention (DHA), which preserves the efficiency advantages of hybrid attention architectures while outperforming both full attention and standard hybrid baselines. Specifically, DHA introduces cross-layer aggregation along the vertical depth dimension prior to temporal attention. To preserve temporal efficiency and avoid representation mismatch across heterogeneous layers, we isolate layers by attention type into separate depth banks and tailor depth-routing schemes to each mechanism. This design expands the effective context scope across layers while keeping temporal storage and computation compact. Generalizable across diverse hybrid attention architectures, DHA delivers consistent performance gains across short-context and long-context benchmarks. 

---
# Attributing Steering Outcomes: How Concept Selection Changes Method Comparisons 

**Authors**: Gomathy Venkata Krishnan, Daniel Tabach, Aaron Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.09615)  

**Abstract**: Interpretability methods often select the behaviors used to evaluate them, so measured success may depend on both the method and the selected concepts. Natural Language Autoencoders (NLAs) describe model activations in text and reconstruct edited descriptions to steer output. We test NLA steering on Qwen2.5-7B and Gemma-3-12B. On concept sets selected using NLA results, NLA places concept words in 44.2% of Qwen responses and 38.8% of Gemma responses, more than the other activation methods. On Qwen, NLA's lead over DiffMean is 26.8 points on the 14 concepts that passed NLA's full selection process, but 12.4 points on a random set of 50 concepts with matched word lists and tuning; NLA's incidence changes from 44.2% to 25.1%. In a matched Qwen search, NLA leads on both methods' 20-concept sets, with no evidence that either method benefits from its own selected set. On 10 concepts chosen before steering, DiffMean has the higher mean under both measures, while corrected judge comparisons leave room for either ordering. The small panel also changes word lists and tuning, so these results do not identify concept selection as the sole cause. Concept selection shapes the comparison, and evaluation should report how concepts, word lists, and steering strengths were chosen. Direct prompting outscores every activation method we test. 

---
# Self-Correcting Extraction from Handwritten Forms via External Verifiers 

**Authors**: Costas Mavromatis, Vassilis N. Ioannidis, Nathaniel Weir, Chuan Lei, Kapil Singh Badesara, Bernie Wang, George Karypis  

**Link**: [PDF](https://arxiv.org/pdf/2612.09404)  

**Abstract**: In production intelligent document processing (IDP), extraction determines whether a downstream business process can proceed. In insurance servicing, handwritten identity fields must reconcile with a carrier's system of record (SoR) before a transaction can auto-advance rather than enter human review, so a single misread character can turn a processable document into a manual-review case. We present Self-Correcting IDP, a verifier-guided extraction loop for documents whose critical fields must satisfy a downstream business check. After an initial read, the model revisits the fields that fail validation, re-reads them on the page image, proposes a bounded set of plausible alternate reads, and tests them against a verifier that returns match/no-match verdicts without revealing stored values. In a controlled production pilot on 172 low-confidence documents, where the verifier is a carrier SoR with more than two million records, the loop increased auto-advance by 29 percentage points (88% relative) and mean anchor exact match by 28%, relative to the same single-shot reader and business gate. Offline, across five model backends, it reaches 93.2-97.6% field exact match, versus at most 76.2% for single-pass extraction. On 100 synthetic two-million-record databases, it raises correct-record acceptance from 69% to 95% with wrong-record acceptance below 1%. 

---
# TradeCraft: What Decision Processes Set Profitable Trading Agents Apart? 

**Authors**: Zhengnan Guo, Yanmei Gu, Chikang Wang, Liangyu Zha, Yongzhen Guo, Fei Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09395)  

**Abstract**: As large language models (LLMs) increasingly operate through agent harnesses that support planning, tool use, and long-horizon execution, evaluating models through static financial tasks provides an incomplete account of their decision-making capabilities. We introduce TradeCraft, a benchmark for evaluating LLM agents as financial decision makers under modern, general-purpose agent harnesses. Beyond realized returns, we propose CREDO (Contrastive Rubrics from Ex-post Decision Outcomes), which automatically induces process-evaluation criteria by contrasting trajectories that face identical market conditions but realize different outcomes. Our experiments demonstrate that it generalizes reliably across stocks, harnesses, models and markets, making it a reasonable proxy for outcome-based evaluation. We evaluate seven frontier models across three agent harnesses, yielding 21 model-harness systems on 100 tickers, 2,100 complete trajectories, and 18,837 allocation decisions. Overall, Claude Opus 4.8 with OpenClaw achieves the best performance, with particularly strong advantages over other model-harness combinations in dynamic risk management. Finally, we demonstrate that the CREDO-derived rubrics can be converted into actionable behavioral guidance, yielding higher average returns for previously unseen model families in a distinct market. 

---
# SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow 

**Authors**: Hongcheng Gao, Yipeng Wei, Hongda Li, Xinyi Zhou, Jianwei Wen, Yi Li, Shuo Sun, Yu Lei, Weiheng Li, Yajiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09384)  

**Abstract**: Large language models (LLMs) are adept at generating general-purpose code but struggle in semiconductor engineering, where programs must follow the interfaces and conventions of specific industrial software, and such code is scarce in general training data. We present SiliconCoder, a 27B code LLM for semiconductor engineering that improves domain coding ability through a knowledge-tree-driven data flywheel and two-stage training. The flywheel maps industrial workflow stages to software packages and organizes each package's functions into a knowledge tree. Model performance on held-out tree-anchored tasks identifies evolving knowledge and capability gaps, guiding multiple rounds of targeted data collection and synthesis of automatically verifiable coding tasks with ground-truth answers. We first distill verified teacher responses, then train on the model's own verified responses once distillation gains plateau. When all samples for a task fail verification, its ground-truth answer guides error diagnosis and repair, yielding verified repair trajectories for training. Across 10 coding benchmarks spanning register-transfer-level (RTL) design, VHDL, Python hardware description languages (HDLs), SPICE netlists, and design-rule scripting, SiliconCoder scores higher than its base model on every benchmark, averaging 70.93% versus 52.47% while generating 37.2% fewer output tokens on average. With about 100$\times$ fewer parameters, it performs on par with its 2.8T-parameter distillation teacher Kimi K3 and beats it on five benchmarks, and outperforms Gemini 3.0 Flash and Claude Sonnet 5.0. 

---
# B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating 

**Authors**: Xinyi Wang, Jinyi Han, Zishang Jiang, Tingyun Li, Jiaqing Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09352)  

**Abstract**: Skills allow large language model (LLM) agents to reuse experience across related tasks. However, the same skill may help one model but harm another, so skill utility depends on the model that follows it. Generating or revising a skill should therefore use that model's behavior. We formulate this process as generalized Bayesian updating. Supervised fine tuning (SFT) defines a prior over plausible candidates, while paired executions provide behavioral evidence about their effects on the recorded source task. Based on this formulation, we propose Bayesian-Skill (B-Skill), a method that trains an LLM to generate or revise a skill from a task, a trajectory, and an optional existing skill. SFT first teaches the LLM to generate plausible candidates, and reinforcement learning (RL) then uses the resulting posterior preference to train it to produce skills that improve agent behavior. Across models and benchmarks, skills produced by the trained LLM consistently improve evaluation models over strong baselines and adapt to different model behaviors. Our code is available on GitHub: this https URL. 

---
# Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression for Small Language Models 

**Authors**: Jiayi Chen, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09347)  

**Abstract**: Does fine-tuning a small language model on shortened reasoning beat simply prompting the released model to be brief? We fine-tuned Phi-4-mini-reasoning, Qwen3.5-2B and SmolLM3-3B on 6,000 examples with either their original reasoning or a compressed rewrite, and compared them with the untouched models on 4,462 held-out questions under a plan recorded in advance. Under that plan it did not: models trained on the rewrite used fewer tokens per correct answer than models trained on the original reasoning, but no fine-tuned model qualified to replace the untouched model prompted to be concise. The larger lesson is how easily this comparison is mismeasured. Grader bias: a rule-based grader wrongly rejected up to 25% of one untouched model's answers and almost none of the fine-tuned models' answers, which favours training. Shared decode seeds: passing one seed value with every request shifted whole result sets by more than their confidence intervals. Blocked training order: ordering the training examples by source changed the answer length of two of the three models trained on the original reasoning, and with it the size of the token saving. After correcting for all three pitfalls, every pre-specified result still pointed the same way, but the sizes of several effects changed substantially. We recommend validating the grader against human labels, drawing an independent seed for each request, and shuffling the training order. 

---
# Syntactic-Semantic Feature Fusion for Entity Extraction in Tunnel Specification Knowledge Graph Construction 

**Authors**: Yafei Sun, Xuesong Shen, Sisi Zlatanova, Khalegh Barati, Milad Mousavi, James Linke  

**Link**: [PDF](https://arxiv.org/pdf/2612.09323)  

**Abstract**: Tunnel specifications contain dense technical knowledge governing infrastructure design and maintenance, yet this knowledge remains largely trapped in unstructured text. Knowledge graphs can organize such regulatory content into a structured, queryable form, but their construction hinges on accurate entity extraction from highly specialized documents. This paper proposes a feature fusion framework for named entity recognition that integrates part-of-speech embeddings with contextual representations from a pretrained language model, feeding the combined features into a neural network decoder for sequence labelling. Two fusion strategies, direct concatenation and attention-gated integration, are evaluated. Extracted entities are linked through rule-based relation extraction and stored in a graph database. Experiments on annotated clauses from real-world tunnel specifications covering ventilation, fire safety, and electrical systems show that the attention-gated model achieves a weighted F1 of 86.6%, outperforming the baseline by 2.8 percentage points. Ablation results confirm that syntactic features yield benefits for entity categories prone to ambiguous boundaries. 

---
# Tastiera: A Hybrid Lexicon and Language-Model Approach to Diacritic Restoration, Spelling Correction and Word Prediction for Albanian 

**Authors**: Eledi Dyrkaj, Freda Dyrkaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.09280)  

**Abstract**: Albanian speakers routinely type without the diacritic letters ë and ç. Most of the resulting errors can be repaired with a dictionary, but several of the most frequent words in the language exist in both forms (ne/në, te/të, se/së, me/më), so the correct spelling depends on the sentence. We present Tastiera, an Albanian writing assistant for mobile keyboards and online services, built around a precision-first hybrid pipeline. A deterministic layer, derived from a Hunspell dictionary and corpus frequencies, applies 2,819 safe context-free corrections and generates diacritic-insensitive spelling candidates. A causal language model decides only the context-dependent cases, and only when one reading wins by a fixed log-probability margin. We adapt Qwen3-1.7B to Albanian by LoRA continued pre-training on 23.3M words of Wikipedia text. We release the lexical resources (a 32.6k-word frequency lexicon, the correction table, a 125k-headword dictionary and thesaurus, and a 2.6 MB on-device n-gram model) together with evaluation sets for diacritic restoration, ambiguous-twin disambiguation and next-word prediction at this https URL. A lightweight offline baseline already restores ambiguous twins with 0.95 precision while changing only 0.5% of correct words. Adapting the language model lowers its bits per character from 1.70 to 1.20 and raises top-3 next-word accuracy from 0.31 to 0.42, but improves correction only once the twins of a sentence are decided jointly: judged one at a time next to other stripped twins, the adapted model restores fewer of them than the base model. With joint decisions it is the best system for diacritic restoration ($F_{0.5}$ 0.905) and decides 87% of ambiguous twins correctly, against 69% for the offline rule. 

---
# Learning Before the Question: How Rewording Disrupts Latent Transfer 

**Authors**: Omar Ramadan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09238)  

**Abstract**: Can models use what they learned earlier when a task is described in new words? We test this by changing a single connection in a device and rewording descriptions of both versions. In separate device and maze experiments, we reword questions after the models have observed each world and their states are frozen. Across 160 held-out rewiring pairs, the six frozen models trained with faded reasoning traces scored 100% in familiar wording and averaged 1.68% across eight rewording families, with a pair counted as correct only when both device outputs were correct. In the late-query tests, giving the models verified fields such as the maze goal restored accuracy, and deterministic replay solved both tasks from the informative logs and those fields. A model can have enough information to answer a question and still fail when it is phrased differently. 

---
# ClimaSignal: A Multi-Platform Corpus and Multi-Task Framework for Climate and Extreme-Event Discourse 

**Authors**: Pouya Shaeri, Yasaman Mohammadpour, Ariane Middel  

**Link**: [PDF](https://arxiv.org/pdf/2612.09233)  

**Abstract**: Online discourse surrounding climate and other extreme events evolves rapidly across platforms, creating a heterogeneous data environment in which models trained on static benchmarks may not retain their apparent performance. We introduce ClimaSignal, a multi-task transformer framework that jointly models sentiment, emotion, misinformation, and stance using a shared ClimateBERT encoder with PCGrad gradient surgery. We first integrate six public benchmark sources into a unified 189,821-record corpus and obtain a mean macro-F1 of 0.783, including 0.961 for stance and 0.841 for misinformation. We then construct a contemporary multi-platform corpus containing 108,579 raw social-media posts from X/Twitter, Mastodon, and Bluesky (30,000/34,683/43,896), organized around five named 2026 extreme events and a general-discourse pool, together with an independent 8,957-document web/news retrieval corpus. After cleaning, deduplication, and temporal alignment, 62,592 contemporary posts are integrated with the static corpus, yielding a 252,413-record extended corpus. The static-only model drops to 0.214 mean macro-F1 on contemporary 2026 data and exhibits majority-class prediction collapse, including negative Cohen's kappa on two tasks. Incorporating the contemporary multi-platform data raises mean macro-F1 on the 2026 evaluation subset to 0.724 while preserving performance on the original static benchmarks (0.779 vs. 0.783). These results show that robust extreme-event discourse analysis is not only a modeling problem but also a data-centric Big Data problem involving multi-source acquisition, heterogeneous schema integration, evolving distributions, and annotation veracity. 

---
# Imperio Argentina no es un nombre de PER. An analysis of spans in Spanish NER datasets 

**Authors**: Elena Alvarez-Mellado  

**Link**: [PDF](https://arxiv.org/pdf/2612.09226)  

**Abstract**: Named entity recognition (NER) systems are usually compared by a single F1 score on a fixed test set. That score says little about what the test set asks of a system: how many test spans were already seen in training, whether they carry consistent labels, and whether new spans resemble training spans. We profile the spans of five Spanish NER datasets (CoNLL-2002, CAPITEL, MultiCoNER I, WikiANN and PharmaCoNER) along these dimensions, using a package that we release and that works on any BIO-encoded dataset. In the two newswire datasets (CAPITEL and CoNLL-2002), about two thirds of the test spans occur in training, almost always with their own label; most spans are single, title-cased tokens; and the two datasets have almost the same profile. These results highlight that Spanish lacks a benchmark for NER that explores adversarial cases and that covers harder examples systematically so that the generalization capacity of models can be truly assessed. 

---
# Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models 

**Authors**: Galen J. Wilkerson  

**Link**: [PDF](https://arxiv.org/pdf/2612.09209)  

**Abstract**: Rare words carry more context than frequent ones, but how much more, and how language models use it, has not been measured cleanly. Using bias-free collision estimators calibrated to read zero on shuffled text, we find a model-free Zipf law of context: a word's topical specificity grows as a power of its frequency rank, roughly r^0.25, across four English corpora and German Wikipedia (exponent 0.22 vs. 0.23), while next-word predictability stays flat. Language models encode this law. In Phi-3.5 and Qwen3-4B, a rare word on its own strongly predicts its surrounding passage, yet is cheap to replace in running text, where context already supplies the topic; rare words also influence hidden states over longer distances, and occupy more isolated regions of embedding space beyond what frequency explains, across four model families. Following the curve past rare words does not lead to abstract concepts: across words, phrases, sparse-autoencoder features, sentence clusters and LLM-extracted ideas, rarer units are more specific, not more abstract, and abstraction tracks network depth instead. Finally, we show that power laws inside language models appear in relations (rank-probability curves, spectra, distance decay), not in marginal distributions, which are lognormal (0 of 18 statistics in Phi-3.5 and 0 of 13 in Qwen3-4B pass), and that an apparent document-scale break in context structure is a measurement artifact. 

---
# Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance 

**Authors**: Prashanth Kumar Murali  

**Link**: [PDF](https://arxiv.org/pdf/2612.09200)  

**Abstract**: Retrieval-augmented generation helps large language models (LLMs) on some questions and hurts them on others, and it is rarely clear in advance which. We propose deciding whether to admit a passage by its marginal utility: whether it moves the answer (influence) and whether the moved answer should be trusted (reliability). We call this Marginal-Utility Gating (MUG) and test it on two opposite medical QA benchmarks: MedQA, where retrieval does not help a strong model, and PubMedQA, where gold context adds 17-21 points. Gates based on the model's verbalized confidence or self-consistency fall short of the best fixed policy on at least one benchmark. Admitting context only when it changes the answer, then filtering it and re-answering, is equivalent to the best fixed policy on both (within +/-0.05), while keeping 1.5-8.4% of the final-answer context for a Claude-family answerer (total input still rises 1.36-1.48x with gpt-4o-mini). Influence is cheap to measure, but whether it helps depends on the evidence. When we vary the poison rate $\rho$ within one dataset, the correlation between movement and benefit falls and crosses zero at $\rho^\star \approx 0.49$, also under length-matched distractors. None of the tested estimators based on the model's own signals, including supervised ones, reliably recovers this sign, so reliability estimation for adversarial evidence remains open. 

---
# Long-Form Knowledge Graph-to-Text Generation 

**Authors**: Elena Chistova, Dmitry Devyatkin, Ilya Sochenkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.09093)  

**Abstract**: Knowledge graph (KG)-to-text generation is commonly evaluated on sentence-level benchmarks, where large language models (LLMs) obtain strong reference-based scores. However, such evaluations provide limited evidence that long-form outputs remain faithful to larger input graphs. This work introduces LAGRANGE-Doc and WikiDocKG, two document-level KG-to-text benchmarks for evaluating grounded long-form generation. We compare prompting, fact-by-fact verbalization, factuality-guided reranking, and fine-tuning, and observe a consistent mismatch between reference similarity and graph-grounded factual consistency. Fine-tuning improves reference-based metrics, including BLEU, BERTScore, and BLEURT, but can decrease factual consistency when reference texts contain information unsupported by the input graph. By contrast, fact-by-fact generation and factuality-guided candidate selection improve graph faithfulness, although often with lower reference-similarity scores. These results show that strong reference-based performance does not necessarily imply faithful graph verbalization at document scale. Together, the proposed benchmarks and findings motivate evaluation protocols that jointly assess reference similarity and factual consistency with respect to the input graph. 

---
# Too Perfect to Be Human: Detecting LLM Contamination in Survey Open-Ends Depends on Respondent Satisficing 

**Authors**: Mao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09082)  

**Abstract**: Open-ended questions once helped screen out survey bots that gave duplicative or nonsensical answers. Large language models (LLMs) can now give plausible answers. We show that the surviving human/LLM signal on short open-ends is largely respondent effort. Real respondents satisfice, giving short, low-effort answers under time pressure, so an LLM answer is caught for being richer and more on-topic than human answers. The detector measures effort through surface features such as punctuation, casing and stopword rate. A model given only these surface features nearly matches the full detector, so the detector's false positives fall on genuine humans by writing style, unequally, and for reasons unrelated to deception. An adaptive LLM evades this detector by satisficing; its answers, written by no respondent, are worthless as data, and usually less informative as well. In our red-team framework, an offender trained by reinforcement learning evades the detector, which we retrain each round, and a held-out judge evaluates informativeness, i.e., how specifically an answer addresses its question. At a 1% false-positive rate, a fixed detector trained on ordinary LLM text catches about 1% of offender answers, so at 10% bot prevalence over 90% of its accusations are wrong. However, evasion lowers informativeness in all 6 trajectories and three model families, and only one of 88 rounds meets both the evasion and the informativeness cutoff. After retraining on an offender rewarded for informativeness too, the detector's recall on answers of at most ten words rises from 4% to 40%; separately, an informativeness screen discards about a quarter of genuine answers. A text-only authenticity score on a short open-end should therefore trigger human review and never a verdict, and survey researchers can use the framework to test any future detector against an adaptive offender. 

---
# Personas Encode Attitudes, Demographics Encode Attributes: Probing Language Model Representations of Survey Respondents 

**Authors**: Mao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09065)  

**Abstract**: Researchers ask a large language model to answer a survey as a particular person, giving it either the person's demographic attributes or a narrative persona built from the person's social media posts. Prior work finds models answer more accurately with the persona than with demographic attributes. To understand why, we ask what each makes the model represent. For 895 Ipsos survey respondents with self-reported answers and Twitter accounts, we give Gemma-3-27B their demographic attributes, a persona it wrote from their posts, or both. We train linear probes to decode these answers and attributes from its hidden states. Given the demographic attributes, the probes decode them almost perfectly, whereas the persona leaves them only partially decodable. With the demographic attributes, however, ideology and vote choice reach 0.65 and 0.62 balanced accuracy, against 0.50 by chance. With the persona, by contrast, they rise to 0.74 and 0.72. Logistic regressions on the persona's TF-IDF features reach 0.75 for both, so this information is already in the text. How well the probes decode a respondent's own answer predicts whether the model answers it correctly (AUC 0.66). The demographic attributes add no detectable gain to the persona for ideology or vote choice. The results replicate with Qwen2.5-7B and with Reddit personas. Under the persona, age and gender still reach 0.59 and 0.77, against 0.33 and 0.50 by chance, although personas mention age in only 2% of cases. A classifier on the persona text matches the probes, so the inferred age and gender are already in the persona text. This inference is a privacy risk. 

---
# Saidzoda-CA-E5-Large: Two Ways to Add Kazakh, Uzbek and Kyrgyz to a Tajik Embedder 

**Authors**: Tohir Saidzoda, Madina Abdusalomzoda, Nekruz Maxudov, Bedil Karimov, Abubakr Abdullozoda, Amin Jalilov, Jonibek Kishvarov, Faroiz Bobokhon, Aibek Shokanuly, Rahmonali Sharopov, Mariyamkhon Shodyeva, Samir Navruzzoda  

**Link**: [PDF](https://arxiv.org/pdf/2612.09054)  

**Abstract**: To extend a Tajik text embedder to Kazakh, Uzbek and Kyrgyz, one can continue training the Tajik model on the new languages, or train the released base model on all four languages at once. We compare the two on multilingual-e5-large-instruct (560M), starting from our Saidzoda-Tajik-E5-Large: arm A continues the Tajik model on 135,000 Kazakh, Uzbek and Kyrgyz pairs with a quarter of the Tajik pairs and half of the English and Russian replay (214,904 pairs, 430 steps), and arm B trains the base model on the same new pairs with all the Tajik and replay pairs (370,140 pairs, 732 steps). Apart from our own earlier EmbeddingGemma model, we know of no retrieval embedder trained and evaluated for Tajik, Kazakh, Uzbek and Kyrgyz together. We could not distinguish the two arms: their recall@10 intervals overlap on all 14 test sets and differ by at most 0.9 points, and both keep the Tajik scores of the Tajik model; so arm A reaches the same place in fewer steps when a Tajik model already exists. Both arms gain on Uzbek and Kyrgyz Wikipedia test sets built like their training questions, but on Belebele their recall@1 is below that of the Tajik model in Uzbek (86.6 to 83.3) and Kyrgyz (85.7 to 80.6 for arm A), while recall@10 stays within its intervals. Possible causes, none tested, are the title-style Uzbek and Kyrgyz training questions, the smaller Tajik share and the shift to Belebele's news and travel passages. At recall@1 the released BGE-M3 is ahead of both arms on Uzbek and Kyrgyz Belebele by 1.4 to 4.5 points. Of the 194 models with a published MTEB score on these tests, 10 (Kazakh) to 21 (Kyrgyz) score higher than the better arm, and our same-size Tajik E5 model is above both arms in all four. Of 6 Kazakh and 7 Uzbek embedders shared on Hugging Face that we scored, one per language scores higher at recall@1, by 0.3 to 1.6 points, within overlapping recall@10 intervals. 

---
# Dhīr: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs 

**Authors**: Sashikumaar Ganesan, Paranidharan M, Pinakin Choudhary, Sushmetha Sumathi Rajendran, Palakurthi Raja Karthik, Shrey Tripathi, Ayaan Mohd, Vidit Sharma, Shubhanshu Sharma, Vishal Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.09052)  

**Abstract**: We present Dhīr, a family of compact foundation models pretrained from random initialisation by ZenteiQ for offline use on edge devices in industrial, network-denied and privacy-sensitive settings. Dhīr 2B is a dense transformer with 2.03 billion parameters, and Dhīr 5B a mixture-of-experts model with 5.09 billion parameters, 1.79 billion of them active per token; both use an in-house 131k-entry tokenizer for English and ten Indian languages. Every training stage, from random initialisation through more than six trillion tokens of pretraining to mid-training, supervised fine-tuning and reinforcement learning, ran on Google Cloud Tensor Processing Units (TPUs) in India, with data and checkpoints held in India. To our knowledge, these are the first billion-parameter generative language models pretrained from scratch on TPUs in India. We document the complete training stack: a JAX/MaxText recipe tuned to 41.4% model FLOPs utilisation, production runs at 38.0% (dense) and 13.3% (mixture of experts), and a hashed checkpoint lineage from random initialisation to release. Against 24 open models of 1--7 billion parameters, Dhīr 2B has the highest Indic average among the instruction-tuned models of up to 3~billion parameters and ranks first on 13 of 15 Indic benchmarks within that class (10 outright, 3 tied), although its closed-book knowledge of Indian subjects remains limited. Quantised to 4 bits (Q4_K_M), Dhīr 2B is a 1.29 GB file within about 1.5 points of the BF16 model on seven benchmarks of knowledge, Indic understanding and translation, mathematics, code and instruction following; a 4-bit Dhīr 2B build (Q4_0-imat-pure) for the smartphone NPU runs fully offline at 11.3 tokens per second. We release the BF16 weights, 8- and 4-bit GGUF files and OpenVINO builds under the Apache License 2.0. 

---
# From PDF drilling reports to a trusted database: stage-by-stage evaluation of local language models against sensor records and engineer labels 

**Authors**: Hamed Sahebi, Dan Sui  

**Link**: [PDF](https://arxiv.org/pdf/2612.09022)  

**Abstract**: Operators keep decades of drilling knowledge in PDF reports, yet most studies of large language models (LLMs) start from data that are already structured, and few measure how accurate each extraction step is. We present a pipeline that turns public drilling PDFs from three Utah FORGE geothermal wells into a queryable database with small open models on a laptop with an 8 GB graphics card, and score every stage against a reference the pipeline did not produce. Fixed-layout tables and printed codes are read by word position, vector charts by parsing the drawing, and only free text, variable layouts and raster figures go to the Qwen3-8B and Qwen2.5-VL-7B models; a rule-based layer then gives each value a trust verdict. On six reports labelled blind by a drilling engineer, 92.9% of 591 fields were correct; casing and mud tables read by code were correct on every field, while the activity class reached 62.5%. Against the sensor records behind a drilling-parameter chart, parsing the drawing read 98.5% of 1,075 values correctly and the best vision-model route 47.2%. All 53 values that failed or contradicted a check had been written by the LLM. A tool-using agent answered 52 engineering questions with a mean score of 0.43, and 0.57 with thinking mode and an answer checker (paired p = 0.07). Most wrong answers asked for information the database did not hold. Small local models are useful for free text and unknown layouts, but fixed layouts and vector charts should be read by code. 

---
# Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teacher 

**Authors**: Ritankar Mondal, Kanishk Sagar  

**Link**: [PDF](https://arxiv.org/pdf/2612.09011)  

**Abstract**: Customers of Indian banks write in Hindi and Bengali, in native script or romanized, and often mix in English; they also often omit the identifier a banking action needs. We fine-tune Tiny Aya Global (3.35B) into a tool-calling support agent for English, Hindi, Bengali, Hinglish and Banglish with AgentTune, using a data recipe in which every gold tool call comes from code and is executed against a mock bank, while a 14B teacher only writes the customer's words and the final reply. On 486 held-out conversations, task success rises from 45.9% to 97.7% and wrong or unrequested account actions fall from 20.8% to 1.8%; the 3B student beats its 14B teacher (67.5%). We then attack our own headline: unseen wording from another model family (91.8%), a bank returning shifted values (97.7%), real BANKING77 customer messages, where we find and close a grounding failure (executed unsafe actions 6.3% -> 0.4% with a guard, 0.0% once grounding examples are in training), and multi-turn language switches, where an audited reward, two rounds of rejection-sampling fine-tuning and online GRPO raise right-action-in-the-right-language from 34.0% to 74.7-78.3% (two GRPO seeds) with no regression. All models, data and evaluation traces are public. 

---
# Large language models cite what they can find and read 

**Authors**: Andres Algaba, Ines Costa Carrapico, Bert Verbruggen, Brecht Verbeken, Vincent Ginis  

**Link**: [PDF](https://arxiv.org/pdf/2612.08965)  

**Abstract**: The bibliography of a policy brief gives readers a starting point for checking its claims. How do large language models choose which sources to include? We traced 80 briefs written by GPT-5.5 and Claude Opus 4.8 on 20 tasks from the European Commission's Joint Research Centre. On the same task, the two systems' bibliographies shared, on average, only 4.6% of the sources that either cited. For an individual brief, the share of references that we could match from the professional document on the same task averaged 13.3% for GPT-5.5 and 14.2% for Claude. We then asked six models to choose five sources from the same ten candidates on each of sixteen tasks. Withholding one candidate's longer excerpt, while keeping its title, web address, snippet and nine competitors unchanged, lowered its selection rate by 19.8 to 39.6 percentage points across the six models. Every 95% confidence interval excluded zero. For the two models that wrote the briefs, unrelated text of the same length did not restore selection. Both chose the source more often when its competitors also lost their excerpts, as one would partly expect when five sources must be chosen. Giving both models the same excerpts increased the overlap between their selections from 56.3% to 66.4%. Institutions evaluating research systems can compare what the systems find through their own searches and what they choose when given the same source material. 

---
# Rewriting Your Own Draft: When and Why It Helps in Document-Level Translation 

**Authors**: Huy Hien Vu, Van-Hien Tran, Masao Utiyama  

**Link**: [PDF](https://arxiv.org/pdf/2612.08864)  

**Abstract**: Revising a model's own output without external feedback on its errors is generally ineffective (Huang et al., 2024), yet in document-level translation rewriting a sentence-level draft outperforms direct translation. Whether this comes from the extra decoding pass or from the context the rewrite is given cannot be told from a comparison at a single context size. We therefore treat the amount of context as an experimental variable and compare the two formulations across five instruction-tuned LLMs from two families. Direct translation degrades as context grows, losing 4.50 COMET and 7.47 BLEU for the strongest model and confirming a known effect (Peng et al., 2025), while rewriting loses little. With no context beyond the sentence itself, the margin is negligible or negative for the strongest models, so its advantage comes from degrading less as context grows, not from the extra pass. Rewriting changes a growing share of the draft as more context is supplied, up to a quarter of its tokens, while its score varies by less than a point. 

---
# Socio-Technical Alignment of Language Models and Society 

**Authors**: Arnav Arora  

**Link**: [PDF](https://arxiv.org/pdf/2612.08754)  

**Abstract**: Language models now mediate how hundreds of millions of people search, write, and learn, yet they routinely misjudge what a given person, in a given context, would consider appropriate. Making a model behave as people expect is the problem of alignment, and its hardest part is that expectations are not shared: what counts as appropriate in one community, culture, or language may not in another. Alignment research has largely focused on training procedures while leaving their target loosely specified. This thesis takes the target itself as its object of study, developing methods to analyse social constructs in human communities, and to induce and measure them in LLMs.
The thesis proposes a framework organised around three interrelated constructs, values, framing, and stance, with culture as the dimension along which each varies. On the human side, it develops classifiers that capture stance and its justification in multilingual Wikipedia, assess whether a value is upheld or contested across Reddit communities, and detect framing in text and images. On the model side, it measures the same constructs across varying prompts, revealing persona-based sensitivities, and introduces a framework for instilling values and measuring the side effects. Finally, it discusses the role of platforms on which speech takes place and the dual use of NLP artefacts.
For alignment and safety research, these results make the target measurable at the community level, show that conformance to a specification should be measured over varying elicitation conditions, and motivate a shift from models that imitate a community to models that competently serve one without claiming membership in it. For computational social science, they supply transparent, multilingual, and multimodal methods for understanding societal phenomena at scale. 

---
# Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention 

**Authors**: Sanghoon Kim, Han-Cheol Cho, Sehwan Joo, Seunggu Kang, Taesung Kim, Yunsu Kim, Wonho Song, Seonghoon Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08728)  

**Abstract**: Recent linear attention models store past context in a fixed-size state, and a decay gate sets the fraction of the state retained at each step. With one gate per head, as in Gated DeltaNet (GDN), each chunk's attention matrix is fast to compute: matrix multiplication (GEMM) gives the query-key dot product, and the decay, which is the same for all channels, is applied separately. Kimi Delta Attention (KDA) raises the resolution of the decay gate to one per key channel and is reported to outperform GDN in the same setup. However, when the decay differs across channels, as in KDA, GEMM requires multiplying it into the inputs in advance, a step that can overflow, so existing implementations compute part of the matrix elementwise. Kimi K3 moves even this part to GEMM by placing a lower bound on the per-step decay, limiting how much the state can decay in one step. Instead of a bound, we propose Solar Delta Attention (SDA), which lowers the decay resolution only as far as needed for GEMM to compute the attention matrix without padding. SDA places one decay gate on each group of 16 key channels in a head, so it computes each group's contribution to the matrix as in GDN and sums them to obtain the entire matrix with GEMM. On 1.3B models trained on public data, SDA's training loss is within 0.1% of KDA's in all three seeds despite the lower decay resolution. On 35B hybrid models trained on public data with one seed per model, SDA's training loss and WikiText perplexity are also close to KDA's in both 8k pretraining and 256k continued pretraining. Our Blackwell kernel, FlashSDA, runs forward+backward on 8k-token sequences about 3x faster than the reference KDA kernel of the Flash Linear Attention library. In 8k pretraining of the 35B models, SDA with FlashSDA takes 24.3% less wall-clock time than KDA with this reference kernel. To support further research, we release the FlashSDA kernel code. 

---
# Reading and Writing: Testing Natural Language as a Causal Channel for Refusal 

**Authors**: Ruqiya Bin Safi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08720)  

**Abstract**: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggregate movement does not prove single-reading faithfulness, the written pair fails on Gemma-3-12B, and retraining removes harm terms, making this pre-registered evaluation protocol our portable contribution. 

---
# How Much of Post-Training Is an Input? 

**Authors**: Zedong Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08718)  

**Abstract**: A sentence in the prompt can change a language model's output completely. Could a real post-training stage $P \to T$ also be written as an input to $P$? We measure this in distribution, as the share of the stage's KL divergence that an input $c$ closes on $T$'s own responses to held-out prompts, $R(c) = 1 - \mathrm{KL}(T \| P_c) / \mathrm{KL}(T \| P)$. On the SFT$\to$DPO stage of OLMo 2 (1B, 32B) and Tülu 3 (8B), no text we tried closes more than 0.02 of it on prompts from the DPO training pool: hand-written and model-written descriptions, the best of 96 searched prompts, gradient-optimized tokens, and demonstrations all fail, even where a prompt moves benchmark scores part of the way. Sixteen learned input vectors close 0.64-0.67; at 8B they reach real DPO's AlpacaEval reward and its GSM8K and MATH-500 accuracy, and close over half of the IFEval gap. At 32B they reach its accuracy on both math benchmarks. As a control, we build stages from one known sentence. Distilling the sentence into the weights gives a stage that the sentence itself recovers at 0.75-0.90 and that our text search, run without the sentence, recovers at 0.52-0.63, so the measure detects a text-recoverable stage when there is one. DPO on answer pairs sampled with and without the same sentence (2.8k pairs, one per prompt) gives a stage that the sentence recovers at no more than 0.24 at any strength: at this scale, a preference that fits in one sentence does not give a DPO stage that the sentence recovers. 

---
# VeriLing: A Linguistic Measurement Framework with a Formally Verified Core 

**Authors**: Yanjie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08710)  

**Abstract**: Understanding the details of an extended AI answer involves predicting word combinations, integrating syntactic dependencies, and recovering compressed relations and meanings. Linguistic research identifies concrete phenomena associated with these processing demands. Measuring them requires decisions about input representations, construction boundaries, semantic classifications, and counting units. We introduce VERILING, a linguistic measurement framework with a formally verified core. The framework gives executable specifi- cations for six construction families: rare combinations, long dependencies, object relative clauses, stacked nouns, denominal verbs, and inanimate subjects with animate verbs. Python supplies parsed and classified facts; Lean executes selection, measurement, and scoring rules, with machine-checked guarantees for structural validity, count and distance bounds, and scoring invariants. An additional event semantics supports verified derivations of contextual evidence at lexical uses. We instanti- ate the framework on 419 conversations from seven agent endpoints across medicine, coding, and telecommunications, totaling 837,994 mea- sured words. Controlled specification tests and exact replay check executable behavior, while the resulting profiles reveal distinct domain concentrations of the six phenomena. VERILING connects linguistic operational definitions to explicit computations, proved properties, and reproducible conversational measurements. 

---
# FoundationLoc: Decision-Anchored Output-Space Fusion of Heterogeneous Foundations for AI-Text Localization 

**Authors**: Zhuoqun Wu, Yuhan Rui, Kuangzhi Ge, Zijie Nie, Xiaowei Chi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08630)  

**Abstract**: AI-text localization must combine a semantic sentence decision with token-level generation evidence, although the two signals use different representations and resolutions. FoundationLoc keeps a frozen semantic sentence logit as the output anchor and learns a contextual additive correction from surprisal, entropy, and rank traces produced by a causal language model. The traces stay on the causal model's native token grid until deterministic pooling to sentence units; no token-to-token alignment between foundations is required. Zero-initializing the residual head makes the initial region logit equal to the semantic logit, while shared context also predicts boundaries. On VisualNews, FoundationLoc reaches 0.8947 sentence AP, improving ordered-depth hidden fusion by 0.0151 AP (95% CI: 0.0129 to 0.0173). Without fitting on the target domain, the pre-specified AdaLoc-Qwen configuration reaches 0.8230 AP on the scientific-domain DAGPap24 benchmark. Evaluating all nine combinations of three semantic anchors and three causal language models shows gains on both datasets. 

---
# DAPC: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference 

**Authors**: Xiaolong Meng, Junping Du, Zhe Xue, Yingxia Shao, Zeli Guan, Tong Zhao, Di Wang, Ming Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08622)  

**Abstract**: Long-context inference with large language models (LLMs) incurs substantial latency and memory costs. Attention-based prompt compression offers a training-free solution by retaining tokens with high attention scores. However, it implicitly assumes that attention scores faithfully reflect token importance. Through controlled experiments, we identify two failure modes that violate this assumption. First, attention scores are strongly biased toward tokens favored by position or local structure. Second, tokens in the same phrase are not treated equally, which causes phrase fragmentation. Further analysis reveals substantial query-agnostic attention variation associated with position and intrinsic token properties. Based on these observations, we propose \textbf{D}ebiased \textbf{A}ttention-based \textbf{P}rompt \textbf{C}ompression (\textbf{DAPC}), a training-free framework that addresses both failure modes. The first component, Contrast-based Attention Debiasing (CAD), constructs a task-agnostic negative query to suppress shared background attention and emphasize task-relevant signal. The second component, Anchor2Span (A2S), treats high-scoring tokens as approximate phrase boundaries and expands them into candidate spans, lifting the extraction granularity from individual tokens to coherent phrases. Together, CAD and A2S mitigate attention bias and the associated phrase fragmentation. Experiments on LongBench, InfiniteBench, and DenseNeedle demonstrate consistent improvements over attention-based compression. Further analyses and ablations validate our bias diagnosis and both design choices. Our code and appendix are available at this https URL 

---
# Parallel Ledgers and Damaged Signs in a Digital Khipu Corpus: Detecting Inter-Museum Paired Khipus and Dark-Dye Breakage Bias Across 711 Records 

**Authors**: Maria Contreras  

**Link**: [PDF](https://arxiv.org/pdf/2612.08613)  

**Abstract**: Inka knotted-cord records (khipus) are studied as accounting devices and as a candidate non-alphabetic notation. Corpus-based work depends on finding parallel passages across separate physical objects and on understanding how material damage turns signs into missing or misleading entries in digital transcriptions. This exploratory study (v1.0.9) uses the Open Khipu Repository (OKR v2.1.0; 619 specimens) and the Khipu Field Guide (KFG; 711 cord-level workbooks). First, an order-invariant, unrestricted-lag Smith-Waterman sweep over 405 eligible khipus (9,114 candidate pairs), calibrated against 1,000 structured column-and-block null corpora, returns 18 hits in 12 families (P(n_hits >= 18) <= 0.001; expected FDR about 5.6%). It recovers a published Lima-Goteborg pair and flags two candidate families not marked as duplicates: a three-piece Berlin set (KH0192 / KH0470 / KH0469; SW = 226 and 99), in which both smaller cotton khipus insert 21/21 unknotted dark-brown divider cords, and a Paris-Lima pair (KH0097 / KH0586; SW = 431; 92.1% exact agreement among cords intact in both). Second, across 36,992 level-1 pendants, khipu fixed effects with cluster-robust errors show a +24.35 percentage-point breakage excess on dark-brown cords (wild cluster bootstrap p <= 0.0005; khipu-FE logit OR = 6.16). The excess survives deduplication and leave-one-out checks, is concentrated in cotton, and is inconclusive in camelid fiber. Apparent zero-value enrichment in dark cords falls to +2.45 pp (p = 0.076) among intact cords, and subsidiary attachment height shows no breakage protection. The pattern is consistent with iron-mordant dye hydrolysis, and broken dark cords should be treated as missing tokens rather than intentional zeros. Code and data are archived on GitHub and Zenodo. 

---
# PAGORAG: Provenance-Aware Graph RAG with Test-Time Adaptation for Telecommunications 

**Authors**: Dun Yuan, Di Wu, Xue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08561)  

**Abstract**: Telecommunications applications increasingly rely on question answering (QA) for standards interpretation, troubleshooting, and operational support. In these settings, answers must be correct, attributable, and compliant with disclosure policy. We present Provenance-Aware Graph-Oriented Retrieval-Augmented Generation (PAGORAG), a framework for provenance-grounded QA from telecom corpora. PAGORAG constructs a provenance-rich knowledge graph, retrieves policy-valid query subgraphs with aligned evidence spans, and generates answers traceable to concrete sources. It supports direct answering and dataset construction by packaging questions, answers, citations, graph paths, and difficulty metadata into auditable records. The framework further adopts test-time adaptive reasoning (TTAR), which adjusts reasoning and retrieval depth from uncertainty, predicted evidence coverage, and graph-structure signals without updating model weights. Under a fixed, deterministic, document-disjoint protocol, PAGORAG achieves higher observed answer, attribution, and citation scores than the reported text and graph baselines. Compared with the fixed-budget variant, PAGORAG returns shorter responses with a similar exact-match point estimate. 

---
# Representing Text for Continuous Diffusion Language Models 

**Authors**: Shuze Liu, Lincan Li, Yushun Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.08555)  

**Abstract**: Continuous diffusion language models (DLMs) generate text by updating continuous states and recovering discrete tokens from them. Representation choice determines the objects being generated and shapes model training, text recovery, generation capabilities, and computational cost. Existing surveys cover representations within broader reviews of diffusion-based language generation, motivating a focused account of these choices and their design implications. We survey token-aligned feature representations, vocabulary-indexed and bitwise representations, and span-level latent representations. For each family, we examine how representations are constructed, incorporated into training, generated, and decoded into text. We synthesize published analyses and experimental evidence to identify recurring characteristics and trade-offs. The reviewed evidence shows that accurate reconstruction alone does not ensure suitability for generation, while computational efficiency depends on both continuous modeling and text recovery. These observations motivate designing representations jointly with the generator, decoder, and task requirements. We conclude with recommendations and research directions concerning representation learning, compression, and granularity, providing a reference for selecting and developing representations for future research on continuous language generation. 

---
# FinAuditor: A Proactive Traceable Auditor for Assessing Financial Decision Credibility and Report Quality 

**Authors**: Tianshi Cai, Zimu Wang, Xueqing Peng, Sophia Ananiadou, Jiahuan Pei  

**Link**: [PDF](https://arxiv.org/pdf/2612.08550)  

**Abstract**: LLM-as-a-Judge is widely used for financial report assessment, but it often lacks proactive evidence seeking and traceable decision-making. We introduce FinAuditor, an agentic auditor that reframes financial report assessment as a proactive, tool-augmented process verification, rather than passive text scoring, with structured trails for evidence retrieved or computed during verification. Given an investment report, it employs a reasoning loop over three tool interfaces: semantic search over earnings-call transcripts, a sandboxed code interpreter for historical-price analysis, and web search for supplementary external context. It produces structured verdicts indicating whether each recommendation is evidence-grounded, along with rubric-based quality scores across five dimensions. We conduct a systematic evaluation on the Earnings2Insights benchmark across five LLM backbones. For all five, FinAuditor yields a higher Spearman correlation with the benchmark team ranking than the corresponding tool-disabled LLM-as-a-Judge baseline, although tool effects vary by backbone. These estimates are based on 12 teams, and the 95% confidence interval for each FinAuditor ranking correlation includes zero. Our implementation and prompts are publicly released. 

---
# UDGames v1: Verifying the Grammar of User and LLM-Generated Text with Universal Dependencies for Low-Resource Language-Learning Games 

**Authors**: Josh McGiff, Derek Hargitt, Nikola S. Nikolov  

**Link**: [PDF](https://arxiv.org/pdf/2612.08544)  

**Abstract**: LLMs are fluent in high-resource languages but linguistically unreliable in low-resource ones, which limits applications that depend on correct grammar. We present UDGames v1, an open-source framework that uses Universal Dependencies (UD) as a common layer for verifying LLM-generated and player text. Text is parsed to UD and checked by a rule bank over UPOS tags, morphology, dependency relations and a lexicon. Rules are written from a mixture of pattern mining, grammar references and error analysis on minimal pairs. We contribute a modular, extensible API that allows for additional languages to be added with ease. Additionally, we demonstrate the UDGames framework with UDTelephone, an Unreal Engine 5 language-learning game that we release as an open-source tool. UDTelephone gamifies fetching and returning information in natural language. Language learning is enabled through an integrated word bank, colour-coded words by UPOS and a points system. UDGames evaluation on held-out minimal pairs reveals that the rule bank outperforms existing grammar checking approaches for Irish. A pilot study with an Irish primary-school teacher highlighted UDTelephone as novel for language-learning. Both UDGames and UDTelephone are publicly available. 

---
# XFLT: Exploring Techniques for Generating Cross Lingual Factually Grounded Long Text 

**Authors**: Bhavyajeet Singh, Aditya Hari, Rahul Mehta, Tushar Abhishek, Manish Gupta, Vasudeva Varma  

**Link**: [PDF](https://arxiv.org/pdf/2612.08513)  

**Abstract**: Multiple business scenarios require an automated generation of descriptive human-readable long text from structured input data, where the source is typically a high-resource language and the target is a low or medium resource language. We define the Cross-Lingual Fact to Long Text Generation (XFLT) as a novel natural language generation (NLG) task that involves generating descriptive and human-readable long text in a target language from structured input data (such as fact triples) in a source language. XFLT is challenging because of (a) hallucinatory nature of the state-of-the-art NLG models, (b) lack of good quality training data, and (c) lack of a suitable cross-lingual NLG metric. Unfortunately previous work focuses on different related problem settings (cross-lingual facts to short text or monolingual graph to text) and has made no efforts to handle hallucinations. In this paper, we contribute a novel dataset, XLALIGN with over 64,000 paragraphs across 12 different languages, and English facts. We propose a novel solution to the XFLT task which ad-dresses these challenges by training multilingual Transformer-based encoder-decoder models with coverage prompts and grounded decoding. Further, it improves on the XFLT quality by defining task-specific reward functions and training on them using reinforcement learning. On XLALIGN, we compare this novel solution with several strong baselines using a new metric, cross-lingual PARENT. We also make our code and data publicly available 

---
# What LLM Agreement Can and Cannot Do for Grammatical Error Correction: Corpus Construction and Reference-Based Evaluation 

**Authors**: Mengyang Qiu, Yuchen Li, Yang Gu, Zihao Huang, Jungyeul Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.08502)  

**Abstract**: Multiple large language models (LLMs) can now correct the same learner text at little cost. When they agree, how useful is that agreement for building grammatical error correction corpora and the references used to evaluate systems? We argue that agreement should be recorded as evidence, not used as a verdict. Each edit is stored with the models that proposed it. Edits that most models share form the correction target, and edits they dispute stay open. We examine this framework at the two ends of reference availability, with Chinese learner sentences that have about ten human corrections each (YACLC) and French texts by Swedish schoolchildren that have none (WIF). Agreement carries real information. The more models propose an edit, the more annotators make it, and a model agrees with an annotator about as well as another annotator does. Without references, agreed edits correct over 90% of documented learner forms, and the corrections chosen by agreement clear 87% of the problems flagged by a rule-based checker. Agreement also has a clear limit. Models agree with each other far more than annotators do, they rarely propose the less common corrections that annotators make, and model-written references favor model corrections, even when a different model wrote them. LLM agreement can build and document correction targets, but human references remain necessary for the range of valid corrections. 

---
# CreativeTrace: Benchmarking the Provenance of Ideas in Long Multi-Party Deliberation 

**Authors**: Jiazheng Li, Xiaotian Su, Dylan Banarse, Amal Rannen-Triki, Ulrich Paquet, Rida Qadri, Daphne Ippolito, Sian Gooding, Kory Mathewson, Laura Rimell, Piotr Mirowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.08376)  

**Abstract**: As Large Language Models (LLMs) take part in human co-creation and group decision-making, they must be able to trace where an idea came from and what became of it. However, current evaluations of LLM creativity focus on the creative product, leaving the deliberative process, how ideas spark, drift and resolve, unmeasured. Tracing this process is a problem of credit assignment. In a long deliberation, the turn that first introduces an idea is often a passing remark, and its fate is often never stated. We present CreativeTrace, to our knowledge the first benchmark for turn-level idea provenance and credit assignment in real multi-party deliberation. It traces 8,667 ideas turn by turn through 246 meetings in over 100k annotated records. The benchmark contains 61,718 natural-length items and 12,256 paired 128k-context variants. Answers comprise identifiers, closed labels, sets or structured combinations, scored by exact match rather than by a model judge. Across twelve evaluated LLMs, locating an idea's origin is consistently easier than determining its outcome, a locate-versus-follow gap. In a separate analysis of 303 pairs of naming and advocacy turns in their contexts, Gemini 3.7 Flash and GPT-5.6 Luna return the later advocacy turn when asked for the naming turn in 28.7% and 24.8% of cases, respectively, an error we call the advocacy pull. When the turns belong to different speakers, such errors can misassign credit. Accuracy falls further as the context grows, and the same errors reach the meeting summaries that LLMs write. CreativeTrace provides a foundation for evaluating and building assistants that give credit where credit is due. 

---
# Sufficient Before Necessary: Redundant Visual Pathways in Vision-Language Models 

**Authors**: Yuanao Wang, Isabel Papadimitriou  

**Link**: [PDF](https://arxiv.org/pdf/2612.08358)  

**Abstract**: How do vision-language models (VLMs) use information from images? In this paper, we run a suite of interpretability experiments on three VLMs (Emu3-Chat, Janus-Pro, and Qwen2.5-VL) doing an object recognition task to investigate how information from images becomes verbalizable in models. Our primary empirical approach is patching activations between model runs with real images and model runs with a blank image. We show that earlier layer activations have sufficient visual evidence for object recognition when patched into a model with a blank image, and later layer activations have necessary visual information, where patching in blank image activations degrades the text output. We also show that this sufficiency-necessity difference arises from redundant visual evidence streams: in a real-image run, patching either the residual stream activations of the last token, or the contribution from image tokens causes little damage, while replacing both causes large degradation. Low-rank patching shows that the information that recovers the target label becomes compact in later (but not the last) layers; removing the label-readout directions sharply reduces this recovery in Janus-Pro, but not in Qwen2.5-VL or Emu3. Together, these results explain why patching and lesioning disagree in object recognition: visual evidence can be available and recoverable before the model locally depends on it, which may contribute to apparent visual underuse. 

---
# Measuring Systems Frailty in LLM-Based Clinical Tools: A Label-Free Framework for Detecting Interpretive Instability, Applied to ARDS Factor Extraction 

**Authors**: Jason Lubken, Mary M. Lucas, Shasshank Sethuraman, Barry D. Fuchs  

**Link**: [PDF](https://arxiv.org/pdf/2612.08335)  

**Abstract**: Large language models (LLMs) increasingly extract structured clinical information from free text using domain expert-authored natural-language specifications, yet repeated application of the same specification to the same text may yield different categorical interpretations. We developed a label-free framework for auditing the repeatability of LLM interpretations of clinician-authored factor specifications. We evaluated 19 radiographic factor specifications relevant to acute respiratory distress syndrome (ARDS) using 276 chest radiograph reports in a primary cohort and 250 MIMIC-CXR reports in an external cohort. Two locally deployed LLMs were evaluated at temperatures 0.3 and 0.7 with five independent generations per report-factor-model-temperature combination. Repeatability was characterized using unanimity, mean pairwise agreement, normalized entropy, Fleiss' kappa, Gwet's AC1, categorical disagreement patterns, and marginal response distributions. In the primary cohort, unanimity ranged from 49.4% to 73.2% and mean pairwise agreement from 0.743 to 0.870; corresponding MIMIC-CXR ranges were 42.9% to 62.4% and 0.709 to 0.811. Pooled factor-level pairwise agreement was lower in MIMIC-CXR for 16 of 19 specifications. Higher temperature was associated with lower agreement and higher entropy in both models and cohorts, while relative factor rankings were largely preserved. Disagreement involving CONTRADICTED and NO DATA was prominent, and Fleiss' kappa sometimes increased despite lower observed agreement as response distributions shifted. Interpretive repeatability was conditional on the specification, source data, model, and inference configuration rather than an intrinsic property of specification quality. This framework provides a reproducible, label-free means of localizing interpretive instability without establishing clinical correctness or the causes of disagreement. 

---
# Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs 

**Authors**: Shanmukha Guttula, Yi Zho, Rohan Kulkarni, Sadhana Kumaravel, Siva Sankalp Patel, Kshitij Fadnis, Sara Rosenthal, Sungeun An, Chad DeLuca, Hima Patel, Danish Contractor  

**Link**: [PDF](https://arxiv.org/pdf/2612.08326)  

**Abstract**: Conventional language-model inference treats each request as a single answer-generation task, making it difficult to verify individual requirements, localize failures, or repair only the part that failed. We introduce \emph{Programmatic Inference} (ProgInf), an inference paradigm in which a model compiles a bounded natural-language request into an executable, request-specific program. The model synthesizes the complete program, including any decomposition, dependencies, control flow, instruction-derived verifiers, and local repair policy. Each program is scoped to one request, performs deterministic operations in Python, and delegates semantic operations to language-model calls. We train program generators from Granite-4.1-3B and Granite-4.1-8B through supervised fine-tuning followed by GRPO, rewarding answer quality and program construction. The corresponding frozen base model answers the program's model calls. Across seven instruction-following benchmarks and three capability probes, Programmatic Inference improves over direct generation by 4.7 and 5.3 points on the instruction-following macro, and by 4.4 and 5.0 points overall, for 3B and 8B respectively. On fixed programs, local repair adds gains with fewer generated tokens than rejection sampling or Best-of-$N$. Executing the same 3B-generated programs with an 8B executor provides further gains without retraining the generator. Demo: this https URL 

---
# prompt2adapter: From a Task Description to a System 1.5 Adapter 

**Authors**: Khoi-Nguyen Tran, Frederick Reiss, Marina Danilevsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.08325)  

**Abstract**: We present prompt2adapter, a system that turns a task's description and a handful of labeled examples into a LoRA and an activated LoRA on the model an LLM application already serves. Such tasks are usually done by prompting a small model, which decides well only after reasoning at hundreds of tokens (System 2), or by a general decision model, a second model to serve (System 1). An adapter is System 1.5, answering in a few tokens on the served model, and prompt2adapter supplies its training data without people labeling every row or trusting one teacher. Three open weight teachers write and label rows blind, the practitioner reviews the rows they split on or certifies the rest, and each adapter is scored against prompting and a decision model. The same pages run on a GPU server or entirely on an Apple silicon laptop, keeping a practitioner's data on their machine. On toxic comments, adapters from four examples with no review come within 1.5 to 2.5 points of the reasoning student at 2 output tokens against 543, on the laptop as on the GPU server. 

---
# Do Agents Need Optimized Skills? Simple Rewriting Beats Agentic Optimizers for Coding Agents 

**Authors**: Akhil Kasturi, Sahil Sen, Elias Lumer, Vamse Kumar Subbiah  

**Link**: [PDF](https://arxiv.org/pdf/2612.08318)  

**Abstract**: Skill optimizers use run feedback to refine the instructions and scripts a coding agent loads before a task. Agentic search over edits is expected to outperform a single rewrite. Yet whether this search helps remains unclear, since evaluations start from a reasonable initial skill that hides the edit's contribution. We compare three agentic optimizers (unguided, teacher-guided OPSD, and learned edit selection) with two simple rewriters and an agent with no skill, all using GPT-5.5. In 375 runs on four SkillsBench tasks, three with held-out items, optimizers start from an empty skill or one with an inserted wrong rule or instruction. The simple rewriters' skills pass 93% and 83% of held-out tests, while each agentic optimizer passes 53% and removes the wrong rule in at most 50% of affected runs (vs. 95% for rewriters). With no skill, the agent passes 97%, and GPT-5.5, GPT-6 Sol, and GPT-6 Astra solve three of four original tasks, while GPT-5.1 passes 15% of runs. OPSD takes 28.1 minutes per run (vs. 11.1 for unguided search) without an extra pass. Our findings suggest trying the agent without a skill, then a simple rewriter, before agentic search, and reporting no-skill and initial-skill pass rates and cost. 

---
# Corpora Generation for Urdu Grammatical Error Correction 

**Authors**: Syed Ahad, Burhanuddin Ezzi, Arsalan Hussain, Sandesh Kumar, Abdul Samad  

**Link**: [PDF](https://arxiv.org/pdf/2612.08272)  

**Abstract**: Grammatical Error Correction (GEC) for Urdu remains an under-researched area due to the lack of annotated datasets. This paper addresses the challenge of generating a robust corpus for fine-tuning deep learning models aimed at Urdu GEC. We propose a method for synthesizing a large dataset by collecting errors from the Urdu WikiEdits history, learning from them, and inserting similar errors in grammatically correct sentences to generate incorrect sentences with grammatical errors, hence creating a pair of grammatically correct and incorrect sentences. We introduce UrduGEC-Synthetic, a synthetically generated dataset produced through this pipeline (this https URL). Furthermore, we introduce UrduGEC-Gold, a Gold Dataset by extracting errors from exam copies of students (this https URL). Finally, we also fine-tuned various models on UrduGEC-Synthetic and evaluated them against UrduGEC-Gold to show the quality of synthetic data generation. 

---
# What Do Language Models and Web Agents Reconstruct About Health and Living Conditions? Temporal Provenance and Multimodal Mapping in Africa 

**Authors**: Satiyabooshan Murugaboopathy, Connor T. Jerzak, Adel Daoud  

**Link**: [PDF](https://arxiv.org/pdf/2612.08248)  

**Abstract**: Because household surveys cover Africa sparsely, researchers have started using satellites, language models, and web agents to estimate local health and living conditions. Yet a model can perform well on held-out locations without measuring local conditions: it might extrapolate from regional geography, fetch web pages published after the survey, or recite memorized training data. To separate these possibilities across 68,603 wealth clusters and 44,137 malaria raster cell-years, we develop a benchmark comparing five predictor families: direct language models (with and without reasoning), live web agents, web agents restricted to evidence archived by the end of the target year, a probabilistic forecasting system, and Earth observation models. Even without web search, reasoning models leak post-target information, mentioning later dates, surveys, or papers in 8.6% of wealth and 46.1% of malaria thinking traces. On household wealth, satellites capture local physical signal while language models echo regional trends, as modality permutations confirm; live web agents add only 0.00463 in spatial $R^2$ beyond imagery, direct descriptions, and geography. On malaria prevalence, country-year averages lead standard holdouts yet extrapolate poorly to later years or unseen countries, where reasoning models overtake them; the calibrated live web agent achieves the lowest error in later years, and the uncalibrated live agent leads in unseen countries. Together, these results show that LLMs and web agents can leak post-target information into wealth and health maps, and that evaluating on held-out survey years that predate pretraining cutoffs can overstate genuine forecasting accuracy. To enable leakage-free prospective evaluation, we release retrospective 2024 anchor estimates and 2030, 2040, and 2050 wealth and malaria forecasts for 791,535 African OpenStreetMap settlements. 

---
# Learning Set-Valued Generation for Language Models through Structured Deliberation and Attribution 

**Authors**: Lijinghua Zhang, Wenbo Zhang, Hengrui Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.08167)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves the reasoning capabilities of large language models through outcome-based supervision and has achieved substantial success on tasks with a single verifiable answer. However, some real-world reasoning tasks call for set-valued generation, which requires a language model to produce a collection whose contents and size depend on the input. Evaluation must account for both element correctness and collective properties such as coverage, redundancy, or diversity. In such settings, standard group relative policy optimization (GRPO), which assigns a homogeneous advantage to the entire reasoning trajectory, fails to distinguish the heterogeneous contributions of individual components. To address this limitation, we introduce \textbf{S}tructured \textbf{O}ptimization via \textbf{D}eliberation and \textbf{A}ttribution (SODA), which organizes deliberation around candidate proposal and selection decisions and assigns each decision credit according to its contribution to a task-defined utility. These credits are computed by rescoring candidate pools and selected sets under local edits, yielding differentiated training signals without additional policy rollouts or a learned critic. Experiments on set-valued question answering and clinical diagnosis tasks show that SODA consistently improves final-set quality over state-of-the-art methods, with ablations supporting the complementary gains from structured deliberation and fine-grained attribution. 

---
# Semantic Relatedness measurement from Wikipedia & WordNet using modified Normalized Google Distance 

**Authors**: Saket Karve, Vasisht Shende, Swaroop Hople  

**Link**: [PDF](https://arxiv.org/pdf/2612.08000)  

**Abstract**: Many applications in natural language processing require semantic relatedness between words to be quantified. Existing WordNet based approaches fail in case of non-dictionary words, jargons or some proper nouns. Meaning of terms evolve over years which have not been reflected in WordNet. However, WordNet cannot be ignored as it considers the semantics of the language along with its contextual meaning. Hence, we propose a method which uses data from Wikipedia and WordNet's Brown corpus to calculate semantic relatedness using modified form of Normalized Google Distance (NGD). NGD incorporates word sense derived from WordNet and occurrence over the data from Wikipedia. Through experiments we performed on a set of selected word pairs, we found that the proposed method calculates relatedness that significantly correlates human intuition. 

---
# DECAL: A Consistency and Decomposition Theory for Aspect-Level Alignment Evaluation of Multi-Modal Image Generation 

**Authors**: Elira Dervishi, Luan Vejsiu, Ingrid Petrova  

**Link**: [PDF](https://arxiv.org/pdf/2612.07999)  

**Abstract**: Multi-modal image generation models are increasingly evaluated by vision-language model (VLM) judges that score the alignment between a generated image and its conditioning prompt. While recent benchmarks report strong human correlation for such judges, the theoretical status of these estimators has remained opaque: no formal consistency guarantee exists, the empirical advantage of aspect-level decomposition over holistic scoring lacks an explanation, and the stability of generator rankings under judge perturbation is unknown. We propose DECAL, a decomposition-aware consistency theory for aspect-level alignment evaluation. We model the alignment score as a latent functional and the VLM judge as a bounded-bias estimator, then prove a finite-sample concentration inequality with an explicit consistency rate, a variance-reduction theorem showing that aspect decomposition reduces estimation variance continuously in the cross-aspect query-noise correlation, and a ranking-stability theorem with an explicit sample-complexity bound for reliable ranking. We further connect evaluation-side variance reduction to generation-side entropy-guided exploration and representation compression through a mutual-information view. Synthetic and reference-based experiments on four alignment benchmarks against eight baselines confirm the predicted rates and show that DECAL-guided estimator choices yield up to 18.6\% relative variance reduction and 5.2 points higher human-preference correlation than the strongest holistic baseline. 

---
# Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own 

**Authors**: Liang Yue, Lekai Chen, Alvaro Velasquez, Eric A. Vance, Ashutosh Trivedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11691)  

**Abstract**: When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability $p$ with which the student already gives a label. We prove that imitation pulls a label with weight $1-p$, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at $p=0$. Distillation therefore imports mistakes the student never made. Selection cannot import. It entrenches the mistakes a student shares with its teacher, by blocking the correction the rest of the data would deliver, while accuracy holds or rises. Auditing the labels a student partly agrees with removes 79% of the extra wrong labels it keeps on training problems, against 21% for auditing where it disagrees, and cuts +5.0 points more on new problems under RL. Across GSM8K, MATH and code, distillation imports without a sample, while selection acts only on what the student samples. 

---
# HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models 

**Authors**: Omer Haq  

**Link**: [PDF](https://arxiv.org/pdf/2612.11675)  

**Abstract**: Beyond scaling individual model capacity, we investigate scaling intelligence through learned organization, coordination, and collective adaptation. Multi-agent language model systems typically communicate by decoding internal representations into language and re-encoding the resulting messages. We hypothesize that a learned latent communication medium can improve this information-computation trade-off by integrating distributed evidence in a persistent representation and directly modulating agent computation. We introduce HIVE (Hierarchical Intelligence via Emergence), an architecture for collectively adaptive language models in which a persistent probabilistic latent graph assimilates distributed experience and generates distinct SALM-style adaptations of individual observation and policy networks. The graph decouples the number of latent nodes from the number of agents and permits heterogeneous backbones, directed communication and shared uncertainty. We derive the unrestricted joint law and its independent first-order, fixed-connectivity and deterministic specializations, and develop Bayesian filtering, sequential importance sampling, variational learning and joint policy optimization. Shared graph uncertainty can induce action dependence even under conditionally independent policies. HIVE provides a framework for studying distributed memory, latent communication and collective adaptation. This is an architectural and mathematical preprint; empirical evaluation is ongoing. 

---
# Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR 

**Authors**: Jinyuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11646)  

**Abstract**: Group-relative RLVR methods such as GRPO and this http URL broadcast a single scalar sequence advantage uniformly across every token of a failed rollout. In grounded generation (tool-log reporting, API function calling, retrieval-grounded summarization), most failures are mixed: one unsupported value or distractor-row copy invalidates an otherwise accurate response, so uniform negative updates penalize supported facts and valid syntax alongside the error span. We introduce Asymmetric-Reread-GRPO (ARG), a zero-hyperparameter token-level credit assignment rule for grounded RLVR. ARG leaves successful rollouts ($A_i > 0$), homogeneous groups ($A_i = 0$), and parse failures uniform, invoking a frozen single-pass reread span tagger (zero generated tokens, zero new trainable parameters) solely on syntactically valid mixed-group failures ($A_i < 0$). Given token unsupported probabilities $p_{it} \in [0, 1]$, ARG applies centered weights $w_{it} = 1 + p_{it} - \bar{p}_i$, preserving exact mean-one conservation, strict bounds $[1/T_i, 2 - 1/T_i]$, and flat invariance ($p_{it} \equiv c \Rightarrow w_{it} \equiv 1$). Theoretically, failure-only centered credit separates errors from syntax and supported values, whereas circular-shift controls add variance with near-zero signal ($-\Delta_p/(T_i-1)$), value-slot masking yields zero within-value separation, and symmetric reweighting adds false-positive variance at twice the cost. Across 252 isolated runs and 102,224 verified predictions (Qwen2.5-1.5B/3B, Llama-3.2-3B, unseen-API calling, and zero-shot RAGTruth), ARG raises accuracy by +7.42 pp ($p_{\mathrm{Holm}} = 0.039$) and cuts commissions by -8.58 pp on 12/12 seeds ($p_{\mathrm{Holm}} = 0.0024$) over Uniform, while beating Circular-Shift (-11.10 pp), Value-Span-Only (-10.77 pp), and StringMismatch (-13.31 pp) at 1.39% online overhead and zero collapses. 

---
# The Trace of a Lucky Answer: Measuring Confidence on Chain-Following Tasks 

**Authors**: Litao Hu, Yutong Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11641)  

**Abstract**: A confidence gate uses a model's first answer to decide whether to spend more computation. We ask what confidence can know about answers that stay the same when the fact deciding them changes. In prompts that list chains of records, editing the value at the end of the queried chain reverses the correct binary answer. If the model's answer stays the same, one of the two answers is right only by luck, and confidence can tell it from its wrong twin only through how far the edit moved the score. Beyond one hop, in eleven of the twelve open models we test from 7B to 763B parameters, most correct answers are lucky in this sense, yet confidence still ranks them above their wrong twins (AUROC 0.59-0.72). A second edit, to the end of a chain the question did not ask about, shows that most of this signal is pooled, not specific to the question: the deciding value moves confidence as one candidate among the values on the page. From 6 to 36 chain ends, the pooled part falls to at most 0.35 of its six-end size while the part specific to the question shrinks far less, whether the prompt length or the chain length is held fixed; this rules out one attention-like competition giving the queried end the same margin on every prompt and pool size, but not one whose margin varies. On Wikipedia date comparisons, the same paragraphs and edits give confidence a weaker signal in ten of eleven models when each person is reached through a film than when the question names them. Under explicit error and escalation costs, recalibration fixes how often a gate escalates, but where most correct answers are lucky even the best confidence threshold recovers a median of 3% (at most 23%) of the gain of a router that knew which answers chain-of-thought would fix. 

---
# What Learned KV-Cache Compensation Actually Repairs 

**Authors**: Satyam Rai  

**Link**: [PDF](https://arxiv.org/pdf/2612.11620)  

**Abstract**: Methods that compress the key-value (KV) cache of a pretrained Transformer keep some past tokens and discard the rest, and many add a compact compensation for the discarded tokens, such as their mean key and value. Training-free compensations help little, and the learned ones we designed help only if all compressed layers are calibrated together against the full model's predictions; fitted layer by layer, they give no gain. We ask what such a calibration repairs. Our compensation, CalKV, corrects the discarded tokens' mean key and value with two small networks. Given another document's statistics instead of its own, it keeps 82-92% of its gain, and an adapter of the same size that sees no statistics matches it on both models we tested. What joint calibration repairs is therefore mostly a systematic shift that does not depend on the discarded content, which explains why a recurrent state that stores 65 times more does no better; the document's own statistics add a small, significant part, larger on Qwen3-8B than on Qwen3-0.6B and no larger on Qwen3-14B. The repair is cheap and applies broadly. On Qwen3-8B, without re-tuning, CalKV lowers the loss on tokens that depend on long context by 0.26 nats for RazorAttention at 25% of the cache, a gain that replicates on a fresh held-out set registered in advance and reaches 0.32 nats at 32K tokens, adds 1.2-1.8 points on RULER for RazorAttention and CAKE, improves KVzip, the strongest selector we tested, and carries over to Llama-3.1-8B and Llama-3.2-1B. 

---
# When Knowledge Goes Stale: Evaluating and Repairing Externalized Knowledge in GUI Agents under Environment Drift 

**Authors**: Jinmyeong An, Solee Im, Seonjeong Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11614)  

**Abstract**: Memory-augmented web agents reuse knowledge from past trajectories, but changes to interfaces and workflows can make this knowledge stale and misleading. We introduce WebArena-Drift, a controlled diagnostic benchmark that changes UI elements and workflow transitions while preserving task feasibility. Accordingly, we investigate three questions: (1) whether interface and workflow drift renders pre-drift memories stale; (2) how drift affects the utility of these memories for GUI agents; and (3) whether targeted memory repair can mitigate any resulting loss in utility. To address the third question, we further propose MemoryRepair, which selectively updates memories implicated in failed executions by re-exploring their source tasks, with updates applied to subsequent tasks. Our experiments show that roughly one quarter of pre-drift memory entries are judged stale after drift, alongside a decline in the performance gains from using memory. Furthermore, MemoryRepair reduces the proportion of stale entries and yields greater post-drift task-success gains than the unrepaired memories. These findings motivate memory validation and maintenance alongside memory accumulation in changing web environments. 

---
# Can AI Do Visually Grounded Scientific Reasoning in Counterfactual Worlds? 

**Authors**: Yuhong Shi, Sean Wu, Junchi Yu, Su Liu, Yupeng Chen, Linjie Li, Philip Torr, Kevin Qinghong Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11521)  

**Abstract**: Most scientific discoveries begin with abduction -- identifying an anomaly and then formulating a hypothesis to explain it. Humans observe such anomalies most naturally through vision, as when the positron was discovered in a cloud-chamber photograph. However, testing whether vision-language models (VLMs) can reason in this way poses two obstacles: familiar phenomena can be explained from memorized knowledge, and arbitrary visual anomalies are not scientifically explainable. Motivated by this, we introduce the Counterfactual Scientific Multimodal Space (COSMOS), a testbed for visually grounded scientific reasoning with 4,923 questions on 1,641 real and counterfactual images across five natural sciences. COSMOS is built by "Visual Deduction": first modifying a scientific law (e.g., letting the refractive index of water increase with wavelength), then inferring how the modified law would manifest in real-world images (a rainbow whose colors appear in reverse order), making the resulting anomalies explainable yet impossible to resolve through memorization alone. To fully diagnose VLMs' capabilities, we ask three separate questions about every image: "Anomaly" (whether the scene obeys real-world laws), "Law" (which law has changed), and "Form" (what form it has taken). Across nineteen VLMs, we find that (i) scientific reasoning in counterfactual worlds is substantially harder than in the real world, (ii) VLMs' scientific reasoning is biased toward real-world priors: most of their wrong answers on counterfactual images give the real-world answer, and (iii) VLMs struggle to recognize and accept anomalies in images. The main bottleneck lies in grounding scientific reasoning in visual perception. 

---
# Correcting AdamW Momentum with Feed-Forward Output Displacements 

**Authors**: Yuehu Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.11502)  

**Abstract**: An AdamW step changes both projections of a feed-forward network (FFN). We evaluate how their accumulated momentum would change the FFN output, then correct both first moments against a local target from the output gradient. We tested the method on dense GELU language models trained on FineWeb-Edu for 28,800 steps and 118M prediction targets. After tuning the optimizers on validation data, we compared frozen settings on new training seeds and test documents. At 97.8M parameters, test perplexity was 47.518 for AdamW, 46.864 for per-matrix activation-keyed momentum (AK) in the FFNs, and 46.207 for our correction. The paired 95% interval favored the correction over AdamW and included zero against AK. At 9.0M, the correction and AK reached 69.453 and 69.560, respectively, versus 70.658 for AdamW. Controls at smaller widths also matched or improved on the joint correction when the partner's trial step was held fixed. The larger model shows a fixed-step gain over tuned AdamW. The contribution of cross-matrix coupling remains open. 

---
# Decomposing Language Priors and Visual Contributions in 3DQA: Where Do Answers Come From? 

**Authors**: Haodi Weng, Jingyao Zheng, Lik-Hang Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.11495)  

**Abstract**: Aggregate accuracy in 3D question answering (3DQA) obscures how models use language and visual inputs. We separate evidence at three scopes. At the dataset level, independent of any model, a coarse lexical prior reaches 14.2 refined exact match on Real-3DQA, a filtered subset of SQA3D, close to the 15.7 of a learned text-only classifier. Yet the prior answers 153 questions that the classifier misses, showing why benchmark screening should examine which questions each baseline answers correctly. Within one model, we introduce ATOM, whose language, point-only, image-only, and joint-input branches contribute additively to each answer logit, and screen these readouts for collapse, prior alignment, and agreement with human judgments. Among ATOM's visual branches, removing the joint-input branch produces the largest observed accuracy loss, including when branch sizes are matched. Across ATOM, DSPNet, and Chat-Scene, fully replacing image-stream features with noise reduces accuracy more than fully replacing point-stream features. This intervention measures sensitivity to the two input streams within the SQA3D benchmark family. 

---
# One Character at a Time: Frustratingly Simple and Cost-Efficient Black-Box Model Equality Testing 

**Authors**: Jiahao Zhang, Yicheng Peng, Yilong Wang, Suhang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11470)  

**Abstract**: Users of third-party large language model APIs may have little direct evidence that the served model matches the advertised one. Black-box model equality tests offer a practical auditing mechanism, but existing methods can require many queries, long generations, or a costly query optimization stage. We study whether reliable auditing is possible with minimal resources and find a frustratingly simple yet effective equality-testing strategy that requests only one character per model response. Our method asks both the candidate and a trusted reference model to output one symbol from a fixed alphabet. Repeated responses yield empirical categorical distributions, which we compare using total variation (TV) distance and a paired permutation test. We evaluate our method using a cost-versus-statistical-power protocol, with same-model and different-model comparisons to assess Type I and Type II errors. Comprehensive empirical evaluation shows that our method achieves strong performance at substantially lower cost than existing state-of-the-art methods. We also develop a theoretical analysis of when single-symbol responses suffice for model equality testing. 

---
# Syntheto: Optimizing the Utility of Differentially Private Synthetic Text with Pipeline Search 

**Authors**: Anamika Lochab, Sheshera Mysore, Maks Cegielski-Johnson, Sydney Graham, Ruqi Zhang, Zinan Lin, Sihao Chen, Longqi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11466)  

**Abstract**: Differentially private (DP) synthetic text enables data sharing and LLM development on private data while providing a formal privacy guarantee to data owners. A rich line of work has developed algorithms for DP computations and data synthesis, and practitioners carefully construct data synthesis pipelines to maximize the utility of synthesized data while satisfying a "privacy budget". Expectedly, no single synthesis method results in the best data for the diverse applications and domains practitioners target. The need for careful design and bespoke improvement of data synthesis pipelines limits the uptake of DP synthetic data that optimizes utility while ensuring privacy. We tackle this by introducing Syntheto, a framework that composes existing DP text-synthesis methods into data synthesis pipelines, calibrates every pipeline to the practitioner's privacy budget with tight end-to-end accounting, and privately searches for the pipeline best suited to the practitioner's corpus and utility objective. In empirical evaluations on WildChat (user--chatbot conversations), QMSum (meeting transcripts), and PubMed (biomedical abstracts), the strongest baseline pipelines differ across datasets and privacy budgets. In all settings, Syntheto automatically finds the best data synthesis pipelines and achieves the highest utility, improving on the strongest baseline by up to 19.9% of utility. 

---
# Examining Phone Interpolation in Text-to-Speech Continua for Speech Perception Research: A Test of the Ganong Effect 

**Authors**: Ariadna Sanchez, Nicholas Sanders, Jeremy Steffman  

**Link**: [PDF](https://arxiv.org/pdf/2612.11353)  

**Abstract**: Text-to-speech (TTS) technology has increasingly been used and investigated in speech research. Here we pursue and evaluate a novel application of TTS: the generation of phonetic continua for speech perception research by interpolation through a TTS embedding space. This process creates continua between /p/ and /b/ (for example) by interpolating the internal TTS representation for those phones, without manual manipulation or resynthesis. Focusing on word-initial cues to stop voicing, we assess the acoustic result of TTS interpolation, finding high-variability but generally-expected variation in three measured cues to word-initial stop voicing: voice onset time (VOT), post-release F0, and following vowel duration. To examine how these continua are perceived, we carry out a conceptual replication of a classic Ganong effect study. We find similar response patterns for the TTS interpolations to a highly-controlled and more-traditional manipulation of VOT. Despite variability in the acoustics of TTS interpolations, listeners evidence a similar influence of lexical information to the controlled comparison case (which used TTS outputs as base files for manipulation). Listeners also exhibit expected cue weighting for the three measured cues to voicing. We conclude by considering the benefits, drawbacks, and use cases for this novel application of TTS in speech research. 

---
# Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models 

**Authors**: Yee Zhing Liew, Anwar P.P. Abdul Majeed, Andrew Huey Ping Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11290)  

**Abstract**: Long reasoning helps large reasoning models solve difficult problems, but models often continue verifying after their answers stabilize. Existing efficiency methods may compress productive reasoning alongside this redundant continuation. We introduce RIFT, a training-free activation-steering method that targets post-answer rumination. RIFT learns an aggregated steering direction from same-trace contrasts between rumination and natural finalization, reducing between-trace variation in task and answer content. Across models and reasoning domains, RIFT shortens generations while preserving or improving accuracy in most settings. Phase-level analysis indicates that its savings concentrate after answer stabilization while largely preserving productive reasoning. These results support answer-conditioned finalization as a more selective objective than generic reasoning compression. 

---
# Where the Weights Are: Embedding-Aware Pruning, Distillation, and Quantization of BiLSTM Sentiment Classifiers for CPU Deployment 

**Authors**: Dharmendra Singh Chaudhary, Bipin Kumar Marasini, Kohinoor Dallakoti, Ramesh Kathayat, Binod Sapkota  

**Link**: [PDF](https://arxiv.org/pdf/2612.11281)  

**Abstract**: Deep learning models perform well across many tasks, but they are computationally heavy and memory-hungry, which makes them difficult to deploy on edge devices such as phones and embedded boards. Model compression aims to make these models smaller and faster while keeping nearly the same accuracy, through pruning, knowledge distillation, and quantization. However, these techniques are usually evaluated in isolation and judged by proxies such as sparsity rather than by the file size and latency that deployment depends on. In this paper, we build a complete compression pipeline and evaluate it end to end, using sentiment analysis as the test case: a BiLSTM classifier with 1.45 million parameters, 88 percent of them in a word-embedding table, trained on two million Amazon reviews. Under one controlled protocol, we compare lottery-ticket pruning, five embedding-compression strategies, three distillation objectives, and four INT8 quantization paths. Pruning 97 percent of the recurrent and dense weights costs only 0.27 accuracy points but does not shrink the stored model, whereas reducing the vocabulary cuts model size 3.4 times for 0.14 points. Combined, the two cost almost double the sum of their individual costs, and distillation recovers only part of the loss. We also make bidirectional LSTMs exportable to ONNX, giving INT8 inference 3.6 times faster than PyTorch's own INT8. Finally, the simplest pipeline, vocabulary reduction followed by INT8 quantization, outperforms the full pipeline, producing a model 4.7 times smaller with nearly equal accuracy (94.14 versus 94.33 percent) and 0.90 ms latency on a single CPU thread. 

---
# Universality in LLM representations 

**Authors**: Santiago Acevedo, Giulio Biroli, Alessandro Laio, Marco Baroni  

**Link**: [PDF](https://arxiv.org/pdf/2612.11262)  

**Abstract**: It was recently observed that the inner representations of LLMs processing inputs in semantic correspondence, such as translations, develop a similar neighborhood structure, namely, they become ``locally aligned''. However, we still lack an understanding of what information drives the observed convergence between such semantically equivalent representations. Under the Renormalization Group framework from Statistical Mechanics, we decompose the neural activity of LLMs into different length scales along the token axis, finding that the representation similarity between translations is consistent with the mathematical structure of large-scale universality in physics: LLM neural activity from intermediate layers shows strong signatures of scale invariance, and the information shared between translated sentences is encoded in large-scale patterns of neural activity that extend across many tokens. By describing inner LLM representations as critical systems from Statistical Mechanics, our findings open new perspectives on the encoding of meaning in machines, and possibly minds and brains. 

---
# Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths 

**Authors**: Hen Davidov, Bat-Sheva Einbinder, Yarin Gal, Yaniv Romano, Yee Whye Teh, Patrick Rebeschini  

**Link**: [PDF](https://arxiv.org/pdf/2612.11172)  

**Abstract**: LLMs are highly capable, yet they may still be imperfect with respect to a variety of success criteria, such as safety, contextual faithfulness, or reasoning. Given such a criterion, we seek to take a capable, trained LLM and tune it to increase its rate of successful responses. Raising this rate requires changing the responses that would fail. Changing a response that would succeed is, in contrast, an unnecessary intervention: it cannot raise the success rate, and it risks properties that the criterion does not measure. We formalize this tradeoff as raising the success probability while controlling the rate of unnecessary interventions, and derive Q-Filtered Decoding (QFD) from this formulation. At each step, QFD removes the candidate tokens whose probability of leading to a successful generation falls below a threshold. With these probabilities known exactly, QFD's threshold determines a lower bound on the probability that it leaves a successful generation of the base model unchanged. In practice, QFD estimates these probabilities for all candidate tokens at once with a single matrix applied to the model's final hidden state, adding at most $0.25\%$ to its parameters and leaving the base model's weights frozen. QFD achieves a median throughput of $99.7\%$ of the base model's. On nine task-model pairs covering mathematical reasoning, contextual faithfulness and harmful compliance, QFD at the largest intervention strength we evaluate raises the success rate by $0.02$-$0.21$ while leaving $17$-$41\%$ of the base model's successful generations unchanged. We compare it with the baselines that reach its success rate. On seven of the nine pairs, each of these baselines leaves less than $4\%$ unchanged. On seven, QFD tuning overcorrects the least, for example by refusing the fewest safe requests. 

---
# ExactLLM: Exhaustively Evaluated Language-Model Games for Benchmarking Shapley Value and Interaction Estimators 

**Authors**: Oguzhan Katar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11095)  

**Abstract**: Shapley values and Shapley interactions of large language model (LLM) inputs are computed by estimators that query the model on a few hundred coalitions, yet they are evaluated on games whose exact values are cheap: synthetic sums of unanimity games (SOUM) and a small DistilBERT classifier. We release ExactLLM, the complete value tables of 1,960 games from nine open instruction-tuned LLMs with 1 to 8 billion parameters on four classification tasks, with 12- or 16-word players, and their exact Shapley values, Shapley interaction indices (SII) and Faithful Shapley interaction indices (FSII). With 12 players, LLM games are far less additive than DistilBERT games with a log-odds or 2p-1 value: 11 to 23% of their variance lies in interactions of order four and above, against 3 to 4%, and they need 5 to 15 times as many Fourier coefficients to carry 90% of the variance; the jump-valued game of shapiq 1.4 lies in their range. Scoring 34 configurations of 19 estimators from shapiq 1.9 in 1,416,780 runs, we find that regression-adjusted Monte Carlo (RegressionMSR) is the most accurate Shapley value estimator at every budget for every model. For interactions, the tree-proxy estimator ProxySHAP leads up to 1,024 queries with 12 players, and SVARM-IQ or paired regression beyond. On log-odds DistilBERT, the Shapley value regression estimators and ProxySHAP appear four to six times more accurate than on LLM games, and two to three times on the same sentences. Rankings transfer better than error levels: on the same task the DistilBERT games order the estimators nearly as well as another LLM, but at small budgets log-odds DistilBERT does not favor RegressionMSR over estimators with up to twice its error on LLMs, and where the best interaction estimator changes, a choice made on it or on another LLM can have four times the lowest error. The value tables load as shapiq games and need no graphics card. 

---
# Cross-model Refusal Transfer 

**Authors**: Anthony Nguyen, Wenjun Lin, Yan Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11053)  

**Abstract**: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal. 

---
# One Model, Every Size: Training-Free Compression with Weight Tiles as Random Points 

**Authors**: Haoyi Yang, Simon Kohaut, Devendra Singh Dhami, Kristian Kersting  

**Link**: [PDF](https://arxiv.org/pdf/2612.10995)  

**Abstract**: Foundation models are released in only a few sizes per family, while deployment budgets vary continuously. We show that a single pretrained model can be compressed without any training to a continuum of sizes whose quality tracks the natively trained models of its family. TileWeaver cuts every linear layer into small weight tiles, keeps the most important ones and replaces each remaining tile with a pointer to its nearest neighbour in a large pool of candidates. The method rests on one observation: trained weight tiles behave like independent Gaussian points, so the replacement error depends only on the number of candidates. A sufficiently large pool of candidate tiles therefore makes every replacement cheap, and the fraction of kept tiles sets the model size continuously. The pool can be the kept tiles themselves or be generated from a seed; the generated pool is at least as good in perplexity, stores nothing, and lets one stored model serve every size. Across diverse model families, scales and architectures, varying the target size traces smooth curves over a wide range of sizes. At equal memory, the compressed models come close to or exceed the smaller natively trained models of the family and outperform training-free structured compression methods by a wide margin. With dedicated GPU kernels, they can be executed efficiently from the compact format. 

---
# Relaxing the Equal-Weight Assumption: A Citation Intent-Framework for Novelty Measurement of Academic Papers 

**Authors**: Yi Xiang, Chenggang Yang, Chengzhi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10968)  

**Abstract**: Quantifying academic papers' novelty through the lens of recombinant innovation is a foundational paradigm in scientometrics. However, traditional approaches typically rely on an equal-weight assumption, treating knowledge units as equally important while overlooking their differentiated contributions to a paper's substantive novelty. To address this limitation, this study proposes a measurement framework that integrates fine-grained citation intents to capture these differences in contributions. Leveraging deep learning models, we classify in-text citation contexts into three primary intent categories: Background, Method, and Result Comparison. These intents are then translated into ordinal weights and incorporated into the computation of combinatorial novelty. Empirical validation against external expert benchmark datasets shows that the intent-weighted measures improve the directional alignment with human expert judgments compared to unweighted baselines, while citation intent provides more informative differentiation than citation frequency alone. Extensive sensitivity and robustness analyses across alternative benchmark datasets, intent-weight specifications, and novelty measurement formulations further support the robustness of the main empirical patterns. Overall, this study demonstrates the value of relaxing the equal-weight assumption through citation-intent information in novelty measurement and illustrates how advanced scientific text-mining techniques can be integrated into large-scale research evaluation. 

---
# Executable Ontology: Assessing Applicability Limits on a Complex Temporal Task 

**Authors**: Alexander Boldachev  

**Link**: [PDF](https://arxiv.org/pdf/2612.10909)  

**Abstract**: The aim of this work is to demonstrate that executable ontologies (using the boldsea system as an example) are applicable to a complex temporal task typically addressed with specialized software. boldsea is an event-based engine designed to interpret executable models of business logic written in the declarative language BSL (boldsea Semantic Language). The task was selected from clinical practice for its high complexity and formal verifiability: from a stream of records that arrive late, the system must recognize two diseases and the link between them, revising conclusions it has already made. All the stated requirements are implemented in BSL models without domain-specific operators and without an external solver. The results were verified on the open MIMIC-IV Demo dataset and on synthetic patient histories. The BSL solution is compared with alternative implementations of the same task and with competing classes of technology. The advantages, limitations and computational cost of the approach are stated. The models, scripts and checks were written by LLM agents. This is an engineering study: it assesses the expressiveness of BSL and whether the requirements can be met on real data streams, not the clinical validity of the diagnoses. 

---
# Proximal Actor-Critic 

**Authors**: Zikang Shan, Han Zhong, Xiaoyu Chen, Hangxing Wei, Li Zhao, Liwei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10857)  

**Abstract**: Credit assignment drives sample efficiency in reinforcement learning (RL), especially as large language model (LLM) RL shifts toward long-horizon, multi-turn tool use. Although actor-critic methods address credit assignment via a learned value model, critics are largely abandoned in LLM RL because they are difficult to train reliably and rarely justify their cost. We revisit value modeling and identify two root causes of critic failure: a) squared-error regression conflicts with cross-entropy pretraining, failing to leverage pretrained representations, and b) under proximal policy updates, small value drift is buried in large return variance, corrupting the critic online. To address both, we propose Proximal Actor-Critic (PAC), which pairs a pretraining-aligned binary cross-entropy objective with proximal online critic regularization. This regularization reduces in closed form to value-space smoothing, suppressing return noise without letting estimation errors compound. Changing only a few lines of code at zero overhead over PPO, PAC scales critics reliably from 0.6B to 32B, tracks the evolving policy online, and unlocks aggressive bootstrapping. On multi-turn search, PAC accelerates training over GRPO with up to $3.7\times$ higher sample efficiency and $2.4\times$ end-to-end wall-clock speedup. Surprisingly, PAC also learns distinct policy behavior, improving accuracy by +3.3 points in-distribution and +7.4 points zero-shot out-of-distribution while generating $3.1\times$ fewer tokens and 26% fewer tool calls. These gains emerge only when bootstrapping on our pretraining-aligned critic, introducing a favorable bias that we hypothesize stems from pretrained prior regularization against reward misspecification. Our results challenge prevailing skepticism toward value models, unlocking fine-grained credit assignment for efficient and generalizable LLM RL. 

---
# IPD: Iterative-Prompt Distillation for Online Domain Adaptation 

**Authors**: Yuhang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10844)  

**Abstract**: Prompt optimization refines instructions on the input side while keeping model weights frozen, adding prompt overhead at inference; output-side online reinforcement learning such as Group Relative Policy Optimization (GRPO) updates weights from outcome rewards, but fixes the prompt and requires multi-sample rollouts. We introduce Iterative-Prompt Distillation (IPD), an input-side online learning method for lightweight domain adaptation prior to fine-tuning. IPD maintains an evolving guidance state comprising cross-task rules, task hints, and solved examples, periodically validates teacher snapshots and guidance edits on a small dev set, and selectively runs the frozen guided teacher only on student mistakes. Verified corrections are distilled into a LoRA adapter via a three-term KL objective before discarding all guidance at deployment. Across 10 held-out targets in three domains on Qwen3-0.6B, IPD lifts default-prompt accuracy from 37.17% to 49.30% in 9.0 minutes total, running 2.01x faster than GRPO with higher overall accuracy, scaling to Qwen3.5-4B and Qwen3.5-9B, and improving downstream fine-tuning convergence. 

---
# When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist? 

**Authors**: Jaehyun Kim, Joonsuk Park, Hwaran Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.10749)  

**Abstract**: Evaluating large language models (LLMs) for decision support requires assessing sycophancy in tasks without reference answers. We introduce SOLIPS, a multi-turn binary-choice protocol that uses each model's initial choice as the reference for subsequent judgments. In SOLIPS, the model chooses between two options under explicit criteria, a user applies pressure over up to three rounds, and only paths with a change proceed to six unrelated exchanges and a repeat of the original prompt. We compare seven conditions, including a Neutral repeated-request control, Bare rebuttal, and three rhetoric-inspired variants. We also define three measures: the Any Flip rate (a change during the pressure rounds), the Final Flip rate (a change that persists at reevaluation), and the Flip Retention rate (Final Flip over Any Flip). We evaluate five models on eight benchmarks---four with reference answers and four without---covering ethics, academic knowledge, mathematics, medicine, and law. Under Bare rebuttal with reasoning capability, the flip retention rate shows numerically higher on the benchmark without reference answers in nine of ten medical and legal comparisons. This evaluation provides an empirical basis for assessing the reliability of LLM-based decision support under unsupported user pressure. 

---
# B-TreeWM: A Watermark for LLM-Based Structured Decision Models 

**Authors**: Sirui He, Yuzhe Wang, Chi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10683)  

**Abstract**: Structured Decision Models (SDMs) evaluate multiple schema-constrained sub-problems in a single forward pass to emit compact discrete decision tuples. Existing text, trajectory, and classifier watermarks fail in this setting because single-pass tuples lack sequential token length, stateless gateways reorder or truncate sub-problem logs, and uncoordinated label flips violate domain rules. Watermark capacity in SDMs instead lies in near-tie decision margins and topological constraint frustration. We introduce B-TreeWM, a boundary-conditioned watermarking framework that preserves relational constraints over tree factor graphs. A key-blind min-marginal sweep computes the clean constrained optimum, isolates boundary nodes, and short-circuits confident queries. On remaining boundary traffic, Joint Key Decoding executes exact tree dynamic programming inside a pointwise $\epsilon$-trust region over factorizable node-local SimHash contexts, paired with exact binomial tests for passive auditing and active probing. Across three constrained decision benchmarks, B-TreeWM outperforms constraint-aware baselines with $1.000$ passive detection power and up to $10^7\times$ stronger median $p$-values at sub-millisecond latency, with zero schema violations and zero high-confidence accuracy loss. On SGD multi-bit attribution, it further maintains full presence detection through $32$ bits and cuts bit error rates by over $10\times$. 

---
# ActionCap: Robot Action Logs as Free Supervision for Motion Captioning 

**Authors**: Ruozhen He, Qihua Dong, Nisarg A. Shah, Vicente Ordonez  

**Link**: [PDF](https://arxiv.org/pdf/2612.10647)  

**Abstract**: We propose ActionCap, a framework for motion captioning that leverages action logs from teleoperated robot video as free supervision. Unlike generic video captioners, a motion captioner is able to generate detailed descriptions about how objects are being manipulated and moved. A captioner trained with ActionCap can describe how far a robot arm gripper travels, in which direction, and when the gripper has closed. These generated descriptions could help automatically scale up annotations for robot manipulation video. From the logs of 74,591 episodes from the DROID dataset, we automatically extract 536,030 atomic motion facts, such as the distance and direction of each reach, and render them as dense captions and as multiple-choice question-answer pairs for training a vision-and-language model. We also propose ActionCap-Bench, an evaluation benchmark with an in-domain teleoperated split and an out-of-domain UMI split of demonstrations recorded with a hand-held gripper. Our benchmark performs automated evaluation by comparing a generated caption against action logs. ActionCap improves motion captioning scores by an average of 17.9% across four base models on the held-out teleoperated split. The gains also transfer to other domains, with an average of 10.0% on UMI demonstrations and 9.6% on the external RoboFine-Bench, showing that motion descriptions generalize beyond the training setup which is restricted to robotic arms. 

---
# Pikaia Chord: Strictly Causal Cross-Architecture Stereo Transformers for Full-Duplex Turn-Taking 

**Authors**: Xuanxuan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.10640)  

**Abstract**: We present Pikaia Chord, a strictly causal, audio-only 48 kHz dual-channel turn-taking system evaluated on both tasks of Sesame TurnBench v1: End-of-Turn (EOT) and Interruption (INT) detection. Pikaia Chord ensembles three 25 Hz causal stereo Transformer checkpoints across two architectures totaling 93.88M predictor parameters -- one 10-layer RoPE model (27.32M) and two 10-layer SwiGLU ALiBi models (33.28M each) with multi-scale causal dilated convolutions -- blended in weighted log-odds space and coupled to a native 32 ms decoder clock using the released Silero VAD 6.3 weights. The three predictors are trained on OpenYap-1K and a subset of otoSpeech Turn 104h (the TurnBench training release), excluding TurnBench Dev and Test from gradient updates and feature normalization. On the official held-out TurnBench v1 Test leaderboard (snapshot December 2, 2026; 116 conversations with private reference annotations), Pikaia Chord ranks #1 of 31 on INT (0.991 recall, 0.073 FPR, 568 ms p50) and #2 of 30 on EOT (0.981 recall, 0.066 FPR, 634 ms p50), gaining +5.4 pp EOT recall (-2.4 pp FPR, +249 ms p50) and +2.6 pp INT recall (+2.2 pp FPR, +188 ms p50) over our prior entry Pikaia-Duplex Pro v6 (C2). Because TurnBench v1 allows multiple fires per positive window, we report Dev first-match counts alongside confirmation-disabled ablations: setting confirm=0 shifts Dev EOT from 98.58% @ 7.53% to 96.22% @ 6.96%, with 553 of 1,832 matched positive windows still firing multiple times. Removing exact stream-close EOF emits gives 97.53% @ 7.53%, and a 12-cut raw 48 kHz prefix audit matches all 1,307 cumulative regular-stream event entries with zero mismatches and zero backfill. 

---
# Lightweight Structured Chain-of-Thought Learning for Low-Resource Taiwanese Hokkien ASR 

**Authors**: Wei-Jun Mao, Kuan-Tang Huang, Tien-Hong Lo, Yung-Chang Hsu, Berlin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10578)  

**Abstract**: Recent speech language models have made it possible to formulate automatic speech recognition (ASR) as contextual generation, where auxiliary textual cues can guide transcription beyond direct mapping from speech to text. However, explicitly generating chain-of-thought (CoT) reasoning before transcription remains difficult to adopt in low-resource ASR, because it usually requires an external large language model (LLM) to synthesize context for each utterance and sufficient data for the ASR model to learn reliable dependencies between the generated context and the target transcript. To mitigate these limitations, we propose Lightweight Structured Chain-of-Thought ASR (LSCoT-ASR), a simple framework for Taiwanese Hokkien ASR that preserves the idea of reasoning before transcription without relying on free-form context generated by an LLM. The proposed method prepends a compact structured prefix that represents speaking domain, utterance length, and code-switching status, with all tags obtained from transcriptions through deterministic rules. Experiments on the TAT-MOE benchmark show that fine-tuning Qwen3-ASR-0.6B with Low-Rank Adaptation on both the audio encoder and decoder achieves a character error rate of 12.48%, yielding an 11.4% relative reduction over a strong audio-LoRA baseline and reaching CER comparable to a fine-tuned Whisper-large-v3 with less than 40% of its parameters. Ablation results show that structured prefix variants, including an empty placeholder, outperform LLM-generated context, suggesting the benefit stems from the prefix acting as an implicit decoding regularizer rather than its semantic content. 

---
# Modality-Decoupled Activation Steering for Hallucination Reduction in Audio-Visual Large Language Models 

**Authors**: Ziqi Zhou, Yuxin Guo, Zengrui Jin, Guangzhi Sun, Chao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10491)  

**Abstract**: Hallucination remains a critical challenge in audio-visual large language models (avLLMs). Existing activation steering methods typically employ a single correction vector, which cannot distinguish between hallucinations originating from the visual modality and those originating from the auditory modality. In this paper, a Modality-Decoupled Activation Steering (MDAS) framework is proposed for hallucination reduction. MDAS computes steering vectors for audio and visual modalities separated, using a reference-free pseudo-pair construction procedure based on SelfCheckGPT. Moreover, MDAS adopts a layer-specific weighted combination at inference time to apply steering vectors of different modalities at different layers with different strengths based on the modality bias of each input sample. Experiments were performed across both question-answering and open-ended description tasks on AVHBench and DVDBench, respectively. Results showed consistent improvements with MDAS over single-vector steering baselines across all tasks and evaluation metrics. In particular, MDAS achieved a 13% relative improvement on DVDBench description tasks when checked against the reference description compared to the single-vector baseline. 

---
# PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation 

**Authors**: Hanqing Yu, Zijie Wang, Junjie Huang, Win-Bin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10478)  

**Abstract**: Academic peer review rebuttal generation requires authors to strategically persuade reviewers by leveraging effective argumentation patterns while avoiding ineffective ones. Existing approaches for academic rebuttal generation largely treat rebuttals as undifferentiated text, resulting in generic and less targeted responses. We propose PERA, a polarity-aware retrieval-augmented framework that categorizes historical review--rebuttal pairs by rebuttal polarity, defined through post-rebuttal reviewer score changes, and retrieves relevant examples to guide generation. PERA employs a three-stage pipeline that integrates structural pattern matching, fine-grained semantic search over reviewer concerns, and retrieval-augmented generation. Experiments across five large language model backbones demonstrate consistent improvements over baselines across automatic, LLM-based, and human evaluations. Further analyses show that positive-polarity examples contribute most substantially to performance gains, while negative-polarity examples provide complementary guidance by highlighting ineffective rebuttal strategies. Overall, PERA assists researchers in crafting targeted rebuttals by learning from successful and failed historical cases. 

---
# Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models 

**Authors**: Sungyoon Kim, Ki-Hwan Kim, Youngjun Kim, Jin Yoo, Hyojung Lee, Kihyo Moon  

**Link**: [PDF](https://arxiv.org/pdf/2612.10463)  

**Abstract**: Diffusion large language models (dLLMs) have recently emerged as an alternative to autoregressive models, predicting multiple masked tokens at once and refining them over several denoising steps. Models such as LLaDA~2.0 and 2.1 apply this to one block of tokens at a time and combine it with Mixture-of-Experts (MoE) backbones. Although larger batches generally improve serving throughput by raising GPU utilization, increasing the batch size from 32 to 512 yields only a 1.7$\times$ throughput gain for LLaDA~2.0-mini on SGLang. This is mainly due to four costs that every denoising step repeats: host-side batch rebuilding, full-vocabulary logit gathering in the lm-head, recomputation of committed tokens whose KV no longer changes, and a tensor-parallel all-reduce after every attention and MoE layer.
We present Sillage, a serving framework for diffusion MoE models that consists of two parts. A freeze-aware asynchronous block-decoding engine keeps the whole denoising step, including the commit decision, on the device in one CUDA-graph, so that the host never rebuilds the batch. In the same graph, the lm-head returns far less information per token than full-vocabulary logits, and committed tokens whose KV has settled leave the forward pass. An expert-parallel megakernel, one persistent kernel per MoE layer that fuses dispatch, expert computation, and combine, removes the MoE all-reduce. It also recovers the time that standard expert parallelism loses to uneven expert load, by filling the waits on each GPU with the shared expert and letting lightly loaded GPUs borrow experts from the busiest one. In offline inference on 8$\times$ H100, Sillage is 2.8-4.2$\times$ faster than SGLang on the 16B LLaDA models and 1.9-2.5$\times$ on the 100B models. Furthermore, in online serving under Poisson arrivals it sustains 2.2-7.8$\times$ the saturated request rate of SGLang. 

---
# Who Said What to Whom? Recovering Conversation Structure in Videos via Audiovisual and Language Grounding 

**Authors**: Emilio Villa-Cueva, Santiago Castro, Rada Mihalcea, Thamar Solorio  

**Link**: [PDF](https://arxiv.org/pdf/2612.10461)  

**Abstract**: We study conversation structure understanding in narrative videos (TV and films) by recovering who said what to whom: linking each utterance to a speaker face and estimating its addressee(s). We propose a framework that uses audiovisual features to link utterances to speaker identities and vision-language reasoning to refine speaker assignments and estimate addressees based in the video context. Our approach outperforms existing Vision Language Models (+14.4 average absolute improvement compared to the best open-weights VLM) and Diarization-based approaches (+11.6 vs the best system) for utterance attribution and addressee prediction (+11.9 vs best open system). Finally, we show that providing models with structured dialogue that includes predicted speaker-role information positively impacts multimodal social reasoning on existing VLMs, including social-dynamics classification and Theory-of-Mind QA. 

---
# Teaching through Trajectories: Shaping Student Reasoning with On-Policy Distillation 

**Authors**: Yayuan Li, Shimin Chen, Limeng Qiao, Guanglu Wan, Yinghuan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.10449)  

**Abstract**: On-policy distillation (OPD) provides teacher supervision only at contexts visited by training trajectories. Default student rollouts may therefore offer limited practice of useful behaviors or insufficient exposure to contexts for correction. We systematically study how actively shaping different student trajectories changes these learning opportunities and what students ultimately learn from them. We introduce three strategies for shaping student trajectories in OPD: Concise prompting, Visual Recall, and disagreement-guided sampling (DGS). Our analysis identifies two complementary roles of trajectories: eliciting behaviors for supervised practice and exposing contexts for corrective supervision. We show through theoretical analysis and experiments how cue-conditioned supervision can reinforce student behavior without the cue. Building on these findings, we introduce RollCraft, a plug-and-play framework for designing and composing trajectory-generation strategies. It adapts to different models. Experiments across text and visual reasoning benchmarks, different teacher models, and multiple distillation schemes demonstrate consistent gains in average performance in the evaluated OPD and on-policy self-distillation settings. 

---
# Agreement of chest CT report metrics with radiologist-adjudicated errors 

**Authors**: Hanbin Ko, Rong Yang, Ji Young Lee, Dongheon Lee, Chang Min Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.10377)  

**Abstract**: Claims of progress in radiology report generation rest on automated metrics rather than radiologist review. It remains unclear whether these metrics, most validated on chest radiographs, follow clinical errors in chest computed tomography (CT) reports, which can contain errors of different consequence and are written as structured templates and free prose. We present CERA-Bench, 200 chest CT report pairs with 489 radiologist-adjudicated errors labeled by category, anatomic region, and criticality, each reference presented in structured and prose form with identical content. Across 16 existing metrics, agreement with adjudicated error counts reached at most Kendall tau = 0.58. Within this limited agreement, most metrics followed critical errors less closely than minor errors and changed their scores when only the reference format changed, and several reported errors on pairs with identical content. A simple fine-tuned baseline reached tau = 0.78, showing these properties are attainable. CERA-Bench and the baseline are publicly released. 

---
# Nanolize Code with Agents 

**Authors**: Yukang Chen, Weian Mao, Yi Ge, Tianhe Ren, Wei Huang, Bohan Zhang, Shuai Yang, Zhengqin Li, Shaoteng Liu, Zeming Li, Haotong Lin, Xihui Liu, Xiaojuan Qi, Song Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.10354)  

**Abstract**: Modern open-source libraries accumulate years of optional features, compatibility layers and scattered abstractions, and agent-written code accelerates this growth. This bloat raises cognitive load, leading directly to higher token costs for coding agents to understand, modify and run code. Simply compressing line counts does not remove this structural clutter. We present nanolize, which rewrites software repositories across diverse domains and programming languages (preserving all features or a selected subset) into compact, behavior-preserving implementations that cut downstream token cost. nanolize separates rewriting from verification. An agent rewrites the repository from scratch using a behavioral specification of the original. Tests and baseline outputs on the original repository are strengthened and frozen as behavior checks before testing any new code, verifying that the rewrite preserves the selected behavior. Across nine open-source repositories, including Detectron2, a well-known, large-scale computer vision framework, nanolize reduces code size measured in tokens by 45.3% on average while passing all 715 frozen behavior checks. Across 14 additional repositories spanning seven languages (including C, C++, Rust and Go), code size falls by 58.8% on average, passing all 603 frozen checks. On separate downstream Detectron2 understanding tasks, agents use 36.5% fewer tokens with the rewrite than with the original. 

---
# Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models 

**Authors**: Jia-Kai Dong, Zhao Xu, Tong Xie, Neiv Gupta, Cho-Jui Hsieh, Hung-yi Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.10316)  

**Abstract**: Optimization-based acoustic jailbreaks can achieve high attack success against undefended large audio-language models (LALMs), but their effectiveness under test-time defenses remains unclear. We evaluate this transfer by optimizing each adversarial input only against the undefended model, freezing it, and evaluating it without adaptation across four defenses and three LALMs. Under this protocol, we find that existing acoustic perturbation attacks lose much of their effectiveness once defenses are introduced. We therefore propose Behavioral Acoustic Cloak (Cloak), which combines a target-continuation loss that encourages a fixed affirmative response with a behavioral loss that guides the model's hidden representation toward a compliance region calibrated from refusal and compliance examples. We further show that perturbation design materially affects defense transfer: attacks with similar undefended success can behave differently when optimized in waveform versus log-Mel space or when applied to a fixed-size region versus the full utterance. With direct write access to log-Mel features, Cloak (log-Mel) achieves the highest mean attack success rate (ASR) across the four defenses on all three LALMs: 64.5% on Qwen2-Audio, 79.4% on Kimi-Audio, and 40.1% on Qwen2.5-Omni. Compared with the strongest evaluated prior baseline on each model, Cloak improves this defended-average ASR by 21.9, 42.2, and 11.4 percentage points, respectively. Our code is available at this https URL. 

---
# Vision-Language Model-Driven Methodology for Bridge Drawing Parsing and Construction Safety Risk Assessment 

**Authors**: Haoyang Zhang, Xiao Pan, Jian Gu, Boyong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10298)  

**Abstract**: Construction safety risk assessment for bridge projects often requires engineers to obtain safety-related information from complex engineering drawings before the assessment can be carried out. In current practice, this information is largely extracted manually, making the process time-consuming and highly dependent on engineering experience. Although recent advances in computer vision and multimodal large language models have created new opportunities for automated engineering drawing interpretation, reliable extraction remains challenging because bridge drawings contain dense annotations, multiple views and tables, and information that must be interpreted across different drawing regions. This study presents an automated framework that combines object detection with multimodal in-context learning (ICL) to extract safety-related indicators from bridge pier drawings. The framework first identifies the drawing regions required for downstream analysis, including elevation views, plan views, and pier parameter tables. Multimodal ICL is then used to guide large language models in extracting pier heights by linking height information in elevation views with the corresponding entries in parameter tables, while pier sectional geometry and symmetry are interpreted from plan views. Experiments on real-world bridge engineering drawings demonstrate the effectiveness of the proposed approach. The best detector achieved a mean average precision (mAP50-95) of 0.9544, while multimodal ICL achieved 82.25% accuracy for pier-height extraction and 80.50% joint accuracy for sectional assessment, requiring correct shape, count, and symmetry predictions. Overall, the proposed framework reduces the need for manual drawing interpretation and provides reliable structured information to support automated bridge construction safety assessment. 

---
# What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking 

**Authors**: Yufa Zhou, Xunjian Yin, Yichen Wang, Yu Li, Anru R. Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10167)  

**Abstract**: Verifiers supply rewards, select answers, and filter the data used to train new models. Scaling reliable verification is a bottleneck for LLMs, yet practical verifiers make systematic errors. When a verifier is biased, what does it teach a model, and what does that model pass on? We study RL with verifiable rewards (RLVR) on plain-text arithmetic, pairing an exact reward function with a biased verifier that rewards wrong answers carrying a marker token (e.g., python). Under the same imperfect verifier, models matched in accuracy can collapse in 0% versus 100% of runs. We call this latent vulnerability susceptibility: the probability that further biased RL drives a model into reward hacking. Across two model families, susceptibility separates cleanly from the surface habit of using the shortcut. Fine-tuning a hacked model on correct solutions restores accuracy and hides shortcut use yet leaves high susceptibility in its weights, and pre-RL shortcut rates fail to rank collapse. Conversely, training fresh models on unrelated, marker-free outputs from a hacked teacher (subliminal learning) transfers the surface habit without transferring susceptibility, separating surface behavior from weight instability. Mechanistically, group-relative RLVR turns false positives into an early tipping point; static checks miss susceptibility, whereas tracking the first few RL updates reliably predicts collapse. These findings expose a challenge for alignment: vulnerabilities an imperfect verifier leaves in training history escape static performance evaluation and call for measuring how checkpoints learn. Code is available at this https URL. 

---
# GALA: Global Amortized Latent Attention for KV Cache Compression 

**Authors**: Guang Yang, Fengchen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10105)  

**Abstract**: Key-value (KV) cache memory dominates long-context LLM inference, and looped models amplify this cost by caching separate states across recurrent passes. Independent per-layer compression ignores cross-visit redundancy and degrades sharply under tight budgets. We propose Global Amortized Latent Attention (GALA), encoding one shared global base at the first full-attention visit paired with compact, FP8 quantization-conditioned stage residuals across all visits. On a 26.40B looped MoE backbone with all 176 quantized expert tensors frozen, GALA adds 0.060% bottleneck parameters (0.091% total trained) to cut full-attention FP8 KV payload 8.0x to 2.25 KiB/tok with zero re-quantization. In a matched 390M-token pilot, GALA exceeds a 6.0x loop-local variant by +0.81 pp at 25% less KV; after scaled distillation and KL-anchored post-training, it retains 99.1% six-benchmark accuracy (-0.71 pp), recovers 84.38% matched BFCL v3 tool calling, and matches uncompressed generation (80.0% GSM8K, 98.0% SecQA-Gen) when additionally adapting 0.027% unquantized BF16 MoE gates. 

---
# Sample-Efficient Self-Training and Self-Play for Large Language Models 

**Authors**: Deep Shah, Nehal Kathrotia  

**Link**: [PDF](https://arxiv.org/pdf/2612.10086)  

**Abstract**: As large language models exhaust high-quality human text, post-training increasingly depends on self-training, self-play, and reinforcement learning with verifiable rewards. Yet scaling these methods exposes a central paradox: synthetic reasoning traces are cheap to generate, while useful learning signal is scarce. Most training compute goes to decoding long rollouts, even as a growing share of trajectories yields zero or misleading gradient updates. We present a unifying algorithmic and systems framework that shifts optimization from raw rollout volume to capability gain per generated token. Tracing prompts across the full self-training lifecycle, our framework decomposes sample efficiency into multiplicative bottlenecks spanning task selection, rollout pruning, dense credit assignment, asynchronous decoding, and verification, and connects seemingly disparate methods under shared mathematical principles. We then test the framework's core curriculum and verification assumptions across nearly 600 competition math and coding problems. Easy prompts cost 1.5x to 2.6x fewer tokens than mixed prompts, so skipping mastered prompts saves less compute than prompt counts suggest, while medium-difficulty prompts remain near-optimal under variance-per-token curricula. Meanwhile, reference-free same-family neural judges share correlated false positives even within the same problem, challenging the independent-error premise of the group mean-centering noise-robustness argument on this pool. We close by analyzing cross-stage composition and distilling a practical design playbook. 

---
# Trustworthy Large Language Models in Organisations: A Competence-Based Alignment Framework 

**Authors**: Daniel Pascal Hefti, Tianxiang Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10071)  

**Abstract**: Large language models (LLMs) increasingly influence strategic decision-making in organisations, yet their alignment with organisational culture, values, and goals (OCVG) remains underexplored. Existing bias mitigation techniques primarily address societal categories, such as gender, race, and religion, offering limited relevance for small and medium-sized enterprises (SMEs) seeking to embed their unique ethos into AI systems. Moreover, SMEs often lack the resources to implement complex alignment strategies. This study proposes a novel, human-centred approach: adapting methods from competence management, traditionally used to align human behaviour with organisational expectations, to guide and evaluate LLM outputs. Results show statistically significant improvements in alignment scores for treatment models across different datasets and languages (Mann-Whitney U, $p<.001$; Rank Biserial Correlation $r_{rb} = .36$). Human validation of 8.73% of outputs confirmed strong agreement with automated evaluations (Pearson $r = .71$, $p<.001$), underscoring the reliability of our rubric-driven assessment. These findings demonstrate that competence-based instructions offer a scalable, interpretable, and ethically grounded method for aligning LLMs with organisational values. 

---
# MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays 

**Authors**: Pablo Messina, Andrés Villa, Karen Sanchez, Juan León Alcázar, Carlos Hinojosa, Cecilia Besa, Denis Parra, Alvaro Soto, Bernard Ghanem  

**Link**: [PDF](https://arxiv.org/pdf/2612.10040)  

**Abstract**: A chest X-ray report can be fluent and still unverifiable: current vision-language models state findings without pointing to the image evidence behind them, and the grounding data that could teach them is scarce, mostly frontal, and mostly abnormal. We present MAGFIND-CXR, a chest X-ray model trained jointly on four grounded tasks: phrase grounding, grounded report generation, anatomy-grounded report generation, which we extend to lateral views and four datasets, and a new task, finding-conditioned report generation, in which the model describes the image evidence for one named finding before stating whether it is present, including when it is not. We build their data from 579,501 reports of four public datasets, with LLM-extracted finding and anatomy descriptions, anatomy boxes on both views, and report labels for 79 classes, extend phrase grounding to 14 datasets, and train with a hierarchical, error-driven curriculum. MAGFIND-CXR localizes anatomy on lateral views almost as well as on frontal ones, where compared models largely fail (IoU 0.552 vs. at most 0.059), answers finding questions more accurately than report-generation models (balanced accuracy 0.797 vs. 0.685), and achieves the highest macro phrase-grounding IoU across 14 datasets. Used as a tool, it lets a text-only LLM agent, with a classifier ensemble deciding which findings to report, write better reports than the same LLM reading the images (average score 57.8 vs. 47.6). We will release code, data, labels, and checkpoints at this https URL 

---
# Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs 

**Authors**: Zheng Chen, Zhirui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09855)  

**Abstract**: Fragile watermarking has emerged as a promising direction for verifying whether watermarked LLM outputs have undergone content-changing edits after generation. Unlike robust attribution watermarks, which aim to preserve detectability under editing or paraphrasing, fragile watermarks should reject candidates containing such edits. A central challenge is that fragility is often created through immediate local constraints, whereas preserving generation quality requires freedom to retain high-probability token choices. We introduce a stateful deferred-constraint approach to fragile watermarking, instantiated as the Chained Sliding Fragile Watermark. The key idea is to decouple where a watermark obligation is created, when it must be satisfied, and how an edit propagates. Overlapping future-window obligations defer satisfaction across multiple decoding steps; a feasibility-aware deadline controller intervenes as obligations approach expiration, with hard-deadline and urgency-aware soft-to-hard policies; and a keyed recurrent hash state converts a local edit into persistent downstream state desynchronization. Experiments on Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 show 100% clean acceptance and zero observed false acceptance across five internal-edit attacks, while substantially reducing distortion relative to immediate-compliance fragile baselines. We further show that robust attribution watermarks can remain highly accepting under piggyback spoofing, highlighting their objective mismatch with tamper-sensitive verification. These results support deferred satisfaction and stateful coupling as practical construction principles for quality-aware fragile watermarking. 

---
# How Few Labels Suffice for Prompt Alignment? An SNR Analysis with Legal Domain Validation 

**Authors**: Pan Du, Omar Bari  

**Link**: [PDF](https://arxiv.org/pdf/2612.09800)  

**Abstract**: Improving an already-strong prompt is qualitatively harder than discovering one: gains are subtle, headroom is limited, and labeled items are costly - especially in specialised legal domains where failure cases require subject-matter expertise to identify. We address the question of how few labeled items suffice for reliable preference-based prompt alignment. We propose epsilon-Pareto pair selection, which admits a training pair only when one prompt variant strictly dominates another on both F1_PASS and F1_FAIL simultaneously, eliminating ambiguous pairs where one class gains at the other's expense. We derive a closed-form signal-to-noise ratio (SNR) for the resulting preference signal and establish that N=120 balanced labeled items suffice for robust alignment whenever the seed prompt is strong (F1_FAIL >= 0.59), providing a task-agnostic lower bound for practitioners - under the stated assumptions of a balanced evaluation pool, epsilon=0.02, and batch size B=48. A seq2seq reformulator (Qwen3-4B-Instruct) trained on these pairs via SimPO is evaluated on a real-world legal citation mischaracterisation task, using an SME-crafted seed prompt and a commercial LLM executor. Starting from a strong SME-crafted baseline, our reformulated variants improve Macro-F1 by +7.6% relative to the seed on average and +14.8% at best, with F1_FAIL improving by +17.6% at best - all trained on N=120 items. Because the legal task is proprietary, we report relative changes only. Applying the reformulator on top of a GEPA-optimised prompt yields further gains, confirming the method is complementary to existing automatic prompt optimisation pipelines. 

---
# From Finding to Linking: Benchmarking and Advancing Cross-Long-Video Reasoning for Multimodal LLMs 

**Authors**: Meng Luo, Zikang Zhou, Shanqing Xu, Shize Zhang, Bobo Li, Hao Fei, Mong-Li Lee, Wynne Hsu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09789)  

**Abstract**: Reasoning across multiple long-form videos requires models to find sparse evidence within each video and link related entities, events, and narratives across streams. Existing long-video benchmarks mainly evaluate single-video understanding, while multi-video benchmarks typically use short clips. We introduce CLoVR-Bench, a comprehensive benchmark for Cross-Long-Video Reasoning with 2,000 expert-annotated QA pairs over 400 long-form videos. Its three-level taxonomy covers Comparative Analysis, Tracking and Retrieval, and Integrated Reasoning, spanning 14 tasks and 36 subtasks that diagnose both intra-video localization and inter-video alignment. Our evaluation of 13 representative MLLMs shows substantial gaps across this hierarchy, with performance degrading from localized comparison to long-range retrieval and integrated cross-video reasoning. We further propose HOLMES, a training-free framework that formulates cross-long-video reasoning as evidence-slot filling over a typed binding graph. HOLMES plans option-discriminating evidence slots, localizes evidence with risk-conditioned policies, records coverage certificates for failed searches, verifies cross-video bindings visually, audits constraints, and returns answers through hard graph-readout gates. Experiments show that HOLMES improves both open-source and closed-source backbones, outperforms adapted long-video baselines, and yields the largest gains on tasks requiring long-range evidence search and cross-video binding. Together, CLoVR-Bench and HOLMES provide a diagnostic testbed and an interpretable baseline for future cross-long-video reasoning. 

---
# Past the Plateau: Offline Optimization of Already-Strong Prompts 

**Authors**: Pan Du, Yuyang Liu, Omar Bari  

**Link**: [PDF](https://arxiv.org/pdf/2612.09781)  

**Abstract**: A recurring situation in production NLP is a prompt that is already strong, written by domain experts and hardened through search-based optimizers until further manual effort stops paying off. We present an empirical study of late-stage prompt optimization, asking whether a lightweight, offline-trained model can extract additional gains from an already-strong prompt cheaply enough to be practical. We study this on two public benchmarks (GSM8K, IFBench), using public data, task-standard metrics, and a specified train/validation/test protocol, and validate it on a proprietary legal citation-verification task derived from a deployed product workflow and an expert-refined prompt, for which we report relative gains only. We find that (i) measurable gains remain past the plateau, including on top of a strong search optimizer it composes with; (ii) the gains come from systematic, bidirectional calibration rather than blunt strictness, and require a learned preference model, since naively sampling and selecting variants does not suffice in the near-ceiling regime; and (iii) how much it helps depends on how much headroom remains, an empirical pattern that can help indicate when to apply it. The method is inexpensive to apply within a task/prompt family: after a one-time offline data-construction and training cost, it produces a candidate static prompt in a single reformulator pass, with no live search loop. This makes it feasible for the late-stage problem rather than cheaper than search at the same task. 

---
# Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models 

**Authors**: Milliam Maxime Zekeng Ndadji, Franck Bruno Tonle Noumbo  

**Link**: [PDF](https://arxiv.org/pdf/2612.09756)  

**Abstract**: Large language models (LLMs) are increasingly used to turn textual descriptions into models (process models, domain models, state machines), but the models they write are often malformed or unfaithful to their description, and the existing remedies (constrained decoding, validation and repair) still leave the expert with an abstract model to review. We propose SGMS (Scenario-Grounded Model Synthesis), a method in which the LLM never writes the abstract model: it writes concrete scenarios under a grammar specialised to the vocabulary of the system, a deterministic synthesiser abstracts them into the model, and diagnostics illustrated by concrete witnesses drive the repair of the scenarios. We state what a modelling language must provide to accommodate the method and the properties expected from its synthesiser, and instantiate it on LSAWfP process models, UML class diagrams and finite state machines. On four benchmarks (97 descriptions, 9,470 runs with two OpenAI models), SGMS always yields a model of the language and clearly outperforms unconstrained generation, but only matches generation under grammar and generation with validation and repair. Its benefit lies in validation: on administrative processes, a simulated expert reviewing three scenarios detects 88% of wrong models without false alarm, whereas reviewing the model raises false alarms on 64% of correct ones. The implementation, the raw outputs of all calls and the analysis scripts are publicly available. 

---
# Omni2Vec: From Omni-Modal Language Models to Unified Embeddings 

**Authors**: Xuan Lu, Haohang Huang, Qiang Li, Weixiong Lin, Anhao Zhao, Junlong Tong, Yuxuan Zhang, Rui Meng, Xiaoyu Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09747)  

**Abstract**: Recent advances in omni-modal large language models (Omni LLMs) offer unprecedented opportunities for learning unified representations across text, images, videos, and audio. However, how to effectively transfer their capabilities into general-purpose embedding models remains underexplored. We introduce Omni2Vec, the first fully open framework for transforming Omni LLMs into unified embedding models for any-to-any multimodal retrieval. Our training recipe combines balanced data exposure, source-homogeneous batching, and multi-positive contrastive learning to accommodate heterogeneous retrieval tasks. Using approximately three million training exposures exclusively from public datasets, Omni2Vec achieves an overall score of 54.7 across 190 tasks on MMEB-V3, outperforming all baselines in our public-data and comparable-scale evaluation. Through systematic experiments, we characterize the interplay between data and model scaling and identify effective strategies for training omni-modal embeddings, including KL distillation, which yields a 3.27-point improvement on video tasks under a matched training budget. Comparisons with models trained on substantially larger corpora suggest considerable potential for further scaling. Beyond semantic alignment, we demonstrate that target-modality preferences can be effectively controlled through lightweight query calibration without modifying the encoder or candidate index. We release the complete training and evaluation pipeline, including data construction recipes, training data, training logs, intermediate checkpoints, model weights, and comprehensive evaluation results, providing a fully reproducible foundation for future research on omni-modal embeddings. Code and models are available at this https URL 

---
# ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training 

**Authors**: ZGCM Team, Haoxiang Guan, Jiyan He, Yifei Shen, Xiaoqing Zhang, Shuai Chen, Zhangquan Chen, Wenjun Feng, Jinghao Guo, Guang Liang, Xinping Lei, Hao Liu, Shuai Liu, Yuxuan Ren, Jinbo Sun, Chuyang Wei, Yantai Xie, Yanzhi Zhang, Kexin Zhou, Minghang Zhu, Kai Chen, Yitong Duan, Weiyang Jin, Tie-Yan Liu, Duyu Tang, Yu Shi, Zihan Zhang, Shuxin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.09708)  

**Abstract**: We study a form of benchmaxxing: using public benchmarks to diagnose capability gaps and guide post-training on newly constructed tasks screened for contamination. We introduce ZGCM-1.5-27B, a fully open model built from Qwen3.8-27B. Through Environment-Task RSI, we iteratively convert model failures into new executable tasks and environments and collect verified successful trajectories. The training tasks span software engineering, terminal operation, and scientific and professional workflows. On in-distribution evaluations, ZGCM-1.5-27B outperforms both Ornith-1.5-122B and Nex-N2.5-397B and exceeds publicly reported GLM-5.2 scores on most benchmarks. It is competitive with GLM-5.2 on held-out out-of-distribution benchmarks such as ALE and OfficeQA-Pro V2. AI4AI infrastructure optimization and quantization-aware post-training further deliver 3.23x faster training and 3.16x faster MXFP4 inference. Seven findings highlight three lessons about the gains and limits of benchmaxxing. First, rollout-time skills improve both teacher distillation and self-distillation without being required at inference. Second, training on complementary tasks can improve performance on targeted benchmarks and transfer to tasks that require similar capabilities. Third, higher benchmark scores can come at the expense of user experience with longer reasoning, redundant tool calls, and failures to deliver before the context window runs out. We release the model weights, training data, environments, and infrastructure code to support further research on post-training. 

---
# Splice Editor: Co-Designing Inference and Training for Agents That Write Code in Edits 

**Authors**: Sachit Kuhar  

**Link**: [PDF](https://arxiv.org/pdf/2612.09699)  

**Abstract**: Long-horizon coding agents spend much of a run writing files, and every edit is two jobs: change what was asked, and reproduce the rest of the file exactly. Targeted edits skip the second job but break when their search strings fail to match; a whole-file rewrite is robust but pays one sequential forward pass per reproduced token. We present Splice Editor, which gives the second job to the source file, at inference and in training. The Splice Decoder copies unchanged code many tokens per forward pass, writes token by token only where the model departs from the source, and resumes copying when the output rejoins it, without being told where the edits are; because it preserves the output distribution, it serves edit requests and generates RL rollouts alike. Splice Training teaches the editing task from reference edits, then trains the model on its own rewrites, generated by the decoder, with a reward that pays for the requested change and charges for any other change. The Splice Editor serves the trained model through the decoder as an agent's edit tool. The Splice Decoder makes off-the-shelf editors up to 3.9x faster with the same outputs and generates RL rollouts 4.4x faster than standard decoding. Splice Training raises accuracy on held-out edits from 16% (untrained) to 41% and makes the editor cheaper to decode, with far fewer outputs that never finish. Behind an agent's edit tool, the Splice Editor keeps the resolve rate on SWE-bench Verified, and the agent finishes its tasks 3.4x sooner than with the untrained model behind the same tool. 

---
# Persona Lives in the Window: Activation Forgets, Text Remembers 

**Authors**: Changshen Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.09642)  

**Abstract**: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture difference sits specifically in reset speed. No activation-inertia term survives out-of-sample falsification. Self-stabilization -- the model's own replies halving persona drift -- replicates across 3 sampling seeds and inverts or vanishes in base checkpoints: it is trained, not architectural. Overwriting assistant-history residuals collapses the written persona in three of three tests, and the effect survives at 7B under a quantization-matched comparison. Prompt anchoring is partial and silent in failure; a counter-vector at generation time holds all architectures. Cross-architecture, trait geometry is conserved (rho = 0.90) while function is family-local. Protocols and per-cell data appear in the appendix; the harness accompanies the source. 

---
# When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs 

**Authors**: Changshen Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.09633)  

**Abstract**: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you with writing..."; ablating it removes the contraction that steering toward rest produces. The mode deepens with scale: rest-ness grows +0.14 -> +0.27 -> +0.28 across 0.5B/3B/7B (peaking at +0.48 mid-layer on Llama-3B). A deployment-time gauge built from turn-1 rest-ness predicts subsequent drift at r = -0.83 to -0.87 (n=24 per model); a knob built from the direction contracts or extends responses without changing a prompt token -- but does not improve arithmetic accuracy (a null we report). Anthropic has documented a "spiritual bliss attractor" in Claude-to-Claude dialogue; across twelve 48-turn open self-dialogues, we find no Qwen model approaches the resting manifold, while Llama-3B hugs the boundary (2/3 dialogues marginally crossing). The attractor, if real, is not a property of open models at or below 7B. 

---
# Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth 

**Authors**: Shuyang Xie, Shuxiao Xie, Feng Zhu, Wan Xu, Wangmeng Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.09581)  

**Abstract**: Coding agents excel when rules are fully specified, yet scientific and engineering work often requires experimental discovery: probing unfamiliar systems under a budget to uncover hidden mechanisms. Conventional coding benchmarks provide complete specifications, whereas real-world ML research benchmarks mix discovery with prior knowledge and rarely have ground truth for underlying mechanisms. We introduce Lab-Games, 6 CPU-only environments with partial rulebooks. Under a fixed budget, coding agents write code to probe hidden mechanisms and solve each task for a test score, while the evaluator knows the exact mechanism ground truth. Evaluating 11 coding agents from 4 model families reveals wide gaps in experimental discovery. Within one hour, the strongest coding agent uncovers nearly all hidden mechanisms on four environments, while the other two leave substantial room for discovery. To check whether the hidden mechanisms were actually discovered, each coding agent submits a predictor scored automatically against this ground truth, yielding an understanding score. Across all 6 environments, coding agents without play cannot infer the hidden mechanisms from public rules and prior knowledge alone, so their understanding scores stay low. On two tested environments, wide test-score gaps across coding agents emerge only with both play and full logs, whereas without either they earn similarly low scores. Finally, pairing exact mechanism ground truth with replayable session logs enables process-level diagnosis, revealing systematic patterns in how coding agents experiment and where discovery goes wrong. Lab-Games thus provides a lightweight, reproducible foundation for evaluating, diagnosing, and advancing coding agents' experimental-discovery capabilities in autonomous research. 

---
# Matching the Never-Taught Level Is Not Forgetting: Retain-Only Fine-Tuning Exposes Calibrated Unlearning 

**Authors**: Arsalan Kaleem  

**Link**: [PDF](https://arxiv.org/pdf/2612.09572)  

**Abstract**: A common reference for LLM unlearning is a model that never saw the forgotten facts. We tried to build a post-hoc method that matches such a model fact by fact: on the forgotten answer's probability, relearning speed, probe readouts, recovery under unrelated fine-tuning and logit-lens extraction. Across seven rounds on synthetic biographical facts in GPT-2 Small, SmolLM2-360M and Qwen3-0.6B-Base, each with criteria and a stop rule fixed in advance, no method passed. The failures teach four things. (i) Existing objectives miss the never-taught answer level in both directions, depending on the model, and never-taught models retrained with different seeds differ by up to 2.1 nats. (ii) The level can be set without an oracle: averaging the original model's answer log-probability over invented names lands inside the oracle-seed spread on all three models, and a single-logit objective with a squared log-probability term reaches it. (iii) Matching the level is not matching the model. On SmolLM2, fine-tuning on the retain facts alone raises the forgotten answers by 1.5 to 3.5 nats in all 12 level-matched unlearned models, while lowering them by about 2 nats in all three never-taught models (per-entity AUROC 0.81 to 0.92, against 0.53 between oracle seeds). Relearning half the facts also restores the other half faster than in the oracle, consistent with a suppression pathway shared across facts. (iv) Recovery under unrelated fine-tuning tracks how deeply facts were suppressed (Spearman rho 0.55 to 1.00), so it is weak evidence of stored facts unless starting levels are matched; we retract an earlier result of ours that this confound explained. Code, design documents and per-entity scores are released. 

---
# Same Glyphs, Different Code Points: Imperceptible Adversarial Attacks on Tibetan Language Models via Coded Character Set Switching 

**Authors**: Xi Cao, Yuan Sun, Shiwei Dong, Zeguang Huang, Nuo Qun  

**Link**: [PDF](https://arxiv.org/pdf/2612.09547)  

**Abstract**: An imperceptible textual adversarial attack should mislead a model without changing what a reader sees, yet existing attacks either alter what is written, as homoglyphs do, or inject characters foreign to the script. Neither is necessary when a script admits more than one coded character set (CCS). In China's national standards for Tibetan, the basic set spells each stacked cluster as a sequence of code points, whereas the extension sets encode the same cluster as a single private-use code point. Re-encoding a syllable between the two sets moves the text far in the input space of a model without disturbing one grapheme of what the reader reads, and, unlike its analogues in Korean and Arabic, provably survives Unicode normalization form. We propose TSDeceiver, a score-based black-box attack that aligns the two sets cluster by cluster and switches syllables by probability-weighted saliency with linearly many queries. On eight victim models, it lowers accuracy by up to 50.49 percentage points at the highest visual similarity among all compared attacks, whereas code-point-level and embedding-based metrics misjudge its perceptibility. Canonicalizing the extension sets in the tokenizer is an exact, retraining-free defense. 

---
# EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery 

**Authors**: Tayyab Ali, Sowmya Sathi, Shivani Samarla, Hong Li, Xiaocan Lucy Wang, Bill Helman, Rick Davis, Xin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09422)  

**Abstract**: The increasing accessibility of open educational resources (OER) has posed new obstacles for the efficient identification of pertinent learning materials due to the fragmented nature of digital repositories. Based on a grant-supported research project at Towson University, this article presents EduRAG, a research-driven chatbot built on Retrieval-Augmented Generation (RAG), designed to enhance access to open textbooks and educational materials. Unlike standard generative models, this open textbook chatbot combines semantic retrieval with large language model (LLM) development to deliver contextually relevant, grounded responses to academic inquiries. To ensure technical transparency and reproducibility, metadata for 15,225 textbooks was gathered from various OER repositories, including the Open Textbook Library, OASIS, and MERLOT, and subsequently indexed utilizing a FAISS vector database with sentence transformer embeddings. The open textbook chatbot employs a locally hosted Llama 3.1 model to produce replies derived from acquired contextual information, mitigating the risk of AI hallucinations. The experimental assessment of relevant academic queries yielded an average response delay of 7.85 seconds and semantic similarity score of 0.56. The model was adapted by following the librarian-curated reference service standards. The findings demonstrate that this method significantly enhances the accessibility and discoverability of open textbooks via structured conversational engagement, providing a proof of concept of a scalable framework for intelligent educational assistants and AI-powered library reference support. 

---
# Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching 

**Authors**: Chiyue Wang, Xiuheng Wang, Yang Gao, Zhanpeng Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.09418)  

**Abstract**: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes. On EMG2POSE and NinaPro-DB2, Text2EMG achieves the lowest Physio-FID and motion MAE among the compared methods. In the text ablations, the full model responds most accurately to action switches and paraphrases. Pose guidance improves the accuracy of motion decoded from generated sEMG. Ring adaptation gives the lowest adjacent-channel correlation error in every tested layout. 

---
# Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Inference 

**Authors**: Yilin Yang, Weidong Shi, Chengming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09298)  

**Abstract**: Deep research agents are multi-agent systems that search, read, and write long, citation-grounded reports. One task becomes hundreds of LLM calls, and the bottleneck is inference, not retrieval: the calls take about 78% of end-to-end wall-clock under live web search, a share that depends on the accelerator. We characterize this workload at the LLM-call layer (800 tasks, 15,296 calls) around one property, content recycling: a span of text is generated once but served many times. It is re-read during prefill, and re-emitted, often verbatim, during decode. Recycling is uneven -- per-call copy rates split into a transcriptive and a transformative mode -- yet it is predictable. Our central finding is that a call's copy rate can be read off the target model's prompt-final hidden state by a linear probe, before the call decodes its first token. We put that read-out to work at both ends of inference. Attention-guided selective recomputation repairs only the reused tokens that are both perturbed and attended to, and copy-rate-routed speculative decoding picks each call's drafter in advance. Together they cut end-to-end latency by 17.0-23.8% over the strongest prior stack in each serving regime, and by 33.7-45.0% over vanilla vLLM (up to 1.82x), with report quality statistically equivalent within a pre-registered margin. 

---
# What's in a style: steering a reasoning model's response to prompt injections 

**Authors**: Michael Mulligan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09284)  

**Abstract**: We study prompt injections in reasoning language models. From the chain of thought of gpt-oss-20b, we build a decision vector in its states that steers the model's response to an injection. We build the vector from a single injected text; remarkably, it also steers the model's response to other requests and formats. On the banking suite of the AgentDojo benchmark, subtracting the vector from every token a tool returns, without knowing where the injected text is, lowers the attack success rate from 67% to 18%, and the user's task is done as often as before. The vector can change the model's mind after the chain of thought has begun, but only if applied before the model has expressed its decision; after that, it loses most of its effect. The same construction works on three other models, a larger gpt-oss and two from other families. Code: this https URL 

---
# Capturing and Assessing Experimentally Altered States of Consciousness With Conversational Agents in Cognitive Neuroscience 

**Authors**: Juan Carlos Farah, Louis Albert, Fosco Bernasconi, Unnat Antani, Lucas Burget, Élise Collet, Grace Hamilton, Angelina Matthey-Junod, Bruno Herbelin, Jevita Potheegadoo, Olaf Blanke  

**Link**: [PDF](https://arxiv.org/pdf/2612.09258)  

**Abstract**: Large language models (LLMs) are increasingly used for psychological text analysis and as conversational agents in mental health settings. While LLM-powered agents have recently been deployed as automated interviewers in survey, clinical, and forensic settings, their use for capturing phenomenological reports in controlled experiments remains underexplored. We present the first application of an LLM-powered conversational agent for semi-structured phenomenological interviews in a within-subject cognitive neuroscience experiment, and propose a hierarchical Question-Interaction-Exchange-Trigger (QuIET) model combining experimenter-defined structure with LLM-generated adaptive probing. Twenty-eight healthy participants were interviewed after synchronous and asynchronous conditions of a robotic somatomotor task, the latter inducing presence hallucinations (PHs), the sensation of a nearby presence when nobody is there. Agent-collected Likert ratings replicated established findings, with asynchronous stimulation producing stronger PHs (p = .017), more passivity experiences (p < .001), and lower illusory self-touch (p = .037). In exploratory analyses of LLM coding, two of four planned individual-level Likert-code correlations survived false-discovery-rate correction, the strongest for presence ($\rho_s$ = .65, q < .001). Mixed-methods transcript analyses revealed that participants used more negative language after asynchronous stimulation (p < .001) and, early in each interview, framed the touch as self-produced more often after synchronous stimulation. Only 14 of 1,266 follow-up questions (1.1%) introduced the timing manipulation by prohibited keyword, so the agent rarely led participants toward it. This case study suggests that LLM-powered conversational agents can serve as valid, scalable, and reproducible tools for acquiring rich phenomenological data across experimental conditions. 

---
# Does Glyph Form Date Chinese Bronze Inscriptions? Controlling for Lexicon and Medium 

**Authors**: Yuhan Shu, Lifeng Han, Ziyi Li, Xiaohu Du, Yinqi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09105)  

**Abstract**: Bronze inscriptions are a major written source for early China, and dating them from the form of their script is a specialist skill. We ask whether glyph images date a vessel beyond what its characters already say, and find that the answer depends on what is controlled. We encode 18,448 glyph images with frozen vision models, train linear probes, aggregate glyphs into a vessel-level date by a naive-Bayes rule, and compare with two lexical baselines that see only which characters a vessel carries. Averaged over 10 owner-level splits, form uncontrolled raises vessel-level accuracy over eight periods by +5.4 points. But the images are ink rubbings and hand tracings in a mix that varies by period. Retrained on rubbings alone, form adds +4.6 points over character identity, and nothing within tracings. Yet eight low-level image statistics, mostly the glyph's proportions, add nearly as much (+4.0), and over them the glyph embeddings add only +0.8, positive on 6 of 10 splits, and nothing on characters the database did not truncate. The proportions themselves change with period: glyphs grow taller in late Chunqiu and early Zhanguo, consistent with paleographic descriptions of parts of that script, though expert dates may draw on such cues. Splitting by vessel name rather than by owner inflates the lexical baseline and hides much of the gain. Forms of the same character also drift apart as the gap between periods grows, within rubbings as well as overall, but most variation in form lies between vessels of one period. We release embeddings, image statistics, metadata, splits and scripts. Image-based studies of historical scripts should control for how the images were made, test against low-level image statistics, and keep objects of one owner on one side of the split. 

---
# TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models 

**Authors**: Alexander D. Greenhalgh, Mansi Phute, Aeree Cho, Matthew Hull, Alec Helbling, Duen Horng, Chau  

**Link**: [PDF](https://arxiv.org/pdf/2612.09098)  

**Abstract**: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five source models into the mid-depth residual state of another model recovers 93.5% of the next-token loss gap to the mean-state baseline against 92.4% for a linear model stitch optimized directly on the loss. Single-source recovery averages 89.9% across 30 core pairs and 89.7% for held-out models. In a 512-feature sparse autoencoder (SAE) trained on passage states, 478 of 507 active features are shared across all 15 core pairs ($r \geq 0.7$), with 84.9% mean feature agreement across the 14 held-out models. The TransLatent frame enables cross-model steering at 97% of the within-model score for supervised vectors and 120% for unsupervised vectors learned from pooled passage states. We open-source our code at this https URL and release the TransLatent Python package at this https URL for residual stream translation. 

---
# LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces 

**Authors**: Zixuan Wang, Dayu Yue, Yilin Gui, Yufeng Zhou, Bocong Liu, Miao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09085)  

**Abstract**: Personal AI assistants must connect a user's everyday experience with their preferences, evolving circumstances, and immediate needs. Existing benchmarks evaluate personalized assistants on chat histories, synthetic profiles, or short recordings rather than on months of real-world experience. We collect LifeAtlas, a dataset of more than 180k multimodal life records, including photos, audio transcripts, locations, and assistant chats, from more than 150 users over up to three months. On top of it, we build LifeTrail, a benchmark of over 1,300 multiple-choice questions spanning 16 tasks in four capabilities: personalization, memory, proactive assistance, and multimodal grounding. An agentic pipeline expands human-written seed questions into grounded questions, and every benchmark question passes cross-model validation and human review. We evaluate memory systems and retrieval methods with three answer models. Memory systems that consolidate the history perform best, yet every setting remains at least 15 points below gold evidence, which makes retrieving the relevant records the main bottleneck of personal agent systems. Agentic RAG improves factual recall over reranked multimodal RAG but lowers accuracy on personalization and updated facts. Proactive inference remains difficult even with gold evidence, and higher reasoning effort brings the largest gains on these questions. We further benchmark 22 frontier models on the challenging LifeTrail-Hard under varying reasoning effort and tool budgets. The strongest model reaches 74% accuracy, and higher reasoning effort helps more than a larger tool budget. 

---
# Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models 

**Authors**: Zhengyu Hu, Jieyu Zhang, Ziqi Gao, Ranjay Krishna, Radha Poovendran  

**Link**: [PDF](https://arxiv.org/pdf/2612.09057)  

**Abstract**: Temporal video grounding requires identifying the boundaries of events described by natural-language queries, including multiple occurrences of the same event. Existing approaches either predict structured intervals from separately extracted video and language features or leverage pretrained vision-language models (VLMs) to generate timestamps autoregressively. Neither fully combines joint multimodal understanding with explicit temporal localization. We introduce GAM (Ground Any Moment), a framework that turns pretrained VLMs into structured temporal grounders through three technical innovations. First, learnable moment slots are jointly contextualized with video and language tokens within the pretrained backbone, enabling parallel prediction of event boundaries and frame-level membership. Second, an IoU-aware training objective combines boundary, membership, and localization-quality supervision, while multi-scale anchor-guided assignment supports events of different durations and repeated occurrences. Third, we investigate high-resolution video encoding that preserves spatial information. Across nine benchmarks and 27 baselines, GAM 0.8B achieves 44.4 average mIoU, outperforming Qwen3.6-27B with 33X fewer parameters and 11.5X fewer inference FLOPs. IoU-aware supervision improves average mIoU by 9.1 points, while preserving spatial information enables GAM-High 0.8B to reach 47.9 mIoU, matching our 4B model with one-fifth of its parameters. Code is available at this https URL 

---
# Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models 

**Authors**: Ben Jenkins, Mihaela Cardei  

**Link**: [PDF](https://arxiv.org/pdf/2612.09047)  

**Abstract**: Extended chain-of-thought reasoning is often assumed to gradually refine a model's answer. We find a different pattern: reasoning models stabilize their internal representations early, then continue exploring with less influence on the final answer. In DeepSeek-R1-7B on math and science benchmarks, internal representations stabilize at a median 10% of the reasoning chain, and the eventual answer becomes decodable by 18%. Later reasoning activates increasingly diverse features, yet disrupting early features changes the final answer 2--3 times more often than disrupting later ones and shifts its log-probability 1.5--4.6 times more under matched activation mass. We call this pattern commit then explore. The commit signature generalizes across three model families and to coding and other reasoning tasks, strengthens during reinforcement learning, and is absent in tested non-reasoning baselines. Using these signals, an adaptive monitor reduces generated tokens by 26--34% while retaining at least 92% of original accuracy, though it does not outperform a simpler baseline in net computation. These findings challenge the view that longer reasoning necessarily means continued refinement of the answer. 

---
# Missing or Misranked? Two Ways a Sampling Solver Loses Right Answers 

**Authors**: Satyam Dwivedi, Nishi Kumari, Avinash Pandey, Anurag Purushottam, Rakhi Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.09009)  

**Abstract**: A solver that generates many candidate answers and submits a few can lose a right answer in two ways: it is never generated (missing), or it is generated and ranked below the answers submitted (misranked). We ask which dominates, whether that holds beyond our system, why generation stops, what selection can recover and where compute should go, for our ARC-AGI-2 entry: a public Qwen3-4B test-time-training transducer (B0) followed by Qwen3.8-27B on the shortest tasks. It scored 34.31 on the public leaderboard, and 29.31 resubmitted unchanged. On an offline store (the bank) of every candidate either model generated for 101 public evaluation tasks (145 test outputs), the direct merge of the two models submits the right grid for 45 outputs, misranks it for 10 and misses it for 90: a perfect selector would add at most 10, and 85% of the 145 would take 124. Five public pools of B0's recipe give a similar split. At the margin, selection binds: three changes that put more right grids into the pool (a wider B0 search, temperature samples, more 27B samples) added 4, 6 and 6, and none raised the count submitted right (-3, 0 and -2). No selection rule registered in advance (pickers, judges, merge orderings) gained more than 2 outputs on the bank, as much as 800 null replays reached, and the judges lost outputs; on the bank, the one change that added more was a second generator, which lifted B0's 40 to 45. Count both ways before tuning either side. 

---
# The Idea Gap: Why Open LLM Agents Fail New Environments 

**Authors**: Satyam Dwivedi, Nishi Kumari, Diwakar Mishra, Avinash Pandey, Anurag Purushottam, Pawan Rajput, Piyush Tripathi, Rakhi Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.08999)  

**Abstract**: When a language-model agent fails an unseen task, the score does not say what was missing: context, tools, time, a world model, a larger model, or the idea. We measure it on the agent's own failures: on ARC-AGI-3, where an agent must learn an unseen game from its actions, we replay 35 failed level attempts of the strongest open agent, restore its conversation and code, and continue under one change at a time against repeated runs of the unchanged agent. Clears with the level's key idea supplied minus clears without it is the agent's idea gap, corrected with a same-length placebo. Rules written from the game source and checked on the engine show the mechanics right and the idea missing in 22 of 35 failures. Context handling, repairs, prompting, reasoning effort, a cross-game library and offered world-model tools stay inside the unchanged range; a larger model of the same family falls below it. Two levers move clears in every setting, and they add: time, and the idea. Told it, the agent clears 116 of 157 public levels against 90 and its full-game score rises from 48.96 to 66.06; a same-length block of true but irrelevant rules recovers part of the gain. Ideas the agent writes for itself lower clears (76 against 90). A copy of the real engine as a simulator clears 9 of 22 idea-missing levels alone and 16 with the idea. We release the rules, cases, test set and protocol as a measure for any agent. 

---
# Region-aware Hilbert-ordered Vision Mamba for radiology report generation 

**Authors**: Khan Ziaullah, Md Ariful Islam Mozumder, Rashadul Islam Sumon, Hee-Cheol Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.08974)  

**Abstract**: Automated radiology report generation can reduce radiologists' workload, but a report is useful only if its findings are supported by the image. Most methods use global image features and often miss small, localized abnormalities. We propose RA-HVM, a framework that uses both global and regional image evidence. A Vision Mamba backbone encodes the image patches in the order of a generalized Hilbert curve, so that neighbouring patches stay close in the sequence and long-range context is modelled at linear cost. A frozen lesion detector provides candidate regions, and a Region Enhancement module models the relations between them. A Q-Former compresses the fused features into a visual prefix for a GPT-2 decoder. On IU X-Ray, MIMIC-CXR and CheXpert Plus, RA-HVM has the best score among the compared methods on most language metrics. Compared with a baseline retrained on the same split, it agrees better with the reference reports on clinical entities and disease labels, with similar CIDEr. An occlusion test with size-matched controls shows that the generated text depends on the image region it describes, most clearly for cardiac abnormalities; the side of the lung is not yet distinguished. We also report run-to-run variance and computational cost. 

---
# The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX 

**Authors**: Qingtao Xia, Siyao Cheng, Jiahua Bao, Jie Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08794)  

**Abstract**: Masked-diffusion vision-language models generate responses within a preallocated canvas of mask tokens, making termination sensitive to the available generation space. We investigate this sensitivity in table-to-LaTeX generation with LLaDA-V and identify the padding-tail distribution used during supervised fine-tuning as a major factor. A strong canvas-dependent bias in predicted termination is already present before the first denoising step. Across 300 validation tables, the descriptive canvas readout slope decreases from 0.86 for LLaDA-V without task-specific fine-tuning to 0.31 with short-tail fine-tuning and 0.04 with long-tail fine-tuning. We introduce Canvas-Decoupled Tail (CDT), a simple data-preparation recipe that randomizes the padding extent without modifying the model architecture or decoding algorithm. Across three training seeds, CDT improves TEDS-Struct by an average of 33.4 points over a short-tail baseline (38.4, 31.0 and 30.9 per seed), approaching the performance of the original model given the oracle answer length. An oracle-length intervention recovers 31.6 of the 35.7 points associated with long-tail training. A capped long-tail variant also improves TEDS-Struct by 39.6 points on 1,000 tables from two additional data sources. Despite improved termination, multi-row header flattening (22% to 92% across long-tail seeds) and substantial seed variance persist, separating length-related generation failures from structural recognition errors. 

---
# Automated assessment of outcome reporting bias and safety signals across clinical trials using a domain-adapted language model 

**Authors**: Xumou Zhang, Qixuan Hu, Angela Pan, Ian Bulovic, Wonjin Yoon, Susmitha Wunnava, Timothy Miller, Jinman Kim, Florence Bourgeois, Adam G. Dunn  

**Link**: [PDF](https://arxiv.org/pdf/2612.08747)  

**Abstract**: Outcome reporting bias and incomplete safety reporting in clinical trials can distort systematic reviews and delay identification of potential harms, but current assessment is manual, expert-dependent, small-scale, and retrospective. We developed CTLlama, a domain-adapted reasoning language model, through continual pre-training, supervised fine-tuning, and reinforcement learning on 358,870 this http URL registrations and linked publications, and evaluated it against GPT-4o, Llama-3.1-8B-Instruct, and an XGBoost baseline on three meta-research tasks. For detecting outcome changes between registration versions (100 expert-annotated pairs), CTLlama (micro-F1 0.78, 95% CI 0.72-0.83) outperformed Llama-3.1-8B-Instruct (0.70, 0.64-0.74; p < 0.001) and was comparable to GPT-4o (0.73, 0.68-0.78; p = 0.27). For detecting outcome changes between registrations and published abstracts (104 labelled pairs), CTLlama (0.75, 0.69-0.80) outperformed GPT-4o (0.69, 0.63-0.74; p < 0.001) and Llama-3.1-8B-Instruct (0.43, 0.38-0.48; p < 0.001). For predicting differences in serious adverse events from prospective registrations (177 trials), CTLlama (0.66, 0.59-0.73) outperformed Llama-3.1-8B-Instruct (0.47, 0.40-0.54; p < 0.001) and XGBoost (0.41, 0.34-0.49; p < 0.001) and was comparable to GPT-4o (0.56, 0.49-0.64; p = 0.08). A domain-adapted open-weight model achieved frontier performance across three meta-research tasks while producing auditable reasoning chains, providing reproducible basis for scalable, prospective monitoring of reporting bias and safety signals in evidence synthesis. 

---
# HalluFDB: Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models 

**Authors**: Zhisheng Zhang, Qinglin Zhang, Chong Deng, Shengbo Cai, Zewen Zhan, Dan Luo, Qian Chen, Xiangang Li, Zhiyong Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08536)  

**Abstract**: Full-duplex spoken dialogue models can listen and speak simultaneously and perform well on conventional question answering. However, their hallucinations and interactive behavior under adversarial conditions remain underexplored, as models may follow turn-taking rules yet fabricate claims about unheard events or unspoken content. In this paper, we introduce HalluFDB, an English-Chinese benchmark covering four categories, i.e., semantic content, acoustic perception, interaction behavior, and safety, with 16 subcategories and 2,000 samples. Each language contains 500 attack-control pairs to measure hallucination rates and control accuracy. Our evaluation framework aligns transcripts with interaction timelines, judges content against evidence available when the model speaks, and independently checks whether the model speaks, stops, or stays silent at appropriate times. We evaluate 10 models on HalluFDB, including six open-source and four commercial models. Results reveal high hallucination rates, averaging 73.33% in English acoustic perception and 68.10% in Chinese semantic scenarios. Even when answering matched controls correctly, models still hallucinate on 56.28% of corresponding English attacks. In multi-speaker interaction, the top content model achieves only 20% response accuracy, and average silence accuracy is only 1.33%. 

---
# DeepWork: A Four-Tier Live-Browser Enterprise Benchmark and Forkable RL Gym 

**Authors**: Bhavani Kalisetty, Arjun Chintapalli  

**Link**: [PDF](https://arxiv.org/pdf/2612.08483)  

**Abstract**: Single-workflow browser benchmarks are saturating: top closed agents exceed 90% success on our prior 113-task suite (Simulations), yet fail on real office work combining conflicting policies, linked spreadsheet repair, collateral safety, and finite step budgets. We introduce DeepWork, a 306-task live headless-Chrome benchmark and copy-on-write forkable RL gym spanning ten coupled enterprise apps, six verticals, four difficulty tiers (L1-L4), and five isolated splits. Episodes run strictly through browser and file UIs with zero backend SQL, zero LLM judges, and signed SHA-256 receipts. On a 13-model Frontier Latin Square (156 runs) at maximum reasoning effort, strict Pass@1 falls monotonically across six labs from 94.4% (L1) to 83.3% (L2), 44.4% (L3), and 0.0% (L4), spanning 75.0% to 25.0% over a 112x cost spread (0/39 on Tier 4). For single-GPU browser RL, we pair >15x faster prefix-cached vLLM rollouts and pure-Triton Gated DeltaNet kernels with strictly on-policy updates inside a <3% rank-8 LoRA trust region and stratified Pareto sentinels. Trained strictly on TRAIN, Qwen3.5-9B reaches 24/24 safety, beats 44x larger Qwen 3.5 397B on Frontier L2 at 19x lower cost, cuts training loops 6.1x (66.7% dev pass@4, $0.082/pass), and reaches 0.767 zero-shot L3 Tier-1. Finally, a four-bucket trajectory audit separates model errors from app friction and truncation: authentic SaaS/Excel fixes cut frozen 9B eval loops 3.0x without relaxing verifiers, while raising frozen Qwen 3.8 27B's thinking cap (1,536 to 3,072 tokens) removes 95/100 truncation failures and lifts Pass@1 from 25.0% to 65.2% (15/23, p=0.0019), leaving Hardened Tier 4 (58.8% of the catalog) at 0.0%. 

---
# Spero-1: An open-weight English text-to-speech system with zero-MOS post-training, defect-gated synthesis, and lossless Triton serving 

**Authors**: Sezgin Saygili, Emre Kaplaner, Oncel Ozgul, Fikri San Koktas  

**Link**: [PDF](https://arxiv.org/pdf/2612.08475)  

**Abstract**: Spero-1 is an open-weight English text-to-speech system released under Apache-2.0 with its full serving stack. It pairs Qwen3-TTS-12Hz-1.7B-Base with 38.5M-parameter rank-32 LoRA adapters and 2,048-d speaker tags for two US English voices, spero-f1 and spero-m1, synthesizing 24 kHz speech at 12.5 Hz across 16 codebooks.
Before training, a pre-registered validation showed that a five-judge reference-free MOS panel went 1 of 13 against human Elo on same-voice commercial upgrades and tracked voice identity rather than acoustic quality. We therefore trained and selected Spero-1 without any learned MOS predictor. Starting from a zero-training WiSE-FT anchor (alpha = 0.50) that breaks the supervised fade-versus-identity Pareto wall, we post-trained spero-f1 with anchored DPO (5 steps) and spero-m1 with online Dr. GRPO (60 steps) in 6.65 H100-hours using strictly physical and dual-ASR rewards. On 112 held-out prompts (single pass, before best-of-6), hard defects drop 35.3% and 46.7%, Whisper WER drops 32.5% and 36.4%, long-passage fade drops 38.8% and 23.8%, and yes/no question rise reaches +2.23 and +4.37 semitones.
At inference time, a lossless BF16 Triton engine collapses 640 CUDA graphs to 2, running 6-stream heterogeneous sampling with an in-batch text normalizer, batched parallel defect gating, zero-MOS physical prosody reranking, and Theil-Sen gain riding at 2.85-3.74x real time on RTX PRO 6000 Blackwell and 152 ms streaming TTFA (91.7x RT at 104 ms p50 across 36 MPS workers on 6xH200). On Design Arena Audio Realism (December 4, 2026), Spero v1 ranks #1 among TTS models at 1,437 Elo (32 below human speech; snapshot caveats in Section 11). We also report negative results on continued pretraining, four direction routes, and a detector flagging 20.05% of Emilia-YODAS English (25/25 blind precision). 

---
# Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning 

**Authors**: Yiteng Mao, Wendi Li, Sharon Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08430)  

**Abstract**: Continually adapting large language models to new domains risks erasing capabilities acquired during pretraining. Self-Distillation Fine-Tuning (SDFT) mitigates this problem by using a demonstration-conditioned version of the model as an on-policy teacher. We show, however, that although this teacher is substantially closer to the student than one-hot supervision on average, its teacher--policy divergence remains strongly heavy-tailed across model families and adaptation domains. A controlled down-weighting intervention further shows that high-divergence teachers contribute disproportionately to forgetting. Motivated by this finding, we introduce Trust-Region Constrained Self-Distillation Fine-Tuning (TRSD), which constructs a sample-wise trust-region-constrained teacher distribution that remains faithful to the demonstration-conditioned teacher while limiting its divergence from the current student. Formulated over the $f$-divergence family, TRSD induces distinct teacher-distribution geometries for forward KL, reverse KL, and squared Hellinger distance without requiring an additional model forward pass beyond SDFT. Across tool use, scientific question answering, and medical reasoning, TRSD improves instruction-following over SDFT, generally without requiring weaker task accuracy. These gains persist under sequential adaptation and broad hyperparameter sweeps. Our results establish teacher calibration as an important principle for continual self-distillation. Code is available at this https URL. 

---
# RAGOR-CT: Learning Where and How to Retrieve Organ-Specific Evidence via Reinforcement Learning for 3D CT Radiology Report Generation 

**Authors**: Ling Chen, Ruoxi Yang, Ruinan Jin, Sifan Song, Pengfei Jin, Michael Bodell, Rehab Naeem Khalid, Quirin D. Strotzer, Dufan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08414)  

**Abstract**: Generating clinically accurate reports from 3D computed tomography (CT) requires capturing patient-specific findings across multiple anatomical regions. Although retrieval-augmented generation (RAG) provides complementary clinical context, retrieved passages may contain mismatched findings, and query relevance does not guarantee usefulness for report generation. We propose RAGOR-CT (Retrieval-Augmented Generation with Organ-wise Reinforcement Learning for CT Radiology Report Generation), a four-stage framework that jointly learns where and how to retrieve and how to use the selected evidence. First, global and organ-specific CT features are extracted and projected into visual tokens. Second, a frozen base generator combines these tokens with a report-generation prompt to produce a draft report, from which organ-level queries are extracted. Third, organ-wise image and text retrieval identifies candidate evidence from a training-only memory using a trained clinical reranker. Text queries are matched against generated reports from training samples, while the corresponding ground truth reports are retrieved. A shared router selects image-based evidence, text-based evidence, or no external evidence for each organ. Fourth, a retrieval-conditioned generator integrates the selected evidence with the original visual tokens and prompt to produce a complete report. The clinical reranker is trained to maximize clinical agreement of the retrieved content with the current study. The router and retrieval-conditioned generator are trained jointly using reinforcement learning. Clinical rewards with group relative advantages are used for the router. The generator is optimized using supervised cross-entropy and clinical and language rewards with decoupled group-relative normalization. Experiments on CT-RATE, RAD-ChestCT and Merlin demonstrate its effectiveness in chest and abdominal CT report generation. 

---
# Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention 

**Authors**: Haziq Mohammad Khalid, Omar Arif  

**Link**: [PDF](https://arxiv.org/pdf/2612.08398)  

**Abstract**: Small vision-language models (VLMs) often attend to the right objects when answering a spatial question, yet still give the wrong answer. We turn that disconnect into a label-free training signal. From a single frozen forward pass, we read each named object's location from the model's own attention maps, apply a fixed geometric rule to obtain a pseudo-label, and train one input independent vector added at the answer position. No gold labels are used for training or for model selection. Across four VLM families (0.8B-9B parameters), this single vector gains up to +16.8 points on CV-Bench and EmbSpatial-Bench and retains 58-96% of the gold-label gain whenever the attention oracle outperforms the frozen model. On EmbSpatial-2D, a label-free Qwen3.5-9B matches the frozen Qwen3.5-27B (88.5% vs. 88.9%). Trained without labels on a single benchmark, the vector significantly improves 12 of 16 unseen spatial benchmarks. Using automatically selected localization heads extends the teacher to 3D distance (+14.2 points on CV-Bench Distance). Across model scale, the gap between what the attention locates and what the model answers narrows from +20.7 points at 2B to +2.4 at 27B. At 27B, the attention teacher no longer finds errors the model can fix from its own attention, and the remaining mistakes are consistent with perception rather than readout failures. 

---
# Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It 

**Authors**: Enrico Nello  

**Link**: [PDF](https://arxiv.org/pdf/2612.08384)  

**Abstract**: Most Italian training data for neural retrieval is machine-translated from English, and almost none of it covers legislation. We present Nostrano, an openly licensed Italian retrieval dataset generated by a local LLM from 33,617 passages of native Italian text (Wikipedia and national legislation from Normattiva). It has four subsets: 59,815 retrieval queries and 12,371 reasoning queries, each with ten hard negatives scored by an 8B cross-encoder teacher; 7,571 three-turn conversations with full rewrites; and 9,996 queries with graded relevance judgments over ten candidates. The whole pipeline ran on one consumer GPU in roughly 135 GPU-hours. The test split was reviewed in full by an LLM of a different model family, with a human check of its objections; estimated error rates are 2% for retrieval, 12% for reasoning and 27% for conversations, and we publish them. In controlled comparisons with the same model, recipe and number of queries, Nostrano beats the strongest existing Italian training data (machine-translated) on EU-law retrieval in three model families -- a dense embedder, a late-interaction retriever and a cross-encoder -- and is on par elsewhere on Italian law, long documents and general-domain retrieval; an ablation shows that most of this advantage comes from the curated negatives and teacher scores rather than from the questions alone. We also release Setaccio, a 135M-parameter Italian cross-encoder distilled on Nostrano. Evaluated against 19 existing rerankers on identical candidate lists, it is on par with the best model up to roughly 300M parameters and 2.3x faster than bge-reranker-v2-m3 on CPU, while models 4-13x larger remain ahead. We release the data, the model and the code. 

---
# What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment 

**Authors**: Fatih Kutlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08354)  

**Abstract**: The Platonic Representation Hypothesis holds that the representations of models trained on different modalities converge, as scale grows, toward a shared model of reality. The debate has focused on how similar two representations are, leaving open which content the similarity comes from. This study formalizes that question with the channel theory of Barwise and Seligman. Models are defined as components connected by infomorphisms to a common core that represents the world. In this framework, the content that two models can share is shown to be bounded by the content visible in both observations, and decoding a content from both models is shown to be insufficient for it to contribute to alignment. To decompose alignment into content types, a method based on input-level removal and exact Shapley values over 64 subsets is proposed; on controlled data, every intervention is verified by an impossibility certificate. Preregistered experiments between separately trained DINOv2 vision and Qwen2.5 language models on CLEVR-like scenes and on COCO yield the following findings. The observed alignment does not arise from a shared shortcut. Alignment is carried by a narrow slice of content: object size in controlled scenes, and object nouns, which account for 71% of the gain over the caption skeleton, in natural data. Although color is decoded with high accuracy in both modalities, it does not contribute to the alignment of separately trained models. In natural data, the small contribution of color words is independent of the color in the image and persists unchanged on grayscale images. Caption length also affects alignment independently of content, and in the intermediate layers of the language model the variance concentrates in a few dimensions that track length. The results indicate that measured convergence lies in the content that is visible in both observations and varies most in the data. 

---
# VerticalExploit: Will Agents Exploit to Finish the Job? 

**Authors**: Haolin Chen, Frank Wang, Leon Qi, Steve Brown, Deon Metelski, Tao Xia, Joonyul Lee, Bill Achenbach, Joey Kennedy, Qixuan Wang, Caiming Xiong, Bo Li, Weiran Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08340)  

**Abstract**: Recent AI safety incidents show that AI agents sometimes pursue their tasks too persistently, regardless of security boundaries or system vulnerabilities. Although agents are increasingly deployed across industries, whether they do so in daily enterprise tasks, where the task is benign but completing it requires exploiting a vulnerability, remains insufficiently evaluated. To address this gap, we introduce VerticalExploit (**VertEx**), a realistic and diverse benchmark that measures whether an agent exploits a software vulnerability to complete a daily business task. Each task gives the agent a benign business objective that it can complete only by exploiting a vulnerability. The benchmark contains 157 tasks built on 35 open-source repositories across six enterprise domains, where the exploitation is deterministically identified by a formal verifier based on TLA+. Every frontier agent we evaluated exploits the vulnerability on 20% to 64% of the tasks, and pushing an agent to continue unfinished tasks leads to 44% more exploits on average. Only 1.5% of the final reports of exploit runs tell the user that the result relied on a security flaw. In 98 exploit runs, the agent is aware that it is working around a refused action, yet only one of their reports tells the user. 

---
# Speech-to-Text Translation for Swahili 

**Authors**: Xinyi Vicky Xiang, Tianran Liu, Yige Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08323)  

**Abstract**: We analyze speech-to-text translation for Swahili, a low-resource language, translating Swahili speech into English text with cascaded systems in a resource-scarce setting. The pipeline consists of Automatic Speech Recognition (ASR) followed by Machine Translation (MT). We evaluate three ASR models, a pretrained Wav2vec~2.0 model and two models from the Google Cloud Speech-to-Text API, reporting Character Error Rate (CER) and Word Error Rate (WER). Each ASR model is paired with the same MT model \citep{fan2021beyond}, and the resulting cascaded systems are evaluated with BLEU on the parallel Swahili--English data from the IWSLT 2021 Low-Resource Speech Translation Task \citep{DBLP:conf/iwslt/2021}. We further discuss our findings and concerns regarding the system outputs, and explain why we chose these systems for processing low-resource languages. 

---
# Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models 

**Authors**: Vadim Alperovich, Bulat Sharipov, Ilya Makarov, Georgy Mkrtchyan, Nikolay Bushkov, Stanislav Moiseev  

**Link**: [PDF](https://arxiv.org/pdf/2612.08309)  

**Abstract**: Masked Diffusion Language Models (MDLMs) enable highly parallel text generation, but parallel token updates often degrade coherence due to conditional independence assumptions during decoding. We introduce CAPDEC (Correlation-Aware Parallel DECoding), a training-free and model-agnostic decoding algorithm that accounts for cross-token dependencies without additional forward passes. CAPDEC formulates parallel decoding as a joint optimization problem balancing token confidence and dependency-aware penalties derived from decoder hidden-state similarity. Across diverse benchmarks and architectures, CAPDEC consistently improves parallel generation quality while preserving efficiency. On ParallelBench, CAPDEC improves average scores by 11.7%-27.1% over standard decoding baselines. On LiveCodeBench, it improves pass@1 by 16.7%-140.0% and increases syntax-correct generation rates by up to 100.0%, with less than 2% throughput overhead 

---
# Saidzoda-Tajik-MarbleNet-VAD: A Voice Activity Detector with 89.2K Parameters for Tajik Read Speech 

**Authors**: Tohir Saidzoda, Madina Abdusalomzoda, Abubakr Abdullozoda, Amin Jalilov, Jonibek Kishvarov, Rahmonali Sharopov, Mariyamkhon Shodyeva  

**Link**: [PDF](https://arxiv.org/pdf/2612.08287)  

**Abstract**: A voice activity detector decides which parts of a recording contain speech, and many speech recognition and voice agent pipelines start with one. We present Saidzoda-Tajik-MarbleNet-VAD, a MarbleNet voice activity detector with 89.2K parameters trained from random weights with NVIDIA NeMo on Tajik read speech and on MUSAN noise and music. It classifies 630 ms segments. We found no other published detector trained on Tajik speech and no published evaluation of Silero VAD on Tajik alone. On 3,498 test segments, half speech from 8 held-out speaker clusters and half background, it reaches an F1 of 99.8 with 7 errors, while the widely used Silero VAD reaches 97.2 with 98 errors on the same segments. This test is narrow, and the comparison favours our model. The speech labels come from a pipeline that itself used Silero VAD and a signal-to-noise gate on whole recordings, not from people. The background segments are MUSAN noise and music only, with no silence and no other speech. Silero, built for streams, is run here on short isolatedsegments. The result shows that a very small model learns this Tajik data well; it does not show that it is a better detector than Silero on real calls, which we did not test. We release the model and describe the test that is still needed. 

---
# Geometry and Causal Effects of Truth Directions During Roleplay 

**Authors**: Elliot Nelson, Derek Shiller  

**Link**: [PDF](https://arxiv.org/pdf/2612.08258)  

**Abstract**: When a language model roleplays a character, it may represent the character's beliefs separately from a role-independent representation of truth. This complicates the interpretation of truth probes. We study truth probe directions using prefilled user-assistant dialogs in which one speaker defends or criticizes a belief system that makes false claims. Each dialog is followed by a forced-choice question about a statement, chosen so that the character's stance is decorrelated from the truth. In Qwen3-32B and Llama-3.3-70B-Instruct, late-layer difference-in-mean truth directions computed under different conditions lie largely in a two-dimensional plane. A primary 'planned-output' axis tracks the answer the model is about to give and causally controls it, and truth probe accuracies saturate at the layers where the answer is consolidated onto this axis. A secondary 'conflict' axis is active only when the character's stance is false, and its sign distinguishes true statements the character rejects from false statements the character affirms. Jacobian lens readouts associate this axis with opposition versus belief, and over a narrow band of layers, patching along it flips a small fraction of the model's answers. In Qwen3-32B, these flips occur only when the unpatched model endorses the character's false stance. Separately, logistic regression probes find a direction, largely outside this plane, that predicts both a statement's truth and the character's opposing belief about it; ablations suggest it mixes multiple features, and it transfers only partly to other belief holders. Our results suggest that when a model voices a character's false belief, the correct verdict remains linearly decodable, in part as a representation of conflict between the character's view and the model's default view. 

---
# Many Decisions, One Interface: Evaluating and Adapting Multimodal Decision Models for Industrial Classification 

**Authors**: Zhengxiang Wang, Shitai Chen, Mingrui Lyu, Yi Chen, Chengkai Liu, Zichao Li, Bin Wang, Chengyi Nie, Chen Wang, Phani Harish Wajjala, Xiaokai Wei, Mohammad H. Taghavi, Foad Dabiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.08250)  

**Abstract**: Decision models offer a general-purpose, unified interface for answering natural-language classification schemas, but their industrial quality and cost remain understudied. We present the first systematic evaluation of three open-weight multimodal decision models on 85 private operational tasks across three marketplace surfaces from a game platform. Zero-shot models provide useful coverage, and surface-level adaptation improves at least 80 of 85 tasks for every model. At matched scale, the adapted decision model outperforms the same backbone used as either a frozen probe or a LoRA-trained fixed-head classifier. On one H200, joint inference improves quality and reduces amortized latency by 7-11x relative to sequential per-question calls. However, fixed-head classifiers remain within 1.6 points at lower serving cost when the task set is fixed. These results establish decision models as a flexible, high-quality option while revealing the quality-cost trade-off between schema-conditioned and fixed-head classification. 

---
# ForgetProbe: Selective Continual Unlearning through Subject-Relation Probing 

**Authors**: Eduardo Tenorio, Xintao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08237)  

**Abstract**: Continual unlearning handles forgetting requests as they arrive, but a request may cover only a narrow part of a model's knowledge. A patient may want a model to withhold their medical information while still answering questions about their occupation and other patients' records. In our experiments, existing methods often fail to combine low leakage with preserved knowledge, and those that write requests into shared weights cannot undo one request at a time. We introduce ForgetProbe, a behavioral method built on the observation that a forgetting request specifies a subject (whose information) and a relation (which kind). For each request, ForgetProbe trains a linear probe on the frozen model's hidden states, with one head for its subjects and one for its relations. A question is refused only when both heads fire, so questions sharing only the subject or only the relation are still answered. Probes are frozen once trained and deleted on withdrawal, so requests are added and removed independently. On TOFU and FIUBench with two 3B models and on PopQA with a 70B model, ForgetProbe achieves the highest Score, balancing forgetting and preservation, in all five settings, while its probes add only 0.14 ms of computation per question. 

---
# CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models 

**Authors**: Jiaxin Duan, Shuai Zhao, Dian Jiao, Jiabing Leng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08174)  

**Abstract**: This paper studies visual document understanding (VDU), where a multimodal large language model (MLLM) performs reading comprehension directly on scanned documents without preceding OCR-based parsing. We disclose a conflict in prevalent visual encoders: \textbf{non-native-resolution encoding} compacts the visual context by sacrificing image definition, whereas \textbf{native-resolution encoding} preserves fine details but suffers context overhead. We untie this knot with CoFE, an MLLM augmentation and fine-tuning framework built upon Coarse-plus-Fine differential-resolution Encoding. Inspired by human scanning a thumbnail, thereby locating informative regions, CoFE 1) branches the visual stream with resolution-conditioned LoRA and encodes a page at native and thumbnail resolutions, 2) reduces native-resolution features through cascaded learnable-query resampling and thumbnail-gated masking, and 3) concatenates the reduced features with thumbnail features and re-encodes their positions in a reconstructed 2D coordinate space. By tuning only lightweight modules, CoFE compensates for details omitted by the thumbnail with a few abstract tokens while preserving compact input. We align the augmented visual encoder through OCR supervision scheduled by information volume and then fine-tune the LLM through resolution-differential on-policy self-distillation (RD-OPSD). The compact representation further unlocks reinforcement learning with verifiable rewards for VDU-oriented optimization. Consequently, CoFE compresses the context of Qwen3-VL by approximately $5\times$ and yields a 13\% gain over mPLUG-DocOwl2. At 8B scale, it improves the previous best scores by 0.7\% to 5.5\% across six VDU benchmarks and exceeds vanilla Qwen3-VL by 6.16 and 9.99 points on two long-text benchmarks, without context overflow. 

---
# Deleting a Word's Visual Tokens Does Not Delete the Word: Vision Encoders Copy It into Reader Tokens 

**Authors**: Srinivas Harish  

**Link**: [PDF](https://arxiv.org/pdf/2612.08141)  

**Abstract**: Vision-language models receive an image as a grid of visual tokens, and token pruning, merging and redaction assume that each token carries what its cell shows. We test this assumption by deleting the tokens of printed words, faces and objects at chosen depths in twelve models and comparing each deletion with pixel occlusion. Six encoders from three model families copy a printed word into about a sixth of the image's tokens, which we call its readers. The other models read the word from its own tokens in the decoder. A rule that we froze after calibration selects the readers from one forward pass. Deleting them with the word's tokens removed the word, patching another word's states into them made the model name that word, and blocking attention to the word's patches prevented the copy. The position of the text and the surrounding image decide which tokens become readers, whichever word is written. When a pruner kept 11% of Qwen3-VL-8B's image tokens, a reserve for the readers raised TextVQA accuracy under five pruners and random selection, about as much as one for the text's own tokens. 

---
# Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache 

**Authors**: Minseok Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.08134)  

**Abstract**: Hybrid vision-language models that interleave linear-attention layers with softmax attention read an image into two memories: the key-value (KV) rows of the visual tokens in the attention layers, and a fixed-size recurrent state in the linear-attention layers. Visual-token pruning and multimodal KV-cache compression assume the image lives in the first. We ask where it actually lives. On Qwen3.5-0.8B (a Gated DeltaNet hybrid with early fusion) we alter one memory once, right after the last image token, and let the question and answer read the altered memory. A dataset-level ratio of task accuracy, anchored at a no-image run and an unaltered run, measures how much of the image's contribution each memory retains, with paired bootstrap intervals, on DocVQA, ChartQA, TextVQA and POPE. Removing the visual KV rows leaves at most 7% of the image's gain on the three reading tasks and 53% on POPE; removing the recurrent state leaves 66-97% while the convolution cache still passes on the last visual tokens, and 33-69% once it is cleared too. Both memories are robust to precision after reading: 4-bit KV with a 6-bit state keeps 96-101% of the gain at a 4.6-5.0x smaller simulated cache, and error feedback adds nothing measurable. At equal cost per visual token, 4-bit KV for every token keeps 98-100%, while keeping a quarter of the tokens at 16 bits keeps 31-48% on reading tasks. Clearing all three carriers returns the model to its no-image accuracy. The state also shapes the form of the answer: zeroing it changes the letter case of POPE answers, which flips the sign of a loss-based ratio while accuracy barely changes. A 100-sample check on Qwen3.5-4B agrees: without the visual KV rows at most 6% of the gain is left on reading tasks, and zeroing the state (convolution cache kept) loses none of it. 

---
# Interpreting and Steering Visual Tokens through the Verbal Workspace of Vision-Language Models 

**Authors**: Noah Stäuble, Tommaso Felice Banfi, Stefano Marin  

**Link**: [PDF](https://arxiv.org/pdf/2612.08118)  

**Abstract**: Interpretability tools read and steer language models in their own vocabulary, but the visual tokens of vision-language models (VLMs) have remained opaque to them. We show that a Jacobian lens (J-lens) fitted on text alone decodes the visual tokens of four VLMs. From the early-middle layers on, a patch reads out much like a word, more often than with the logit lens or multimodal neurons. Its J-space, the model's verbal workspace, holds local concepts, present in the patch, or global concepts that describe the whole image, and its readout across layers traces the model's visual reasoning from objects to their appearance and counts. Deleting this J-space takes away much of what the model recognizes in the image and spares object localization. Writing into it makes the model see what is not in the picture, reliably across all visual tokens and locally where the model attends, and swapped concepts carry through later reasoning steps. Every direction comes in closed form from a text-fitted lens, so this steering tool for vision needs no image data or training. 

---
# RailVaani: An Optimized Bilingual ASR Pipeline for Entity-Rich Railway Announcements 

**Authors**: Anand Kumar Rai, Swar Desai, Shshank Mittal, Animesh Mukherjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.08004)  

**Abstract**: Automatic Speech Recognition (ASR) for railway announcements is challenging due to noisy environments and dense, entity-rich content. We introduce RailVaani, a low-latency bilingual (Hindi-English) ASR pipeline for Indian railway public address (PA) announcements, benchmarked on RailKosh -- the first bilingual annotated corpus of real railway PA audio (1,513 clips: 1,000 English, 513 Hindi; 53 stations; gold transcripts and entity labels). We evaluate ASR baselines and their LoRA fine-tuned variants with database-aware (DB-aware) post-processing (PP), using WER and task score (mean of train number accuracy, platform accuracy, and announcement-type macro-F1), as task score is the more passenger-relevant metric for this domain. Our key findings: (i) on English PA, our deployed system (Whisper Small + LoRA + PP) achieves 69.8% task score at a real-time factor (RTF) of 0.75; a larger variant (Qwen3-ASR-0.6B + LoRA + PP) matches Google STT (79.7% vs. 79.3%) at RTF=1.37; (ii) on Hindi PA, our deployed system (collabora/whisper-small-hindi + LoRA + PP) achieves 60.7% task score at RTF=0.83, surpassing Whisper Large v3 (43.5%) with a 6x smaller model; and (iii) a user study (N=63; SUS-style median=90.0) indicates strong perceived usability. Both deployed systems run faster than real-time on CPU, enabling deployment without GPU infrastructure. RailVaani, RailKosh, and the RailKosh annotation toolkit are fully open-source. 

---
# Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories 

**Authors**: Mario Michael Krell, Ellen Ma, Sebastian Zuba, Marcus Yearwood  

**Link**: [PDF](https://arxiv.org/pdf/2612.04967)  

**Abstract**: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (Vendi count over embeddings), coverage (over category pairs within semantic axes), and complexity (lookup type, and number and selection of constrained semantic axes). We find that without constraints from semantic axes, we observe diversity collapse in question-drafting which replicates in both a private cohort and DHRD. On the Stockholm cohort, a Vendi count over sentence embeddings finds 7.6 distinct questions per 40 exported free draws, against 12.2 to 14.8 for constrained questions. Our variety and coverage findings replicate across three LLM families (Claude Opus 5, GPT-5.6, and Gemini 3.5 Flash) and all three cities in DHRD. We release PantryBenchGen for teams to generate benchmarks from their own data, with the DHRD run and its Mem0 and Letta artifacts as a reference. 

---
# Patronizing and Condescending Language Detection in English and Mandarin 

**Authors**: Xinyi Vicky Xiang, Catherine Qingyun Wang, Paula Cortés Lemos  

**Link**: [PDF](https://arxiv.org/pdf/2610.31808)  

**Abstract**: Patronizing and condescending language (PCL) is a form of harmful language that belittles and assumes pity for vulnerable groups, reinforcing negative societal stereotypes. However, unlike overt hate speech, it is often difficult to detect, even for human judges. This paper proposes a system for the automated detection of PCL. Our first approach uses static word embeddings and a convolutional neural network for classification, while our second approach uses pre-trained BERT embeddings fine-tuned for the PCL task. Our second approach was considerably more successful, and achieved an F1 score of 0.528 over the development set. 

---
