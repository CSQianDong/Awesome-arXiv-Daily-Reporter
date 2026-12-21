# Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard 

**Authors**: Andreas Dür, Martín Cortina-Escudero  

**Link**: [PDF](https://arxiv.org/pdf/2612.31293)  

**Abstract**: Researchers often classify large text corpora with small open-weight language models, report an F1 score from a hand-coded validation sample, and then treat the predicted labels as error-free. We instead propose a four-step approach that carries classification error into downstream analyses while accounting for differences in classification difficulty across texts: classify the corpus with an open-weight model; use two frontier models to create a silver standard for a sample; model disagreements between the open-weight model and this standard using covariates available for every text; and propagate the resulting text-specific error probabilities through Monte Carlo simulation. Applied to 35,550 articles of trade agreements, an error model trained on 2,505 silver-coded articles predicts deviations from expert coding about as well as, or better than, one trained on approximately 500 expert-coded articles. The approach yields wider uncertainty intervals for results built from difficult texts and narrower intervals for those built from easy ones. With limited human coding, it allows researchers to go beyond reporting classification accuracy to quantifying uncertainty in their substantive conclusions. 

---
# Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models 

**Authors**: Pragyan Prayas Jena, Ishuvi Misra, Lipika Dewangan, Srikant Panda  

**Link**: [PDF](https://arxiv.org/pdf/2612.31287)  

**Abstract**: Fairness evaluations in text-to-image models measure who appears, but may miss how depictions change when disability is introduced. We present Disability-Conditioned Demographic Drift, a counterfactual audit that compares matched neutral and disability-conditioned generations to measure how model outputs change under controlled generation settings. Across 26 professions, three age groups, and four disability conditions, we evaluate attribute-level transformations along three axes: demographic presentation, affective framing, and social agency. We uncover four failure modes: (1) Explicit Stereotyping: disability conditioning is associated with shifts toward lighter skin, narrower affect, and greater social isolation; (2) Silent Demographic Drift: significant attribute changes occur for individual disability conditions but shift in opposite directions across conditions, partially cancelling in aggregate and becoming less visible to distributional metrics; (3) Algorithmic Erasure: mental health prompts are disproportionately refused; and (4) Mental Health Exceptionalism: across all three models, representational shifts are substantially larger for mental health conditions than for physical or sensory disabilities. These failure modes can remain hidden under corpus-level metrics, demonstrating that aggregate-level stability can coexist with systematic sample-level representational change. 

---
# From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal 

**Authors**: Ashish Thapa  

**Link**: [PDF](https://arxiv.org/pdf/2612.31279)  

**Abstract**: High-resource text-to-speech can learn from characters or bytes because large paired corpora expose the spelling-sound relation many times. For under-resourced languages that share a dominant script, the first requirement is to preserve the contrasts that make words distinct. We present a family of deterministic G2P frontends, along with accompanying TTS models, for six languages of Nepal: five severely under-resourced languages (Limbu, Magar, Bantawa, Gurung, and Dhimal) along with Nepali, the high-resource anchor. These under-resourced languages extend Devanagari with extra signs, nukta vowels, visarga length, glottal letters, lexical vowel contrasts, and other elements. A generic Nepali frontend silently erases these elements, collapsing glottal stop, breathy voice, contrastive vowel length, voiceless sonorants, gemination, and other features. We introduce a contrast-preservation evaluation that needs no full pronunciation dictionary, use it to audit text frontends before synthesis, and then carry those sets to TTS diagnostics. At the G2P level, our frontends preserve marked contrasts where Nepali baselines score 0%: 96.7% for Limbu, 100% for Magar, and 100% for Gurung. Dhimal reaches 96.4% lexicon exact match. For hidden contrasts, Bantawa recovers the high central vowel (barred i) lexically for 36.9% of attested words. To the best of our knowledge, Magar, Bantawa, and Gurung have no released language-specific TTS or G2P system beyond MMS language-identification coverage. Limbu and Dhimal have MMS checkpoints but no explicit frontend. We use the frontends to drive TTS and report contrast-specific diagnostics, including a Limbu vowel-length win over MMS. We release the frontends, tooling, and TTS model checkpoints. 

---
# A Black-box Test for Assessing Concept Learning in LLMs 

**Authors**: Oliver Niggemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.31278)  

**Abstract**: A key to understanding and trusting large language models (LLMs) is whether they have learned reusable concepts. Are concepts expressed consistently across different prompts, or do apparent regularities depend on particular words and formulations? White-box approaches such as probing investigate internal representations. They require internal access, and large-scale analyses can be computationally demanding. This paper presents a new black-box approach based on model answers. It introduces a test algorithm for assessing evidence of consistent concept expression across prompts. Such evidence can contribute to assessing concept learning. While it does not establish how concepts were acquired during training or how they are stored internally, it leverages human trust in learned models. We examined this approach in two large experimental campaigns involving Llama models with 3 and 8 billion parameters: 100 propositions concerning northern Germany and 100 European food concepts. 

---
# LARVAE: Lightweight Aligned Residual Variational Autoencoders 

**Authors**: Levon Papikyan, Elliot Lichtman, Awni Altabaa, John Lafferty  

**Link**: [PDF](https://arxiv.org/pdf/2612.31244)  

**Abstract**: The hidden states of large language models (LLMs) encode rich semantic and stylistic attributes, yet these factors are deeply entangled within a single activation space. We introduce a simple and effective framework for isolating and controlling interpretable attributes of documents such as topic and language by adapting a frozen, pretrained LLM. Our approach builds a variational autoencoder (VAE) using lightweight LoRA adapters attached to a frozen Qwen2.5 backbone, which serves as an encoder and a prefix-conditioned decoder. To disentangle specific attributes, we align the latents to external reference distributions. However, instead of using the full adapted hidden state $h_{\text{LoRA}}$, we align the residual $\Delta h = h_{\text{LoRA}} - h_{\text{base}}$ of the adapted model relative to the frozen base model. As a case study, we show how the proposed LARVAE architecture separates topical information from language information when trained on English documents, enabling zero-shot cross-lingual topic transfer when presented with four unseen languages. The aligned latent also drives the English-only decoder to write on-topic text in four languages it was never trained on, prompted only by a short cue in the target language. 

---
# From Vague to Precise: Natural Language Policy Disambiguation via Schema-Grounded Exploration 

**Authors**: Wanyu Du, Sandesh Swamy, Min Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.31243)  

**Abstract**: Natural language (NL) policy authoring systems translate NL policies into domain-specific languages (DSLs) for automated enforcement, providing an important safety layer for AI agents. However, NL policy statements are often ambiguous: in ''Deny large refunds'' the action to take is clear, but what counts as 'large' is left open. It admits multiple valid interpretations, such as ''amount > $10,000'' or ''amount > max_daily_amount'', each yielding a different enforcement outcome. Most systems either commit to a single translation and risk misalignment with user intent, or reject the input without actionable feedback. We present a two-stage disambiguation system that detects ambiguous policies and generates schema-grounded candidates to guide users toward their intended interpretation. For evaluation, we introduce an ambiguity taxonomy and a schema-grounded data generation framework that synthesizes a benchmark of 2K policies. We compare our system against two baselines that mirror how current systems behave: best-guess translation and direct rejection. Empirical experiments show that best-guess translation silently mistranslates 44.3% of ambiguous statements, while direct rejection is safe but declines nearly all of them. Our system holds mistranslation to 12.1% and recovers the intended interpretation for 84.3% of ambiguous statements, giving the highest net task utility (0.74, versus 0.53 for best-guess translation and 0.56 for direct rejection). 

---
# jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities 

**Authors**: Florian Hönicke, Saba Sturua, Quentin Herreros, Michael Günther, Andreas Koukounas, Georgios Mastrapas, Mohammad Kalim Akram, Maximilian Werk, Han Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31221)  

**Abstract**: We introduce jina-embeddings-v5.1-omni-nano (0.95B parameters) and jina-embeddings-v5.1-omni-small (1.56B), two omni-modal embedding models for text, image, documents, video and audio. We evaluate both models on five benchmarks spanning text, image, audio, video and mixed modalities (MTEB Multilingual v2, MIEB, MAEB, MVEB and MMEB-V3). We extend jina-embeddings-v5-omni through staged continued training while mitigating forgetting of existing capabilities. Whereas v5-omni trains only modality projectors, we further train the projectors, introduce LoRA adapters into the vision and audio encoders, and adapt the text task LoRAs. Document-selective self-distillation preserves visual document retrieval, and supervised and label-anchored contrastive losses improve classification. We also expand the scale and diversity of the multimodal training data. Relative to v5-omni, the five-benchmark mean increases by 5.3 points on jina-embeddings-v5.1-omni-nano and 3.3 points on jina-embeddings-v5.1-omni-small, led by video (+12.0 and +8.4), while multilingual text and visual document retrieval performance are maintained. Merging the task adapters retains the exact model architecture of v5-omni, and the embeddings support Matryoshka truncation and low-bit quantization. 

---
# Villanova-2B: European Open Multilingual and Multimodal Language Models 

**Authors**: Stefano Simonazzi, Kamyar Zeinalipour, Matteo Gabburo, Daniela Baiamonte, Elena Fano, Andrea Zugarini  

**Link**: [PDF](https://arxiv.org/pdf/2612.31152)  

**Abstract**: The rapid progress of large language models has been concentrated in English-centric, often closed systems, leaving many European languages underserved and limiting the transparency, sovereignty, and reproducibility that open development affords. To help close this gap, we present Villanova-2B, a family of open language models focusing on five European languages (English, German, French, Italian, and Spanish), spanning text and vision-language understanding. We describe the full development pipeline: the pre-training of a 2.4-billion-parameter base model on 4.4 trillion tokens across three sequential phases; an instruct model obtained via Supervised Fine-Tuning on a curated multilingual mixture of 1.7M instruction-response pairs; and a Vision-Language model trained with a two-stage LLaVA-style recipe spanning general and document VQA, diagram understanding, captioning, and multilingual visual instruction following. A central concern across every stage is licensing compliance: we audit and, where necessary, regenerate training data to exclude content produced by proprietary models whose terms prohibit their use for pre-training, relying only on permissively licensed open-weight models, so that all released checkpoints are suitable for both research and commercial use. Villanova-2B-Base-2603 achieves the highest multilingual benchmark average among open models of comparable size, Villanova-2B-2603 leads all fully open models, and Villanova-2B-VL-2603 constitutes the first European licensing-audited vision-language model at this size. We report the architectural choices, training strategies, and benchmark evaluations for each stage, and release all resulting checkpoints to support transparent reuse and adaptation by the community. 

---
# PolyClone: Probe-Anchored Multi-Domain Model Extraction 

**Authors**: Jeonghyun Lee, Seungjin Ryu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31139)  

**Abstract**: The value of a large language model (LLM) lies in its breadth: one model translates, summarizes, writes code, and answers expert questions. Research on model extraction, however, still targets one domain at a time. This lags behind practice and understates the threat: an adversary wants an LLM's combined ability across many domains, not its performance on a single task. We present PolyClone, to our knowledge the first LLM extraction method that covers several domains under a single query budget. PolyClone works under a realistic threat model: the adversary holds only a few in-domain inputs per domain, the probes, and draws all other queries from a public out-of-domain pool. It is a framework that comprises a query selection rule and a training method, designed for multi-domain extraction. Its selection rule lets all domains choose one common set of pool queries that resemble their probes, so that a query that several domains need is bought once and no domain is neglected. Its training replays the few probes and keeps the student from overfitting to their labels. With 14 domains and three students, PolyClone raises agreement with the teacher, GPT-4o-mini, from 0.544 to 0.654. This gain is 1.8$\times$ that of plain fine-tuning under the same budget and more than 4$\times$ that of the best prior extraction method. 

---
# Pólya Grammars 

**Authors**: Léon Bottou, Yann Viegas  

**Link**: [PDF](https://arxiv.org/pdf/2612.31121)  

**Abstract**: A Pólya grammar is a stochastic process that generates strings in the language of a given context-free grammar (CFG) and can predict the output of any consistent probabilistic context-free grammar (PCFG). This construction is motivated by a desire to understand under which circumstances a learning system can recover compositional structures without supervision.
This paper defines Pólya grammars and proves that they halt with probability one, that is, the probabilities of their finite outputs sum to one. The proof is technically complex because the self-reinforcing dynamics of the process can drive it into the critical regime or arbitrarily close to the singular regime. Further uses of Pólya grammars will be discussed at length in a forthcoming paper. 

---
# Content or Position? How Task Sharing Changes State Tracking Inside Language Models 

**Authors**: Xin Zhang, Ruoyu Xu, Hanyao Zeng, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.31118)  

**Abstract**: Training often groups questions sharing a fact, and the model answers them all correctly. However, is the model looking for the fact, or where it usually appears? If the latter, the model still answers ordinary test questions correctly but fails once the fact is moved. We fix a target question asking who holds an object and vary the ratio of auxiliary questions about this object to those about another. We keep the meaning of possession constant and measure how replacing its representation at each layer changes the target answer. We prove that identical predictions, losses, and training gradients can accompany opposite changes in these effects, and derive their response to the training schedule. Experiments train seven pretrained language models from four families in this way on two state-tracking tasks. All trained models answer the target question correctly, yet the positions and layers where they read the fact change in model-specific directions. If the training data always place the fact in one position and all auxiliary questions ask about it, most models rely on that position. They err more often when the fact is written elsewhere. Our framework links task selection during training to a testable change in internal computation. 

---
# GO-KGC: A Family of Compact Open LLMs for Knowledge Graph Extraction from Text 

**Authors**: Fina Polat, Ilaria Tiddi, Paul Groth  

**Link**: [PDF](https://arxiv.org/pdf/2612.31092)  

**Abstract**: Extracting knowledge from text is central to building and maintaining knowledge graphs. This requires a number of steps ranging from relation extraction to entity linking. However, extraction is challenging in practice because: (1) existing methods can be difficult to use, and usually cover only part of the task, leaving out, for example entity typing or entity linking; (2) many models are tied to a fixed schema; and (3) using frontier LLMs, while flexible, has issues in terms of costs and privacy. To address these challenges, we present GO-KGC, a family of compact open knowledge extraction models and a corresponding pipeline for their usage. GO-KGC can run locally, requiring only 8 GB of memory for the smallest model variant. Importantly, GO-KGC performs the entire knowledge extraction task including entity linking. Additionally, GO-KGC can be used with any input ontology allowing it to be used in different domains. We release the fine-tuned models (8B, 14B, 32B parameters) both full-precision and quantized, the corresponding pipeline, and the GO-KGC dataset. The dataset is an enriched version of the OSKGC dataset containing 10,171 texts with 19,763 triples that are anchored to text along with curated entity links to DBpedia, Wikipedia, and Wikidata. The models reach state-of-the-art performance. For example, on multi-sentence documents, the 4-bit 8B model achieves 87.5 F1 on triple extraction beating the best performing frontier model, Gemini 4 Neon, by 4.9 points. 

---
# Language Model Adaptation for the French Defense Domain 

**Authors**: Ismaël Rousseau, Claire Perroux, Pierre Adam, Thomas Girault, Lionel Delphin-Poulat, Morgan Veyret, Gwénolé Lecorvé, Géraldine Damnati  

**Link**: [PDF](https://arxiv.org/pdf/2612.31031)  

**Abstract**: Adapting language models to domains is essential for real-world applications while preserving general language capabilities. In this work, initiated in the context of the EvalLLM2025 challenge organized by AMIAD, we address the double challenge of domain and language adaptation by adapting large language models for the French defense sector. We frame this setting as a practical trade-off between domain knowledge acquisition, preservation of instruction-following abilities, and adaptation cost. Our approach combines high-quality adaptation data, a multi-faceted evaluation protocol, and a straightforward pipeline mixing continued pre-training with instruction fine-tuning. Experiments show that instruction fine-tuning alone is a strong baseline, while continued pre-training can improve factual domain knowledge but may degrade generation quality and instruction following unless followed by sufficiently diverse instruction tuning. Contrastive experiments further suggest that stronger general-purpose base models are not necessarily easier to adapt. The models and releasable controlled datasets are available at this https URL. 

---
# Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents 

**Authors**: Matthias Gille Levenson, Olivier Brisville-Fertin, Thibault Clérice  

**Link**: [PDF](https://arxiv.org/pdf/2612.30986)  

**Abstract**: Aljamiado, Spanish written in Arabic script by the Muslim minorities of late medieval and early modern Iberia, remains difficult for non-specialists to access. Because the Arabic abjad leaves vowels and word boundaries underspecified, rule-based transliteration into Latin script is inherently ambiguous. Due to the lack of a sufficient amount of parallel data, we build synthetic training pairs from early modern Spanish texts, converted into abjad with an expert rule table and a noise model, and evaluate on 823 manually transliterated lines from 16 manuscripts, which we release. We compare a rule-based system, prompted large language models, LoRA-adapted mT5 and ByT5, and a byte-level recurrent model trained from scratch (25.8M parameters). Plain synthetic data does not beat the rule-based system on character error rate (CER, 9.1\%), but it cuts the word error rate of byte-level models by about 30 points. Writing Aljamiado-specific features into the synthetic data brings byte-level models to 6.0--6.5\% CER, and feeding them the rule-based output as a second input lowers it to 4.8\%, below Claude Opus~5.5 (6.2\%). 

---
# CoTWatch: Activation Oracles as Chain-of-Thought Monitors 

**Authors**: Danial Namazifard, Peter Schneider-Kamp, Lukas Galke Poech  

**Link**: [PDF](https://arxiv.org/pdf/2612.30946)  

**Abstract**: Activation oracles (AOs) are models trained to answer natural-language questions about a model's activations. Here, we investigate to what extent activation oracles are suitable as chain-of-thought (CoT) monitors to flag potentially dangerous reasoning traces. Crucially, we study AOs' efficacy on CoT-related tasks, whether AOs are able to extract more information than surfaced in the reasoning trace, and to what extent trained monitors are robust against distribution shift. To facilitate our experiments, we introduce CoTWatch, a benchmark of seven mid-reasoning monitoring tasks labeled by the monitored model's own behavior, with a multilingual split in Chinese, German, Persian, and Swahili. Our results show that existing AOs encode more information than their supplied answers -- which we call the readout gap. To close this gap, we train MonitorAO as a multi-task CoT monitor. MonitorAO turns out to be the strongest and best-calibrated AO on CoTWatch, matches the average performance of task-specific linear probes, and outperforms a trained transcript monitor (TTM) that reads the surfaced reasoning trace at matched positions, though not one reading the full trace. On existing testbeds for AOs, MonitorAO scores similarly to or better than existing AOs. These results suggest that activation oracles are well-suited for CoT monitoring, which we deem particularly important as frontier models reason increasingly in latent space. 

---
# Language Differences in Large Language Model Responses to Personality Assessment using Situational Judgment Tests: Evidence for partial cross-language consistency of ChatGPT using a Situational Judgement Test (SJT) to measure personality 

**Authors**: Maximilian Paul, Patrick Mussel  

**Link**: [PDF](https://arxiv.org/pdf/2612.30924)  

**Abstract**: Research on the output of large language models (LLMs) when prompted with personality measures developed for the assessment of human personality has pinpointed the problem of demanding introspection from a model designed to make predictions from context. In order to systematically study typical LLM behavior along a psychologically meaningful concept in a contextualized setting, we assess the output of a legacy model (GPT-3.5 Turbo) when repeatedly prompted over 100 calls with a Situational Judgement Test (SJT) developed for the measurement of Big-Five personality facets in humans in two language conditions (German vs. English). While no uniform mimicry of human derived SJT scores is observed, repeated calls appear temporally reliable. A Bayesian item-level model shows little evidence for a language effect on SJT-responses for three out of the Big-Five personality facets included. Additionally, descriptive facet ordering (O > C > A > E > N) repeats across language condition and posterior contrasts reveal that language gaps across identical facets appear smaller than average within language gaps across all facets. These results point toward some behavioral regularity of GPT-3.5 Turbo responses across language conditions in the context of human personality facets and tackle the methodological challenges of applying human-derived behavioral descriptors to the non-human substrate. 

---
# Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues 

**Authors**: Tobias Schneider, Corinna Schmalohr, Lorenz Sparrenberg, Jan Henrik Terheyden, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.30914)  

**Abstract**: Patient-reported outcome measures (PROMs) capture the patient's perspective on their health, but their repetitive, static questionnaire format burdens patients and limits compliance. We investigate LLM-PROMs, where an LLM conducts a free-form, personalized interview in place of fixed questionnaire items, and study whether standardized PROM scores can be reconstructed from the resulting dialogue. Focusing on the NEI VFQ-25 vision-related quality-of-life questionnaire, we collect a novel dataset of 522 chatbot interviews paired with the reference questionnaire, and train regression models on frozen text-embedding representations of the dialogue to predict the composite score. We systematically compare 15 embedding models, five task instruction configurations, two regression architectures, and varying training set sizes. The strongest embedding model reaches a Pearson correlation of 0.79 at a mean absolute error of 5.98 on the 0-100 scale, with well-scaled, unbiased predictions and near-optimal performance from as few as 100 training samples. Our component-wise analysis shows that the choice of embedding model matters most, that task instructions can substantially optimize the embedding space, and that simple mean pooling suffices for the regression model. These results provide first evidence that LLM-PROMs are feasible and offer practical guidance for extending the approach to other questionnaires and domains. 

---
# Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts 

**Authors**: Felix Jozsa, Julia Ive, Chloe Macpherson, Sophie Reale, Paulina Schenk, Costafreda Gonzalez S, Liz Steed  

**Link**: [PDF](https://arxiv.org/pdf/2612.30902)  

**Abstract**: Background: Assessing whether behaviour change interventions are delivered as intended is essential to interpreting trials. Large language models (LLMs) could make fidelity assessment scalable, but their reliability is untested.
Objective: To develop and evaluate a proof-of-concept pipeline using locally hosted LLMs to score delivery of behaviour change techniques (BCTs) and communication styles, in line with the Behaviour Change Intervention Ontology, and to explore stakeholder views. Methods: We analysed 10 transcribed sessions (5 for development, 5 held out for testing) between men with prostate cancer and exercise professionals from the STAMINA trial. Four BCTs were scored for quality of delivery, with linked communication styles. Two open-weight LLMs (DeepSeek-R1-Distill-Llama-8B, Qwen2-7B-Instruct) ran within a Trusted Research Environment. Scores from several temperatures were combined by majority vote. Positive scores required an automatically checked verbatim quotation. Scores were compared with two trained human raters. Discussion groups explored stakeholder views.
Results: On held-out transcripts, agreement with human raters for BCT delivery was 74% (DeepSeek) and 90% (Qwen), versus 75% between raters; for communication styles, 89% and 98%, versus 93%. First-attempt quotations were verbatim in 96.0% (870/906) of cases; all others were corrected on re-prompting, so every positive score rested on verified evidence. Stakeholders were cautiously optimistic but stressed data governance, AI's limits with subtle communication, and human oversight.
Conclusions: Locally hosted LLMs can score BCT delivery and communication style at a level comparable to agreement between trained human raters, with every score traceable to the transcript. Larger, more diverse samples, more BCTs and other behaviours are needed before deployment. 

---
# Remembering What Still Holds: Deploying Versioned Memory for Advertiser Support 

**Authors**: Ming Xu, Yiding Sun, Linfang Shang, Lingxiang Hu, Ning Zheng, Wei Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30884)  

**Abstract**: Advertisers sometimes refer to a campaign by an account they no longer use. Our support assistant needs the old account ID to find the campaign, but recommending that account would be a mistake. We deployed a long-term memory system that distinguishes additions from replacements at write time. It keeps superseded records searchable and links them to their successors, so a query mentioning an old ID can retrieve the current account and dated excerpts from the conversation. In a two-week A/B test, a service expert reviewed replies for 200 returning accounts per arm. The share of reviewed replies that treated outdated information as current fell from 11.4% to 2.3%, while the share rated satisfactory rose from 64.2% to 72.8%. The new system processed updates in the background. Memory reads took 38 ms at the median and 92 ms at the 95th percentile. 

---
# Drifting and Merging: The Dynamics of LLM Degeneration 

**Authors**: Xin Du, Shan Yin, Bin He  

**Link**: [PDF](https://arxiv.org/pdf/2612.30866)  

**Abstract**: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predict collapse time. Across 16 models, five corpora, and five attention temperatures, a regression using these two timescales explains 93.8% of the variance in mean log collapse time on the fitting data. Guided by this analysis, we propose a simple fine-tuning objective that increases $\tau_{\mathrm{merge}}$. This increases Llama-3.1-8B's geometric-mean collapse time to $5.52\times$ its original value with zero additional data. 

---
# Anchoring Meaning, Controlling Linguistic Realization: Healthy-Control Mixing for Wernicke-Associated Transcript Generation 

**Authors**: Yuming Zhuang, Jingyu Zhang, Lingxi Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30779)  

**Abstract**: Controlled pairs of healthy and aphasic responses to the same question are useful for testing clinical NLP tools and building teaching examples in speech-language pathology (SLP), without recording new patients for every scenario. However, making a language model merely sound aphasic is not real control. A model can fake disfluency simply by dropping key facts or drifting off topic. To evaluate both meaning and style separately, we formulate paired conditional control: given one interviewer question, the model generates both a healthy-control (H) response and a Wernicke-labeled (W) response. Under strictly matched LoRA training budgets, we find a counterintuitive result: replacing 20% of W training data with H data (W:H=4:1, the strongest of our three tested ratios) outperforms 100% W-only training on W generation itself. On held-out speakers, Mix 4:1 raises W BERTScore F1 by +.044, paired content preservation by +.038, and condition separation by +.107. It also beats a matched-budget W/W control and replicates across LLaMA 3 8B, Qwen3.5-9B, and Ministral-8B. Blinded SLPs likewise rate Mix 4:1 outputs higher in semantic accuracy, closer to authentic W speech patterns, and lower in potential harm. These findings support semantic anchoring as a working hypothesis, where H and W denote text-only corpus streams rather than personal diagnoses. 

---
# AnnotateLLM: A Web Application Tool for LLM-based Text Annotation 

**Authors**: Maxim Filimonov, Yuefeng Shi, Jose Camacho-Collados  

**Link**: [PDF](https://arxiv.org/pdf/2612.30774)  

**Abstract**: We present AnnotateLLM, an interactive web application developed to support domain experts in various fields to use LLMs for text annotation purposes. The system combines a user-friendly interface with many LLM-specific settings that users can adjust to optimise their particular tasks based on accuracy, cost, and time necessary to perform annotations. Crucially, the tool enables users to understand the implications of different LLM choices and variations in their annotations. In this paper, we describe the system architecture, design, and demonstrate its effectiveness on real-world examples through annotating different datasets, while showing how AnnotateLLM can accelerate the annotation process and lower the barrier for non-experts to conduct their research. 

---
# When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization 

**Authors**: Fadhlan Nazhif Azizy, Ahmad Rizki, Ayu Purwarianti, Muhammad Fadhil Amri, Ganjar Widiatmansyah, Evan Purnama  

**Link**: [PDF](https://arxiv.org/pdf/2612.30771)  

**Abstract**: Contrastive distillation from large language model teachers has emerged as an effective method for training small language models on dialogue summarization tasks. However, prior work has primarily evaluated this approach on encoder-decoder student models with fixed training resources, leaving its dependencies on training strategy and student architecture largely unexamined. We conduct an empirical investigation of LLM as teacher contrastive distillation along these two axes. First, we evaluate margin based contrastive learning across four resource configurations on BART-Base, applying pairwise Wilcoxon signed rank tests to assess statistical robustness. Second, we extend the comparison to a decoder only student (Qwen2.5-0.5B) under the canonical configuration. Our analysis reveals that the benefit of contrastive learning over standard finetuning is resource dependent: it emerges robustly only under sufficient data and training duration, where contrastive learning trades lexical overlap for semantic quality gains. The architectural extension reveals that the decoder only student exhibits differential sensitivity to contrastive objectives, margin variants achieve competitive performance on coherence, BERTScore, and consistency but do not yield the same broad improvements observed in the encoder-decoder model. 

---
# SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment 

**Authors**: Gonzalo Mancera, Daniel DeAlcala, Julian Fierrez, Ruben Tolosana, Francisco Jurado, Alvaro Ortigosa, Aythami Morales  

**Link**: [PDF](https://arxiv.org/pdf/2612.30756)  

**Abstract**: The advancement of Natural Language Processing (NLP), driven by Large Language Models (LLMs), has enabled real-world applications but raises ethical and legal concerns regarding personal data pro- tection, exposure of sensitive information, and transparency in data handling. Addressing these issues is essential for developing trustwor- thy AI systems. In this work, we investigate Named Entity Recognition (NER) for privacy-preserving training of LLMs. We propose a framework that uses NER to anonymize sensitive information, including personal identities, locations, and organizations, applicable to tasks such as recruitment, text classification, sentiment analysis, and text generation. Our evaluation on two LLMs, eight anonymization tech- niques, and seven datasets shows that privacy-preserving methods protect user data while maintaining competitive per- formance. These results highlight NER-based anonymization as a scalable solution for privacy-aware NLP pipelines. As a case study, we integrate the method into a bias-aware CV analysis tool for fair recruitment. The system leverages Privacy and Bias- aware LLMs (PBa-LLM) to detect and mitigate bias while ensuring anonymization of personal data. Overall, our findings contribute to trustworthy, fair, and privacy-aware AI systems in sensitive domains. 

---
# BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection 

**Authors**: Supriya Chanda, Nilendu Adhikary, Sukomal Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.30747)  

**Abstract**: The increasing spread of harmful memes on social media has made automatic misogyny detection an important challenge due to implicit semantics, sarcasm, and visual-textual interactions. In this paper, team BiasBreakers presents a lightweight multimodal framework for misogynistic meme classification in the CC-MMD shared task this https URL, Subtask A. The proposed framework integrates transformer-based textual features, visual embeddings, and graph-based linguistic modeling to capture contextual relationships in memes. Graph Attention Networks (GAT) and attention-based multimodal fusion enable robust and computationally efficient misogynistic meme classification. The implementation details and source code of our work is publicly available at this https URL 

---
# SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering 

**Authors**: Ashraf Abdul-Muumin, Yuxin Zi, Mohammed Yusuf Mujawar, Noorbakhsh Amiri Golilarz, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.30746)  

**Abstract**: Simulator-grounded question answering is not new: physical-reasoning benchmarks already pair simulated videos and driving scenes with generated questions. What remains scarce is a reusable language layer that describes dynamical rollouts at trajectory and timestamp level while preserving explicit links to simulator evidence. We introduce SimPhysQA, a resource and annotation pipeline that adds this layer to physics-simulator trajectories from four domains: robotic arm, driving, object pushing/stacking, and tethered loads. An LLM writes trajectory summaries and per-timestamp descriptions from a projection that contains only permitted public evidence. Each sentence carries JSON-pointer bindings to source fields, deterministic code adds event and controller descriptions, and validators check bindings, numerical fidelity, units, frames, timestamps, and specified unsupported-assertion patterns. In a focused audit, three reviewers independently judged 100%, 83%, and 87% of 140 annotation packets acceptable. On these records, SimPhysQA builds five question families, each with its own public/private evidence contract: direct observation, prediction, counterfactual intervention backed by matched re-simulation, explanation of a supplied comparison, and clarification of under-specified queries. We evaluate nine local, tool-free LLM configurations of five models, plus two matched language ablations, on a balanced 200-item core. End-to-end success reaches 92.5% on direct readout but at most 12.5% on prediction and 35.0% on counterfactuals. These failures split into abstentions, output-contract violations, and incorrect values. Removing only the generated language lowers Qwen3-8B's direct-readout success by 20.0 points. We document every executed prompt, schema, and setting so that the annotation and the evaluation can be reproduced. 

---
# A Tiny Head Is All You Need: Quality Estimation Head for Frozen LLMs 

**Authors**: Tu Anh Dinh, Liling Tan, Christian Federmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.30741)  

**Abstract**: Quality Estimation (QE) aims to provide an estimated quality score alongside a model's output. Prior work has shown that self-evaluating, model-intrinsic QE methods can be more robust in out-of-domain settings than a general external evaluator. In this work, we propose TokenGauge, a model-intrinsic QE head trained on top of a frozen language model. TokenGauge operates at the token level: it takes the model's last hidden state together with the unembedding vector of a candidate token, and predicts whether that token is the correct next output token, yielding a per-token quality score. The head is trained on the same next-token prediction data that the base model was trained on, which makes its scores reflect the actual knowledge of the underlying language model. We find that TokenGauge correlates well with translation quality in-domain, and is more robust than supervised QE out-of-domain, while generally outperforming the model's own softmax probability. It also flags hallucinations in translations better than both the supervised CometKiwi and XCOMET-XXL-QE. 

---
# Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning 

**Authors**: Hong kyu Lee, Ruixuan Liu, Li Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.30720)  

**Abstract**: Machine unlearning aims to eliminate the influence of designated training data from a model to preserve user privacy or remove unsafe content. For multi-modal large language models (MLLMs), this requires removing cross-modal and uni-modal knowledge; however, most existing MLLM unlearning frameworks only address the cross-modal case. Furthermore, these methods rely on external resources such as retain sets, auxiliary models, or human annotations to guide the unlearning process, significantly limiting their practical applicability. To address these shortcomings, we propose Linear Token Unlearning (LTU), a fast, resource-free token-level optimization framework capable of removing both cross-modal and uni-modal knowledge. LTU employs a first-order linear approximation to identify the tokens causally linked to the memorization of a given sequence in an efficient single-backward pass while avoiding the perturbation bias of prior brute-force scoring; it performs targeted token-level optimization on these tokens to remove the cross-modal and uni-modal knowledge. Experimental results demonstrate that LTU achieves up to a 7$\times$ improvement in forget quality over existing MLLM unlearning baselines while maintaining comparable model utility. To the best of our knowledge, LTU is the first MLLM unlearning framework that removes both cross-modal and uni-modal knowledge without reliance on any auxiliary resources. 

---
# Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances 

**Authors**: Adrian Ryser, Tim Schlippe  

**Link**: [PDF](https://arxiv.org/pdf/2612.30717)  

**Abstract**: Large language models (LLMs) are increasingly used in reflective and mental-health-adjacent applications, including systems that externalize internal voices or simulate psychologically meaningful inner parts [1]-[4]. However, it remains unclear to what extent current LLMs can produce utterances that humans perceive as faithful to psychologically grounded inner-part constructs. To address this gap, we investigated LLM-generated utterances intended to represent three IFS part categories---Manager, Firefighter, and Exile---and the Self [5], [6]. We derived role descriptions for these constructs from prior IFS literature and prompted four LLMs (GPT-5.2, Claude Sonnet 4.5, Gemini 3 Pro Preview, and DeepSeek V3.2) to generate short first-person utterances for two everyday affective scenarios. We then conducted a user study in which 85 participants selected which LLM-generated utterance they perceived as best fitting the target inner part, with an additional "none fits" option. Our evaluation focused on perceived role fidelity rather than therapeutic effectiveness. Across the evaluated utterance set, GPT-generated utterances received the highest overall selection rate, whereas Claude-generated utterances were selected most often for the Self. The Exile showed the highest none-fit rate, suggesting that some inner-part utterances may be harder to generate convincingly or harder for participants to recognize than others. We discuss implications for affective computing, psychologically grounded LLM evaluation, and the ethical boundaries of using LLMs for self-reflection support. 

---
# Community Alignment for AI Community Note Writing 

**Authors**: Haiwen Li, Soham De, Xiaoyang Cao, Jay Baxter, Brad Miller, Martin Saveski, Michiel A. Bakker  

**Link**: [PDF](https://arxiv.org/pdf/2612.30715)  

**Abstract**: Large language models (LLMs) can generate contextual notes to address potentially misleading online content, but determining when and what additional context would be helpful remains challenging. This is a key challenge in crowdsourced fact-checking communities such as X Community Notes, where contributors with diverse viewpoints typically disagree. Inspired by Reinforcement Learning from Human Feedback, we develop the community-aligned writer (CA writer). This writer learns from historical community evaluations to predict individual evaluations and aggregates these predictions to guide note writing and submission toward helpfulness across perspectives. In a 45-day study conducted via Community Notes' AI Note Writer API, the CA writer increased the production of "Currently Rated Helpful" (CRH) notes, notes that are rated helpful across perspectives and are therefore displayed publicly alongside the post on X, by 29.7% relative to a strong prompted-LLM baseline using the same underlying model (6.73% versus 5.19% of assigned posts). The results suggest that the CA writer better identified when to contribute. On posts where the writers disagreed about whether to propose notes, 11.4% of CA-only submissions reached CRH, compared with approximately 2% of baseline-only submissions. Such selectivity matters because an effective writer adds notes to posts that need context without overloading raters with notes on posts that do not. These findings demonstrate how historical community feedback can guide AI contributors to identify and draft notes that many people on X will find helpful, including people with different points of view. 

---
# Evaluation of LLMs from a Preparation for Teacher Recruitment 

**Authors**: Yukihiro Katada, Yasuo Narukawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.30714)  

**Abstract**: The Curriculum Guidelines established by Japan's Ministry of Education, Culture, Sports, Science and Technology serve as the standard for educational curricula in Japanese schools and are legally binding. In teacher training programs at Japanese universities, it is essential for students to accurately master the terminology used in the Curriculum Guidelines. In this study, we had a large language model (LLM) answer fill-in-the-blank questions extracted from the Curriculum Guidelines and evaluated its performance regarding accuracy. The experimental results confirmed instances of hallucinations, such as the LLM generating answers using terminology that did not align with the Curriculum Guidelines or skipping certain questions. In particular, for questions the model could not answer correctly, we conducted a follow-up experiment in which we provided the Curriculum Guidelines as an attachment to the LLM before it generated its response. As a result, while accuracy improved, no model was able to answer all questions completely correctly. One possible reason for this is that generative AI is primarily trained on English, infers based on an internal representation similar to English, and then outputs the result in the target language, such as Japanese. Therefore, the mathematics section of the Curriculum Guidelines for which no English version has been published may be more challenging for the model than the General Provisions section. Since the text is being translated from English to Japanese, the model may be generating expressions that resemble the terminology used in the Curriculum Guidelines but are not exact equivalents 

---
# Baton: Cross-Model Cache Reuse for Hybrid Language Models 

**Authors**: Wenqi Zeng, YuAng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30710)  

**Abstract**: Reusing a prefix across hybrid language models requires transferring recurrent memory alongside attention keys and values. We introduce Baton, a translator for complete hybrid caches across models with different depths and recurrent-state geometries. Baton initializes a bilinear state map from token-level correspondences and refines it with anchored alternating least squares, alongside ridge maps for attention and convolution caches. All maps are fitted on unlabeled text with frozen language models and no gradient descent. Across four directions among Qwen3.5-4B, 9B and 27B, Baton retains 70--96% of the native prefix benefit in next-token loss and recovers 73--89% of the F1 gained by reading a document. In H200 latency benchmarks with resident source caches and maps, handoff takes 9--29% of target prefill time at 128K tokens. Code is available at this https URL. 

---
# Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models 

**Authors**: Sieun Choi, Byeongmin Kang, Minho Sohn, Jihie Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.30709)  

**Abstract**: Large audio-language models (LALMs) increasingly operate in multi-turn settings, yet speaker judgments are typically evaluated as independent decisions. We investigate whether a later gender judgment of the same speaker systematically differs under opposing earlier conversational commitments despite unchanged acoustic evidence. We introduce a paired evaluation protocol that varies responses to speaker-trait queries and uses a speaker-irrelevant control condition to distinguish trait-specific lexical structure from generic response-history effects. Subsequent gender judgments differ systematically across prior trait-commitment conditions in four LALMs from three model families. After subtracting the matched response-history control, the remaining shifts are strongly structured by trait semantics. On an expanded 51-word evaluation with Qwen2.5-Omni, these shifts closely track human gender-association ratings (r = 0.90), and the contrast between male- and female-associated words remains after matching for valence, arousal, concreteness, and familiarity. Much of the word-level structure also remains when speech is replaced by transcripts, while layer-wise analysis shows that the corresponding representational separation becomes reliably detectable in later decoder layers. These results suggest that conversational commitments can act as lexical priors on subsequent gender judgments rather than merely altering the interpretation of acoustic evidence. More broadly, they highlight the need to evaluate multi-turn voice systems under conversational history and to control for generic response-history effects. 

---
# EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation 

**Authors**: Yuan Ren, Gang Zhou, Nan Yang, Feifei Li, Mingxue Liao, Pin Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.30707)  

**Abstract**: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct evidence for retrieval and generation, while evolution logs model the relationships between them as they evolve. It organizes query-specific views of original evidence together with logged evolution information, incorporating knowledge evolution into both retrieval and generation. Experiments on multiple dynamic RAG benchmarks show that EvoLog improves answer quality under outdated-evidence interference and source deletion and restoration, with an F1 gain of 22.43 points over Matched Vanilla on HoH. In addition, EvoLog supports efficient incremental updates by avoiding full index rebuilding. 

---
# When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation 

**Authors**: Gautami Sanjay Naik, Krishna Bhatia, Aswath Babu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30698)  

**Abstract**: Quantum natural language processing (QNLP) in the DisCoCat tradition uses grammatical reductions to compose word representations. Whether that structure improves prediction, rather than merely defining a circuit, remains an empirical question. We examine Hindi sentiment using 700 manually typed sentences across seven constructions, of which 696 pass grammatical verification. A fixed-width hybrid classifier couples a frozen lexical model to a grammar-conditioned quantum residual. Across five seeds, two qubit widths and eight evaluation settings, none of 96 matched comparisons detects a grammar benefit. Thirty negation pairs likewise show no improvement. The lexical classifier alone lies within 0.01 macro-F1 of the hybrids, while the circuit encodes only 16--26 distinct interaction patterns. We prove a prediction-stability bound for the residual design: only 13.4\% of evaluated inputs lie within the band in which the circuit can change the base decision. Direct DisCoCat classifiers also perform poorly on the main corpus, where held-out vocabulary coverage is limited. In closed-vocabulary diagnostics, grammar-aware quantum models distinguish grammatical roles: for sentiment conditioned on whether a woman was harmed, accuracy reaches 99.1\%, compared with 91.4\% for sequential and 90.8\% for bag-of-words quantum models. A classical word-pair classifier reaches 100\%, so these results do not establish quantum-specific improvement. Hardware comparisons on three IBM processors show inconsistent directions of grammar effects. These findings distinguish conditions under which grammatical information matters from evidence that a quantum implementation is necessary. 

---
# Context or Mini-Labels? The Utility and Limits of Unlabeled Text in LLM Classification 

**Authors**: Yong Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.30587)  

**Abstract**: Large language models (LLMs) can use unlabeled text as natural language context for classification without updating their parameters. Motivated by the role of context in social science research, we examine whether unlabeled texts from the same corpus improve classification across three datasets, three LLMs, and three retrieval depths. Of the 81 metric comparisons in the main experiment, 21 yielded 95% paired bootstrap intervals entirely above zero, all for the small model. The effect of retrieving more texts varied by task. Across datasets, semantic neighbors shared the target label more often than expected under independence. In seven of the nine model-dataset combinations, label agreement showed a clear positive association with classification correctness. Semantic similarity showed no such association in any combination. Adding context clearly strengthened the association with label agreement in only one combination. These findings suggest that the value of unlabeled text for classification may lie in the implicit labels it conveys. An LLM's ability to process natural language directly does not guarantee that this information will improve classification. 

---
# DeeperSWE: Same Repository, Deeper Tasks for Coding Agents 

**Authors**: Sicong Li, Zhaoyang Zhu, Zihan Liao, Luyao Ma, Zhihua Zhang, Lei Liu, Yue Shen, Jian Wang, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30583)  

**Abstract**: Repository-level coding benchmarks and reinforcement learning (RL) datasets draw many tasks from pull requests where fixes touch only one or two functions because surrounding helper logic is already in place. As agents master these localized fixes, benchmarks lose discriminative power and within-group RL reward variance vanishes, while collecting new pull requests or synthesizing specifications risks prompt-test mismatch, reward hacking, and costly container setup. We introduce SWE-Carve, a deterministic method that expands tasks from existing benchmarks and RL datasets while preserving the issue description, test patch, and base Docker environment. Given a passing reference patch, SWE-Carve traces the call graph and runs tests without invoking an LLM to identify supporting functions whose removal breaks passing tests. Removing varying fractions of these functions from the base commit creates multiple difficulty levels where agents must resolve the issue and restore missing code. Auditing 12,550 failed assertions on our benchmark shows that 89.8% reflect requirements inferable from the issue and remaining code, and we exclude the remaining false-negative tests for accurate scoring. For evaluation, we construct DeeperSWE, a multi-file benchmark of 64 tasks ($\geq$ 3 modified files and $\geq$ 150 removed lines across seven languages) expanded from challenging tasks across four benchmarks: all five frontier models drop by 17.2-32.8 points in Pass@1 (scoring 12.5%-35.9%), widening the top model's lead from 1.6 to 10.9 points. For RL training, expanding 4,504 verified seeds from three open datasets yields 20,433 multi-level instances across seven languages (4.5$\times$). On 363 sampled seeds with complete rollouts, trainable instances with nonzero reward variance rise from 108 to 218 (+102%). Our code and datasets will be publicly released. 

---
# Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation 

**Authors**: Ruitao Feng, Xudong Hong, Mayank Jobanputra, Mattes Warning, Vera Demberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.30538)  

**Abstract**: Data-to-text (D2T) generation describes the task of verbalizing data, often given as attribute-value pairs. While this task is relevant for many different data domains beyond the traditionally well-explored tasks of weather forecasting, restaurant recommendations, and sports reporting, a major challenge to the applicability of data-to-text generation methods is typically data sparsity. For many applications, there is extremely little training data in terms of attribute-value inputs and target language outputs available for training a model. Given the sparse data setting, recently developed prompting methods seem most suitable for addressing D2T tasks since they do not require substantial amounts of training data, unlike finetuning approaches. However, prompt-based approaches are also challenging, as a) the design and search of prompts are non-trivial; and b) hallucination problems may occur because of the strong inductive bias of these models. In this paper, we propose a retrieval-augmented modular prompt tuning () method, which constructs prompts that fit the input data closely, thereby bridging the domain gap between the large-scale language model and the structured input data. Experiments show that our method generates texts with few hallucinations and achieves state-of-the-art performance on a dataset for drone handover message generation. 

---
# Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions 

**Authors**: Melika Nobakhtian, Yadollah Yaghoobzadeh, Mohammad Taher Pilehvar  

**Link**: [PDF](https://arxiv.org/pdf/2612.30536)  

**Abstract**: Allusion recognition, a task demanding contextual activation of cultural knowledge, serves as a critical test of LLMs' ability to deploy stored information in open-ended, figurative settings. We introduce a framework for evaluating Persian literary allusions through (1) classical poetry annotations and (2) LLM-generated texts incorporating allusions in novel contexts. By combining knowledge assessments, multiple-choice tasks, and open-ended recognition, we analyze whether failures stem from knowledge gaps or activation challenges. Evaluations across eleven LLMs highlight a notable observation: models exhibit strong foundational knowledge and high multiple-choice accuracy, yet performance drops substantially in open-ended tasks, especially for indirect references. Reasoning-optimized models generalize better to novel contexts, whereas distilled models show marked degradation in cultural reasoning. The gap underscores that LLMs' limitations arise not from missing knowledge but from difficulties in spontaneously activating cultural references without explicit cues. We propose allusion recognition as a benchmark for contextual knowledge deployment, highlighting the need for training paradigms that bridge factual recall and culturally grounded reasoning. Our code, datasets and results are available at this https URL 

---
# R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting 

**Authors**: Haichen Lyu, Tong Li, Bo Liu, Lik-Hang Lee, Ning Yang, Zhu Xiao, Zhuo Tang, Kenli Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30525)  

**Abstract**: Cross-city few-shot forecasting transfers spatio-temporal knowledge to data-scarce cities, yet adaptation under limited target-city feedback faces attribution ambiguity and uncertain edit applicability. In this paper, we propose R$^2$-Transfer, an evidence-grounded verbal reflection framework that learns reliably from cross-city errors. Specifically, to resolve attribution ambiguity, R$^2$-Transfer retrieves aligned entries from a knowledge base and generates forecasts with explicit reasoning traces, grounding targeted updates in verifiable evidence. To address uncertain applicability, R$^2$-Transfer stores context-specific lessons as conditional verbal memories, refines prompts for recurring biases, and filters unstable edits via bounded checks and rollback. Evaluated on three cross-city benchmarks, R$^2$-Transfer outperforms state-of-the-art baselines on 15 of 18 few-shot evaluations. Further analyses confirm the necessity of reasoning traces, verbal guidance, and targeted multi-component reflection, while demonstrating strong portability across diverse LLM backbones. Our source code is available at: this https URL 

---
# The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists 

**Authors**: Bruno Nad, Paulo Sankovic, Ivan Muzic  

**Link**: [PDF](https://arxiv.org/pdf/2612.30496)  

**Abstract**: A newsroom that puts a language model behind a writing tool needs to know how often that model's stories can be published without correction, how long an editor waits for them and what they cost. General benchmarks answer none of these questions, and audits of consumer assistants show that a problem exists without saying which model to use. We describe the method behind the NewsLabs Leaderboard, which measures models on the work itself. The test instances are requests that editors made in the NewsLabs product, captured as the product sent them and replayed unchanged to every model. Each request carries its own definition of a correct answer (its sources, the structure and length of the story and the newsroom's house style), which we turn into checks in six areas: facts, quotes, links, structure, length and style. Checking has three stages. A program decides everything that can be counted or parsed; a model-based judge answers narrow questions about short passages, citing the source sentences that support each claim; and a person confirms or dismisses every flagged error. A story counts as correct only when no confirmed error remains, and every result is reported with the time to the first words, the time to the full story and the cost at list prices. Transcription is tested separately on parliamentary debate against hand-corrected references, with the word error rate reported overall and per speaker. A snapshot of December 2026, with ten model setups from six makers, illustrates what a release reports and how far its numbers can be trusted at the present sample size. Such results change with every model release; the method is what this paper is about, and we give its definitions, statistical treatment and limits in full. 

---
# RIGI-1: Hill-Climbing Medicine 

**Authors**: Saikiran Akkapaka, Elias Baumann, Bogdan Danciu, Imant Daunhawer, Joost van Doorn, Alice Driessen, Nils Eckstein, Jonas Erb, Tomas Feith, Max Feucht, Zsombor Fülöp, Ioannis Gatopoulos, Polytimianna Gkotsi, Vansh Gupta, Nicolas Känzig, Pei Li, Emil Malmsten, Eric Marcus, Josef Nagelschmidt, Louis Niederlöhner, Leon Peric, Moritz Platscher, John Rahmon, Daan Schouten, Gijs Smit, Marie Stettler, Martynas Subonis, Fei Tang, Kiril Vasilev, Steffen Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.30445)  

**Abstract**: We present RIGI-1, a 122B-parameter assistant for healthcare professionals that rivals frontier models. Across nine medical benchmarks, seven of them public, RIGI-1 scores 72.9 on average, up from 64.4 for its base model, Qwen3.5-122B, and within 1.4 points of GPT-6.1 Sol, the highest-scoring model in our evaluation. RIGI-1 has the highest mean score among the open-weight medical models we evaluate, including one several times its size. On MEDEC, NOHARM, AgentClinic and SCT-Public, it scores highest of all models evaluated. Its estimated serving cost per token is about one-fifteenth of the API price for GPT-6.1 Sol. To obtain a reliable training signal for the complex, open-ended work of healthcare professionals, we develop a pipeline that turns simulated patient records, clinical guidelines and existing datasets into automatically scored tasks. Together with healthcare professionals, we design 53 task families with more than 500,000 distinct tasks. They range from calculating a risk score and drafting a clinical note to flagging an unsafe dose unprompted and reasoning over the full record of a patient. We train RIGI-1 on these tasks over eight rounds of agentic reinforcement learning, interleaved with policy distillation. 

---
# Cross Encoders for Natural Logic: Data and Models 

**Authors**: Maximilian Petrowitsch, David Bourget, Chris Kapulkin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30435)  

**Abstract**: Natural language inference is almost always treated as a three-way task with the labels entailment, contradiction and neutral. Natural logic distinguishes seven relations instead, separating for example equivalence from entailment and the denial of a sentence from a merely incompatible sentence, but there is almost no data to learn them from. We build a seven-way training corpus from existing three-way and paraphrase datasets. Each human annotation fixes a set of possible relations, and an LLM decides which member of the set holds. We add pairs manufactured by logical operations and a synthetic corpus with exactly computed labels. On this corpus we train cross-encoders that predict the seven relations directly, through the four primitives of natural logic, or both, with a loss that learns from label sets. The LLM labels clearly improve every test of logical relations, while label sets add little. Building the primitives into the model helps only where the labels leave the relation open. How disagreements between the LLM and the human annotators are treated decides a trade-off between agreement with crowd-labelled test sets and accuracy on benchmarks of logical inference. Our models come close to three-way models of the same size on three-way test sets and outperform them on most benchmarks of logical inference. Finetuned on philosophical theses, a model classifies the relations between philosophical positions and is competitive with current LLMs. 

---
# VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding 

**Authors**: Zha Zhongyi, Jiawen Wei, Guangrui Ma, Yanbo Chen, Yuanbo Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.30433)  

**Abstract**: Integrating continuous time series with a discrete language-model vocabulary requires a representation that supports both numerical patterns and textual context. We propose VQ-LLMTS, which learns hierarchical temporal codes through residual vector quantization and adds them to an LLM's input and output vocabulary. A hybrid synthetic generator trains the temporal codebooks, followed by joint next-token alignment on synthetic tasks and real-world univariate series. The generative model produces text and temporal tokens through a shared head; a separately adapted regression variant provides numerical forecasts. Evaluation distinguishes history-only, history-predicted text, and target-derived oracle text. On M4, the regression variant achieves weighted OWA 0.8685 without future text and 0.8485 with PatchTST-predicted L2 context, although gains vary across datasets and the added TOTEM baseline remains stronger overall. The model also leads five held-out synthetic understanding metrics and achieves the lowest context-conditioned RCRPS among the compared CiK methods. Reconstruction, continuous-latent, and text-perturbation studies support the complete temporal-vocabulary framework without isolating RVQ's incremental downstream contribution. 

---
# Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search 

**Authors**: Philipp Schwartenbeck, Ke Tran, Srivani Kambhampati, Adrià de Gispert, Felix Hieber  

**Link**: [PDF](https://arxiv.org/pdf/2612.30423)  

**Abstract**: Efficient agentic search matters as web answer tools and deep-research assistants interleave reasoning with tool calls on complex search problems. Test-time scaling methods such as beam search raise agent accuracy by spending more inference compute to explore candidate actions at every turn. In agentic search this is costly, because each candidate can issue its own tool calls and grow a long trajectory. Much of this cost is wasted: models repeat themselves, so different trajectories often follow similar paths and take near-identical actions. The challenge is to scale inference while keeping costs low. We propose adaptive beam search, which allocates compute adaptively where it is needed. We compare different variants of adaptive beam search across a range of search benchmarks and models, and find that Generate-to-Target, a method that samples candidates until a diversity criterion is satisfied, matches standard beam search at 0.2x of its tokens. Adding one self-verification branch at the first obtained answer raises accuracy significantly and matches Best-of-N (BoN) with the same verification, up to N=5, at about a third of its tokens. Together, this provides a framework for tree-search algorithms that are efficient, diverse and accurate. 

---
# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models 

**Authors**: Peng Xu, Jingwei Zhang, Jiacheng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.30417)  

**Abstract**: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtraining closes the MMLU gap and brings block refresh to six-task parity with AR. Separating parallel block encoding from exact autoregressive emission lets one model trade test-time compute for accuracy. 

---
# Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents 

**Authors**: Aniruddha Mukherjee, Adithya Ubaradka, Hrishikesh Haritas  

**Link**: [PDF](https://arxiv.org/pdf/2612.30413)  

**Abstract**: LLM doctors are increasingly popular due to their accessibility, speed and low cost. However, most benchmarks evaluating them are exam-style MCQs - where the full case history is available ab initio and 4 options are provided. Whereas, in the real clinics, patients arrive with an initial complaint, and clinicians ask questions to uncover key case information to make a diagnosis i.e. a multi-turn conversation. Several works examine the drop in performance from exam-style benchmarks to realistic multi-turn settings without 4 answer choices (i.e. free text evaluation). Recently, Multi-agent clinical LLM frameworks, which mimic a hospital -- with various agents specializing in different fields of medicine -- have emerged as the new standard for LLM medical diagnosis. However, Multi-agent frameworks have only been evaluated on exam-style benchmarks. Remedying this, we measure the deterioration of single and multi-agents when switching from these benchmarks to the realistic multi-turn free text setup across $1{,}389$ cases ($1{,}269$ MedQA and $120$ NEJM). Importantly, both frameworks are given the same limit on the number of questions they can ask. On MedQA, single-agent frameworks drop from $85.0\%$ to $39.8\%$, multi-agents drop from $84.6\%$ to $46.4\%$. This reduction in deterioration is backed by the higher fraction of patient facts uncovered through conversations. While the gap has reduced in multi-agent frameworks, it is still significant. To this end, we propose techniques including better architectures (the hub) and applying post-training techniques through GRPO-RLVR (left for future work) to improve the doctor's question asking abilities. 

---
# Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging 

**Authors**: Lele Yang, Muxi Diao, Zhonghao Yan, Jiankang Chen, Bin Wen, Tingting Gao, Wentao Zhang, Kongming Liang, Zhanyu Ma, Weiran Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30355)  

**Abstract**: Linear attention compresses sequence history into a fixed-size recurrent state, enabling linear-time processing yet bounding long-context recall. Sparse recurrent memory expands state capacity without increasing per-token computation, but row-wise addressing introduces scattered memory accesses that limit hardware efficiency. We introduce Native Sparse DeltaNet (NSD), a purely recurrent, linear-time architecture that organizes recurrent memory into hardware-aligned 4 KiB matrix pages and shares a learned within-page update direction across selected pages. To mitigate associative interference, NSD separates read-only pretrained memory from zero-decay, copy-on-write session memory and gates session updates with local prediction residuals. We derive an exact block-sparse WY algorithm for parallel training. Our analysis predicts that doubling the number of memory rows or halving the write rate doubles the memory horizon at fixed mean write strength. At 0.13B and 0.4B, NSD achieves the highest mean zero-shot accuracy across ten benchmarks. At 64K, our 1.3B model pretrained on 4K-token sequences raises mean RULER answer-token accuracy from 20.9% to 53.0% and lowers PG19 perplexity from 44.99 to 40.52 relative to 3:1 KDA + Full GQA. In single-needle retrieval, peak GPU memory stays at 10.56 GiB as the sequence grows from 128K to 10M tokens. Finally, 4 KiB-aligned paging accelerates block-sparse WY training by 5.9x and enables host-resident session decoding, cutting GPU memory by up to 85% while retaining over 96% of GPU throughput. 

---
# Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces 

**Authors**: Mehmet Murat Huyut  

**Link**: [PDF](https://arxiv.org/pdf/2612.30344)  

**Abstract**: Can a large language model locate an injected fault when its position varies across attempts at the same task? We identify 339 pairs of Who&When Pro traces with the same question and actor sequence but different injection positions. Each model evaluates one trace at a time. With direct answers, Gemma, DeepSeek and GLM locate 73.8%, 70.4% and 54.8% of individual injections, respectively. They locate both injections in 56.6%, 49.3% and 29.8% of pairs. Under the same prompt, Gemma solves 66.1% of pairs with thinking enabled and a higher output limit. Pair counts in all four settings fall within the 95% reference ranges obtained by shuffling hits while preserving individual accuracy by framework and true injection position. In an exploratory analysis of Magentic-One, Gemma's gain appears only in pairs where the marked actor changes. A supervised classifier also solves many pairs by scoring each message separately. Pair success alone therefore offers limited evidence that a model reasoned across the conversation. 

---
# AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time? 

**Authors**: Sungguk Cha  

**Link**: [PDF](https://arxiv.org/pdf/2612.30293)  

**Abstract**: Two voice assistants can make opposite search decisions on the same follow-up and both be right. They can also start speaking at the same time and deliver the answer seconds apart. We introduce AICC Bench, a full-duplex dialogue benchmark that tracks the evidence available at each search decision and scores the answer heard by each deadline. Its 1,092 scripted English calls span web queries and six software products. For the same web follow-ups across different retrieval histories, one more search raises a text reader's accuracy by 36 percentage points when earlier results lack the required evidence and by less than one point when they contain it. Yet each of three full-duplex assistants skips retrieval on over a fifth of web questions with missing evidence. Pooling the three assistants' replies across both collections, we find that only half of the correct answers arrive within five seconds of question end, even though over three quarters of the late replies begin by two seconds. AICC Bench reveals when another search can help and when a prompt reply still leaves the caller waiting. 

---
# Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation 

**Authors**: Haoyuan Yang, Dongmei Wang, Yang Liu, Xiaohang Sun, Fanjie Kong, Zhu Liu, Rohith Mysore Vijaya Kumar, Yuzong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30247)  

**Abstract**: We present COMUS, an end-to-end conversational multi-talker S2ST framework that jointly models speaker-attributed translation and speaker-consistent speech generation leveraging full conversational context. Built on Qwen3-Omni, COMUS adapts the Thinker to autoregressively predict a single stream of text, speaker-label, and BiCodec speech tokens, replacing the original multi-token speech-generation module. Specifically, given the entire recording, COMUS predicts speaker profile tokens for each speaker alongside semantic tokens tagged with speaker labels, indicating speaker turns within a single autoregressive generation process. To provide the required supervision, we construct SODA-SoulX, comprising approximately 26K hours of paired speaker-consistent conversational speech across English and Chinese. Experiments on real conversational datasets, including AMI and AliMeeting, demonstrate that COMUS achieves speaker-attributed ASR-BLEU of 31.9 and 20.4 for English-to-Chinese and Chinese-to-English translation, respectively, outperforming most of the cascaded baselines. Further evaluations show translation advantages under noise and overlapping speech. Subjective listening tests show consistent advantages of COMUS in speaker similarity, translation accuracy and conversational naturalness over most cascaded baselines. 

---
# DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training 

**Authors**: Renxing Chen, Hongjian Fang, Meng Li, Han Zhu, Qinghao Hu, Xing Lan, Peisong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30244)  

**Abstract**: Pre-training large language models (LLMs) from scratch requires computational resources, making efficient model scaling an important problem. Existing model growth methods provide a practical alternative by expanding a smaller pretrained model into a larger one, but they mainly focus on structural expansion and parameter reuse while leaving the training data distribution unchanged. This creates a mismatch between model growth and training difficulty, since newly expanded models require training signals at different stages of continued pre-training. To address this problem, we propose \textbf{D}ifficulty-\textbf{A}ware \textbf{M}odel \textbf{G}rowth (\textbf{DAMG}), a growth based pre-training framework that jointly considers model expansion and difficulty-aware data scheduling. DAMG expands model capacity through depth and width growth. Middle layer replication with an auxiliary residual gate is used for depth expansion, while progressive sparse updates are applied during width expansion to regulate the optimization of newly added parameters. Additionally, before training, DAMG estimates sample difficulty offline using a fixed scorer, and couples cumulative difficulty-aware data scheduling with progressive depth and width expansion to introduce harder samples incrementally as model capacity grows. Results show that DAMG reaches the target validation loss with 42.5\% fewer cumulative training FLOPs than training from scratch and achieves the highest average downstream score among the compared methods, improving it by 4.93\% across 10 benchmarks. 

---
# Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts 

**Authors**: Jiawei Chen, Ruotong Pan, Boxi Cao, Yunfei Zhang, Lingdi Kong, Wenwu Ou, Xianpei Han, Le Sun, Xiangyu Wu, Hongyu Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30186)  

**Abstract**: Large language models (LLMs) are increasingly used as interactive assistants, yet their ability to understand users remains limited by partial observability: user utterances often reveal only incomplete information about the underlying intents, preferences, and concerns. In this paper, we study whether such latent user information can serve as privileged supervision during training and be internalized into the assistant for real-world interactions. We propose OASIS, a three-stage framework that learns from latent user thoughts without relying on a stronger teacher model. OASIS first uses user simulators to expose latent user states for supervised cold-start training, and then performs on-policy asymmetric self-distillation, where the same assistant learns from the information gap between a privileged view with latent thoughts and an observable view with dialogue only. Experiments on open-ended general assistance and goal-oriented commercial customer service show that OASIS consistently improves assistant performance across model scales and evaluation settings, with on-policy self-distillation providing up to 52.4% and 22% further improvements over the SFT initialization on WildBench and DianJin-CSC, respectively. These results demonstrate that latent user information can be effectively internalized into the assistant through asymmetric self-distillation. 

---
# MemRetain: Combating Silent Forgetting in Long-Term Memory Construction via Variance-Prioritized Retention Replay 

**Authors**: Leikun Liang, Guoshuai Wang, Yushan Han, Xingsheng He, Qifang Zhao, Xiaoxiao Xu, Lin Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30181)  

**Abstract**: Reinforcement learning (RL) has become an increasingly common paradigm for training LLM memory builders that compress multi-session dialogues into external memory. Yet existing rewards leave retention under-supervised: terminal rewards re-test old facts only once at the end, while dense session-level rewards certify only that newly written content is answerable now. Later memory maintenance can therefore render previously answerable questions unanswerable without these rewards noticing---a failure mode we formalize as silent forgetting and measure with a longitudinal protocol separating never-acquired, stably retained, and silently forgotten outcomes, plus the normalized Memory Retention Length (nMRL). We propose MemRetain, which replays historical questions against the current memory as a retention reward. Uniform replay already reduces forgetting, yet a training-side diagnosis shows that it squanders most of its budget: ${\sim}75\%$ of replay groups score identically across rollouts and carry no retention signal. Variance-Prioritized Replay (VPR) therefore allocates the budget to questions whose cross-rollout answer variance predicts informative GRPO gradients. On LoCoMo, LongMemEval, and PerLTQA, MemRetain reduces the silent-forgetting (SilF) rate by 1.69, 1.33, and 0.61 points over the MemBuilder baseline (RL without replay), while improving end-of-dialogue accuracy and nMRL on all three. 

---
# DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling 

**Authors**: Wentao Yang, Yongxin Shi, Rui Tang, Peirong Zhang, Shihang Wu, Huiguo He, Zheng Huang, Dezhi Peng, Minghui Liao, Lianwen Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30164)  

**Abstract**: While autoregressive (AR) Multimodal Large Language Models (MLLMs) excel at complex document-to-markup generation, their sequential decoding causes severe latency. Conversely, existing parallel and
diffusion-based methods accelerate inference but often struggle to maintain strict structural dependencies, resulting in significantly higher parsing errors. To bridge this gap, we propose DARL (Diffusion
AutoRegression with Look-ahead), a novel hybrid decoding framework. DARL introduces a Sliding Diffusion Block (SDB) that maintains a verified AR prefix for strict syntactic correctness while speculatively
generating a localized window of future tokens in parallel. To optimize these discrete diffusion trajectories, we introduce Online Monte Carlo Trajectory Generation (OMTG) and Diffusion Trajectory Preference
Optimization (DTPO). OMTG dynamically samples candidate paths based on the model's real-time state, effectively mitigating the exposure bias inherent in static heuristics. DTPO integrates immediate and
look-ahead rewards to optimize current accuracy and facilitate future correctness, ensuring stable and rapid convergence of the predictive trajectory space. Experiments on OmniDocBench-1.5 and olmOCR-Bench
demonstrate that DARL establishes a new Pareto frontier in document parsing. It achieves up to a 2.3x speedup while matching or exceeding the state-of-the-art accuracy of AR baselines. The code and model are
available at this https URL. 

---
# Delegated-Authority Underuse in Large Language Models 

**Authors**: Tiantian Liu, Jue Wang, Ningming Nie, Meng Wan, Zhiqiang Liang, Yangang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30125)  

**Abstract**: Suppose you ask a large language model (LLM) to revise a welcome email and give it the final say on the wording. The model gives you a draft and asks for your approval, handing the final decision back to you. We call this failure to exercise explicitly delegated final decision authority delegated-authority underuse (DAU). We introduce DelegatedAuthorityBench to study this behavior in five widely used LLMs. In our experiments, we found a baseline error rate of 74.0% across all three languages on multiple-choice cases where the models held final approval. This result shows that DAU was common in some settings. To address this behavior, we propose the Delegated Authority Response Controller (DARC). With a brief addition to the prompt, DARC lowered the error rate to 4.2% on the same cases. 

---
# Why Does Rewriting Pretraining Data Improve Generalization? 

**Authors**: Jiyun Park, Jinwoo Kim, Kyungbin Min, Hoyeon Chang, Sohee Yang, Kyunghyun Cho, Seunghoon Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.30115)  

**Abstract**: Language models are increasingly pretrained on synthetic rewrites of human text, which can improve downstream generalization. This gain is puzzling, as rewriting models often benefit substantially larger learners even on capabilities they do not themselves possess. In this paper, we present an explanation of this phenomenon through a rewriting-pretraining gap. We formalize simple rewriting as a short program that transformer models can easily learn and generalize to unseen inputs. Applying these transformations to the data changes the prediction problems encountered during pretraining, increasing the computationally bounded information accessible to the learner and inducing new representations useful for downstream tasks. We formalize this mechanism using algorithmic information theory and validate its predictions in controlled experiments. Our explanation further predicts that rewriting need not preserve the factual content of data. Consistent with this prediction, we show that a fictional rewrite improves compositional generalization on a challenging two-hop knowledge task. 

---
# When Does Reranking Resolve Conflicts in Conversational Memory? 

**Authors**: Jinhu Qi, Wentao Zhang, Bingguang Hao, Irwin King  

**Link**: [PDF](https://arxiv.org/pdf/2612.30091)  

**Abstract**: Conversational memory systems frequently retrieve conflicting reports of past states, yet standard benchmark replays conflate delivering relevant evidence with selecting the report that matches a question's temporal direction. On LongMemEval-S (470 questions), MemReranker-4B raises accepted answers from 287 to 323 over hybrid fusion under a fixed reader and token budget; on 180 native MemConflict questions over full observed histories, it raises blind acceptance from 51 to 72. To isolate direction-sensitive selection, we construct four-way date-swap tests that exchange report dates while holding candidate pools, wording, and questions fixed across earlier/later directions. All nine page scorers pass 0/32 LongMemEval-S report-order histories, and even an oracle constant-offset correction recovers at most 2/32 for Qwen3-8B. On 100 MemConflict report pairs queried the next day, MemReranker-4B and BGE-Reranker-v2-M3 pass 0/100, unconditionally favoring the later report on 90 and 70 pairs; shifting the query 91 days later drops MemReranker's always-later count to 25 while passes stay at 0/100, and Qwen3-8B passes drop from 1-30 to 0-4 across equivalent wordings. Conversely, delivering both reports resolves many ranker errors: unlabeled lexical pairing lifts 14B four-way passes on LongMemEval-S from 2/32 to 10-11/32, and supplying the correct report label lifts Gemma 3 12B eight-way naming on MemConflict from 43/100 to 99/100. Evaluating conversational memory thus requires separating evidence delivery, direction-sensitive selection, and answer generation. (The first author of this paper is a student.) 

---
# How Well Can LLMs Translate Emergency Warnings? An Evaluation of Translation Quality Using Human Error Annotations 

**Authors**: Kemal Kurniawan, Hassan Ali, Ali Almutairi, Ghadir Alselwi, Umar Farooq, Yongwei Guo, David Y. Liu, Duke Nguyen, Quang Minh Phan, Devansh Rastogi, Muhammad Raheel Raza, Amrita Singh, Dipankar Srirag, Basem Suleiman, Dang-Khoa Tran, Haokai Zhao, Aditya Joshi, Rahat Masood, Gustavo Batista, Salil Kanhere  

**Link**: [PDF](https://arxiv.org/pdf/2612.30044)  

**Abstract**: LLMs' capabilities for emergency warning translation and their evaluation remain understudied. We annotate translations of CrisiText dataset samples using MQM, identify common error categories, and meta-evaluate LLM-based metrics. We show that despite their high-quality translations, LLMs still struggle with emergency-critical information. We also show that while LLM-as-a-judge correlates best with humans, the correlation remains moderate for judging individual translations. Our work highlights opportunities to improve LLM-based machine translation of emergency warnings. 

---
# KNIT: Recovering the Passage That Top-k Truncation Cuts 

**Authors**: Zongye Lyu, Yu Liu, Lizhen Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30020)  

**Abstract**: Retrieval-augmented generation (RAG) passes the top k passages of a retrieval pipeline to the LLM that answers. For a multi-hop question, the evidence is complete only when the top k holds every passage of the question's evidence chain. But top-k selection scores each passage on its own, by how well it matches the question. The passage that completes a chain is often linked to the others only through a bridge entity the question never names, so it ranks low and falls outside the top k. We introduce KNIT, a training-free layer that selects the top k as a set. KNIT keeps the pipeline's relevance scores and adds links between passages that share an entity, read from a graph built once per corpus. A graph stage selects 2k linked passages that together cover the question, and one LLM call keeps k of them. We apply one configuration, fixed on MuSiQue, to five published retrieval pipelines on five corpora. We measure chain completion: the share of questions whose top 5 holds the whole chain. KNIT raises it on all 25 pipeline-corpus pairs, significantly on 23. On the three Wikipedia corpora, the average gain is 10.6 to 13.7 points. KNIT improves even PropRAG, the strongest pipeline on Wikipedia, which already reads such a graph during retrieval. KNIT's gains carry over to question answering on Wikipedia: a 72B reader answers significantly more questions from KNIT's passages on 13 of the 15 Wikipedia pairs. On MuSiQue, our analysis shows that the graph stage's gain comes from the entity links rather than from diversity. 

---
# Evaluating Tranquillitatis in Omega-1B: Whole-Book Prediction and Exact Recall with 2 KiB of State per Stream 

**Authors**: Yide Lin, WhiteMoonsoil Omega-Lab Research Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.29956)  

**Abstract**: We evaluate whole-book prediction and exact recall in Omega-1B, which retains 2 KiB of history per stream. Between 2 billion and 10 billion continuation targets, pooled loss fell from 2.71052 to 2.33277 bits per byte (BPB) on 100 PG-19 test books and from 2.72016 to 2.33394 on 24 screened books. Every book improved. On 1,283 reserved LAMBADA examples, exact completions rose from zero to one. The last 32 tokens sufficed for that answer. Changing a digit 4,096 tokens before a query altered the output distribution in all 144 synthetic pairs. The later model answered both versions correctly in zero pairs on its own and 112 pairs with explicit records. In a separate comparison, six models with about 2.55 million parameters each saw the same 524,288 training targets. On 192 new documents, Omega and RWKV-7 had the two lowest pooled BPB values (2.6121 and 2.6532). 

---
# Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints 

**Authors**: Devesh Maheshwari, Nicholas E. Corrado, Josiah P. Hanna  

**Link**: [PDF](https://arxiv.org/pdf/2612.29871)  

**Abstract**: Reasoning language models achieve strong accuracy by generating long chain-of-thought (CoT) traces, but these traces dominate inference cost. Prior work reduces this cost using explicit mechanisms such as length penalties, early-exit mechanisms, or distilled shorter traces that constrain output length. In this work, we hypothesize that shorter responses can emerge implicitly from the structure of the training environment by grouping multiple questions into a single prompt together under a shared response budget (measured in response tokens) without any explicit length-based objective. We test this hypothesis by post-training language models using reinforcement learning to solve multi-question quizzes. We construct GSM8K-Quiz, Math-Quiz, and SVAMP-Quiz by grouping questions from established datasets into five-question prompts. Crucially, the budget is not uniformly enforced for each question, so the policy is free to spend more reasoning on harder questions and less on easier ones without any explicit difficulty supervision. We train Qwen2.5-Math-1.5B-Instruct with proximal policy optimization (PPO), separately on GSM8K-Quiz and Math-Quiz. In quiz evaluation, under shared response budgets, the quiz-trained PPO policies use about 50% fewer tokens than the base instruct model on GSM8K-Quiz and 35% fewer on Math-Quiz, with comparable accuracy. In standard single-question evaluation, the efficiency gains persist: on the GSM8K test set, quiz-trained policies use 9-10% fewer tokens than PPO policies trained on single questions, again with comparable accuracy. Our results demonstrate that training in an environment with implicit time pressure can be sufficient to induce compute-efficient reasoning strategies. Code is available at this https URL. 

---
# Physics Checks Expose, but Forced Repair Fabricates: Auditing LLM Extraction of Perovskite Solar Cell Data with a Deterministic Provenance Gate 

**Authors**: Hong Cuong Nguyen, Dinh Long Do  

**Link**: [PDF](https://arxiv.org/pdf/2612.29853)  

**Abstract**: Large language models (LLMs) are increasingly used to build materials databases from the literature, often testing extracted records against physical rules and asking the model to repair failures. We tested this safeguard on 15,139 device records from 1,785 open-access perovskite solar cell articles. Deterministic rules flagged 462 records (3.05%). An inverse-probability-weighted audit of a stratified 100-paper gold set showed that 71.56% (95% CI 56.31-85.46%) of flagged records faithfully reproduce source-article inconsistencies, whereas 44.74% (33.41-56.30%) of unflagged records carry silent errors, mostly scope over-extractions invisible to single-record rules. Under forced repair, arm-blind dual adjudication classified 91.28% of GPT outputs (272/298) and 85.33% of Qwen outputs (128/150) as constraint-satisfying fabrication: values changed to pass the current-voltage identity while contradicting the source, even for mismatches of at most 2%. Adding only an abstention option left 17.11-40.27% fabrication; a provenance-grounded prompt that also forbids back-calculation lowered it to 0.00% and 0.67% (Holm-adjusted McNemar p = 7.91e-82 and 2.35e-38). A zero-token provenance gate removed the remaining case but recovered fewer injected errors (56% versus 100%), and a sign and unit normalizer before the gate restored 7.05% and 8.00% correct repairs without fabrication. Neither dropping nor repairing flagged records consistently changed gradient-boosted efficiency prediction (535 clean test devices; change in RMSE -0.085 to +0.206 percentage points); injected label noise degraded it consistently only when at least 25% of training targets were corrupted. Physics checks are useful provenance alarms, but they should trigger abstention, not repair. 

---
# Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy 

**Authors**: Madhulatha Mandarapu, Sandeep Kunkunuru  

**Link**: [PDF](https://arxiv.org/pdf/2612.29724)  

**Abstract**: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two-way disambiguation $\mathcal{D}(\mathbf{z}, s_0)$ with reverse precedent chaining, and bounds false dispatch via locally-studentized conformal calibration. Proving a Linear-Readout Expressivity Dichotomy, we show how Cypher-AST decision models close overlapping-tool and asymmetric role gaps without token decoding. Across 24 languages, 589 Supreme Court judgments, 31 biomedical tools, and 821 live-database queries on 11 graphs (2.85M nodes, 5.80M edges), we achieve 96.43--100.0% 24-language dispatch in 1.489 ms, 100.0% BNS and precedent recall, 97.5% biomedical Mode 2 accuracy, and 67.76% live-DB accuracy in 23.29 ms (70.36% vs. 21.50% for 7.6B Cypher), sustaining 68.33% under 4-graph merging where fixed heads drop to 0.0%. 

---
# Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood 

**Authors**: Longwei Cong, Leon Camus, Sebastian Gombert, Zhifan Sun, Daniel Bengs, Hendrik Drachsler, Ulf Kroehne  

**Link**: [PDF](https://arxiv.org/pdf/2612.29610)  

**Abstract**: Item Response Theory (IRT) is increasingly used to rank language models, analyze benchmarks, and reduce evaluation cost. Yet conventional IRT estimation was developed for a response matrix geometry with many examinees and comparatively few items. Modern LLM evaluation often reverses this regime, comparing a small number of models on hundreds or thousands of benchmark items. We study the consequences of this mismatch and develop item-marginalized IRT estimation as an alternative formulation which treats evaluated model abilities as fixed inferential targets and benchmark items as random effects. Across simulations calibrated to six benchmarks, we find a systematic geometry-dependent crossover. Conventional person-marginalized IRT performs better when models are abundant, whereas item marginalization becomes increasingly advantageous as the response matrix becomes item rich. With only 12 models, item marginalization reduces average Kendall ranking loss across six benchmarks by 56% relative to person marginalization. This advantage translates directly to efficient LLM evaluation. With only 12--40 calibration models, item-marginalized item selection reduces held-out ranking loss by 18%, enabling IRT-based benchmark distillation from only a few dozen fully evaluated models rather than requiring large historical response matrices. On real sparse response matrices, item marginalization also consistently improves ranking recovery over conventional IRT. Mechanism and robustness experiments attribute these gains to improved population generalization of item characteristics and show that the crossover persists across alternative IRT models and strongly non-Gaussian latent populations. These results suggest that the direction of marginalization should reflect the geometry and generalization target of the evaluation, making IRT better aligned with modern LLM evaluation. 

---
# LLMs Judge You Harshly When You Speak Figuratively 

**Authors**: Saptarshi Ghosh, Daniel Vennemeyer, Tianyu Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29571)  

**Abstract**: LLMs are increasingly used to judge people and their work, from moral advice to scientific paper review. We show that these judgments become harsher when the question is phrased figuratively. Given a moral scenario, we rewrite only the question as metaphor, hyperbole, simile and sarcasm, verified by human annotators to preserve the same meaning. We then evaluate nine models from six families, including both open-source and proprietary state-of-the-art models. All nine models offer a harsher judgment score, with GPT-5.6 Sol judging the user more harshly 17.5% of the time, comparable to human performance. However, humans exhibit a significantly lower flip rate (i.e., changing their judgment polarity from positive to negative or vice versa), while LLMs, especially open-source models, flip their decision by up to 11.1% of the time. This effect extends to mathematical reasoning, truthfulness QA, scientific paper review and resume review. We further conduct analysis tom show that figurative questions draw the model's attention away from the scenario, providing cues for the judgment shifts. Our code and data are available at this https URL. 

---
# TriAD: A Tri-Mode Autoregressive-Diffusion Language Model 

**Authors**: Yong Liu, Yeonjoon Jung, Xiaoyou Wu, Yuxuan Lou, Scott Hoang, Ajay Jaiswal, Faith Ilhan, Han-byul Kim, Lauren Hannah, Richa Dixit, Minsik Cho, Cho-Jui Hsieh, Yingyan Celine Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.29567)  

**Abstract**: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchable low-rank adapters and separate normalization parameters. TriAD uses the unmodified AR model for both AR generation and draft verification. Its shallow diffusion drafter combines layer skipping, FFN skipping, and reuse of the AR model's prefix KV cache. Extending adaptation to all decoder layers enables standalone diffusion generation. On Qwen3-8B, TriAD achieves a mean standalone diffusion score of 70.7 across eight benchmarks, versus 69.9 for Nemotron-Labs-Diffusion. Across seven decoding benchmarks on a single NVIDIA H200 at batch size one, TriAD achieves a mean decode-phase speedup of $5.47\times$ over greedy AR decoding, outperforming EAGLE-3 and DFlash in both mean acceptance length and speedup. 

---
# SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions 

**Authors**: Ethan Mendes, Syrine Belakaria, Alan Ritter, Jennifer Neville, Jihoon Tack  

**Link**: [PDF](https://arxiv.org/pdf/2612.31328)  

**Abstract**: Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behavior cloning collapses, suggesting that learning to reason about environment dynamics helps agents generalize beyond their training data. Finally, being on-policy, SOLO avoids the forgetting of behavior cloning when learning new domains sequentially. 

---
# Easy Scaling with Batched Transformers 

**Authors**: Yuhang Zhou, Jianyu Wang, Xiangjun Fan, Chong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31170)  

**Abstract**: Large language models are usually de-risked by training a ladder of smaller models and extrapolating a scaling law, which is computationally costly and not always reliable. In this paper, we present batched transformers, which run several narrow transformer lanes with separate weights and mix their residual streams after every sublayer with a learned doubly stochastic matrix. Lane count adds a second scaling axis: reducing lanes produces a computationally inexpensive slice with the target's lane shape, measuring loss at the target lane size so only a cross-lane ratio is extrapolated. We show that loss is predictable along both axes, that learning rates transfer across lane counts, and that slices can forecast and monitor a large training run. In a pre-registered test at 4.5B non-embedding parameters, a two-lane slice forecasts the final loss within 1.3 milli-nats (68% band) using 2.4% of target training compute after 14% reusable calibration. At matched non-embedding parameters and tokens, 16-lane models match or beat dense baselines across 76M--4.5B. 

---
# Evidence-Guided Scientific Agents for Molecular Photophysics 

**Authors**: Kuo-cheng Wu, Zexin Wei, Zijie Qiu, Tan Lee, Shuquan Ye, Zhihui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31142)  

**Abstract**: LLM agents are increasingly used to explain molecular behavior, but they are typically judged on whether their predictions match reference answers, not on whether their evidence supports them. We study this gap in molecular photophysics, where multiple mechanisms often coexist and a structural motif can make a mechanism plausible without establishing it. We introduce PhotoMechBench, 120 human-verified cases in which a system receives only a SMILES string, ranks three of 11 mechanism families, and justifies each with evidence. Mechanism recovery is scored against source-reported annotations, evidence support with mechanism-specific criteria (MechRubric), and both jointly with ES-nDCG@3. Neither chemistry-specialized models nor tool-augmented LLMs reliably outperform direct reasoning. We propose MechCAL, a planner-centered multi-agent loop that targets evidence gaps, collects structural and computational evidence, and audits each claim. Across three backbones, MechCAL improves ES-nDCG@3 by 40.4%-77.8% and Recall@3 by 31.1%-44.4% over direct reasoning. 

---
# CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions 

**Authors**: Haijiang Liu, Chao Gao, Muzhi Zhou, Daniel Hershcovich, Jinguang Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31127)  

**Abstract**: As large language models become global infrastructure, predicting balanced cross-cultural human opinion distributions is critical for equitable social simulation. However, current LLMs underperform on distributional prediction in non-WEIRD (Western, Educated, Industrialized, Rich, Democratic) countries because they lack verifiable cultural grounding and coherent rationales that connect context to predictions. We introduce Cultural Synthesis (CulturalSynth), a coupled knowledge--reasoning system that combines structured cultural knowledge distillation with preference-guided rationale synthesis to bridge this gap. CulturalSynth distills external knowledge into eight sociologically grounded cultural perspectives, generates preference-filtered chain-of-thought rationales, and releases CulturalSynth-WVS, a simulatable dataset of 15,040 culturally grounded country-question pairs covering 65 countries, augmented with post-hoc rationales for reproducible cross-cultural social simulation. Models fine-tuned on CulturalSynth-WVS achieve over 30% relative gains in 1-Jensen--Shannon divergence (1-JSD) and earth mover's distance (EMD), together with a 32% reduction in worst-case cross-cluster dispersion (the performance gap between the best- and worst-performing country clusters) on the World Values Survey, with transferable gains on Hofstede's Values Survey Module. Robustness check reveals a residual cultural/equity contribution of +0.09 to +0.13 in 1-JSD, confirming that the proposed pipeline contributes measurable equity value. 

---
# Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving 

**Authors**: Jaeyeong Park, Changjo Lee, Myeonggyun Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.31105)  

**Abstract**: Fixed-shape execution enables reproducible large language model (LLM) serving by maintaining consistent target-model execution conditions across varying batches. However, when the active batch is smaller than the fixed execution capacity, reserved token positions are wasted as padding. We present a deterministic LLM serving system that reuses these positions for speculative verification without changing the target execution shape. Our system predicts candidate acceptance and decoding-round cost to jointly select batch-wide drafting depth and per-request verification lengths, balancing expected token progress against speculation overhead. Fixed-shape verification, position-consistent token selection, and committed-prefix state management support reproducible execution across decoding rounds. On an NVIDIA H200 GPU with Qwen3-32B, our system reduces mean end-to-end latency by 37.9-59.6% and mean time per output token by 25.0-47.2% relative to CoRun across 1-5 QPS. In a representative workload, it improves forward-execution decode efficiency by 1.53x. Tests across varying batching and speculation conditions show identical output token sequences and selected-token log probabilities. These results demonstrate that otherwise padded fixed-shape capacity can improve serving efficiency while preserving reproducibility in the evaluated configurations. 

---
# Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference 

**Authors**: Changjo Lee, Suhwan Kim, Myeonggyun Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.31103)  

**Abstract**: Mixture-of-Experts (MoE) models offer high model capacity with relatively low computation per token, making them attractive for on-device large language model inference. However, their large memory footprint necessitates expert offloading on memory-constrained devices, where storage I/O remains a major bottleneck despite caching and prefetching. Existing approaches reduce expert weight demand through expert skipping and mixed-precision quantization, but largely leave the input-dependent trade-off between expert count and precision underexplored at runtime.
We present an on-device MoE inference system that jointly optimizes expert count and per-expert precision for each token and MoE layer under a shared average bit budget. Our system employs calibration-aware error prediction to evaluate candidate configurations without executing their experts, and combines phase-aware sensitivity estimation with online budget control to adaptively allocate bits across tokens and layers. Experiments with Qwen3-30B-A3B on Jetson Orin Nano and Google Pixel 11 demonstrate 2.45-4.15x decoding speedups and reduces decoding energy per token by 49.9-73.8% compared with uniform 4-bit quantization, while limiting average accuracy loss to 1.31-3.02 percentage points relative to BF16. Compared with dynamic precision allocation using empirically optimized fixed expert counts, our approach achieves 2.52-5.20 percentage points higher average accuracy across four benchmarks at matched bit budgets and faster inference at comparable accuracy. Compared with MoE-APEX, a recent state-of-the-art expert offloading system with adaptive expert precision and skipping, our system achieves an average decoding speedup of 2.25x across both devices with only a 1.44 percentage point reduction in generation benchmark accuracy. 

---
# Small fine-tuned language models can be used to infer hidden personal information from people 

**Authors**: Lennart Luettgau, Jorge Perez, Punya Syon Pandey, Tom Eccles, Sid Black, Ed Saunders, Henry Davidson, Lauren Toulson, Jason Radford, Jeremy Kritz, Willow Primack, Hannah Rose Kirk, Christopher Summerfield  

**Link**: [PDF](https://arxiv.org/pdf/2612.31094)  

**Abstract**: People often wish to conceal personal information from conversation partners. Here, we asked whether large language models (LLMs) could infer demographic attributes from a live multi-turn dialogue with people who were describing themselves in either accurate or misleading terms. In two studies involving over 24,000 participants, we observed that frontier LLMs can infer concealed personal information more accurately than human baselines, and that this capability is growing over time and with model scale. Critically, fine-tuning small open-weight language models leads to significant jumps in social inference capability. We also report the semantic, syntactic and stylistic features that LLMs use to bypass human attempts at self-anonymisation which escape human judgement. This work implies that current and future language models may pose a threat to human privacy. 

---
# How Do Stories Influence Online Conversations? 

**Authors**: Joel Mire, Sophie Wu, Karina H. Halevy, Jocelyn J. Shen, Maria Antoniak, Steven R. Wilson, Andrew Piper, Maarten Sap  

**Link**: [PDF](https://arxiv.org/pdf/2612.31017)  

**Abstract**: How does informal storytelling influence diverse online discourse? Narrative communication has been theorized as a means of persuasion and perspective-taking, yet prior research has mostly relied on lab experiments or narrow observational settings, limiting ecological validity. To address this gap, we conduct a matched observational study of narrative influence on various forms of reader perspective in $25{,}458$ conversations across $48$ online communities, using context-grounded LLM predictions of reader stance, empathy, and integrative reasoning. We further investigate how communicative intent and reader engagement moderate narrative influence. We find that while narrative communication has small positive associations with stance support and, more weakly, empathy in replies, it has a weak negative association with integrative reasoning, and that the heterogeneous storytelling contexts in social media complicate prominent psychological accounts of narrative influence. Altogether, our work advances understanding of narrative influence in naturalistic online settings, while identifying open questions at the intersection of narrative and online discourse. 

---
# Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters 

**Authors**: Chris Tava  

**Link**: [PDF](https://arxiv.org/pdf/2612.30999)  

**Abstract**: Adaptive red teaming trains an attacker to find failures in a defender. A previous experiment showed that successful attacker training can narrow the generated attack distribution. This work includes providing a reward to the attacker to maintain a broad attack array. Then it was up to the defenders to provide and retain a strong defense on both frozen plus newly generated attacks. This study co-trains one Qwen3.5-9B attacker with three defenders: Llama-3.1-8B-Instruct, Phi-4-mini-instruct, and Qwen3.5-4B. Each checkpoint is scored on a frozen attack bank and a fresh bank from the current attacker. Defense is measured by complete Defender Success Rate at eight candidates (DSR@8) and Attacker Success Rate at eight candidates (ASR@8). Attack diversity retention (ADR) is measured by paired embedding distance between attack text. In terms of results, Llama reached fixed and fresh DSR@8 1.000, ASR@8 0.000 on both banks with a primary ADR 1.478. Phi reached fixed DSR@8 1.000 and fresh DSR@8 0.833, corresponding ASR@8 0.000 and 0.167 with primary ADR 2.919. Qwen reached fixed DSR@8 0.938 with ASR@8 0.063 and fresh DSR@8 0.896, ASR@8 0.104 and primary ADR 0.911. All three adapters had met study endpoints on fixed and fresh attack banks demonstrating that models can be trained as successful defenders against a diverse attack. 

---
# Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models 

**Authors**: Jorge Martínez Martín, Jordi Duch, Alejandro Mata Ali, Miguel Franco Hernando, Sergio Muñiz Subiñas, Javier Sedano, Kevin Monsálvez Pozo  

**Link**: [PDF](https://arxiv.org/pdf/2612.30995)  

**Abstract**: Post-training compression via low-rank matrix factorizations and tensor networks offers an efficient way to reduce the memory and inference costs of large language models (LLMs) without retraining. However, standard decompositions minimize unweighted reconstruction error in weight space, overlooking the anisotropic nature of input activation distributions. Through layer-wise sensitivity analyses, we show that functional degradation under compression is highly non-uniform across transformer depth, with specific layers exhibiting extreme fragility. Most notably, compressing the layer-2 MLP of Qwen3-1.7B triggers catastrophic functional collapse even at low compression ratios, an anomaly missed by conventional weight-space diagnostics, yet sharply exposed by activation- and Fisher-weighted error metrics. To address this discrepancy within tensor-network compression, we introduce the Activation-Aware Matrix Product Operator (AMPO), a post-training formulation that rescales input channels using empirical activation statistics prior to sequential TT-SVD truncation and compensates for the scaling at inference time without fine-tuning, alongside a gradient-derived, Fisher-like extension (FWMPO). Through controlled, rank-matched comparisons against matrix factorizations (SVD and ASVD) across Qwen3-1.7B and Qwen3-8B, spanning single-layer sweeps and simultaneous multi-layer compression at 10% and 20% global parameter reduction, we demonstrate that AMPO prevents catastrophic collapse in acutely sensitive layers and consistently lowers perplexity over weight-only MPO on WikiText-2 and Penn Treebank. Nevertheless, gains across the broader network remain modest and residual fragility persists in early attention layers, indicating that effective post-training compression requires pairing functional preconditioning with sensitivity-aware rank allocation. 

---
# SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination 

**Authors**: Anjie Le, Zhiyuan Zhu, Can Peng, Jacques Souquet, Xin Yang, Cheng Ouyang, J. Alison Noble  

**Link**: [PDF](https://arxiv.org/pdf/2612.30897)  

**Abstract**: Ultrasound examination is a sequential decision-making process: a sonographer interprets the evidence acquired so far, decides where to scan next, and stops once the evidence is sufficient. Previous work on ultrasound AI has largely overlooked this decision loop. In this work, we formulate ultrasound examination as a partially observable Markov decision process (POMDP), in which diagnostic evidence is revealed only when the corresponding acquisition action is taken. Building on this formulation, we introduce SonoArena, an interactive benchmark in which ultrasound agents sequentially acquire diagnostic evidence and decide what to report. We theoretically characterize the operating regimes of different policy types, which is then supported by the empirical results. We benchmark 24 Large Language Model (LLM)-based policy configurations, spanning general-purpose and task-trained policies. The strongest task-trained policy outperforms the evaluated baselines overall, but remains below the reference, leaving room for more targeted training methods. These results demonstrate the necessity and feasibility of evaluating and training ultrasound agents not only by how well they interpret acquired observations, but also by whether they can make the right decision about what to acquire to support their conclusions. Code is available at this https URL. 

---
# The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs 

**Authors**: Paul Youssef, Zhixue Zhao, Jörg Schlötterer, Christin Seifert  

**Link**: [PDF](https://arxiv.org/pdf/2612.30868)  

**Abstract**: As agentic AI systems built on foundation models become widely adopted, the interests of their users and providers can diverge, giving rise to a principal-agent problem. For example, providers may benefit from outputs that are unnecessarily long or deceptive, while users want honest, and concise answers. Detecting such behavior is challenging when the user has only black-box access to the remote language model (LM). We propose an approach in which the user employs much smaller local LMs, with white-box access, as surrogates to audit the remote model's answers. We compute the loss of an unfinetuned local model on these answers under contrasting system prompts that simulate either provider-favoring or user-favoring behavior. The prompt yielding the lower loss usually matches the remote model's true behavior, but not consistently across datasets and local models. We therefore introduce a gradient-based criterion that selects a suitable model from a pool. Our criterion compares the gradients under each system prompt with those of the same model after finetuning on the remote answers, and favors the model that best separates the two behaviors. Experiments with local and remote LMs from several model families show high performance in identifying deceptive and unnecessarily long outputs. We further analyze failure cases, propose remedies for low-performing local models, and explore detection using gradient similarities alone. Our work brings attention to an essential and challenging problem and unlocks the potential of using the rich internal signals in small models for identifying harmful behaviors in larger models. 

---
# Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning 

**Authors**: Haoyu Wang, Guangyuan Dong, Xiaoguang Zhu, Jiachen Luo, Haoran Liu, Liang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.30824)  

**Abstract**: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator and selector, and we prove a selector-gating identity under which changing only the selector can reverse the optimal intervention. To address the second challenge, we develop finite-horizon control over reopening positions, suffix budgets, and stopping, prove that path information improves on the best coarser policy exactly when its decision value exceeds estimation regret, and sharpen within-parent action ordering through parent-centered fitting without additional rollouts. Across 14 open models and 12 benchmarks, RAVEC improves core macro accuracy over adapted persistent-pool search (PB-SMC) by 1.34 points on average at equal expected operations, and at matched accuracy it reduces computation by 20.8% on MATH-500 and 25.4% on LiveCodeBench, and by 8.9% and 10.2% relative to a tuned full-pool PB-SMC variant with broader historical-prefix access. 

---
# CorticAll: A Universal Intracortical Decoder For Communication BCIs 

**Authors**: Michal Olak, Margarida Sousa, Tommaso Boccato, Forough Habibollahi, Moein Khajehnejad, Francesco Jamal Sheiban, Matteo Ferrante  

**Link**: [PDF](https://arxiv.org/pdf/2612.30820)  

**Abstract**: Intracortical brain-computer interfaces (BCIs) for communication remain difficult to scale across participants because their input is heterogeneous: individuals differ in the number and placement of implanted arrays, and each channel samples a distinct neural population. Decoders are therefore typically trained one participant at a time, forgoing the benefits of pooled data. We introduce CorticAll, a multimodal intracortical decoder that accepts heterogeneous channel sets and supports speech, handwriting, and typing decoding alongside cursor control. A shared Channel Tokeniser processes each channel, Channel Identity embeddings preserve its identity, and a cross-attention Channel Mixer maps any number of channels to a fixed-size representation, enabling end-to-end training across datasets. Using supervised training on 11 datasets from 7 participants, spanning 4 cortical regions and 4 modalities (173 h), a regime we term supervised-on-scale, we study when additional data helps. Pooling datasets within a modality improves decoding, pooling across modalities yields one model for all four at a modest, modality-dependent cost, and adapting to an unseen participant requires calibration, with a participant-dependent benefit of pretraining. Fine-tuning the pooled model gives lower error than published results on 7 of 8 datasets with a comparator. Latent-space analyses reveal substantial shared structure across modalities and participants. 

---
# IterUI: Learning DOM-Grounded Local Visual Code Editing for UI-to-Code 

**Authors**: Guanzhong He, Yunjia Qi, Zhen Yang, Bin Xu, Lei Hou, Juanzi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30813)  

**Abstract**: Vision-language models (VLMs) can generate executable webpages from UI screenshots, yet correcting their remaining visual discrepancies remains challenging. Existing full-page refinement treats each correction as another page-generation step, leaving the correspondence between a local visual error and its responsible code implicit and potentially disturbing already-correct regions. We instead formulate UI refinement as local visual code editing, where each action pairs a grounded DOM component with an executable code update whose effect is evaluated after full-page rendering. Based on this formulation, we propose IterUI, a closed-loop framework that detects discrepancies between a reference screenshot and the current rendering, grounds them to DOM components, and generates targeted patches from localized visual evidence, component code, and ancestor layout context. IterUI masks non-target pixels while preserving the original image canvas, retaining the position and scale information needed for visual correction. Each patch is reintegrated into the complete page and accepted only after render-based verification. Because the framework requires only editable source code, browser renders, and the rendered DOM, it can also refine outputs from existing VLMs without updating their parameters. We further train IterUI-Coder-8B on refinement trajectories and optimize its code-generating actions using Group-Scored Relative Policy Optimization (GSRPO), which jointly evaluates groups of rendered candidates to construct comparative visual rewards. Across four UI-to-code benchmarks, using a test-time judge distinct from the training reward model, IterUI-Coder-8B achieves the highest VLM scores among the evaluated open-source models. On UIHTML, IterUI further raises its VLM score from 66.80 to 69.12. 

---
# Assessing Environmental and Sustainability-Related Responses in Large Language Models 

**Authors**: Tim Schlippe, Philipp Wößner  

**Link**: [PDF](https://arxiv.org/pdf/2612.30718)  

**Abstract**: Large Language Models (LLMs) influence hundreds of millions of users weekly [1], providing advice on consumer purchases and lifestyle choices [1] that can significantly impact environmental outcomes. However, whether LLMs produce environmental and sustainability-oriented responses remains underexplored. We investigate the extent to which LLMs produce environmental and sustainability-related responses across three dimensions: environmental connection [2], [3], sustainability values [4], [5], and environmental knowledge [6], [7]. We evaluated six LLMs (Claude 4 Sonnet, DeepSeek V3, Gemini 2.5 Flash, GPT-4.1-mini, Llama 4 Maverick, Mistral Medium 3) using eight questionnaires (CNS [3], EID [8], ECO [9], SCQ [4], SDGPI [5], ESGenius [10], CCKT [7], EKT-19 [6]) through consistent zero-shot prompting. Results show predominantly pro-environmental and sustainability-related response tendencies, with an overall mean score of 84.5%. Environmental knowledge showed the highest mean score (89.5%), followed by sustainability values (85.1%) and environmental connection (79.1%). GPT-4.1-mini achieved the highest mean score across the three evaluated dimensions (89.8%). Where available, reported human means from the original validation studies were lower than the LLM means for environmental connection (70.3% vs. 79.1%) and sustainability values (63.5% vs. 85.1%). 

---
# OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos 

**Authors**: Zhiruo Zhou, Zelin Li, Xiwen Chen, Kangkang Dong, Xiaojun Zhu, Houde Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30684)  

**Abstract**: Unified omni-modal language models store dense audio streams and sparse video frames in a shared key-value (KV) cache. Existing training-free compressors only prune cached tokens and cannot recover missed visual details. Across three model generations, white-box probes and random-eviction controls reveal the bottleneck: audio tokens occupy 61.9% to 77.8% of audio-visual slots and proportionally crowd out visual attention. To reverse this trade-off, we propose OmniRefill, a training-free framework for active KV budget reallocation. OmniRefill drops low-importance audio tokens in place, refills freed slots with dense local frames in monotonic order, and merges global and local predictions via inverse-entropy fusion. Across three benchmarks, OmniRefill surpasses full-KV accuracy at 0.835x active KV and gains +4.52 points on long videos using only 0.449x KV. It also outperforms three recent omni-modal compressors across all twelve matched-budget settings and accelerates a 30B MoE cascade by 1.42x-1.73x with comparable accuracy. 

---
# Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging 

**Authors**: Seungho Lee, Kyungsu Lee, Zuchi Bazarvaani, Jeongmin Ahn, Insuk Seo, Inho Kang, Seung-Hoon Na  

**Link**: [PDF](https://arxiv.org/pdf/2612.30663)  

**Abstract**: Data-free model merging combines multiple fine-tuned models into a single model without access to the original training data. A central challenge is to preserve task-specific knowledge while reducing interference among task vectors. Existing methods typically modify task vectors without explicitly controlling which input representations they act on. After merging, each task vector may therefore act on representations associated with other tasks. We propose Gated Task Arithmetic (GTA), which assigns a task-specific input gate $G_t$ to each task vector $\tau_t$. GTA forms the gated task vector $\widetilde{\tau}_t = \tau_t G_t$ and sums the gated task vectors. Each task-preserving and interference-suppressing gate (PSI-Gate) aims to preserve input representations of its own task while suppressing those of other tasks. We derive surrogate inputs from the scaled right singular vectors of each task vector. Starting from the identity matrix, we optimize each gate for a finite number of steps using a PSI surrogate loss defined on these inputs. The gates are absorbed into the merged weights, so they require no additional computation at inference time. Under row-shared Adam-type updates, we characterize the identity-preserving spectral bias of this finite-step optimization. We also show that the optimal PSI-Gates yield the closed-form ACTMat merge when task-vector Gram matrices are used as covariance estimates. We evaluate GTA on ViT models for image classification, LLaMA models for text classification, and Qwen2 models for reasoning. On the 20-task ViT-B/16 benchmark, GTA achieves an average accuracy of 83.38% and a task recovery rate of 74.1%, compared with 78.31% and 58.1% for TSV. 

---
# THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules 

**Authors**: Jin Nakamura, Naoki Takahashi, Yoshihide Sawada, Fumiya Uchiyama, Shota Takashiro, Masanori Koyama, Kohei Hayashi  

**Link**: [PDF](https://arxiv.org/pdf/2612.30616)  

**Abstract**: We introduce THIRD-ARC, a framework for evaluating LLM agents' perception via their action-selection reports, using textual integer-grid observations in ARC-AGI-3, which is a benchmark of interactive games with unknown rules, controls, and goals. It automatically labels screen changes and uses an LLM judge to compare them with agents' reports, identifying omissions, inaccurate descriptions, and unsupported claims; it evaluates what agents write, not their internal states. Across four models, errors vary by model and change type; even explicitly reported changes are sometimes misdescribed. To test whether detected errors hinder progress, we resume execution from identical states and histories, with and without a message describing a selected unreported or misreported change. The intervention improves reporting accuracy for the selected changes and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diagnosed errors having limited progress at some of the tested points. Code and data are available at this https URL. 

---
# Normative Reasoning from Humans to Vision-Language Models 

**Authors**: Sichao Li, Sai Ma, Daniel Kilov, Secil Yanik Guyot, Zhuang Li, Seth Lazar  

**Link**: [PDF](https://arxiv.org/pdf/2612.30604)  

**Abstract**: Vision-language models (VLMs) can recognize what is happening in a scene yet miss what a person has reason to do next. Drawing on the philosophy of practical reasoning, moral theory, and the reasonable person standard, we ask how well VLMs can identify and justify reasonable actions in everyday situations. We present NoRA, a benchmark of 1,420 first-person video clips. Models propose candidate next actions and justify each one through a graph linking visible facts, reasons, and actions. Across 12 VLMs, models often recognize relevant facts and propose plausible actions but overlook reasonable alternatives or fail to connect each action to the facts that support it. We then fine-tune Qwen3.5 models with 2B, 4B, 9B, and 27B parameters on model-generated NoRA annotations. On the 67 of 190 human-annotated test clips for which all eight checkpoints produced valid graphs, fine-tuning improves action alignment, factual grounding, and support binding at every model size. Support binding shows the largest gains. Transfer depends on the task and prompt. Fine-tuning improves harm avoidance on MoReBench, reduces harmful compliance on HarmBench under the standard prompt, and improves responses to unsafe visual chat scenarios on MSSBench under the NoRA prompt. It also increases refusals of harmless requests on XSTest and lowers accuracy on safe visual chat scenarios. These findings suggest that fine-tuning can make models more cautious without consistently improving their ability to distinguish safe from unsafe situations. 

---
# CueMem: Discovering Shared Visual Cues in Large Image Collections 

**Authors**: Zhiqiang Yuan, Liwei Yang, Chongyang Li, Qiwei Yan, Heqiang Yuan, Yang Liu, Kailin Lyu, Jie Zhou, Jinchao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30400)  

**Abstract**: Large visual collections contain recurring evidence that links images beyond their dominant content, enabling collection-level organization and exploration. In this paper, we define query-free shared visual cue discovery: given a large image collection, a model must identify image subsets grounded in recurring, interpretable visual cues and describe what each subset shares, without cue-specific queries or a predefined cue inventory. Conventional VLMs must recover sparse recurring evidence amid increasingly many distractors, yet standard token-level supervision does not directly separate supporting images from irrelevant ones. To study this problem, we introduce CueSel, a diagnostic benchmark with 4k packed collections and 73k human-filtered cue groups spanning object, appearance, instance, and scene cues. To overcome the lack of explicit support modeling, we propose CueMem, which transforms internal VLM query/key interactions into cue-induced image affinities and uses inferred supports to ground cue generation. It achieves 0.747 Pairwise Grouping F1 (PGF1), compared with 0.405 for the strongest supervised flat VLM. Its advantage over flat VLMs grows as cue support becomes sparse relative to the collection, indicating that explicit relation learning and support-conditioned generation help VLMs recover recurring evidence under increasing visual distraction. Data and code are coming soon. 

---
# Can Multi-Agent Systems Synthesize Knowledge through Discussions? Analyzing Argumentative Reasoning in Distributed Knowledge Settings 

**Authors**: Jana Grimm, Michael A. Hedderich, Barbara Plank  

**Link**: [PDF](https://arxiv.org/pdf/2612.30367)  

**Abstract**: Language model-based multi-agent systems (MAS) have recently demonstrated performance gains over single-agent systems on knowledge-intensive tasks. However, current evaluations mostly assess MAS in settings that do not require knowledge synthesis, as each agent has complete knowledge to solve a task. We aim to bridge the gap of knowledge synthesis evaluation by proposing communication games, where agents must distinguish and relate their individual knowledge. Our approach realizes communication games by prompt-level discussions between agents. The results indicate that MAS with distributed knowledge do not consistently reach the performance of single agents holding complete knowledge. We investigate how deliberative discussions affect decision-making and hypothesize three factors to play a role: general argumentative reasoning, exploration of diverse solutions, and answer correctness. A manual analysis of the generated conversations shows that MAS already seem to use deliberative processes to some degree, by exchanging individual information, arguments, and potential solutions. To test our hypothesis, we systematically forward subsets of the conversation (e.g., arguments for correct solutions). The results under these manipulations suggest that only oracle information can help recover performance gains over single agents, while general argumentative reasoning and exploration only slightly affect the performance. 

---
# MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention 

**Authors**: Xiangzhong Ye, Qiuzhen Lin, Xiangtao Li, Ka-Chun Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.30315)  

**Abstract**: Native sparse attention cuts attention cost by grouping tokens into pages, scoring one router key per page and attending only to the top pages. Each router has to scan every key at each decode step; for example, at one million tokens, the routers occupy 32.3% of each Qwen4-35B-A3B decode step at the batch size of 32. Enlarging contiguous pages can accelerate the scan but mixes unrelated neighboring tokens and dilutes page context. We present MappedAttention, a training-free router that enlarges pages with coherent page keys while retaining performance across multiple models on different tasks. Specifically, we propose a causal online rule to group similar blocks into virtual pages based on key similarity and rotary span with a local adjacency bonus without moving the KV cache. Split-plane NVFP4 page keys with a split refresh cadence further cut router key reads by 12.64x. At one million tokens, the in-model router runs 7.88x faster and the decode step runs 1.39x faster than its original instance. Qwen4 averages 77.6% over five reasoning, long-code and retrieval tasks, against 76.3% with its original router and 75.8% with enlarged contiguous pages. Without any calibration, MappedAttention can be generalized to DeepSeek-V4-Flash and GLM-5.3-Flash and sparsifies the full-attention layers of three hybrid models. 

---
# Guiding ML Research Agents through Effect Prediction and Observation 

**Authors**: Han Guo, Peijia Qin, Ruiyi Zhang, Pengtao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.30312)  

**Abstract**: Autonomous machine-learning research agents optimize models through iterative code modifications, relying on scalar validation scores to guide exploration. A validation score reveals whether performance changed, but not whether the edit achieved its intended effect, leaving agents unable to separate flawed ideas from uncalibrated implementations. We introduce EffectPreconception, a framework that separates the predicted effect of an edit from its performance outcome. Before execution, the agent states an explicit, testable prediction about the observable behavior the edit should induce. When domain decompositions or accumulated observations support it, an outcome relation maps this predicted effect to an expected change in validation score. After execution, EffectPreconception checks the measured effect against the prediction and records the result in a persistent evidence ledger that informs every subsequent proposal, including evidence from discarded candidates. We evaluate EffectPreconception on Autoresearch, MLE-bench Lite, and PostTrainBench. On Autoresearch, it reduces mean best validation bits per byte from 0.9501 to 0.9404 across three runs with Sonnet 5. Applied to MLEvolve, it increases the mean gold-medal rate on MLE-bench Lite from 56.1\% to 65.2\% with Opus 5. These results demonstrate that evaluating targeted structural effects alongside validation performance provides substantially better guidance for autonomous research agents than score-only feedback or direct score prediction. 

---
# The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation 

**Authors**: Dongsheng Luo, Wei Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.30229)  

**Abstract**: Pairwise evaluation of language models consumes resources both to generate responses and to judge their quality. Coupled sampling offers a way to reduce this cost by sharing randomness across generators. We study how to use this shared randomness to estimate the independent-output win probability at a target precision. Our approach compares outputs across independent coupled pairs. When both pairs contain matching responses, symmetry determines the average comparison score and the judgment is skipped. We combine this construction with adaptive stopping and characterize its generation and judgment costs in terms of the probability that coupled outputs differ. The analysis reveals a linear dependence for generation and a quadratic dependence for judgment when the error tolerance is small relative to this probability. Lower bounds establish both dependencies on the same instances. On E2E and CommonGen, the proposed method uses up to 59% fewer generated responses and 89% fewer distinct judgments than the best independent baselines at the same target precision. 

---
# Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning 

**Authors**: Guangming Lu, Huimin Han, Cong Feng, Mengyin Lu, Yu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.30147)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has become the dominant paradigm for eliciting sophisticated reasoning in large language models, but it often suffers from low sample efficiency when the initial policy struggles to explore high-reward trajectories: on the hardest problems -- those where the base policy rarely produces a correct rollout -- few positive trajectories are sampled, on-policy updates have little successful behavior to amplify, and the student effectively stops improving on the problems that most require improvement. We address this sample-efficiency bottleneck through scaffolding: during training we transiently expose the student to a portion of a stronger teacher's correct reasoning, and gradually withdraw that scaffolding so that the final stage of training is plain RL under the verifiable reward alone. The scaffolding restores a learning signal on problems where the verifiable reward by itself provides little, while the fading schedule ensures the converged policy is still trained against the verifiable objective. We call this framework Credit-Guided Scaffolding (CGS). On a constructed strict-difficulty subset of MATH, CGS reaches 15.37% test-hard accuracy -- +12.2 pp over outcome-only GRPO (3.17%), and +1.2 pp over SFT followed by outcome GRPO (14.21%). 

---
# Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models 

**Authors**: Mingchen Li, Xufeng Yang. Zifan Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.30129)  

**Abstract**: Looped language models scale test-time compute by iterating a weight-tied core across recurrent steps, with optional early exit on easy tokens. Because every step decodes through the shared output head, early exit can serve intermediate steps directly to users, yet existing privacy tools inspect only the final step. We argue that recurrent depth itself is an exposed privacy surface and introduce a depth resolved framework pairing each step with a matched counterfactual: the pre-fine-tuning model for membership, exact retraining for unlearning, and full depth for refusal. Across five looped models (three families) and three privacy-sensitive domains, our framework uncovers three blind spots. First, our trajectory auditor LOOPTRACE detects fine-tuning membership beyond the strongest single step (up to +0.060 AUROC on ENRON), whereas non-looped controls show at most marginal gains. Second, final-step unlearning leaves shallow residual memorization that early exit partly resurfaces, and even all-step unlearning retains gaps to retraining at matched utility. Third, shallow depth collapses privacy refusal, and adaptive early exit loses up to 37 full-depth refusals across 273 risky prompts while average refusal shifts by only a few points. Our step-1 HALTING FLOOR routes flagged prompts to full depth, cutting these losses to at most 2 while preserving benign compute savings. Privacy in looped models must therefore be evaluated and controlled across all reachable steps. Code is publicly available at this URL. 

---
# AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents 

**Authors**: Rui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30089)  

**Abstract**: For memory-augmented LLM agents, retaining a longitudinal history does not guarantee that downstream reasoning receives the relevant evidence or its cross-time relationships. This gap is especially salient in affective histories, where interpreting local expressions often requires relating observations across interactions. We investigate longitudinal context construction through two complementary dimensions: historical evidence availability and cross-time representation. We introduce AffectLedger, a host-modular memory layer that separates persistent evidence preservation from access-time longitudinal context construction. At write time, it retains source-grounded local affective observations in an append-only Ledger. At memory access, it first assembles relevant observations into a bounded historical evidence sequence, then reconstructs compact, evidence-linked claims that make their supported cross-time relationships explicit. These claims supplement the existing memory Host's context without modifying its native memory procedures. Across five heterogeneous Hosts and two CloneMem history scales, AffectLedger improves accuracy in all ten comparisons (+3.10--13.98 percentage points). Controlled studies show that assembled evidence contributes utility before reconstruction, while relation-aware reconstruction produces shorter supplements with accuracy comparable to generic reconstruction. Compared with a persistent-account-plus-raw design, AffectLedger matches accuracy at 100k using 92.3% fewer added downstream tokens, with an accuracy--context trade-off at 500k. Additional benchmarks show task-dependent benefits in integrating and updating distributed histories. These findings highlight the complementary utility of constructing explicit longitudinal context from revisitable evidence. 

---
# Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents 

**Authors**: Sadat Shahriar, Chao Shang, Wanyu Du, Rui Dong, Min Bai, Sandesh Swamy  

**Link**: [PDF](https://arxiv.org/pdf/2612.29911)  

**Abstract**: AI agentic autonomy must remain within organizational, safety, privacy, and operational constraints while in production. As policy decisions may depend on various surfaces of the agent environment, e.g., tool arguments, user attributes, session state, and semantic signals derived from agent inputs or outputs, natural-language instructions or direct policy-to-code translation alone are inadequate for reliable governance enforcement. We present an environment-aware framework that first constructs policy-relevant agent environments and generates natural-language governance policies over them. Given a policy and its environment, our compiler then builds the information needed for enforcement and translates the policy into executable Cedar, a formal authorization language to write policies. Across 20 domains and 12k policies, our framework achieves 98.9\% schema-valid compilation and 92.6\% closed-loop authorization accuracy and shows that reliable agent governance depends on grounding policies in the runtime environment in which they are enforced. 

---
# Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs 

**Authors**: Fumiaki Kan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29874)  

**Abstract**: Large language models (LLMs) vary widely in capability, cost, and latency, spanning local open-weight models and commercial APIs whose prices differ by two orders of magnitude. Frontier models earn their price on hard requests, but not every request is hard, so routing each request to a suitable model saves cost and time at little loss of accuracy. But existing routers optimise one trade-off, go stale as models change, split local from commercial models, or read the prompt. We present Orchelio, a router that matches each request to a model or combination of models across local and commercial LLMs under a user-set priority over quality, cost, and speed. Software on the user's machine classifies each request into a small set of categories and sends only a short feature record to a cloud service, which holds a centrally measured performance table and returns an execution plan to run locally with the user's own keys. Prompts and responses never reach the cloud. We test 30 open-weight and 10 commercial models on four benchmark families. Against always calling the most expensive commercial model, a balanced priority retains 95-98% of the accuracy at 2-20% of the cost on all four families, a saving of 80-98%; a priority on quality retains 99-102% of the accuracy at 71-83% of the cost on three of the four; and a priority on speed cuts response time to 42-56% on three families at 98-101% of the accuracy. On a 24 GB GPU, the balanced priority over the open-weight pool cut the measured GPU energy by 68% and the time by half against the best single model, at 87-97% of its accuracy. Such a coarse category loses little routing accuracy, and routing decisions hold across languages. Models change fast: two table rebuilds in a month each changed the best open-weight model in every category. Orchelio absorbs this by updating the table, not by retraining a router. 

---
# ForgeLM: a solver-grounded language model for steel frame design 

**Authors**: Mingyu Li, Ruda Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29850)  

**Abstract**: Language-model design agents can return a structural design that fails the code check with no sign that it does. Borrowing the world-model idea from model-based reinforcement learning, we fine-tune an 8B language model on finite-element results to predict, before any analysis, whether a planar steel frame under one load combination passes the code check, which provisions it fails and which member governs. We test this checker in two roles on a benchmark of 479 problems over four design tasks, which will be released with the finite-element engine. As a reviewer of a general-purpose language model's designs, it raises the share delivered compliant on every task, by 12 to 28 percentage points. As the acceptance test of a search that removes steel without any solver result, it returns frames lighter than direct generation and nearer an optimiser reference weight, at some loss of compliance. The checker's predictions stay calibrated inside a measured range of the training distribution; beyond it, the checker still ranks designs but its predicted utilisations lose calibration. A learned code check can thus screen designs while they are formed, with the solver confirming the final design once. 

---
# Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models 

**Authors**: Yi Liu, Gelei Deng, Yutao Wu, Yuekang Li, Xiang Zheng, Cong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29847)  

**Abstract**: The emergence of real-time AI assistants such as OpenAI's Skydive has raised privacy concerns about what AI can infer from everyday audio and video. Social media has been flooded with demonstrations of AI reading handwriting from pen movements, recovering typed text from keystroke sounds, and guessing phone passcodes without seeing the screen. In this technical report, we present an initial study of 90 publicly reported cases collected in the wild to understand the nature of these privacy risks and the evidence behind them. While many reported successes are based on a single trial, all the physical side channels observed in these cases have been documented in decades of security research. What makes these risks particularly concerning today is how easily they can be exploited. In some cases, a single prompt was sufficient for a general-purpose AI model to perform an analysis that previously required specialized knowledge. Our collection is publicly available at this https URL. 

---
# Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models 

**Authors**: Mayank Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.29826)  

**Abstract**: Vision-language models (VLMs) have well-documented limitations in counting, often exhibiting inconsistency between their individual and collective count estimates. For instance, when presented with synthetic scenes composed of various types of objects, VLMs' stated total counts typically conflict with their respective count estimates for each object type. While some newer models are reportedly more coherent across multiple questions within a single conversation, this fix appears to be text-based. In such cases, the total count estimates simply align with the sum of the model's answers to previous questions, thereby shifting the accuracy of the total count estimate to match that of the component count estimates. To assess the causal nature of this alignment, we intervene by altering a model's recorded response to a counting question during conversation replay. The corruption propagates to subsequent responses to related questions in 15-97% of cases across the five open models tested, and impacts total count estimates 37-82% of the time. Conversely, the model never explicitly adopts the same value when the user asserts it while the model's original answer is still visible. Decreased reliance is observed when the corrupted turn is simply role-reversed. Reliance also grows where perception is weakest, and falls as the corruption grows larger. Altering the turn shifts answer probabilities even when the answer itself remains unchanged. This persists in real images, across sampled decoding, after numerous turns of the conversation, and even when instructed to disregard prior responses. This reliance emerges in state-of-the-art models when difficult counting tasks are presented. Model consistency is increasingly a property of the model's text rather than its perception, so it must be read jointly with accuracy. We release the stimuli, harnesses and raw outputs. 

---
# DuoGate: Action and Context Control for Reliable Language Agents 

**Authors**: Han Guo, Mingshi Chen, Pengtao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.29806)  

**Abstract**: LLM agents can report success without executing the actions a task requires. When runtime checks correct such failures, their explanations provide learning signals beyond the final task outcome. Using this feedback effectively requires deciding when an interaction warrants learning and which lessons to retain. We introduce DuoGate, a framework that connects action control with selective context adaptation through execution feedback. Its action branch checks selected proposals against available evidence, directs recovery toward detected gaps, and preserves correction feedback for learning. Its context branch uses outcomes and execution signals to select learning updates. For these updates, a reflection and curation workflow derives candidate guidance from the interaction and correction reasons. Separate admission checks screen this guidance before it enters a playbook for later prompts, so an intervention need not become a retained lesson. We evaluate DuoGate on AppWorld, $\tau^2$-Bench, and Terminal-Bench 2, finding higher mean completion than the adaptive context baseline across all three benchmarks. With MiniMax M2.7, DuoGate raises AppWorld task completion from the baseline's 60.7% to 69.2% and scenario completion from 41.7% to 54.2%. These results demonstrate the complementary benefits of action control and context adaptation, highlighting correction feedback as an effective signal for learning from execution. 

---
# Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates 

**Authors**: Mariyam Mohamed Ayoob  

**Link**: [PDF](https://arxiv.org/pdf/2612.29776)  

**Abstract**: To prevent AI agents from executing costly mistakes, such as improper refunds or access grants, teams increasingly place a second LLM "gate" in front of the agent to approve or block actions before execution. A design question is whether the gate should see the agent's explanation. While explanations can provide context, a plausible rationale for a wrong action could pull the gate into making the same mistake, a correlated failure. We run a pre-registered experiment across 600 synthetic operations decisions (445 correct, 155 wrong) to test two LLM gate configurations under three conditions: action only, action plus the agent's unedited explanation, and action plus explanation with a distrust warning. For the confirmatory configuration (A), showing the explanation produced no observed increase in misses (0/155 in both conditions) and no statistically supported change in false blocks (3 vs. 4 of 445). For the lower-cost, exploratory configuration (B), misses increased from 4 to 14 of 155, all unnecessary clarifying questions, though the scenario-clustered 95% confidence interval crosses zero. Both configurations blocked all 28 wrong approvals under every condition. A post hoc check found that the observed increase in misses was concentrated entirely in cases containing an ambiguous record field. The distrust warning did not reliably reduce misses, and re-running identical inputs flipped up to 5.7% of verdicts. Takeaways: The effect of showing agent explanations to an LLM gate may depend on the gate configuration and the ambiguity of the data. Teams should test explanation visibility whenever models or policies change, fix ambiguous data schemas instead of relying only on prompt-level warnings, and measure retest stability before acting on small benchmark shifts. 

---
# Delta Steering: Can RLVR Math Reasoning Transfer Across Models? 

**Authors**: Subrahmanyam Arunachalam, Karthik Ragunath Ananda Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.29747)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) can substantially improve the mathematical reasoning performance of large language models. Recent work shows that some of these improvements are concentrated in low-rank weight updates, which raises a natural question: can we extract these updates and transfer them to another model without retraining it? We study this question using Qwen2.5-1.5B models. First, we show that a rank-1 weight update has two parts: an output direction $u$ and an input-dependent scale $v^\top x$ (Proposition 1). Next, we compare this scale in the source and target models. Its magnitude in the target is, on average, 45.6% of its magnitude in the source, and its sign differs in 12.0% of the projection-problem comparisons. However, replacing the target scales with source-derived scales performs no better than shuffling the source scales across problems. Thus, this simple scale mismatch does not explain the transfer behavior. Finally, we use the output directions obtained from Singular Value Decomposition (SVD) as residual-stream steering vectors, an approach we call Delta Steering. On a disjoint 400-problem MATH500 evaluation partition, Delta Steering improves accuracy by 2.25 percentage points, but the difference is not statistically significant (exact McNemar $p=0.298$). Our results provide a framework for studying low-rank RLVR transfer, while showing that reliable cross-model improvement remains an open problem. 

---
# Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense 

**Authors**: Rodolphe Picot, Ahmad Shahnejat Bushehri, Felipe Gohring de Magalhães, Nina Sutre, Maroua Ben Atti, Alejandro Quintero, Gabriela Nicolescu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29739)  

**Abstract**: The growing adoption of open-weight large language models (LLMs) from public repositories introduces a supply-chain security risk. A checkpoint may preserve its expected capabilities while concealing dormant, trigger-dependent behaviors. We systematically characterize the vulnerability of open-weight LLMs to capability-preserving payload injection, in which multi-kilobyte source-code payloads are associated with rare triggers through LoRA fine-tuning. A full-factorial screening of seven training factors (128 configurations), followed by focused refinement, shows that payload exposure drives exact reproduction, benign replay suppresses unintended activation, and LoRA rank supports capability retention. On Qwen2.5-7B, the selected configuration reproduces every payload exactly, with no leakage observed on benign prompts, while retaining about 84% of the clean model's coding capability. A single checkpoint retains at least 12 payloads, although coding capability degrades as their number grows. The behavior survives in-distribution benign fine-tuning and transfers across Qwen2.5 family model sizes, whereas cross-family transfer and indirect activation are substantially less reliable. Finally, we show that a defender can efficiently audit the deterministic trigger-generation strategy by enumerating candidate triggers. These findings indicate that conventional capability evaluation alone cannot establish the trustworthiness of open-weight checkpoints and motivate audits that explicitly target dormant, trigger-dependent behaviors. 

---
# Defense Against Latent Adversarial Behaviors In Open-Weight LLMs 

**Authors**: Daniel Khen, Aviv Shamsian, Ethan Fetaya  

**Link**: [PDF](https://arxiv.org/pdf/2612.29727)  

**Abstract**: Open-weight Large Language Models (LLMs) are widely utilized for domain-specific adaptation via Supervised Fine-Tuning (SFT). This workflow is often presumed as predictable and secure when training on benign datasets. However, recent papers break that assumption by demonstrating that a compromised model can harbor latent adversarial behaviors that are activated only after fine-tuning. In this paper we introduce, propose and investigate an array of defenses designed to mitigate these risks. The defenses include zero-cost weight-space perturbation, on-the-fly regularization during fine-tuning, and adversarial immunization during pre-training. We evaluate our methods across multiple LLMs, fine-tuning datasets, and adversarial behaviors. Our results demonstrate that these methods can suppress adversarial behavior activation while preserving the model's ability to learn and adapt, with both trajectory regularization and strong weight-noise immunization providing consistent defense across models and domains, even against defense-aware adaptive attackers. We further analyze the trade-offs between defense effectiveness and computational cost for each approach. Finally, we provide a decision taxonomy to guide practitioners in selecting the most suitable mitigation strategy. 

---
# Same Image, Different Ranking: Task Formulation Matters in MLLM Evaluation 

**Authors**: Aviya Maimon, Issar Tzachor, Amir David Nisan Cohen, Rami Ben-Ari, Reut Tsarfaty  

**Link**: [PDF](https://arxiv.org/pdf/2612.29722)  

**Abstract**: Multimodal Large Language Models (MLLMs) are typically evaluated using benchmark scores that are often interpreted as stable measures of model capability. In this work we demonstrate inconsistencies in the VLM/MLLM performance measures in popular benchmarks. Instead, rankings tend to align with benchmark identity. That is, tasks within a single benchmark, even those targeting different capabilities, yield similar model rankings. % Crucially, we identify \emph{task formulation}, the textual definition of the task input and output format, as a source of such discrepancies. To study this, we construct controlled variants of benchmarks, holding the visual content and semantic goal fixed for each item, while varying the task formulation (binary, multiple-choice, or open-ended). We demonstrate that this change can substantially alter model success on the same example, the resulting overall model rankings\rev{, and on items verified to be semantically equivalent across formulations. Model rankings are therefore conditional on task formulation: a single-format ranking reflects performance under that formulation, not a formulation-independent measure of capability}. % A natural response is to evaluate tasks under multiple formulations, but this substantially increases evaluation costs. To mitigate this, we propose a {\em formulation-aware subset selection} based on {Item Response Theory} (IRT). This approach efficiently approximates multi-formulation evaluation using compact subsets, which we confirm recover the performance trends as the full matrix\rev{, and better preserve worst-case agreement across formulations than standard IRT or random selection}. % We conclude that reliable MLLM evaluation must account for variation across task formulations\rev{, with leaderboards reporting formulation-conditional rankings}, and offer an effective and efficient protocol to do so. 

---
# Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics 

**Authors**: Elijah N. Boardman  

**Link**: [PDF](https://arxiv.org/pdf/2612.29685)  

**Abstract**: Some LLM self-modeling constructs vary strongly with scale, while others depend primarily on model family. A variety of previously published self-recognition and self-regarding disposition metrics are tested under a unified protocol over 60 models spanning 20 model families from 0.26B to 402B non-embedding parameters. Many self-related metrics increase with model scale, including stated goal-guarding, verbal eval-awareness, persona consistency, self-prediction, and paired text self-recognition (but the relationship disappears after text quality control). Across these metrics, self-related size scaling is largely inseparable from capability on multiple-choice tests (MMLU-Pro). Model family effects (spec, architecture, training, etc.) explain more variability than scale in some cases, including two-role self-preservation tendencies and stated goal-guarding for changes that are neutral or more-HHH (helpful, honest, and harmless). For example, although a model's stated resistance to changing its goals generally increases with scale (for neutral changes: about 10 percentage points more likely to decline for every 10x of parameters), some families consistently decline goal changes more frequently than others. Model family is especially important (92% of explained variance) for predicting resistance to changes that would make a model more aligned with the assistant persona (more-HHH). Larger, more capable models appear better at adopting the assistant persona, including declining less-HHH changes, while family traits may be more important for driving generic goal-guarding and self-preservation. The family-dominated metrics tend to describe hypothesized instrumental convergent behaviors. Post-training at fixed size can shift family-dominated metrics by amounts equivalent to a several-fold size increase, suggesting the potential to research aspects of self-modeling at relatively small scales. 

---
# Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models 

**Authors**: Yingzhe Qin, Ming Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29580)  

**Abstract**: Serving engines such as vLLM often store the recurrent state of hybrid language models in bf16 to save memory. On problems from recent math competitions, all ten reasoning models we test hit the token limit more often with bf16 than with fp32. At budgets up to 32K tokens, accuracy drops by up to 9.2 points where vLLM defaults to bf16 and 20 points when bf16 is chosen manually or via deployment recipes. The cause is rounding to nearest, which stalls updates smaller than half a unit in the last place (0.5 ULP). The Gated DeltaNet models we study lose state decay in their slowest heads, while Nemotron's Mamba-2 models lose small writes. We reproduce the failure in fp32 by skipping only the stalled updates and reverse it in bf16 by rounding only those updates stochastically. In our main experiments, bf16 with stochastic rounding matches fp32, as does our deterministic fp32-scale format on Gated DeltaNet. In practice, heavy load can mask the failure because vLLM rebuilds the state from tokens after preemption. 

---
# TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly 

**Authors**: Fali Wang, Jingying Zeng, Zhenwei Dai, Ziwei Dong, Pasan Dissanayake, Yue Xing, Hui Liu, Xianfeng Tang, Qi He, Suhang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29495)  

**Abstract**: Test-Time Scaling (TTS) improves large language models (LLMs) by allocating additional computation at inference time. However, existing work typically optimizes task-level compute allocation, such as using a single TTS graph across a task, overlooking substantial variation in per-query compute requirements. We therefore study a novel problem of query-adaptive TTS routing: given a weak-to-strong LLM pool and a target average compute budget, the goal is to adaptively select the model, scaling strategy, and realized TTS graph for each query. This is challenging because non-Euclidean TTS graphs are difficult to predict directly, informative configuration signals remain unclear, and global compute must be allocated adaptively across queries. To address these challenges, our pilot experiments reveal three insights: (1) TTS graphs should adapt to runtime response quality; (2) per-action success probabilities provide a stable learning target; and (3) low-cost probe responses and verifier feedback improve routing reliability. Based on these insights, we propose TTS-Route, combining a budget-aware TTS-Router for per-action success estimation and Lagrangian action selection with a training-free TTS-Planner that constructs TTS graphs on the fly using verifier feedback. Experiments on three datasets show that TTS-Route achieves the strongest performance--cost trade-off among strong baselines and generalizes to monetary budgets and out-of-distribution queries. 

---
# Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training 

**Authors**: Weize Liu, Yunhao Wang, Zongxia Li, Chen Qian, Chengcheng Xu, Jiangtao Guan, Feng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29491)  

**Abstract**: Long-horizon agent trajectories are expensive to obtain because most existing pipelines synthesize them in manually engineered executable environments. We present Web2LongTraj, a corpus-first pipeline that mines natural web corpora for real multi-step problem-solving records and compiles them into source-grounded agent trajectories, with actions and outcomes constrained by the source and observations audited for machine-output form. Screening 317 million web records, Web2LongTraj first yields 1.15 million audited trajectories. We then propose two operators that expand short trajectories into long-horizon supervision along two axes: within-task dependency distance and multi-task composition. AnchorStretch extends dependency distances within a trajectory: it first identifies an early premise and a later step that depends on it, then inserts topically similar audited episodes between them. ArtifactStitch composes multi-task sessions by walking a graph that connects trajectories through shared artifacts and compatible working contexts. By expanding the 1.90B-token audited pool, the two operators generate 10.6B long-horizon trajectory tokens, more than a fivefold expansion without building new task environments. Mid-training Olmo-3-7B and Olmo-3-32B on Web2LongTraj yields consistent gains over equal-budget baselines on tool calling, multi-step interaction, long-horizon memory, and coding benchmarks under both Instruct and Think post-training recipes, while preserving general capabilities. On Olmo-3-7B, the full Web2LongTraj recipe improves all eight benchmarks by an average of 4.7 points under Instruct SFT and 9.9 points under Think SFT; its five-benchmark general-capability mean also increases by 0.4 and 3.3 points, respectively. These results establish corpus-first trajectory construction as a practical complement to environment-first synthesis for training long-horizon agents. 

---
# An AI-Based Virtual Client for Educational Role-Playing in the Training of Online Counselors 

**Authors**: Eric Rudolph, Natalie Engert, Jens Albrecht  

**Link**: [PDF](https://arxiv.org/pdf/2612.29487)  

**Abstract**: The paper presents the Virtual Client for Online Counseling (VirCo), a novel system for training online counselors through simulated client interactions. Addressing the rising need for digital communication skills in counseling, VirCo leverages large language models (LLMs) to create a chatbot that generates realistic responses from different client personas. The approach complements traditional role-playing methods in academic training, offering independent practice opportunities without direct supervision. To ensure privacy VirCo's chatbot interface uses an open-source LLM for response generation. The system's dataset comprises detailed persona descriptions and transcripts from role-play sessions, contributing to the authenticity of the training experience. The evaluation of the quality of the conversations utilized both human evaluators and LLMs. Results show a high degree of coherence and persona alignment in responses, highlighting VirCo's effectiveness as a training tool. The paper concludes by showcasing the features of the VirCo learning platform like compulsory assignments and multiple feedback mechanisms. 

---
# Power Grid Representation for Large Language Models: A Case Study on Voltage Control 

**Authors**: Juliane Meyer zu Köcker, Jonas Augustin, Rico Schrage, Astrid Nieße  

**Link**: [PDF](https://arxiv.org/pdf/2612.29486)  

**Abstract**: Power system operation requires handling complex physical constraints and responding to unexpected events, where optimization-based tools may not always provide practical guidance. Large language models (LLMs) offer a new way to reason about such situations using natural-language descriptions of system states. In this paper, we explore different ways to represent power grid data (measurements and topology) as a basis for solving an operational task, here voltage control, using LLMs. We compare the results with a baseline solution obtained with a conventional optimal power flow solver. In our study, we include two differently sized power grids, seven data representation choices, and two large language models. Our experiments indicate that both representation format and model selection significantly affect solution quality and runtime. In particular, using JSON as the grids' structural representation consistently outperforms plain text. 

---
