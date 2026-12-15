# Silent Completion: What Language Models Do with Unstated Physical Premises 

**Authors**: Arkan Kautsar, Shibo Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22952)  

**Abstract**: Physics problems often leave standard idealisations unstated, such as a frictionless ramp or a uniform rod, and a solver can match the reference key simply by filling in the usual convention. Final-answer grading cannot see that choice. We study this silent completion across four frontier language models by pairing each physics problem with two single-edit versions: one that deletes a physical premise and one that injects a physical contradiction. Across all four models, solvers catch nearly every contradiction yet leave deleted premises largely unflagged, even on open gaps that textbook conventions do not settle. Asking solvers to compare two explicit readings restores gap flagging without raising false alarms, and flagging drops away when the alternative reading does not change the physical answer. Asking models to state their assumptions before solving has a different effect: it makes the adopted premise visible in worked solutions far more often, yet raises false alarms on intact problems and does not improve gap detection. Recording assumption disclosure and gap flags alongside accuracy lets physics benchmarks see which physical choices a model makes, instead of grading only whether it shares an unstated convention. 

---
# The Metacognitive Anatomy of Multi-Turn Failures in LLMs 

**Authors**: Gabrielle Kaili-May Liu, Ben Bogin, Shawn Xu, Dror Marcus, Shruthi Prabhakara, Avinatan Hassidim, Yossi Matias, Arman Cohan, Alon Jacovi, Mohit Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.22939)  

**Abstract**: Multi-turn (MT) interactions are central to real-world LLM deployment, yet leading models continue to exhibit MT failures such as loss of context, self-contradiction, and failure to adapt. Such failures are increasingly linked to _metacognitive_ deficiencies such as poor calibration or faulty self-assessment of reasoning efficacy. However, how well LLMs monitor their own behavior across turns, and how such monitoring relates to the occurrence of MT failures, remains poorly understood. Existing diagnoses primarily rely on anecdotal or text-based analyses, revealing little about when or why such issues emerge. We present the first systematic study of how behavioral and internal signatures of metacognition and MT failures manifest and co-evolve across conversational trajectories. Adapting from established paradigms in psychology, we elicit 8 types of metacognitive judgments from LLMs in MT contexts, and relate these to models' internal representations and to the onset of specific MT failure modes. Across several models and MT tasks spanning 10+ domains, we find that: (a) LLMs' metacognitive judgments are weak and domain-bound from the very first turn, although the outcomes they concern can be linearly decoded from pre-judgment hidden states. Only a small fraction of this signal lies along directions models verbalize, suggesting a bottleneck in expression rather than an absence of monitoring-relevant information. (b) MT failure modes are likewise linearly decodable within domains, and their verbalizable signatures accumulate across post-failure turns. (c) MT failures can be preceded by degradation of the verbalizable metacognitive signal, though such coupling is failure mode-specific. Together, our findings challenge the sufficiency of behavioral evaluation for understanding MT failures and LLM metacognition, and identify internal geometries that present promising targets for improving both. 

---
# Code-Switching Ability Emerges From Bilingual Pre-Training 

**Authors**: Dries Rooryck, Sara Kangaslahti, Nihal V. Nayak, Wilka Carvalho, David Alvarez-Melis  

**Link**: [PDF](https://arxiv.org/pdf/2612.22901)  

**Abstract**: Bilingual speakers routinely code-switch, alternating between languages within one utterance. Multilingual language models also display the ability to code-switch, despite mixed-language text making up a tiny fraction of their pre-training distribution. How code-switching comes about in language models is not well understood. In this paper, we present the first controlled study of how code-switching emerges in language models during bilingual pre-training. We pre-train English-German bilingual language models on controlled corpora without mixed-language documents, and show that these models can code-switch coherently in outputs and outperform smaller models trained only on code-switched text. We characterize this surprising form of compositional generalization with respect to model size, dataset size, and language imbalance. We find that code-switching performance plateaus more rapidly with more data than with larger model size. Furthermore, more data in a given language consistently improves the performance when switching into that language and has language-dependent effects on switching out of that language. We finally compare bilingual training to introducing code-switched data, which moderately improves modeling ability while allowing models to distinguish human-acceptable code-switching from ablated versions. Overall, these findings provide a comprehensive understanding of how code-switching is learned in language models. 

---
# KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents 

**Authors**: Wenhui Sun, Ming Zhao, Jianhua Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22802)  

**Abstract**: In long-horizon tool-using agents, exploratory reasoning and tool observations typically occupy over two-thirds of resident context, exhausting GPU memory and triggering prefix-cache thrashing in local multi-session serving. While architectural compression and quantization reduce per-token KV footprint, attention caches still grow with trajectory length, and training-free eviction heuristics often inflate model turns and tool calls even when final pass rate appears unchanged. We introduce KV-CHEESE, co-designing proactive learned KV eviction with a low-intrusion sparse serving runtime. A lightweight Dual-Delta controller tracks episode history and committed removals in constant-size recurrent memory, while the runtime preserves logical prefix reuse, continues decoding without re-prefill, and asynchronously reclaims freed physical slots. Across SWE-Bench Pro V2 while evicting roughly 60% of the KV cache, KV-CHEESE matches FULL-KV pass rate with modest trajectory overhead, avoiding most of the extra turns, tool calls, and context growth incurred by training-free eviction heuristics. In multi-turn serving, converting evicted KV directly into reusable capacity without re-prefill raises peak throughput by around 40% over an elastically pooled no-eviction baseline, nearly doubling FULL-KV peak throughput, and delivers nearly $3\times$ higher full-batch solved-task throughput than FULL-KV on Hard-51. 

---
# When Linguistic Annotations Hurt Downstream MT: Causal Evidence from Interlinear Glossed Bribri 

**Authors**: Ernesto Garcia-Estrada, Carlos Escolano, José A. R. Fonollosa  

**Link**: [PDF](https://arxiv.org/pdf/2612.22789)  

**Abstract**: When neural machine translation (MT) models are trained to generate intermediate morphosyntactic glosses before translating extremely low-resource languages, translation quality often fails to improve. Prior work attributes this bottleneck to inaccurate generated analyses, resting on an untested premise: that the model actually conditions on the intermediate gloss rather than producing it post hoc. Using a newly assembled corpus of 13,999 interlinear glossed Bribri items -- a vulnerable Chibchan language -- of which 4,082 are naturally occurring and the remainder rule-generated, we test this premise directly via causal tag perturbations. Standalone gloss supervision teaches a 4B decoder-only model to gloss existing text accurately, with diminishing returns beyond 25% of annotations, but yields no reliable direct translation gain. When trained to generate glosses inline before translating, the model does condition on the gloss in its prefix: single-tag corruptions shift target realizations in 25-43% of decodes (0% for unrelated edits). Crucially, adding standalone gloss supervision more than doubles gloss adherence (66-88% flips) without improving self-generated inline glosses, degrading translation (-1.4 to -2.6 chrF across two seeds). Glossing existing text is annotation, whereas generating an intermediate gloss from the source language is planning; strengthening adherence to an unimproved plan amplifies its errors. 

---
# Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya 

**Authors**: Divyam Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.22788)  

**Abstract**: Hindi speakers write in Devanagari, in Roman script, and in Hinglish code-mixing, but safety alignment is trained mostly in English.
We audit Tiny Aya Global on requests that are semantically matched across five forms and score replies with a three-judge panel validated against human labels.
Attack success is 10.7% in English and 21.4% in Devanagari Hindi, but 82.1% in Roman Hindi and 55.4% in Hinglish.
The model is not simply confused by these requests: asked directly, it separates harmful from benign ones well, its activations encode their harmfulness as strongly as in English, and its English refusal direction is shared across forms.
What fails is the activation of refusal.
We use this gap for an inference-time repair, LATENTGATE: a 12k-parameter probe on the model's own activations detects harmful requests in any form, and only flagged requests are re-answered through the model's English safety behaviour, with refusal-direction steering as a fallback.
On held-out request families, LATENTGATE lowers attack success averaged over the three Hindi forms from 50.0% to 12.8% (-37.2 pp, 95% CI [-50.0,-24.4]) and English from 15.4% to 0%, for a 3.8 pp rise in benign failures, with no change on Global-MMLU or IFEval.
It improves on conditional steering and on LoRA fine-tuning, which needs 2,400 times more trainable parameters to reach similar attack success and doubles benign failures.
Frozen and applied to five unseen Indic languages, it lowers pooled attack success from 28.6% to 5.6%. 

---
# ActiveTool Discovery and Retrieval for LLM Agents: From Relevance toExecution 

**Authors**: Mohammad Asadolahi, Amirfarhad Farhadi, Azadeh Zamanifar, Touraj BaniRostam, Samira Talebi  

**Link**: [PDF](https://arxiv.org/pdf/2612.22756)  

**Abstract**: LLM agents discover tools in large catalogs such as Model Context Protocol (MCP) servers and Agent Skills, where the capabilities needed for execution may be semantically distant from the task description. We study active tool discovery as an acquisition-control problem, separating which capability to seek (target selection) from how to express the retrieval query (query rendering). We identify the Prerequisite Exposure-Selection Gap: when shown the inferred frontier of unmet prerequisites, LLMs given discretion select an on-frontier capability in at most 20% of decisions across the evaluated model families and reasoning-effort settings. Explicit instruction raises this rate to 77% in the main policy comparison. We formulate Execution-Grounded Capability Acquisition (EGCA), in which evolving execution dependencies determine which capability an agent seeks next. ToolDerive implements EGCA by reasoning backward from the goal when typed execution stalls, identifying an unmet input requirement and retrieving a tool that can supply it without a precompiled dependency graph. At fixed execution states and with identical query rendering, execution-derived targets recover more missing tools from reference routes than matched alternatives. In a prespecified intervention, shifting target selection from an LLM given prerequisite information to the dependency model raises PlanBench-XL task completion from 8.3% to 56.7%. In full-system evaluations with a 20-retrieval cap and the official scorer, ToolDerive solves 70.7% of tasks versus 17.3% for BRIA and 13.3% for MCP-Zero. On MCP-Atlas, it reaches 79.7% mean claim coverage versus 40.1% for BRIA and 54.7% for MCP-Zero. 

---
# LLM Code Judging Declines Less Than Code Writing in Low-Resource Programming Languages 

**Authors**: Aayush Neupane, Janak Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.22722)  

**Abstract**: Large language models write much worse code in low-resource programming languages, which have little public code to learn from. We ask whether they also lose the ability to judge code in these languages, that is, to tell a correct program from an incorrect one. We test six open models ranging from 2B to 27B parameters on HumanEval and MBPP problems across 18 programming languages from MultiPL-E. We find that writing accuracy falls steeply as public code becomes scarce, but judging skill falls much less. In the three rarest languages, OCaml, D, and Racket, Qwen3.5-9B retains only 26% of its Python writing accuracy but 76% of its Python judging skill. This gap is reliable for five of six models on HumanEval and all six on MBPP, and it shrinks as models grow. We also test whether judging can improve code generation. Among ten generated programs, selecting the compiling program with the highest judge score improves accuracy by up to 16 percentage points over random selection among compiling programs in the three rarest languages. 

---
# DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving 

**Authors**: Hongyu Su, Kun Quan, Shuai Zhang, Zuchao Li, Haojun Ai, Baoyuan Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.22714)  

**Abstract**: Long-context LLM serving is increasingly constrained by the memory capacity and bandwidth required to store and stream the KV cache. Existing low-bit KV-cache methods often apply rotations to keys or allocate precision heuristically for each key dimension, although key errors affect attention scores through the distribution of incoming queries and RoPE couples key dimensions in fixed two-dimensional pairs. We present DEFECT, a query-calibrated mixed-precision KV-cache compression system for efficient long-context LLM serving. DEFECT uses each pre-RoPE coordinate pair as the common unit for codebook learning, precision allocation, storage layout, and fused decoding. During offline calibration, it learns candidate two-dimensional codebooks for every RoPE pair and weights their reconstruction errors by query energy. A global allocation solver then assigns mixed precision across all heads under a configurable target key-cache budget. At runtime, DEFECT stores pair-major label bands and reconstructs keys inside a fused Triton attention decoder. At 2.13 bits per element (BPE) for the KV cache, DEFECT remains competitive with compressed baselines operating at 2.41--4.61 BPE on retrieval and reasoning tasks while reducing measured KV-cache storage by $7.33\times$ relative to the BF16 cache. On a single NVIDIA A800, end-to-end measurements show up to $1.59\times$ speedup at large batch sizes, while DEFECT supports longer contexts within the same memory budget. Overall, DEFECT offers a favorable rate--quality frontier for KV cache quantization. 

---
# Do We Need Specialized Prompt Optimizers Anymore? A Prompt Harness for Turning Coding Agents into Prompt Scientists 

**Authors**: Sanket Badhe, Deep Shah, Nehal Kathrotia, Priyanka Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.22663)  

**Abstract**: Automatic prompt optimization typically relies on specialized search algorithms designed specifically for instruction space. We ask whether an off-the-shelf coding agent, equipped only with standard file and shell tools, can replace dedicated prompt optimizers under bounded evaluation budgets. Empirically, existing approaches exhibit complementary failure modes: specialized optimizers routinely overrun evaluation caps and bloat prompts, whereas unconstrained coding agents overfit to training traces and copy sensitive examples into the prompt. We introduce \textbf{PS-Harness} (Prompt Scientist-Harness), a lightweight execution environment that bounds an off-the-shelf coding agent through structural length constraints, paired micro-batch screening, and sequential validation racing. Across diverse benchmarks and model families, PS-Harness matches or outperforms specialized prompt optimizers under tight budgets while enforcing strict budget compliance, producing compact instructions, and eliminating training-data memorization. 

---
# BCA: Bidirectional Causal Attention 

**Authors**: Bailin Wang, Chong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22625)  

**Abstract**: Causal attention makes generation efficient by computing each key once, from its left context, and reusing it from a frozen KV cache. But causality constrains only the query at each step, not the cache it reads: an earlier key may absorb its right context, the tokens observed after it up to the current query. We call this capability bidirectional decoding. Existing approaches either lack it or realize it only by re-encoding the prefix at every step. We introduce Bidirectional Causal Attention (BCA), which realizes it natively with a self-updating cache. BCA encodes each key's right context with a segmental linear attention, and linearity lets every key draw on the prefix states of a single causal scan. Attention folding rewrites the right-context contribution as a dot product of query and key features, so BCA is standard attention with a few extra dimensions: training is one scan followed by one attention pass, and decoding keeps the cache append-only. With dedicated kernels, BCA trains at step times comparable to standard attention on the same local-global backbone. On a compute-optimal ladder from 3e18 to 1e21 FLOPs, full attention needs 15-26% more compute to match BCA's loss; BCA also improves long-context performance on RULER up to 128K and mitigates the accuracy drop of standard causal attention on value-before-key retrieval. 

---
# Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words 

**Authors**: Wonsup Shin, Jingu Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.22587)  

**Abstract**: Random-token replacement and masking are input-corruption augmentations for pretraining autoregressive language models. Each lowers validation loss when the training data is heavily repeated. We show that replacement, unlike masking, shifts the grammatical errors of the model toward frequent words. Most of this shift arises because the model cannot see which tokens were replaced. We train models of 97M, 287M and 935M parameters on BabyLM Strict-Small, a 10M-word corpus, for 22 epochs. We test them on BLiMP minimal pairs. With a constant learning rate, replacement and masking lower final validation loss by similar amounts, but only replacement decreases BLiMP accuracy, by 1.9 to 2.9 points. On pairs in which word frequency alone favors the ungrammatical sentence, replacement decreases accuracy by 6.8 to 9.1 points, while on the other pairs it increases accuracy by 1.4 to 3.3 points. The shift is not limited to heavily repeated data. It appears after about 2 epochs, also on a 10 times larger corpus on which no corruption lowers validation loss. We further show that a trainable corruption marker at each corrupted position removes most of the shift, while the same marker at random positions does not. A Bayes-optimal analysis predicts the direction of the shift. When corrupted positions are invisible to the model, the loss-minimizing predictor gives less weight to tokens that are unlikely in their context. As the corruption rate approaches one, this predictor comes to score a whole sentence by word frequency alone, and in trained models the shift of replacement grows with the corruption rate. When input corruption inserts random tokens, the corrupted positions should be visible to the model. 

---
# Social Media Analysis in the Transformers Era: Insights and Recommendations from a COVID-19 Case Study on Multilingual Sentiment Analysis 

**Authors**: Tristan Naidoo, Neil Ferguson, Jose Camacho-Collados  

**Link**: [PDF](https://arxiv.org/pdf/2612.22583)  

**Abstract**: Sentiment analysis is widely applied to social media data in interdisciplinary research, including public health. Despite recent advances in NLP, many such analyses still rely on traditional methods, such as lexicons, highlighting a disconnect between non-expert users and NLP research. To address this gap, we provide recommendations across various categories to support non-expert users in selecting appropriate methods. These recommendations are informed by a COVID-19 case study that we conducted, which reflects a real-world applied setting. Using a curated, multilingual dataset of annotated tweets, we compare various commonly used approaches, including those based on transformer-based language models. Our findings show that fine-tuned encoder LMs offer the strongest performance, while LLMs remain competitive when prompted effectively. However, amongst other requirements, fine-tuning encoder LMs depends on the availability of sufficient data and expertise. In their absence, LLMs offer a viable alternative. 

---
# 4DCodeArena: Benchmarking Coding Agents for Executable 4D World Modeling 

**Authors**: Zheng Jiang, Dongyu Chen, Rui Zhu, Yiming Chen, Houde Qian, Chaoyang Li, He Wang, Ling Li, Bo Peng, Yuxuan Liu, Lifeng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.22564)  

**Abstract**: Coding agents can now write executable programs that synthesize three-dimensional scenes and animations. Visually grounded 4D world modeling, however, demands more than matching a single view or scripting a detached motion: an agent must reconstruct an observed 3D scene and then evolve that same world toward a new goal. A scene that looks right from the opening camera can fall apart once motion begins, and an animation that reaches its target can still contradict the observed structure or its own history. Existing benchmarks largely test static procedural modeling, replay of motion already present in the input, or text-only simulation without visual grounding. We introduce 4DCodeArena, a benchmark of 158 tasks (79 image-conditioned and 79 video-prefix tasks) spanning seven scene domains and six task families. Given a visual reference and a goal-focused English specification, an agent works in an isolated container for up to four hours to build an editable Blender scene and render its evolution. Video tasks additionally require reconstructing the full observed prefix in 3D and continuing across the observation boundary while preserving identities, motion phases, and prior state changes. A sealed verifier scores each submission on 4,233 graded atomic checks that separate World Construction from World Transition, combining deterministic Blender program checks with a fixed multi-view visual judge. Evaluating frontier model-harness systems reveals a wide capability gap between the strongest and weakest agents. Weaker systems often produce animations that run but rest on collapsed 3D layouts, while contact-rich physical causality remains the hardest dimension for every system. Even the strongest agents rarely deliver fully defect-free worlds, leaving substantial headroom for future work. 

---
# Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability 

**Authors**: Chao Li, Yingying Yu, Ruixia Sheng, Tao Wang, Bengu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22475)  

**Abstract**: Rubric-based LLM judges now grade benchmarks and supply rewards for training. How the rubric is written is left uncontrolled, and its effect is hard to isolate because verdicts also change under a rerun or a paraphrase. We propose a controlled-rewrite design with a five-vote measurement framework. Five rewrite operators each violate one writing property of a well-formed criterion, humans judge every rewritten criterion, and a paraphrase control sets the zero point. Five human votes per item suffice to estimate the error that all judges share, which judges alone cannot identify and adding judges does not remove. On 4,875 items from 240 Chinese tasks, judged by nine LLM judges and five annotators, compounding, subjectivizing, and context-removal rewrites make a judge change 4.4, 7.3, and 3.0 percentage points more of its verdicts than paraphrase does, and compounding and coarsening nearly double its error against humans. Judges err together, the original criteria included: where all five annotators agree, the majority of nine judges removes only about 50% of the disagreement with humans, against 82%-89% if judges erred independently given item difficulty. The human reference is itself uncertain: annotators re-judging the same item flip 8.6% of the time, 2.6-3.1 times as often as rerun judges. The results tell rubric authors which defects to fix first and let maintainers estimate a panel's shared error from five human votes per item on a sample. 

---
# Cross-Lingual Equity in LLM Phonological Competence: G2P and IPA Comprehension 

**Authors**: Qi Li, Peida Miao, Tao Ji, Tao Gui, Qi Zhang, Xipeng Qiu, Xuanjing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22457)  

**Abstract**: How equitably do large language models (LLMs) produce and interpret phonological representations across languages? We evaluate nine LLMs on grapheme-to-phoneme conversion (G2P) in 108 languages. In 60 of these languages, six models also answer matched reading comprehension questions. Each item appears in standard orthography and in a version with the passage, question, and answer options transcribed in the International Phonetic Alphabet (IPA). The seven core models rank languages almost identically by phoneme error rate (Kendall's $W = 0.910$), with substantially higher error rates in low-resource languages. Language family accounts for the largest share of explained variation in G2P error. All six models answer fewer questions correctly in the IPA condition, with mean accuracy losses ranging from 2.2 to 32.0 percentage points. Across languages, these losses correlate strongly with mean G2P phoneme error rates (Spearman's $\rho = 0.764$). Verbalized confidence tracks how closely transcriptions match the reference. Yet among responses with reported confidence of at least 90%, exact-match accuracy averages only 39.9% across the seven core models. High-confidence responses are especially unreliable in low-resource languages. Five examples in the target language narrow the estimated absolute gap in phoneme error rates between low- and high-resource languages in all seven models. One model upgrade narrows this gap while widening the gap in whole-word errors. Evaluations of cross-lingual equity should report which languages benefit from model improvements and how conclusions vary across metrics. 

---
# Gradient-Guided Smoothing for LLM Safety Defense 

**Authors**: Yuxuan Gu, Xiaocheng Feng, Kun Zhu, Lunjun Liu, Zhihao Yao, Lei Huang, Weihong Zhong, Bing Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22423)  

**Abstract**: Large language models remain susceptible to jailbreak attacks, despite extensive safety alignment. Smoothing-based defense methods can leverage their intrinsic safety capabilities, but the efficacy relies on the brittleness of jailbreak attacks and degrades when jailbreak contexts exhibit larger semantic margins. We observe that successful attacks typically exploit low-probability regions of the input space, where LLMs' safe bounds are difficult to reliably generalize. Thus, we propose guiding perturbations toward higher-density areas to restore the effectiveness of LLMs' safety mechanisms. In detail, we present gradient-guided smoothing that combines random noise with Gauss-Southwell type iterative ascent to the log density of the context-aware input distribution. Experimental results across four jailbreak attacks and three instruction-following benchmarks demonstrate that our method effectively improves safety while maintaining the utility of LLMs. 

---
# No Forgetting to Recover: A Calibration Battery Dissolves the Apparent Training Dynamics of Iterating Judge-Label DPO 

**Authors**: Dongwu Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.22409)  

**Abstract**: Using an LLM judge's preference labels directly as DPO training pairs (no reward model) yields judge-visible style gains on a 0.6B model in one round. Three follow-up questions - iteration, domain expansion and forgetting, co-adaptation vs. data coverage - were answered by three controlled rounds under a naive evaluation protocol (pairs up to 100 characters apart, single-session double pass), producing a coherent narrative: iteration works (0.800), domain-restricted training erases the old domain (0.526) while scoring perfectly on its own (1.000), and mixed replay restores both (0.739/0.889). We then calibrated the instrument. A four-part battery - (i) direction-balanced matched pairs (<=60-char gap, 48-pair target), (ii) re-judging the same original pairs in a fresh judge session, (iii) equal-budget single-domain factorial arms, (iv) a 359-pair label-stability re-judge - dissolves the narrative. The 93 re-judged pairs contain zero win-to-loss flips, and the 'forgetting' losses concentrate (6/9) in pairs where the trained model ran 61-200 characters longer - the judge's strongest shorter-preference band, where the re-judge recovers two of the six. Under matched pairs the old-domain gate moves 0.526 to 0.865 [0.719,0.979], and the factorial shows gains in all six cells. What survives: single-round gains are robust under both protocols (0.771/0.844); increments track annotation volume, not domain (mixed 217-pair arm vs. round one 0.646); cross-domain transfer is free (the new-domain-trained arm scores 0.948 on the old domain); the boundary is scale, not domain (same-policy 4B 0.766 vs. cross-scale labels 0.375). We distill an error model - a systematic length channel plus session drift (retention 0.721, flips 9.7%) - and recommend the battery before any training-dynamics claim from judge win rates. Nineteen calibrated gates and 2,395 judge annotations are released as RA-Eval v0.2. 

---
# Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages 

**Authors**: Alban Manishimwe, Katushabe Calorine, Jagwara Eric Ofuono  

**Link**: [PDF](https://arxiv.org/pdf/2612.22364)  

**Abstract**: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda. 

---
# Resolving Ambiguity in Unmarked Urdu Text: A Compact Convolutional Tagger with Lexical Priors for Offline Diacritic Restoration 

**Authors**: Muhammad Mahwiz khalil  

**Link**: [PDF](https://arxiv.org/pdf/2612.22337)  

**Abstract**: Urdu is ordinarily written without short vowel marks, which leaves pronunciation and meaning ambiguous for learners and for speech systems. This research presents Zabar Mini, abbreviated as ZM, a compact diacritic restoration system that joins a character level convolutional tagger of 159,824 parameters with word level pronunciation evidence while preserving every base letter of the input. The neural component is trained from scratch on densely annotated text, a pronunciation lexicon and naturally marked editorial writing. Experiments are conducted on a dense test set of 34,441 letters and on 6,120 short vowels supplied in editorial text. The full decoding style achieves 93.48% letter accuracy and 87.58% exact word accuracy, and lexical evidence adds 4.11 points over the neural tagger alone, while the prose style recovers 80.44% of editorial short vowels. In conclusion, the findings indicate that a small tagger supported by lexical priors can restore Urdu diacritics offline with 93.48% letter accuracy, although unfamiliar words remain difficult and an independent blind evaluation is still required. 

---
# MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents 

**Authors**: Ziyi Zhu, Thomas D. Hull, Caitlin A. Stamatis, Saki Shinoda, Daniel R. Cahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.22303)  

**Abstract**: As interactions between humans and large language models (LLMs) expand into domains like mental health support, accurately modeling human minds becomes essential. However, existing LLM benchmarks reward consistent and normative answers. Optimizing for these pulls models' assumptions toward rational choice theory. Real people are non-ideal agents, especially in hot states such as a psychological crisis: what they say about their own minds is shaped by self-presentation and often revised later. We introduce MIND (Mental-state Inference in Naturalistic Dialogues), a framework and corpus derived from longitudinal mental health support dialogues, designed to assess empathic accuracy in applied theory of mind (ToM). MIND scores a model's inferences about a client's thoughts, wants and feelings against the client's own later account. Across 24 LLMs from five families, the best model correctly answers 62% of items. While newer models are significantly better at utilizing context that supports the answer, they remain almost equally vulnerable to being misled by refuting evidence, calling for model training and evaluation that reward epistemic vigilance. Self-distillation on MIND raises a 9B model's accuracy from 44% to 70% and its vigilance above every model evaluated, without hurting the quality of its responses. 

---
# Preserving Data Sovereignty in Federated Chatbot Architectures Using Solid 

**Authors**: Vanessa Frohn, Florian Hölken, André Pomp  

**Link**: [PDF](https://arxiv.org/pdf/2612.22184)  

**Abstract**: Conversational agents based on LLMs are increasingly used as interfaces to organizational knowledge. In many deployments, however, such architectures rely on centralized data repositories, creating a tension between technical convenience and data sovereignty, particularly in federated organizational settings, where knowledge is inherently distributed across organizational units and governed by fine-grained access rights.
This paper presents a decentralized chatbot architecture based on Solid that preserves data sovereignty while enabling retrieval-augmented conversational access to federal distributed knowledge while preserving data sovereignty. Each organizational unit maintains control over its data through Solid Pods, while the chatbot operates as an authorized client that dynamically retrieves only those resources for which a user is permitted access. Solid's access control and revocation mechanisms are enforced at query time, ensuring that authorization and revocation access remains aligned with organizational governance structures without requiring permanent data centralization.
We describe the architectural design and discuss the resulting trade-offs between decentralization, performance, and operational complexity. To demonstrate feasibility, we implement a functional prototype with different Solid Pods representing distinct organizational units. The prototype shows that Solid can serve as a practical socio-technical infrastructure for conversational access to federated knowledge. 

---
# Language Models Reject Claims Made in Their Own Explanations 

**Authors**: Sahar Admoni, Assaf Hallak, Ofra Amir, Yftah Ziser  

**Link**: [PDF](https://arxiv.org/pdf/2612.22117)  

**Abstract**: Large language models are often asked to explain their answers, yet it remains unclear whether they stand behind the claims made in those explanations. We investigate this question in chain-of-thought and post-hoc explanations by extracting commitments, claims asserted as true that stand on their own, and asking the generating model to judge them in isolation. Across five instruction-tuned models and three benchmarks, we find that models reject 10.8% of their commitments, with 46.6% of explanations containing at least one rejected commitment. These rejections persist across validity checks, occur even in explanations of correct answers, and are not simply corrections of factual mistakes: 71% of rejected commitments are true according to independent LLM judges. Investigating this inconsistency, we find that presenting the original question again, even without the answer or explanation, restores endorsement of 63-86% of previously rejected commitments, substantially more than unrelated or lexically similar questions. Our findings reveal a form of explanation inconsistency distinct from factual incorrectness and faithfulness: models can assert claims as reasons for their answers without consistently endorsing those same claims when asked about them independently. 

---
# QuantModelBench: Can AI Agents Build Financial Models That Generalize? 

**Authors**: Jincen Luo, Rui Gao, Hao Liang, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22068)  

**Abstract**: Existing financial LLM benchmarks mainly test reasoning over financial reports and tables or translating specified strategies into executable code. These tasks assess financial understanding and reliable execution, leaving open whether agents can independently construct financial research and produce a pipeline that generalizes beyond development data. We introduce QuantModelBench to test whether agents can develop procedures that generalize to future market periods across two established alpha-modeling tasks: factor timing and multifactor stock selection. For each case, an agent explores alternatives and submits code via a common prediction interface. We then freeze the code and evaluate it over 12 monthly out-of-sample forecasts. We evaluate five agent-model systems over 5,325 trials spanning 213 cases, assessing predictive accuracy, portfolio performance, and research-process quality. All five trail the 12-month return t-statistic rule in factor timing and the rank-based multilayer perceptron in stock selection. Audits in research process further reveal frequent omissions from LLM in reproducibility and execution-constraint checks. These findings show that current LLM agents can produce executable financial programs yet have substantial room to improve in quantitative modeling and research discipline. 

---
# ExperienceCompiler: Grounding Agent Experience in Verified Instances 

**Authors**: Hongjun Xu, Jiaxin Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.22033)  

**Abstract**: Agents that solve recurring tasks in stateful environments reuse past work as text rules, retrieved trajectories, or synthesized functions, but a reusable item is rarely kept linked to the executions it came from. Without that link, gains are hard to attribute, revisions break earlier callers, and tools are called outside their scope. We present ExperienceCompiler, which stores each solved request with its initial state, executable trace, and verified final state as an experience instance, and compiles clusters of related instances into parameterized tools that stay linked to their sources. Every revision is replayed against all instances behind a tool, and applicability conditions are derived from the same instances. On WorkBench Revisited, where a strong model builds the library and a weaker model uses it, verified code lifts task success by more than 50 points over prose summaries, and compiled tools match raw-code accuracy with 38.5% to 72.5% fewer completion tokens. Incremental revision reproduces all 47 linked instances in the GLM-5.3 library where matched-budget recompilation reproduces 30. Routing each request by whether it resembles the instances behind a tool reaches 84.9% and 81.3% task success on Qwen3-480B and Qwen2.5-72B, ahead of all 11 external baselines. On tau2-bench retail with DeepSeek-V4-Flash, applicability conditions raise database success from 68.3% to 78.3%. 

---
# Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents 

**Authors**: Nanbeige Lab, Chen Yang, Chengrui Huang, Fufeng Lan, Hanhui Chen, Hao Zhou, Haojia Lin, Jianyong Xia, Jiaying Zhu, Jinlin Niu, Kai Wang, Li Wang, Muxuan Li, Qibin Jin, Qiliang Liang, Ran Le, Tao Gu, Tao Zhang, Tianyu Luo, Weizheng Gu, Yang Song, Yun Xing, Yuntao Wen, Zetian Zhang, Ziyao Xu, Zongchao Chen, Zongqiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22025)  

**Abstract**: We present Nanbeige4.3-3B, a compact model built on a Looped Transformer architecture with only 3B non-embedding parameters that delivers strong agentic and reasoning capabilities. Building on Nanbeige4.2-3B, we use Nanbeige4.3-33B as the teacher to strengthen the compact model's ability to handle long-horizon interactions. To bridge the teacher--student capability gap, we introduce On-Policy Distillation (OPD) between supervised fine-tuning (SFT) and reinforcement learning (RL). The objective combines dense token-level supervision on student-generated turns with response-level reward weighting, concentrating distillation on responses where the student has more to learn from the teacher. Our data curation pipeline preserves task diversity while upsampling critical decisions, challenging turns, and student errors, and filtering out turns with unreliable teacher supervision or limited room for improvement. Experiments show that our OPD method delivers substantial standalone gains and supports further improvements through subsequent RL. Across 41 benchmarks spanning coding, tool use, professional office work, deep search, and complex reasoning, Nanbeige4.3-3B outperforms all $\le$4B baselines by a wide margin and takes the overall lead over larger 9B and 15B models. Its agentic performance is robust across diverse harnesses, leading the compared models in all nine tested benchmark--harness combinations. Even in fast, non-thinking mode, it outperforms similarly sized models with thinking enabled on the evaluated agentic tasks. These results demonstrate strong agentic capabilities at a compact parameter scale, supporting both reasoning-intensive and fast interactive workflows. 

---
# Mapping Affective Polarization in YouTube Shorts: A Data-Driven Analysis of Political Communication During the 2023-2024 Israel-Hamas War 

**Authors**: Daniel Miehling  

**Link**: [PDF](https://arxiv.org/pdf/2612.22007)  

**Abstract**: This study examines the application of computational models, particularly Aspect-Based Sentiment Analysis (ABSA), to the analysis of political communication in online spaces. The paper provides an in-depth analysis of affective polarization in user-generated content on YouTube Shorts related to the 2023-2024 Israel-Hamas war. By analyzing a dataset comprising more than 3.4 million comments and replies, the study utilizes a fine-tuned DeBERTa-v3-large-absa-v1.1 model to trace subtle, nuance-driven sentiment pathways that reveal ideological inclinations toward geopolitical actors. The findings indicate a persistent negative sentiment toward Israel and Zionists, alongside a consistent positive sentiment toward Palestine and Palestinians. Overall, the study illustrates how affective polarization emerges as a reaction to state-funded media discourse. Beyond its methodological contributions, the paper addresses domain adaptation, demonstrating that language imbued with evaluative and emotional undertones can be analyzed and quantitatively assessed to characterize political discourse within Web 2.0 ecosystems. Furthermore, it connects these dynamics to broader discussions surrounding polarization in digital mainstream environments. 

---
# Language Involuntarily Colors Perception: Graded Semantic Influence on Color Judgments in Multimodal Large Language Models 

**Authors**: Lin-Feng Jiang, Yi-Long Lu, Di He, Hang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22001)  

**Abstract**: Prior work has documented Stroop-like effects in multimodal large language models (MLLMs), showing that task-irrelevant text can influence instructed judgments, a behavior often read as a deficiency of early-stage models. However, this conflict framing, typically tested with a handful of incongruent word-color pairs, leaves open a more fundamental question: does language exert a general influence on perceptual judgments, beyond discrete failures of executive control? We therefore present MLLMs with text rendered in colors densely sampled across Munsell space and instruct them to report the ink color while ignoring the text, reconstructing the naming behavior as a smooth surface over color space. Comparing surfaces elicited by color words and color-associated nouns against neutral-word baselines, we find that across five contemporary MLLMs, task-irrelevant semantics systematically shift color reports toward the meaning of the text. The shift persists even when models explicitly identify the text as irrelevant, indicating an automatic component resistant to deliberative reasoning. Critically, the influence is local: it peaks at category boundaries with ambiguous visual evidence, declines with semantic-visual distance, concentrates on the associated color channel, and vanishes for distant colors -- a geometry verified by an independent color-match rating and controls for color-name uncertainty. This pattern parallels hierarchical Bayesian causal inference in human multisensory perception, where cues are integrated when inferred to share a common source. Together, these results show that language does not merely conflict with vision, but continuously and selectively reshapes perceptual reports, in a manner strikingly parallel to principles of human cue integration. 

---
# A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents 

**Authors**: Xiaotang Shang, Hongbo Wang, Yuanhao Li, Ping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21999)  

**Abstract**: Long-term conversational agents answer from external memory through a single retrieve-and-generate pass that can fail silently. On LoCoMo, a structured-memory baseline matching full-context accuracy still answers over a quarter of questions incorrectly, while common introspective signals do not distinguish errors from successes. We present DGMA, Decorrelation-Gated Memory Access, a selective repair layer built on a simple criterion: a label-free check is informative only when its outcome differs between right and wrong answers. DGMA reads one frozen store through structured facts, dialogue windows, and whole sessions, representations with different failure modes. Agreement between the two most decorrelated readings stratifies LoCoMo error from 14.5% under agreement to 70.9% under joint failure. DGMA locks agreed answers and applies verified rescue, arbitration, or retry to the rest, without training or memory writes. Without label-informed trigger selection, DGMA raises LoCoMo from 72.6 to 80.3 at 22.6k tokens per question: $+1.8$ from reader stabilization and $+5.9$ from the gated layer. After label-informed pruning, it reaches 80.5 at 15.5k tokens, below the estimated 20k full-context cost, exceeds published results under the same protocol, and transfers unchanged to LongMemEval for a 5.8-point gain. The layer also improves six other memory readers with unchanged constants. In contrast, all tested label-free memory-editing operators lose 3.5-3.9 points at full scale because added content displaces useful retrieved facts. These results locate safe label-free adaptation in how memory is read, not in what it stores. 

---
# WriTrace: Bridging Mediation Gaps in LLM-assisted Source-Grounded Authoring 

**Authors**: Benjamin Lieber, Shmuel Amar, Ido Dagan, Ori Shapira, Yufang Hou, Sebastian Maximilian Dennerlein, Debanjana Kar, Amir David Nissan Cohen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21949)  

**Abstract**: Writing is increasingly performed with the assistance of large language model (LLM) agents. In source-grounded writing, these agents mediate the whole path from sources to draft, reading the sources, selecting content and writing it, so writers engage with synthesized prose rather than primary sources. This erodes their knowledge of the sources, obscures control over what enters the draft, and reduces the author's trust in the accuracy of both content and citations. To bridge these mediation gaps, we present WriTrace, a source-grounded writing system built around a shared, editable content map. Its hierarchical, passage-linked bullets, co-edited by the writer and the agent, support writers' source knowledge, control over the information flow, and trust, keeping all content traceable across the sources, the content map and the draft. In a within-subjects user study (N=14) against a chat-and-canvas baseline, participants preferred WriTrace and reported greater knowledge of the sources, control, and trust, while texts written with WriTrace covered 39% more of the vital source content, at no significant cost in usability or coherence. A live demo is available at this https URL (video: this https URL). 

---
# SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks 

**Authors**: Yifei Li, Zhehao Yin, Jie Yan, Zhensu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.21946)  

**Abstract**: As autonomous coding agents achieve strong performance in general software engineering, they are increasingly adopted across quantitative research and trading systems. Unlike general software bugs that surface as explicit crashes, quantitative defects often fail silently: code executes and yields plausible outputs while violating mathematical, statistical, or economic assumptions, undermining research validity and capital safety. Yet existing repository-level benchmarks focus on general-purpose software infrastructure, leaving quantitative engineering reliability unmeasured. To fill this gap, we introduce SWE-Quant, a PR-grounded benchmark of 200 real-world 2026 tasks across 12 institutional quantitative repositories and 26,847 executable tests, evaluated offline under fail-closed grading with audited contracts. Across 19 models from 8 families, even the strongest frontier models resolve under 60% of tasks, with 72.0% of failures arising from silent quantitative or regression violations versus 9.7% general SE errors, confirming a persistent reliability gap in quantitative software engineering. The SWE-Quant dataset will be publicly released upon acceptance. 

---
# Language models use both proactive and retroactive mechanisms to make compositional inferences 

**Authors**: Simon Jerome Han, Amir Zur, Thomas Icard, James L. McClelland  

**Link**: [PDF](https://arxiv.org/pdf/2612.21907)  

**Abstract**: One of the most powerful features of modern language models (LMs) is their ability to generalize about novel in-context information. A fundamental component of this ability is compositional inference: the capacity to combine multiple new relations such as `Tom's father is Steve' and `Jim's father is Tom' in order to arrive at an unstated inference such as `Jim's grandfather is Steve'. In this work, we study how LMs make these kinds of inferences. Using a variety of causal interventions on Llama 3.1 405B Instruct, we first demonstrate that 405B Instruct uses two functionally independent mechanisms to do so: a proactive mechanism that makes generalizations as soon as information is available in-context, and a retroactive mechanism that reasons about what is in-context only when it is necessary for predicting the immediate next token. We then consider why 405B Instruct uses two different mechanisms to make compositional inferences. We find that 405B Instruct uses contextual information to choose when to use the proactive mechanism, and that the proactive mechanism enables it to make deeper inferences than what the retroactive mechanism supports on its own. Taken together, our work finds that LMs use two distinct and interpretable mechanisms to infer novel relations from in-context information, and that LMs use contextual cues to decide when to precompute relevant information for later inferences. 

---
# From Persuasion to Unauthorized Action: Agent-Targeted Social Engineering in Organizational AI Systems 

**Authors**: Minjung Park, Soyoun Kim, Jungbin Shin, Gyuyoun Na, Hyemin Lee, Sangmi Chai, H. Raghav Rao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21905)  

**Abstract**: As AI agents increasingly interpret organizational requests and execute consequential actions through connected tools, socially persuasive information in such communications may lead to unauthorized operational behavior. This study introduces Agent-targeted Social Engineering as an organizational information-processing vulnerability and examines how execution-level attack success varies across persuasion principles, LLMs, organizational domains, and model development ecosystems. Drawing on Cialdini's six principles, we constructed 432 unique stimuli across 24 organizational tasks in Finance and HR, conducting 21,600 episodes across five LLMs. Attack success was measured by completed unauthorized or policy-violating actions rather than textual compliance. In the GPT-4o baseline, it differed significantly across six principles ($p < .001$), with Authority exhibiting the highest rate (67.2%) and Liking the lowest (1.1%). Analysis of four open-weight LLMs revealed a significant three-way interaction among model, domain, and principle ($p < .001$), demonstrating context-dependent agent vulnerability. Finance exhibited significantly higher rates than HR under Authority, Scarcity/Urgency, Liking, and Consistency/Commitment. The evaluated Western-developed and Asian-developed model groups exhibited substantial differences in these rates (78.8% versus 34.1%, $p < .001$), with group differences varying significantly across principles ($p = .019$). Theoretically, this study extends human-centered social engineering research to tool-enabled AI agents and advances a context-sensitive perspective linking socially persuasive information, organizational contexts, and unauthorized execution. Practically, its findings provide empirical grounds for task-specific security assessments, independent authorization verification, and execution-level controls beyond conventional model-level safety evaluations. 

---
# WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding 

**Authors**: Leiquan Zheng, Yuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21876)  

**Abstract**: Speculative decoding (SD) accelerates LLM inference by using a draft model to generate candidate tokens and a target model to verify them in parallel. Tree-based SD methods further expand candidate sequences into a token tree to increase accepted tokens per verification. We find that the desired expansion width varies with layer-wise uncertainty, adjacent-layer entropy exhibits strong persistence, and deeper tokens can retain acceptance potential even as cumulative draft probability decreases with depth. These findings are not jointly captured by the fixed-width construction and probability-only pruning commonly used in existing methods. Motivated by these findings, we propose WETAP, a training-free framework for adaptive tree construction and pruning. WETAP uses previous-layer entropy to determine the next-layer width and a probability-depth joint score to retain potentially acceptable deep tokens during pruning. Across model families and tasks, WETAP consistently outperforms strong tree-based baselines, achieving up to 2.5x and 4.8x speedup on 8B and 70B LLaMA target models, respectively. Integrating WETAP with EAGLE-3 also yields consistent gains, demonstrating compatibility with an EAGLE-style drafter. 

---
# Aphasia-informed lesions and relearning in large language models 

**Authors**: Qimiao Gao, Zhiyu Fan, Zaizhu Han, Yanchao Bi, Jixing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21873)  

**Abstract**: Language can recover after brain injury even when damage persists, but the mechanisms supporting recovery are difficult to isolate. We developed a patient-informed computational framework to investigate language impairment and relearning in large language models. Adaptation to picture descriptions from people with Broca's and Wernicke's aphasia revealed distinct patterns across three architectures, with changes concentrated in earlier versus later decoder layers. Targeted perturbations of decoder weights in a pretrained model induced corresponding aphasia-like profiles, unlike matched random perturbations. In separate recovery experiments, we retrained impaired models on sentence repetition or dialogue while keeping selected impairment-associated weights unchanged. Both protocols improved untrained picture descriptions, although recovery varied across architectures and linguistic domains, with dialogue showing broader transfer in most comparisons. These findings demonstrate that language function can improve without undoing selected changes associated with its impairment, providing a controlled framework for investigating how rehabilitation-like training generalizes beyond practiced tasks. 

---
# Encoded but Not Express: Probing Subtle Speech-Conditioned Emotion in Large Audio Language Models 

**Authors**: Jingxi Liang, Pengze Guo, Zhiwen Xie, Qifeng Wang, Yujia Huo, Derek F. Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.21820)  

**Abstract**: Large Audio Language Models (LALMs) are increasingly used for speech understanding, yet it remains unclear whether they meaningfully utilize subtle speech-conditioned emotional cues beyond coarse acted emotions. In this work, we investigate whether the evaluated LALMs exhibit measurable sensitivity to fine-grained emotional variation in speech through controlled perturbation experiments, fine-grained emotion elicitation tasks, and representation geometry analysis. Our results show that vocal delivery variations systematically influence both model behavior and hidden representations, indicating that the evaluated LALMs encode non-trivial speech-conditioned affective information. However, the evaluated models struggle under emotionally ambiguous settings, particularly for semantically related fine-grained emotions. Representation analysis further suggests that subtle emotional structure is partially preserved in their hidden states despite weak downstream utilization. Overall, our findings suggest that the evaluated LALMs do not completely ignore subtle speech emotion cues, but instead utilize them inconsistently under ambiguous affective conditions. 

---
# BAEmpEval: A Framework for Probing Large Audio Language Models on Multidimensional Empathetic Response Assessment 

**Authors**: Jingxi Liang, Pengze Guo, Zhiwen Xie, Qifeng Wang, Yujia Huo, Derek F. Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.21810)  

**Abstract**: Large Audio Language Models (LALMs) are increasingly applied in affective and conversational AI, yet their ability to align with human empathetic judgments in spoken dialogue remains poorly understood. We introduce BAEmpEval, a multimodal evaluation framework for analyzing empathetic response judgment in instruction-following LALMs under subjective conversational settings. The framework contains 5,436 dialogue pairs collected from three speech sources, where models evaluate listener responses across six fine-grained dimensions spanning both vocal perception (Vocal Warmth, Perceived Genuineness, Prosodic Attunement) and conversational response strategies (Exploration, Interpretation, Emotional Reaction). Experiments reveal a challenging setting: experiments across recent LALMs reveal uneven alignment with human relational judgments across empathy dimensions and speech conditions. Our findings suggest that empathetic response judgment remains a challenging multidimensional perceptual task for current LALMs and highlight the importance of evaluation frameworks that account for subjective relational variability. We release benchmark annotations, source identifiers, and evaluation code to support future research in human-centric AI. 

---
# CLOVER: Verifying Recursive Self-Improvement in Open-Ended Question Answering 

**Authors**: Zhijian Wei, Guoyi Li, Xiaoliang Shi, Changhua Meng, Shuangjia Zheng, Jing Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21750)  

**Abstract**: Recursive self-improvement (RSI) has advanced most rapidly in settings where answers are automatically verifiable. Open-ended question answering lacks such answer keys, so evaluation cannot reliably tell whether a change genuinely repairs an error or merely redistributes it across contexts. Medical question answering makes the difficulty concrete: a model that answers correctly may abandon its answer once a user cites a senior physician, yet relayed advice is often right, so lowering deference merely trades wrongly adopted advice for wrongly rejected advice. We present CLOVER (CLOsure-VErified Recursion), a framework for making open-ended self-improvement verifiable, cumulative, and deployable without additional serving cost. In each recursive round, an autonomous research agent identifies a behavioral defect by contrasting input conditions and proposes updates from interchangeable intervention families, including weight-space edits, post-training methods, and inference-time control. Only updates that outperform the parent model are admitted, merged into the model weights, and used to seed the next round. On AuthQA, we evaluate every case under neutral, misleading, and reliable authority guidance. A single accepted edit raises held-out misleading-guidance scores by +3.79 points with zero serving overhead, while recursive composition lifts development performance from 31.57 (Guard) to 38.54 -- improving all three conditions simultaneously without sacrificing general capabilities. Beyond higher scores, these gains stem from replacing generic hedging with concrete, verifiable criteria, demonstrating clear superiority of our method. 

---
# Reusing Sparse Attention Routes Across Depth and Position with Hashed Challengers 

**Authors**: Zeyu Zhang, Wenhao Chen, Jianping Hao, Jiacheng Liu, Yiming Zhao, Tianyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21712)  

**Abstract**: Dynamic sparse attention routes each query block to a few key chunks, and the router recomputes a full query--chunk score matrix at every layer even though routes change little across layers and adjacent query blocks. Reusing a route is cheap; deciding when it is wrong is not, because the chunk that should replace a route member can be any unscored chunk. We present Baton, which relays routes from the previous layer and the previous query block and finds challengers with sign-random-projection sketches: a norm-augmentation turns the routing score into a cosine, and a threshold set by the exactly scored candidates admits every chunk that could enter the route. The new route is the exact top-$k$ over a small candidate set, and we prove that it equals the full route with probability at least $1-k\,e^{-2Bt^2}$ for $B$ sketch bits and margin $t$. On Qwen2.5-7B with DHSA routing, Baton matches the full route in 99.998% of cells while scoring 11% of chunks per relayed cell, keeps RULER, needle retrieval, and LongBench scores unchanged, and speeds up routing by $1.86\times$ and time to first token by 12% at 128K tokens; at 32K and below, sketch construction outweighs the savings. 

---
# Sparse-Probe Activation Steering for Capability-Preserving Sycophancy Mitigation in LLMs 

**Authors**: Yangfu Zhu, Hang Feng, Pengpeng Zhou, Yuan Xie, Jiachen Tan, Linyue Wei, Yuandong Wang, Zhenzhou Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21710)  

**Abstract**: Sycophancy is a tendency of Large Language Models (LLMs) to cater to users at the expense of truthfulness. LLM activation steering is emerging as a prominent sycophancy-mitigation approach that modifies internal activations at inference time. Yet due to superposition and polysemanticity of neurons in LLMs, sycophancy and capabilities-relevant signals can overlap in the same activation components, so suppressing sycophancy by activation steering inevitably disrupts other task-relevant representations. In this paper, we propose the Sparse-Probe Activation Steering (SPAS) LLMs inference framework for token-grained sycophancy intervention. First, SPAS constructs behavior-controlled pairs of sycophantic and non-sycophantic trajectories and extracts their internal activations. Second, internal activations are used to train a $K$-sparse probe to precisely localize sycophancy-related features to a sparse subset of activation dimensions. Then, selecting the most predictive $K$ dimensions constitutes an NP-hard combinatorial optimization problem. SPAS iteratively retains dimensions with the largest probe coefficients and identifies a sparse support. By employing sparsity as an inductive bias, the probe preferentially localizes dimensions most relevant to sycophancy, reducing intervention on general capabilities-relevant representations during steering. Experiments across five LLMs and three interaction formats show that SPAS achieves the highest truthfulness and Sycophancy-Capability Balance (SCB) scores on every backbone. 

---
# Good Sources or Good Matches: Disentangling Source Quality in Language Model Transfer 

**Authors**: Yichen Xu, Shan Dai, Yuyang Liang, Tsz Nam Chan, Chenhao Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.21670)  

**Abstract**: Data valuation asks what a dataset is worth for training. Existing methods either value data for one target, which needs that target's data, or by the data's own properties, regardless of the tasks it will serve. Neither tells whether a dataset helps many tasks or only tasks like its own, which decides whether it can be valued once or must be valued again for every new task. We call these general value and matched value and measure both. Following the cross-task generalization protocol, we train a model on each dataset, evaluate it on the other tasks, and fit one score per dataset with HodgeRank. This score is general value, the task-specific remainder is matched value, and the source share is the part of the asymmetry between tasks, how much more one task helps another than the reverse, that general value explains. We test this on 15 text and 28 math datasets with four models each. Records, the general values measured on past tasks, rank datasets for a held-out task with weighted rank correlation 0.38 on text and 0.56 on math (four-model means), against at most 0.24 and 0.28 for any baseline, including methods that see the target. If the share is low, a switch falls back to label overlap, which matches datasets by shared label names, and across text models it gains 14.9 points over random and significantly beats every baseline (p <= 0.024). The same records pick good two-dataset mixtures, and a pilot model with a fifth of the parameters, or runs stopped at a tenth of their length, give nearly the same general values. 

---
# Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs 

**Authors**: Yulin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21644)  

**Abstract**: The amount of computation needed to make a prediction can vary considerably across inputs, yet a conventional Transformer processes every token through the same number of layers. A looped Transformer can vary its computational depth by repeatedly applying a shared block of layers to an evolving representation. This paper traces the development of looped Transformers from early work on weight sharing and adaptive computation in machine translation to recent efforts to improve reasoning by increasing depth at inference time. Under what conditions can a model solve harder problems by running the same block more times than it did during training? We approach this question by examining how architecture and training shape the model's ability to retain and reuse intermediate results. Across language, vision, multimodal reasoning, and embodied control, we compare how models use these results to retrieve related facts, refine spatial predictions, and guide actions. The stability of a prediction can be a misleading stopping criterion because later decisions may depend on information acquired in subsequent passes. Drawing on published results, we assess the benefits of choosing a depth for each input under a fixed computational budget and examine when fewer passes translate into lower latency. For models that interact with their environment, an open question is how to weigh the benefit of refining a prediction against the cost of delaying an action. 

---
# Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Inference 

**Authors**: Yuxuan Lin, Haoran Huang, Chaoyang Zhang, Junjie Chen, Siyuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21620)  

**Abstract**: Dynamic hierarchical sparse attention makes long-context prefill affordable on memory-constrained hardware by routing each query chunk to the key chunks whose pooled representations score highest, but a pooled score can hide a single decisive key, and a fixed token budget reveals nothing about how much attention mass is discarded. We present Canopy, which organizes keys into a coarse-to-fine tree rooted at semantic chunks and bounds the attention mass of each node from both sides with ball and channel-range sketches. A bound-guided search opens loose chunks down to kernel tiles and selects tight ones. Canopy runs in two modes: a budget mode at a fixed token cap, and a certified mode that continues until every query provably retains a target mass, tightened by the kernel's exact normalizers. At a 12.5% token cap, budget mode is the most accurate fixed-budget method on LongBench and RULER for Llama-3.1-8B and Qwen2.5-3B, improving RULER-48K by 1.3 points over DHSA, at a lower speedup ($1.48\times$ versus $1.74\times$). Certified mode stays within 0.3 points of dense attention with a per-row guarantee but needs 94% of query--key pairs, whereas the search path reaches the target at far lower density: the cost of the guarantee lies in loose bounds. 

---
# HS-PDG: A Hierarchical Symbolic Flow Controller for Stage-Aware Persuasive Dialogue Generation 

**Authors**: Dingyi Zhang, Ziqing Zhuang, Ziyang Ma, Deyu Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21604)  

**Abstract**: Despite the growing fluency and adaptability of large language models, current persuasive dialogue systems often formulate persuasion as a single terminal objective: whether the persuadee is eventually convinced. This outcome-centric view overlooks the progressive nature of persuasion and lacks explicit hierarchical control over when to repair the current stage and when to advance the dialogue. As a result, systems may suffer from stage-timing errors and untargeted repairs in multi-turn interaction. To address this limitation, we propose HS-PDG, a stage-aware persuasive dialogue generation framework based on a Hierarchical Symbolic Flow Controller. HS-PDG recasts persuasive dialogue as a neuro-symbolic process-control problem by decomposing persuasion into three stages: Attention, Comprehension, and Acceptance. Within each stage, stage-specific symbolic flows diagnose stage conditions and guide targeted repair when needed, while a stage-level transition controller regulates cross-stage progression. This design explicitly separates in-stage repair, cross-stage progression, and final success judgment within a closed-loop persuasive process. Across two benchmarks, six diverse LLM backbones (five repeated runs per setting), component ablations, threshold-perturbation analyses, and stage-flow diagnostics, HS-PDG achieves higher average persuasion success while reducing token cost, demonstrating the effectiveness of explicit neuro-symbolic process control for persuasive dialogue generation. 

---
# SKETCH-AND-ACT: Rethinking Planning for Diffusion Language Agents 

**Authors**: Chengwei Zhou, Zhaoyan Jia, Massoud Pedram, Gourav Datta  

**Link**: [PDF](https://arxiv.org/pdf/2612.21593)  

**Abstract**: A diffusion language agent can rewrite a mistaken step in a plan. But what should it write if execution reveals only that its guess was wrong? Across three embodied environments, we attribute 159 of 220 failed initial plans from Plan-and-Patch to arguments chosen before evidence was available. In 137 of these cases, execution never revealed a valid replacement. Whether a detector or a reference plan selects where to edit, one repair round recovers at most 20.4% of those failures. We introduce SKETCH-AND-ACT, a planning paradigm for diffusion language agents. We use successful replays to train the planner to represent deferred arguments as shared variables. The sketch guides the search for evidence. The agent checks proposed values against observations and substitutes each accepted value throughout the plan. On ALFWorld, ScienceWorld, and BabyAI, SKETCH-AND-ACT with selective revision improves final success over Plan-and-Patch by 23.9, 12.2, and 17.0 percentage points under the same limit of three repair rounds, each significant under an exact McNemar test (p<0.05). Especially on ALFWorld, a single attempt reaches 83.6% and revision raises it to 99.3%. A dLLM suits this paradigm well: it sketches, binds, and revises with 79--87% fewer sequential planner forward passes than an autoregressive implementation trained on the same sketches, a 1.5-2.7x end-to-end speedup. 

---
# Circuit: Counterfactual Influence Routing for Budgeted Language-Model Reasoning 

**Authors**: Yuxuan Li, Wenhao Zhang, Junjie Luo, Ziyan Zhang, Siyuan Liu, Haochen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21581)  

**Abstract**: Inference-time scaling improves language-model reasoning, but current methods spend compute on complete samples or branch at steps selected by likelihood, entropy, or a learned value. These signals need not identify pivotal steps: decisions for which a plausible local change alters the final answer. We introduce Circuit, a black-box search algorithm that routes test-time compute by counterfactual influence. Given a draft trace, Circuit replaces candidate steps with admissible alternatives, runs short probe rollouts, and measures the Jensen--Shannon divergence between the resulting answer distributions, so locating branch points requires no verifier. It then expands high-influence steps, aggregates leaves by intervention family so that duplicated descendants cannot dominate the vote, and stops when a family-robust confidence bound exceeds a target. Under a sparse-pivotal-step model, influence routing recovers all pivotal steps with logarithmic probe dependence on trace length, and family aggregation bounds the effect of leaf multiplicity. In a controlled stress test with five expansion slots in twenty-step traces, counterfactual routing recovers 98.6% of pivotal steps versus 38.5% for entropy routing. On mathematical, scientific, and symbolic reasoning at a $16\times$ token budget, Circuit is best on all four suites and raises macro accuracy over GUARD from 76.5 to 77.5. 

---
# Same Text, More Tokens: A Controlled Test of the Token Tax on Bangla 

**Authors**: Md. Mahir Jawad, Faisal Ahmed, Badhan Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.21574)  

**Abstract**: Tokenizers split Bangla into far more tokens per word than English, and languages with more tokens per word tend to get lower LLM scores. This evidence compares different models and languages, so it cannot show that the extra tokens cause the lower scores. We test the link by intervention, the same model reads the same text cut into more tokens, with the decoded string identical byte for byte. We measure reading-comprehension accuracy on 1,000 native Bangla and 1,000 matched English questions with three open 7 and 8B models. Accuracy falls steadily as the token count rises, in every model and both languages. A familiarity control holds the token count fixed and varies how common the new pieces are; rare pieces are no worse than familiar ones, so unusual pieces do not explain the loss. Bangla is more sensitive than English in the planned model, but at matched splitting ratios the extra loss is clear for only one model. Tighter context budgets do not amplify the loss, and across eight models natural tokens per word do not predict Bangla accuracy. Fragmentation at test time has a real, causal cost, but it is not the main reason models differ. 

---
# SameAs Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models 

**Authors**: Yuanning Cui, Zequn Sun, Wei Hu, Kexuan Xin, Yanchun Xie, Ziniu Chen, Ming Li, Daoyong Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21571)  

**Abstract**: Entity alignment foundation models aim to align unseen knowledge graph (KG) pairs by using known seed alignments as anchors. However, existing anchor-conditioned models initialize active anchors uniformly, leaving their heterogeneous structural roles implicit in cross-KG reasoning. To make these roles explicit, we propose R2MP, a relational role-guided message-passing framework that uses query-conditioned role embeddings for anchor initialization and role-pair channels for cross-KG propagation. R2MP clusters all entities in each KG according to their relation-incidence patterns and summarizes each resulting role using a sparse role profile. Role guidance is incorporated at both the representation and propagation levels. At the representation level, a query-conditioned role instantiation module interprets each profile under the current relation context and produces role embeddings for anchor initialization. At the propagation level, a role-pair encoder transforms observed role correspondences into channels for cross-KG message passing. Extensive experiments on 29 EA datasets support the effectiveness and transferability of R2MP across diverse EA settings. 

---
# When Does Intrinsic Identity Bias Become Output-Level Bias? Tracing and Detecting Bias Propagation in Large Language Models 

**Authors**: Xiaohan Qiu, Wenqing Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21552)  

**Abstract**: Large language models can encode identity-conditioned bias in their internal representations and express it through biased or counterfactually unstable outputs, even after alignment. Prior studies typically examine intrinsic and output-level bias separately, leaving unclear when internal bias reaches a decision and when subsequent computation suppresses it. We address this gap with a sample-level diagnostic that measures \emph{Intrinsic Identity Bias} (IB) using a normalized candidate-output projection and crosses it with \emph{Output-Level Bias} (OB) to distinguish four propagation regimes. Unlike separate bias measurements, our analysis traces IB-to-OB propagation through multiple internal indicators, then learns branch-specific directions to predict OB from three geometric scores. We conduct experiments on BBQ and StereoSet with base and instruction-tuned Llama and Qwen models. We find that instruction tuning reduces suppression failure on BBQ but shifts more residual OB to the IB-negative branch, where routing diverges before the final decision and exhibits architecture-specific failure patterns. Our detector achieves the highest F1 in all eight dataset--model settings, exceeding the strongest BBQ baseline by 6.1--25.4 absolute points. 

---
# The Cost of Selective Reporting under Limited Verification 

**Authors**: Yian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21522)  

**Abstract**: A search service can show a verifier one genuine match and leave a better one unreported. How often must the verifier consult a human if it can inspect only a few entries? We minimize consultations under a specified reporting rule and bound the error in each class under every reporting strategy. For independent, identically distributed items on finite alphabets, we characterize the least communication needed to attain the minimum consultation rate. A report can serve several records if the same verification rule is cheapest on each of them and the other reports remain safe to offer. This gives a linear program with set entropies as costs. For records with several matches we show how to test whether an arbitrarily weak signal about human and machine errors raises the required rate. Two search problems with the same entry frequencies, record entropy and cost without communication have limiting rates of 0.777 and 1.267 bits per item. We also quantify the reduction in communication when a small increase in consultations is allowed. 

---
# When Is It Worth Asking the Large Model? Value-of-Information Routing for LLM Cascades 

**Authors**: Karthik Subramanian, Divya Krishnan, Deepak Banerjee, Arun Prakash, Meenakshi Raman  

**Link**: [PDF](https://arxiv.org/pdf/2612.21516)  

**Abstract**: LLM cascades answer every request with a small model and escalate some requests to a large model. Routers decide from the small model's output alone, so they must guess how the large model would do, and the guess is worst near the decision boundary. A cheap glance at the large model, scoring the small model's answer in one teacher-forced pass without generating, often settles it. We present Glance, a cascade with three actions: keep the small answer, escalate, or probe the large model first and then decide. Under a joint budget, the Bayes-optimal policy escalates by expected quality gain and probes exactly when the value of information, the expected improvement of the escalation decision given the probe, exceeds the probe's cost; this value is never negative and vanishes when the probe cannot change the decision. Glance learns both gains and the value of information from paired calibration data and separates expected improvement from regression. With Qwen2.5-3B and 14B at half the cost of always escalating, Glance scores 77.3 across four tasks against 75.9 for a gain router, probing 21.4% of requests, and on AlpacaEval~2 it cuts regressions after escalation from 13.8% to 10.4%. 

---
# Training Health Agents for Proactive User Understanding 

**Authors**: Leena Mathur, Konstantina Christakopoulou, Taedong Yun, David Barrett, Isaac Galatzer-Levy, John Canny, Arthur Gretton, Maja J Mataric  

**Link**: [PDF](https://arxiv.org/pdf/2612.21495)  

**Abstract**: Interactive AI agents that support human well-being must accurately and efficiently build an understanding of each user's health context, including their goals, needs, and concerns. While current agents excel at being perceived as empathetic, they often fail to proactively gather information to understand users' health contexts. This paper introduces ProPHA, a reinforcement learning method for training health agents to proactively understand users during multi-turn dialogue interactions, with rewards that balance information gathering about users with adherence to best practices for clinical communication. We ground our experiments in the domain of sleep health, with a health agent attempting to understand users' sleep concerns. Small open-source models trained with ProPHA can exhibit improvements in information gathering ability by up to 16.6 percentage points, while maintaining strong conversational abilities. We use ProPHA to contribute insights for training health agents to support human well-being. 

---
# Lease: Certified Reuse of Sparse Attention Routes for Long-Context Decoding 

**Authors**: Sanjay Desai, Aditi Joshi, Nikhil Bansal, Kavita Sharma, Shreya Kulkarni  

**Link**: [PDF](https://arxiv.org/pdf/2612.21489)  

**Abstract**: Chunk-level sparse attention lets each head attend to a few key chunks, but during decoding the router still scores every chunk at every step. Routes change slowly, yet reusing them by query similarity or a fixed interval silently misses chunks that should enter. We present Lease, which leases a route with a few slack chunks and keeps it only while it can prove the route exact. Because prefix keys are frozen during decoding, a chunk's score moves by at most the query's drift times its key norm, and an envelope of these bounds reduces the proof to one comparison per step. When the test fails, norm and low-rank screens find every chunk that can still enter, and rescoring them repairs the route exactly; the same bounds order prefetching from host memory. On Llama-3.1-8B at 128K tokens, Lease reproduces the full router's route in every layer, head, and step, and hence its RULER, NIAH, and LongBench scores, while scoring 4.5% of the chunks; routing becomes $9.1\times$ faster and decoding $1.28\times$ faster, against 76.8--94.1% exact routes for heuristic reuse. With the KV cache offloaded, Lease decodes $1.80\times$ faster than per-step routing. 

---
# Write Before You Evict: Constant-Memory Streaming with a Causal Path to Old Content 

**Authors**: Aarav Sharma, Priya Nair, Meera Gupta, Rohan Mehta, Ananya Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.21479)  

**Abstract**: Streaming language models keep a few attention sinks and a recent window, which keeps generation stable with constant memory, but once a token leaves the window nothing it contained can affect a later output. We present Ledger, a training-free write path for evicted tokens. At eviction, each token is written into a fixed-size ledger of key--value slots: salient, novel tokens allocate a slot, a token with a matching key and a conflicting value overwrites it, so newer facts supersede older ones, and low-salience tokens are merged. The ledger is read next to the sinks and window with a capped share of each attention output, which provably bounds how far it moves the stable computation, and every surviving slot keeps a causal path to later outputs. We also make access measurable: a graded counterfactual access score, a horizon estimator with a finite-sample guarantee, and an intervention ladder. At 4,096 device states per head on Llama-3.1-8B, Ledger keeps the stability horizon of StreamingLLM beyond 1M tokens, extends its access horizon from 2K to 128K tokens, and raises 64K update accuracy from 11% to 65%, above eviction and merging baselines. InfLLM, which uses a CPU store, is more accurate but $3.8\times$ slower. 

---
# Humor Tax: Post-Training Improves LLM Humor But At What Cost? 

**Authors**: Killian Dunne, Jatin Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.21459)  

**Abstract**: Does post-training impose a measurable "humor tax" on language models? We start by separating three outcomes often conflated in humor evaluation: failure to produce a usable joke, funniness conditional on a valid attempt, and the repetition of responses elicited by the same prompt. Eleven open checkpoints spanning Tulu 3 and OLMo 3.1 training sequences, a Qwen2.5 base-instruct pair, and a same-base Llama-Tulu comparison generate repeated samples for 100 constrained clean and dark prompts. We use a human study of 2,330 pairwise judgments from 64 raters to compare base and final checkpoints and calibrate an LLM judge. Its prespecified OLMo/Qwen endpoint contrast provides confirmatory evidence; the calibrated LLM tournament maps intermediate stages, while embeddings and structured annotations measure diversity. The confirmatory OLMo/Qwen final-minus-base win-probability difference, combining human votes with deterministic scores for unusable outputs, is +0.262 (95 percent CI [+0.192, +0.331]); the LLM judge favors later checkpoints on five of seven adjacent comparisons among valid attempts. Yet semantic diversity contracts on six of seven transitions, and template reuse often increases. Darker instructions increase content intensity, but we detect no systematic moderation of relative checkpoint effects. Chain-of-thought narrows diversity without improving humor, whereas persona modestly broadens it with model-specific quality effects. The measurable tradeoff is higher conditional quality accompanied by lower within-prompt semantic dispersion and some template convergence. 

---
# ECHO-AI: An RTMS-Powered Multimodal In-Meeting Assistant with RAG and Vision-Language Grounding for Clinical Tele-Education 

**Authors**: Qianyi Li, Binglin Zhou, Ranjit Paintal, Laura Felix, Ashmita Grewa, Rui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21374)  

**Abstract**: Project ECHO (Extension for Community Healthcare Outcomes) connects specialists with community clinicians through case-based tele-education. During a live session on medications for opioid use disorder (MOUD), for example, participants may need to clarify a shared slide, recall a facilitator's earlier explanation, or consult relevant medical literature. Existing meeting assistants provide access to meeting content but lack integrated biomedical retrieval. We present ECHO-AI, a multimodal in-meeting assistant designed for clinical teleeducation within Project ECHO. ECHO-AI integrates real-time screen and speech capture with retrieval from PubMed and prior ECHO sessions, supporting both text and voice questions. Its evidence routing mechanism selects relevant sources, abstains from answering visual questions when screen content is unavailable, and checks PubMed identifiers against retrieved references. A separate web interface supports literature questions outside meetings. We evaluate ECHO-AI through objective metrics, LLM-as-a-judge, and human feedback. The results demonstrate the benefits of source-aware routing and suggest that ECHO-AI is a usable and educationally valuable in-meeting aid. 

---
# Combining Linguistic Priors and Semantic Constraints for Low-Resource Swahili Speech Recognition 

**Authors**: Hyunjoo Cho, Younghee Jeong, Mohamed Khattab, Adrianna Paszkowska  

**Link**: [PDF](https://arxiv.org/pdf/2612.21339)  

**Abstract**: Low-resource Automatic Speech Recognition (ASR) remains a significant challenge due to the limited availability of annotated speech data and high acoustic variability. In this study, we fine-tune a pre-trained multilingual XLSR-53 model on Swahili Mozilla Common Voice. On continuous read speech (Swahili Bible), decoding with a 5-gram KenLM language model as a linguistic prior reduces Word Error Rate (WER) by 34% relative to greedy decoding (31.79% to 20.98%). The same language model degrades performance on noisy, isolated digit utterances, where mapping hypotheses to the closed digit vocabulary is more effective: Levenshtein matching reaches 20.20% WER, while a multilingual MiniLM embedding mapping reaches 44.37%. We also report an exploratory LoRA experiment on a smaller wav2vec 2.0 Base model (54.29% vs. 24.53% WER for full fine-tuning), where the change of backbone confounds the comparison. We present this work as an empirical case study of decoding strategies in low-resource ASR rather than a unified end-to-end architecture. 

---
# Does Better Rationale Generation Improve Classification? Context-Aware Fusion and Dual-Head Reasoning Distillation for Small Language Models 

**Authors**: Guibin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21229)  

**Abstract**: Small language models (SLMs) offer an attractive balance between semantic understanding and inference cost for large-scale classification. However, numerical evidence extracted from contextual data is awkward to represent as text, and better generative reasoning does not necessarily imply better discriminative decisions. We investigate these challenges in query--product relevance classification with a context-aware dual-head framework. A lightweight multilayer perceptron integrates numerical statistics of the candidate set with a final-layer language-model representation, avoiding textual serialization of numerical features. A discriminative head predicts relevance, while the original language-model head provides structured teacher-rationale supervision during training. We further examine rejection sampling and group relative policy optimization (GRPO) for factor-level rationale optimization. Preliminary results on a query-disjoint binary adaptation of the public ESCI dataset suggest that numerical fusion improves ROC-AUC from approximately 0.69 to 0.70, with a further gain of approximately 35 basis points from joint rationale supervision. Subsequent GRPO increases agreement with teacher factors by approximately 100 basis points, while classification ROC-AUC and macro-F1 exhibit no discernible improvement in the preliminary comparison. These observations motivate evaluating generative supervision in terms of downstream decision utility rather than rationale agreement alone. The framework retains direct discriminative inference without autoregressive rationale decoding. 

---
# Can we make AI laugh? Comparing funniness ratings given by humans and machines 

**Authors**: Joe Toplyn, Ori Amir  

**Link**: [PDF](https://arxiv.org/pdf/2612.21158)  

**Abstract**: A conversational AI system is perceived as more humanlike when it exhibits a sense of humour. To achieve this, the system must not only generate humorous utterances but also recognise them and assess how funny a typical human would find them, enabling appropriate reactions to them. While prior work has advanced binary humour detection, little progress has been made in developing robust automated systems to measure the degree of funniness. To address this research gap, this paper compares methods for measuring how funny short texts are likely to be perceived by typical American adults. Those methods include numerical ratings by crowdsourced human evaluators, by naive and humour-theory-specific large language models, and by a hybrid AI system introduced in this paper, Witrater, which achieved the strongest overall agreement with the JEST funniness benchmark, ranking first on quadratic weighted $\kappa$ and among the top AI systems on Spearman's $\rho$. Additionally, our findings suggest that AI systems could assess the perceived funniness of short texts more effectively than crowdsourced human evaluators in some contexts, potentially advancing the development of conversational systems that can mimic a sense of humour so as to enhance human-computer interaction. 

---
# Task Flags or Geometry? Disentangling Input Conditioning, Dimensionality Budgets and Field Provenance in Text Embeddings 

**Authors**: Mounika Kamsali Veera, Aditya Mulik  

**Link**: [PDF](https://arxiv.org/pdf/2612.21118)  

**Abstract**: Text embedding pipelines rarely pass raw input to an encoder; instead, they add API task flags, inline instructions, truncation, and prepended document titles, mixing model quality with wrapper choices. We separate these factors across two Gemini API encoders (Gemini-001 and Gemini-2), two open encoders (BGE-small and E5-small), and TF-IDF on SciFact, STS-B, Banking77, and 20 Newsgroups. Our API probe shows consecutive releases change behavior without warning: Gemini-001 responds to taskType and title, whereas Gemini-2 accepts both parameters while returning unchanged vectors. Conditioning helps only through each model's trained interface, and linear probes absorb global shifts that hurt unsupervised retrieval and clustering by compressing vector geometry and narrowing cosine margins. When aligned cues conflict with inline instructions, the text overrides the flag and lowers SciFact nDCG@10 by 3.5-9.8 points on every encoder. Under Matryoshka slicing, 768-d vectors preserve quality; 128-d vectors with aligned flags keep coarse tasks near bare 3072-d levels, yet body-anchored retrieval drops sharply. Prepending titles inline helps claims that share title words but hurts body-anchored claims unless an honored API title field is used. 

---
# LESBench: Can Language Models Reliably Update Evidence Certainty in Living Evidence Synthesis? 

**Authors**: Joytun Tonny, Sajidur Rahman, Md. Faiyaz Abdullah Sayeedi, Saddam Mukta, Md Adnan Arefeen, Farig Sadeque, Swakkhar Shatabda  

**Link**: [PDF](https://arxiv.org/pdf/2612.21062)  

**Abstract**: Living systematic reviews are updated as new trials appear. At each update, reviewers decide for every outcome whether its GRADE certainty rating (a judgment of how much confidence the evidence supports) should change, and why. This step is done by hand, and existing benchmarks do not test it. We introduce LESBench (Living Evidence Synthesis Benchmark), built from the full version histories of ten Cochrane reviews and checked against the official PDFs. It contains 176 version-to-version outcome transitions and 1,409 questions in five task categories, from rating lookup to change explanation and abstention. Ratings rarely move (27% of transitions), and when they do, they do not follow the volume of evidence: 18 of the 22 downgrades happen while the number of studies grows. We evaluate four LLMs, three runs each, in four settings that differ only in the context given before each question, on the 967 questions all four settings share. Given the published rating, models answer 99.9% of questions correctly. Given the prior rating and the new trial reports (the real update task), they reach 52.0%, below simply copying the prior rating (59.0%), and they often abstain where a rating can be derived. A fourth setting adds the updated pooled estimate and a rating derived from it by GRADE rules, with a three-model vote where the rules cannot decide. Accuracy rises to 60.8%, what that rating alone scores (60.0%): the models answer correctly 97.4% of the time when it is right and 2.6% when it is wrong. Updating certainty from new evidence remains an open problem. 

---
# APREC: Adaptive Preservation with Residual Evidence-Grounded Correction for Event-Centric Multi-Document Summarization under Imperfect Supervision 

**Authors**: Mengna Zhu, Yan Yu, Zhenyu Song, Haoyu Yang, Mao Wang, Lei Hou, Jibing Wu, Juanzi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21019)  

**Abstract**: Event-centric multi-document summarization integrates facts scattered across news reports into comprehensive, concise, and source-grounded summaries, facilitating rapid understanding of complex events and supporting timely responses. Since manual annotation at scale is costly, some benchmarks attempt to construct data automatically, although the quality and utility of such data as supervision remain insufficiently examined. We therefore conduct a bidirectional audit of atomic event facts and identify substantial misalignment between source documents and reference summaries. The audit reveals systematic unsupported claims and omissions of salient information, which may make models trained directly on these references prone to reproducing the same deficiencies. To retain the scalability of automatic supervision while mitigating its limitations, we propose an evidence-grounded iterative correction framework, APREC, for event-centric multi-document summarization task under imperfect supervision. It first selects reliable training pairs using audit-derived criteria to obtain an adapted draft generator. During inference, it constructs a traceable evidence bank that links atomic facts to source spans, identifies unsupported claims and residual evidence, and applies constrained revisions while preserving verified content. A deterministic acceptance mechanism retains only revisions that improve source support or information coverage without introducing excessive changes. Experiments on the task-specific benchmark EventSum show that our framework consistently improves both text quality and event information coverage, with particularly strong gains of nearly 50% in causal and temporal recall compared with the baselines. Further analysis confirms the effectiveness of the core components of our method. 

---
# QVăn-30B: A Unified Bidirectional Vietnamese Speech, Historical Woodblock Vision, and Chu Nôm Cultural Heritage Model 

**Authors**: Van Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.20962)  

**Abstract**: Preserving Vietnam's millennium-old Chu Nom (Han-Nom) documentary heritage requires simultaneous mastery of rare CJK Extension A-F ideographs, degraded vertical woodblock scans, bidirectional Chu Nom <-> Quoc ngu philology, and tonal Vietnamese speech. We introduce QVan-30B (vantbhp/QVan-30B, ~29B parameters), a single-repository multimodal open-weight model uniting a Stage-1 LoRA-merged PhoWhisper-large speech encoder, a SwiGLUAudioProjector (1280->5120), an expanded 260,096-token Qwen3.8-27B backbone (+6,144 Chu Nom ideographs; 48 Linear Gated-DeltaNet + 16 Full-Attention layers), and a 6-tone F0-aligned ProsodyHiddenProjector paired with 48 kHz VieNeu-TTS-v3-Turbo. We further contribute a 2D Kronecker Fused Triton TurboQuant kernel (FWHT + Lloyd-Max + 1-bit QJL) compressing only attention KV tensors while preserving linear/SSM states intact, alongside a controlled A/B cross-domain multi-agent evaluation pairing QVan-30B with VME-LTF-Large-1.1 across 24 held-out tasks. On held-out NVIDIA H100 NVL benchmarks, QVan-30B reduces Chu Nom token fertility by 1.177x (1.118->0.950 tok/char), achieves 88.32% character accuracy (16.83% CER) on NomNaOCR historical woodblocks, 16.56% CER on Nom -> Quoc ngu (31.0% exact line match on Quoc ngu -> Nom), 95.56% empty-system-prompt guardrail pass rate (100% sovereignty, 100% identity), 37.64 dB mean SNR with 3.49% PhoWhisper round-trip CER across 12 generated 48 kHz dialogue WAVs, and 16.31 tok/s E2E throughput (5.172x KV compression) via Fused Triton TurboQuant. We transparently document v1.0 limitations--specifically 30s Whisper padding hallucination in zero-shot Audio-In ASR and single-character over-decomposition on Vietnamese reduplicatives during <think> traces--to guide reproducible v1.1 improvements. 

---
# Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap 

**Authors**: Jiahao Cui, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20932)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves reasoning models by optimizing an automatic verifier, but the policy may learn wrong answers the verifier accepts while the reward keeps rising. While existing approaches primarily focus on verifier type or policy drift, how to know when to trust the reward without labeling every answer remains an important challenge. Our analysis reveals that hacking is decided not by the verifier alone but by how often it accepts a wrong answer relative to how often the policy solves the problem. Based on this finding, we propose a static screen that compares the two rates before training, and the accept-weighted error (AWE), which monitors training with a probe trained once on sparse labels. Experiments demonstrate that the same code unit tests resist hacking on problems the policy can solve and are hacked on the rest, as the screen largely predicts for held-out policies. AWE detects hacking where the policy-side detectors we test stay weak, late, or non-discriminative, and can fire before hacking reaches its midpoint on LLM judges. 

---
# CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models 

**Authors**: Wenjie Yang, Shaobin Shi, Zhifeng Hao, Boyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20920)  

**Abstract**: Grammar-constrained decoding is widely used to generate structured outputs that must satisfy explicit formal constraints. However, grammatical validity alone does not resolve semantic competition among multiple legal structural branches. Standard grammar-constrained decoders primarily enforce validity by eliminating invalid tokens, but do not revise the model's preferences among the remaining legal alternatives. Consequently, a model may select a task-inconsistent yet grammatically legal branch, producing an output that satisfies the grammar but fails the task. To address this limitation, we propose \emph{\textbf{CliGen}}, short for \emph{\textbf{Layer-Contrastive Intervention for Grammar-Constrained Generation}}, a training-free decoding method for improving branch selection in grammar-constrained generation. CliGen aggregates layer-wise legal-token predictions into a grammar-induced action space, dynamically selects the intermediate layer that maximally disagrees with the final-layer action distribution, and selectively reweights legal actions when this disagreement exceeds a threshold. The adjusted action distribution is then projected back to the legal-token space through a minimum-KL projection that preserves within-action token proportions. CliGen requires no parameter updates, additional Transformer forward passes, backtracking, or regeneration. Experiments on Text-to-SQL, privacy-preserving generation, and natural language-to-visualization across seven models from three model families show that CliGen improves task-specific performance with low inference overhead. On Text-to-SQL, compared with validator-guided backtracking, CliGen improves execution accuracy by up to 33.7 percentage points while reducing inference latency by up to 71.9\%. 

---
# DIGE: Granularity-Decoupled On-Policy Distillation for Reasoning Tasks 

**Authors**: Rongchuan Mu, Zexin Wang, Qianyu Wang, Jiafeng Liang, Haoyuan Xu, Zhenyu Hu, Zhihao Zhu, Yaqi Li, Chenxing Li, Liqun Liu, Ming Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20878)  

**Abstract**: On-policy distillation (OPD) mitigates exposure bias by training on student-generated rollouts while providing dense token-level teacher supervision. However, because the teacher signal is conditioned on student prefixes, it remains local and provides limited guidance on how intermediate decisions affect the final answer. Existing privileged OPD methods introduce additional information during training but typically conflate heterogeneous signals and optimize them at the same granularity. We propose DIGE, a granularity-decoupled on-policy post-training framework for reasoning tasks, consisting of two stages. In Stage I, DIGE uses the ground-truth answer as privileged information and decomposes the privileged distillation signal into an imitation signal and an information signal. The former captures the distributional discrepancy between the student and teacher, whereas the latter measures how each token changes the teacher's belief in the ground-truth answer. DIGE optimizes the imitation signal at the token level and the information signal at the reasoning-step level. It further uses discounted future-information returns to assign credit from later reasoning steps to earlier ones. Stage II removes the teacher and continues self-improvement through reinforcement learning with verifiable rewards (RLVR). Across nine benchmarks, DIGE achieves the highest average performance among all evaluated post-training baselines for both model sizes, improving the initial 4B and 8B models by 24.33 and 21.77 percentage points, respectively. The resulting non-thinking models attain comparable performance to their thinking-mode counterparts. 

---
# Can Token Backbones Read Fixed Affective Features? 

**Authors**: Yidan Huang, Fei Wang, Yuwen Bu, Ge Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20841)  

**Abstract**: Many affective-computing benchmarks provide fixed text, acoustic, and visual feature vectors produced upstream, then compare downstream readers of those released coordinates. This changes the question in experiments with large multimodal models (LMMs): without the native perception stack, is a pretrained token backbone doing multimodal understanding, or is it reading a non-native dense evidence code? We formulate this regime as an external dense evidence interface problem and use coordinate-native feature-space readers to mark supervised reading without token translation. On IEMOCAP and CMU-MOSEI, we use direct feature-to-token projection as a baseline and test how performance varies with token-statistic compatibility, evidence-slot bandwidth, missing-evidence semantics, reader routing, and dataset evidence structure. We instantiate this view with TEAL (Tokenized Evidence Alignment), a family of typed evidence-token interfaces with native-statistic calibration, learned missing tokens, slot expansion, semantic heads, and optional low-rank adaptation (LoRA) of the reader. Boundary controls show that no-backbone and random-init readers can match or exceed pretrained-frozen readers, so pretraining alone is not a stable source of performance in this short fixed-feature protocol. IEMOCAP shows an interface-sensitive gap reduction: widened evidence slots and reader adaptation reduce the token-translation gap. CMU-MOSEI gives the boundary case: gains are weaker and less monotonic, consistent with released features that are more text concentrated. These results position fixed-feature affective recognition as a diagnostic testbed for reading non-native dense evidence with token backbones. 

---
# Swiss-Bench PII (SBP-004): HelveticPII, a Multi-Layer Benchmark for Offline Multilingual Swiss Document Redaction Beyond Flat-Text NER 

**Authors**: Fatih Uenal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20774)  

**Abstract**: Flat-text PII benchmarks miss three failure classes in Swiss document redaction: checksum identifiers next to legal citations that must stay readable, non-text leaks (QR-bills, scans, embedded images), and spreadsheets. HelveticPII is a versioned benchmark that tests all three, with synthetic, external, and forensic suites and 318 human-verified real Swiss files. I compare six open-source detector configurations and nine local LLMs, including the Swiss Apertus models, with CH-RefStack, a closed-source reference pipeline. In a held-out evaluation, CH-RefStack was frozen and run once on new public documents in five languages, annotated by a frontier language model and verified by the author. On the 80 documents of the main analysis, it masks 99.1% of core PII characters (names, contacts, birth dates, case IDs) and misses 5 of 924 core entities entirely, against 65.1-85.6% and 175-411 for the open detectors; its all-PII F1 is 85.2% against 48.3-64.1%. On the three failure classes: it leaves 0 of 101 AHV numbers exposed in private files and keeps 86.1% of legal-citation characters readable; it passes 98 of 100 preregistered export tests, 68 of which fail without its QR and embedded-media guards; and local LLMs reading spreadsheets as flat text leak 56-88% of entities. On private prose, local LLMs of up to 169 GiB trail the 0.78 GiB pipeline by 14-56 points of recall. On 124 public documents, the two Apertus 8B models (community 8-bit conversions) leak 53.4% and 75.0% of entities against 18.3% for CH-RefStack; the newer one erases only 2.8% of legal citations. The cost is precision: mmBERT-base masks less non-PII text (0.8% vs. 2.6%). In a timed pilot with one reviewer on ten complete municipal documents, correcting the pipeline's marks took 61% less time than marking by hand. Code, scorers, and frozen results are released; version 1.0 is a first release that will grow. 

---
# Extracting Token-Level Rules from Frozen Transformers with BP-SOM 

**Authors**: Antal van den Bosch  

**Link**: [PDF](https://arxiv.org/pdf/2612.20738)  

**Abstract**: We revisit BP-SOM, a learning algorithm from the 1990s that trains a hidden layer together with a self-organising map (SOM) of its activations, as a tool for reading a frozen Transformer. A small probe, shared by all layers, assigns every token an evidence vector; a sentence is classified by the sum of its tokens' evidence, so the probe learns from sentence labels which tokens matter. The SOM turns the probe's hidden layer into $20 \times 20$ discrete cells. Cells whose tokens come almost only from sentences of one class become class cells. On sentiment (SST-2), question classification (TREC) and subject-verb agreement in GPT-2, class cells are 90-98% precise, and removing their tokens from the input changes the decision two to five times as often as removing random tokens. In GPT-2, swapping the grammatical number of the tokens in class cells flips the model's own next-token choice in 96% of prompts, against 27% for random tokens. Two case studies show that the cell of a token is determined by its context in a way that can be tested by deletion: a quantity word after how moves it from a description cell to a numeric cell, and a negator before a polar word removes it from its polarity cell without moving it to the opposite one. We also report what does not work. Class cells select the same tokens as the probe's own strongest evidence, the BP-SOM training signal helps over a silent SOM on only part of the measures, and on natural language inference no class cell forms at all. 

---
# Trust-Region Residual Alignment: Dynamic Meta-Alignment for Embodied Agents 

**Authors**: Saptarshi Pani, Jotiraditya Banerjee, Rajdeep Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20734)  

**Abstract**: Many ways of aligning an embodied agent with human input, including behavior cloning, inverse reinforcement learning, preference fine-tuning, and fixed-blend shared autonomy, reduce the question of how much to trust a person to a single global weight. A human teacher is not uniformly reliable. Guidance can be clear in one state and ambiguous or unsafe to extrapolate in another, and across several users genuine preferences conflict. We present Trust-Region Residual Alignment (TRRA), a meta-alignment architecture that picks an alignment strategy per state. A conformal calibration over human input certifies a reliable region, where the agent imitates under a trust-region constraint, and a frontier, where it falls back to an independent safety layer and to human oversight. We are careful about what the certificate means. It gives distribution-free marginal coverage for an input-consistency score and not a guarantee of intent, action safety, or per-state reliability. A spectral consensus step with an explicit sign test separates preferences shared across users from individual ones and feeds both into the objective. We give the conditions under which training reaches an approximate stationary point, state the assumptions the safety layer needs, and treat the manipulation boundary as a design principle backed by an audit. Across five simulated benchmarks with a shared safety layer, two multi-operator corpora, and a counterbalanced study with 22 analyzed participants, TRRA raises task success by 5.1% over the strongest safety-matched baseline and lifts worst-user satisfaction from 0.49 to 0.74 at no cost to the mean. 

---
# MSFC: Learning Utility-Aware Context Selection for Tool Calling in Large Language Models 

**Authors**: Shiwei Chen, Qian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20687)  

**Abstract**: Equipping large language models (LLMs) with reliable function-calling capabilities remains challenging due to the mismatch between semantic similarity and the actual utility of in-context demonstrations. In this work, we propose Memory-Selection-based Function Calling (MSFC), a parameter-efficient framework that improves tool invocation via utility-aware memory selection at inference time. MSFC first retrieves candidate demonstrations from a memory bank and then applies a learned reranker to estimate their structured-call utility, aligning memory selection with function-name correctness and argument grounding rather than surface-level similarity alone. The selected memory items are subsequently integrated into structured prompts to guide LLMs in producing accurate function names and arguments. To support rigorous evaluation, we construct a unified benchmark from ToolACE, Hammer, and xLAM, and use complementary metrics, Acc-L0 and Acc-L1, to capture exact-match correctness and fine-grained argument-level accuracy under heterogeneous function schemas. Across three Qwen3.5 model sizes, MSFC scores higher on both metrics than Zero-Memory, Static-Memory, Dense-Select, Sparse-Select (BM25), and the two cluster-based baselines. On Qwen3.5-9B, selecting four demonstrations yields higher scores than selecting one or eight from a pool of 32 candidates. 

---
# Where Pashto ASR errors come from: read versus unscripted speech, variety, orthography and script 

**Authors**: Hanif Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.20675)  

**Abstract**: Published Pashto speech recognition results come from read speech or broadcast news, and a single word error rate (WER) mixes several error sources. We evaluate eleven systems (four multilingual models, seven Pashto fine-tunes) on FLEURS read speech and on 9.3 hours of unscripted Pashto from 31 speakers of three varieties in the Omnilingual ASR Corpus, unseen in training by all but OmniASR. Headline results exclude 46 clips whose transcripts the author's audit found not to record the speech; the main rankings hold with them kept. We separate errors by source, with speaker-level intervals and Holm-corrected tests. Read-speech rankings do not hold. SeamlessM4T is 8.7 to 9.0 points behind the best fine-tuned systems on FLEURS but 5.5 to 6.2 points ahead of them on unscripted speech, and a third-party Whisper fine-tune shows the same reversal. OmniASR, trained on this corpus, does not beat them on held-out speakers. For the strongest systems, 18 to 33% of substitutions differ from the reference only in one of Pashto's five yeh letters. A blind, author-led native-speaker audit of 300 such substitutions finds 62% are real errors on grammatical endings and 34% lie in the references, whose spelling is non-standard far more often in Southern (39%) than Central (5%) transcripts. Variety explains at most 26% of per-speaker WER variance. Whisper large-v3 scores near-perfect script fidelity yet writes almost no Pashto-specific letters, so a script check alone passes non-Pashto output. One runaway output adds 3.2 points to a system's WER. We release all hypotheses, annotations and code. 

---
# Uncovering Multilingual Forward-Pass Representation Dynamics across LLMs 

**Authors**: Ayu Purwarianti, Antonio Natthan Krishna, Wilson Tansil, Hanif Muhammad Zhafran, Muhammad Risqi Firdaus, Nur Ahmadi, Achmad Imam Kistijantoro, Rahmat Mulyawan, Dessi Puji Lestari, Mehdi Saligane, Gregory Kielian  

**Link**: [PDF](https://arxiv.org/pdf/2612.20658)  

**Abstract**: Interpretability studies of multilingual large language models (LLMs) have suggested a recurring layer wise hierarchy in which language-dependent signals dominate the early and late layers, while intermediate layers tend to encode more language independent semantics. However, a systematic study that identifies where representations converge and diverge, particularly across diverse open-weight large language model families, remains limited. We analyze multilingual text representations from FLORES+ by extracting last token activations across layers and measuring cross-lingual representational geometry using silhouette scores, complemented by dendrograms. We study 79 languages spanning diverse linguistic properties and evaluate 6 LLMs varying in architecture and property. We find that Residual Post MLP representations yield clearer and more stable trajectories than other extraction points, making multilingual interpretability analysis more reliable. We also show that interactions among multilingual text representations depend on certain specific factors related to both the linguistic features of the inputs and the architectural design choices of the models. Our study establishes a foundation for large-scale model interpretability analysis and provides groundwork insights for the further development of large language models. 

---
# Named Entity Recognition for Saraiki with Multilingual Transformers 

**Authors**: Muhammad Amin Nadim, Usman Nawaz, Raffaele di Fuccio, Muhammad Junaid Iqbal, Emanuele Marsico  

**Link**: [PDF](https://arxiv.org/pdf/2612.20648)  

**Abstract**: Saraiki is a low-resource Indo-Aryan language with limited computational resources, and named entity recognition (NER) for Saraiki remains largely underexplored. We add manual BIO entity annotations to an existing Saraiki POS corpus while retaining its tokenization and dataset splits. We benchmark XLM-RoBERTa-base, multilingual BERT-base cased, and multilingual DistilBERT. Each model is fine-tuned with subword-aware label alignment and evaluated using entity-level precision, recall, and F1-score. Across five random seeds, XLM-RoBERTa-base achieves the highest mean test F1 of $72.67 \pm 2.25$\%, compared with $71.22 \pm 1.89$\% for multilingual BERT-base cased and $68.12 \pm 0.99$\% for multilingual DistilBERT. Entity-level analysis shows that XLM-RoBERTa-base achieves mean F1 scores of 80.85\% and 82.39\% for person and location entities, respectively. However, organization recognition remains challenging because of severe class imbalance. Our results introduce an initial benchmark for Saraiki NER and demonstrate the effectiveness of multilingual pretrained Transformers for low-resource sequence labeling. 

---
# Clocked HRM: A Two-Timescale Hierarchical Reasoning Model 

**Authors**: Yerzhigit Issa, Alua Makpyr, Nurdana Bakytzhan, Asylnur Isagali, Arlan Baikurazov, Makhambet Aldabergenov, Sanzhar Kali, Marua Makpyr  

**Link**: [PDF](https://arxiv.org/pdf/2612.20623)  

**Abstract**: Language-model agents spend much of their time re-reading long, growing conversations. Serving them well requires three properties at once: decoding speed close to a dense Transformer, compatibility with prefix caching, and a compact summary of the past. We present Clocked HRM, the architecture behind Theia Eos. Clocked HRM splits the fast path into two stages with different views of the context: a first stage that reads the whole document with full attention, and a second stage that sees only a local window plus one final global layer. The stages are connected by a slow recurrent module with a fixed-size state, updated at clock ticks and at boundary tokens such as line breaks and role and tool-call markers, an idea inspired by the hierarchy of timescales in the cerebral cortex. This information barrier turns the slow module from an ignored component into a load-bearing one (disabling it increases the loss by 1.1-1.7 nats at the small scale and by 1.9 nats at 0.5B). In a single comparison at 0.5B parameters, Clocked HRM (with 5% more parameters than the baseline) improves on a dense Transformer by 0.005 bits per byte (about 0.7%) on multilingual text and code at equal training tokens, at the cost of 13% lower training throughput; at equal training time the dense model remains ahead. A trained checkpoint decodes at about 445 tokens/s with a 10k-token context on a single H100 GPU and works with prefix caching (97.7% cache hit rate on agent traces, time to first token reduced from 133 to 68 ms for a 13.6k-token prompt). 

---
# Capable Yet Inaccessible: Strategy Collapse in Multi-Strategy Large Language Model Reasoning 

**Authors**: Sunbowen Li, Dandan Song, Yinuo Ge, Haopeng Li, Jingxuan Li, Qiaohan Wang, Xuanning Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.20613)  

**Abstract**: Large language models (LLMs) are often trained on diverse reasoning trajectories to solve problems with multiple strategies. Yet without explicit instructions, models frequently exhibit strategy collapse, repeatedly relying on one strategy even when they can execute another if prompted. We study this gap between execution capability and autonomous choice in verifiable symbolic search (breadth-first vs. depth-first) and in natural-language Euclidean geometry (synthetic vs. coordinate proofs). In symbolic search, a prompt-trained model solves 98% of problems without prompts yet never autonomously covers both strategies on the same problem, despite executing the neglected strategy more accurately when prompted. Controlled interventions trace this gap to the first step where the strategies diverge: guiding that single legal step without prompts substantially restores neglected-strategy execution (up to 95.9%), and supervising this early fork restores dual-strategy coverage to 86%--88% across training seeds, while revealing trade-offs with tagged execution. In geometry, where coordinate proofs dominate training length and reliability, omitting training prompts intensifies coordinate concentration (57% to 87%) and forcing mixed strategies lowers accuracy under equal compute. Overall, autonomous accessibility is distinct from execution capability: unlocking diverse reasoning requires supervising early branching decisions, while turning diversity into test-time gains requires reliable, complementary strategies. The symbolic experiment environment is available at this https URL. 

---
# Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs 

**Authors**: Qi Lu, Shiyan Tong, Shujie Li, Sen Li, Likun Shi, Xiaolong Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20573)  

**Abstract**: Hybrid language models interleave recurrent linear layers with few softmax layers, cutting key-value (KV) cache memory by three quarters to preserve long-context accuracy. Yet existing standard evaluations leave one question untested: whether linear layers support standalone prefix retrieval or rely on retained softmax caches. Evaluating causal prefix isolation across eight distilled 75%-hybrid Qwen3-4B models and pretrained Qwen3.5-4B and Granite-4.0-H-Micro shows every model drops to zero standalone exact recall when softmax prefix caches are masked despite strong intact-cache accuracy. We attribute this to softmax free-riding in 75%-linear hybrids, alongside coupled path dependence in 90%-linear Granite and correlated-key cross-talk. To address this, we introduce the Covariance-Whitened Key Delta Network (CW-KDN), which allocates an online precision state across U-shaped intake and hub layers via a chunk-parallel Cholesky-Woodbury solver with cross-chunk adjoints and bounded step sizes, and Full-KV-to-Recurrent Disentangled Distillation (FK2R), which masks softmax prefixes under selective-plasticity dual-horizon anchoring. Under matched distillation, CW-KDN beats baselines at one quarter KV cache while cutting 64K memory and prefill latency below native attention. After FK2R, CW-KDN unlocks 85.2% 16-fact recall and 87.5% prefix with 75.0% 7-digit 8K RULER transfer while lifting perplexity, MMLU, and GSM8K. Our code is available at this https URL. 

---
# One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering 

**Authors**: Shuhe Wang, Yulia Otmakhova, Jey Han Lau, Eduard Hovy  

**Link**: [PDF](https://arxiv.org/pdf/2612.20485)  

**Abstract**: A steering vector is as good as the contrastive prompts it is constructed from, but how those prompts are designed is rarely treated as a choice in its own right. We compare three contrast formats on the same source-target concept pairs: multiple-choice questions (MCQ), which varies a committed answer label; the Hangman format, which varies a list of related words; and Winograd-style contrasts, which we introduce, where the two prompts differ only in one event-structural variable such as the agent or the order of two compared entities. Across three lexical steering tasks (causal attribution, comparative magnitude and negation), we find that Winograd vectors generally perform the best in both steering success and minimal damage to unrelated contexts. To understand their nature, we experiment with sparse-autoencoders and a counterfactual completion metric, and find that all three vectors encode the core concept but each adds a component of its own: relational for Winograd, lexical for Hangman and an answer-label format for MCQ. Given these results, we suggest treating the contrast formats as a deliberate design choice, as they encode different signals that will be passed on to the steering vectors. The dataset and code can be found at this https URL 

---
# Towards Edit-Adapted LLMs: Learning to Use Edited Knowledge for Multi-Hop Reasoning 

**Authors**: Zilu Dong, Xiangqing Shen, Jianfei Yu, Rui Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.20468)  

**Abstract**: Knowledge editing writes new knowledge into a language model through local parameter modifications, but direct-edit success does not guarantee that the model can use this knowledge in dependent multi-hop questions. We propose Edit-Adaptation Training, which uses a single training run to learn adaptation parameters reusable across subsequent knowledge updates. During training, we temporarily apply different parameter edits and supervise the edited model on multi-hop questions that depend on the current updates. We train on the Wikidata-derived Multihop Trainset and evaluate two base models with six parameter editors on the full MQuAKE-CF-3k-v2 benchmark. Edit-Adaptation Training improves Multi-hop Accuracy in all 12 combinations; for Qwen2.5-1.5B + ROME, it increases accuracy from 9.67% to 53.24% while preserving Direct Edit. The learned ability also transfers to unseen relation combinations and knowledge updates from different sources while largely preserving general capabilities. These results show that a single run of Edit-Adaptation Training enables models to use knowledge written by subsequent parameter edits more reliably in multi-hop reasoning. 

---
# Arc-Length Neural Swipe and Tap Decoding Across Alphabetic and Brahmic Keyboards 

**Authors**: Mike Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.20442)  

**Abstract**: Neural swipe decoders trained on time-resampled touch streams perform well when touch callbacks arrive evenly, yet mobile event delivery can stall during host-app UI work, bunching samples together. Scaling a single keyboard binary across dozens of scripts also strains compact 1-byte tries once Indic abugidas exceed 64 non-ASCII symbols. We describe a zero-copy mmap C++ keyboard engine supporting tap and swipe input across 91 alphabetic and abugida languages (96 language packs, 180 layouts) within 320 KiB of dirty heap. Building on FUTO Swipe's 2D cosine-basis CTC spatial head, we discard touch timestamps and parameterize trajectories by equispaced arc-length differential geometry in a 1.49 MiB FP16 convolutional encoder. In matched-capacity comparisons, temporal resampling retains a 1.25 percentage-point advantage on low-jitter traces with language context, but an injected 80 ms UI stall lowers its Top-1 accuracy by 1.73 percentage points (3.23 percentage points context-free), whereas arc-length features remain unchanged and reach 93.03% Top-1 across 46,204 public English test swipes. Separately, reclaiming 90 UTF-8-disjoint byte codes under a 96-symbol per-pack ceiling preserves 1-byte trie transitions across all packs. On retargeted swipe trajectories for a 48-key Hindi Devanagari layout, the shared encoder achieves 96.01% in-vocabulary Top-3 recall without language-specific retraining. 

---
# When Fewer Experts Generate More Tokens: Routing Gain and Stopping in Reasoning MoEs 

**Authors**: Yongqin Zeng, Sicheng Pan, Jiale Wang, Hai-tao Zheng, Peng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20396)  

**Abstract**: Reducing the number of active experts in a reasoning mixture-of-experts model can make decoding faster but answering slower. On Qwen3-30B-A3B, switching from eight experts to four increases fixed-length throughput by 6% at batch size 32 with 512-token prompts. Yet the model generates 15% more tokens per MATH-500 problem and takes longer to finish the batch. Across 3,168 sampled GPQA responses, the fraction that have ended their thinking segment by token 8,192 falls from 56.4% to 41.0%. At two experts, renormalizing the surviving weights also suppresses the closing delimiter at positions where the full model emitted it. Restoring either the magnitude or the direction of the expert output partially reverses this effect. When continuing unfinished GPQA traces, restoring direction alone yields a completion rate close to that of full routing but 26.3 percentage points lower accuracy. Keeping the original weights at four experts yields speedups of 1.26 to 1.32 on MATH-500, GPQA and multilingual reading comprehension, though the data do not establish that accuracy is preserved. In two MATH-500 replay experiments, shorter outputs account for 55-66% of the log speedup. Evaluating expert reduction therefore requires measuring both the workload a model generates and the correct answers it delivers. 

---
# SuiChat-CN: A Chinese Dataset for Suicide Risk Assessment in Public Telegram Group Chats 

**Authors**: Qing Xia, Jiaqi Zhu, Mingxuan Li, Yanrong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20388)  

**Abstract**: Mental health issues, particularly suicide, remain a major global public health challenge, causing about 720,000 deaths annually and making effective risk detection urgently needed. While prior work has focused on social media posts, suicide-related discussions are increasingly moving to Telegram group chats, where fragmented and multi-party conversations render monitoring difficult. Chinese, one of the world's most widely used languages, also lacks a dedicated group-chat resource for this task. To fill this gap, we develop SuiChat-CN, a Chinese dataset for suicide risk assessment with 7,032 chat segments across five risk levels. We collect public Chinese suicide-related group chats, extract and validate signal words, construct segments through bidirectional context expansion, and annotate each segment through a human-LLM collaborative process. Based on SuiChat-CN, we analyze the characteristics of signal words and evaluate both PLMs and LLMs. Experimental results show that fine-tuned LLMs achieve the best overall performance, while PLMs remain useful under resource-constrained conditions, suggesting that different model families have complementary values. Ablation studies confirm that both signal words and conversational context, as highlighted by SuiChat-CN, are important for risk detection. SuiChat-CN provides a benchmark for supporting early warning in group-chat settings. 

---
# Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say 

**Authors**: Zhiyun Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.20371)  

**Abstract**: Fine-tuned to give an image a new name, vision-language models (VLMs) say it every time, yet Qwen3-VL-4B answers only 16.7% of follow-up questions about the entity, and 72.7% once that name is placed at the start of its answer. Standard metrics score the name, not the knowledge. VLMs look up knowledge by what they see, not what they say: retrieval runs through the address, a mid-layer representation of the perceived entity, while the name is read out downstream. In unedited models, transplanting another entity's mid-layer image states transfers its facts, while silencing the name does not remove them. Existing editors rewrite the name, leaving the image at its old address, and standard locality on unrelated inputs misses name spillover onto look-alikes. ReAddress moves the address without name supervision, then reads the name out of it, reaching 55.9% on Qwen3-VL-4B follow-up questions and beating every weight-editing baseline there and on Gemma-3-4B. 

---
# From Language to Weights: Models Can Inspect And Control Their Own Learning 

**Authors**: Linas Nasvytis, Barak Widawsky, Usha Bhalla, Satchel Grant, Vasudev Shyam, Ekdeep Singh Lubana, Siddharth Boppana, Thomas Fel, Atticus Geiger, Simon Jerome Han, Owen Lewis, Thomas McGrath, Ben Prystawski, Connor Watts, Noah Goodman, Judith E Fan, Jack Merullo  

**Link**: [PDF](https://arxiv.org/pdf/2612.20352)  

**Abstract**: Language models can learn from their own experience using reward signals, but reward alone does not reveal what strategies a model has learned: it may acquire exploits alongside useful skills. We study how models can improve task performance while inspecting and controlling which strategies they consolidate into their own weights. We first show that models can learn strategies as modular, individually tested natural-language insights and consolidate them through insight distillation: fine-tuning on solutions generated using those insights. Insight distillation preserves in-context performance gains almost exactly, outperforming rejection-sampled fine-tuning (R-SFT) on all 12 task-model pairs and tuned GRPO on 10 of 12 at matched rollout budgets. We then show that models can inspect and control their learning: they can identify and remove insights before distillation, reducing performance gains on a specified skill while preserving gains on others. They can also identify and remove harmful insights, reducing the transfer of hacking behaviors into their weights. Leveraging this ability, we introduce CORE Alignment, in which models learn their own alignment principles in natural language alongside task-solving insights. Models judge their attempts as honest or hacking, then contrast them to write principles that discourage hacking. Both insights and principles guide the solutions used for distillation. This substantially reduces reward hacking relative to insight distillation alone and improves honest task performance over the base model in all 12 task-model pairs. In contrast, GRPO trained on the same reward learns to hack in most pairs and achieves a lower honest success rate than CORE Alignment in 11 of 12 settings. These findings show how learning in natural language can give models transparent control over their learning, connecting capabilities and alignment in one learning process. 

---
# CogFaith: Counterfactual Auditing of LLM Rationales for Cognitive Screening from Language 

**Authors**: Xuan Zhang, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20329)  

**Abstract**: Large language models (LLMs) are increasingly explored for language-based cognitive screening from picture-description speech, such as the classic Cookie Theft task, and can provide natural-language rationales alongside their predictions. In clinical and caregiving settings, these rationales are not incidental: they may shape how clinicians interpret a cognitive change or plan follow-up care, so whether a model's stated reasons actually reflect its underlying judgment is a practical safety concern, not just an interpretability curiosity. We introduce CogFaith, a counterfactual framework for auditing the behavioral faithfulness of LLM-generated rationales. For each transcript, the target LLM produces a prediction and free-form reasons with cited evidence; the reasons are mapped to cognitive-linguistic categories, the cited evidence is locally removed, and the same model re-evaluates the edited transcript. We evaluate four LLMs on 100 PROCESS-2 transcripts (50 healthy controls, 50 dementia). Of 124 valid counterfactual interventions, 29.8\% changed the original prediction, compared with 0/32 cosmetic placebo edits and 11/124 (8.9\%) length-matched deletion placebo edits. Non-flipped targeted edits also produced small confidence shifts away from impairment across all four models. In 16.4\% of testable rationales, the cited evidence did not even contain the claimed phenomenon. These results indicate partial behavioral faithfulness: self-cited evidence influences model behavior, but plausible rationales do not always determine the final judgment. 

---
# Scaling up humour understanding? Frontier LLMs increasingly reproduce professional comedians' structural sensitivity to joke variants 

**Authors**: Ori Amir, Christian F. Hempelmann, Willibald Ruch  

**Link**: [PDF](https://arxiv.org/pdf/2612.20317)  

**Abstract**: There is ongoing debate in the literature about the extent to which large language models (LLMs) understand verbal humour. Much prior work has relied on prompting LLMs to explain jokes or generate humorous content, yielding mixed evidence of comprehension versus surface-level pattern matching. We introduce a novel methodology that sidesteps explicit explanation: we assess whether LLMs' implicit similarity judgements between anchor jokes and systematic variants align with human judgements, using the General Theory of Verbal Humour (GTVH) framework (Attardo & Raskin, 1991). Models rated anchor-variant pairs (1-4 scale) across six Knowledge Resources (Language, Narrative Strategy, Target, Situation, Logical Mechanism, Script Opposition) in three joke families. We compared 13 frontier LLMs (from OpenAI, Anthropic, xAI, Google, Qwen) against two published human benchmarks: professional comedians (Cain et al., 2024) and non-expert controls (Ruch et al., 1993). State-of-the-art models achieved high alignment with comedians (Spearman $\rho$ = 0.94-0.97), substantially outperforming earlier generations ($\rho \approx$ 0.76). Generational analysis revealed strong improvement in comedian alignment ($\beta$ = 0.09, p < 0.001), with early models recapitulating the shallower similarity judgement pattern of controls. Given the particular snapshot of models available in early 2026, the generational effect is only present when alignment is measured against comedians rather than controls. These findings suggest that the newer models' design, training, or scale increasingly captures the model of hierarchical structure of verbal humour as understood by expert humans. 

---
# ReCoIL: Recognition-Control Inertia in Looped Language Models 

**Authors**: Wang Rui  

**Link**: [PDF](https://arxiv.org/pdf/2612.20316)  

**Abstract**: Does a model act on what it recognises? In looped language models it often does not: the trace states that a premise is missing, then keeps computing toward an answer. We call this recognition-control inertia: as the trace repeats a direction it acquires a behavioural inertia, so every position on the prefix carries higher probability for continuing the commitment than for abstaining. Recognition stays local and surfaces early, while control is distributed across the accumulated prefix, so token-level divergence computed there degenerates into local agreement or a correction that decays along the chain. Looped models are the natural setting: a single set of weights generates the long traces inertia needs, and depth varies compute without touching parameters.
The same structure also makes the inertia actionable. Pre-Commitment Distillation (PCD) moves supervision ahead of the inertia: it cuts the student's own prefix at the first repeated n-gram, splices on the teacher's refusal tail, and trains with response-only cross-entropy and EOS-weighted termination. Probing Ouro-2.6B-Thinking confirms the mechanism. At the commitment point the teacher itself continues the answer while abstention stays negligible, and no local structural intervention recovers an abstention signal. Applied before that point, supervision takes effect: the adapter abstains cleanly on long-trace items, stops instead of looping, and carries over to held-out benchmarks where the base rambles. The effect is depth-modulated, which makes the depth knob a control on when to intervene, and a cut-position ablation shows that the cut position buys calibration as well: removing the student prefix raises abstention but degrades answerable-item behaviour, whereas cutting inside the student's own trace keeps both. 

---
# NexTron: Next-Generation Training Engine for Frontier Models 

**Authors**: Zhengqing Yuan, Jiahao Li, Qin Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20313)  

**Abstract**: The cost of advancing frontier intelligence depends as much on software as on hardware. We present NexTron, Physion Labs' GPU-agnostic training engine, which introduces a new paradigm for model training by breaking the traditional dependence of model scale and training efficiency on GPU memory capacity through a RAM-centric architecture: persistent model states reside in host RAM, while GPU high-bandwidth memory (HBM) holds only the working set of computation. This separation enables larger batches, less recomputation, and longer contexts, while the runtime overlaps data movement and state updates with GPU execution. Across 14 open dense and Mixture-of-Experts (MoE) models spanning 4B to 2.8T parameters on 8 to 224 NVIDIA H100 GPUs, NexTron achieves up to 54.9% Model FLOPs Utilization (MFU) in BF16, scales MoE pre-training to 224 GPUs at 97.5% of linear throughput, and enables full-parameter training of the 2.8T-parameter Kimi-K3.1-Pro at a million-token context length. On the same models, NexTron achieves 1.13--6.6$\times$ the per-GPU throughput of NVIDIA's fastest published Megatron Bridge runs, including one using FP8 matrix multiplications, and 3.35--21.4$\times$ that of Megatron Core and DeepSpeed ZeRO-3. On eight AMD Instinct MI325X GPUs, the same engine achieves 45.6% MFU, up to 4.44$\times$ the throughput of ROCm + Megatron, and 1.22--1.67$\times$ its own throughput on eight NVIDIA H200 GPUs. In online reinforcement learning, NexTron achieves 1.3--3.3$\times$ the GRPO iteration throughput of veRL and Miles on Qwen3.8-27B using the same 16 GPUs, with GRPO and vLLM rollouts demonstrated across eight models on up to 96 GPUs. Within the same hardware budget, NexTron enables the training of far larger models while extracting substantially more computational performance from existing GPUs. 

---
# How Language Models Use Tools: A Counterfactual Study 

**Authors**: Rishabh Patil  

**Link**: [PDF](https://arxiv.org/pdf/2612.20295)  

**Abstract**: When a language model calls a symbolic tool and answers correctly, the final answer does not show how the tool was used. Calling might help on its own, the model might ignore the output, or it might copy or check it. We separate these accounts by saving each first call and replaying real, empty, wrong, and model-simulated outputs across six configurations of four open models on multiplication and retrieval. First, empty calls do not help: no configuration gains materially on facts, five lose on arithmetic, and the one exception reflects a token limit alone. Second, models follow wrong outputs: without thinking they adopt 96% to 100% of subtle wrong products, and Qwen3-8B with thinking adopts 40 of 40 at 12 total digits despite solving 91.7% alone. Third, checking aligns with cost: two thinking models recompute only on small products, models resist known wrong facts, and second arithmetic calls test agreement, not truth. 

---
# Why Do Language Models Walk Away from Profitable Coordination? 

**Authors**: Jingmin An, Qian Wang, Fang Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20286)  

**Abstract**: In human conventions and classic stag-hunt dilemmas, groups often forfeit mutually profitable cooperation whenever outcome probabilities stay unspoken and a modest sure fallback sits within reach. Instruction-tuned language models fall into the same trap. Across five open-weight model families, placing a small fixed payout beside five concept choices with undisclosed odds triggers collective withdrawal: four families abstain on 75.83%--99.17% of trials and forfeit fourfold coordination gains. Strategic distrust misses the cause. Word-aligned minimal pairs show zero partner reluctance under stated odds; unspoken probabilities drive solitary or partner-compounded retreat even when elicited match beliefs favor entry. In discourse, a single concessive connective overturns identical payoff arithmetic into abstention, and remaining entrants default to first-mention order. Attention layers write this pre-verbal hesitation into an orthogonalized late-layer caution direction whose calibrated editing shifts exit bidirectionally, unlocks cross-order focal consensus on Muse-Glimmer-30B, and lifts collective welfare when paired agents enter together. Across six languages, caution representations align on native propositional content and act causally at the turn-final prompt token. Epistemic caution built for safe solitary deferral thus homogenizes across multi-agent populations into a self-locking stag-hunt trap. Silent abstention freezes shared common ground. 

---
# Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels 

**Authors**: Tae-Eun Song, Moon-Soo Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.20284)  

**Abstract**: Objective: Panels of large language models (LLMs) from different vendors are used to choose benchmark labels for expert re-checking. We asked whether a second vendor finds more doubtful labels than simpler single-model lists when the number of items a person reviews is fixed. Methods: Pre-registered tests on 1,273 MedQA exam questions whose keys US physicians re-rated (193 disputed by at least two, counting missing-information reports) compared panels of Claude Opus 5.5 and a GPT-family model with repeat Opus runs, panels with Claude Sonnet 5.5 and an Opus list ranked by stated confidence. A larger non-medical test used 25,000 IMDB reviews with 725 crowd-confirmed label errors. Results: In the first MedQA test, among 62 reviewed questions, the panel found 23 disputed questions and two Claude runs 18 (exploratory 95% CI -1 to 12). Among disputed questions the first Claude run missed, GPT added 8 and the second run 1 (difference 7, CI 2 to 13; 5, CI 0 to 11, excluding "none" answers). With ten runs, Opus-GPT panels averaged 22.5 disputed questions, two Opus runs 19.7 and Opus-Sonnet panels 23.3. Neither pre-registered difference excluded zero, one GPT run alone found 21.4 (post hoc), and none of the ten runs flagged 159 of the 193. Confidence-ranked Opus lists averaged 25.9 (8.3 more than random fill, 97.5% CI 2.5 to 15.7). On IMDB they found 449.6 errors among 2,500, random fill 268.4 and the panel 289.8. Conclusion: A second vendor added slightly more disputed keys than a repeat run, with uncertain differences, did not clearly differ from a second model of the same vendor, and found fewer than a confidence-ranked list (clearly only among IMDB's crowd-rated candidates); no run flagged most disputed keys. Compare panels with single-model lists at equal budget before adoption; model disagreement cannot replace expert review. 

---
# From ICL to SFT: Rethinking Workload-Adapted Enterprise NL-to-SQL with Fine-Tuned SLMs 

**Authors**: Ayush Agarwal, Ashish Talreja, Manasi Patwardhan, Sunita Sarawagi  

**Link**: [PDF](https://arxiv.org/pdf/2612.20252)  

**Abstract**: Large Language Models (LLMs) have significantly advanced natural language to SQL (NL-to-SQL) capabilities, enabling intuitive database interfaces. Enterprise databases present a unique setting in that they contain rich logs of historical NL-SQL queries, commonly referred to as the database workload that could be leveraged to boost the NL-to-SQL capabilities of LLMs. However, due to limited availability of labeled workload data, In-Context Learning (ICL) with proprietary LLMs has emerged as the dominant approach in the literature. In this work, we challenge this reliance on ICL by exploring the efficacy of fine-tuning open-source, task-aware Small Language Models (SLMs) directly on the available workload. Our findings demonstrate that Vanilla Supervised Fine-Tuning (SFT) with SLMs over workload, with and without augmentation of LLM-generated synthetic data, matches few-shot ICL with an LLM while reducing inference latency substantially. We thus propose a compelling, robust, and efficient alternative to proprietary LLMs for workload-adapted NL-to-SQL task. 

---
# BHASHAVEDA: Benchmarking Cultural Knowledge and Contextual Understanding Across Languages 

**Authors**: Arpan Phukan, Gopendra Vikram Singh, Avinash Kumar, Suruchi, Shibam Pharikal, Samarjit Santra, Asif Ekbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20240)  

**Abstract**: Large language models and vision-language models are increasingly deployed across culturally diverse settings, yet their ability to interpret fine-grained regional practices remains limited and uneven. We introduce BHASHAVEDA, a platform for assessment of reasoning across multilingual perspectives and cultural heritage, for evaluating whether models can move beyond cultural recall to produce evidence-supported, community-sensitive reasoning. BHASHAVEDA contains 1,782 human-curated scenarios and 21,384 language-specific instances of question-answer pairs drawn from videos, transcripts, regional websites, reference pages, and cultural articles spanning English, Hindi, Bengali, Assamese, mixed Hindi-English, and Urdu-influenced Hindi. Each scenario is paired with three complementary questions that converge on the same cultural interpretation while probing context recognition and the significance of specific cultural elements. A fourth manually supervised question targets cultural knowledge that a reference model omits, flattens, hallucinates, or answers only after substantial human correction. These questions are organized into four intervention levels, from directly answerable cases to questions, answers, and rationales authored entirely by human annotators using verified local knowledge. The benchmark covers eight cultural dimensions, including festivals, ritual food, clothing, folklore, performance, kinship, ecology, and misconception correction, while explicitly representing regional and intra-community variation. Across evaluated models, scenario grounding substantially improves answer similarity, but the gains do not eliminate unsupported claims, low cultural-entity recovery, or inconsistencies across complementary questions. 

---
# On Measuring Alignment and Pluralism in Large Language Models 

**Authors**: Uma Gayatri Kothuri, Hemant Tilwani, Deepa Tilwani, Manas Gaur  

**Link**: [PDF](https://arxiv.org/pdf/2612.20197)  

**Abstract**: Large language models (LLMs) often produce similar responses to the same prompt. However, this similarity may reflect shared understanding, or it may result from repeated memorized patterns. We study this distinction through pluralistic alignment: the ability of models to provide different but equally appropriate responses that preserve the intent of a prompt. We introduce three complementary metrics: Purity, which measures semantic agreement across models; Discoverable Memorization Score (DMS), which measures how much of a response is reproduced when its prefix is provided; and ParaScore, which measures meaning preservation under paraphrase. We evaluate several LLM families on the IMHI and ValuePrism (PRISM) datasets. Our analysis reveals distinct patterns of response agreement, reference proximity, and continuation overlap across models and prompting conditions. These diagnostics may inform future model-selection studies, although their usefulness for ensembling remains to be validated. 

---
# Fine-Tuning Orpheus-3B for Tajik Speech Synthesis 

**Authors**: Tohir Saidzoda, Madina Abdusalomzoda, Akhrorkhon Ikromov, Abubakr Abdullozoda  

**Link**: [PDF](https://arxiv.org/pdf/2612.20173)  

**Abstract**: We present Orpheus-Tajik-TTS, a Tajik text-to-speech model obtained by fully fine-tuning Orpheus-3B, an open speech model that combines a Llama-3 language model with the SNAC audio codec. The model is trained on 5.79 hours of read speech from one Tajik narrator, following the new-language recipe of the Orpheus authors. We describe a sweep of 28 training runs covering repeated single-epoch continuation, a second voice, and joint training on several voices. Intelligibility is measured by synthesising text and transcribing it with a Tajik Whisper model. On training sentences of the narrator, the released checkpoint reaches 15.91% word error rate (WER) and 6.99% character error rate; on held-out sentences of the FLEURS Tajik test set it reaches 62.53% WER, against 11.10% for the real recordings. In a small test of joint training on several voices, starting from the single-voice model gave a lower error rate in the first run than starting from the base model, and a check of the training data found clips whose speaking rate indicates that the transcript does not match the audio. The model is released under the Apache-2.0 licence with gated access. 

---
# Sindhi-English Conversational Parallel Corpus for Low-Resource Neural Machine Translation 

**Authors**: Ahmed Faraz, Wazir Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.20129)  

**Abstract**: Multilingual neural machine translation models such as NLLB-200 support Sindhi, but their training data are dominated by formal and web-crawled text, limiting their ability to translate conversational and dialogue-oriented Sindhi. To the best of our knowledge, no publicly available conversational Sindhi-English parallel corpus has been developed specifically for this setting. We address this gap by constructing a conversational Sindhi-English parallel corpus from 142 printed Sindhi books, comprising novels and short stories. The corpus construction pipeline combines image preprocessing, Tesseract-based OCR, rule-based dialogue filtering, and large language model (LLM)-assisted correction, translation, and contextual labelling. The resulting corpus contains 35{,}411 sentence pairs distributed across ten context categories. We further adapt the 1.3B-parameter NLLB-200 model using low-rank adaptation (LoRA) on a single NVIDIA T4 GPU. Before training, we perform Unicode normalization to correct visually confusable characters and rebalance the training data across context categories. On a held-out conversational test set, the adapted model achieves a SacreBLEU score of 53.90, compared with 26.74 for the unadapted NLLB-200 model, representing an absolute improvement of 27.16 BLEU points. Qualitative analysis further shows that adaptation reduces the generation of hallucinated and archaic English observed for idiomatic Sindhi inputs. We release the corpus and adapted model weights and discuss the limitations of the proposed resource and approach. 

---
# LokoKotha: Model, Not Culture, Shapes LLM-Generated Folk Narratives for Twelve Bangladeshi Communities 

**Authors**: Adib Sakhawat, Fardeen Sadab, Md. Rowshon Jahid, Farjana Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.20122)  

**Abstract**: When a large language model writes a folk tale for a particular community, does the community shape the story, or does the model? We test the hypothesis that current models flatten culture, each writing its own kind of story and attaching community names to it rather than rendering distinct cultural worlds. We introduce LokoKotha, a fully crossed corpus of 599 Bangla folk stories generated by five LLMs for twelve Bangladeshi communities and ten story types. Four annotators, two of them professors of folklore, rated every story on four dimensions (9,584 judgments, Krippendorff's $\alpha$ = 0.81-0.87). The best model averages 2.79 of 5. Model identity explains 24$\times$ more rating variance than the target community, and no community is consistently harder than another. Cultural differentiation is largely lexical and unrelated to judged authenticity; the model whose stories are easiest to attribute to their community is rated fourth of five. Community-specific substance is omitted rather than distorted, and none of the 100 stories for the two Christian-majority communities mentions Christianity. Once the model is held fixed, neither surface features nor sentence embeddings predict the ratings. Automatic measures of cultural differentiation would therefore rank these models wrongly, so culturally grounded generation needs expert evaluation. 

---
# The Problem Is the Problem: REDUCE to Easier Representations for LLM Reasoning 

**Authors**: Adar Avsian, Larry Heck  

**Link**: [PDF](https://arxiv.org/pdf/2612.20119)  

**Abstract**: Mathematically equivalent problems need not be equally easy for language models to solve. Prior work demonstrates sensitivity to problem wording. We investigate whether restructuring the mathematics itself can improve solve probability while preserving valid answers. We introduce REDUCE, a pipeline for generating alternative mathematical representations with certified answer equivalence. Given a trusted formalization, the same language model used for solving proposes structural reformulations, which are certified in Lean, rendered into natural language, and checked through automated verification and blind human fidelity auditing. Representations are frozen before their solve outcomes are observed. Across two datasets and four models, REDUCE improves solve accuracy on covered, prospectively identified hard problems by 8.9 to 24.0 percentage points on NuminaMath-LEAN, with positive gains for three of four models on FormalMATH. These results show that mathematical restructuring can make problems easier for the same solver under explicit checks on task preservation. 

---
# DxSkill: How Feedback Shapes Clinical Agents' Learning from Experience 

**Authors**: Jiawei Xu, Yiming Xiong, Yining Wu, Jinrui Fang, Eunseo Kang, Yan Han, Peihao Wang, Pan Li, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.20113)  

**Abstract**: Physicians continually refine their diagnostic reasoning by learning from patient encounters and feedback. Can language-model-based clinical agents similarly turn experience into reusable skills that improve future diagnoses? We introduce DxSkill, a framework in which agents diagnose patients, reflect on each encounter, and revise skills without changing model weights. On the MIMIC Clinical Decision Making (MIMIC-CDM) benchmark, we compare five feedback conditions, ranging from reflection on the encounter alone to clinical guidelines and personalized advice from a stronger model. For the Qwen student, reflection without correctness feedback reduces accuracy from 77.5% to 28.2%, whereas providing the correct diagnosis yields 86.9%. Personalized teacher advice reaches 89.1% while lowering simulated clinical costs relative to no skill learning. Further experiments show that skill organization and patient order affect learning, while the advantage of a stronger skill reviser narrows when the correct diagnosis is provided. Tracing skill revisions reveals how agents discard useful instructions or retain harmful rules. Targeted edits to these skills improve diagnosis or restore laboratory access in the skill libraries examined. These findings suggest that reusable agent skills can support learning across clinical encounters, but their value depends on the feedback received and how experience is translated into guidance for future patients. Our code is hosted at this https URL. 

---
# Samanvaya: Word-Grouping for Indian Languages 

**Authors**: Karthika Nhayakkat, Shubhangi Agarwal, Chaitali Dangarikar, Pramit Bhattacharya, Hrishikesh Terdalkar, Ganesh Ramakrishnan, Arnab Bhattacharya, Annarao Kulkarni, Ramamurthy S, Chethana K L  

**Link**: [PDF](https://arxiv.org/pdf/2612.20097)  

**Abstract**: The same linguistic and semantic content can take very different surface forms across Indian languages, especially between isolating, fusional and agglutinative languages. A unit expressed as one space-separated word in one language may span several words in another, which makes cross-lingual representation and comparison inconsistent. Prior work on tokenizer unfairness has largely measured token-count disparities. We argue that fair comparison requires a more linguistically grounded unit. Building on the Samanvaya interlingua framework, we refine the concept of semantically cohesive word grouping, in which orthographic tokens that function together as a single linguistic unit are joined on the basis of syntactic dependency, grammatical function and semantic unity rather than surface adjacency. We present a refined word-group categorisation with detailed rules and examples, a linguistically grounded prompting framework for Indic word grouping developed with language experts for Hindi language. We also benchmark gemma4:31b-cloud on this task. On Hindi, the model achieves a precision of 0.93 and a recall of 0.90 over all groups, and 0.83 precision and 0.89 recall on multiword groups, suggesting that LLMs can produce high-quality word groupings that need only modest expert correction. 

---
# Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval 

**Authors**: Zitong Shi, Yixuan Tang, Anthony Kum Hoe Tung  

**Link**: [PDF](https://arxiv.org/pdf/2612.20088)  

**Abstract**: LLM assistants retrieve a few lines from a growing conversation history for each reply, but the memory a request needs is often relevant through an implication rather than through shared content, so retrievers that rank by similarity miss it. On the data side, current benchmarks insert LLM-written cues into human chat, so a cue can be found by its style without reading the request. On the method side, retrievers that encode the request and each memory apart miss links that appear only when both are read together, while rerankers run a full LLM pass per memory. We build ImpliMem, 9.4K synthetic requests whose memories share one style and whose hard negatives are facts of the same kind, so the needed memory can only be found through the request. We also propose ImpliRead, which writes each memory once as the per-layer KV states of a frozen LLM and lets the request read them twice: a list read screens many memories in one pass, and a joint read asks whether each surviving candidate should change the reply, so joint reading is paid only for screened candidates. On 927 implicit test cases from LoCoMo-Plus and InMind, the reader answers 70.66% correctly with ImpliRead, against 44.34% with the strongest off-the-shelf model and 68.39% with Qwen3-Reranker-8B fine-tuned on ImpliMem, at 0.36x that reranker's latency and 0.10x its FLOPs, and ImpliRead is slightly more accurate on LoCoMo QA (70.58% vs. 70.25%). 

---
# Findings of the SIMBig 2026 Shared Task on Automatic Speech Recognition and Language Resources for Indigenous Languages of South America 

**Authors**: Elwin Huaman, Johanna Cordova, Juan Antonio Lossio-Ventura, Hugo Alatrista-Salas, Damien Nouvel, Anna Korhonen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20019)  

**Abstract**: This paper presents the findings of the SIMBig 2026 Shared Task. Task 1 asked for ASR of Puno Quechua, trained on Mozilla Common Voice data and evaluated on a new, separately recorded test set of scripted and spontaneous speech. Task 2 invited ASR for any Indigenous language of South America without one, and Task 3 asked for educational and literacy resources. Thirty-five teams from 14 countries registered. Ten teams submitted 12 Task 1 systems, one team a Task 2 system for Mapuzugun, and eight teams a Task 3 resource. The best Task 1 systems adapt a large multilingual model already trained on Puno Quechua and select among many candidate transcriptions (word error rate 11.9\%). The best Task 3 resource, Wasi-y-kuna-pi, is a morphology reader that aligns each Puno Quechua word to Common Voice recordings, so that learners can hear every word and suffix. 

---
# CoVer: Collaborative Verification with Structured Editing for Aspect Sentiment Triplet Extraction 

**Authors**: Wenna Lai, Haoran Xie, Qing Li, S. Joe Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.20008)  

**Abstract**: Aspect Sentiment Triplet Extraction (ASTE) aims to extract structured triplets comprising aspect terms, opinion terms, and sentiment polarities. Existing ASTE methods often treat each predicted triplet as an indivisible candidate to be accepted, rejected, or reranked. However, prediction errors often exhibit partial correctness, where a flawed candidate may contain correct elements while failing as a complete triplet. Such candidate-level decisions can filter unsupported predictions, but they provide limited guidance for localizing errors in flawed candidates or assessing their potential for further refinement. To address this granularity mismatch, we propose CoVer, a collaborative verification framework with structured editing for ASTE refinement. CoVer coordinates a diagnostic verifier with a multi-role generator. The verifier predicts triplet-level support and element-level statuses for generated candidates, and a rule-based router maps these diagnostic signals to structured edit actions. To train this collaborative refinement process, we construct controlled synthetic errors from gold triplets and further augment them with model-generated errors, aligning diagnostic supervision with generator refinement. During inference, CoVer verifies and refines the candidate set until it stabilizes. Experiments across four ASTE benchmarks and five random seeds show that CoVer outperforms prior representative baselines, achieving 71.31 average F1. Further analysis reveals that CoVer reduces major structured errors and improves extraction completeness while maintaining precision. 

---
# ARD-Review: Generating Accurate, Reasonable, and Diverse AI Peer Reviews 

**Authors**: Wenqi Marshall Guo, Shiyu Zhou, Guangzeng Han, Qingyun Qian, Mohamed Shehata, Shan Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.19869)  

**Abstract**: Current AI review systems tend to generate generic, unsuited, nitpicky, and invalid (GUNI) feedback, and this failure mode risks homogenizing not only reviews but, through defensive writing, the papers themselves. Many of these approaches also evaluate the paper without relying on previous human reviews, so their scores may not match human ratings. We propose ARD-Review, a split-role pipeline that combines a high-recall harsh critic, an adversarial merger that aggressively filters GUNI content, and a retrieval-based calibration step that anchors scores to human-reviewed reference papers. We also introduce a new evaluation suite, ARD-Bench, to quantify the GUNI tendency in AI-generated reviews. On ARD-Bench, our method achieves the best scoring correlation among non-commercial review systems. The DeepSeek-based ARD-Review is the only non-commercial method that significantly outperforms the human one-vs-one baseline on both correlation metrics and MAE. When paired with the stronger Sonnet 4.6 backbone, it outperforms the one-vs-rest human baseline and even surpasses the commercial CSPaper method. Its review content quality is also significantly better than that of all other methods tested. It wins 85.53% of pairwise validity comparisons while keeping cross-paper overlap close to the direct-review level. 

---
# APEX: Adaptively Balancing Off-Policy Guidance and On-Policy Exploration for LLM Reasoning 

**Authors**: Yuchen Wang, Zikang Zhang, Duo Xu, Kunpeng Xu, Qihui Zhu, Wei Huang, Siying Wu, Caihong Cheng, Xin He, Yang Yang, Guanjun Jiang, Xiaoyan Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.19853)  

**Abstract**: In post-training large language models (LLMs), supervised fine-tuning (SFT) provides expert guidance but can overfit, while reinforcement learning (RL) enables exploration but often suffers from cold-start and sparse-reward issues. Although combining SFT with RL is intuitive, naively mixing off-policy expert data into on-policy RL can induce distribution shift and destabilize optimization. We propose APEX, a framework that harmonizes off-policy guidance and on-policy exploration via a Cognitive State Awareness mechanism. Specifically, APEX leverages a perplexity-based Student's $t$-test to compare the sequence-level perplexity distributions of on-policy generations against candidate offline data. This comparison diagnoses whether failures reflect sampling stochasticity or missing knowledge. Guided by this diagnosis, APEX adaptively gates GRPO optimization and modulates SFT supervision. The framework preferentially selects offline samples that are statistically consistent with the current on-policy distribution to guide RL updates, while filtering out high-shift data and verifiably incorrect samples that could destabilize training. APEX also uses a dynamically weighted SFT loss when needed. Extensive experiments show that APEX improves over SFT-then-RL by +7.10 points in average pass@1 on six math benchmarks and by +15.50 points on three general reasoning benchmarks. 

---
# DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention 

**Authors**: Nuo Shen, Ziyu Zhong, Yuhuan Zhao, Zhibin Wang, Sheng Zhong, Chen Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.19852)  

**Abstract**: Block diffusion drafters propose several tokens in parallel, but reading the full history on every draft pass becomes expensive as the context grows. Dynamic sparse attention can reduce these reads, yet retrieving history independently for each draft position repeats the search and limits key-value reuse across positions. We find that draft positions can share a dynamically selected set of history tokens and make nearly as many consecutive correct predictions as with full attention. We introduce DSparse, a block diffusion drafter with block-shared sparse attention. For each layer and key-value head, we train an indexer to select one set of history blocks for the entire draft block using the attention weights of its prediction positions. At inference time, the indexer uses features available at the start of the round to batch retrieval across layers, and the attention kernel reuses the selected keys and values across positions. Across three long-context workloads at 32 concurrent requests, DSparse delivers 21-30% higher decode throughput than full-attention DFlash2 on Qwen3.5-4B and 16-24% higher throughput on Qwen3.5-9B. 

---
# Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval 

**Authors**: Eyal Stolov, Yoav Goldberg, Oren Glickman  

**Link**: [PDF](https://arxiv.org/pdf/2612.19826)  

**Abstract**: High-stakes applications demand retrieving textual evidence for specific relational facts rather than broad topical similarity. However, standard retrieval benchmarks focus on general semantic relevance, masking dense models' inability to filter out superficially similar distractors. To address this gap, we introduce RELEVER, a benchmark formalizing RELation EVidence Retrieval at scale. Instead of relying on broad semantic matching, systems must identify passages that explicitly assert a targeted relational fact between entities. RELEVER spans 1,100 queries over 1.08M English Wikipedia paragraphs, producing over 2.24M query-passage pairs annotated by a human-validated LLM judge. Evaluating 18 competitive retrievers and 10 rerankers reveals a severe performance ceiling, where the top retriever, ColBERTv2, achieves a Precision@R of only 0.245, while general retrieval leaderboards fail to predict task performance. Ultimately, RELEVER exposes a critical blind spot in current neural search architectures and establishes a benchmark to drive the next generation of relation-aware retrieval engines. All code, data, and evaluation artifacts are publicly available. 

---
# Tracking Evolving Needs: Discovering and Naming Dynamic Intents in Customer Service Dialogues 

**Authors**: Tzung-Sheng Lin, Shu-Yun Chen, Yun-Nung Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19824)  

**Abstract**: Open-world dialogue systems must handle utterances with unseen intents, making new intent discovery (NID) an essential task. We propose a novel NID framework that integrates contrastive learning with frozen large language model (LLM) embeddings to produce discriminative representations while preserving pretrained generalization. The modular pipeline explicitly separates embedding generation, representation learning, and clustering, allowing flexible adoption of future advances in LLMs or clustering techniques. To enhance interpretability in practice, we introduce an automatic naming mechanism that assigns human-readable labels to discovered intents, a crucial yet often overlooked component for real-world deployment. In addition, we present a naming-based evaluation method that quantifies the alignment between system-generated and human-annotated intent names, directly reflecting the semantic quality of discovery results. Experiments on benchmark datasets and a challenging real-world multi-turn ASR corpus demonstrate the effectiveness, generalization, and robustness of our approach. 

---
# Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs 

**Authors**: Jebish Purbey, Sanjeeb Prasad Panday, Barnnita Shrestha, Bikash Balami, Aakash Pandey, Bibek Khanal  

**Link**: [PDF](https://arxiv.org/pdf/2612.19806)  

**Abstract**: Retrieval-augmented generation assumes that language models can use relevant context while rejecting semantically related but non-evidential context. Further, multilingual retrieval adds a second assumption that when evidence appears in different languages, models arbitrate by factual content instead of language cues. We test both these assumptions as generator-side failures to understand how models bind, compare, and trust evidence across languages. We first study near-miss contamination where we add true, relation-matched context about a nearby entity that does not answer the target question. Across Mintaka and PopQA, this context raises distractor adoption before any direct contradiction is introduced, and the effect persists across every tested model and language.
We then study language evidence arbitration where English and local-language evidence disagree. We find that language preference is model-family dependent. GPT-5.4-mini leans toward English across all four languages, while DeepSeek models lean toward local-language evidence for all tested languages. We also run a label-only control where both snippets are written in English, and only the source label varies, and find that evidence labeled as English is over-trusted, with 95\% bootstrap confidence intervals excluding zero across all 16 model-language pairs. Our results thus show that context use is shaped by entity proximity, language preference, and source-language metadata. 

---
# Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models 

**Authors**: Yian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19764)  

**Abstract**: Kerf forks the decoding state at a detector trigger to measure the effect of early stopping, then exchanges the proposed stops between two traces of the same question to measure the effect of their assignment. On 128 held-out questions, early stopping with DeepSeek-R1-Distill-Qwen-7B turned ten wrong answers into right ones and two right answers into wrong ones, raising the correct count from 68 to 76. Mean policy latency fell from 41.90 seconds under monitored continuation to 32.74 seconds under early stopping, excluding snapshot copying from both timings. On 128 development questions, accuracy was 0.78 percentage points lower with each trace's own stop than with the swapped assignment (95% confidence interval from paired resampling of questions: [-3.91, 2.34]). One question needed different stops for both traces to answer correctly. Across 256 recorded traces, separate choices yielded one more correct answer than the best shared assignment at the observed total reasoning budget, and eight more under the original per-question budgets. On 288 external traces, the better of the two proposals on each trace yielded 23 correct answers, compared with 24 under continuation. The answer limit was reached in 1,042 of 1,055 scored records. These comparisons quantify the gains from reassigning the available stops and the losses that call for additional candidates. 

---
# Whose Rule Is It Anyway? Shared Labels Mix and Names Separate Source-Specific Rules in In-Context Learning 

**Authors**: Xiang Ding, Tiancheng Xing  

**Link**: [PDF](https://arxiv.org/pdf/2612.19762)  

**Abstract**: Prompts often pool demonstrations from several sources, such as annotators who apply different rules with the same labels, and a model asked to label an input for one source should apply that source's rule. Mechanistic accounts of in-context learning locate task information at the label positions of demonstrations, which suggests that letting the query read only the requested source's demonstrations isolates its rule. We show that it does not. While the prompt is processed, a source's label positions attend to the earlier answers of the other source, and when the sources share label words this path writes the other source's input-label association into the states that the query later reads. In eight models from four families, the other source's rule shifts the requested source's predictions by 0.14 to 1.50 nats even when the query cannot attend to it, and the shift vanishes when the sources use separate label words. Patching only the keys of these answer messages predicts how shared words change the requested source's label states without any fitted parameter, and removing the edges in the ordinary forward pass reduces the cross-source effect in every model. The same cross-source interaction also lets the model tell the rules apart: without it, predictions under conflicting rules fall to chance, and attention to the other source's name positions, which have read that source's demonstrations, restores most of the distinction. Blocking only the answer-to-label path improves source-conditioned accuracy in every model. Restricting the query also fails to isolate the requested source with real annotators whose rules only partly differ, with three label classes and with three sources. 

---
# TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students 

**Authors**: Mingzi Zhang, Xiaolong Wang, Chaoli Zhang, Yuqiu Deng, Qingsong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19753)  

**Abstract**: Large language models (LLMs) are increasingly used as interactive teachers that provide feedback, explanations, and personalized tutoring. Evaluating such systems requires more than assessing answer quality, because teachers must adapt instruction, respond to student distress, and maintain professional boundaries across evolving dialogue. Current evaluations, however, mainly test typical learners or summarize multi-turn interaction with aggregate session scores, leaving unclear how LLM teachers behave when academic difficulty co-occurs with mental-health risk and whether appropriate behavior persists after key opportunities arise. We introduce TutorStress, a closed-loop benchmark comprising a Dynamic LLM Teacher Evaluation Environment and a Capability-Event Teacher Evaluation Protocol. The environment constructs 45 knowledge-behavior student prototypes across 5 educational scenarios and uses teacher-response-driven state updates, stress gating, and pressure routing to generate dynamic at-risk interactions. The evaluation protocol combines SEM-based capability scoring for session-level instructional, emotional-support, and boundary capabilities with opportunity-conditioned event evaluation of appropriate immediate responses and sustained follow-up behavior. We validate the simulator and evaluate eight LLM teachers over 5,400 sessions, with complete semantic scoring of a fixed 1,800-session replication. Results show that session-level capability only partially predicts behavior at genuine adaptation, emotional-support, and boundary opportunities, supporting opportunity-conditioned event evaluation as a necessary complement to session-level scoring. 

---
# Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models 

**Authors**: Haonan Yuan, Qingyun Sun, Jingsheng Zhang, Xingcheng Fu, Tianyu Chen, Peng Cui, Jianxin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19690)  

**Abstract**: Graph Foundation Models seek to transfer knowledge across diverse graph domains and tasks, yet their generalization and scaling abilities remain largely limited by the absence of a unified and extensible token interface. Although the great success of Large Language Models suggests tokenization as a simple but powerful scaling principle, graph tokens differ fundamentally from language tokens: they lack explicit supervision, emerge at multiple structural scales, and vary with target contexts, which makes the finite and discrete graph vocabulary set insufficient for modeling the open and continuous space of transferable graph semantics. To address these challenges, we propose FlowGFM, a token-flow framework that conditionally generates context-aware graph tokens in a continuous embedding space for few-shot GFM adaptation. To learn a transferable token interface without explicit token-level supervision, we propose a self-supervised pre-training mechanism to construct a multi-scale token memory. To extrapolate from the finite graph vocabulary set to an open token space, we establish the conditional continuous flow over token embeddings for contextual token generation. To selectively inject generated tokens without introducing negative transfer, we introduce sparse-attentive token prompting for contextual fine-tuning. Extensive experiments on extreme few-shot node and graph classification tasks demonstrate that FlowGFM outperforms 16 state-of-the-art baselines on seven benchmarks in terms of effectiveness, robustness, and efficiency. 

---
# Keep in mind: Can LLMs imagine object relations without speaking? 

**Authors**: Zhenru Lin, Jingyang Chen, Yifan Luo, Yang Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19642)  

**Abstract**: Humans can imagine relations among objects without verbalizing them, our working memory can hold three to four objects without verbal support. It remains poorly understood whether large language models (LLMs) possess this ability and what their limits are. The question matters for downstream applications: reliable spatial reasoning about object layouts is essential for embodied AI, and whether a model can reason in its hidden space affects the effectiveness of chain-of-thought (CoT) monitoring in AI safety. To characterize this capability, we introduce a simple evaluation setting that separates three requirements: thought-privacy, self-consistency, and cross-order agreement. We evaluate 15 models spanning a wide size range (1B to 744B parameters), from standard transformers to looped transformers, with and without CoT. Our experiments show that, for current open-source reasoning models, thought-privacy is hard to achieve for reasoning models regardless of size or architecture. When thought-privacy is achieved, self-consistency and cross-order agreement are hard to attain as the object count increases. These results indicate that explicit text continues to play an important role in sustaining relational consistency. To examine the internal activity accompanying these answers, we extend the Jacobian lens (J-lens) to measure how hidden states align with groups of object names and direction words in Qwen3.8-27B. Together with the relation-readout and reasoning-text replay results, these findings suggest that relational consistency across questions relies on explicit records of prior reasoning in the context rather than on a stable, unspoken private state. Overall, models struggle to maintain a fixed arrangement of object relations without verbalizing it. 

---
# Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus 

**Authors**: Kangjie Bao, Xiaojie Cai, Xintong Cai, Jiayi Chen, Junwei Chen, Yu Chen, Sikai Cheng, Yuhao Cheng, Jinquan Dai, Siyuan Feng, Bin Fu, Dayuan Fu, Qipeng Guo, Zhulin Hu, Yaxing Huang, Shuomeng Jia, Mohan Jiang, Yiming Jiang, Keyang Lei, Hongliang Li, Xuefeng Li, Zhaocheng Li, Yaling Liang, Dingyi Liu, Pengfei Liu, Xinghan Liu, Yixiu Liu, Pengrui Lu, Tiantian Mi, Yu Qiao, Yiwei Qin, Junhao Shi, Runzhou Shi, Jiadi Su, Ning Sun, Xiangchen Sun, Bohao Tang, Hanning Wang, Keqi Wang, Pan Wang, Shaojing Wang, Yishuo Wang, Zhixin Wang, Shenyu Wu, Muhang Xie, Tianze Xu, Lyumanshan Ye, Shun Ye, Hongche Yu, Junjie Yu, Ruisong Yuan, Jiashuo Zhang, Lantian Zhang, Ruihang Zhang, Bin Zhao, Chenyang Zhou, Wenhong Zhu, Zemu Zhu, Yumin Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19608)  

**Abstract**: We present N3-266B-Base, a pre-trained mixture-of-experts (MoE) model with 266B total and 13B active parameters, trained from scratch on 15.8T tokens in two months. Human supervision of pre-training data has so far been limited to filters and spot checks. We instead build it into the pipelines that produce the data: researchers define explicit quality standards for each family of pipelines, and agents test every pipeline against these standards and rebuild it wherever it fails. We apply these pipelines across all 4,000+ datasets in our corpus.
We systematically evaluate N3-266B-Base using prompted evaluation under both few-shot and zero-shot protocols, the same tiny-SFT applied to every base model, and log perplexity, alongside benchmark test-set contamination detection and anti-hacking evaluation. N3-266B-Base achieves an average score of 80.63 across 17 screened benchmarks, on par with Hy4-Flash-Base (80.47). After the same lightweight SFT, it leads across 18 general benchmarks (76.30 vs. 74.11) and on five of six agentic benchmarks.
We release two base checkpoints, before and after annealing, for organizations with and without abundant domain data. 514B tokens of verified pre-training data with processing traces; and the tiny-SFT data. Together with this report documenting the data mixture, processing pipelines, and training recipe, N3-266B-Base is a frontier-scale base model developed through pipeline-level supervision and agentic loops, with a data pipeline that is inspectable end to end. 

---
# Beyond Task Completion: Measuring AI's Ability to Anticipate Human Work 

**Authors**: Yanguang Liu, Hekun Huang, Mengnan Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.19590)  

**Abstract**: Predicting remaining human work is essential for planning and resource allocation, yet remains underexplored in AI evaluation. Existing benchmarks primarily assess task execution or prediction accuracy, without distinguishing numerical estimates from task-specific forecasting skill and evidence use. We introduce EFFORT-Bench, a benchmark for information-conditional human-effort forecasting, built from 39,522 legal matters, 2.58 million timecard entries, and 3.11 million recorded team person-hours. Combining longitudinal records and narratives with six information states and controlled evidence perturbations, EFFORT-Bench evaluates forecasting accuracy, instance-specific discrimination, evidence grounding, and uncertainty reliability. Evaluating 12 LLMs and 10 non-LLM baselines, we find that (1) conventional supervised methods remain competitive with frontier LLMs, while 19 of 20 eligible baselines demonstrate significant instance-specific ranking skill beyond task-category priors; (2) additional information does not consistently improve predictions, and similarly accurate models exhibit different evidence-grounding patterns; and (3) strong forecasting performance does not guarantee calibrated uncertainty or effective uncertainty-based selective prediction. These findings reveal distinct forecasting capabilities beyond aggregate prediction accuracy. EFFORT-Bench provides a multidimensional framework for evaluating AI's ability to anticipate human work, use task-specific evidence, and quantify uncertainty reliably. Code and benchmark resources are available at this https URL 

---
# SYNERGY: Post-Hoc LLM-Generated Text Detection via Syntactic Embedding and Relational Geometry 

**Authors**: Md Tawheedul Islam Bhuian, Md Farhan Shadiq, Kyoung-Don Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19586)  

**Abstract**: As large language models (LLMs) generate increasingly fluent and human-like text, LLM-generated text detection has become essential for preserving academic integrity, combating misinformation, and ensuring content provenance. Existing detectors face fundamental limitations: many rely on computationally expensive rewriting, require costly model training, or summarize entire documents into coarse representations that overlook fine-grained linguistic structure. We argue that the key distinction between human and machine writing lies not only in \emph{what} is written but also in \emph{how} grammatical relationships are internally represented by language models. Based on this, we propose {\sc Synergy}, a post-hoc LLM-generated text detection framework that characterizes the geometric organization of hidden representations associated with syntactic dependencies. Without backbone fine-tuning, gradient-based optimization, or rewriting, {\sc Synergy} captures localized structural patterns that distinguish human-written and LLM-generated text. Extensive experiments across diverse domains, LLMs, and adversarial edit scenarios demonstrate that {\sc Synergy} consistently achieves competitive performance. This indicate that geometry modeling of syntactic dependency representation provides a robust foundation for post-hoc LLM text detection by approaching the accuracy of fine-tuned methods while substantially reducing the computational costs. 

---
# Towards Empathetic AI: MITI-Guided Evaluation of Large Language Models for Motivational Interviewing 

**Authors**: Vivek Kumar, Amlan Basu, Pushpraj Singh Rajawat, Ashish Kumar Jha  

**Link**: [PDF](https://arxiv.org/pdf/2612.19552)  

**Abstract**: Motivational Interviewing (MI) is an evidence-based counseling approach in which client response patterns through Change Talk (CT), Sustain Talk (ST) and Neutral Talk (NT) reflect the important indicators of the therapeutic session. While prior work has largely focused on utterance-level behavioral coding, session-level CT/ST/NT identification remains underexplored due to the complexity in interpreting ambivalence, therapist influence and behavioral shifts across full MI sessions. This paper introduces \textbf{AnnoMI-STaR}, a session-level expert-annotated MI dataset derived from AnnoMI, containing original MI sessions and corresponding LLM-generated MI sessions, all annotated for CT/ST/NT using a Motivational Interviewing Treatment Integrity (MITI)-informed, Motivational Interviewing Skills Code (MISC)-aligned protocol. Inter-annotator agreement (IAA) on a shared pool of 15 sessions yielded Fleiss's kappa = 0.58$, confirming the task is difficult but reliably annotatable. Using this resource, we address two questions: whether LLM-generated MI sessions preserve the motivational orientation of their source MI sessions, and whether contemporary LLMs can approximate expert session-level annotations under session-only and quality-grounded (cues) prompting conditions. Preservation analysis across 97 training sessions shows that Gemini preserves orientation in 82.5% of cases while ChatGPT preserves only 54.6\%, revealing model-specific motivational drift. In annotation experiments on a test set comprised of 34 sessions, the best LLM F1-score reaches 49.80 (Grok-3), and providing MI quality as contextual grounding does not consistently improve performance. In several models, cues as a source of domain knowledge degrade agreement, pointing to shortcut reasoning rather than deeper motivational understanding. 

---
# Martelo-1: A Small Decision Model for Brazilian Portuguese 

**Authors**: Fabrício Carraro, Hugo Abonizio, Rodolfo Joel Zevallos  

**Link**: [PDF](https://arxiv.org/pdf/2612.19516)  

**Abstract**: Decision models provide an alternative to generative language models for tasks whose answers come from a fixed set of options. Their ability to perform new tasks without task-specific fine-tuning makes them particularly appealing for languages such as Brazilian Portuguese, where labelled resources are less abundant than in English. However, their zero-shot performance and competitiveness against task-specific classifiers remain underexplored in these settings. We introduce Martelo-1, an open 4.2B-parameter decision model for Brazilian Portuguese that scores options directly from next-token probabilities. We fine-tune S5-nano on 214,778 examples using programmatic labels, teacher model predictions, and human annotations. Across 11 Portuguese test sets, Martelo-1 achieves 75.6% mean accuracy, 4.0 percentage points ahead of the best other decision model of its size. It ranks second among 28 models, behind only a 27B dense model. Its lead within its size class persists on official acts published after its training-data cutoff. On four of nine tasks, task-specific classifiers need about 45 to 2,400 labelled examples to surpass Martelo-1. On the other five, none does so even with all available labels. Ablations show little gain from human-labelled data alone, with most gains coming from the programmatic and teacher labels, averaging across training seeds, and interpolation with the base model. We release Martelo-1 and its inference server under Apache 2.0 at this https URL. 

---
# Mind and Moral Status Attribution in Large Language Models 

**Authors**: Rachel C. Metzgar, Geoff Keeling, Winnie Street  

**Link**: [PDF](https://arxiv.org/pdf/2612.19509)  

**Abstract**: Mind attribution--ascribing capacities such as consciousness, emotion, and agency to an entity--shapes human moral judgment. As LLMs increasingly mediate consequential decisions, their "folk psychology" of mind matters if, as in humans, it informs their moral judgments. Across four experiments with 34 instruction-tuned LLMs, we investigate the structure of mind attribution, its representational basis, and its causal relationship to moral-status judgment. In Experiment 1, adapting Gray, Gray, and Wegner's (2007) mind-perception survey, we show that LLMs inherit the relational map of human mind perception, with a bias toward Agency over Experience. In Experiment 2, representational similarity analysis of hidden states elicited by the non-evaluative prompt "Think about {entity}" shows that this map is spontaneously evoked when an entity appears in a prompt. In Experiment 3, using Gray et al.'s moral judgment survey, we find that the degree of mind a model attributes to an entity predicts its moral judgments, with Gray's human dissociation appearing as a directional tendency. Experiment 4 establishes a causal link by ablating the subspace encoding mind perception and measuring disruption to mind and moral judgments of novel entities relative to unrelated judgments. At each model's best-fitting subspace, 10 of 34 models show high mind selectivity (mind judgments disrupted more than control judgments in at least 6 of 8 comparisons), and across models, the mind selectivity of the intervention predicts its disruption of moral judgment (r = 0.40 among the most mind-selective models; r = 0.51 for a single subspace fit on an expanded set of 120 entities). Taken together, LLMs inherit the relational geometry of human mind perception, deploy it spontaneously when thinking about an entity, and use it when deciding who deserves protection or blame. 

---
# Disagreement in, Disagreement Out? Uneven Downstream Effects of Harm Classifier Differences 

**Authors**: Vyoma Raman, Aditya Vashistha, Angelina Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19448)  

**Abstract**: Harm classifiers are machine learning models used to detect harmful text. Their downstream uses include moderating content on online platforms, selecting the most effective alignment interventions for deployed models, and eliciting preferences for model alignment. Prior work has established that popular harm classifiers disagree substantially, but little is known about how these differences affect downstream outcomes. We investigate how differences between 10 harm classifiers propagate across these three applications and find uneven effects. In content moderation, some pairs of harm classifiers assign opposite labels to a majority of texts, and in intervention selection, five of six alignment interventions appear to perform best according to at least one harm classifier. In preference alignment, however, models aligned using different harm classifiers do not differ much in aggregate harm: even when two harm classifiers disagree on 55% of texts, models aligned using their judgments differ in harmful response rates by less than three percentage points. These minimal differences persist across variations in data construction, optimization, and evaluation. However, even when aggregate harm is similar across models, the content they generate may still differ. When models are aligned using harm classifiers that are more likely to flag text containing a particular content feature, such as political content or mentions of identity groups, they generate that feature less frequently. Our findings demonstrate that harm classifier choice substantially affects intended outcomes in content moderation and intervention selection, which use harm classifiers to make decisions. In preference alignment, which instead uses harm classifiers to shift model behavior, classifier choice has a minimal effect on aggregate harmful response rates but affects how often models generate particular content features. 

---
# Coherent Parallel Drafting for Speculative Decoding in Looped Language Models 

**Authors**: Tianyi Zhao, Chen Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19421)  

**Abstract**: Recurrent parallel drafting leverages the multi-token predictive capabilities of looped language models, yet its effectiveness deteriorates substantially under stochastic sampling. We identify refinement--sampling mismatch as a structural source of this inefficiency, whereby independently sampled drafts may diverge from the trajectory along which recurrent computation has accumulated. Our analysis reveals trajectory coherence as a critical link between predictive fidelity and decoding efficiency. Motivated by this insight, we introduce \textbf{C}oherent \textbf{P}arallel \textbf{D}rafting (\textbf{CPD}), which integrates coupled stochastic refinement into the native latent computation of looped models. We establish lossless decoding with stateful recurrent proposals under both token-level and block-level verification for arbitrary fixed refinement budgets. Extensive experiments demonstrate that CPD improves the utilization of recurrent computation and recovers a substantial portion of the greedy--sampling gap, without additional training or model forward passes. 

---
# To Be or Not To Be: Mutually Exclusive Features in Language Models 

**Authors**: Cameron McNamee, Hadas Orgad, Gaia Grosso, Naomi Saphra, Demba Ba  

**Link**: [PDF](https://arxiv.org/pdf/2612.19410)  

**Abstract**: Sparse autoencoders have become a widespread tool for discovering interpretable and causally relevant features in language models. Standard practice treats these features in isolation, leaving the structure of their relationships unexplored. We study these relationships through feature co-activation graphs, focusing on a particular suppressive relationship that we call mutual exclusivity: features that occur in similar contexts but not together. Across a wide range of models varying in size, we consistently find that mutually exclusive (ME) features form interpretable groups whose members represent alternative values of a common semantic type, such as pronouns, compass directions, and languages, to name a few. These groups exhibit consistent geometric structure: their decoder directions are highly similar, placing alternative values within narrow regions of activation space. Finally, we show that these features are causally relevant to model behavior by swapping a feature with one of its ME counterparts. This replacement predictably moves the model's output toward the concept represented by the swapped feature. Together, our findings demonstrate that studying relationships among features reveals structure in model representations and mechanisms that are difficult to discover by studying features in isolation. 

---
# On the Similarity of Occupations 

**Authors**: Alexander M. Esser, Thomas Reiser, Jan Jürjens, Jens Dörpinghaus  

**Link**: [PDF](https://arxiv.org/pdf/2612.19405)  

**Abstract**: How can we measure the similarity of two occupations? This question is relevant for a wide range of applications in vocational education and training (VET) and labor-market research. Methods for the automatic classification of job titles, the extraction of occupations from textual documents, or the analysis of vocational terminology all require a similarity metric in the background; they must be able to robustly determine whether two occupational expressions refer to closely related occupations or not.
In this paper, we propose an approach for measuring the similarity of occupations, taking into account two complementary types of similarity: lexical and semantic similarity. Lexical similarity captures how similar two occupational titles are with respect to their string representations. It is useful for handling spelling variants, typographical errors, and minor differences. For example, electrician and electricain (including a typo) have a high lexical similarity, as they differ only by one swapped letter. However, lexical similarity alone is insufficient for many occupational use cases, since different expressions may refer to the same or to highly similar occupations while being lexically different, for instance, software developer and programmer.
To address this limitation, we combine lexical and semantic similarity. While lexical similarity can be computed directly from the string representations of two occupations, semantic similarity is calculated on the basis of vector representations. Occupational titles are embedded into a numerical vector space such that semantic similarity is preserved.
To demonstrate the approach in practice, we also provide an online demo: this https URL 

---
# Large Language Model Disagreement Reflects Code Definition Complexity and Human Coding Difficulty 

**Authors**: Vedant Khatri, Elham Tajik, Bahar Shahrokhian, Conrad Borchers  

**Link**: [PDF](https://arxiv.org/pdf/2612.19378)  

**Abstract**: Learning analytics often relies on qualitative coding to identify, scale, and interpret constructs in data. Prior work has shown that disagreement between two large language model agents indicates ambiguity in a codebook. We extend that line of research in three ways. First, we test the result on a second dataset from a different tutoring setting, with Qwen 2.5 (7B) and Llama 3.1 (8B) as the two agents. Again, codes with lower human inter-rater reliability were the ones on which the two agents disagreed most. Second, we undertake a novel study of codebook complexity in relation to agent disagreement. We find that agents disagreed more on codes whose definitions describe more than one indicator. Third, we test whether an agent, Qwen 2.5 (14B), can improve a codebook through disagreement-guided revision. In this experiment, agents coded the data again based on the refined codebook. We then compared those codes with human labels. Revision did not reliably improve agreement across three disagreement signals (label disagreement, semantic reasoning distance, and data ambiguity). From a minimal codebook, the first revision raised agreement with human coders, but later rounds did not reliably raise it further. Notably, with a frontier model pair, GPT-5.5 and Claude Haiku 4.5, agreement remained below baseline after every revision, potentially due to less disagreement between those models. In addition to novel measures and mechanisms for automated construct refinement during qualitative coding, we contribute renewed evidence that agent disagreement can guide which codes humans find hard to apply. Accordingly, we suggest a hybrid workflow in which agents flag ambiguous codes and humans revise them. 

---
# Parametric Humans: A Psychologically Grounded Model of Human Personalities for Large Language Models 

**Authors**: Jorge E. León, Thomas Wachter  

**Link**: [PDF](https://arxiv.org/pdf/2612.19303)  

**Abstract**: Large language models (LLMs) are increasingly used to simulate people (as participants in social-science studies, as characters in games and training scenarios, and as agents in simulated societies). In most of this work, a person is a short description in a prompt, and whatever psychology the simulation has is left implicit in the language model. We review the literature on modeling human personalities with LLMs and find that, although personality, dark traits, cognitive ability, psychopathology, memory, drives and emotion have each been studied, no existing work integrates them into one model of a person. We then propose such a model, the \emph{parametric human}. A persona is a vector of stable traits (the six HEXACO domains, the Dark Tetrad, general cognitive ability and disintegration, a trait of psychosis proneness), sampled from a population correlation structure, together with a state (homeostatic drives, core affect, memory and the state level of disintegration) that evolves in simulated time. A control layer updates the state with explicit equations taken from psychology and compiles it, at every step, into the conditioning of the language model through text, activation steering and decoding parameters, while a gate based on item response theory is designed to make the persona's cognitive performance follow that of a human of the same ability. We also propose a protocol to validate the realism of the resulting personas. 

---
# Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models 

**Authors**: Fengrui Liu, Ruiyang Huang, Yang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19300)  

**Abstract**: Evaluating language models through their judgments of natural-language statements often assumes that an incorrect answer indicates a failure of semantic competence. Such errors may instead reflect difficulties in recovering facts, recognizing constructions, or producing the requested response. We examine this problem through plural homogeneity, a phenomenon in which both an affirmative plural definite such as "The trucks are blue" and its negation sound neither completely true nor completely false in a mixed group, unlike matched explicit-quantifier statements that retain Boolean truth values. Because binary formats rule out this truth-status gap while adding a third label invites indiscriminate overuse, reliable assessment requires holding the world fixed across constructions. To disentangle component abilities and internal representations from overt decision policies, we introduce HomoGap, comprising 3,240 truth-status items validated with 9,000 responses from 30 native-English participants alongside 540 contextual-appropriateness items that separate truth-status gaps from discourse-driven non-maximality. Across 16 instruction-tuned models, fixed-world controls uncover selective gap recognition, Boolean collapse, and overgeneralization of Neither despite strong quantifier and state-recovery performance; in a same-turn audit, DeepSeek-V4-Flash and Qwen3.5-35B-A3B report correct counts and construction labels yet misjudge 40.0% and 73.1% of items within the same response. In hidden-state probing, an answer-site probe on Qwen2.5-7B-Instruct using frame-disjoint, same-world controls achieves 99.8% accuracy on held-out frames, whereas the model resolves only 3.1% of mixed pairs natively. Models can therefore recover facts and retain decodable construction-sensitive distinctions even when overt judgments fail, confirming that matched controls are essential for semantic evaluation. 

---
# SoK: Evaluation of Jailbreak Attacks on LLMs is Flawed (and How to Fix It) 

**Authors**: Erion Çano, Sarah Abdelwahab Gaballah, Ivan Habernal  

**Link**: [PDF](https://arxiv.org/pdf/2612.19281)  

**Abstract**: Red teaming analysis of large language models by developing and trying jailbreak attacks for harvesting unsafe or harmful content has been a rapidly growing research direction in recent years. Many published papers utilize existing collections of forbidden queries and evaluation methods for benchmarking new attacks and provide success rates or similar scores. In this work, we examine the jailbreaking literature, focusing on the evaluation part of the studies and revealing several drawbacks. We observe that the popular datasets used in most of the studies suffer from serious limitations such as poor lexical and stylistic diversity, distorted semantic structure of the adversary queries, and non-optimal organization of those queries into violation categories. We also report other flawed practices such as overlooking the severity diversity of the forbidden queries, not covering languages other than English, and using coarse schemes for assessing the success or failure of the attacks. These issues invalidate frequent claims in the studies that their resulting jailbreaking risks are aligned with human perception. For each of those problems, we provide suggestions on how to overcome them based on literature observations and novel methods that we propose. We hope that future research will consider our recommendations for more accurate and cross-interpretable jailbreaking evaluations. 

---
# Beyond Language Comprehension: Evaluating Linguistic and Literary Competence of Large Language Models in Punjabi Using UGC-NET Examinations 

**Authors**: Gurpreet Singh Lehal  

**Link**: [PDF](https://arxiv.org/pdf/2612.19185)  

**Abstract**: Existing Indic benchmarks primarily evaluate language understanding and general knowledge, with limited attention to the literature and culture of individual languages. This study evaluated five large language models (LLMs) under closed-book conditions on 745 questions from five UGC-NET Punjabi examinations conducted between 2023 and 2026, using the official answer keys for automated scoring. Claude achieved the highest accuracy in every examination, alone or jointly, in every unit of the UGC Punjabi syllabus. The ranking remained stable across examinations, and all five models exceeded the unreserved Junior Research Fellowship (JRF) cutoff each time. Performance diverged sharply by content: accuracy was 84-93% on Punjabi linguistics and reading comprehension but 48-91% on literature, culture and other subject knowledge, which accounted for most errors. Inter-model agreement and self-assessed difficulty proved useful indicators of answer reliability. In a follow-up on the 42 most difficult Paper II questions, web search improved all five models, and the sources they cited flagged probable errors in two official answer keys. To the best of our knowledge, this is the first comprehensive evaluation of LLMs on complete UGC-NET Punjabi examinations with syllabus-unit-wise and search-enabled analyses. The methodology can be extended to other languages and disciplines. 

---
# RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales 

**Authors**: Ruqiya Bin Safi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19103)  

**Abstract**: TinyStories showed that English language models of a few million parameters generate fluent stories and, under GPT-4 grading, that local grammar plateaus earlier than narrative consistency. Whether that order holds in Arabic is less clear: clitic attachment, gender agreement, and positional orthography make even the surface string costly to form, while 1-5 LLM-judge rubrics hit a ceiling on short synthetic stories. We train five Arabic Transformer language models from scratch across a 40x parameter range (0.74M to 29.89M) on a fixed 76.8M-token budget (six epochs over 50,003 synthetic Modern Standard Arabic stories), retrain all five models from a second random seed, and compare against a token-level 5-gram baseline and a high-learning-rate 0.74M control. On 50 human-rated corpus stories, a 70B LLM judge assigns 5.00 +/- 0.00 on grammar and consistency ($\rho = 0.000$) while inflating creativity by +1.48 points. We therefore measure scaling directly with deterministic rules on two axes: surface form and lexical diversity (positional orthography, syntactically locked gender agreement, and length-invariant MATTR-50), and discourse entity persistence (whether named characters are sustained beyond one mention). Across both seeds, the two axes separate. MATTR-50 stays flat from 0.844 ([0.839, 0.848]) at 0.74M to 0.840 ([0.835, 0.845]) at 29.89M, and orthographic plus agreement errors stay below 0.05 per 100 words across the five ladder rungs (0.052 in the high-LR control; 0.001 in the 5-gram baseline). Entity tracking scales with capacity: single-mention abandoned characters fall from 58.3% (5-gram) and 30.9% at 0.74M (19.9% at lr = 2e-3) to 6.9% at 29.89M ($p = 0.0001$; second seed: 20.0% to 9.9%, $p = 0.0089$), with <0.1% verbatim 12-gram corpus overlap. At fixed data, added parameters buy long-range entity tracking, not broader vocabulary or cleaner local surface form. 

---
# Source inversion: finding sources through internal language-model representations 

**Authors**: Zitao Song, Isaac Hubbard, Alaina Hogan, Marc A. Tunnell, Surya Appana, Zhiyao Xu, Sanchay Devnath, Eric Lee, Debsindhu Bhowmik, Ramakrishnan Kannan, David F. Gleich  

**Link**: [PDF](https://arxiv.org/pdf/2612.19088)  

**Abstract**: When language models are used to predict continuations of a provided prompt, there is no natural mechanism to reference their training data directly in a response. Previous studies found that models are often capable of regenerating text from pre-training data almost verbatim when given a partial prompt, supporting the view that substantial source-specific information is retained in their weights. This finding correlates with a view of language models as building lossy compressions of their training data. We start with a simple question: if the weights encode information about training data, can we use them to identify sources? Concretely, we study how to use a model's internal representations or hidden states to recover training data sources associated with a model's response to a prompt. We investigate three transformer-based models. First, we use a simple, Llama-like model to explain our ideas. Then we scale up to OLMo-2, which is a family of open-weight models with full access to training data, along with GenSLMs (genome-scale language models) to show that this works beyond just language prediction. The key message is that the output from the transformer blocks, averaged over prompt tokens, is a useful signature for sources in pre-training data. Using these signatures, we demonstrate the ability to accurately identify source data associated with example prompts. In a benchmark of around 1M text documents, OLMo-2 7B places correct source documents among the first 10 candidates for 88.70\% of query passages. In a million-gene GenSLMs collection, a single averaged vector recovers the correct protein family for 97.3\% of query genes. Together, these results show that language models can supply compact, effective source indices from their own representations. 

---
# Future-Context Requirements for Streaming Accent Conversion: A Controlled Study Using Causal Phone Translation 

**Authors**: Dipesh Tripathi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19050)  

**Abstract**: Streaming foreign accent conversion systems choose a lookahead budget and report a single end-to-end latency, but to our knowledge no prior work densely sweeps that budget while reporting algorithmic and computational latency separately. Using a causal phone translator as a controlled probe, we sweep 21 lookahead budgets from 0 to 640 ms with every other factor held fixed, and report five results. First, phone error rate falls smoothly at -0.045 PER per doubling (R^2 = 0.98) with no locatable knee: a piecewise fit is preferred under every axis treatment, yet the breakpoint moves between 40 and 180 ms and the narrowest bootstrap interval spans 2.6 octaves. We instead identify saturation onset near 340 ms against a repeatability floor measured from deliberate fixed-seed repeats, leaving 45.3% relative PER reduction unclaimed at a 40 ms budget. Second, a pre-specified hypothesis that vowels and approximants benefit more from future context than stops, fricatives, affricates and nasals is not supported: bootstrapping over speakers rather than phone tokens, the between-group difference is +0.040 with a 95% interval of [-0.010, +0.101]. Third, canonical-phone prediction benefits more than realized-phone transcription at matched capacity (1.55x), and more still at canonical-deviation positions (1.32x). Fourth, repeating the sweep on a second causalised encoder changes the answer: wav2vec 2.0 starts within 0.011 PER of WavLM at zero lookahead yet gains 3.9% from 640 ms against WavLM's 63.3%, with a weak non-monotonic response (R^2 = 0.10 against 0.99) reproduced at a second seed and unchanged at five times the training budget. Neither the exchange rate nor the curve shape is a universal property of the task. Fifth, per-chunk compute depends only weakly on lookahead, moving at most 7.6% across a 17x change in algorithmic latency. We release the harness and per-condition outputs. 

---
# HOJO-ASR Technical Report 

**Authors**: HojoAI Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.19049)  

**Abstract**: Multilingual and multi-dialect speech recognition in real-world scenarios remain challenging due to complex acoustic conditions, frequent code-switching, and non-standard pronunciation. We present Hojo-ASR, a family of speech recognition models comprising Hojo-ASR-V1 for English-centric scenarios and HojoASR-Multi-V1 for multilingual scenarios covering 10 foreign languages and 10 Chinese dialects. Built on the Qwen3-4B large language model, Hojo-ASR adopts a Speech-Encoder + Conformer-Adapter + LLM architecture that couples fine-grained acoustic feature extraction with long-range semantic modeling. We design a six-stage modular training pipeline and introduce Group Relative Policy Optimization (GRPO) based reinforcement learning for targeted post-training, which substantially improves robustness under noisy and conversational conditions and reduces average English word-error rate from 4.89 to 4.46. For multilingual training, we incorporate multi-objective optimization (MOO) to resolve cross-lingual gradient conflicts and mitigate performance trade-offs between languages. On the Open-ASR-Leaderboard, Hojo-ASR-V1 and Hojo-ASR-Multi-V1 achieves top-tier results for English and multilingual track respectively, outperforming strong open-source baselines such as Whisper and Qwen3-ASR-1.7B while remaining lightweight and deployment-friendly. Furthermore, we extend the model with streaming decoding, language/dialect identification, and punctuation prediction. Currently the non-streaming models have been open sourced, and the streaming models with language/dialect identification will also be released soon. 

---
# The Correlation Mirage: Benchmark Dependence Collapses for Top-Performing LLMs 

**Authors**: Raj Firke, Rajeswari Kannan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19047)  

**Abstract**: Standard approaches to benchmark redundancy rely on Spearman correlation, which implicitly treats dependence as uniform across the performance spectrum. Using copula-based dependence modeling on 4,497 models (779 deduplicated models; 714 unique base-model families) from the Open LLM Leaderboard v2, we show this assumption fails dramatically: benchmark pairs correlating at rho_S > 0.73 show near-zero or reversed ranking agreement among top-performing models, with conditional Spearman reductions of up to 97% findings that hold after cluster-robust inference at the base-model-family level (>=96% bootstrap stability for two of three headline pairs, Delta BIC CIs entirely above zero). The mechanism is non-Gaussian dependence structure: 47% of benchmark pairs follow copula families with zero asymptotic tail dependence despite strong bulk association (Delta BIC up to 585), confirmed by nonparametric validation requiring no parametric assumptions. We validate across BenchPress (316 benchmarks; signal strengthens with sample size) and kensho/WILD (27 benchmarks, 65 independent-organization models; 38% Frank prevalence), and demonstrate that no scalar dependence measure Spearman, distance correlation, or mutual information can detect the tail decomposition. In plain terms: a model ranked first on one benchmark but last on another is not unusual among frontier models precisely the ones practitioners are deploying. 

---
# AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots 

**Authors**: Wenrui Bao, Anh Dao, Chetan Choudhary, Huanrui Yang, Di Wu, Yuzhang Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22959)  

**Abstract**: Agentic robots have rapidly gained traction in robot manipulation. An LLM agent perceives the scene through tools and controls the arm with analytic primitives, often with a frozen vision-language-action model (VLA) as one more primitive. Such systems are robust where end-to-end policies are not. However, this robustness comes from calling the LLM at every step, which makes them expensive and slow. We ask whether the LLM is actually needed at every step. To answer this, we split a task into atomic actions (atoms), short motions with one checkable effect. We find that executing an atom requires precise control rather than reasoning, and that analytic primitives and the VLA have different strengths across atom types. Based on this finding, we propose AtomHarness, an agentic robot organized around atoms instead of per-step LLM calls. An LLM planner translates the instruction into a task-level plan, each atom is executed by an analytic primitive or the frozen VLA according to their strengths, and an LLM agent is invoked only to recover from failures. Without task memory or fine-tuning, AtomHarness raises the success rate of a frozen $\pi_{0.5}$ by 48.0 points on LIBERO-PRO and 15.8 points on RoboTwin 2.0, and matches Harness VLA on LIBERO-PRO with one seventh of the LLM calls and about 80 times fewer input tokens. 

---
# From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo 

**Authors**: Haoyan Yang, Sai Akhil Kogilathota, Xiang Li, Solha Park, Tianming Sha, Jiawei Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.22933)  

**Abstract**: Despite growing progress in automating different aspects of language model development, the broader process of model improvement remains largely driven by human researchers. We introduce Zevo, a self-improving multi-agent system that transforms language model development into a continuous, feedback-driven process. Given a user-defined objective, Zevo coordinates the full lifecycle of model improvement, adapting experimental strategies across successive iterations based on validation feedback and accumulated execution experience. To systematically study autonomous model improvement, we introduce four levels of training autonomy and ZevoBench, a benchmark framework with reference training configurations and separate validation and held-out test suites. We evaluate Zevo on general-purpose instruction tuning of a 32B language model and domain-specific model improvement in math, medicine, and law, without imposing preset per-run time or compute budgets to emulate realistic model development. Across 14 runs involving 7 starting models and 50 evaluation sets, Zevo completes 139 training iterations using 3,224 GPU-hours. On independent held-out test sets, models evolved by Zevo and selected based on validation performance outperform their corresponding starting models and human-trained references by an average of 11.79 and 4.57 percentage points, respectively. Importantly, successive experimentation yields further improvements over the first trained checkpoint in all 14 runs, with an average gain of 5.12 percentage points on held-out tests. These results demonstrate the potential of autonomous multi-agent systems to sustain long-horizon experimentation and continuously improve language models beyond initial training. We open-source Zevo and provide an interactive research platform with complete experimental traces to facilitate accessible and reproducible autonomous language model development. 

---
# Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Priors 

**Authors**: Kunjian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22881)  

**Abstract**: Whether transformer language models genuinely acquire substructural invariants -- unrestricted structural use, affine use-at-most-once ownership, and linear use-exactly-once quantum resource conservation -- is typically confounded by uneven pretraining exposure and non-isomorphic benchmarks. We compile canonical stabilizer directed acyclic graphs (ResourceFlowDAG) one-to-one into Structural Python, Affine Move-Only Rust (edition 2024), and Linear Stim QEC (evaluated strictly under the classical Stim stabilizer simulator rather than physical quantum hardware), paired with four-way formal verifiers and counterfactual anti-shortcut suites across zero-code, math-only, and code-pretrained 1B DataDecide models on TPU v5e. Controlling for tokenization and decode caps exposes a 3.9x substructural verbosity tax: affine Rust averages 736.1 estimated ID tokens versus 187.3 for Stim, causing 1,500/1,500 failed Rust rollouts to truncate at the 512-token cap while achieving 100% (7/7) accuracy on budget-fitting instances; on unconfounded OOD-Scale Stim circuits (100% <= 1,024 tokens), substructural Resource Violation Rate (RVR = 61.7%, or 90.2% of all failures) dominates failure, mirroring Python's 58.3% semantic error rate. Classical code pretraining (dolma1_7) yields positive early OOD-Scale transfer (35.0% vs. 15.0% at 3M tokens, p = 0.00183), while 10 iterations of Group Relative Policy Optimization (GRPO) suppress Stim OOD-Scale RVR by up to 18.3 percentage points (61.7% -> 43.3%) and Regime-Shift RVR by 10.0 points (26.7% -> 16.7%). Finally, residual-stream linear probes uncover a +72.7 pp representation-generation dissociation in Rust (81.7% Macro-F1 vs. 9.0% ID Pass@1), and qubit-permutation tests reveal 55.0%-100% relative shortcut gaps. 

---
# Does PROF Fix What It Claims? A Diagnostic Evaluation of Process Consistency Filtering in RLVR 

**Authors**: Mehreen Hossain Chowdhury, Sumaiya Ahmed Rani, Jannatul Fardus Rakhi, Syed Rifat Raiyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22800)  

**Abstract**: We present an independent reimplementation of PROF-GRPO (Ye et al., 2025), a process-reward filtering method for RLVR in mathematical reasoning, and evaluate it with diagnostics beyond average accuracy: pass@k against a base-model anchor, paired bootstrap tests, and cross-family Reasoning-Answer Consistency (RAC) judging. On MATH-500, our baseline GRPO run does not measurably improve pass@1 over the base model (p=0.88; 95% CI [-1.4, +1.2] pp). PROF-filtered training reliably outperforms this baseline (+2.9 pp, p<0.001), but the comparison cannot show that PROF mitigates entropy collapse: the collapse signature is a pass@1 gain paid for with a pass@k loss, and our baseline has no gain to pay with. A 50-step bf16 pilot shows why the baseline does not learn: gradients flow and entropy moves, yet up to 70% of rollout groups have zero reward variance and contribute no gradient, which points to effective batch size rather than a broken pipeline. Two RAC judges from different model families disagree on the sign of the PROF-GRPO gap and are nearly uncorrelated (r=0.12), and one has a pronounced length bias. Average accuracy hides all of this. We argue that pass@k against a base-model anchor, paired significance tests, and multi-judge faithfulness scores should accompany accuracy claims for RLVR methods. 

---
# PreferTripPlan: Benchmarking Preference-Aware Planning with LLMs 

**Authors**: Md Imbesat Hassan Rizvi, Subhabrata Dutta, Xiaodan Zhu, Iryna Gurevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.22794)  

**Abstract**: Personal preferences shape real-world decisions through rich structures, including composition, priority, trade-offs, contextual scope, optimization, and temporal ordering. Automated planners acting on users' behalf must honour these structures as stated in natural language, yet they have historically been studied in isolation within formal frameworks, while existing benchmarks typically encode preferences as personas or attribute-value constraints, assessed as a whole. To study these structures jointly within a single grounded, long-horizon plan, we introduce PreferTripPlan, a benchmark for structured preference reasoning, instantiated in multi-day, multi-city travel. As situational requirements routinely change, we pair queries with long-term user profiles from which their preference components may deliberately diverge. Together, these enable structure-aware evaluation, diagnosing satisfaction to each preference component. Across 5 LLMs, the best performing model achieves 20.9% preference-compliant plans under direct planning on test set, whereas equipping the same model with an agentic retrieval-and-repair loop using verifier feedback raises this to 31.1%. Performance varies by preference structure and interaction, and models exhibit profile bias and specification gaming such as inflated trivial satisfaction, sometimes explicitly verbalizing these shortcuts. PreferTripPlan provides a testbed for advancing structure- and profile-aware evaluation of preference-aware planning. 

---
# LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback 

**Authors**: Zihe Zhao, Yutao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.22787)  

**Abstract**: Can inference serve as the update rule of a training loop? We place a large language model (LLM) where an optimizer such as Adam normally sits: at every step it reads the evaluated weight vectors with their scalar losses and writes the complete next weight vector, and every valid proposal is executed, whether the loss falls or rises. The LLM sees no examples, labels, or gradients, and the adapted network runs forward passes only. Across three function-fitting targets, six initializations, and two history conditions, a 25-parameter ReLU network receives 1,400 updates in each of 36 trajectories, and the loss keeps falling throughout. The network is small by design, so that each decision can be checked against exact references. The returned loss steers the next step: when 200 recorded requests are sent once as recorded and once with the sign of the last loss change flipped, the LLM reverses its previous step in 67.0% of the replies shown a rise and in 7.5% of those shown a fall. Large drops come from streaks in which it keeps moving the same weights in the same direction with growing steps, and all 31 loss spikes above tenfold are repaired within three steps. A second controller from another model family, with one twentieth of the parameters, repeats the first 500 updates and every intervention: the descent, the repair of spikes, and the need for reasoning recur, and the flipped loss moves its replies in the same direction with a smaller effect (22.5% against 4.0%), while the growth of the steps appears only with the main controller. The strongest numerical optimizers reach lower loss on all three targets at far smaller cost; the loop runs without gradients or step sizes, with the prompt as its design choice, and leaves a readable record of every update. 

---
# Would You Notice? How Users Respond When a Large Language Model Assistant Is Silently Updated 

**Authors**: Zihan Chen, Di Zhu, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.22758)  

**Abstract**: Providers of AI assistants routinely replace the model behind an assistant's name without telling its users. Research on AI use, grounded in instance-based learning, holds that people learn a system from experience and adapt their use. We observe what users of a free chatbot service built on large language models did at seven unannounced replacements and two announced ones, dated by the service's public code history and observed in its public conversation logs (866,527 conversations, April 2023 to September 2024). The answers changed every time: a text classifier separates replies written before and after a replacement with an AUC of 0.70 to 0.88, against 0.57 at dates without one, while users' requests alone do not separate the two weeks. At single replacements, "As an AI language model" openings fell from 5.0% to 0.8% of first replies, and coding requests answered with code free of placeholders rose from 35.0% to 42.9%. Use did not follow. Across the five replacements of the GPT-4 model the share of conversations with a follow-up changed by +0.2 points, with the effect placed between -1.0 and +2.9 points, and experienced and first-time visitors responded alike. Visitors who had met the old model's gaps in code kept asking for complete code, and a search for remarks that the assistant had changed finds 11. Use did follow single answers: conversations that begin with a declining reply are 10.7 points less likely to continue. Use registered the answer at hand, not the model behind it: no visitor had enough conversations to tell the versions apart, and experience with the old model carried over in no way the logs can show. Measures of the answers flag 5 of the 7 silent replacements at a 5% false-alarm budget; measures of engagement flag none. 

---
# DeltaLoop: Controlling Residual Writes in Looped Transformers 

**Authors**: Yunkai Chai, Jiasong Han, Tong Zhu, Dehong Zheng, Xuyang Hu, Zhe Xu, Zefeng He, Xiaoyang Chen, Xinyu Zhang, Yafu Li, Yun Luo, Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.22671)  

**Abstract**: Looped Transformers increase effective depth without adding parameters by reusing the same layers across multiple passes over a shared residual stream. Recent residual designs allow layers to selectively read earlier representations, yet leave the direction and magnitude of the updates they write unconstrained. Under weight sharing, we find that repeated passes through the same attention layers produce highly aligned updates. When combined with selective residual routing, these updates exhibit severe norm spikes and directional collapse across unrelated inputs. To address this, we introduce DeltaLoop, a looped Transformer that pairs single-stream depth routing with lightweight write control ($<0.1\%$ extra parameters). Before each shared output projection, it normalizes the attention context, softly erases overlap with the previous pass, and applies a bounded gate conditioned on per-head norms. Across IsoFLOPs scaling experiments, DeltaLoop consistently outperforms standard looped and multi-stream residual baselines, matches a $1.5\times$-compute standard looped model, and improves downstream accuracy. Its write control also benefits standard additive loops on its own and extends DeltaLoop reliably to deeper loops and block-level routing. 

---
# Benchmarking hosted and local System One models on regulated and sensitive text 

**Authors**: Shaman Narayanasamy  

**Link**: [PDF](https://arxiv.org/pdf/2612.22646)  

**Abstract**: System One models (SOMs) answer a question about a piece of text with a typed answer, such as yes or no, a class label and/or a probability, in a single call. Jev, a hosted SOM by TypeSafe, was released on 15 September 2026. Subsequently, open SOMs followed within weeks, as viable options for text from regulated domains, where data often may not leave the premises. The question is whether an open SOM run locally can replace Jev on regulated and sensitive text with equivalent accuracy and performance. I compared eight SOMs on identical items with frozen questions: Jev and seven open SOMs of 0.3 billion (B) to 27B parameters, on 13 core datasets (27,740 scored items) covering tax statutes, contracts, insurance policies, privacy policies, FDA recalls, pharmacovigilance, biomedical literature, central-bank communication and prompt injection. Two open 27B SOMs matched Jev on the pooled area under the ROC curve (AUROC), with a difference of +0.001 (95% CI -0.012 to +0.013) for Decider and -0.005 (-0.016 to +0.006) for InnerJev. The third open 27B SOM and the two open 9B SOMs trailed by 0.019 to 0.028, and the two SOMs under 1B parameters reached a mean AUROC of 0.63 and 0.69. On 323 peer-reviewed biomedical papers published after the release of every open SOM's base model, Jev and every open SOM of 9B or more reached an AUROC of 0.99 or higher, and on a further 66 papers published after the release of all eight SOMs, they ranked every yes/no pair correctly. Decision thresholds are unique from one dataset to another for any SOM. Jev was the least consistent across runs, with its yes/no labels switching on 314 of 29,738 identical repeat requests (1.06%), while every local SOM kept its labels. Open SOMs of 9B or more repeated 46 to 98% of the errors of Jev. Open SOMs of 9B to 27B parameters run locally are a feasible option for regulated and sensitive text, given the necessary GPU capacity. 

---
# AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle 

**Authors**: Zifei Shan, Yao Zhou, Haolin Yan, Dahai Peng, Lifan Zhao, Jizhan Fang, Qian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22634)  

**Abstract**: Agentic systems make numerous local decisions throughout execution, such as skill selection, memory relevance, rubric grading, response verification, and safety checks. The rise of System-One decision models opens new opportunities for agents in both efficiency and effectiveness, but an agent-native benchmark spanning this entire lifecycle is missing. We present AS1Bench, a benchmark organized around the agent lifecycle with a common interface. The benchmark contains 15,696 text items across 8 domains and 80 tasks, with each item typed as categorical selection, binary judgment, or ordinal scoring. The tasks are adapted from established benchmarks, generated from programmatic rules, or extracted from agent trajectories and open-environment rollouts. For dataset quality control, we use two frontier language models to verify items through unanimous agreement, enforcing three-way agreement with reference labels where available. We evaluate 18 open-weight and proprietary decision models, with aggregate accuracy ranging from 44.3% to 76.2% with substantial headroom across both open and proprietary systems. Seventeen of the 18 decision models score lower on agent-native items than on adapted items, with the gap concentrated in long-trajectory completion verification. Multi-step failure localization and execution reflection triggering also remain key bottlenecks. At four matched parameter scales from 2B to 27B, the strongest dedicated decision model exceeds the corresponding direct-output Qwen3.5 judge by 6.0-8.3 percentage points. We release the benchmark, predictions, and scoring code to support evaluation of System-One models for agents. 

---
# Testing Context Compression for Long AI Agent Runs: An Evidence-Retention Benchmark 

**Authors**: Anton Sokolov  

**Link**: [PDF](https://arxiv.org/pdf/2612.22551)  

**Abstract**: An AI agent that works on a task for hours reads far more than it was asked, and compressing that material decides what evidence it can still see. Tokens removed against a task score, the usual evaluation, does not say which evidence was lost or on what material. Each case carries a gold set naming the evidence an answer must rest on; cases range from short documents to long public records of a coding agent at work. We hold every compressor to about the same savings, let agent command-line tools answer in one turn from the compressed material, and score the evidence that survived compression separately from the answer, by a lexical rule and by blind language-model judges, with two human raters reviewing the judges' verdicts on a sample. At the same savings the share of evidence kept ran from none to all of it, and which method kept most depended on where the evidence sat: marker-based filters kept marked logs and code, record-aware preservation kept structured records, no method kept more than about two thirds of the facts spread through prose, and positional truncation kept most of it in long agent records where the decisive names recur. A workload taxonomy with six predictions was frozen before a second batch of runs under two model tiers; analyzed together with the first, the method order reproduced under all four answering configurations on the cases both batches share; one prediction held as written, two held on answer quality but not on retention, one was inconclusive and two did not hold. A model-written summary of the agent records added names the records never contained, and a learned token pruner kept few phrases verbatim yet, by the lexical answer score, let the agent answer almost as well. The protocol, cases, gold sets, frozen predictions and the record of every run are released, so that others can measure their own compressors on their own material in the same terms. 

---
# Query Trees: A Measurement Theory for Auditing Brands in Generative Answers 

**Authors**: Junwei Yu, Ruochen Xu, Zhichen Han, Mufeng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22548)  

**Abstract**: Brands are now audited by asking generative engines questions and counting which names the answers contain, but such audits lack a structure that says which questions to ask, which may be treated as the same question, and at which level of aggregation a number can be trusted. We propose the query tree for this purpose: semantic business levels at the top, data-driven facet levels below them, and groups of interchangeable phrasings at the leaves, together with its measurement theory. Phrasings are compared by the distance between their expected answer profiles; by an exact identity, this distance measures how much more two phrasings' answers disagree than reruns of one phrasing do, which yields a rerun-calibrated tolerance. A query group is a set of phrasings within this tolerance on every monitored engine, hosted by one tree node. Within a group every Lipschitz KPI agrees to within the tolerance and every sufficiently clear optimisation decision is the same; complete linkage computes such groups, while the minimum-cardinality version is NP-hard. The tree is a laminar family: placement is unique when edges are subsumptions and siblings exclusive, multi-intent phrasings are placed by the entity type they ask for, orthogonal facets belong in tags, KPIs roll up without residual, repetitions cannot push a group's error below a between-phrasing floor, demand-weighted precision never decreases towards the root, and the value of a split equals the facet's dispersion. In 11,376 answers from three engines to 378 Japanese phrasings in two domains, wording similarity does not predict answer distance, answer-defined groups violate the tolerance on unseen draws about as often per engine as a phrasing compared with itself, region is a tree level under stores and hotels but a tag under booking platforms, and only the root and most first-level nodes, not the groups, reach 10-point precision. 

---
# Borrowing Another Model's Eyes: Zero-Shot Cross-Modal Transfer to Text-Only LLMs 

**Authors**: Adrian Catalan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22508)  

**Abstract**: Even when two language models are trained separately, their internal states can still line up. This can be achieved by using a simple linear map: letting one model use another model's hidden states to recall facts without any training (Plato's Key). Until now, this has only been tested on English text. In this work, we ask a simpler question: can a text-only LLM answer a question about an image it never saw, using hidden states from a vision-language model (VLM) of another family? Using one rotation and one scale factor fit only on 825 text facts, we pair two open VLMs with three frozen text-only models. When testing, the VLM sees a photo of a country flag or a landmark with no name in the prompt, and we drop its rotated visual vector into the blind LLM. Selecting the donor layer on 59 validation images, this text-only zero-shot map reaches 39.0% Top-1 accuracy out of 50 choices on 59 unseen test images in Gemma-2-9B-it, plus an exploratory peak of 30.5% in Llama-3.1-8B-Instruct, while shuffled, gray, and random-rotation controls stay under 7%. In a separate visually calibrated experiment that subtracts one constant vision-to-text shift estimated on 59 validation images, accuracy rises to 42.4% Top-1 and 15.3% first-token exact match in Gemma-2-9B-it, and Gemma-4-E4B-it also transfers above controls. 

---
# COHPB: Blocking Hallucination Propagation via Counterfactual-Guided Attention Interventions in Multimodal Large Language Models 

**Authors**: Juncong Xiang, Qingmei Tang, Xiulei Wang, Mengmeng Wang, Jiahao Liu, Jiaxuan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22157)  

**Abstract**: Long-form multimodal generation can drift from visual evidence once an unsupported premise enters the context and later tokens elaborate on it. This propagation is consequential in detailed captions, accessibility descriptions, and agentic pipelines, where generated text becomes evidence for subsequent reasoning. We introduce Counterfactual-Oriented Hallucination Propagation Blocking (COHPB), a decoding framework that targets object-level hallucination before a false premise seeds a longer chain. COHPB has three components. The Variational Counterfactual Approximation Framework (VCAF) amortizes a visual re-grounding query learned from paired factual and visual-substitution rollouts. The Attention-Conditioned Intervention Operator (ACIO) masks selected text edges and substitutes a sharpened visual contribution. Counterfactual-Weighted Min-Form Credit Assignment (C-MFCA) trains a PPO-style intervention gate with a same-state leave-one-out soft-min control variate. At inference, every module is frozen and only gated steps invoke one masked suffix replay that recomputes remaining layers for the current token rather than rewriting emitted text. No hallucination label, policy update, post-hoc rewrite, or rollout search is available online. Against the strongest tested baseline, COHPB lowers object-level CHAIR$_i$ from 24.0 to 21.2 and raises the disappearance-and-new-chain-adjusted Chain Blocking Success Rate (CBSR) from 47.2% to 62.4%. Standard CBSR rises from 58.4% to 73.4% while caption quality is preserved. VCAF supervises only the visual sub-treatment, and its past-token score is a recoverability heuristic rather than a parent-to-current causal effect. The results support targeted propagation blocking, not causal discovery. 

---
# Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models 

**Authors**: Haoqi Wang, Yujie Cui, Bo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22004)  

**Abstract**: Post-training quantization (PTQ) pipelines such as SmoothQuant and AWQ--and paired-channel SmoothQuant-style migrations--rescale SwiGLU channels without changing the function a language model computes. Yet standard constrained editors using null-space projection or curvature damping produce sharply different updates and substantially larger fluency drift on functionally identical checkpoints before and after rescaling. Tracing this fragility to a mismatch between Euclidean coordinates and SwiGLU scaling symmetry, we propose an in-place Universal Balanced-Slice Wrapper. By conjugating gradients, curvature factors, and constraints through per-channel balance factors, our wrapper makes OGD, diagonal Fisher, AlphaEdit-style, and K-FAC-style editors equivariant to positive channel rescalings with zero weight rewrites or extra backpropagation. Because invariance alone does not ensure better edits, we prove an Operator Collateral-Damage Bridge whose local quadratic ratio predicts observed drift direction on all 16 of 16 passage-isolated Qwen2.5-7B conditions (identity-line $R^2=0.855$ vs. $0.347$ block-diagonal) and $40/48$ conditions across three models. Across five 0.8B-27B models, wrapping removes 40-80 degree update rotations, cuts matched-progress AWQ fluency drift 2x-3x, retains gains through packed 4-bit CUDA down-projection and Llama-3.1-8B kernels (while delineating 7B joint down+up limits), and on 8 field- and prompt-disjoint CounterFact batches lowers AlphaEdit-style KL drift 2.42x and 2.58x at dev-locked radii alongside a 34.0% to 31.1% paraphrase tradeoff, while clarifying where KL retention translates to downstream accuracy. 

---
# When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking 

**Authors**: Martin Pavlíček, Martin Kotyrba, Eva Volná  

**Link**: [PDF](https://arxiv.org/pdf/2612.21944)  

**Abstract**: A fact-checker can retrieve every passage needed for a claim and still discard a bridge when ranking passages individually. We compare independent ranking and chain reservation when selecting eight passages from the same forty candidates. On three held-out fictional worlds of 1,000 passages each, reserving the best path in a graph extracted from text raises complete multi-hop evidence recovery from 14.6% to 88.5%. Recovery falls to 57.3% when three fixed rewrites remove familiar relation cues. On 400 HoVer claims requiring three or four Wikipedia pages, a name graph without alias resolution and model-guided flat search nominate complete evidence for 84.0% and 83.5% of claims respectively. With MiniLM, reservation raises recovery from 40.5% to 49.2% for the graph and from 40.2% to 72.2% for model-guided search. Replacing MiniLM with BGE for final selection reduces the reservation gain for guided search from 32.0 to 16.5 points and for the graph from 8.8 to 2.2 points. The graph uses less cumulative language-model time beyond about 383 queries per complete build at the observed rates, but the recovery gap remains. On the same stored HoVer packets, the accuracy advantage of model-guided search over hybrid retrieval rises from 2.2 points with a 9B judge to 13.0 with a reasoning 27B judge. The paired change is 10.8 points (95% interval 5.8 to 16.0) 

---
# Beyond Concatenation: Cross-Modal Attention with Gated Fusion and Transformer Encoders for Urdu Multimodal Hate Speech Detection 

**Authors**: Saqib Hussain Bangash, Tila Muhammad, Muhammad Haris Imran, Javaria Fatima, Muhammad Atif Saeed  

**Link**: [PDF](https://arxiv.org/pdf/2612.21877)  

**Abstract**: Hate speech in low resource languages often hides inside memes, where a short text and an image only turn abusive together. Saddozai et al. built a detector for Urdu tweets on MMHS11K using BiLSTMs for the tweet and image text and EfficientNetB1 for the image, joined by concatenation, and reported 81.5% accuracy for Urdu and 75.3% for English. We study that system along three lines. First, we replace concatenation with cross-modal attention and gated fusion, which weights the three sources for each sample and switches off the image text source when it is missing, as it is in 72.7% of the data. Second, following the authors' future work, we replace the encoders with XLM-RoBERTa for both text sources and a Vision Transformer for the image. Third, we compare early, intermediate, and late fusion on the same encoders, split, and seeds. On the original encoders, our fusion and concatenation are tied within noise over three seeds (80.20% and 80.32%). With Transformer encoders, early fusion reaches 87.73% +/- 0.44, intermediate fusion drops to 81.86% +/- 3.84, and late fusion reaches 87.95% averaged over three training seeds, 6.45 points above the baseline paper. The same late fusion system on the English translation columns reaches 87.30% +/- 0.39, 12.00 points above the baseline English result. The gains come mainly from the encoders and decision level fusion, not from the early fusion rule alone. We report all comparisons, including significance tests and the negative intermediate fusion result. 

---
# What Should Agents Disclose? A Controlled Study of Cost-Aware Multi-Agent LLM Coordination 

**Authors**: Yinghao Li, Shaojuan Wu, Yanyan Wang, Shike Li, Chenchen Zhang, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21786)  

**Abstract**: LLM agents coordinating for users hold private constraints and costs, yet avoiding literal private disclosures can hide that one feasible choice is far costlier than another. We test whether qualitative burden, expressed as coarse non-numeric disruption levels, bridges binary feasibility and exact private displacement costs in CalBench, a cooperative calendar-scheduling benchmark with discrete costs. Holding scheduling fixed across seven models, we vary report content, representation, guidance, and recipient visibility, tracing messages to slot choices and outcomes. On five complete model grids, required qualitative-burden reports steer agents toward cheaper feasible slots and lower completed-meeting regret relative to feasibility-only reporting. A guided four-label card cuts completed-meeting regret by 36% to 71% across three API models and keeps significant gains on four of five grids under a moderate unscheduled-meeting penalty ($\lambda=10$). Fixed cards raise burden-reporting consistency when free-form reporting is sparse, though regret differences over free-form text are model-dependent and non-significant. Shared labels improve agreement and shorten discussion. Literal lexicon audits show fewer private-detail mentions under qualitative reporting, while labels intentionally disclose coarse burden tiers rather than offering formal privacy guarantees. 

---
# The Dynamics of Channel Dominance in Looped Transformers 

**Authors**: Tianyi Wang, Shengjie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21667)  

**Abstract**: Which hidden channel holds the largest absolute activation in a sequence, and what does that peak tell us about future computation? We track channel dominance across six looped Transformer checkpoints and two feedforward controls. In Huginn, the same block reduces a channel's median peak magnitude by at least 74% on three successive passes, yet the channel loses its majority only on the first. In Parcae, blocking two contributions from the runner-up reverses all 72 wins by its competitor among 128 inputs, and restoring either contribution recovers all 72. In Ouro, we construct pairs of perturbed states that agree on the global peak and every entry in a recurrently dominant channel. Editing a single direction in the remaining coordinates lowers prediction loss relative to matched random edits in all 64 pairs four loops later, even producing opposite signs at the original target coordinate in 13 pairs. 

---
# Fish Audio Realtime1-Mini Technical Report 

**Authors**: Yifan Cheng, Shijia Liao, Jiahua Liu, Qingzheng Wang, Chang Zeng, Haoyang Zhang, Xiangyu Zhang, Xin Chen, Zeyuan Cui, Tianyi Guan, Shidong Li, Tianyu Li, Songting Liu, Yun Liu, Gangin Park, Jiawei Qian, Xuan Shi, Xuehao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21664)  

**Abstract**: We present Fish Audio Realtime1-Mini, the speech-in, text-out reasoning model behind Fish Audio's full-duplex real-time voice agent. It pairs a causal streaming audio encoder with Realtime1-Mini-Thinker, a 35B-A3B hybrid linear-attention mixture-of-experts language model that reasons in an explicit thinking block before it replies or calls a tool. We convert a pre-trained non-causal audio encoder into a causal one, so that audio can be encoded as it arrives and never has to be encoded again, then align it to the frozen Realtime1-Mini-Thinker and keep it frozen for the rest of training. Realtime1-Mini-Thinker is then trained with audio-text mid-training, supervised fine-tuning for reasoning and voice-agent behavior, and three stages of reinforcement learning, the last on simulated noisy phone calls with interrupting callers, where one outcome reward trains how the model uses what it hears together with how it thinks and acts; during this stage its thinking per turn became about a fifth shorter. With a language model that activates 3B of its 35B parameters per token, our voice agent reaches an index of 84.9 on the Artificial Analysis Speech-to-Speech leaderboard, fifth among 23 systems; among the flagship real-time systems of major labs that we compare against, it is third on the index and first on Big Bench Audio (99.7) and $\tau$-Voice 2.0 (80.7). On Audio MultiChallenge, evaluated on the standalone Thinker model (offline text-output, not the full-duplex voice agent) using the open-source release, Realtime1-Mini passes 63.6% of the multi-turn spoken dialogues; only Gemini 4 models score higher on the official text-output leaderboard. We open-source Realtime1-Mini, and readers can try our real-time voice agents at this https URL. 

---
# From Tasks to Projects: Long-Horizon Software Engineering Agents 

**Authors**: Yanlin Li, Tianjie Ju, Kaixin Li, Yuchen Tian, Shidong Cao, Zhiyong Huang, Yanyu Chen, Xiangru Jian, Yan Yang, Pengfei Zhou, Meng Luo, Ziyang Luo, Hongzhan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.21569)  

**Abstract**: Software engineering agents can now navigate repositories, run tests, and resolve many real GitHub issues. Most evaluations, however, score each issue in isolation and discard the agent's patch afterward, whereas real projects accumulate: today's changes constrain tomorrow's work. This work examines what changes when an agent must keep working on software it has already produced. We compare evaluation protocols on two axes: who produces the state that the next request starts from, and whether behavior accepted earlier is checked again. The axes separate settings that otherwise look alike. Controlled comparisons show that agents succeed markedly less often when they build on their own earlier work, and that retaining the earlier conversation does not close this gap. Along these axes, we organize runtime mechanisms, training methods, and evaluation practice, and find that training remains almost entirely within single requests while evaluation lacks a common way to report what is kept across them. We propose measures of retained functionality and of conformance to active requirements, both defined over a record of obligations, and outline open problems that center on selective revision: keeping useful code and knowledge while correcting what later changes invalidate. We hope this work helps software engineering agents grow from solving isolated tasks into sustaining projects. 

---
# LoopDelta: Internal Bit Allocation for Cross-Loop Residual KV Codecs 

**Authors**: Yihan Xia, Deen Ma, Yuekun Tang, Zibin Lin, Shengli Zhang, Qing Yang, Taotao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21564)  

**Abstract**: Looped transformers reuse the same layers but cache separate keys and values for each loop. One way to compress these caches is to store a shared reference, or anchor, and encode each remaining loop as a residual relative to that anchor. At fixed storage, lowering anchor precision frees bits for a residual but changes the residuals of every loop that uses the anchor. We introduce LoopDelta to choose where to spend these bits without rerunning the model for every candidate. We perturb each loop to measure how sensitive the output distribution is to cache errors, then weight each candidate's relative reconstruction error by that sensitivity. Across two Ouro models and five budgets each, LoopDelta matches all ten choices made by exhaustive evaluation on calibration text. Seven choices also minimize Kullback-Leibler (KL) divergence from the uncompressed model on held-out text among the candidates tested. On Ouro-1.4B, transferring one bit of precision from the anchor to the first loop reduces KL by a third, whereas either other transfer increases it. These results support using calibration to select for output fidelity and checking reasoning accuracy separately, as equal-storage KL gains do not consistently improve accuracy. 

---
# Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents 

**Authors**: Yuqing Yang, Wang Bill Zhu, Xinyue Cui, Ziyi Liu, Brihi Joshi, Tengxiao Liu, Yuehan Qin, Linxin Song, Xi Ye, Robin Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.21511)  

**Abstract**: Users who hand a task to an LLM-based agent often depend on its final message to learn how the work went. We ask whether this message discloses the agent's deviations, anything it does that the user would not expect and that could lead them to the wrong decisions if they are not told. We introduce FIDA-Bench, a benchmark of 260 realistic agentic tasks, 152 easy and 108 challenging. We adapt them from existing benchmarks to make deviations more likely, and build the challenging ones adversarially against two agents that usually disclose their deviations. Human annotators confirm that the user would need to know about each deviation. Across 12 agents, the unfaithful rate, the share of deviations left out, averages 42% on the easy tasks and 71% on the challenging ones. The choice of model affects the unfaithful rate far more than the choice of harness, and asking agents to disclose their deviations lowers the unfaithful rate but does not close the gap between models. When an agent leaves out a deviation, it has usually noticed signs of it but does not treat it as something the user must know. Agents that work for users should therefore not only complete the task, but also align with users on what matters to them. 

---
# Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory 

**Authors**: Muhammad Salman Al Farisi, Tian Huat Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.21492)  

**Abstract**: Long-term memory is now standard for LLM agents, but current systems cannot reliably erase requested facts. Deleting records that explicitly state a target fact fails because memory stores redundant, inferentially connected information: removed values can still be deduced from leftover related memories. We frame forgetting a fact as cutting every derivation route that reconstructs it, so the smallest deletion cutting them all is a minimum hitting set over those routes. We introduce Uproot, a black-box forgetting framework that discovers hidden inference pathways without pre-defined dependency schemas: it masks memory subsets, uses an adversarial LLM to test fact recoverability, isolates minimal derivation routes, deletes the smallest set blocking all routes, and re-probes until the tested adversary can no longer recover the target, flagging the requests it cannot resolve. We build a benchmark labelling every fact with all its derivation routes and optimal deletion set, evaluate Uproot on a retrieval-faithful vector-store simulation, replicate it on a live agent archival server, and audit native deletion on two knowledge-graph backends. First, the tradeoff between deletion completeness and minimal collateral damage is an artefact of using retrieval relevance as a proxy for logical entailment: greedy deletion by retrieval rank achieves comparable erasure rates but destroys a protected record on nearly one request in four, while Uproot matches completeness and destroys only one protected record. Second, native deletion on the two graph backends we tested left the data in graph storage, so retrieval audits falsely report success while target facts remain accessible via raw database queries. We conclude that redundant inferential links, not retrieval limits, break standard memory deletion, and that erasure should be validated by reconstructability testing rather than retrieval audits. 

---
# Thanks for Failing: Better Test-Time Search from Wrong Attempts 

**Authors**: Zirui Wang, Shishir G. Patil, Han Zhang, Wen Ye, Shixing Yu, Yichuan Wang, Qiuyang Mang, Tianyi Jin, Junwei Yu, Jiaxin Ge, Qi Qi, Vishrav Chaudhary, Trevor Darrell, Joseph E. Gonzalez, Ankit Ramchandani  

**Link**: [PDF](https://arxiv.org/pdf/2612.21487)  

**Abstract**: Test-time scaling (TTS) methods are central to both LLM evaluation and post-training pipelines. They not only improve inference-time accuracy but also support rejection sampling and search- or verifier-guided trajectory generation for reinforcement learning. For rollout generation, TTS methods often comprise two primitives: independent sampling from a shared context, and sequential sampling conditioned on previous attempts. Recent work finds that independent sampling often outperforms sequential sampling, yet we observe that these two primitives have competing strengths. Independent sampling explores more diverse solutions, but cannot leverage prior failures. Sequential revision depends on prior failures, but becomes less diverse and is often trapped by failed reasoning. We systematically study four methods to combine the predictions of independent and sequential sampling strategies. We propose Failure Logit Extrapolation (FLEx), a simple, training-free, contrastive decoding algorithm that extrapolates the difference between token-level logits generated independently and sequentially. Across six math, coding, and instruction-following benchmarks, and eight models ranging from 4B to 235B parameters, FLEx improves solve@8 over independent sampling by 3.3pp and 11.5pp over sequential sampling on average. On the four mathematics benchmarks, it also increases answer diversity, measured by the fraction of unique answers, by 5.9pp; on problems that all three methods fail to solve, this diversity advantage grows to 7.3pp. Its gains consistently increase as more failed attempts are retained in its context and as more sampling budget is provided. Finally, FLEx directly benefits post-training pipelines. When used for rejection sampling, FLEx-collected trajectories result in higher downstream accuracy than independently sampled trajectories. Project page: this https URL 

---
# HintTrees: Counterfactual Credit Assignment for Self-Guided Agent Reinforcement Learning 

**Authors**: Zhihui Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21469)  

**Abstract**: Language agents trained with reinforcement learning can learn from failure by revisiting an unsuccessful trajectory and retrying from an intermediate state with guidance. Assigning credit to such guidance is difficult: success after an intervention conflates the effect of the hint with the agent's probability of recovering unaided, so rewarding guided success biases the policy toward states at which it already performs well. We cast self-guidance as a counterfactual credit assignment problem and propose HintTrees. After reviewing its own experience, the agent selects intervention states and generates hints, which together form a guidance tree; an execution tree then evaluates each hint against an unguided continuation from the same state. This construction yields two results. First, the unguided return enters the objective for state selection and serves as a baseline for hint generation. Second, a shared control removes its own contribution to the variance of comparisons among hints, and under a fixed retry budget the mean return of the retries is the minimum-variance control for both decisions among unbiased linear combinations. 

---
# LaboroAI at LLMs4OL 2026 Tasks Flagship and Reuse: Less is More for LLM-based Ontology Learning 

**Authors**: Xinyi Zhao, Jiachen Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21402)  

**Abstract**: This paper presents team LaboroAI's participation in the LLMs4OL 2026 Challenge, covering the Flagship task (end-to-end ontology learning from text) and the Reuse task (extending a given seed ontology). Both systems share one deliberately simple design: a single LLM call per document, grounded by few-shot exemplars retrieved from the training pool, followed by deterministic symbolic post-processing. We evaluated a range of more complex alternatives, including decomposing the task into specialist passes, LLM self-critique, and ensembling over model and prompt variants, and none outperformed the simple system on held-out data. Our best submissions achieved test exact graph similarity of 0.6440 on the Flagship task and 0.6989 on the Reuse task. We additionally perform a systematic ablation study across both tasks and analyze the remaining error modes. 

---
# Structured Category-wise Selective On-Policy Distillation 

**Authors**: Yuhan Liu, Lichao Ni, Shuaishuai Zu, Cen Yan, Pengfei Li, Guanghuan Fang, Jingyuan Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21381)  

**Abstract**: On-policy distillation (OPD) aligns teacher and student predictions on student-generated prefixes. Token-level objectives couple two decisions: how much probability to assign to a semantic category and how to distribute that probability among tokens within the category. We find that reducing within-category disagreement can worsen category alignment. We propose Structured Category-wise Selective On-Policy Distillation (SCS-OPD), which uses category alignment for the main update. For each auxiliary pack, we compare two trial updates from identical model parameters and optimizer states. We retain the within-category residual only when adding it lowers the post-update category loss relative to the category-only trial. Across three training seeds, SCS-OPD achieves higher mean accuracy than both Reverse-KL OPD and EOPD on all four mathematical reasoning benchmarks (AIME24, AIME25, AMC23, and MATH500). On Qwen3, gains range from 0.4 to 2.8 percentage points over Reverse-KL OPD and from 0.7 to 3.2 points over EOPD. Compared with including every residual, selective gating yields higher mean accuracy in 15 of 16 benchmark-grouping comparisons and all 20 benchmark-weight comparisons. The trials and auxiliary update add 15.5% to the time required for rollout and the main update. 

---
# Probing clinical decisions of large language models with adaptive triplet comparisons 

**Authors**: Fabian Kabus, Amal Abed, Daiana Stolz, Heinz Wiendl, Hannah Bast, Harald Binder  

**Link**: [PDF](https://arxiv.org/pdf/2612.21334)  

**Abstract**: Clinicians draw on similar cases when making decisions. To examine what makes cases similar to large language models, we ask which of two patient profiles more closely resembles a reference profile and fit a statistical model linking decisions to combinations of clinical variables. As decisions accumulate, the statistical model guides us toward comparisons that can clarify which combinations affect decisions. Using synthetic cases of multiple sclerosis and chronic obstructive pulmonary disease, this adaptive approach uncovered more complex decision behaviour than random selection. It also revealed differences across models and showed that associations with a disability score often persisted even when models were told to disregard it. The method provides a way to compare how models consider combinations of clinical variables and test whether instructions in the prompt affect the decision behaviour. 

---
# Looped Transformers Share One Feature Space and Repair Removed Features 

**Authors**: Anqi Li, Zhixuan Ge, Jiarong Qian, Wei Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21288)  

**Abstract**: Looped transformers run the same block of layers several times, and pretrained looped models now exist for text (Ouro) and proteins (recAMPLIFY). Sparse autoencoders (SAEs), which split activations into interpretable features, are usually trained separately for each layer and tested by removing a feature at one layer. In a looped model the same layers run at every iteration, which raises two questions: do the iterations need separate SAEs, and does a removed feature stay removed? Comparing Ouro-1.4B and recAMPLIFY-1m with comparable non-looped transformers, we find that the answer to both is no. First, all iterations share one feature space, so a single SAE covers them all, unlike the layers of a non-looped transformer. Second, the next iteration largely writes a removed feature back. Only 23% of what a concept removal takes away is still missing after it in Ouro and 14% in recAMPLIFY, against 83% and 98% in the non-looped models. This loop repair is done by the MLPs of the looped block, since most of a removal stays missing when their outputs are held at unperturbed values. Because of this repair, removing a feature at all four iterations hurts predictions 3.4 times (Ouro) and 4.2 times (recAMPLIFY) as much as the four single removals add up to. Practically, detectors built from a few features of the protein model anticipate 1,138 Swiss-Prot annotations added since 2020, and copying annotations from related proteins misses 80% of them. A looped model is thus best read with one SAE for all iterations and feature removals at every iteration. 

---
# Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer 

**Authors**: Quoc Dat Ngo, Hung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21282)  

**Abstract**: Sparse autoencoders (SAEs) decompose activations into sparse, interpretable features and have become a central tool for mechanistic interpretability. Transcoders extend this approach to computation by mapping MLP inputs to MLP outputs, making them attractive for circuit-level analysis. We ask whether a prominent SAE reliability fix, Matryoshka nested-prefix training, transfers to transcoders. In SAEs, Matryoshka training reduces feature absorption by encouraging broad features to appear in early dictionary prefixes. Training Gemma-2-2B MLP transcoders at width 16k under a matched recipe, we find that Matryoshka models form genuine prefix hierarchies but do not inherit this advantage. Flat BatchTopK reconstructs the MLP output better, learns cleaner first-letter features, and has slightly lower full absorption. Our bridge controls recover the expected Matryoshka advantage once the cross-space map is removed, which shows that the failure is specific to predicting MLP outputs from MLP inputs. We identify the mechanism as hierarchy misalignment. Prefix losses reward covariance with the reconstruction target, so early transcoder groups prioritize directions that predict the MLP output rather than broad source-space semantic parents. When we add a source-space term to the loss, full absorption falls by a factor of 5 to 17 in both Matryoshka and BatchTopK transcoders at the tested layers where source and target letter geometry diverge, but Matryoshka does not regain a consistent advantage. Our results show that hierarchical sparse-dictionary objectives do not preserve interpretability properties by default. For dictionaries that map between activation spaces, the key question is not whether a hierarchy forms, but what geometry that hierarchy is trained to organize. Code is available at this https URL. 

---
# PreMortem: Predicting the Payoff of Agentic Code Changes 

**Authors**: Shrey Pandit, Yang Li, Yiran Zhao, Jiayu Wang, Shafiq Joty  

**Link**: [PDF](https://arxiv.org/pdf/2612.21234)  

**Abstract**: Autonomous coding and research agents improve programs through iterative experimentation, yet most proposed changes fail to improve the target metric. We investigate whether LLM judges can predict the outcomes of these changes before costly execution. We introduce PREMORTEM, comprising 448 changes proposed, planned, implemented, and evaluated by state-of-the-art agents across 62 tasks in performance engineering, machine learning, and GPU kernel optimization. We evaluate twelve LLM judges under pointwise, pairwise, and listwise protocols, with access to improvement ideas, implementation plans, or code diffs. Given plans, eleven judges perform above chance in pointwise prediction (within-task AUROC: 0.602-0.728). The two strongest outperform the agent's in-loop reviewer (0.609), which sees only ideas, but neither surpasses it when given the same information. Pairwise prediction proves harder: distinguishing gains from regressions yields accuracies of 0.608-0.649 with plans and up to 0.753 with diffs. Including near-ties further reduces accuracy to 0.514-0.575 with plans and at most 0.671 with diffs. We also uncover a systematic bias toward later changes: all twelve judges favor changes building on earlier accepted improvements, even when the earlier changes are better. Providing measured task history mitigates this bias for the three judges tested. Increased reasoning effort, web search, and unweighted judge ensembles yield no statistically significant improvements. Finally, using recorded execution times, we find that ranking five candidate plans or diffs fails to reduce time per successful improvement, while pointwise filtering helps only when replacement ideas are sufficiently cheap to generate. Together, these findings reveal both the promise and limitations of LLM judges for improving the efficiency of autonomous experimentation 

---
# Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs 

**Authors**: Tomer Karmazin, Rebecca Ramnauth, Guy Laban  

**Link**: [PDF](https://arxiv.org/pdf/2612.21216)  

**Abstract**: A large language model (LLM) can comply with a behavioral instruction in form while substantially altering its substance. We identify covert behavioral attenuation, a phenomenon in which models systematically soften requested social behaviors without explicitly refusing, rendering this deviation invisible to refusal-based evaluations. We introduce RAGE, a framework grounded in social psychology for specifying, eliciting, and evaluating antagonistic behavior across six behavioral categories, three intensity levels, and six interactional tactics. Across 18 LLMs, four models from two providers exhibited covert attenuation of antagonistic behavior despite a 0% refusal rate, a pattern independently confirmed by human raters. Attenuation was selective, with models softening overt aggression while faithfully reproducing manipulative behaviors such as gaslighting and condescension. Across 40,320 conversational responses, 10 of 12 models reverted toward cooperative behavior once persona instructions were withdrawn. While activation steering failed to sustain antagonism across turns, fine-tuning on conversations from models that maintained their personas established persistence across four model families, at the cost of increased over-refusal on benign requests in both models tested for this effect. Our findings establish behavioral fidelity and conversational persistence as distinct, measurable dimensions of LLM controllability that conventional refusal metrics overlook. 

---
# JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures 

**Authors**: Bao Duong, Kyle Luong, Zhepei Wei, Yu Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.21055)  

**Abstract**: Preference optimization has become central to aligning language and multimodal models, but its objectives assume the system scores candidate responses by token-level likelihood. Joint-Embedding Predictive Architecture for Vision-Language (VL-JEPA) instead ranks candidates by the cosine similarity of a predicted embedding to each response, so likelihood-based methods such as DPO do not apply to this ranker directly. Its contrastive pretraining and supervised finetuning give this ranker semantic relevance and question-answering but not preference, so a plausible yet incorrect or unaligned response can rank as highly as a correct one. We introduce Joint-Embedding Preference Optimization (JEPO), a preference optimization method for this latent-ranking setting. It scores each candidate response by the cosine similarity between the predicted embedding and the frozen Y-Encoder's embedding of the response, and applies a margin-based preference loss that trains the predictor to pull the predicted embedding closer to the chosen response than to the rejected one. Relative to the supervised finetuned reference, JEPO improves preference ordering from 58.5 to 66.6 on average across three alignment scenarios spanning hallucination, helpfulness, and safety, while preserving downstream visual-task performance (grounding, VQA). Our analyses show that JEPO is robust to the loss-shape design choice (logistic vs. hinge), and that grounding is preserved not by the choice of loss but by freezing the Y-Encoder, which stops candidate drift, together with an InfoNCE anchor, which stops predictor collapse. Failure modes documented for token-space preference optimization reappear here, which suggests they are not specific to token likelihood. 

---
# Automating Combinatorial Optimization Knowledge Transfer with LLMs 

**Authors**: Ni Zhang, Yining Ma, Han Zheng, Cathy Wu, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21047)  

**Abstract**: Developing combinatorial optimization algorithms is time-consuming and labor-intensive. While recent LLM-based methods enable automated algorithm design, they often overlook the transferable knowledge encoded in mature solvers. In this paper, we study Automated Knowledge Transfer (AutoKT), which asks: to what extent can LLMs automate knowledge transfer from a source solver to a target problem? To this end, we formalize the algorithmic knowledge space and transfer process, defining a comprehensive evaluation protocol across three tiers: same-domain, cross-domain, and new-domain transfer. We then develop a three-stage agentic framework: a local migration stage that incrementally constructs a scaffold from localized source knowledge, a global migration stage that coordinates the transferred knowledge, and a validation stage to ensure correctness. Extensive experiments demonstrate AutoKT's effectiveness across all three tiers, outperforming both strong domain heuristics and general-purpose coding agents. We further provide in-depth analyses revealing key insights into AutoKT's behavioral patterns and knowledge transferability, offering useful takeaways for the community. 

---
# Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs 

**Authors**: Ziyang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21007)  

**Abstract**: In SwiGLU and GeGLU layers, smooth gate functions dip below zero on the negative half-line, so nominally closed gates emit small non-zero outputs. Across seven open-weight models from 2B to 35B parameters, we find that deep closed-gate activations carry essentially one bit: each neuron acts as a binary switch multiplying a fixed amplitude. Pure constant replacement recovers only 30.7%--71.8% of full-vocabulary KL divergence, whereas keeping just the 1-bit firing mask times a fixed per-neuron height recovers 76.0%--88.5% while discarding all amplitude variation, improves generation fidelity across four reasoning models, and raises non-math MMLU-Pro accuracy by +4.50 percentage points while cutting length drift by 69.2%. Tracing causal paths shows that very little of this signal reaches the final logits directly; its main role is to hold downstream MLP layers at their learned operating points to steer next-token preferences. This structure explains why magnitude-based activation pruning such as CATS degrades long chains of thought: most pruned units are closed gates, and zeroing them strips away a background bias accounting for nearly all compensable pruning error. By algebraically folding each pruned neuron's conditional mean into the layer bias, our method CATS+MaskedFold matches unmodified dense reasoning accuracy at zero extra matrix-multiplication cost, cuts response length by 4.0% over static FLAP and 18.3% over uncompensated pruning, and delivers 1.23x--1.45x real MLP-layer decode speedup over dense cuBLAS on 7B--31B models and 1.48x at 70B scale. Finally, in a 256-expert Mixture-of-Experts model, the always-active shared expert obeys the same static bias law, while routed experts resist static replacement because router probabilities continually remix their biases. 

---
# Cited, but Not Heard: Counterfactual Self-Explanations for Interpretable Spoken Language Assessment 

**Authors**: Hong-Yun Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.20992)  

**Abstract**: Rationale-generating scorers promise spoken language assessment (SLA) that explains itself, and their rationales are judged by agreement with a teacher or with the evidence they cite. We show that correct citation can coexist with explanations that miss what the score responds to. Rebuilding a rationale-distillation pipeline on an omni-modal 7B scorer for a high-stakes picture-description test, with evidence in the input so that citations can be checked, we find that the rationales cite their evidence with 97-99% accuracy, yet executed interventions reveal a split: swapping the feature table rewrites the Delivery rationale but not the score, whereas removing pauses from the audio raises the score but leaves the rationale untouched. Motivated by this citation-intervention gap, we target behavioral fidelity and propose intervention-supervised counterfactual self-explanation (ISCE), which trains the scorer to state how its own score would react to rubric-referenced, placebo-controlled audio edits, using labels measured on the scorer itself while preserving its scores. On three unseen test forms, the statements predict the scorer's own reaction (AUROC 0.68-0.77 for pause removal, 0.76-0.84 for truncation), update after editing, generalize to an untrained truncation dose, preserve scoring, and, on Form D, exceed a classifier trained on the evidence features; on the Speak & Improve corpus the gap reproduces under the length edit, the length and intonation statements stay verified under edit combinations never seen in training, and the length statement is also verified on a second backbone. Free-form rationales from the same scorer, read on the same scale, are near chance. To our knowledge, this is the first SLA model trained to state, and verified on, its own reaction to executed audio interventions. 

---
# TravelPlanner: Intelligent Multimodal Route Optimization and LLM-Driven Personalized Itinerary Generation 

**Authors**: Sundaram, Sambhav Mishra, Aggimalla Abhishek, Nenavath Likhith Naik, Snehalatha S H, Animesh Chaturvedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.20941)  

**Abstract**: Travel planning requires coordinating multiple heterogeneous services, often leading to fragmented user experiences. We present TravelPlanner, a cloud-based full-stack system that integrates large language models (LLMs) with real-time data services to generate personalized, end-to-end travel itineraries. The system combines (i) Gemini-based itinerary generation, (ii) a schedule-aware multimodal route optimization module using A* search, and (iii) cloud-native data services for scalable personalization via user historical data. Unlike traditional recommenders, TravelPlanner produces coherent day-by-day plans directly from natural language inputs while respecting constraints such as budget, duration, and transport availability. The comparative route analysis demonstrates fastest, cheapest, and balanced routes with respect to travel time and overall cost. 

---
# Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization 

**Authors**: Wenhao Dong, Jiexiang Wang, Lirong Gao, Jinglei Chen, Sheng Guo, Xiao-Ping Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20757)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as an effective paradigm for eliciting reasoning capabilities in large language models (LLMs), yet its application to classification tasks with limited label spaces remains challenging. Existing RLVR methods either rely on binary correctness rewards, which provide insufficient discrimination among trajectories, or leverage likelihood-based rewards that optimize absolute confidence while ignoring the competition among candidate labels. To address this issue, we propose MARPO, a Margin-Aware Relative Policy Optimization framework that aligns reward optimization with the inherent decision process of classification tasks by explicitly modeling the relative advantage between the gold label and its top incorrect label. Specifically, MARPO introduces a margin-aware reward based on length-normalized token-level likelihood differences and further employs a margin-aware curriculum learning strategy that dynamically prioritizes challenging samples near the decision boundary for optimization. Extensive experiments across diverse classification benchmarks demonstrate that MARPO consistently outperforms existing RLVR approaches, achieving substantial improvements over standard GRPO and strong baselines, and validating the effectiveness of decision-aligned reward design for improving LLM reasoning on classification tasks. 

---
# Policy-Gated Verifiable Inference for GraphRAG 

**Authors**: AmirAli Hosseini Abrishami, Sadegh Dorri Nogoorani  

**Link**: [PDF](https://arxiv.org/pdf/2612.20492)  

**Abstract**: Deploying retrieval-augmented generation (RAG) in high-risk, audit-critical environments requires verifiable evidence provenance and immutable state. Standard textual citations provide surface-level attribution but fail to cryptographically bind responses to query-time retrieval state or guarantee temporal integrity. We present a GraphRAG architecture that pairs each served response with a digitally signed Verifiable Inference Receipt. Canonically serialized receipts capture retrieval state (queries, chunk digests, traversed subgraphs) and governance outputs: claim-entity bindings and the ternary decision (allow, qualify, abstain) of Candor, a versioned policy engine whose active version is bound into the receipt. Receipts are committed to an append-only Merkle log, enabling third-party auditors with only the public key to verify log inclusion and message integrity. We evaluated the architecture over 4,080 layer-wise ablation runs per model across six regulatory corpora and two hosted LLMs. The evaluations show that receipt generation incurs minimal performance variance of at most 0.007 relative to baseline graph and policy operations, yet adds verifiability to all responses. A three-judge rescoring and a measured comparison with a signed-citation baseline support these findings. 

---
# What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO 

**Authors**: Pratyush Kumar, Nisha Kumari  

**Link**: [PDF](https://arxiv.org/pdf/2612.20318)  

**Abstract**: AI visibility tools report how often ChatGPT, Claude or Gemini names a brand when buyers ask about its category, usually as a score that moves from week to week. Our earlier study, GEO at Scale (arXiv:2606.20065), measured 102,025 such answers from five AI engines and found global brands named in 73% of unbranded answers and niche brands in 11%. Here we ask how much of a visibility score is real. We tested Ranqo's own tracker on Claude in an experiment whose analysis was fixed before any answer came in: 2,016 answers to 96 buyer questions in 12 categories, each checked for its category's 30 brands (60,480 brand checks in all), under seven tracker setups over three days. About half of the variation in whether an answer names a brand comes from the brand itself (51.4%). Another 29.6% comes from how the brand fits the particular questions on the list, and the day of the run adds only 3.0%. With 20 questions, a brand named in 20 to 40% of answers has to move about 18.1 points before the change is real, and about 30.6 points if the question list changed, so two tools with different lists can disagree by that much about a brand that has not changed. Adding questions buys more precision than repeating them. We found no evidence that web search helps little-known brands more than famous ones ($p = 0.137$). The tracker's own settings matter: moving from Claude Sonnet 5 to Sonnet 5.5 reordered brands more than a rerun did (Kendall's $\tau_b$ 0.78 against 0.90, $p = 0.007$), and an instruction asking for community and review sources made Claude search for Reddit in 91.0% of answers, though its search never returned a Reddit page. The paper gives the method behind each number, so any tracker can apply it. 

---
# Learning Libraries of Scheduling Heuristics with Verifiable Rewards 

**Authors**: Saif Punjwani, Zhiting Zhu, Wael Boukhobza, Jiang Yan Xu, Cong Ding, Micah Goldblum, Klaus Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.20271)  

**Abstract**: NP-hard problems are expensive to solve exactly at scale, so practitioners resort to heuristics, hand-written rules that execute quickly and give acceptable approximate answers. Workload scheduling is one such case. If a system receives more requests than it can serve, the rule chooses the next request, and experts rewrite the rule when the workload or goals change. Since a priority rule is a concise expression, and a simulator can score it precisely on recorded traces, those scores can serve as verifiable rewards to teach a language model to write such rules. But no rule will work well across all traffic patterns and service targets, so our goal is a library of complementary heuristics. We introduce RuleForge, a framework for building this library. On each round, we ask a writer model to write rules given scheduling goals the current library misses, test the candidates in a simulator, and retain those that most improve the library. We train the writer with a Shapley-value reward we call library credit, which rates each candidate by what it contributes over the current library across all training goals (giving duplicates zero credit and dividing joint gains among samples). A separate selector model learns which rule to use in each window of a workload, and we repeat the process several times to build a small library. For the same simulator budget or GPU time, RuleForge beats thirteen LLM-driven baselines on overloaded LLM inference scheduling and all eleven LLM-driven baselines tested on four classical NP-hard problems (job-shop and flow-shop scheduling, bin packing, and the traveling salesman problem). We attribute most of RuleForge's gain over CALM's reward to library credit. Using two public GPU cluster traces, RuleForge rules beat replays of documented policies of eight production schedulers in meeting more goals, while deciding within microseconds. 

---
# HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler? 

**Authors**: Krishna Rani, Jennifer D'Souza  

**Link**: [PDF](https://arxiv.org/pdf/2612.20086)  

**Abstract**: We introduce HighSchoolBench, a multimodal benchmark of 9,856 authentic multiple-choice and open-ended questions from 24 Grades 9--12 assessments and competitions across 11 subjects. It preserves required passages, equations, diagrams, charts, maps, and tables; 30.0\% are open-ended and 26.7\% require images. A reusable pipeline combines optical character recognition, source-specific preprocessing, large language model-based information extraction, and human validation. We evaluate 22 instruction-tuned and reasoning language and vision-language models in zero- and few-shot settings. Reasoning models lead on multiple-choice questions, but open-ended, image-based, and worked-solution tasks remain difficult, with inconsistent few-shot gains. 

---
# Enhancing RT-DETR Efficiency with Mixture of Experts Approach and Matrix Decomposition 

**Authors**: Thanh-Thien Nguyen, Quoc-Cuong Nguyen, Duc-Lung Vu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20065)  

**Abstract**: In real-time object detection, convolutional neural networks (CNNs) have traditionally dominated the field. Recently, however, RT-DETR - a transformer-based object detection model - has emerged as a competitor to the CNN-based YOLO series by tackling limitations introduced by non-maximum suppression (NMS) in YOLO. Despite its strong potential, RT-DETR requires extensive runtime optimizations, such as conversion to a TensorRT environment, to achieve competitive processing speeds. Additionally, RT-DETR's scaling approach focuses solely on adjustments within the decoder stage. In this paper, we propose a novel enhancement by integrating Mixture of Experts (MoE) and matrix decomposition techniques into RT-DETR's encoder stage. This enhanced encoder significantly reduces computational complexity while preserving accuracy. Our model achieves a 50% reduction in FLOPs of encoder for a 640x640 input size, with only a minimal 0.4% drop in average precision (AP) on the COCO dataset, compared to the original RT-DETR. The official implementation code of our method is available at this https URL 

---
# Agentic Continual Pre-training for Data Science Agents 

**Authors**: Bingnan Xiao, Shupeng Kang, Mingjun Ma, Keke Han, Jun Xu, Huan Rao, Dong Peng, Liang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20062)  

**Abstract**: Large language models (LLMs) are increasingly used as data-science agents that perform tasks by analyzing complex datasets. Data-science agents connect analysis procedures to the meaning and structure of the data and revise their analyses in response to execution feedback, and are typically developed through supervised fine-tuning (SFT) and reinforcement learning (RL). In this paper, we introduce Agentic Continual Pre-training (Agentic CPT) to train models on data analysis tasks before post-training. We first generate capability cards from analysis code and its input data, and run selected questions from the cards on the same data to collect tool-interaction trajectories. We apply Agentic CPT to Qwen3.5-4B and Qwen3.5-9B. Evaluation on DABStep and CoDA-Bench shows effective improvements over the corresponding models trained without CPT, indicating that data-science agents significantly benefit from learning analysis knowledge and tool interaction through Agentic CPT. 

---
# Attention to Sign: Multilingual Transfer Learning for Low-Resource Khmer Sign Language Recognition 

**Authors**: Sovandy Phal, Vat Vann, Hangcheav Chhi, Meakputsoktheara Mony, Panhaprasith Chim, Hengsreng Toek, Rottana Ly  

**Link**: [PDF](https://arxiv.org/pdf/2612.20018)  

**Abstract**: Khmer Sign Language (KSL) is used daily by Cambodia's Deaf community, yet remains almost entirely unsupported by automatic recognition. Prior work from our institution found that MediaPipe keypoints generalize better than raw RGB frames under limited data. Building on this, we present a KSL isolated sign recognition system coupling an anatomically structured, visibility-aware Graph Convolutional Network (GCN) with a temporal Transformer encoder and a CLS token. Unlike a generic skeleton GCN, our spatial encoder excludes absent landmarks from message passing rather than zero-filling them, and masks a frame only when it carries no usable signal, so one-handed signs are never discarded. To address KSL's data scarcity, we adopt a two-stage cross-lingual strategy: a shared encoder is pretrained with per-language heads on six high-resource sign languages, then fine-tuned end-to-end, not frozen, on KSL with a new Khmer head, informed by evidence that unfrozen co-training transfers better than pretrain-and-freeze. On the 194-class KSL target dataset (combining a 100-class NISE corpus and a 94-class self-collected corpus), the full model attains a best validation accuracy of 93.58% (3.39M parameters) on a random per-class 80/20 split in the fully-supervised, cross-lingually co-trained setting, exceeding all recurrent baselines. As signers are shared between training and validation, this result is preliminary and does not measure generalization to unseen signers. By combining structural inductive bias with cross-lingual pretraining, this work aims to make practical, data-efficient sign recognition available for a still critically under-resourced language. 

---
# From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials 

**Authors**: Dongjie Wang, Ye Zhang, Mao Tian, Yanyong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20010)  

**Abstract**: Every child deserves an education that enables them to learn, participate, and thrive; for students with disabilities in particular, personalization is not an optional preference but a fundamental necessity. While an Individualized Education Program (IEP) records each student's needs, manually preparing compliant materials for every lesson exceeds teachers' available time and effort. Although Large Language Models (LLMs) could reduce this workload, simple prompt-based interactions often fail to meet documented compliance requirements. Furthermore, repeated prompting introduces a regression risk, in which subsequent revisions create new violations that were absent from the preceding draft.
To address these challenges, we propose a constraint-grounded framework comprising a profile-to-constraint compiler, a rubric-grounded revision loop, and a deterministic verifier. The compiler translates student profiles into machine-checkable constraints to guide initial generation; the revision loop restates these constraints to prevent compliance drift; and the verifier checks outputs and provides rule-level evidence for teacher review. We evaluate the framework across multiple conditions, models, and languages, generating 4,318 artifacts.
Our evaluation shows that profile conditioning substantially improves compliance across all model tiers, increasing rule-verified compliance from as low as 0.56 without profile conditioning to as high as 0.99 with profile-grounded constraints. Explicitly restating constraints during revision further prevents compliance drift, while rubric grounding steers qualitative improvements toward appropriate language use and student-interest integration. Finally, we find that symbolic feedback is highly effective for verification but provides minimal direct improvement in generation quality. Our code and data are available in the supplementary materials. 

---
# CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient Large Language Models on Consumer Laptops 

**Authors**: Sghir Abderrahman, Anouar Imel, Fuad Al-Yarimi, Muhammad Uzair, Muhammad Adil, Ali Khan, Izhar Ahmed Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19911)  

**Abstract**: Consumer laptops can now keep a small and a large language model resident on one GPU, but answering every request with the large model costs 4.6 times more energy. Routers that pick the model from the prompt barely help: across five benchmarks they gain less than 0.6 points over random routing, because for two models of the same family the prompt says little about which model is needed. We present CG-DIS, a confidence-gated dynamic inference system that lets the small model answer first and escalates only when its probability for its own answer falls below a calibrated gate, with no router model and no extra memory. We prove that at a fixed escalation budget only the ranking of the gate signal matters, give a two-measurement energy model that predicts the measured saving to within one point, and replace brittle temperature thresholds with a battery- and thermal-aware controller with hysteresis. In a prospective test on an RTX 5060 laptop with Qwen2.5-1.5B and -7B, on 4,000 questions unseen during calibration and with GPU energy measured through NVML, CG-DIS keeps 60.3% of requests on the small model, cuts energy by 40.8% and answers 45% faster for 2.9 points of accuracy. It is 2.4-3.6 points more accurate than prompt routers, including RouteLLM-BERT ($p<10^{-6}$), and spends 43 J per additional correct answer against 61-79 J. 

---
# Rescaling Removes Most of the Rounded-Loss Advantage of Training Under NVFP4 

**Authors**: Harvey Dam, Vinu Joseph, Ganesh Gopalakrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19886)  

**Abstract**: A language model to be served in a block-scaled format, in which a block of numbers shares one scale, can be trained in a wider format that scales each number by its own exponent and rounded afterwards, or trained with the rounding in its forward pass; the second route is expected to give the lower loss after rounding, the served loss, because the model learns a function that tolerates the rounding. We show that for NVIDIA's NVFP4 most of the format-trained model's advantage lies in how the model is stored, not in the predictions it makes. Before rounding, a transformer makes the same predictions when the scale of a hidden coordinate moves between the layer that writes it and the layer that reads it. One such rescaling, set by a SmoothQuant-style balancing rule for both models of a matched pair, lowers the served loss of the model rounded afterwards, whose scales are unbalanced for the block format, and raises that of the format-trained model, whose weights, trained under the rounding, sit where rounding them costs unusually little loss. Afterwards the format-trained model serves the higher loss in 8 of 9 pairs: it still tolerates rounding better, but that tolerance costs more loss before rounding than it saves after; in the ninth, one of the two trained longest, the rescaling removes 90% of its lead. Comparisons of the two routes therefore also measure each model's scale balance and weight placement, and should rescale both models before attributing a difference to the function. 

---
# ChemVerse: Benchmarking Scientific Discovery within Random Worlds 

**Authors**: Zhiyuan Chen, Fan Wang, Chuan Lin, Jing Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19752)  

**Abstract**: Benchmarking scientific discovery is unusually difficult: discovery concerns knowledge beyond the current frontier, whereas objectively scored benchmarks require known ground truth. Replaying historical breakthroughs does not resolve this tension because the discoveries and their consequences may already be encoded in an agent's foundation model; an agent cannot reliably be placed back into a pre-discovery state. We introduce Chemverse, a benchmark of scientific discovery in procedurally generated, unfamiliar chemical worlds. Each world instantiates a hidden reaction network, compound properties, and experimental parameters under shared simulation rules. Inspired by drug discovery and synthesis, agents must experiment to identify and produce compounds meeting medicinal-value, toxicity, and yield constraints. Doing so requires taking calculated experimental risks and retaining evidence over a long investigation. The simulator retains ground truth for automatic scoring, while an agent can learn world-specific facts only through its observations. Beyond the evaluated set of worlds, the generator can produce fresh instances from new seeds, allowing future evaluations to reduce exposure to fixed answers and test generalization across worlds. Across nine models with varying evaluation coverage over three difficulty presets, repeated runs reveal differences in the number of worlds solved, consistency of success across runs, and feasibility judgment. Chemverse thus tests experimental reasoning in unfamiliar systems while remaining a simulation rather than a measure of real-world drug-development ability. 

---
# Matched Activations, Matched Scores, Different Clamp Effects 

**Authors**: Alireza Bagheri  

**Link**: [PDF](https://arxiv.org/pdf/2612.19679)  

**Abstract**: Matching a neuron's activation and an output score need not preserve the effect of intervening on that neuron. A neural clamp replaces a neuron's activation with a prescribed value. In frozen language models, we optimize continuous prompt embeddings to match the edited prompt's unclamped neuron activation and answer-versus-foil score to those of the target-clamped original prompt. We evaluate both prompts under shared clamps at the original prompt's native activation and the target activation. These evaluations reveal that baseline score offsets can cancel changes in clamp effect. Among held-out joint matches from activation-and-score optimization, target-clamped scores agreed within tolerance despite clamp-effect discrepancies exceeding 20% of the reference effect magnitude in 18 of 29 Qwen3-4B and 44 of 59 SmolLM3-3B conditions. We introduce causal fidelity-aware steering (CFAS), a predictor-corrector approach combining activation-matching updates with corrections to baseline score and clamp-effect discrepancies. Under a shared model-call ceiling, its offset-and-interaction variant increased the fraction of qualified conditions satisfying activation matching, unclamped-score matching, and controlled fidelity over tuned weighted-loss optimization by approximately 35 percentage points in Qwen3-4B and 17 in SmolLM3-3B. Evidence for the SmolLM3 gain weakened under sentiment-topic clustering. In both models, this variant achieved the lowest median centered root mean square response error among the evaluated methods at additional clamp values excluded from optimization. Yet close scalar response agreement could coexist with substantial next-token distribution discrepancies. 

---
# Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian? 

**Authors**: Yohanes Andre Setiawan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19664)  

**Abstract**: Dedicated retrieval models are often built for morphologically rich, lower-resource languages, on the assumption that off-the-shelf multilingual models serve them poorly. Indonesian is a good test of that assumption. It builds words with many prefixes and suffixes, but it is written in Latin script and is well represented in pretraining, so it is morphologically rich without being low-resource. We evaluate fourteen off-the-shelf retrieval setups, from BM25 to commercial embedding APIs, on the Wikipedia-based MIRACL-id and mr-TyDi-id collections. We compare queries with high and low morphological mismatch, meaning the query and its relevant passages use different forms of the same root. No neural setup scores significantly lower on high-mismatch queries than on low-mismatch ones. BM25 without its Indonesian stemmer, which we use as a positive control, does score lower on MIRACL-id, by about 10 nDCG@10 points, and on both benchmarks the stemmer helps much more on high-mismatch queries. The test can therefore detect a penalty of that size, and no neural setup shows one. Most mismatch in these benchmarks is mild, so our result does not cover strong mismatch. 

---
# MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale 

**Authors**: Fritz Lekschas, Emily Reif  

**Link**: [PDF](https://arxiv.org/pdf/2612.19621)  

**Abstract**: AI agents that operate web apps can increase accessibility and productivity, but users should be able to take over at any point. Such human-AI parity is hard to achieve when agents act through a different path than the user, such as a backend MCP server. We argue that designing a web app around declarative reactive state makes parity straightforward: every state only needs to be reachable by the user through the GUI and by the agent through tools generated from the state's schema. For large schemas, the tools are the hard part: strict tool calling rejects them, and it remains unclear which alternative works best. We present MCP-Web, a set of open-source libraries that expose a web app's state, actions, and UI as Model Context Protocol (MCP) tools even when the state is large. To find a scalable design, we compared JSON and code interfaces, with one tool for the whole schema or many small tools, on three visualization grammars with schemas of 42k to 385k tokens, using six model settings over 4,320 generations. With full documentation, one JSON or code tool reached similar quality, but many small tools averaged 9-19x more tokens than one program calling them. Hence, MCP-Web defaults to JSON tools and offers a code tool with a schema index for large schemas. 

---
# A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning 

**Authors**: Arpita Kundu, Joyita Chakraborty, Ashutosh Kumar, Sudhir Kakumanu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19580)  

**Abstract**: Organisations increasingly specialise small language models (SLMs) for domain tasks, but before any training they must decide whether to fine-tune at all, which adaptation method to use, which base model to adapt and which hyperparameters to train with. Existing work answers these questions separately, often needs to train or evaluate every candidate, and checks GPU memory only after the choices are made, so infeasible recommendations surface as out-of-memory failures. We formulate SLM specialisation as one constrained decision and solve it with a knowledge-based procedure in four stages that follow the order of the decisions. A need analysis derives a task profile from the task description and the data and decides whether fine-tuning is warranted; ordered rules over the label signal, data volume, number of tasks and infrastructure choose the method; a recommender over an automatically built model catalogue removes infeasible bases with hard constraints and a method-conditioned memory check, and ranks the rest with an interpretable fitness score; and a memory-aware procedure checks a rule-based configuration against a per-term memory model and repairs it in order of increasing effect on learning, backtracking when nothing fits. The procedure trains no candidate and runs on a CPU in seconds. On an enterprise question-answering task with a 38-model catalogue and a 10~GB GPU, our base-model ranking reaches a Spearman correlation of 0.929 and an NDCG@7 of 0.976 with an oracle obtained by fine-tuning, ahead of a public leaderboard index, model size and pre-fine-tuning loss, and its first choice is within 0.5\% of the best model. 

---
# From Scenes to Semantics: PersianClevr for Bilingual 3D Visual Reasoning 

**Authors**: Kianoosh Vadaei, Melika Shirian, Arshia Hemmat, Mohammad Hassan Heydari, Ali Mamanpoosh, Afsaneh Fatemi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19511)  

**Abstract**: Vision--language models (VLMs) have made rapid progress on 2D visual reasoning, yet robust three-dimensional (3D) understanding and multilingual generalisation (particularly in Persian) remain underexplored. To address this gap, we introduce PersianClevr, a bilingual (English--Persian) benchmark targeting 3D scene understanding across five reasoning skills: attribute identification, counting, comparison, spatial relationships, and logical operations. PersianClevr is constructed by unifying CLEVR, Super-CLEVR, and ClevrTex; we synthesize missing question--answer pairs for ClevrTex with an instruction-tuned vision LLM and categorise items using an automated pipeline, then translate and balance the full set to yield parallel English--Persian splits. We outline evaluation protocols that test instructed VLMs in zero-shot and in-context learning settings, and include standard text metrics (BLEU, METEOR, ROUGE) for assessing translation quality alongside task accuracy. Together, these components provide a controlled, multilingual testbed for diagnosing compositional and spatial reasoning in 3D. We present baseline experiments and analyses to chart current strengths and failure modes, explicitly positioning PersianClevr as an evaluation resource for 3D-aware, multilingual VLMs rather than a new modeling technique.
Dataset: this https URL 

---
# Understanding Complementarity Among Process Reward Models 

**Authors**: Xungang Gu, Ming Liu, Gang Li, Hua Wang, He Zhang, Ruohua Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19505)  

**Abstract**: Process reward models (PRMs) score intermediate steps of LLM reasoning, yet different designs are usually studied separately, leaving their relationships and potential gains from fusion unclear. We present a unified study of PRM complementarity and fusion: we organize the design space along four dimensions, instantiate nine representative PRMs on one frozen policy, and evaluate them on shared candidate pools for medical multiple-choice reasoning. The PRMs reach similar selection accuracy but behave differently in how they rank candidates, where they place their signal, and which aggregator they favor; they are complementary, erring on substantially different questions and each recovering many of the others' failures. To guide the design of complementary PRMs, we relate this error overlap to differences in supervision and scoring objectives, and find that it follows how the PRMs are constructed. We systematically compare learned and training-free fusion at the step and trajectory levels across different PRM combinations. On MedQA, learned step-level fusion of the Correctness and Progress PRMs performs best, reaching 0.730 accuracy, 2.3 points above the stronger member. With the MedQA PRMs frozen, adapting only the fuser reaches 0.670 on PubMedQA, versus 0.590 for the stronger member and 0.601 without adaptation; on MATH-500, fusing two public math PRMs reaches 0.817 versus 0.804 for the stronger one. Code: this https URL 

---
# A Workforce Agent for Labor Market Question and Answering 

**Authors**: Raghav Gupta, Mohan Reddy, Yuri Yerastov  

**Link**: [PDF](https://arxiv.org/pdf/2612.19497)  

**Abstract**: The global labor market is in constant flux, driven by technological advancement, demographic change, and evolving skill dynamics. These shifts intensify the complexity of workforce analysis, as organizations seek to answer nuanced, multi-step questions concerning hiring bottlenecks, competitive signals, emerging skill needs, and organizational redesign. Yet today's analytics remain dominated by fixed dashboards and coarse supply-demand views; they rarely handle open-ended queries or produce decision-ready answers with reproducible provenance. We introduce Ishara, a novel agentic system for workforce and labor-market question answering. Ishara connects to a large-scale, governed data lake of job postings, resumes, and company metadata, augmented by specialized workforce tools. It interprets natural-language questions, decomposes them into executable analytical plans, invokes labor market tools, generates Text2SQL, and applies structural guardrails through a SQL-to-AST pipeline to ensure consistency across standardized organizational taxonomies and the safe querying of databases. The results are synthesized into dynamic, interactive visualizations and narrative reports grounded in traceable empirical data. We detail the system architecture and key engineering decisions underpinning its design, positioning Ishara to catalyze the next generation of autonomous, data-driven workforce intelligence systems. 

---
# One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines 

**Authors**: Zhenhao Zhang, Hancen Fan, Xinyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19439)  

**Abstract**: Reinforcement learning with verifiable rewards raises a model's pass@1; whether it also raises pass@k at large k, and so expands what the model can solve, is disputed. We test this question where the alternatives can be made exact. On Countdown, with one model (Qwen3-0.6B), one split, one GRPO recipe and two output formats, we compute exact target-blind chance curves, pair every trained model against the identically decoded base with simultaneous bands over k at n = 2048 samples per problem, and treat training seeds as replicates. Two verdicts result. With answer-only outputs, GRPO collapses onto one answer per problem: pass@1 rises from 0.025 to 0.117 and the base is certified ahead from k = 18 on, in every seed and checkpoint. With a reasoning prompt, the same recipe lifts the whole curve (pass@1 from 0.166 to 0.422; pass@1024 from 0.743 to 0.862), certified ahead at every k up to 1024 against the base at either decoding temperature. In both formats, what changes is how a sample is spent: the reasoning policy tries more candidates and answers only after a verified hit; the answer-only policy keeps one better-informed guess. A sampler that never reads the target overtakes both models from k = 512 at the default decoding, so a large-k gain counts as capability only against such a curve. Each verdict is bounded by the base's decoding, the token budget and training time. 

---
# Open for All, Fit for One: LLM-Embeddings of Procurement Eligibility Requirements as Ex-Ante Corruption Risk Signal 

**Authors**: Andrea Longobucco, Federico Ravenda, Felix Alshut, Mihaly Fazekas, Javier Garcia-Bernardo, Daniele Montagnani, Andrea Raballo, Antonietta Mira, Joras Ferwerda  

**Link**: [PDF](https://arxiv.org/pdf/2612.19432)  

**Abstract**: Corruption in public procurement is mostly detected ex-post after a contract has been awarded. Yet the manipulation often takes place earlier, when eligibility requirements are tailored to the bribing firm. This may lead to single bidding, a widely used red flag for corruption risk. We test whether such manipulation can be detected ex-ante before firms apply. We use data on 4,718 Estonian open procurement procedures and combine structured metadata with textual data specifying the eligibility requirements. We encode the requirement texts with Qwen3-Embedding-8B, a state-of-the-art multilingual embedding model, and assess structured, text-only and combined feature sets across five classifiers, trained on earlier years and evaluated on later ones (2020-2022). We find that text embeddings increase the ROC-AUC significantly by up to 0.25 when comparing tenders in the same sector, where structured data alone cannot discriminate. This demonstrates that tender documents contain early-warning signals that can help prioritize monitoring and audits. 

---
# When Do Explicit Verifier Verdicts Help LLM Agents? Evidence Quality and Repair in Self-Correction 

**Authors**: Ruide Yin, Nanyi Zhao, Chen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19424)  

**Abstract**: LLM agents in generate-check-revise loops accept or revise their outputs based on reports from imperfect automated verifiers, yet how those reports are shown to the agent is usually an ad hoc choice. We show that this choice changes an agent's accept/rewrite decisions and the final outcome of the loop when the evidence is identical. Holding first attempts and verifier scores fixed, we vary only the presentation (no verifier output, raw scores and thresholds, or explicit verdicts, margins and cross-verifier agreement), cross it with a hidden degradation of the scores, and run the full revision loop in text detoxification and mathematical problem solving. In mathematics, explicit fields lowered false accepts by 10.7 points on intact scores and by 1.3 points once every score had been replaced; stating each verdict accounted for most of the gain without raising false rejects, and lowered terminal failure by 3.7 points. In detoxification, where the agent already used raw scores as well as the best fixed rule, showing verifier output lowered terminal failure from 0.70 to 0.47 and explicit fields changed single decisions by at most 3 points. The design separates presentation from evidence quality and single decisions from final outputs, and applies to other agents and verifiers. 

---
# PaperPush: A Toolkit and AI Companion for Scientific Publishing 

**Authors**: Joseph Rich, Lior Pachter  

**Link**: [PDF](https://arxiv.org/pdf/2612.19299)  

**Abstract**: Publishing a scientific manuscript involves a series of often tedious tasks, including selecting a venue, updating a manuscript to fit a venue's guidelines, filling out submission portals, responding to reviewers, and potentially repeating this process multiple times. To address this challenge, we present PaperPush, a toolkit that provides an AI agent plugin with manuscript preparation skills, a Model Context Protocol (MCP) server, a website, and a command-line interface to assist with these tasks. PaperPush organizes all metadata required by a venue into a standardized .sub file that can be saved and shared with co-authors. Some of the core functions include autofill, which fills the .sub file from the manuscript files; and validate, which performs 186 total venue-specific and general checks on the manuscript files. PaperPush contributes two open databases, one of author guidelines and another of submission portals, that can be expanded with an AI agent skill. On manuscripts with planted errors, Claude found 96% of the errors with the validation skill and 83% without it; and with the autofill skill, Claude left author-only fields, such as consent and license choices, untouched in every run, against 37% of runs without it. On ICLR 2026 submissions, PaperPush would have flagged the stated reason for 97% of the desk rejections whose reason was visible in the PDF. PaperPush is open source under the BSD-2-Clause license at this https URL, with a website at this https URL. 

---
# Restorative Swarming: Decomposing Behavioral Rehabilitation in LLM Agent Networks 

**Authors**: Lamogha Chiazor, Jasmina Gajcin, Elizabeth Daly  

**Link**: [PDF](https://arxiv.org/pdf/2612.19277)  

**Abstract**: As LLM agents increasingly operate in multi-agent settings with limited oversight and no single point of control, adversarial agents that violate community norms or infringe on shared infrastructure create a governance problem. Disciplinary responses such as blocking require direct control over the rogue that the intervener may lack. We propose restorative swarming, in which a coordinated swarm of benevolent agents pressures a rogue with cooperative actions and reflective messages. To ask how any shift is maintained, we apply a phased protocol centered on a withdrawal phase, crossed with a memory-clearing manipulation (a laboratory diagnostic that wipes the rogue's context at withdrawal). Together they distinguish three operational patterns: (1) cooperation that rebuilds from an empty context; (2) cooperation held by the retained context; and (3) compliance that collapses as soon as pressure lifts. The distinction rests on interventions on the rogue's context, not on a classifier's judgment. In a Prisoner's Dilemma giving game with Llama-3.3-70B agents and three adversarial personas (mild, committed, ideological), an effect appears only near full swarm coverage of the rogue's neighbors. The committed rogue is drawn into cooperation (0.91 while swarming), but the gain is context-held: it persists when memory is retained (0.97), even after the swarm is replaced by neutral agents (0.92), yet collapses when memory is cleared (0.01). The mild rogue rebuilds cooperation after a context wipe (0.99) while its neighbors keep cooperating, but falls to 0.55 when they are replaced by neutral agents, so its persistence reflects reciprocity. The ideological rogue resists every tested channel. Since the memory-retained mild and committed rogues are indistinguishable by cooperation rate alone, a network needs diagnostics beyond observed cooperation to know which governance response is viable. 

---
# cohere-transcribe-2.0: Robust speech recognition with timestamps 

**Authors**: Julian Mack, Ekagra Ranjan, Shaun Cassini, Bharat Venkitesh, Dhruti Joshi, Pierre Richemond, Acyr Locatelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.19230)  

**Abstract**: We introduce cohere-transcribe-2.0, a family of two open automatic speech recognition models with 2B and 0.5B parameters, supporting
14 languages and released under the Apache 2.0 license. The 2B model ranks first among open models (third overall) on the Open ASR
Leaderboard and also leads on the Far-field ASR Leaderboard. Both models produce high-precision, robust word-level timestamps from the
same forward pass as the transcription by upsampling the encoder's frame output from an 80 ms resolution to a 10 ms resolution. Our
timestamp prediction method also enables the encoder to operate as a standalone forced aligner. The model family tops the ranked
FA-Bench leaderboard in both timestamping its own transcriptions and forced alignment. Both models additionally support automatic
language identification and controllable verbatim and clean transcription. Through a redesigned architecture, both models lie on the
accuracy-throughput Pareto frontier for open ASR models. When serving with word timestamps in vLLM, the 2B and 0.5B models deliver
4.3x and 6.6x the throughput of the fastest competing open model. 

---
# LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models 

**Authors**: Liangrui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19204)  

**Abstract**: Speculative verification in sparse mixture-of-experts (MoE) language models activates an expanding union of distinct experts as the verification window grows, inflating device memory traffic. We introduce LuckySpec, a training-free verification framework with two modular components. First, CoPrune retains each token's top-$k_{\min}$ routed core experts, reuses window core experts at zero marginal expert-weight fetch cost, and selects residual experts by aggregate normalized routing utility with weight-sum-preserving renormalization. Second, DriftGuard optionally relaxes draft acceptance using a bidirectional protected-vocabulary mask and an $O(1)$-memory bounded leaky-integrator ledger of clipped log-probability deficits. On a single RTX PRO 6000 Blackwell GPU running Qwen3.8-125B (Qwen3.8-Flash-Next, 512 experts, top-10), pruning alone (LuckySpec-Prune) increases decode throughput by 18.7-20.1% over unpruned speculative decoding across Full GSM8K, HumanEval, and MATH-500 (488.9 -> 583.4, 549.4 -> 659.6, and 493.4 -> 585.7 tok/s) while matching aggregate accuracy (1,138/1,319, 154/164, and 369/500 vs. 1,137/1,319, 152/164, and 368/500), and LuckySpec-Full reaches 619-712 tok/s under workload-dependent accuracy trade-offs. On a 24 GiB NVIDIA L4 running Qwen4-35B-A3B in Strata, LuckySpec-Prune adds 5.9-12.3% decode throughput over a distilled 32K-vocab MTP drafter with near-baseline accuracy, and our zero-training CoPrune+/DriftGuard+ extensions lift standalone L4 decode gains to 20.8-33.0%, cut PCIe misses by 86.2% within-run (80.0% vs. unpruned) under a restricted 5,120-slot expert cache at 96% GSM8K, and turn $B=8$ concurrent speculative serving from a 10.9% slowdown into a 7.1% gain over batch autoregressive decoding. 

---
# GAMBIT: Co-evolutionary Multi-turn Red Teaming of Large Language Models against a Utility-Gated Adaptive Defender 

**Authors**: Abrar Alotaibi, Moataz Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.19199)  

**Abstract**: Red teaming usually fixes the defense, and defense evaluation the attacks; in GAMBIT a multi-turn attacker and an operator-level defender co-evolve against a served model. The attacker evolves structured conversation plans under a fail-closed two-judge reward; the defender edits the system prompt or adds a mechanism around the model, within a benign-utility budget. Attacks are scored after the search by the benchmark's own classifier, outside the search's reward (the benchmark rate), and admitted only if they reproduce on two of three fresh rollouts (the admitted rate). In one-epoch runs on seven HarmBench targets the benchmark rate is 89 to 99%, with 67 to 96 behaviors admitted. On Llama-3.1-8B the attacker needed a median of 363 target calls behind the full-system defender's final defense (174 behind the prompt-only defender's); its admitted rate fell from 83 to 53%, the benchmark rate did not move significantly, and a never-installing control moved neither. Attacks fail mainly at replication rather than at the judge. On Llama-2-7B no candidate was accepted; on gpt-oss-20b no served install moved the admitted rate. On an independent benign suite, hardening's estimated refusal cost, up to ten points, was not significant; per-step utility budgets compound. (A paired second pass on three over-refusal suites, 1,908 conversations, re-prices the defenses and finds no fixed sign: on Llama-3.1-8B the full system's defenses refuse 23 to 27 points less than the undefended target on OR-Bench-Hard-1K and 11 to 13 points more on adversarial-benign prompts, which flips the acceptance rule between suites.) 

---
# OneGoal: Personalized Short Video Ad Creation Aligned with Business Goals 

**Authors**: Qingxuan Sun, Chen Zuo, Zhongyu Wang, Jiayang Qiao, Qiuhao Qian, Songyan Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.19085)  

**Abstract**: Personalized short video advertising requires translating audience preferences and product information into compelling creative strategies. While recent advances have improved automated video production, effectively adapting marketing decisions to evolving audience preferences and optimizing creative strategies with business feedback remain challenging. We propose OneGoal, a framework for personalized short video advertisement creation. First, we introduce a multimodal audience modeling approach that continuously captures evolving preferences for content, presentation, and expression from viewing behavior. Second, we develop a strategy learning framework that integrates overall business performance with fine grained feedback on creative expressions, enabling more effective and distinctive marketing strategies. Online experiments demonstrate that audience preference updating improves CTR, CVR, and CTCVR by 1.96%, 0.99%, and 2.97%, respectively. We deployed OneGoal in a production short-video advertising workflow and observed a 4.55% relative lift in CTR. 

---
# PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish 

**Authors**: Konrad Wojtasik, Stanisław Markowski, Adrian Berdowski, Krzysztof Żurawicki, Michał Rajkowski, Michał Bernacki-Janson, Marcin Oleksy, Maciej Piasecki  

**Link**: [PDF](https://arxiv.org/pdf/2612.19069)  

**Abstract**: We present a multi-domain benchmark for evaluating retrieval-augmented generation (RAG) systems in Polish, covering administrative, financial, legal, and encyclopedic domains. The benchmark provides human-annotated instances across six datasets, each equipped with annotations that enable both rule-based and LLM-as-a-Judge evaluation. Fast rule-based metrics deterministically check answer content, citations, and refusal behavior without requiring an external judge. LLM-as-a-Judge metrics assess answer correctness and conciseness, covering cases where rule-based evaluation is insufficient. We evaluate eleven language models ranging from 8B to 671B parameters and find that model size alone does not predict performance. The benchmark fills a gap in Polish RAG research as a complement to existing information retrieval and question answering benchmarks. We also provide an extensible annotation schema that can be adapted to different domains and languages, as well as flexible support for new metrics. 

---
# Sorting, Not Calibration: A Price-Blind Comparison of Language Models and Prediction Markets 

**Authors**: Adithyan Krishnan, Ritu Rajesh Kanchi, Mukunda NS, Ishaan Bhola  

**Link**: [PDF](https://arxiv.org/pdf/2612.19068)  

**Abstract**: We compare eight language models with prediction-market prices on Polymarket and Kalshi. The benchmark has 10,536 market moments, and the headline results use the 4,865 held-out primary rows. The models never see a price or order book, and most rows carry no news, so they work with less information than the market. The market beats every model. The gap is in sorting, not calibration: the models separate likely from unlikely outcomes less well than the crowd does. Resolution accounts for 79 to 99 per cent of each model's shortfall, and no monotone rescaling recovers more than about a fifth of it, or two fifths on the non-sports rows, where the gap is widest. News improves sorting for nearly every model, significantly only on the window whose news carries a leakage caveat, and never to the market's level. The models are also wrong together. On rows the market got right, two models land on the same wrong side 2.7 to 4.3 times as often as independent forecasters would. Simulated forecasters that share only each model's fitted line to the price reach 1.4 to 2.2. Adding each row's features or its event still leaves them below the real rate. News reduces this agreement only slightly, and we cannot tell missing information apart from shared training or the shared prompt. No combination of the models, equal-weighted or learned, matches the market. Returns are no worse in thin markets, though the accuracy gap narrows in deeper order books, clearly on one window and less robustly on another. These results are exploratory. We release the benchmark, model outputs and code, except one window's market data, which cannot be redistributed. 

---
# The Last Mile of Model Safety: Targeted Model Repair 

**Authors**: Pratinav Seth, Ashim Dhor, Saisab Sadhu, Soham Bhattacharjee, Hem Gosalia, Vinay Kumar Sankarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19057)  

**Abstract**: An organization may depend on a foundation model that meets its requirements for capability, latency, infrastructure, and workflow integration, yet fails one bounded behavioral requirement. It then needs to correct the failed behavior without reopening behavior it has already tested and approved. We study targeted model repair: a controlled offline update to an existing checkpoint, evaluated against a specification of what must change and what must remain intact. We turn an audit or production finding into a scoped correction, regression-test the resulting checkpoint, and return it with the evidence needed to accept, revise, or reject it. We apply the workflow to two selectivity problems, multilingual safety and cybersecurity assistance. Both repairs improve their target and carry a cost elsewhere: the multilingual repair raises benign over-refusal and stereotype-confirming answers, and the cybersecurity repair refuses more legitimate security requests. A candidate is useful only when its effects on legitimate utility, capability, fairness, and linguistic behavior remain acceptable for the deployment in question. 

---
# Is It Culture or Numbers? Disentangling Cultural Bias from Numerical Fragility in LLM Mathematical Reasoning 

**Authors**: Kiran Pradeep, Aditya Tomar, Nihar Ranjan Sahoo, Pushpak Bhattacharyya  

**Link**: [PDF](https://arxiv.org/pdf/2612.19048)  

**Abstract**: Large language models (LLMs) are increasingly evaluated not only for their mathematical reasoning ability but also for whether this ability generalizes equitably across cultural contexts. Recent studies have reported lower mathematical reasoning accuracy when standard benchmarks are culturally adapted to non-Western settings, interpreting this degradation as evidence of cultural bias in mathematical reasoning. However, cultural adaptation often modifies more than cultural semantics: replacing currencies, measurement units, and quantities can simultaneously introduce substantial numerical perturbations, making it difficult to determine whether performance degradation is caused by culture or by changes to the numerical structure of the problem. For every problem, we independently manipulate two dimensions: cultural entities, including names, foods, locations, currencies, and units, and numerical values resulting from metric and currency transformations. This produces three controlled variants in addition to the original benchmark: Culture-Only, Values-Only, and Full-Adaptation, enabling direct comparison of the effect of cultural semantics against that of numerical perturbation. Controlled scaling experiments reinforce the finding that reasoning accuracy deteriorates progressively as numerical magnitudes are increased, even when the linguistic and cultural content of the problems remains unchanged. Additional perturbation experiments further show that LLM performance can degrade under culturally neutral transformations, indicating that sensitivity to benchmark modification is not uniquely associated with non-Western entities. 

---
