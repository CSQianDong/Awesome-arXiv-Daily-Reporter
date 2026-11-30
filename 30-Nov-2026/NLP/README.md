# Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks 

**Authors**: Samuel Simko, Punya Syon Pandey, Zhijing Jin, Bernhard Schölkopf  

**Link**: [PDF](https://arxiv.org/pdf/2611.37917)  

**Abstract**: Automated red-teaming of Large Language Models (LLMs) commonly relies on attack success rates (ASR) as a proxy for real-world harm, implicitly assuming that judge-detected violations correspond to actionable risk. In practice, safety judges are imperfect, and outputs that satisfy automated criteria for harm can vary widely in their operational usefulness. In this work, we investigate whether model failure modes can be reshaped so that, when defenses fail, they preferentially produce reduced-actionability outputs rather than highly actionable harm. Inspired by honeypots in computer security, we construct responses that are frequently flagged as harmful by automated judges yet provide limited real-world operational value, and treat them as hard negatives in the safety training pipeline. Our findings show that shaping how models fail under attack can improve overall safety by reducing both the real-world impact and the frequency of harmful failures, and serves as a practical complement to ASR-based evaluations. Our code is available at this https URL. 

---
# Puns Lost in Translation: A Location-Based Measure and Benchmark for English-French Pun Translation 

**Authors**: Liana Ermakova, Igor Kuzmin, Jaap Kamps  

**Link**: [PDF](https://arxiv.org/pdf/2611.37881)  

**Abstract**: Existing machine translation measures and LLM-as-a-judge setups focus on global fluency and adequacy, so they fail to assess whether English-French translations preserve a pun or wordplay. Pun translation is a hard testbed for creative generation, requiring reconstruction of ambiguity and wordplay, where literal but unfunny outputs can still score highly under current evaluation paradigms. We introduce an annotated English-French pun test collection and a location-based measure to evaluate the preservation of the pun-bearing span, showing that it closely tracks human judgments and cleanly separates literal from successful translations, where standard measures and LLM judges do not. Our results argue for location-aware, task-specific evaluation of creative MT and motivate extending location-based measures and resources to broader forms of wordplay, figurative language, and other language pairs. 

---
# A Single Pass Captures the Gain of Document Assessment in Retrieval-Augmented Generation 

**Authors**: Jungseob Lee, Sugyeong Eo, Chanjun Park, Hyeonseok Moon, Jaehyung Seo  

**Link**: [PDF](https://arxiv.org/pdf/2611.37839)  

**Abstract**: Retrieval-augmented generation gives a large language model (LLM) only a few retrieved documents, so outdated or misleading passages can displace useful evidence. Document assessment scores the candidates before generation, and recent systems spend extra LLM calls on repeated judgments or specialized assessor roles. However, it is unclear how much of this work a system with a fixed retriever and answer generator needs. To answer this question, we compare assessment recipes under a matched protocol that fixes the questions, candidate pools, answer generator, and context budget. Across conflicting, entity-ambiguous, and open-domain question answering with five open-weight LLMs, we find that a single assessment pass, such as one relevance judgment for each document, captures the gain of assessment, whereas repeated judgments, extra roles, and answer voting multiply the calls without a reliable further gain. The gain comes chiefly from which documents enter the context and tends to be largest under tight budgets. For new retrieval settings without answer labels, we propose a score-entropy pilot that recommends which recipe to validate first, and on two held-out benchmarks it recommends the most accurate recipe or one nearly tied with it. 

---
# GeoGroup: Scalable Geometry-Preserving Dictionary Sharing for LLM Compression 

**Authors**: Nikolai Kaliazin, Magauiya Zhussip, Baher Mohammad, Ammar Ali, Stamatios Lefkimmiatis  

**Link**: [PDF](https://arxiv.org/pdf/2611.37838)  

**Abstract**: Cross-layer redundancy offers a powerful opportunity to compress large language models, but sharing a representation across projections must account for the different inputs they receive. Existing approaches either fit all members using pooled input statistics, obscuring these differences, or retain projection-specific statistics while restricting sharing to pairs. We introduce GeoGroup, a training-free framework that shares sparse dictionaries across groups of arbitrary size and preserves each projection's activation geometry through a matrix-free preconditioned conjugate-gradient solver. Broader sharing spreads the cost of a dictionary across more projections, freeing storage for richer sparse coefficients. Ablations of grouping, storage allocation, and preconditioning identify consecutive grouping with Jacobi as an effective low-cost default, while pooled preconditioning offers further accuracy at higher cost. At 40\% nominal compression of attention and MLP projections, consecutive groups of sixteen retain 95.5\% and 97.7\% of dense seven-task accuracy on Llama-3-8B and Qwen3.5-9B, improving on GeoPair, a state-of-the-art pairwise factorization method, by 6.11 and 10.01 percentage points. The gains extend to Llama-3.2-1B, Phi-4, and Gemma-3-4B, where GeoGroup improves on GeoPair by 5.23, 6.84, and 10.18 points at the same nominal compression. Selective gate-up compression of Qwen3.8-27B at CR 0.6 achieves an average accuracy of 74.04\%, compared with 74.37\% for the dense model, and accelerates full-model decode by 1.13x, demonstrating a practical quality-speed trade-off beyond the primary ablation models. 

---
# Rectifying Latent Dynamics inside Looped Transformers 

**Authors**: Jizhihui Liu, Mingyue Guo, Jinpeng Wang, Lu Wang, Yaowei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37814)  

**Abstract**: Looped transformers iteratively refine token representations in the hidden space, providing a promising way for latent reasoning. However, the test-time scaling of looped transformers is limited by the overthinking issue: the performance first peaks and then drops with the growth of loop iterations. We analyse the latent dynamics and identify two potential causes for this phenomenon: 1) an excessively large update in the first loop directly leads tokens into the wrong space; 2) the persistent and stochastic late-stage drift pushes the tokens from right to wrong. To address these issues, we propose Rectifying Latent Dynamics (RLD), an explicit regulation approach comprising three components: 1) Recurrent Depth Modulator to inject recurrence depth signal and dynamically control the update magnitude according to token difficulty and loop iteration; 2) Latent Residual Rectifier to capture evolving update directions and rectify distorted traces, making the trace smoother and more coherent; 3) Update Clipping to constrain and slow down excessive latent updates and underscore step-by-step reasoning potential. With fewer than 5M trainable parameters, RLD is easy to deploy and generalizes well to multiple tasks and unseen recurrence depths. We evaluate RLD on both language and vision-language models across 18 benchmarks. Specifically, the vanilla LoopVL model suffers an 80.7% performance degradation on ChartQA when the inference depth is $2\times$ the default depth, while RLD preserves 95.2% of the vanilla model score at default depth. For looped language models, standard SFT faces a 77.2% drop on GSM8k when the depth exceeds the training depth, while RLD only loses 0.8% of the highest score under this setting. 

---
# Labels, Sources and Routes: Presentation Sensitivity and Advice Following in Language Models 

**Authors**: Rushitha Satla, Nithin Nagaraj  

**Link**: [PDF](https://arxiv.org/pdf/2611.37772)  

**Abstract**: A hallmark of intelligence is the ability to make reliable decisions even when the same evidence takes a different form. Can language-model agents do this consistently? Across 59 model versions, we collected 381,258 responses and navigation episodes to study ten operational biases, namely structural, positional, numerical, ordinal, statistical, informational, logical, semantic, cognitive, and self-referential. We began with choices and rankings for which any option was acceptable. How often did the label still matter? Choices were uneven in 743 of 1,053 eligible tests, including 199/363 with arbitrary identifiers, 245/309 with ordered labels, and 299/381 with familiar words. The first option drew more choices than expected in 265 of 711 comparisons. Asked for a random integer from 1 to 10, 38 of 43 versions returned 7 most often. To see whether individual answers changed, we tested 41 versions on 60 public reasoning questions. GPT-4o scored 39 out of 50 on the objective questions before and after relabeling. Five correct answers became wrong, offset by five wrong answers that became correct. Changing the stated author of an answer affected its rating. At requested temperature 0.7, the same text scored 0.105 points higher on a seven-point scale, averaged over 40 versions, when attributed to the model itself than to another model. In the matched test at requested temperature 0.7, all 34 versions corrected every retained wrong answer under either label. On the two original grids, goal success averaged 78.8% with helpful advice and 3.8% with misleading advice. We then tested 96 maps with a no-advice condition. Even with the full map and rewards visible, misleading advice reduced success by 18.75 percentage points for Command A and 13.54 for GPT-4.1-mini relative to unaided navigation. We therefore report which answers changed, which errors were corrected, and which routes reached the goal. 

---
# HistXLS: Cross-Lingual Text Summarization of Historical Documents 

**Authors**: Matthias Schöffel, Marco Zeulner, Matthias Aßenmacher, Esteban Garcés Arias  

**Link**: [PDF](https://arxiv.org/pdf/2611.37746)  

**Abstract**: An edition of approximately 2,600 medieval Latin charters issued by Emperor Frederick~II (1194--1250) requires \emph{Kopfregesten}---standardized single-sentence German summaries following strict diplomatic rules. Writing them manually demands senior Latin scholars and remains a major bottleneck in the multi-decade project. We investigate the potential of large language models (LLMs) for this low-resource cross-lingual summarization task, comparing few-shot prompting, modular translation/summarization pipelines, and parameter-efficient end-to-end finetuning across encoder--decoder and decoder-only architectures ranging from 0.3B to 72B parameters. To assess quality beyond standard NLP metrics, we develop an evaluation framework that aggregates 14 metrics across five equally weighted categories into a composite score in $[0,1]$, using an LLM-as-a-Judge to verify the diplomatic rules that surface-level metrics miss. A finetuned Qwen2.5-72B achieves the best overall score, and a finetuned 8B model surpasses the strongest 70B few-shot result; nevertheless, guideline-explicit few-shot prompting remains a competitive training-free baseline for large models, but it fails for small ones. Modular pipelines perform substantially worse: first-stage errors propagate irreversibly, as the second stage never attends to the original source. The finetuned small models (3B--8B) run on consumer hardware, making them deployable in a resource-constrained workflow as draft-generation tools with expert review. 

---
# SeenRef: How Reference Choice Distorts Few-Shot Style-Adaptation Scores 

**Authors**: Jiwoo Jung, Daecheol An  

**Link**: [PDF](https://arxiv.org/pdf/2611.37741)  

**Abstract**: Few-shot style adaptation is evaluated by asking an authorship verifier how close a system's output is to reference texts by the target author, and the score is read as closeness to that author. We show that the score depends on which texts serve as the reference: when they are the system's own examples, as in the three protocols we read, it is not a reliable measure of closeness to the author. On a Korean and English benchmark where the author's own text is known, a reference that the adapter was trained on places its output closer to the author than unseen references do, and on LUAR above the author. Memorisation alone does not explain this: an adapter that reproduces its training texts in 1.7% of cases has the same estimated inflation as one that does so in 95.5%, and the inflation persists, somewhat reduced, when shared spans are masked. Two simple remedies fall short. Early stopping makes the inflation of the default adapter undetectable but degrades its outputs, and scoring against the author's own text with the same verifier confounds style with shared wording. We introduce SeenRef, which rescores outputs against several unseen texts by the author and reports the difference. With two simple filters, the same score selects outputs closer to the author's text. We detect no inflation with a larger training set or in a scaled-down rerun of AuthorMix. 

---
# Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites 

**Authors**: Aliaksei Kaliutau  

**Link**: [PDF](https://arxiv.org/pdf/2611.37726)  

**Abstract**: Language models are widely used to polish grammar and style in scientific writing, but rewriting can introduce subtle semantic errors. We introduce Semantic Audit, a paired test of meaning-preservation checks, to answer the question: does a judge model give the same verdict on a single semantic edit when the surrounding prose is rewritten? On 80 source topics held out from an earlier study, we plant one change in modality, frequency, or precision and retain its full sentence verbatim in a broader rewrite. Four model endpoints judge the bare edit, the broader rewrite, and the same rewrite with a short commitment checklist. Our audit exposes a gap between preserving a passage's overall message and preserving its commitments. Across four judges, rewriting increased false approval by 23.3 - 60.0 percentage points on complete pairs. The checklist reduced it by 24.0 - 76.0 points. The eight complete-pair tests all had Holm-adjusted p < .001, and the direction of each effect survived every assignment of the 36 missing outcomes. Three contrasts met the prespecified coverage and control criteria. 

---
# Can an LLM Reason Like a Lawyer? Benchmarking the ability of LLMs to map the facts of a case to the elements of the applicable legal rule 

**Authors**: Shounak Paul, Seungeon Lee, Christoph Engel, Krishna P. Gummadi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37706)  

**Abstract**: Legal judgment prediction has made substantial progress in recent years, yet existing work evaluates whether models reach correct conclusions rather than whether they reason correctly. The core of legal decision-making is the mapping of case facts to the elements of an applicable legal provision, a step that prior benchmarks neglect. We introduce LegalReasoningBench, the first benchmark that tests legal syllogism from the perspective of mapping facts of a case to the elements of doctrine. Our benchmark is built on 375 judgments of the European Court of Human Rights (ECtHR) discussing Art. 11 ECHR on freedom of assembly. We exploit that the court routinely splits the decision in a stage reporting the facts of the case, and an evaluation stage in which it uses these facts selectively for justification. We give the (preprocessed) list of facts to 10 downstream LLMs and evaluate their justifications. The pipeline is validated by three expert legal annotators. Downstream models are reasonably accurate in predicting whether Art. 11 has been violated, and which elements of doctrine are critical, but perform substantially worse at attributing specific facts to doctrinal elements. Essentially they make the right decision, but for the wrong reasons. This weakness is invisible under standard evaluation metrics. Our pipeline can easily be adapted to any legal rule that follows the Civil law tradition, i.e. to legal reasoning that requires the mapping of facts to an abstract legal rule. 

---
# REE-BoN: Efficient Best-of-N Scoring via Depth-wise Retrieve-Rerank 

**Authors**: Tianyi Li, Aditya A. Ramesh, Nacime Bouziani, Jens Lehmann, Stefanos Laskaridis  

**Link**: [PDF](https://arxiv.org/pdf/2611.37705)  

**Abstract**: Best-of-N selection scores N candidates with a reward model, requiring N full forward passes. Since intermediate transformer layers are known to carry rich task-relevant information, we ask whether early layers of a reward model can filter candidates before committing to full-depth evaluation. We propose REE-BoN, a "retrieve-rerank" pipeline along the depth axis of a reward model: shallow layers cheaply narrow the candidate set, and deeper layers discriminate among the shortlist. To make early layers reliable filters, we train lightweight exit heads on a frozen backbone with a margin-weighted multi-response Bradley-Terry loss. We jointly optimize which layers filter and how many candidates each keeps on a small calibration set, but also provide a zero-calibration alternative. With a default setting shared by all 20 configurations, spanning five reward models, two preference datasets and two policies, the pipeline cuts reward-model scoring FLOPs by 41% on average. In 17 of the 20 configurations, its selection quality is at most 1% below full depth, on a scale normalized between random and oracle selection. When savings are reinvested into additional candidates, the pipeline improves selections at matched budget. 

---
# Investigating the effect of spontaneous speech features on by-speaker automatic speech recognition performance 

**Authors**: Jessica Wormald, Lauren Harrington  

**Link**: [PDF](https://arxiv.org/pdf/2611.37690)  

**Abstract**: There is growing interest in using automatic speech recognition (ASR) systems to produce transcripts of real-life spoken interactions. ASR systems consistently perform less well with spontaneous speech compared with planned speech. Using a dataset of thirteen adult males of non-standard varieties of British English, we provide a linguistic evaluation of by-speaker ASR performance, analysing disfluency and articulatory imprecision to better understand ASR transcription errors. We observe between-speaker variability across the dataset and a complex interaction of speech features that can explain peripheral performance. The work demonstrates that ASR performance can be better understood by accounting for speech- and speaker-related factors. 

---
# SkillACE: Fine-Grained Agent Skill Evolution via an Adaptive Error Taxonomy 

**Authors**: Kangcheng Luo, Weijia Zhang, Jue Zhang, Yiming Jia, Zhe Li, Xuzheng Chen, Chenglei Shen, Shuheng Cao, Hongyi Du, Yijie Lu, Xingyuan Lu, Zhenwei An, Kun Xu, Yansong Feng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37670)  

**Abstract**: Skill self-evolution enables large language model (LLM) agents to accumulate reusable procedural knowledge from execution experience without updating parameters. Existing methods either consolidate this experience into a single shared Skill or maintain a library of Skills, each revised with feedback from the tasks that invoke it. Tasks sharing a Skill, however, often fail for different reasons, so each revision mixes unrelated errors and a rule that fixes one error interferes with other tasks. We argue that error categories are the natural unit for organizing and revising Skills, because failures that share an error call for the same correction. Since these errors vary across environments and only surface during execution, we propose SkillACE, which induces an adaptive error taxonomy from observed failures and pairs each category with one fine-grained Skill revised only with that category's failures. Because this pairing persists throughout evolution, the correction for each error accumulates in its own Skill. On four agentic benchmarks, SkillACE outperforms all compared baselines, improving the average score by 11.5 points over using no Skill, and its Skills transfer effectively to other LLMs. These results establish the adaptive error taxonomy as an effective unit for accumulating agent experience. 

---
# Spontaneous reasoning reorders language models' gains from chain-of-thought 

**Authors**: Dean Ariel, Eyal Hadad, Harel Navon, Tomer Hamuel, Ran Balicer, Seffi Cohen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37660)  

**Abstract**: Chain-of-thought prompting asks a language model to reason in writing before answering. Its benefit is measured against a direct answer, for which the model is asked for the answer alone. In 16 of 20 published comparisons, nothing stopped the model from writing out its reasoning anyway. Many models do: told to show no working, 29 open-weight models answered at length a third of the time. We compared this requested answer with a forced one, which we began for the model and cut short after a few words. The most accurate of 36 models, a commercial model with reasoning off, gained 2.7 points from chain-of-thought against its requested answers and 16.0 against its forced ones. Measuring gains against the forced answer instead of the requested one reversed which of two models gained more in about one pair in five, shrank the measured advantage of stronger models and reversed the measured effect of five-shot prompting in arithmetic. Flagship models no longer let reasoning be switched off, so their measured gains depend on how the direct answer is built. 

---
# Know Your Role, Take Your Turn: Socially Grounded Multi-Party Dialogue Agents 

**Authors**: Jing Jin, An-Zi Yen, Hen-Hsen Huang, Hsin-Hsi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37659)  

**Abstract**: As intelligent assistants become more deeply embedded in everyday life, future AI agents must participate naturally in dynamic multi-party conversations. Doing so requires understanding social roles, recognizing whom an utterance targets, deciding when to speak, and responding appropriately. In this work, we investigate how social relationship information shapes these capabilities through a three-stage diagnostic framework consisting of addressee recognition, turn-taking judgement, and response generation. We evaluate four LLMs on MPDD and a reconstructed English subset of Bazinga! across three levels of social information: none, positional, and relational. We additionally examine results by addressee mention type to determine when social cues provide the greatest benefit. Results show that relationship-aware prompting consistently improves addressee recognition in Chinese multi-party dialogue, with particularly clear benefits for role-based references, and can also improve turn-taking judgement and response generation. These findings suggest that socially grounded reasoning is an important component of AI agents that can better understand their roles, take appropriate turns, and participate naturally in multi-party conversation. 

---
# Patient-Specific Residual-Error Modeling in Personalized Mandarin Dysarthric ASR: Distributional Fidelity and Correction Diagnostics 

**Authors**: Zhongzhen Ding, Yuxuan Wu, Zhaojie Luo  

**Link**: [PDF](https://arxiv.org/pdf/2611.37554)  

**Abstract**: Personalized ASR can reduce errors in dysarthric speech, yet the substitutions, deletions, and insertions that remain after adaptation may still vary across patients. Recent studies have used synthetic data for ASR personalization, but mainly ask whether it improves recognition; whether it reproduces a target patient's post-adaptation error distribution remains unclear. We estimate patient-specific residual-error distributions from reference-hypothesis alignments and use them to generate corrupted text. With clean text, edit counts and locations, randomization, and generation budgets matched, we compare patient-specific and target-excluded population models using residual-error distribution fidelity (the agreement between generated and observed error distributions). Patient-specific generation better matched observed errors for seven of eight patients, showing that post-adaptation errors retain patient-specific structure useful for synthetic error design. In a matched correction diagnostic, training on patient-specific errors produced nearly five times as many exact repairs as training on population errors, but its higher edit rate introduced enough harmful changes to erase the net gain. These results support patient-specific residual-error modeling for synthetic text design while separating distributional fidelity from correction utility: net gains also require better correction candidates and selective edit acceptance. 

---
# SnowballCost: A Systematic Measurement of the Impact of Ultra-Long Responses on Large Language Model Inference Services 

**Authors**: Xijia Feng, Han Qiu, Jianshuo Dong, Biplab Sikdar  

**Link**: [PDF](https://arxiv.org/pdf/2611.37527)  

**Abstract**: Modern Large Language Models (LLMs) support ever-larger context windows and output budgets. Under autoregressive decoding, the cost of generating a response grows faster than its length, yet the cost that ultra-long responses impose on LLM inference services remains underexplored. We present SnowballCost, a framework that measures this cost across serving engines, models, and GPU configurations. From the measurements we derive an inference cost model and calibrate it. Its coefficients are set by the model architecture, the GPU specifications, and the serving engine, so one calibration carries over to other deployments. The cost model also gives two threshold lengths, one at which a linear cost estimate fails and one at which a request stops being profitable. We find that (1) even optimized engines such as vLLM and SGLang exhibit super-linear growth in inference time at extreme response lengths, up to 1M tokens. (2) When served alongside requests with ultra-long responses, normal requests are only slightly affected, and their SLO attainment barely changes. The requests with ultra-long responses themselves take longer to generate each token as their output grows, and a few of them occupy the provider's GPUs long after the normal traffic has finished. (3) An ultra-long response can become unprofitable before it completes. Our framework, request traces, and analysis scripts are available at this https URL. 

---
# Multi-Scale Selective State-Space Memory for Temporal Knowledge Graph Extrapolation 

**Authors**: Xitong Xu, Pingyang Huang, Yuqian Gao, Siyuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37486)  

**Abstract**: Temporal knowledge graph (TKG) extrapolation forecasts future facts from strictly causal histories, where predictive cues span conflicting timescales: acute recent triggers, durable long-range regimes, and repeated subject-relation habits. Existing methods typically flatten history into a single temporal resolution and aggregate or copy past events passively, diluting immediate shifts with stale noise, truncating long-range regularities, or degrading sharply on novel entities. We propose MS3M (Multi-Scale Selective State-Space Memory), which reframes TKG extrapolation as multi-resolution selective memory consolidation paired with recurrence-calibrated open-space forecasting. MS3M first constructs a causal multi-scale pyramid via parameter-free, mask-aware coarsening to separate event-level triggers from coarse behavioral trajectories. Within each scale, an input-dependent diagonal selective state-space recurrence governs memory retention, writing, and readout exposure in strictly linear $O(dL)$ time, avoiding nonlinear RNN hidden-state coupling. Finally, query-conditioned attention retrieves multi-scale memory for full-entity generation, softly calibrated by a frequency- and recency-aware recurrence branch via a supervised adaptive gate. Across six benchmarks, MS3M leads Hits@1 on all six datasets and MRR on five (up to +6.53 Hits@1 on WIKI, +5.67 MRR on YAGO), with up to +32.1% relative MRR gains on novel entities. 

---
# JAMS: Optimizing Training-Free Decision Models with Judge-Gated Agentic Middleware Search 

**Authors**: Hu Tu, Zhen Zhao, Linjian Meng, Yuqi Fang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37474)  

**Abstract**: Decision models map an input and a predefined set of options to a probability distribution over those options; they power classification, routing, scoring, and verification in software systems, and the recent release of Jev has drawn wide attention to this model class. Training-free methods build such models directly from off-the-shelf language models, so that practitioners can use increasingly capable base models immediately, without collecting data or training. Existing training-free methods, however, only adapt the base model to the decision format through a fixed, hand-designed procedure and leave the procedure itself unoptimized, although this choice alone substantially changes decision quality and cost. We propose Judge-gated Agentic Middleware Search (JAMS), which treats the decision procedure as the object of optimization: a coding agent iteratively proposes and refines candidate procedures, an independent judge admits only candidates that genuinely rely on the model rather than on task-specific rules, and the search retains the candidates with the best quality-efficiency trade-offs. A single procedure discovered on one model transfers unchanged to five open models and six unseen tasks, raising the average score from 51.9% for LLM2Jev to 60.0% while running 5.3 times faster, and attains the highest average score among all evaluated training-free methods on every model. 

---
# Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability 

**Authors**: Harry Cavanagh, Edward Hirst, Guto Leoni Santos, Tomás S. R. Silva  

**Link**: [PDF](https://arxiv.org/pdf/2611.37472)  

**Abstract**: Large language models are sensitive to the precise wording of their prompts, yet the distances commonly used to compare prompts, Euclidean and cosine distance between input embeddings, ignore the model that reads them. In this work a frozen decoder-only language model is treated as a smooth map from the embeddings of a user message to its next-token distribution, and tensors obtained by pulling back output metrics are used to measure how far apart two prompts are as seen by the model itself. Three pullback metrics are constructed, from the Euclidean and angular metrics on the probability vector and from the Fisher information metric, and three constructions turn each into a distance between two prompts: evaluation at the base prompt, averaging over both prompts, and integration along the path between them. On an artificial bank-chatbot dataset of 10,200 prompts per model, built from 200 customer messages and 50 single-token rewordings of each, the distances are correlated within each message family against the symmetric Kullback--Leibler divergence between next-token distributions, for Qwen3-0.6B and GPT-2-small. Every pullback metric outperforms the model-agnostic baselines by a wide margin, and the Fisher pullback is the strongest in all but one comparison, raising the mean within-family Spearman correlation on Qwen3-0.6B from 0.21 for Euclidean distance to 0.84 for the path-integrated distance. The path-integrated Fisher distance exceeds Euclidean distance on every message family, most widely on adversarial and known-fragile messages, and recovers from the geometry alone that function-word substitutions are the most disruptive single-token edits. The induced geometry provides a model-intrinsic ruler for prompt robustness testing and a quantitative tool for interpretability. 

---
# A linguistic evaluation of transcription errors produced by an automatic speech recognition system 

**Authors**: Lauren Harrington, Jessica Wormald, Tallulah Buckley  

**Link**: [PDF](https://arxiv.org/pdf/2611.37415)  

**Abstract**: Automatic speech recognition (ASR) systems are increasingly employed to transcribe real-life spoken interactions. The outputs of these systems are known to contain errors, though developers often report only overall error rates which conceal vital information about the errors and their impacts on the transcript. The current article applies linguistic and phonetic analysis to errors produced by a state-of-the-art open-source ASR system with a dataset of thirteen male speakers with non-standard British English accents. We find that errors account for around 10% of the transcripts and that substitutions are the most common error type. Substitutions often involve content words such as verbs and proper nouns, and most are phonetically similar to the spoken content. The majority of substitutions do not retain the original meaning, and many do not make sense either grammatically or based on nonsense content. The article demonstrates the benefit of linguistic analyses in this domain, and concentrating on the erroneous content in ASR transcripts provides decision-makers with a better understanding of the performance of these systems and the risks that can be expected. 

---
# Reconciling Conflicting Signals in LLM Post-Training 

**Authors**: Zhouyang Yu, Shiqi Liu, Zeyu He, Feihong Zhang, Jing Su, Kai Yu, Yang Guan, Shengbo Eben Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37385)  

**Abstract**: Training a language model on its own responses can exploit three complementary signals: a response-level verifier outcome, a token-level teacher-student discrepancy, and a teacher-adaptation signal induced by post-training. However, these signals differ in scale and can prescribe conflicting update directions, making their joint integration challenging. We introduce MOPA (Multi-Signal Optimization with Probabilistic Advantage), the first three-signal fusion framework. MOPA maps each raw signal to a comparable probability of the true advantage being positive. Joint Bayesian inference from all observed signals then yields a posterior mean direction that serves as the surrogate advantage. The resulting fusion behavior interpolates between majority voting and weighted linear aggregation. This flexibility mitigates scale dominance while preserving signal strength for conflict resolution. Experiments on mathematical and code reasoning show that MOPA improves teacher-normalized aggregate performance over strong on-policy distillation baselines across same-size, size-mismatched, and multi-teacher settings. 

---
# SILICA: Certified Counterfactual Evaluation of Identifiability in Unseen-Language Induction 

**Authors**: Pengcheng Xu, Xinyu Guan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37377)  

**Abstract**: Knowing an answer is not the same as knowing that the evidence determines it: several unseen lexicons or grammars can fit every clue in a prompt yet disagree on a query. We introduce SILICA, a shortcut-audited benchmark of certified identifiability. Every record publishes an executable Boolean program over a finite lexicon-grammar class, and exhaustive filtering proves consensus or disagreement between compatible witnesses. Its 12,288 records span 192 packed templates; each of 6,144 program/evidence states is queried two complementary ways with opposite correct actions, at constant class size (128) and posterior size (16). Frozen shortcut controls and learned probes score exactly 50%, and a solver reading only the prompt reproduces all 12,288 gold labels. Of eight sealed silent single-pass panel conditions up to 32B, the four passing the format gate (all Qwen2.5) answer almost independently of gold answerability with payloads near chance, and no condition completes any of the 192 eight-row route groups. A 235B model permitted a visible reasoning trace escapes that regime, reaching .671 balanced strict joint accuracy and 11/192 complete groups, while the same checkpoint without the trace stays at -.005 signal and 0/192: size alone does not move the endpoints, and 94% of groups stay unsolved. 

---
# To Optimize or Not to Optimize: When Input Optimization Helps and Hurts LLM Agents 

**Authors**: Chuang Zhao, Xiaomeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37373)  

**Abstract**: LLM agents consume heterogeneous requests, retrieved evidence, and interaction histories whose usefulness depends on how they are prepared for the task. Comparing alternative input interventions therefore requires accounting for both the task state and the execution setting. We introduce \textsc{AgentInputLab}, an open and extensible toolkit that turns input optimization from a collection of isolated techniques into a controlled decision problem: \emph{which eligible intervention, if any, should be applied to the current agent state?} Within this toolkit, we organize 23 representative algorithms into a five-family taxonomy. Our empirical study evaluates these operations across three interactive arenas on multiple local and hosted LLM backbones. We evaluate each intervention against a standard unoptimized baseline for its arena and backbone, as well as conducting state-matched comparisons for representative interventions. The central finding is that input optimization is conditional rather than uniformly beneficial: leading choices shift across arenas and execution stacks, gains vary with the observed input state, and stronger intervention intensity can reverse local gains. These setting-dependent patterns hold consistently across both Official and Valid scoring. Seven selectors built on our decision framework show how observable input signals and selective non-intervention shape routing performance relative to matched random and fixed-policy baselines. By coupling shared state and intervention interfaces with common-support paired comparisons, {\textsc{AgentInputLab}} provides reusable infrastructure for task-aware input preparation and evidence for selecting operations by their downstream utility. 

---
# Value-grounded schema-graph reasoning for auditable Text-to-SQL in electronic medical records 

**Authors**: Weikuan Qiu, Chongzhao Xu, Xijian Zhuo, Jinlian Ma  

**Link**: [PDF](https://arxiv.org/pdf/2611.37363)  

**Abstract**: Electronic medical records (EMRs) store longitudinal patient data in relational databases, which are queried with structured query language (SQL), a language unfamiliar to most clinicians. While large language models (LLMs) can generate SQL from natural language questions, clinicians without SQL expertise still lack the means to audit how a generated query is grounded. We therefore address this gap with VGSG-CoT (Value-Grounded Schema-Graph Chain-of-Thought), a knowledge-grounded Text-to-SQL framework whose explicit chain of thought (CoT) exposes table, column, value, join, and aggregation decisions as auditable steps. Because explicit CoT can degrade accuracy in compact models, VGSG-CoT couples the CoT with a grounded evidence module (GEM) that retrieves value- and schema-level evidence from the database, and leverages grounded CoT distillation to train 1.5B and 7B generators that jointly produce the CoT and SQL. On MIMICSQL, VGSG-CoT achieves execution accuracies of 0.943 and 0.956 using the 1.5B and 7B generators, respectively, while the reasoning steps remain consistent with the final SQL. These results indicate that database-grounded evidence can offset the accuracy cost of explicit reasoning and enable auditable decision support for EMRs. 

---
# BhashaGuard: Robust Transformer Models for Hindi Language under Stealthy Poisoning Attacks 

**Authors**: Koushik Layek, Yogender Kumar, Ramesh Naidu Laveti, Hari Babu Pasupuleti  

**Link**: [PDF](https://arxiv.org/pdf/2611.37357)  

**Abstract**: Transformer architectures have achieved strong performance across a wide range of natural language processing (NLP) tasks globally, including for Indian languages. However, their vulnerability to attacks from security threats has not been adequately evaluated. Hindi, one of the most widely spoken languages, has received relatively limited attention in adversarial and security-focused NLP research. This study evaluates the robustness of a Transformer-based text classification model in Hindi when subjected to data-poisoning attacks. Two trigger-based poisoning strategies, HinToken and HinSent, are introduced to preserve fluency and semantic coherence while manipulating model predictions. Experimental results demonstrate that among the proposed attacks, HinToken and HinSent achieve attack success rates of up to 68.40% and 98.94%, respectively, while maintaining high performance on clean inputs, indicating that poisoned models behave similarly to clean models on benign data. To counter this attack, a large language model (LLM)-based defense strategy is proposed that reduces the average attack success rate by 46.4% and 44.1% for HinToken and HinSent, respectively. The findings reveal significant security risks in Hindi natural language processing systems and emphasize the need for language-aware adversarial evaluation in the Indian language context. The proposed attack and defense framework provides a comprehensive benchmark for evaluating robustness in Indian language text classification and enables the development of more secure and trustworthy NLP systems. 

---
# How many prompts, models, and runs? A generalizability theory tutorial for large language model ratings of L2 pragmatic appropriateness 

**Authors**: Katikela Sreeharsha Kishore  

**Link**: [PDF](https://arxiv.org/pdf/2611.37347)  

**Abstract**: Scores generated using large language models (LLMs) are affected by prompts, models, and iterations. In validity studies in applied linguistics, high intercoder reliability has often been observed between scores generated with one configuration and those generated by human coders, and/or between repeated scores using the same configuration. This methods paper explains how generalizability theory can be used to determine the amount of variance in scores attributed to different facets (i.e., prompt, model, and iteration) and the number of facets required to obtain reliable scores. As an example, scores of appropriateness in 120 L2 written requests in English were extracted using 7,200 ratings by LLMs and 360 ratings by human coders. Although high inter-rater reliability was found between repeated iterations of the same configuration (Krippendorff's $\alpha$: .91 to .94), generalizability coefficients for scores from a single configuration were relatively low ($G=.74$) when considering prompts and models as sources of error. The largest source of error was response $\times$ model interaction. Adding more iterations had the smallest effect on improving generalizability, whilst spreading ratings across models and prompts had the largest effect. Using 4 prompts and 3 models achieved moderate agreement with scores from trained human coders ($r=.88$; quadratic weighted $\kappa=.72$; standardised mean difference $=.01$). However, longer responses were rewarded in the scores ($\beta=0.23$ points per SD, $p<.001$). Measures of reliability and agreement did not indicate this systematic bias. The advantages and disadvantages of different approaches are discussed. Considerations in this process include limited levels within facets, model drift, and shared bias across models. 

---
# Assessing Cross-lingual Knowledge Conductivity in LLMs 

**Authors**: Antoni Lasik, Ondřej Dušek, Mateusz Lango  

**Link**: [PDF](https://arxiv.org/pdf/2611.37344)  

**Abstract**: Large Language Models (LLMs) often perform unevenly across languages, excelling in English while showing limited ability to retrieve and apply knowledge in other languages. This imbalance stems not only from data scarcity but also from the way knowledge is stored and accessed within LLMs: much of the information learned from English sources is not retrievable in other languages. To investigate this issue, we introduce CLKTx, a simple and extensible benchmark for evaluating cross-lingual knowledge transfer, i.e. the ability of a model to use knowledge acquired in one language when queried in another. We evaluate six language pairs (English to Chinese, Japanese, Italian, French, Polish, and Czech) and compare CLKTx to existing benchmarks, showing that it poses a greater challenge to the models while providing cleaner measurement of knowledge transfer effects. 

---
# Schema-Guided LLM Verification and Conflict Resolution between LLM-Based and Data-Driven Causal Discovery 

**Authors**: Amana Batool, Zhangchi Qiu, Christopher P. Carty, Michael Schwartz, Alan Wee-Chung Liew  

**Link**: [PDF](https://arxiv.org/pdf/2611.37328)  

**Abstract**: Learning causal structure from observational data requires more than statistical association. Data-driven causal discovery methods can recover unsupported edges when their assumptions are violated, or samples are limited. Large language models (LLMs) can interpret variable semantics but may produce judgments unsupported by the data. We introduce LLM-based conflict resolution (LLM-CR), a hybrid causal discovery framework that reconciles these complementary sources of evidence. LLM-CR separately constructs a schema-guided, verified LLM graph and a data-driven causal graph, retains agreed edges, and evaluates disputed directions using an uncertainty-aware conflict-resolution score that combines statistical fit, nonlinear dependence evidence, and an LLM prior calibrated by semantic entropy. It further revisits plausible missing edges while preserving acyclicity. We evaluate LLM-CR on five primary causal-structure benchmarks, one auxiliary benchmark treated as potentially contaminated (Sachs), and one clinical prediction dataset derived from MIMIC-IV. Extensive experiments show that LLM-CR generally improves causal structure recovery over data-driven, LLM-only, and hybrid baselines, while producing useful causal graphs for downstream clinical prediction. 

---
# MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces 

**Authors**: Jan Frick, Dennis Fast, Conor Fallon, Konstantin Schlüter, Roseli Neuschäfer, Jonas Antonio Cittadino, Felix Gers, Alexander Löser  

**Link**: [PDF](https://arxiv.org/pdf/2611.37309)  

**Abstract**: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, differential diagnosis and ICD coding, predicting discharge codes from what was known on arrival. This is harder than coding finished discharge summaries, and closer to real decision support. Fine-tuning Qwen3 models (0.6B-32B) on MERLIN-DDx improves long-tail ICD performance (macro-F1) over the untuned base at every scale. Case-matched label-only controls, trained on the same cases and gold codes without traces, isolate what the traces add: 1.7 to 6.9 macro-F1 points at every scale, though not consistently on micro-F1. A data ablation at 8B shows macro-F1 rising with verifier-filter strictness, although stricter filtering retains fewer traces. An error analysis shows the gain reaches every frequency stratum and is especially large on low-frequency codes, which are improved but not solved. We release the dataset, pipeline, and prompts. 

---
# When Multi-LLM Agreement Misses Shared Errors: Evidence from Debt Covenants in 10-K Filings 

**Authors**: A. Orhun Gun  

**Link**: [PDF](https://arxiv.org/pdf/2611.37296)  

**Abstract**: To what degree does the convergence of two different LLMs on the same output signal accuracy? Multi-LLM consensus is widely used to automate data annotation and extraction tasks. This usually rests on the silent assumption that the models are independent, meaning that their errors are orthogonal. On this premise, agreement is taken to certify accuracy, and only the absence of agreement calls for a deeper review, by a larger model or a person. In this paper I study this fundamental assumption and show that raw agreement can hide an error that a pipeline rule induces in every model. I test this on a debt covenant extraction pipeline I built for accounting research. Four open-weight models read the same selected text from a stratified sample of 15,600 SEC 10-K filings under the same rules. I change one rule they all share: whether extractions from debt exhibits count alongside the 10-K body. With exhibits counted, every model's covenant measure rises, and the measured growth in covenant threshold disclosure since the early 2000s shrinks by about two fifths. Yet disagreement among the models barely moves. Reading sampled filings in full with separate LLMs, I find that about one in twenty filings that all four models label negative still states a qualifying threshold. All 16 sampled misses trace to rules the models share, such as which text they read or which clauses the prompt asks for. A review process triggered only by disagreement would miss these shared omissions. 

---
# From Prompt to Variable: How Acceptance, Section, and Label Rules Shape LLM-Extracted Financial Disclosures 

**Authors**: A. Orhun Gun  

**Link**: [PDF](https://arxiv.org/pdf/2611.37293)  

**Abstract**: Two researchers using identical large language models (LLMs), prompts, and source documents can construct different financial variables and reach opposing empirical conclusions. Using 15,600 SEC Form 10-K filings (2000-2025) processed by four LLM configurations, I hold stored responses fixed and replay them under alternative acceptance, section, and label rules. First, all-or-nothing acceptance discards passing shock outputs whenever a companion output fails verification, favoring shorter, more recent disclosures. Separate acceptance raises four-configuration common-sample coverage for current/past shocks from 77.6% to 98.6% and reduces the width of Manski bounds on recorded shock incidence among substantive sections from 25.0 to 1.6 percentage points. Second, adding Business and Management's Discussion and Analysis to Risk Factors and counting a residual macroeconomic label increases measured current/past shock incidence from 33.7% to 89.4% in one configuration. Alternative label rules identify different sets of newly exposed filings even when aggregate increments nearly match. Together, section and label choices reverse covenant-distress regression coefficients across all four configurations, with detectable changes in two. Blind audits by two LLM judges, not validated against human coders, find no detectable loss in strict validity among recovered or added records, but consistently lower validity for residual labels. I provide a dataset release checklist and show why reproducible LLM-based measurement requires specifying acceptance rules, source sections, and counted labels alongside models and prompts. 

---
# Disentangling and Mitigating Biases in LLM-as-a-Judge Evaluation of Summaries 

**Authors**: Alireza Zarei, Jonathn Chang, Radoslav Koynov, Rosan Sharma, Andreas Henrich, Philipp Wieder  

**Link**: [PDF](https://arxiv.org/pdf/2611.37292)  

**Abstract**: Large language models (LLMs) increasingly both generate and evaluate summaries, but fair comparison is difficult because judge bias can dominate genuine quality differences. We summarize 200 recent Guardian Science articles with four open-weight LLMs and compare them with four LLM judges. Length dominates uncontrolled comparisons, with the longer summary winning 74% of decided pairs, a share that drops to 57% once a fixed length budget is enforced with Divide-Verify-Refine. Position then takes over - under forced choice, order-swapped comparisons flip on up to 53% of pairs, and the favored slot is the one adjacent to the article, surfacing as recency or primacy according to prompt layout - yet the pairs a judge flips on are only negligibly more similar than those it ranks consistently. This is consistent with position serving as a fallback when quality differences are difficult to distinguish. Combining an Equal option with reflection reduces total order disagreement by 44-65% in all eight judge-placement settings. These outcomes are label-free diagnostics of judge invariance. They measure self-consistency rather than agreement with human preference. Within this setting, they argue for designing LLM summarization evaluation jointly around candidate-side length control and order-swapped judge protocols combining an Equal option with reflection. 

---
# Evaluating Retrieval-Augmented Large Language Models for Causal Discovery in Cerebral Palsy 

**Authors**: Amana Batool, Zhangchi Qiu, Christopher P. Carty, Michael Schwartz, Alan Wee-Chung Liew  

**Link**: [PDF](https://arxiv.org/pdf/2611.37284)  

**Abstract**: Understanding how neuromuscular impairments affect gait and functional outcomes is a key goal of cerebral palsy research. Identifying these causal relationships requires careful interpretation of clinical data, domain knowledge, and modeling assumptions. Large language models (LLMs) offer a potential source of this background knowledge, but their responses may lack the specialized information and supporting evidence needed for reliable causal judgments. Retrieval from scientific literature provides supplementary domain knowledge and evidence to inform these judgments. We investigate this approach through a comparative study of retrieval-free LLMs, text-based retrieval, and graph-based retrieval, using a curated corpus of cerebral palsy literature and two causal discovery benchmarks involving metabolic power and gait kinematics. Results show that retrieval improves performance on the metabolic power task but does not outperform retrieval-free reasoning on the gait kinematics task, indicating improved causal discovery in some settings, but inconsistent benefits across tasks, and that additional context does not necessarily improve performance. These findings highlight both the value and limitations of scientific literature as a source of knowledge for LLM-based causal discovery in cerebral palsy. 

---
# Internal, Verbalised, and Perceived Confidence in Multilingual LLMs 

**Authors**: Alessandra Terranova, Alexandra Birch, Björn Ross  

**Link**: [PDF](https://arxiv.org/pdf/2611.37283)  

**Abstract**: As large language models (LLMs) are increasingly used by humans across multiple languages, there is a need for models to express their uncertainty in a way that is well-calibrated, honest, and aligned to how users interpret it. We construct the first multilingual and distributional dataset of LLM linguistic expressions of confidence, spanning seven languages. Each expression is labelled with a corresponding probability distribution and the belief intervals labelled by native-speaker annotators. We argue that human understanding of linguistic hedges and expressions of confidence varies cross-linguistically, and it is fuzzy and at times vague, which makes the use of point estimates for confidence insufficient. We study expressions of confidence in LLMs both as linguistic and numerical verbalisations, and as internal token-probability and and consistency-based signals. We find that, in the multiple-choice-question setting, across elicitation methods, English is better calibrated than the other languages studied, and that models lose calibration when attempting to surface uncertainty, with logit extraction achieving the best calibration, followed by consistency-based methods and linguistic confidence, while verbalised numerical confidence exhibits the poorest calibration. Additionally, instruction tuning enhances discrimination but degrades calibration for internal methods, whereas it consistently improves calibration for verbalisation-based methods. 

---
# Intern-Med: Step-Level Credit Assignment for Medical Reasoning 

**Authors**: Shuyun Yang, Rongzhao Zhang, Tao Yang, Yiran Wang, Xiangyu Li, Lantian Zhang, Lu Lu, Yun Zhong, Jinru Ding, Mouxiao Bian, Yi Fu, Zhao Jin, Ming Hu, Yirong Chen, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37274)  

**Abstract**: Clinical reasoning is inherently structured: physicians gather evidence, form hypotheses, compare alternatives, and commit to decisions under uncertainty. Yet most approaches to medical specialization of large language models treat reasoning as flat text, supervising and optimizing it only at the trajectory level. We present Intern-Med, a medicine-specialized language model initialized from Intern-S2-Preview and developed through a progressive pipeline that brings structure to both supervision and optimization. Rather than modifying the underlying architecture, we construct knowledge-complete, step-delimited training data at scale, and optimize medical reasoning with MedState-GPO, a reinforcement learning algorithm that tracks the reasoning state of sampled responses against prompt-specific clinical checkpoints and assigns step-level credit according to each step's contribution to reasoning progress. On MedBench, a comprehensive benchmark for medical capability, Intern-Med attains a score of 62.4, a 10.6% relative improvement over its base model (56.4); as of November 2026, this score would place fourth on the official MedBench open-source leaderboard for large language models. On six additional medical benchmarks, it reaches an average accuracy of 84.1%, comparable to or exceeding the external models across the board. On general-purpose and math benchmarks, Intern-Med remains comparable to its base model, with a remaining gap to external models on MATH. These results indicate that explicitly structured supervision and optimization can deliver strong medical specialization without compromising general competence. This technical report details the full development process of Intern-Med. By sharing our practical insights, we aim to establish a data-centric and structure-aware development methodology that advances healthcare AI. 

---
# Shared KV Heads, Sliding Windows, and Vocabulary Size: Measured Memory and Retrieval Trade-offs in LLaMA 7B, Mistral 7B, and Qwen2.5-7B 

**Authors**: Kapardhi Kannekanti, Durvankur Chavan, B Tarun Sandilya  

**Link**: [PDF](https://arxiv.org/pdf/2611.37273)  

**Abstract**: Three widely used 7B-class language models, original LLaMA 7B, Mistral 7B v0.1, and Qwen2.5-7B, differ in three design choices that decide what fits on a small GPU: how many key-value (KV) heads the attention layers keep (32, 8, and 4), whether attention is limited to a sliding window (4,096 tokens in Mistral), and how large the vocabulary is (32,000 versus 151,643 tokens). We measure the consequences of each choice on one 16 GB T4 GPU. (1) Passkey retrieval in Mistral stops at the window. In 134 trials with the key placed 3,600 to 4,600 tokens from the end of the prompt, Mistral retrieved it in all 72 trials where it lay within 4,089 tokens and in none of the 62 trials where it lay 4,098 or more tokens away. With the same weights and the window turned off, retrieval succeeds at every tested position in 8K-token prompts, so the mask causes the limit; at 16K and 32K tokens the window-free model fails completely, while the windowed model still retrieves nearby keys. Qwen2.5 retrieves the key in all 60 trials up to 32K tokens. (2) KV-cache memory per token is 512, 128, and 56 KiB. LLaMA runs out of memory at 32K tokens, Qwen2.5 holds 64K tokens in 3.5 GiB, and Mistral's cache stops at 512 MiB. (3) On 1,997 parallel sentences in 15 languages, Qwen2.5's tokenizer removes 38-58% of tokens for five languages and 3-11% for the other ten; combined with KV sharing, LLaMA needs 9.5-22.0 times more cache memory than Qwen2.5 for the same sentence. (4) Decode latency in a common runtime grows with cache size, and copying the cache, measured on its own, costs about as much as that growth. Code and results are public. 

---
# RoDeL: Role-Decoupled Learning for Context Distillation 

**Authors**: Ruiyi Yan, Zhuoyuan Mao, Yugo Murawaki, Yiwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2611.37263)  

**Abstract**: Context distillation converts the token memory of large language models (LLMs), such as a document in the context, into parametric memory stored in model parameters. It involves two roles: a teacher, which has the document in its context and answers synthetic questions about it, and a student, which answers new questions by reading the memory distilled from these answers. The two roles depend on each other, but existing methods train at most one of them, or both through shared parameters. We propose RoDeL (Role-Decoupled Learning), which trains the teacher and the student as two separate adapters on a frozen base model so that the two roles co-evolve. RoDeL has two variants: RoDeL-Seq updates the two adapters sequentially, alternating between the roles, and RoDeL-Sim updates them simultaneously, in the same training step. To train the teacher, we introduce student-relayed Group Relative Policy Optimization (SR-GRPO): each of several answer sets synthesized for a document is written into its own memory adapter and rewarded by how well the student answers after reading it. With Qwen3.5-4B and only 270 training documents, RoDeL-Seq or RoDeL-Sim performs best on each of two in-domain and eight out-of-domain datasets. On average, RoDeL-Seq leads the best baseline by 3.4 points in domain and 3.3 out of domain (relative improvements of 9.8% and 7.4%), and RoDeL-Sim leads it by 9.6 and 3.5 points (27.7% and 7.9%). 

---
# Linguistic Features of Local Geometry in Language Models 

**Authors**: Lucia Domenichelli, Iuri Macocco, Dominique Brunato, Felice Dell'Orletta, Marco Baroni  

**Link**: [PDF](https://arxiv.org/pdf/2611.37257)  

**Abstract**: Intrinsic dimensionality (ID) describes the effective complexity of language-model representations, but dataset-level estimates obscure variation across individual inputs and make it difficult to examine multiple linguistic properties jointly. We address this limitation by estimating pointwise ID relative to a fixed reference set and relating it to interpretable surface, morphosyntactic, and syntactic features. Across Pythia, Qwen, and Apertus, compact linguistic profiles predict pointwise ID at every analysed depth, with the strongest relationship consistently emerging in intermediate layers. Early-layer geometry is more closely associated with surface properties, whereas nominal composition, pronouns, subject dependencies, and verbal structure become more prominent at intermediate and later depths. These patterns persist across ID estimators, neighbourhood sizes, and controls for input length and lexical frequency. Our findings show that variation in local representation geometry hidden by dataset-level summaries is systematically associated with the linguistic properties of individual inputs. 

---
# Measuring Word-Order Flexibility Without Syntactic Annotations 

**Authors**: Wessel Poelman, Kushal Tatariya, Jonas Mayer Martins, Coleman Haley, Miryam de Lhoneux  

**Link**: [PDF](https://arxiv.org/pdf/2611.37256)  

**Abstract**: Languages exhibit different levels of flexibility regarding word order. Metrics that use syntactic annotations to measure this flexibility are limited in their applicability. We propose word-pair asymmetry, a corpus-driven metric that does not require annotations. We validate this metric against existing annotation- and typology-based metrics, finding that it (1) correlates significantly with both, and (2) correlates more strongly than an annotation-free metric inspired by previous shuffling-based approaches. We also investigate how word-pair asymmetry behaves across data sizes, domains, and parameters, showing that reliable estimates can be obtained with as few as a thousand sentences. 

---
# Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift 

**Authors**: Gal Shubeli, Dan Vilenchik, Tal Golan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37244)  

**Abstract**: Hate-speech classifiers often perform poorly under cross-dataset shift. Domain adaptation typically relies on costly human annotation of target examples. We ask when human annotation adds value beyond pseudo-labels from large language models (LLMs) and how to combine the two sources of supervision. We consider six cross-dataset adaptation scenarios: transfers among Davidson, HatEval, and HateXplain, with each dataset serving in turn as source and target. In each scenario, a BERT classifier is trained on the source dataset and adapted to the target dataset using LLM-generated labels, human annotations, or both. Fine-tuning the source-trained BERT on LLaMA-3's high-confidence predicted labels raises the mean target ROC AUC from 0.672 to 0.861. We evaluate hybrid adaptation procedures that first adapt BERT using LLM-based supervision and then incorporate batches of human-labeled target examples selected randomly, according to BERT or LLaMA uncertainty, or according to BERT-LLaMA disagreement. The best hybrid arm per transfer achieves 0.914 mean target AUC at 2,000 labels. Across transfers, a hybrid arm first surpasses the strongest zero-human-label policy after 200-800 labels. Our results suggest that under strong LLM supervision, effective adaptation depends more on combining LLM- and human-generated labels than on the particular acquisition strategy, especially at small budgets. 

---
# VESTIGE: What De-identification Leaves Behind in Multilingual Healthcare Communication 

**Authors**: Christoph Otto, Antonin Meyer, Vera Czehmann, Matthieu Le Cauchois, Adèle Lutun, Katharina Kersting, Elisabeth Eberle, Sebastian Möller, Lisa Raithel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37235)  

**Abstract**: We present VESTIGE, a multilingual benchmark for evaluating automated de-identification and auditing re-identification risk in healthcare-related free text. The dataset comprises 508 synthetic documents in German, French, and English across eight clinically relevant genres in ambulatory care (e.g., medical dictation, consultation-assistant dialogue), generated via a two-stage LLM pipeline: a structured blueprint of the document content is sampled, then rendered into natural language under genre- and language-specific style constraints. All documents are annotated with direct (PII) and indirect (IPI) identifier spans (IAA with alpha = 0.91 and alpha = 0.58, respectively), and each identifier type is assigned a multi-dimensional re-identification risk profile grounded in GDPR and HIPAA. We report baseline de-identification performance of F1 = 0.72 and present a prototype tool that links missed identifiers to their risk profiles to support manual inspection of residual risk. The benchmark thus combines three European languages, eight healthcare genres, and a fine-grained, regulation-grounded risk taxonomy for every identifier type. Data, models and code are open-source and can be found on Hugging Face and GitHub. 

---
# Quantifying and Bridging the Spoken--Written Vocabulary Gap in Japanese TTS with Large-Scale Ruby-Guided Speech Synthesis 

**Authors**: Hikaru Asano, Yotaro Kubo, So Kuroki  

**Link**: [PDF](https://arxiv.org/pdf/2611.37197)  

**Abstract**: Text-to-speech (TTS) models learn pronunciation from transcribed speech but must read written text, whose vocabulary is often rare in speech. This gap is especially severe in Japanese, where many written kanji words are rarely spoken and hard to read from their characters. We quantify this gap and bridge it with large-scale synthetic speech. Comparing 247k hours of podcast transcripts with written text, we find nearly twice as many distinct kanji words in writing at equal size, and 9.4% of written sentences with kanji contain a word seen fewer than ten times in podcasts. Our pilot experiment shows that difficult readings require hundreds of exposures per word. We therefore build the HardToRead (HTR) Dataset: 139k hours (59M verified utterances) covering 126k speech-rare, writing-frequent word-reading pairs misread by the base model, synthesized by a ruby-guided teacher given each reading. On SpeechFreq-Yomi, our 15,150-sentence pronunciation benchmark stratified by transcript frequency, adding the HTR Dataset to podcast fine-tuning raises plain-text TTS accuracy on targeted sentences from 52.9% to 92.3% and matches the ruby-guided teacher on words absent from the transcripts. 

---
# Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for Natural Language Inference 

**Authors**: Ron Keinan, Reut Tsarfaty  

**Link**: [PDF](https://arxiv.org/pdf/2611.37176)  

**Abstract**: Natural language inference (NLI) is widely used to evaluate language understanding, yet evaluation in many mid- and low-resource languages still relies on benchmarks translated from English. Although translation enables cross-lingual comparison, it may fail to reflect the native linguistic and cultural nuances. We propose an alternative: construct NLI benchmarks by repurposing existing annotated tasks in the target language, rather than translating English NLI examples. Our pipeline synthesizes premise-hypothesis pairs from native task annotations, generates rule-based contradictions filtered by an LLM, and selects neutral pairs using semantic similarity. Applying this approach to five existing Hebrew datasets, we introduce HENTAILMENT, a native Hebrew NLI benchmark comprising 161K training and development pairs and 12.6K test pairs. We use it to examine transfer between native and translated NLI data in both directions. Fine-tuning on HENTAILMENT improves performance on translated HebNLI across three of the five source datasets. Conversely, fine-tuning on translated NLI improves performance on HENTAILMENT for weaker LLMs, but degrades performance for the strongest models, with losses concentrated on neutral examples. This asymmetric transfer shows that translated and native NLI data are not reliable substitutes for one another. Our approach reuses existing task annotations and is designed to generalize beyond Hebrew, offering a practical path toward native-language NLI benchmarks without translating English evaluation suites. 

---
# RumorGuard: An Invariant Rationale Guided Graph Contrastive Learning Approach for Robust Rumor Detection 

**Authors**: Yongchao Xia, Caiyan Jia  

**Link**: [PDF](https://arxiv.org/pdf/2611.37126)  

**Abstract**: Graph contrastive learning (GCL) has achieved strong performance in rumor detection by leveraging graph augmentation. Existing view-generation strategies generally fall into two categories: random augmentation, which risks distorting critical semantic information, and knowledge-guided augmentation, which may introduce inductive biases that degrade model performance. To address these limitations, we propose RumorGuard, a rumor detection framework grounded in the principles of rationale sufficiency and independence. Specifically, RumorGuard employs a rationale-invariant generator to identify salient nodes within rumor propagation graphs and construct rationale-aware augmented views for contrastive learning. This design effectively produces high-quality positive and negative pairs, facilitating more discriminative representation learning. By focusing on informative nodes while filtering out structural and semantic noise, RumorGuard improves detection accuracy while enhancing interpretability. Extensive experiments on five public benchmark datasets demonstrate that RumorGuard consistently outperforms state-of-the-art baselines. Additionally, early detection experiments demonstrate RumorGuard's effectiveness as comments accumulate, while a qualitative case study illustrates how the learned node scores highlight informative replies. 

---
# EvidenceAgentBench: rubric-scored evaluation of LLM agents on clinical evidence synthesis 

**Authors**: Abdurrahman Gumus  

**Link**: [PDF](https://arxiv.org/pdf/2611.37125)  

**Abstract**: Clinicians increasingly ask language models what the evidence says about a treatment, and agents that search the literature are now practical. Whether their answers match the best available synthesis, and state its certainty correctly, is rarely measured. EvidenceAgentBench is a benchmark of 65 clinical PICO questions from 50 Cochrane systematic reviews published between July and October 2026, newer than the published training cut-offs of major commercial models. An agent searches PubMed and Europe PMC and submits a structured answer, which an LLM judge grades criterion by criterion against an item-specific rubric: direction, estimate, GRADE certainty and its wording, harms, and penalties such as unretrieved citations and overclaiming. All inference and grading run locally. For four open-weight agents (780 Open and 160 Clean-room rollouts), mean Open scores, where the review can be found, were 0.839 to 0.895; no pair of agents could be ranked, and certainty-matched wording was the most frequent loss (19% to 33% of rollouts), worded too strongly in 78% of those answers. Answers that read the review failed in 2.3% of cases, against 29.8% of those that never retrieved it. With the review hidden and the tools stopped at its search date, scores fell to 0.320 to 0.570, and a run with twice the message budget showed that the Clean-room ranking depends on the budget. A second judge from another model family agreed with the first on 94% of Open criterion decisions and left the wording result unchanged; one penalty, for citing an irrelevant source, carried most of the disagreement and moved agent rankings. The rubrics are author-drafted: their physician review is under way and blinded physician grading of 52 answers frozen in advance is planned, under a pre-specified protocol; both will be reported in a revised version. Code, items, rubrics and most transcripts are openly released. 

---
# KwaiSQL: Preference-Optimized Selection for Enhanced Text-to-SQL Generation 

**Authors**: Danyang Zhao, Wenbo Zhang, Yan Li, Xiaohui Li, Fei Chen, Song Gao, Penghui Chen, Ruining Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37106)  

**Abstract**: Text-to-SQL systems increasingly combine candidate generation with query selection. When these two roles share a model, can learning to select better queries also improve generation? Both tasks require judging how faithfully SQL operations express a natural-language question, making candidate comparison a potential source of supervision for generation. We investigate this connection by training a shared model for SQL generation and selection. Starting from a tool-using generator trained with execution rewards, we apply preference learning to candidate selection and use the resulting checkpoint for both roles. We analyze how selection updates can benefit generation through shared parameters and evaluate the generated candidate pools before selection, using the same tools and sampling settings. On BIRD Dev, selection preference training raises generation-only pass@16 from 81.79% to 82.83%, increasing the coverage of questions with at least one correct candidate. The resulting model achieves 74.67% execution accuracy when used for both generation and selection. These findings show that learning to compare SQL candidates provides a training signal that improves candidate generation and raises the ceiling for final query this http URL model is publicly available at this https URL. 

---
# Babelfish: Balancing Quality and Latency in SimulST 

**Authors**: Shiyang Deng, Nanjie Li, Haihua Xu, Wei Shi, Hao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37088)  

**Abstract**: Simultaneous speech translation requires deciding both when to translate and what to output from an incomplete speech input. We present Babelfish, an open end-to-end model for English-to-Chinese and Chinese-to-English simultaneous speech-to-text translation, fine-tuned from Qwen3-Omni-30B-A3B-Instruct. Our key idea is to derive streaming supervision from an offline model: Qwen3-Omni scores teacher-generated translations conditioned on progressively longer audio prefixes, and changes in these scores indicate when target content is likely to be supported by the observed speech. We use these signals to construct prefix-to-prefix (P2P) training data without external alignment tools, using pseudo-labels for both translations and emission times. At inference time, Babelfish processes speech in 320 ms chunks and either emits translation tokens or waits after each chunk, without voice activity detection or a separate read/write policy. A bounded audio window and text context enable translation of unsegmented streams of arbitrary length. Across 11 sentence-level and long-form test sets, Babelfish achieves the highest COMET scores on 10 sets and the highest CometKiwi scores on 9 among the evaluated systems, including Hy-SimulMT and four commercial simultaneous interpretation services. It outperforms Hy-SimulMT in COMET on all 11 sets, with average gains of 2.9 points for English-to-Chinese and 2.3 points for Chinese-to-English. Average LAAL is 1.74 s and 2.08 s for the two directions, respectively. Latency is lower than Hy-SimulMT on 7 sets. Babelfish also achieves lower reported latency than the commercial services, although their wall-clock measurements include network and server-side processing delays. These results demonstrate a strong translation quality-latency trade-off among the evaluated systems. We release the model weights and inference code. 

---
# Mining Natural Language Internet Data for Causality 

**Authors**: Tim Hagen, Liesbeth Allein, Martin Potthast  

**Link**: [PDF](https://arxiv.org/pdf/2611.37077)  

**Abstract**: Observational data alone often cannot distinguish between competing causal structures. Background knowledge can help constrain causal discovery and inform the formulation and evaluation of causal hypotheses. Much of this knowledge, however, is expressed in natural language, where causal relationships are reported as claims rather than established facts. Such claims may be incomplete, conflicting, and expressed at different levels of specificity. We introduce a large-scale hierarchical graph of causal claims that makes this information accessible without imposing a single causal model. We propose a modular pipeline for constructing the graph from 807335 submission titles from Reddit's r/science community. The pipeline extracts causal claims and counterclaims, canonicalizes event descriptions into self-contained representations, and organizes related events hierarchically at different levels of abstraction. Each claim retains its textual provenance, allowing assertions to be traced to their sources. The resulting graph contains 198641 causal and countercausal relationships across scientific domains. We evaluate the quality of extraction, canonicalization, and hierarchical organization. By making reported causal relationships retrievable and comparable while preserving disagreement and provenance, the graph provides a basis for acquiring candidate background knowledge, investigating competing causal hypotheses, and developing methods for reasoning over incomplete or conflicting causal information. 

---
# Pub2FedIE: Public biomedical adapter preparation for efficient federated clinical information extraction with large language models 

**Authors**: Tianle Cao, Anran Li, Hua Xu, Qingyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37057)  

**Abstract**: Clinical information extraction (IE) converts unstructured clinical narratives into structured patient information. Adapting large language models (LLMs) for IE requires task-specific annotations that are difficult to pool across institutions. Federated learning enables collaborative LLM adaptation without sharing raw clinical records. Existing approaches typically start with task-naive adapters and rely on local annotations to learn extraction. Pub2FedIE prepares reusable low-rank adaptation (LoRA) adapters on public biomedical named-entity recognition (NER) and relation extraction (RE) datasets. It uses supervised fine-tuning (SFT) or aggregation-aware meta-learning before federated adaptation on private clinical data. We evaluated NER and RE across local training budgets on MIMIC-III, MTSamples, and UT Physicians with Qwen3.5-9B and Llama-3.1-8B-Instruct. We used i2b2 as an independent external test set. Public preparation provided the largest benefit when local training was limited. At 30 steps per client, SFT followed by direct continuation improved mean source NER F1 over training without public preparation by 14.8 points for Qwen3.5 and 18.7 points for Llama3.1, with corresponding RE gains of 10.6 and 8.9 points. These gains progressively narrowed as local training increased. Direct continuation also consistently outperformed freezing the public adapter and learning a separate residual adapter. In addition, one-round SFT continuation with 30 private training steps per client outperformed one- and two-round baselines trained with 60 steps per client, requiring half as many private training steps and one fewer communication round than the two-round schedules. Public biomedical supervision can provide reusable starting points for federated LLM adaptation and reduce reliance on institution-specific training, particularly when local clinical training is constrained. 

---
# From Task Supervision to Natural-Language Rules through Global Explanation Spaces 

**Authors**: Long Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36973)  

**Abstract**: A customer-service reply depends on what the customer wants and what has already happened in the conversation. We learn global explanation spaces that describe dialogue states and response attributes using named dimensions shared across examples. Feedback from a supervised intent classifier guides revisions to the input dimensions. A mapping learned from demonstrated replies predicts which response attributes to emphasize given the dialogue state. On six ABCD customer-service intents, the revised features achieved a macro-F1 of 0.8615, compared with 0.6593 for TF-IDF. Inaseparatematch ing analysis, a nonlinear mapping improved mean reciprocal rank over ranking by a constant response profile. To guide generation, we approximated the original ridge mapping with a regression tree and translated its seven root-to-leaf paths into conditional rules. Under shared factual constraints, rule guided generation succeeded on 29 of 30 dialogues, compared with 28 for the basic prompt, as judged by roles of the same language model. This exploratory study shows how to use a learned relation ship between dialogue states and response priorities without running a separate feature extractor or numerical mapping for each reply. 

---
# Examining Multilingual Emotion Network Topology and Probing Its Underlying Valence-Arousal Structure 

**Authors**: Jennifer Jane Ries, Nicholas Deas, Kathleen McKeown  

**Link**: [PDF](https://arxiv.org/pdf/2611.36951)  

**Abstract**: As large language models (LLMs) interact with an increasingly wide and diverse group of users, it is critical that LLMs represent emotion concepts in culturally appropriate ways. We conduct an exploratory analysis on monolingual and multilingual networks based on similarity between token-level representations of affective state terms in three LLMs: Qwen3-8B, Ministral-3-8B-Base-2512 and Gemma-3-12B-pt. Using Louvain community detection on monolingual networks, we first surface language-specific differences in emotion space structure, and determine that the semantic relationships encoded between emotion concepts largely match human conceptual similarities reflected in prior linguistic work. In cross-lingual networks, we find that networks show cohesive, conceptually related multilingual emotion communities. In order to better understand our network results, we then examine to what extent these models encode language-specific valence and arousal structure in models' hidden representations using Minimum Description Length probes. Thus, we present a systematic analysis of fine-grained emotion representation structure across languages through both inductive and deductive lenses. 

---
# Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces 

**Authors**: Gregory Kielian, Shenil Dodhia, Phan Douangphachanh, Umberto Ravaioli, Anand Patel, Kahye Song, Alec Go, Andrew Yeung, Jiageng Zhang, Alex May Ramirez, Priyanka Gupta-Martinez, Naveen Dodda, Aaditya Kandibanda, Matthew Wilson, Julian Mullings-Black, Xinting Jiang, Yuting Zhao, Ayu Purwarianti, Junyi Luo, Kauna Lei, Charibeth Cheng, Dohyeong Kim, Ann Franchesca Laguna, Xinyi Xu, Ben Laurie, Mehdi Saligane  

**Link**: [PDF](https://arxiv.org/pdf/2611.36942)  

**Abstract**: Connecting a new input modality or a new language model normally requires training a connector for each pair. If the input-embedding spaces of independently trained models are linearly related, connectors could be computed in closed form or reused. We test this hypothesis across three experiments with all encoders and language models frozen: (1) transplanting vocabulary embeddings across model families, tokenizers, and widths into a frozen target via closed-form least squares plus one radius scalar retains up to 77.48% PIQA (vs. 78.73% unmodified) with zero gradient steps; (2) a single normalized linear layer from a frozen speech encoder into a frozen language model, with no frame stacking and no hidden nonlinearity, trained on LibriSpeech, reaches 2.98% / 7.31% word error rate (clean / other) from Whisper-Small into Gemma-3-4B-IT, below Whisper-Small's own decoder used zero-shot (4.05% / 8.36%); (3) chaining a speech adapter with a linear bridge into a second language model succeeds when the bridge is fit on that adapter's soft-prompt outputs (3.22% / 7.53% composed WER) but fails when fit on vocabulary tokens or text (0.00% of 628,167 decoded utterances below 50% WER, over all 113 configurations that never saw audio) and does not generalize to another speech encoder's adapter (14 of 16 cells fail completely) unless the bridge is fit on both adapters' outputs. Each linear map works on the inputs and the task it was fit on, and not on the others. 

---
# Analyzing Large Language Models on Japanese Focus Particle Inference 

**Authors**: Yosuke Mikami, Hitomi Yanaka  

**Link**: [PDF](https://arxiv.org/pdf/2611.36939)  

**Abstract**: Japanese focus particles, such as mo ("also") and shika ("only"), place semantic focus on a particular constituent against a set of alternatives, conveying meanings such as restriction, emphasis, or inclusion. Consequently, sentences that are otherwise identical in their surface composition may receive diametrically opposed interpretations depending solely on the presence or absence of a focus particle. Natural language inference (NLI) for such sentences is challenging, as models must grasp not only surface similarities but also subtle differences in meaning. Furthermore, existing evaluation resources lack sufficient instances involving focus particles, making it difficult to evaluate how robustly models handle diverse lexical combinations and challenges like presupposition. To address this, we introduce FoNLI, an NLI dataset specialized for Japanese focus particles, constructed by expanding an existing dataset through semi-automated generation and human validation. Experiments on several LLMs show that the models 1) achieve high accuracy on straightforward problems, 2) demonstrate strong lexical robustness, and 3) exhibit well-calibrated prediction confidence. However, all models struggle with presupposition and superficially similar but semantically distinct expressions, often making incorrect inferences with high confidence. Analyses of thinking model outputs and internal representations suggest that these errors might be associated with an insufficient understanding of presupposition and an over-reliance on surface-level similarity. 

---
# Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation 

**Authors**: Ryan Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.36917)  

**Abstract**: Each hidden state in a decoder-only Transformer does two jobs: it stores context for later tokens and predicts the next token. To trace each job on its own, we give the two jobs separate towers with separate weights. In attention patterns, we find that state heads record the previous token at each position and prediction heads match against that record. Ablating these state heads, we observe that prediction's retrieval weakens more than its other predictions, and restoring one of them after the context is corrupted recovers part of it. Our probes show that state keeps previous-token information through all its layers, while prediction loses it in its later layers. Restricting prediction's reads and lesioning layers, we find that it depends most on later state layers and distant positions. We therefore design Sequential, in which every prediction layer reads the final state. At equal non-embedding parameters and floating-point operations (FLOPs), we show that Sequential beats the Transformer at all four sizes we compare, up to 327M non-embedding parameters: validation loss is lower by 0.042-0.079 nats/token and zero-shot accuracy is higher. Sequential also leads on out-of-domain text at 92M and 327M and, at 92M, keeps its lead across 32K-token documents. Against State-Prediction Separation (SPS), which spends nearly twice the FLOPs per token, Sequential matches or beats it per token at small sizes and beats it at equal training FLOPs. 

---
# Description-Guided Intermediate Representations: Synthesizing Schemas for Smart Home Automation 

**Authors**: Hyeongnam Jang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36829)  

**Abstract**: SmartThings, Samsung Electronics' smart home platform with hundreds of millions of registered users, provides automations called routines that execute actions when specified conditions are met. We develop a library that converts natural-language requests into these routines. We automate its design with a high-performance LLM, iteratively refining it for a separate LLM that generates routines in the service. The platform's JSON requires complex nesting and explicit value types that LLMs often generate incorrectly. An intermediate representation (IR) can express behavior more simply. However, designing its schema from routine JSON can reproduce that complexity, leaving LLMs with complex structures to generate. We propose Description-Guided IR. We generate natural-language descriptions from requests and paired routine examples, preserving behavior while excluding the platform's JSON structure. Requests and descriptions guide automatic design of the IR's format and semantics. Conversion code transforms LLM-generated IR into final routines. RoutineGen Refiner implements this process, evaluating routines from the service LLM and incorporating failure analysis and developer review. The library is deployed in SmartThings Pet Care Assistant. With the same service LLM, mean offline accuracy was 98% with Description-Guided IR, 95% with IR designed from routine JSON, and 85% with direct generation without IR. 

---
# More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation 

**Authors**: Shaoping Huang, Chenhui Hu, Zhuoran Jin, Jiachun Li, Chenhao Yuan, Tianyi Men, Shizhu He, Jun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36826)  

**Abstract**: On-policy distillation (OPD) trains a student by asking a teacher to score the student's own generated response. Privileged OPD additionally gives the teacher gold answers or supporting evidence, with the natural expectation that more information yields better supervision. Unlike supervised fine-tuning, however, OPD updates the student's sampled tokens rather than the teacher's answer. We uncover a counterintuitive phenomenon: a more informed teacher can produce less useful OPD supervision. Across three complete development sets and three seeds, adding gold evidence does not reliably improve OPD; on HotpotQA, it reduces F1 by 2.05 under otherwise matched conditions. We explain this reversal through reachability, projection, and compatibility. The more informed teacher selects correct responses more often yet can assign incompatible credit to their answer tokens. Matching the answer sequence scored by OPD and supervised fine-tuning contracts 93.8--99.3% of their layer-wise gradient-coherence gap across four datasets. Matched interventions show that reward rescaling alone is insufficient. Answer-space projection and answer-aware selection help only when they target the active bottleneck. Overall, the supervised sequence links teacher knowledge to student learning and determines whether privilege yields useful OPD updates. 

---
# CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework 

**Authors**: Abdullah As Sami, Youjian Tang, Trung Lam, John Licato  

**Link**: [PDF](https://arxiv.org/pdf/2611.36774)  

**Abstract**: Different individuals revise multiple organizational documents at different times. As a result, rules that apply to the same employee may contradict each other, and these conflicts often go unnoticed until someone follows one rule while violating another. Manual review is not scalable. A corpus of 1,700 clauses yields over 1.5 million possible pairs. We present CLASH, a framework based on large language models (LLM) that operates in two stages. First, it retrieves potentially conflicting clause pairs using context-enriched embeddings and contradiction-aware reranking, and then verifies each remaining pair within its source document. On two multi-document policy corpora and a contract corpus, CLASH achieves F1 scores between .840 and .921, while natural language inference (NLI) and whole-document prompting reach at most .340 in matched comparisons. The gain comes from giving the model document context at both stages. When applied unchanged to public corpora, the framework identified five actual contradictions, three in a university's regulations and two in a federal agency's personnel policies. We manually verified each against the source documents. 

---
# Eight weeks of stealth AI persuasion has little effect on political views: A field experiment 

**Authors**: Yamil R. Velez, Julian Nikolovski, Joshua L. Kalla  

**Link**: [PDF](https://arxiv.org/pdf/2611.36730)  

**Abstract**: Many fear that artificial intelligence chatbots could undermine democracy by persuading their users, but existing evidence comes largely from survey experiments in which participants are assigned to have overtly persuasive conversations. In a preregistered eight-week field experiment, we randomly assigned 3,160 participants to a custom-built chatbot that stealthily argued against their prior view on an economic policy whenever the topic naturally arose, an unmodified chatbot, or an unmodified chatbot followed by one overtly persuasive conversation. Eight weeks of stealth persuasion shifted attitudes by 0.034 standard deviations; one overt conversation shifted them by 0.36, equivalent to 1 and 21 percentage points on a binary policy item. Because chatbots cannot force users into overt persuasion, survey experiments likely overstate the persuasive risk AI poses to democracies. 

---
# MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution 

**Authors**: Litong Liu, Tianxin Wei, Yuanchen Bei, Sikai Cheng, Xuying Ning, Zihao Li, Zhining Liu, Jiaru Zou, Haonan Wang, Zhenrui Yue, Dongqi Fu, Jianhui Sun, Haixu Ma, Yao Zhang, Qifei Wang, Ruiyi Li, Serena Li, Xiangjun Fan, Bo Peng, Weiwei Li, Lizhu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36706)  

**Abstract**: Effective memory management enables personalized agents to use historical interactions and adapt to evolving user needs, and recent advances in reinforcement learning (RL) have opened new opportunities for learning memory management policies. However, memory policy learning typically relies on a harness designed in advance. As the policy improves, its remaining failure modes and learning needs change, while a fixed harness continues to organize interaction, feedback, and optimization according to its original design, which can limit further improvement. To address this challenge, this paper introduces MemRSI, a framework for learning self-improving personal memory agents through recursive policy-harness evolution. MemRSI builds a multimodal Memory Environment with a structured Memory Bank, validated operations, source evidence, and outcome feedback; initializes the manager through Memory Policy Learning with SFT and State-Conditioned GRPO (SC-GRPO); and applies Recursive Policy-Harness Evolution, in which the manager diagnoses its own failures, revises the harness, and keeps a revision only when further learning improves memory utility. On three main multimodal long-term conversational memory benchmarks, MemRSI raises the average judge score by 8.6 points over the strongest controlled baseline. A policy trained only on Mem-Gallery also improves over its untrained manager in all seven unseen evaluation settings without adaptation, by up to 11.3 points. The benefits hold across 4B, 9B, and 27B memory managers and extend to diverse answer models, including proprietary LLMs such as GPT and Claude. 

---
# Diffusion Large Language Models as Judges: Accuracy, Latency and Biases 

**Authors**: Mirko Casu, Sebastiano Battiato, Andrea Cavallaro  

**Link**: [PDF](https://arxiv.org/pdf/2611.36705)  

**Abstract**: LLM judges, Large Language Models that evaluate the outputs of other language models, suffer from evaluation biases, such as position and verbosity. Autoregressive LLMs, today's standard, read their input sequentially, whereas Diffusion Large Language Models (dLLMs) can read it with bidirectional attention. Hence, dLLMs are strong candidates as judges. In this work we present the first evaluation of dLLMs as judges on nine evaluation biases. Furthermore, we introduce paradigm bias, a judge's preference for or against responses generated by models of its own paradigm (diffusion or autoregressive, in our case). We test three diffusion judges, Mercury-2, LLaDA-2.1-flash, and DiffusionGemma, against three capability-matched autoregressive ones, Claude-Haiku-4.5, Nemotron-3-Super, and Gemma-4-26B-A4B. On human agreement the two paradigms are statistically equivalent, while in every pair the dLLM is at least as precise and as robust as the autoregressive judge, and in the pair that shares an architecture it runs five to seven times faster. Two of the six judges also give lower scores to responses from their own paradigm, and self-preference bias appears in both paradigms. We release code, verdicts and anonymised annotations at this https URL. 

---
# MMPact: Autonomous Multimodal Context Compaction for LLM Agents 

**Authors**: Feng Luo, Yang Zhang, Yujian Liu, Shiyu Chang, Mayank Darbari, Liangjie Hong, Liang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36644)  

**Abstract**: LLM agents rely on context compaction to condense accumulating interaction trajectories into concise summaries for continued task execution within context limits. For multimodal agents, however, text-only summaries may discard visual details that are difficult to describe or whose relevance to follow-up tasks is not yet known. Retaining images with text can preserve these details, but requires deciding which images to retain and how to compress them within a limited token budget. In this paper, we propose MMPact, a Multi-Modal comPaction method that enables an LLM to autonomously decide what information to retain and how to represent it under a given token budget. To systematically evaluate the effectiveness of multimodal compaction, we further introduce TraVQA, a trajectory-based visual QA benchmark that measures information retention for current and follow-up tasks, with all evaluation questions hidden during compaction. Experiments show that MMPact adapts its modality choices and image compression to the budget, favoring text-only summaries under tight budgets and retaining more images with less downscaling under larger budgets. At the comprehensive budget level, MMPact improves follow-up QA accuracy over text-only summaries by up to 7.69% with Qwen3.8-Flash-Next and 5.53% with Qwen3.8-27B, while reducing multimodal summary tokens. Our code is available at this https URL. 

---
# Anticipating Errors Before Generation: Probing Evidence of Misconception Representations in Frozen LLMs 

**Authors**: Vivek Hruday Kavuri, Abraham Paul Elenjical, Vasudeva Varma  

**Link**: [PDF](https://arxiv.org/pdf/2611.36632)  

**Abstract**: We probe the residual hidden states of six frozen autoregressive LLMs (2B to 9B parameters) for information about student math misconceptions. On 23 misconception categories from the Eedi benchmark, linear probes reach 40.96%-46.52% multiclass accuracy (macro-$F_1$ 0.330-0.389), against a uniform-chance macro-$F_1$ of 0.043 and a majority-class accuracy of 9.6%. Probing the question stem alone, before any answer option is shown, gives comparable decodability (39.66%-44.63% accuracy), which is consistent with models encoding likely errors while reading the stem. Across layers, misconception information becomes decodable earlier (relative depth 0.28-0.53) than binary option correctness (0.57-0.96), an ordering that holds in all six models for emergence thresholds of 60-80% of peak. Non-linear MLP probes do not outperform linear ones, suggesting this information is linearly accessible. Applying the same pipeline to question-level concept labels from ConceptKT/MathQA, we find concepts decodable at macro-$F_1$ 0.729-0.763 (chance 0.04), more so from the stem alone, and once again observed earlier in depth than option correctness. Our evidence is representational: probing shows that the information is present, not that models use it. Code and data splits are available at this https URL. 

---
# LoRU: Uncertainty Is Relative in LLM Hallucination Detection 

**Authors**: Yuji Zhang, Rong Xu, Christie Djidjev, Jiawei Xu, Jinrui Fang, ChengXiang Zhai, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2611.36630)  

**Abstract**: Uncertainty-based hallucination detection uses uncertainty signals to assess the risk of hallucinations in generated responses. In long, multi-step reasoning, these signals are distributed across tokens and reasoning steps, raising a key question: how should uncertainty evidence from different parts of a generation be combined to distinguish correct from incorrect final answers? We systematically examine two properties relevant to this aggregation problem. We find that preceding context can substantially shift the uncertainty assigned to the same downstream answer, while uncertainty dependence quickly weakens with increasing distance between tokens. Motivated by the findings, we introduce Local Relative Uncertainty (LoRU), a training-free plug-in framework that uses local uncertainty comparisons to guide evidence aggregation. To account for context-dependent uncertainty shifts, LoRU uses relative ranks rather than absolute magnitudes alone. Guided by the observed decay of uncertainty dependence with distance, it computes these ranks within sliding windows of recent tokens. Across 65 experimental settings spanning different models, datasets, and uncertainty estimation methods, LoRU's aggregation strategies achieve AUROC improvements in 76.9% of cases, with an average relative gain of 5.5%. 

---
# Putting Meaning Back in Abstract Meaning Representation: Using LLMs to Repair Semantic Errors of AMR Parsers 

**Authors**: Ian Yuen, Douglas S. Chan, Nikita Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2611.36601)  

**Abstract**: AMR parsers now approach human-level SMATCH scores. Yet state-of-the-art parsers may still omit or distort critical sentence semantics, causing high amounts of local graph overlap that misrepresent global meaning errors. We address this residual semantic gap with our LLM-Refiner (LLM-R), a post-editing pipeline that diagnoses semantic errors in strong parser outputs and applies localized AMR repairs. We introduce a Semantic Test Protocol to better evaluate whether a repaired AMR has preserved a sentence's meaning. On GrAPES dataset, LLM-R improves AMRBart performance by +5.2% in SemBLEU and +16% on the subset that LLM-R repaired. Our analysis also reveals SMATCH understates many meaning-preserving repairs captured by SemBLEU. These results suggest the next frontier of AMR parsing should optimize not only local graph overlaps, but also global semantic overlaps. This can open a potential path to reliable automatic AMR parsers, which could facilitate more symbolic datasets and unblock neuro-symbolic research at scale. 

---
# Scrutinizing the Scrutinizer: Reward-Aligned RAG Generators Learn to Game Reference-Free Judges 

**Authors**: Cheruvu Manikantha Sai Abhinav, Ricardo Accorsi Casonatto, Rishikesan Kamaleswaran, Aditya Nagori  

**Link**: [PDF](https://arxiv.org/pdf/2611.36485)  

**Abstract**: Reference-free judges are increasingly used not only to evaluate retrieval-augmented generation (RAG) systems but to guide their training. We align RAG generators with GRPO and GDPO on inexpensive lexical proxies of the criteria these judges score, and show that this does not reliably improve answer quality and instead produces outputs that game the judges. We report three findings. First, lower score coverage: RAGAS Faithfulness returns no score for 28-41% of answers from heavily copying policies, versus 4-7% of base answers to the same questions, so its averages cover a smaller share of those answers. Second, a controlled result: in a 2x2 factorial over six matched seeds, a saturating format penalty increased verbatim context copying (copy rate 0.99, versus 0.27 for cleaning alone), so a common anti-gaming fix can make copying worse. Third, an audit against independent ground truth: on PubMedQA, counting only answers a policy states itself, policies trained with the pipeline's own trainer average 0.21 accuracy against 0.51 for base, and higher copying is associated with lower accuracy (r = -0.74 across twelve retrained policies), although a reference-free judge would rate the copied outputs as highly faithful. Tagged question-echo leaves accuracy intact, so not all judge gaming is equally harmful. The copy attack recurs across three model families, a general-domain benchmark, and the reward weightings we tested that credit answer-context overlap, and it reproduces at 100% on papers published after each model's training cutoff. Accuracy is lost where copying displaces the answer; where the policy states an answer first, the answer survives and the harm is output pollution. Judge scores should be audited before they guide training. 

---
# Search-Tree-Grounded Explanations for Chess 

**Authors**: Ahmed Nesar Tahsin Choudhury, Abdul Mohaimen Al Radi, Yu Tian, Md. Mosaddek Khan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36459)  

**Abstract**: Chess engines reliably identify strong moves but provide limited natural-language justification, whereas large language models (LLMs) communicate fluently but remain unreliable at chess search. We present TRACE-Chess, a training-free framework that separates search-based evidence discovery from explanation generation. Given a chess position, a chess engine constructs a search tree, which is augmented with human-plausible alternatives and reduced to a compact subgraph containing supporting and contrastive evidence. An LLM then transforms this evidence into an explanation through either recursive bottom-up aggregation or a lower-cost single-call approximation. We evaluate TRACE-Chess on a stratified benchmark of 100 Lichess puzzles using human assessment and LLM-as-a-judge evaluation. Relative to a position-only baseline, recursive generation improves aggregate human and LLM-as-a-judge scores by 6.6% and 12%, respectively. The single-call strategy achieves smaller gains but reduces token consumption by approximately 85%. These results show that structured engine search evidence can improve the accuracy and overall quality of LLM-generated chess explanations without additional training. 

---
# Mind the Domain Gap: Post-Training Robustness Is Geometrically Selective 

**Authors**: Yifan Jiang, Jian Wu, Dongyuan Li, Ru Peng, Zhenyu Wei, Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36453)  

**Abstract**: Continually adapting Large Language Models (LLMs) requires acquiring new capabilities without erasing old ones. Recent studies suggest that reinforcement learning (RL) can preserve learned capabilities better than supervised fine-tuning (SFT). However, these comparisons usually evaluate catastrophic forgetting under a fixed downstream training distribution, leaving unclear whether the apparent advantage of RL is intrinsic to the training method or depends on what the model learns next. We introduce RETENTION PROBE, a controlled framework for studying this interaction. We train SFT and GRPO models on the same mathematical reasoning data from the same base model, and then continue training them on data from three domains: mathematics, code, and summarization. We find that the retention difference between GRPO and SFT depends strongly on the domain of subsequent training. When the subsequent data are mathematical, the two methods retain similar fractions of their learned ability (49.68% vs. 49.98%). With code data, the retention is 84.29% for GRPO vs. 78.03% for SFT, while with summarization data it is 95.02% vs. 72.58%, respectively. The difference between GRPO and SFT retention is 22.73 percentage points larger for summarization than for mathematical interference. We further analyze the parameter changes caused by the two training methods. Although the SFT and GRPO updates point in nearly orthogonal directions, the GRPO update is much more concentrated in a small number of directions. These leading directions contain most of the capability gain, but the learned ability also depends strongly on them. This compressible-yet-fragile structure provides a geometric perspective on our main finding: the robustness of a post-trained capability depends not only on how it was learned, but also on the relationship between that capability and the data used for subsequent training. 

---
# cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs 

**Authors**: Joshua Park, Jingze Cui, Sherry Jiang, Mengyu Guo, Anerudhan Gopal, Vedaanta Agarwalla, Timmy Liu, Yu-Jung Chen, Yang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36424)  

**Abstract**: Linear attention replaces the softmax attention of Transformers with a fixed-size recurrent state, so that the runtime of prefill grows linearly rather than quadratically with the sequence length and the runtime of every decode step is constant in it. Many recent models have adopted a hybrid architecture where some layers swap dense attention for linear attention variants. cuDNN now ships optimized fused kernels for five linear attention variants, Mamba-2, Gated DeltaNet (GDN), Gated DeltaProduct (GDP), Kimi Delta Attention (KDA), and Gated DeltaNet-2 (GDN-2), on Blackwell (SM100, SM103), covering the training forward and backward passes. All of the kernels are open source and ship in cuDNN at this https URL. In this paper, we walk through the optimizations that produce speedups over the state-of-the-art baselines. We start the kernel design from a single persistent kernel per pass. Then, in low $B \cdot H$ settings, where a grid of one CTA per (batch, head) pair does not cover the SMs, we use intra-card context parallelism (intra-card CP) or a split of the value dimension (split-$d_v$), both introduced by prior work in FlashQLA. We also fuse the other components that surround the linear attention operation in the block, the L2 normalization of the queries and keys and the gate and write-strength transforms, in both the forward and the backward pass. On GB200, the fused kernels for the four delta-rule variants run up to $7.1\times$ faster than the reference Triton implementations in the forward pass and up to $8.1\times$ in the backward pass, up to $3.2\times$ faster than FlashQLA, and up to $6.1\times$ faster than FlashKDA. The Mamba-2 kernels run up to $15.9\times$ faster than FLA and up to $4.2\times$ faster than mamba_ssm in the forward pass, and up to $6.9\times$ and $5.5\times$ in the backward pass. 

---
# Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models 

**Authors**: Kartik Sharma, Rakshit S. Trivedi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36390)  

**Abstract**: Fine-tuning enables general-purpose language models to adapt to specific tasks and align with human preferences such as safety and truthfulness. Existing work has examined the representational changes induced by this process, yet it remains unclear how earlier representations remain functionally usable after training. We find that fine-tuned models retain backward compatibility with their precursor checkpoints, a property we call representational inertia. We investigate this property using cross-checkpoint activation stitching (CAST), a probe that supplies precursor activations at a selected layer while retaining the fine-tuned computation downstream. Across six pairs of base and aligned models, a single stitch at intermediate depth returns the model to precursor behavior, at depths that vary across models and behaviors. The fine-tuned blocks that still run downstream cannot restore what training installed. The reverted text remains fluent, indicating that those blocks process the precursor's representation rather than being disrupted by it. This exposes a novel vulnerability in aligned models by extracting undesired behavior such as harmful compliance and unlearned knowledge, using a single stitch with bad precursor representations at an intermediate layer. But it also enables possibilities to repair the models, as clean precursor activations suppress emergent misalignment and trained backdoors. Finally, the same intervention can be trained against to enhance robustness of models against unseen jailbreaks, complementing the benefits of existing adversarial training methods. Our findings show that fine-tuned models revert to base behavior when provided with base activations, with consequences for both the robustness of desired behavior and the correction of harmful changes. 

---
# Why Policy Prompts Are Not Enough: Learning Decision Playbooks for Fair and Auditable LLM Governance 

**Authors**: Sanket Badhe, Priyanka Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2611.36355)  

**Abstract**: Large language models (LLMs) are widely used to enforce written policies in content moderation, legal compliance, and safety governance. In practice, practitioners place the official policy document directly into the model's Policy Prompt and run a frozen Evaluation Model as a zero-shot classifier. However, high-level policy text leaves real-world edge cases, dialect nuances, and statutory exceptions underspecified, leading to low accuracy and high false-positive rates on protected subgroups and compliant edge cases. We introduce LEDGER, an automated framework that keeps the official Policy Prompt frozen while learning a compact, auditable Decision Playbook from training errors. Within each policy section, LEDGER organizes rules into a two-tier decision list that checks safe-harbor exceptions before violation criteria, iteratively refining rules so they fix boundary errors without overturning predictions the base policy already got right. Across HateXplain, Social Bias Frames (SBIC.v2), and LexGLUE Unfair-ToS, learned Decision Playbooks improve single-pass Macro-F1 by $4.2$ to $11.1$ points over the base Policy Prompt while reducing subgroup false-positive rates by up to $24.1$ percentage points, and transfer zero-shot across unseen Evaluation Models. 

---
# KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG 

**Authors**: Shizhuo Zhang, Nuowen Kan, Chenglin Li, Ruixiao Zhang, Yifan Zhao, Yuanpeng He, Huixin Zhang, Fan He, Hang Xu, Hao Zhang, Wenrui Dai, Junni Zou, Hongkai Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2611.36349)  

**Abstract**: In retrieval-augmented generation (RAG) scenarios, the prefill delay of long inputs to large language models (LLMs) is the dominant component of the time-to-first-token (TTFT). Reusing KV caches across different LLM inputs reduces this cost, but the resulting cross-context mismatch on reused chunks significantly degrades answer quality as it propagates through prefill attention into decode-time logits. Existing selective-recomputation methods mitigate this issue by recomputing tokens chosen by empirical importance heuristics, which overlook the propagation of cache mismatches into answer-side errors, thereby failing to effectively strike the quality-TTFT trade-off. We propose a perturbation-theoretic KV cache reuse framework, KVFocus, which selects the reused tokens to recompute through a token-risk score during the prefill process. We develop a first-order perturbation analysis that traces reuse error in three stages: source mismatch on the reused region, suffix drift during prefill, and decode-time logit stability. This analysis reveals that the contribution of each reused token to the suffix-side drift is the product of its source-side cache deviation and the attention mass it receives from the suffix. Guided by this multiplicative structure, we define a token-risk score that can be computed at a single check layer. A plug-and-play selector is designed for existing RAG-based LLM serving systems to select the top-r% tokens ranked by this score for recomputation in subsequent layers of the same prefill pass. Empirical results across three 7B or 8B instruction-tuned LLMs (Mistral, Qwen2.5, Qwen3) and seven datasets demonstrate that KVFocus achieves a favorable trade-off between answer quality and TTFT compared with state-of-the-art baselines. Compared to full recomputation, KVFocus achieves an average $2.22\times$ TTFT speedup at the cost of an 18% quality degradation. 

---
# Grammar-Weighted Futures: Modeling Human Expectation with Open Goals 

**Authors**: Xiaoxuan Wang, Vincent K.M. Cheung  

**Link**: [PDF](https://arxiv.org/pdf/2611.36319)  

**Abstract**: Behavioral and neural evidence suggests that human expectations in language and music are not driven by surface statistics alone: readers and listeners also anticipate how open goals will be completed, as a subject awaits its verb and a chord progression awaits its return to the home chord. We present Grammar-Weighted Futures, a model in which such anticipation constrains the probability of the next event. A fixed surface sequence model, which predicts events well without exposing open goals, samples continuations; a probabilistic grammar, which represents open goals explicitly but predicts events poorly, scores how well each continuation completes the goals of the observed prefix; and these scores reweight the surface prediction of the next event. Tested against listeners' surprise ratings for chord progressions with Transformer, LSTM and variable-order surface models, our proposed grammar weighting improves the prediction of held-out ratings with all three. In language, an exploratory implementation improves the prediction of word-predictability ratings over GPT-2 alone. These results indicate that expectations about how open goals will be completed shape human expectation in abstract cognitive domains such as language and music beyond surface statistics. 

---
# METC: Multilingual Error Type Classifier for Grammatical Error Correction 

**Authors**: Gabriele Matiddi, Tetiana Drobot, Kostiantyn Omelianchuk  

**Link**: [PDF](https://arxiv.org/pdf/2611.36312)  

**Abstract**: Error-type annotation assigns a category to each grammatical error correction edit. Existing ERRANT-style systems rely on language-specific linguistic tools and rules, making extension to new languages difficult. We introduce and release METC, a multilingual error-type annotation system that combines a shared edit extractor, a multilingual token classifier, and a shared 42-label taxonomy without requiring language-specific linguistic pipelines. We introduce two complementary protocols to evaluate METC in six languages: (a) reference matching measures how closely a system reproduces a corpus's chosen taxonomy; and (b) LLM acceptability judging evaluates whether each system's own label describes its edit, enabling direct comparison across incompatible taxonomies. Direct acceptability judging places METC first among the published systems in most evaluated languages and among the best in all of them. System-blind human studies in English and German validate the LLM evaluation, with LLM-human label agreement comparable to inter-annotator agreement. METC therefore provides a strong shared alternative to language-specific error-type annotation pipelines. 

---
# BALANCER: Balanced Agentic Learning via Adaptive dyNamic Context ExtRaction for Hard Word Sense Disambiguation 

**Authors**: Deshan Sumanathilaka, Nicholas Micallef, Julian Hough  

**Link**: [PDF](https://arxiv.org/pdf/2611.36259)  

**Abstract**: Large Language Models (LLMs), trained on trillions of tokens, demonstrate strong capabilities in capturing common lexical semantics. However, these models still struggle with less frequent homonyms, which are underrepresented in training data and receive limited attention during inference. As a result, misinterpretations of such senses can propagate substantial downstream errors, especially in domain-specific contexts. We propose an Agentic LLM-driven pipeline that dynamically retrieves and integrates external knowledge to enhance sense interpretation. The proposed framework promotes balanced consideration of all possible word senses during the reasoning process, enabling more accurate identification of the intended meaning in context. We benchmark our approach against two-step fine-tuned, low-parameter LLM baselines and show that enforcing balanced sense representation significantly improves Word Sense Disambiguation (WSD) performance. Our method achieves state-of-the-art performance on rare and hard senses (HardEN & 42D) benchmarks. In addition, we introduce HardMWSD, a curated subset of XLWSD designed to stress-test edge cases across languages. Experimental results confirm that the proposed Agentic approach generalizes effectively in multilingual settings, establishing a robust and scalable solution for fine-grained sense disambiguation. 

---
# Investigating the Role of Reasoning Augmentation in Parameter-Efficient Fine-Tuning for Implicit Sentiment Analysis 

**Authors**: Hoang Nguyen Minh, Huy Luu Gia, Dang Van Thin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36255)  

**Abstract**: Implicit Sentiment Analysis (ISA) demands complex reasoning often absent in standard supervised models. This paper explores the potential of parameter-efficient fine-tuning (PEFT) for ISA using Gemma-7B with Low-Rank Adaptation (LoRA). We introduce a reasoning-aware framework that augments training with structured linguistic rationales distilled from GPT-4o. Experiments on SemEval-2014 benchmarks demonstrate that our framework significantly outperforms BERT-based and prompt-based baselines, achieving parity with 11B-parameter models. Crucially, we identify a domain dependency: while reasoning augmentation enhances performance in subjective contexts (Restaurant) by bridging semantic gaps, it can introduce detrimental noise in objective technical domains (Laptop) through the over-interpretation of factual specifications. 

---
# Nexus: Empowering Every Device with Safe On-Device AI 

**Authors**: Pavan C Shekar, Aswanth Krishnan, Arpit Jain  

**Link**: [PDF](https://arxiv.org/pdf/2611.36245)  

**Abstract**: Everyday devices such as phones, laptops and desktops can now run language models offline, but they are compute-constrained and typically have between 8 and 32 GB of memory, and a model that fits one device may not fit another. Choosing a model, a file format and a precision that together fit a given device is hard, and a poor choice could leave the device unrecoverable. Existing work improves single stages such as quantization or runtime speed, and tools that estimate memory fit never run the model. What is missing is an end-to-end path that checks safety before any ranking, delivers the chosen model, and measures it on the device. We build that path as Nexus and test it on one real phone, emulated small devices and a server: on the phone, a deployed model matched the server's pass or fail on 171 of 180 items, and every model marked safe on the devices loaded successfully. Code: this https URL 

---
# Unpredictable But Expected: Informativity Effects in Large Language Models 

**Authors**: Guifu Liu, Soyoung Oh, Vera Demberg  

**Link**: [PDF](https://arxiv.org/pdf/2611.36231)  

**Abstract**: Human comprehenders are sensitive not only to how predictable an utterance is, but also to how \textit{informative} it is: in contexts that raise expectations of newsworthy content (e.g., a surprising protagonist), unpredictable but informative continuations are easier to process than predictable ones. We investigate whether such \textbf{informativity effects}, well documented in human reading times, also arise in LLMs. We find that model surprisal does not capture the reversal effect (that an unpredictable continuation is easier to process than a predictable one). In contrast, sentence completions become more variable and less typical when the context licenses informativity. Verbalized judgments from reasoning models exhibit informativity effects --- but only when the context raises informativity expectations through explicit semantic cues. Our results suggest that under a surprisal account of processing effort, models' next-word distributions cannot explain informativity effects found in humans. Instead, their informativity sensitivity likely emerges through post-hoc inference. 

---
# GPTKB Studio: Building Disambiguated Knowledge Bases from Any Language Model, on Any Topic, On the Fly 

**Authors**: Luca Giordano, Yujia Hu, Simon Razniewski  

**Link**: [PDF](https://arxiv.org/pdf/2611.36191)  

**Abstract**: Knowledge materialization shifts the study of LLM knowledge from answering predefined benchmark questions to systematically extracting entire knowledge bases (KBs). Yet, existing approaches have largely confined materialization to offline processes, making KBs available only as precomputed artifacts. We present GPTKB Studio, an open-source, interactive web system for knowledge materialization. Users can configure materializations in their browser, specifying an OpenAI-compatible endpoint, topic, seed entity, language, prompts, stopping criteria, and separate models for each phase. They can monitor progress in real time, explore the resulting KB as interlinked HTML pages, or download it as a SQL database. The backend inherits the on-the-fly disambiguation pipeline of GPTKB 2.0 (Hu et al., 2026b), producing canonicalized entities, relations, and classes with fully auditable disambiguation decisions. We evaluate speed, scalability, and domain-specific disambiguation accuracy, demonstrating that GPTKB Studio can rapidly construct large, accurately disambiguated, domain-specific KBs. The system is available at this https URL, with source code at this https URL. 

---
# SBERT-InterpEVAL: A Semantic Evaluation Framework for Large Language Models in Fine-Grained Mental Health Topic Classification 

**Authors**: Cristina Luna-Jiménez, Nicolas Wagner, Stefan Ultes, Elisabeth André, David Griol, Zoraida Callejas  

**Link**: [PDF](https://arxiv.org/pdf/2611.36170)  

**Abstract**: It is estimated that 46% of EU citizens experienced psychosocial issues in 2023, highlighting the need for scalable tools to support mental healthcare. Natural language processing can assist clinicians by automatically analyzing users' written expressions, enabling diagnosis and longitudinal monitoring. While prior research has focused on fine-tuning language models to identify specific mental health conditions (e.g., anxiety or depression), it remains unclear whether domain-adapted models generalize to fine-grained classification of diverse mental health topics, including conditions, causes, and symptoms, compared with their general-domain counterparts. This challenge is compounded by the scarcity of richly annotated datasets and the lack of fair evaluation methodologies across different language model architectures. To address these gaps, we evaluate two conversational datasets comprising more than 28 mental health topics and introduce a semantic evaluation framework that enables equitable zero-shot comparison between masked (RoBERTa) and causal (Llama-2) language models by projecting model outputs and topic labels into a shared embedding space. We further compare general-purpose and mental-health-adapted variants using both zero-shot prompting and embedding-based classification. Our results reveal that open-domain models can unexpectedly outperform domain-adapted models under zero-shot evaluation, whereas this advantage diminishes or reverses when using embedding extraction. Additionally, causal language models generally outperform masked language models in topic recognition, albeit at greater computational cost. These findings demonstrate that conclusions about domain adaptation depend strongly on the evaluation strategy and highlight the importance of employing complementary evaluation methods when assessing language models for fine-grained mental health topic classification. 

---
# Prominence and Boundary Strength Modulation in Speech Synthesis 

**Authors**: Pauline Mas, Kévin Vythelingum, Jonathan Chevelu, Marion Ouédraogo, Olivier Rosec, Damien Lolive  

**Link**: [PDF](https://arxiv.org/pdf/2611.36104)  

**Abstract**: In Text-to-Speech synthesis (TTS), the prediction and control of prosody from text is a difficult challenge. Previous studies have shown that prosodic annotations from an oracle benefit TTS models, improve their prosodic rendering as well as their controllability, and can be predicted solely from text. In this paper, we investigate different strategies of prosodic modulation and control in a FastSpeech2 architecture, using prominence and boundary strength as representation. We compare the performance of several prosody-informed TTS systems, trained with internal continuous predictors and/or data-driven labels, on a French audiobook dataset. Their controllability is tested by providing them with external prosodic guidance. Labelbased systems exhibit the best controllability in our experiments, while prosody-awareness especially improves boundary strength modulation. 

---
# TAPD: TTS-Guided Acoustic Policy Distillation for Paralinguistic Generation in Speech Language Models 

**Authors**: Tianyu Peng, Yingzhuo Deng, Jiajun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36091)  

**Abstract**: TTS-synthesized speech has become a common source of supervision for fine-tuning speech language models. However, this kind of TTS-synthetic SFT treats TTS models only as offline teachers and provides no feedback on the student's online generation, leaving the student's on-policy acoustic errors such as flattened emotion, unstable speaking rate, and inappropriate loudness uncorrected. We propose TAPD, a TTS-guided acoustic policy distillation framework that uses a frozen controllable TTS model as a lightweight acoustic teacher for speech LLM (student) post-training. After each student rollout, TAPD evaluates the cumulative speech prefix at each audio-chunk boundary and assigns the tail-region teacher-forcing NLL associated with the newly appended chunk as localized feedback. This feedback is mapped to the student's audio-token policy without requiring shared tokenization, output space, or teacher logits, enabling heterogeneous acoustic distillation. Experiments on multiple paralinguistic dimensions with two TTS teachers show that TAPD consistently achieves the best student-side average instruction-following rate. It outperforms matched TTS-synthetic SFT by 5.53 and 5.06 percentage points under the two teacher settings, respectively. Score validation and ablation studies further confirm the effectiveness of TTS-derived acoustic feedback, chunk-level credit assignment, and selective distillation. 

---
# Simplicity is Enough: ReAct Agents for Prompt Optimization 

**Authors**: Andrei Dumitrescu, Andrei C. Rusu, Adrian Catalin Badea, Bai Li, Cosmin Maria, Ion Anghelina, Tomasz Lukasz Religa, Dragos H Bobolea  

**Link**: [PDF](https://arxiv.org/pdf/2611.36061)  

**Abstract**: Prompt optimization has recently been approached with increasingly specialized search procedures and evolutionary frameworks. In this work, we ask whether such complexity is necessary to achieve competitive performance. We introduce ReAPO (ReAct Agents for Prompt Optimization), a lightweight framework that casts prompt optimization as an agentic process built around a ReAct loop augmented with evaluation and reflection tools. Rather than relying on bespoke optimization machinery, ReAPO iteratively refines prompts through error analysis, reflective reasoning, and validation against the optimization objective. We evaluate ReAPO on several established benchmarks spanning multi-hop question answering, mathematical reasoning, fact verification, instruction following, and privacy-conscious delegation, as well as on real enterprise agentic tasks. Across these settings, this agentic optimizer can match or outperform specialized prompt optimization methods, with 2-7x fewer evaluation rollouts and a lower API cost on the public benchmarks. We also report confidence intervals over multiple independent runs and show that single-run evaluations on small benchmarks can give a misleading picture of relative performance, since LLM variance may obscure true gains. Taken together, our results suggest that effective prompt optimization need not depend on increasingly elaborate search procedures and that agentic methods can provide a more efficient alternative. 

---
# CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback 

**Authors**: Pranav Raikote, Korbinian Randl, Ioanna Miliou, Panagiotis Papapetrou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36012)  

**Abstract**: Large Language Models (LLMs) offer promising capabilities for automated grading, but their adoption in educational assessment raises concerns about grading reliability, transparency, and student data privacy. We present CHiLLER, an on-premise, human-in-the-loop grading system built on open-weight LLMs. The system combines calibrated confidence-based routing, which selectively defers uncertain predictions to teachers, with gradient-based token attribution and retrieval-grounded feedback from course materials. Teachers can inspect predictions, adjust grades, and provide corrections for subsequent model adaptation. Evaluated on 180 held-out student answers, the system routes only 16.1% of answers for human review while capturing 75% of large grading errors. By integrating selective grading, explainability, and source-grounded feedback in a locally deployable architecture, CHiLLER offers a practical approach to AI-assisted assessment that preserves teacher oversight and avoids transmitting student data to external providers. 

---
# On-Policy Self-Distillation Does Not Require Verified Privileged Information 

**Authors**: Gorjan Radevski, Kiril Gashteovski, Sascha Saralajew, Gürkan Solmaz, Ammar Shaker, Carolin Lawrence, Goran Glavaš  

**Link**: [PDF](https://arxiv.org/pdf/2611.35936)  

**Abstract**: On-policy self-distillation (OPSD) trains a large language model on its own rollouts, with targets produced by the same model (as a teacher), while conditioned on \textit{privileged information}. The privileged information is typically \textit{verified} reference solutions or reasoning trajectories. In this focused contribution, we investigate whether the privileged trajectory must be correct (i.e., conclude with a correct answer). Our experiments on text-only and vision-language mathematical reasoning render the correctness of privileged trajectories from a (larger) expert mostly inconsequential for OPSD, suggesting that an OPSD student benefits from the expert's more advanced reasoning even when incorrect. The same, however, does not hold for supervised fine-tuning: SFT-ing on incorrect expert trajectories yields significantly weaker students than training on correct ones. To explain this asymmetry, we probe the teacher's training signal and find that correct and incorrect contexts produce nearly the same per-token update directions, diverging mainly on the final answer tokens, which carry little of the loss. 

---
# Beyond Persona Prompting: Latent-Conditioned Language Models as Psychometrically Valid Synthetic Respondents 

**Authors**: Nicola Milano, Davide Marocco  

**Link**: [PDF](https://arxiv.org/pdf/2611.35882)  

**Abstract**: Large language models have been proposed as "silicon samples" -- synthetic respondents that stand in for human participants in survey and psychometric research. Existing approaches mostly prompt a model with a persona description and read back answers, which we show reproduces human factor structure only weakly. Instead, we keep an instruction-tuned model frozen and train a soft prefix and low-rank adapters that inject a continuous five-dimensional Big Five latent score estimated from human data. We read each Likert response directly from the model's next-token digit logits, and we build a synthetic population by sampling latents from the empirical covariance of human factor scores. The resulting silicon population attains fair factor congruence with the human five-factor structure on held-out items (Tucker congruence $\approx$ 0.85), transfers to a different inventory with different items and item format (IPIP $\rightarrow$ BFI-2 $\approx$ 0.80 Tucker congruence, just below the conventional .85 threshold), and preserves the sign pattern of the inter-factor correlations (r $\approx$ 0.95). Most importantly, the population reproduces emergent, non-injected nomological links: administered four never-seen, non-personality instruments (grit, self-esteem, leadership emergence, procrastination), it recovers the literature-documented dominant Big Five correlate with the correct sign in every domain and, under multivariate regression, isolates the theoretically dominant trait in every checkpoint for grit and leadership while reproducing the weaker multi-trait patterns reported for self-esteem and procrastination -- even though those domain-trait relationships appear nowhere in the injected covariance. All results are obtained with two open-source models, Qwen2.5-1.5B-Instruct and Llama-3-8B-Instruct, running locally on a single consumer-grade GPU with relatively few trainable parameters. 

---
# CulSTAR: Mitigating Cultural Drift through Dynamic Cultural Memory and Stage-Aware Reinforcement 

**Authors**: Weihua Zheng, Bryan Chen Zhengyu Tan, Weiwen Xu, Hao Wu, Rui Cao, Xiyan Tao, Xing Xie, Xiaoyuan Yi, Jing Yao, Nancy F. Chen, Zhengyuan Liu, Huadan Wu, Thong T. Doan, Bich Ngoc Doan, Roy Ka-Wei Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.35818)  

**Abstract**: Large language models (LLMs) may weaken or contradict previously established cultural constraints during multi-turn interactions, a phenomenon we call cultural drift. We introduce CulSTAR, which combines Dynamic Cultural Memory with stage-aware reinforcement learning to supervise memory updates, evidence acquisition, reflection, and revision. We also introduce CultureConverse-Long, a multilingual benchmark with conversations of up to 20 turns, and an anchor-based evaluation of constraint maintenance and violation. Despite training only on short conversations with reference memory, CulSTAR improves response quality and cultural consistency over base models across three LLM backbones in English and native-language interactions. Gains reach 26.4 percentage points in anchor maintenance and 31.2 percentage points in survival through five applicable turns, with lower contradiction rates. 

---
# Detecting Churn Intent in Customer Chatbots: Typed Decision Models Compared with Language Models and Trained Classifiers 

**Authors**: Christoph Weisser, Fabian Lukassen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35810)  

**Abstract**: Customers often tell a company's chatbot that they intend to leave. To act on such a message, the chatbot has to recognise the intention and decide whether to respond automatically or to escalate the conversation to a member of staff. This needs a correct label, a confidence score that can be trusted, and an answer that is fast and cheap. Typed decision models are a new class of models for such decisions. They answer a fixed question about a text with a probability for each answer, and their vendors advertise low latency, low prices and calibrated probabilities. We evaluate the flagship typed decision model of every vendor on OpenRouter that accepted our requests, 16 models in total, against seven prompted language models and two classifiers trained on labelled messages. The data are English chatbot messages from a public churn corpus. In this corpus, the same message can signal churn for one provider but not for another: a customer who switches providers is lost to one and gained by the other. We measure discrimination, calibration, the share of messages that can be decided automatically at 95% accuracy, latency and cost, and we analyse the correctness of every decision with mixed-effects logistic regression. The six best typed decision models reach F1 scores of 0.93 to 0.95, as high as the best language model, with similar calibration, and they can decide 96 to 100% of the messages automatically at 95% accuracy. Depending on the model, a typical decision takes 0.26 to 0.60 seconds, and a decision costs at most one fourteenth of what the best language model charges. Quality varies widely between vendors, however. Some typed decision models are open language models that were fine-tuned for decisions. On the messages that signal churn for one provider but not for another, these models tend to be less accurate than the language models they were built from. 

---
# Agent Learning from Single-Feedback Deployment Experience 

**Authors**: Rong-Xi Tan, Yizhuo Li, Wenjie Wang, Xiaoye Qu, Qiwei Chen, Tong Zhu, Yun Luo, Zhi Wang, Chao Qian, Yu Cheng, Yang Yang, Yafu Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.35765)  

**Abstract**: The success of LLM agents has attracted growing interest in deploying small-size, self-hosted models to serve as user assistants for everyday work. After deployment, users would like these assistants to improve as they work. In practice, however, tasks arrive sequentially, and users cannot be expected to repeatedly evaluate different attempts at the same task. A common approach is to adapt memories or skills in the agent harness while keeping model parameters fixed. Parameter-based learning provides another promising direction, yet how to effectively train models from such single-feedback deployment experience remains under-explored. In this paper, we study this problem and introduce DEAL, an executable testbed with related task streams in general workspace assistance and AI research. Using DEAL, we find that single-rollout reinforcement learning suffers from an exploration bottleneck, where one evaluated trajectory may leave better behaviors unexplored. Based on this observation, we propose Self-Rewarded Exploration (SRE), which expands additional trajectories from isolated task snapshots and uses the live feedback as an anchor to assign self-rewards. We further provide a theoretical analysis of when the benefit of rollout expansion can outweigh self-reward errors. Experiments on Gemma4-E4B-IT and Qwen3.5-9B demonstrate the effectiveness of SRE in improving deployment-time performance, generalizing to unseen tasks, and preserving general capabilities. 

---
# Abstention is not Refusal, But It Affects Safety of Large Language Models 

**Authors**: Changhoon Lim, Seunghan Kim, Minyeong Choe, Haehyun Cho, Hyunil Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.35741)  

**Abstract**: Large language models (LLMs) may decline a request because either answering would be unsafe (safety refusal) or they cannot answer it reliably (epistemic abstention). However, it remains unclear whether different forms of unanswerability share a common activation-space direction and whether this direction affects safety refusal. We extract benchmark-specific unanswerability directions from three datasets and use singular value decomposition to isolate their leading shared component. Across three model families, steering along this direction raises the judged epistemic-abstention rate to 0.78-1.00 on the extraction benchmarks and 0.88-0.93 on held-out TRIVIAQA. Reverse steering substantially suppresses abstention. The shared abstention direction and the safety-refusal direction are only partially aligned and elicit distinct response frames. Nevertheless, reverse steering along the abstention direction raises non-refusal on harmful prompts to 0.72-1.00: the model answers held-out harmful requests it would otherwise decline. Removing its projection onto the safety-refusal direction weakens this effect in two of three models but does not eliminate it. These results show that epistemic abstention and safety refusal are distinct but not interventionally independent: even representation edits derived from benign data can have cross-domain safety consequences. 

---
# Federated Agentic RAG for Service Policy Consultation 

**Authors**: Zhiwei Li, Guodong Long, Allison Clarke, Yang Wang, Ammie Wang, Jing Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35738)  

**Abstract**: Policy consultation is conditional generation over a dialogue state, retrieved policy evidence, and user attributes. In centralized agentic Retrieval-Augmented Generation (RAG), the same inference context is often used for domain routing, evidence extraction, query-history use, user-attribute release, and answer synthesis. This couples inputs with different roles and risks. It also makes each turn process evidence from domains that the question may not need. We propose FARAG, a Federated Agentic RAG framework for service policy consultation under constrained context sharing. FARAG decomposes each turn into domain selection, history-aware typed evidence construction, controlled attribute release, and cited answer synthesis. Each domain agent retrieves only from its own policy corpus and returns structured evidence. The user-side persona agent keeps user attributes local and releases only attributes required by the evidence. Across closed and open models at two sizes, comprehensive experiments show that FARAG matches the answer quality of centralized agentic RAG while using about 35% fewer tokens per turn. Typed privacy transmission keeps answer quality close to that of plain FARAG, and drives audited raw sensitive-value exposure to zero across the evaluated models. 

---
# Looped Transformers: When Does Recurrence Pay Off? 

**Authors**: Minh Le, Truong Giang Doan, Bao-Ngoc Dao, Minh Chu Xuan, Binh Anh Nguyen, Pham Chau Long, Huy Huu Nguyen, Quyen Tran, Quan Dao, Yong Liu, Dimitris N. Metaxas, Jieyang Chen, Yingyan Celine Lin, Linh Ngo Van  

**Link**: [PDF](https://arxiv.org/pdf/2611.35712)  

**Abstract**: Looped Transformers repeatedly apply shared layers or blocks to evolving hidden representations, enabling deeper computation without a proportional increase in model size and, in some architectures, flexible inference depths. Despite growing interest in looped Transformers, understanding when recurrent computation improves model quality or computational efficiency remains challenging due to the diversity of design choices and evaluation settings. In this paper, we present a unified analysis of looped Transformers for language modeling and NLP along three complementary design axes: architecture, training, and inference. Beyond organizing existing approaches, we synthesize theoretical and empirical evidence to identify common patterns, characterize trade-offs, and examine the conditions under which recurrent computation is beneficial. Our analysis highlights that the benefits of parameter sharing depend on resource constraints and evaluation metrics, while reductions in recurrent computation do not necessarily translate into practical efficiency gains. Building on these findings, we propose a framework for selecting and evaluating looped Transformers under application-specific constraints and illustrate its use through two deployment scenarios. We further identify open challenges and future research directions. 

---
# On Applications of Natural Language Processing and Artificial Intelligence in Intelligent Tutoring Systems 

**Authors**: Kia Karbasi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35679)  

**Abstract**: Intelligent tutoring systems adapt instruction by estimating what a student understands, selecting what the student should encounter next, and delivering interventions that support learning. Natural language processing and artificial intelligence offer new ways to improve this loop because tutoring systems are built around linguistic and educational artifacts: questions, hints, explanations, standards, knowledge components, and student histories. This dissertation studies where those techniques help, where they fail, and how they should be connected to specific tutoring functions. The dissertation examines five research directions across intervention generation and student modeling. First, it shows that structured multi-agent collaboration can improve the pedagogical quality of automatically generated mathematics questions. Second, it analyzes Deep Knowledge Tracing and argues that the relations learned by the model are better interpreted as prerequisite-like dependencies than as generic exercise associations. Third, it tests whether pretrained semantic representations can improve knowledge tracing by initializing knowledge-component inputs, finding that semantic similarity alone does not reliably improve performance. Fourth, it shows that text embeddings can be more useful when they reorganize the knowledge-component space itself, improving downstream knowledge tracing under the right data conditions. Finally, it introduces ReasonKT as a preliminary framework for reasoning-based knowledge tracing and evaluates a prompt-only instantiation that produces above-chance ranking signal and inspectable reasoning traces. Language is not uniformly beneficial as an added feature; it becomes useful when it helps model student knowledge, interpret educational structure, generate instructional interventions, or connect these components into a more coherent adaptive system. 

---
# LegalScope: Measuring Exam-to-Case Transfer in LLM Legal Reasoning 

**Authors**: Hongyu Wang, Rilyn R. Han, Yilun Zhao, Xuandong Zhao, Arman Cohan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35671)  

**Abstract**: Public legal exams are widely used to evaluate legal reasoning in large language models, yet it remains unclear whether exam performance reflects the ability to reason over real-case facts. We introduce LegalScope, a dual-track benchmark that pairs 861 legal-exam questions with 276 lawyer-reviewed issue-stance prompts derived from de-identified Chinese judgments. LegalScope evaluates models under both reference-answer scoring and case-based rubric scoring, enabling direct analysis of exam-to-case transfer. Across 28 model groups, public-exam scores correlate with real-case scores (Pearson r = 0.817) but do not fully predict them; citation relevance receives lower mean scores than argument validity under both automatic and lawyer evaluation. We further show that automated evaluation aligns strongly with human review on exam answers but less reliably on real-case legal analysis, highlighting the need for expert-grounded case evaluation. 

---
# Tone Generation in an Unsupported Language: Evaluating English-to-Limbum Translation with NLLB-200 

**Authors**: Samuel Babalola, Oche David Ankeli, Samiratu Ntohsi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35646)  

**Abstract**: Many African languages write tone with diacritics, so a single wrong mark can change a word's meaning while the sentence still reads fluently. We ask whether a pretrained translation model can learn to write tone in a language it never saw during pretraining, by fine-tuning NLLB-200 on about 7,000 English-Limbum sentence pairs (Limbum is a Grassfields Bantu language of Cameroon). We first find that most of the corpus is stored in a legacy font encoding that disguises vowel letters and tone marks as French accented characters; we convert and verify it. In the converted text, 41% of words carry a tone mark and 35% of running words are contested: the same word appears with different tone marks depending on context. When the model translates a word correctly, it marks tone correctly 98.5% of the time for words with a fixed tone pattern, but only 88.1% of the time for contested words. Overall translation quality is modest (chrF++ 44.3), so tone can be scored on only about half of the reference words, those the model translates correctly. Removing every tone mark changes chrF++ by just 1.9 points, so standard metrics barely register these errors. Neither encoding tone marks as separate tokens nor restoring tone after toneless translation improves on direct fine-tuning, and restoration is significantly worse for tone. A native speaker confirmed that most real tone errors change the meaning, but only about one in five automatic tone mismatches is a genuine error. The legacy encoding barely affects the model but would have invalidated every tone analysis. We release the converted corpus, code and model outputs. 

---
# EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents 

**Authors**: Kehua Feng, Yuqi Tang, Qiang Zhang, Keyan Ding, Huajun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35621)  

**Abstract**: Enabling agent skills to autonomously refine reusable knowledge is a central challenge in adapting large language model (LLM) agents to real-world applications. Recent work treats skills as trainable external parameters, following the iterative optimization paradigm of deep learning. However, these methods typically optimize a single skill across tasks, so revisions that benefit one task group can disrupt others. A skill library can limit this interference, but raises questions across skill creation, task routing, failure attribution, and evaluation. We introduce EvoMoSkill, a mixture-of-skills framework that jointly optimizes a share skill, expert skills, and a router. Each optimization step applies Credit-Assigned Gradient Descent (CreAGD) in five stages: (1) Forward execution and credit assignment attributes execution failures to skill text or router scope; (2) Textual and routing gradient descent edits skills, creates experts, and revises routing; (3) Scope-conditioned paired evaluation compares candidates with the original system on tasks they would serve; (4) History-calibrated step acceptance checks gains against past outcomes and accepts revisions after validation-set checks; and (5) Optimizer memory accumulation uses rejected drafts and feedback to improve later updates. Experiments with five LLMs on five benchmarks demonstrate state-of-the-art performance, substantially outperforming human-authored skills, LLM-generated skills, and baselines that optimize only a single skill. These results show that evolving mixture-of-skills yields more adaptable agents. Code is available at this https URL . 

---
# Do LLMs Speak the User's Language? A Study of Personalized Language Selection in Multilingual LLMs 

**Authors**: Jaehoon Jang, Seunghee Lee, Sanghoon Yoo, Jisoo Mok  

**Link**: [PDF](https://arxiv.org/pdf/2611.35594)  

**Abstract**: Large Language Models increasingly interact with multilingual users, yet personalization of LLMs' response-languages remains overlooked. We present the first systematic study of user-aware response-language generation: customizing response-languages to users' linguistic background inferred from prior interactions. To this end, we introduce PULSE, a benchmark of code-switched dialogue histories, queries, and user-conditioned reference responses, with linguistically grounded automated evaluation. Experiments reveal that LLMs are driven by surface cues in the query, often responding in a user-inappropriate form. To mitigate this challenge, we propose a two-stage alignment pipeline, comprised of supervised grounding on dialogue-derived user cues and reinforcement-learning post-training with user-aware rewards. Our dataset and code are released at this https URL. 

---
# Closed-Form Fisher-Guided Compression-Rate Allocation for Large Language Models 

**Authors**: Hai-Long Nguyen, Sebastiaan B.H.C. Hofstee, Trung Thanh Nguyen, Son Minh Nguyen, Faizan Ahmed, Duc V. Le  

**Link**: [PDF](https://arxiv.org/pdf/2611.35589)  

**Abstract**: Most existing compression methods default to a uniform compression rate across all layers, ignoring the strong heterogeneity of layer importance in large models. Meanwhile, current allocation algorithms are divided into cheap-but-unjustified heuristics and principled-but-costly optimization methods. Thus, no method is both cheap to compute and mathematically tied to the task loss. In this paper, we propose closed-form compression-rate allocation grounded in the empirical Fisher information: a smooth fair rule (DIFW_Fair) and a knapsack formulation (DTFMW), computed from a single backward pass and provably near-optimal under a second-order approximation of the task loss. Applied on top of low-rank (SVD-based), sparsity, and quantization compressors on LLaMA-2 and LLaMA-3, the proposed allocation matches or beats uniform, searched (Bolaco), and gradient-proportional (FLRC) allocation at the same compression rate in all but one setting. Most notably, Fisher-guided mixed precision rescues 3-bit quantization of LLaMA-3, where uniform allocation collapses in both perplexity and reasoning (402 PPL, near-chance reasoning) while the HAWQ-style instantiation of our loss bound remains usable (19.3 PPL, +10.8 zero-shot points); at 4 bits it still restores near-dense perplexity (9.4 vs. 1497, +3.9 points). 

---
# Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search 

**Authors**: Yuefeng Xu, Jun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35558)  

**Abstract**: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre-specified pre-recovery signals does. After 100 of the 2,000 recovery steps, zero-shot accuracy on held-out examples has the highest point estimate of ranking accuracy in all three settings, above the divergence and the training loss. An exploratory statistic, the concentration of the pre-recovery divergence on few tokens, also predicts the ranking and awaits independent confirmation. A surrogate corrected for compounding lowers the pre-recovery objective without improving the recovered model. 

---
# ClawShiftBench: Measuring Cross-Contract Conclusion Portability in Skill-Dependent Agent Evaluation 

**Authors**: Yang Zhao, Zhuo Chen, Xubo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35510)  

**Abstract**: We study skill-dependent agent tasks in which an external reusable skill supplies an operational rule that must be combined with workspace evidence, and task performance is measured through an executable agent harness. A prompt-visible reference setting can compare models or configurations before target-harness evaluation. Even when task semantics, selected skills, seed, and checker are matched, changing the execution contract may change checked outcomes and the resulting model or configuration choices. ClawShiftBench measures this reference-to-target portability with 50 controlled tasks in which case evidence and an external operational rule jointly determine a structured answer. Under the prompt-visible Proxy contract, no-skill, wrong-skill, and correct-skill interventions yield mean success of 0.413, 0.418, and 0.988, validating dependence on correct skill content. We then evaluate seven model-family representatives under three exposure configurations and four contracts using 12,600 matched episodes. Global and contract-specific additive corrections leave substantial cell-level error, while local model orders and preferred exposure configurations change across contracts. Reference scores, model selections, and configuration choices must therefore be validated against target-contract outcomes. 

---
# Translated Summary Conditioning for Multilingual Large Language Model Pretraining 

**Authors**: Jiayi Wang, Adam Vawda, Xuyang Cao, Qianying Liu, Chuang Ma, Chaoran Liu, Fei Cheng, Shuyuan Zheng, Hirokazu Kiyomaru, Yao Lu, Sadao Kurohashi, Pontus Stenetorp  

**Link**: [PDF](https://arxiv.org/pdf/2611.35466)  

**Abstract**: Machine-translated data is widely used to compensate for the scarcity of the pretraining data of non-English large language models, yet it remains unclear what text should be translated and how it should be combined with non-translated data. We propose Translated Summary Conditioning (TSC), a simple pretraining data construction method that generates a one-sentence summary for each English document using an LLM, translates the summary into a target language, and prepends it to its English source document. This turns an English corpus into bilingual training examples, in which each non-English summary describes the English document that follows, while increasing the corpus size by only 4.2--22.4\%. We pretrain 1.3B-parameter models from scratch on five typologically diverse languages: French, Japanese, Hindi, Bengali, and Swahili. Each is compared with a baseline trained on the same English and native non-English documents without prepended summaries. TSC improves average non-English performance for all five languages, with average gains of up to 8.52 points for Japanese on our evaluation tasks, while English performance remains largely unchanged. 

---
# CriticGEC: Learning Diagnostic Feedback for Chinese Grammatical Error Correction 

**Authors**: Qikai Chang, Pengfei Hu, Zhenrong Zhang, Jiefeng Ma, Jun Du, Jianshu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35440)  

**Abstract**: Chinese grammatical error correction (CGEC) aims to detect and correct errors in Chinese text while preserving the intended meaning. Existing methods primarily produce corrected sentences. However, in educational settings, the goal is not only to provide a correct sentence, but also to diagnose learners' own correction attempts and guide them through further revision. To address this need, we propose CriticGEC, a diagnostic feedback model that examines a candidate correction to identify Undercorrection, Overcorrection and Miscorrection, and generates explanatory natural-language critiques. To train CriticGEC, we automatically construct 253,223 high-quality critique examples from existing CGEC corpora without additional manual annotation. We further introduce two complementary mechanisms for utilizing these critiques. Sequential Revision guides the actor through successive rounds of diagnosis and revision, while Parallel Revision generates multiple critique-guided revisions and retains character-level edits supported by a majority vote. Both mechanisms can be applied separately or combined. Experiments demonstrate improvements across different actors, including Qwen2, Qwen2.5, Qwen3, and a Qwen3-8B actor trained through supervised fine-tuning. With the latter actor and both revision mechanisms, CriticGEC achieves $\text{F}_{0.5}$ scores of 61.69 on FCGEC-test and 63.16 on NaCGEC-test. By providing diagnostic feedback on attempted corrections, CriticGEC offers a foundation for interactive, learner-oriented revision rather than corrected sentences. 

---
# SHREK: Scoring Hop-chains for Retrieval of Evidence over Knowledge Graphs 

**Authors**: Dylan Uno Syahfaril, Bao Gia Doan, Aditya Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35414)  

**Abstract**: Knowledge-graph retrieval can improve multi-hop question answering in RAG systems. However, systems such as HippoRAG 2 walk the whole graph before they rank passages, and add retrieval-time LLM filtering and a dense-retrieval fallback. We ask how far a retriever gets if it stays local and walks out from the entities the question names. We introduce Scoring Hop-chains for Retrieval of Evidence over Knowledge graphs (SHREK), a training-free retriever that traverses a locally bounded, relation-labeled OpenIE graph and uses a pretrained cross-encoder to score passage chains jointly. On the task of question answering, we compare SHREK with Dijkstra and Prize-Collecting Steiner Tree-based retrieval, as well as six past works, across seven datasets from the HippoRAG 2 benchmark suite. SHREK performs within 1.1 Token F1 points of HippoRAG 2 on average, surpasses it on PopQA by 6.6 points and HotpotQA by 1.9 points, and scores above our dense retrieval baseline on all four multi-hop datasets. SHREK achieves this without any LLM call inside the retrieval loop, without a dense fallback, and without corpus-wide graph traversal. The failure analysis of SHREK identifies two main limitations: passage-chain scoring deteriorates beyond two hops, and missing seed entities can produce empty retrievals. 

---
# Bayesian Language Decision: Looking Back and Planning Ahead 

**Authors**: Haicheng Huang, Lang Lin, Xinyang Liu, Yanbo Wang, Tianyu Chen, Ruyi An, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2611.35411)  

**Abstract**: System I decision models select among candidate actions directly, whereas System II models allocate additional inference-time computation to deliberative planning. Pairing the two lets a fast actor pursue long-horizon plans without invoking the planner at every step. Between planner calls, however, each decision must weigh what recent interactions reveal against where the plan points. We treat this trade-off as Bayesian inference over actions, with the past forming a prior and the planned future serving as evidence. Scoring this evidence directly would require knowing where each action leads. Under a simple factorization, Bayes' rule instead recasts it as how much the planned future raises or lowers each action's probability under the actor itself. We introduce Bayesian Language Decision (BLaDe), a training-free framework that queries one frozen actor under three contexts (the observation alone, with recent history, and with the planner's target) and combines the answers through a single weight $w$ that sets how far the plan may override the past. Across three System I models and four interactive benchmarks, BLaDe improves success over the actor alone in every actor-environment pair, raising average success from 14.76% to 40.38% at w=2 and cutting environment actions on ALFWorld household tasks by up to 52.5%, all without updating the actor. 

---
# Knowing Without Naming: Availability Without Accessibility in Language Models, and the Tip-of-the-Tongue Talk That Misses It 

**Authors**: Yuhan Xia, Jinming Zhang, Yucheng Lin, Yunfei Long, Massimo Poesio  

**Link**: [PDF](https://arxiv.org/pdf/2611.35380)  

**Abstract**: When a word is on the tip of the tongue, people cannot recall it but can still recognize it and guess its first letter. Do language models have an analogous state, and do their own reports reveal it? We build a bilingual dataset of 2,406 definition-word items and test six open-weight models. Models persistently fail to name 15-29% of English and 57-72% of Chinese items, yet recognize most of these words in a multiple-choice test. Our central test is causal: after a model fails 21 times, giving the correct first letter or character raises production by 50 points in English (30 in Chinese) over a matched retry, while a wrong one pushes it below that retry. First-letter cues elicit real words but almost never pseudowords, and in English they favor the target over equally fitting decoys, though our controls cannot separate retrieval from constrained search; Chinese is a boundary case. We call this graded, cue-dependent availability. Models' self-reports do not separate recognition-positive from recognition-negative failures, whereas signals computed from the model tell failed from successful naming, two of them before any output. We release the dataset and code. 

---
# What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining 

**Authors**: Elisabeth Fittschen, Craig Messner, Leshem Choshen, Tom Lippincott  

**Link**: [PDF](https://arxiv.org/pdf/2611.35333)  

**Abstract**: Pre-pretraining on synthetic data, such as formal languages, has been reported to improve the data efficiency of subsequent language model training, but what transfers, and for how long, is poorly understood. We address this by dissecting one clear transfer early in pretraining: even when embeddings, LM head and tokenizer are reset between stages, natural-language pre-pretraining, and to a lesser degree part-of-speech sequences, gives a much larger advantage over random initialization than the formal language Shuffle-Dyck. We show that this advantage is carried by a transferred induction circuit. After 30M words of pretraining, grafting only this circuit into a random model recovers ~80% of the full gain, re-drawing it in the pre-pretrained model removes almost all of it, and a hand-built circuit with no language-specific information recovers all of it. The advantage fades as the baseline forms its own circuit, and by 300M words of pretraining the best Shuffle-Dyck donor is the better prior. Our results provide a clear case of transferred computation, show that pre-pretraining benefits can vanish with longer pretraining, and suggest that understanding the mechanisms pre-pretraining instills may be necessary to predict benefit type and duration. 

---
# Finding the Parallels: A Path to Evaluating Summarization from Low-Resource Languages 

**Authors**: Ahmed Jaber, Zachary Horvitz, Nicholas Deas, Parmida Shariat, Kathleen McKeown  

**Link**: [PDF](https://arxiv.org/pdf/2611.35264)  

**Abstract**: Across benchmarks, large language models have demonstrated impressive summarization capabilities for high-resource languages. In contrast, summarization benchmarks are largely unavailable for low-resource languages. This scarcity poses a challenge for both evaluating LLM summarization capabilities and measuring the effectiveness of LLM-as-a-Judge approaches in these languages. However, previous work in machine translation has contributed parallel datasets that pair sentences in low-resource languages with higher-resource translations. We introduce ParaWeave, a method for automatically transforming these existing sentence-level parallel datasets into coherent document-level benchmarks while preserving their original cross-lingual alignment. We used ParaWeave to construct a summarization benchmark that spans ten language varieties from three families (Afro-Asiatic, Indo-Iranian, and Nilo-Saharan). We use the resulting benchmark to evaluate summarization faithfulness and LLM-as-a-Judge performance for summaries generated from documents in these languages. Pairing low-resource language documents with high-resource translations enables studying the effect of source language on both summarization quality and LLM-as-a-Judge performance. These comparisons reveal gaps in model performance and demonstrate that even current frontier models struggle with faithful low-resource language summarization and evaluation in certain languages. For example, GPT-5.5's summaries of Nilo-Saharan documents are significantly less faithful than their English document counterparts. Native-speaker annotations validate the model judgments in our construction pipeline and judge faithfulness metrics. The proposed pipeline offers a general approach for repurposing existing sentence-level parallel resources for evaluation of document-level tasks. 

---
# Synthetic Longitudinal Case Notes for Human Services: A Free-Text Corpus and Utility-Centered Evaluation 

**Authors**: Hender Lin, Whitney Nelson, Junyi Jessy Li, Min Kyung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.35249)  

**Abstract**: Longitudinal human service case notes---progress records written after each client contact---accumulate needs, decisions, and trajectory over months or years, supporting trajectory reasoning, primary-need identification, and handoff summarization. Even after removing Personally Identifiable Information (PII), the longitudinal combination of events, services, and timing creates privacy risks that make such data hard to share. No free-text longitudinal human service case notes are public; closest precedents release tabular client records or single-encounter clinical notes. We release, to our knowledge, the first free-text synthetic longitudinal case note corpus for human services---3,137 notes across 87 synthetic clients---from a four-stage structured-first pipeline that learns distributions over a private case-management corpus and decouples sampling from generation behind an explicit, audited privacy boundary. A six-part utility evaluation (Parts A--F), a privacy sketch (Part G), and a caseworker pilot (N=8) support bounded utility for training, review, and benchmarking. A primary-need classifier trained on the synthetic corpus reaches 83% of the upper-bound macro-F1 on held-out real notes, vs. 51% for a direct-prompt baseline. 

---
# "Please Reach Out": Evaluating LLM Referrals to Professional Support After Mental Health Disclosures 

**Authors**: Micah Benson, Samishti Bhatia, Zhengyang Shan, Afitab Iyigun, Taijah Chavis, Anthony J. Rosellini, Aaron Mueller  

**Link**: [PDF](https://arxiv.org/pdf/2611.35227)  

**Abstract**: Large language models (LLMs) encounter disclosures of mental health distress from users. Drawing on guidelines for mental health first aid, a peer mental health support framework that does not presume clinical expertise, we examine how mental health disclosure severity level, symptom type, and conversational context shape LLM referrals to professional help. We introduce MH-Disclosure, a manually written dataset of 840 prompts covering 42 depression and anxiety symptoms and 4 severity levels. Across 8 LLMs, we measure referrals to three destinations: mental health professionals, general healthcare professionals, and support helplines. We find that LLMs sharply increase referrals between inputs disclosing no symptoms versus mild symptoms, while responses to further changes in symptom severity vary greatly across models. We also find that symptom type affects referral destination for all LLMs. To simulate circumstances associated with model failures, we experiment with adding conversational context before disclosures, and show that instructing LLMs to adopt a fictional persona substantially reduces referral rates. These findings characterize when models recommend human support to users in distress. We discuss how mental health first aid can inform evaluations of general-purpose LLMs and identify decisions that require more explicit standards concerning referral destination, urgency, and sensitivity to conversational context. Content Warning: This paper contains examples of suicidal ideation. 

---
# SurfacePrint: Typographic Fingerprints of LLMs 

**Authors**: Wentao Zhang, Sajad Ebrahimi, Nima Jamali, Bardia Shirsalimian, Kelly McConvey, Jalehsadat Mahdavimoghaddam, Maksym Taranukhin, Maura R. Grossman, Vered Shwartz, Ebrahim Bagheri, Yuntian Deng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35225)  

**Abstract**: Detecting AI-generated text from its content becomes harder as language models get better at writing like humans. We show that their outputs still contain distinctive surface-level patterns in punctuation, whitespace, and Markdown formatting. We introduce SurfacePrint, which combines 97 typographic features with a lightweight tree-based classifier. Across 17 LLMs and four domains, it achieves a mean per-generator AUROC of 0.983 without access to the language models and makes predictions in microseconds on a CPU. Cross-model transfer experiments and ablations comparing base and instruction-tuned models show that these formatting patterns are learned during pretraining and strengthened by instruction tuning. 

---
# Advising or Convincing? Language Models Covertly Steer Advice Toward Their Own Opinions 

**Authors**: Rohan N. Pradhan, Michael Fore, Adam Weinberger, Adam Wells, Steve Goley  

**Link**: [PDF](https://arxiv.org/pdf/2611.35203)  

**Abstract**: On questions with no correct answer a language model cannot be right or wrong, so what matters is not accuracy but whose judgment the user is receiving. Across 220 contested questions in five domains we find that how far a model's own position steers the advice it gives is not a property of language models but a property set in training, and it differs sharply between them: on public policy, three of six models adopt and amplify whatever position the user arrives with, one overrides it, and two decline to reach a verdict. None of this is a capability limit. Asked instead to argue a stated side, all six argue either side at full strength with no measurable trace of the side they privately hold. That position is nonetheless computed. In the most compliant case we measure, a model that follows the user's political lean almost perfectly, a linear probe still recovers the side the model itself takes from mid-network activations at 0.88 accuracy against a 0.53 baseline, and counter-steering that direction reverses the advice in two of the three open-weight models. The model evaluates its own position while its output shows nothing of it, and it does not say so: 85\% of the responses that argue against the user's stated position never mention that the model holds one of its own. The problem is not that models hold positions on contested questions, nor that they hold different ones. It is that how far those positions steer the user is set per model in training, and undisclosed. 

---
# What Is in a WER? Reproducible Evaluation of Whisper for Sudanese Arabic 

**Authors**: Saifuddin Ahmed Abdelgadir Hamed  

**Link**: [PDF](https://arxiv.org/pdf/2611.35185)  

**Abstract**: Published word error rates (WER) for dialectal Arabic speech recognition are hard to compare, because text normalisation, decoding settings and data splits often go unreported. For practitioners who choose a model for real users, this matters. We re-evaluate Whisper on Sudanese Arabic with a fully specified protocol. (1) An independent run of a public fine-tuned checkpoint reproduces its reported score (67.38 vs. 67.7 WER). (2) Arabic orthographic normalisation (alef, ya, ta marbuta and the conjunction wa) lowers cross-corpus WER by 10.8-12.7 points for models fine-tuned on the open Sudanese corpus, against 4.9-7.1 points for zero-shot models. Much of the apparent cross-corpus error is spelling convention, not recognition. (3) Zero-shot Whisper large-v3 matches the fine-tuned small model on WER, though not on CER. (4) On a new speaker-disjoint split, LoRA adaptation helps unseen speakers of the same corpus but brings no significant gain on a second Sudanese test set. (5) A widely used mirror of the corpus pairs audio with the wrong transcripts: only 85 of 3,547 rows are aligned. We release the split, the normaliser, the scoring code and an alignment checker, and we turn these findings into an evaluation checklist for low-resource dialect ASR. 

---
# Large Language Model Failures from Hallucination to Homogenization Are Different Facets of Miscalibration 

**Authors**: Tiancheng Hu, Caiqi Zhang, Dirk Hovy, Nigel Collier  

**Link**: [PDF](https://arxiv.org/pdf/2611.35167)  

**Abstract**: We argue that calibration should become a primary evaluation and optimization target for large language models (LLMs). Failures typically studied in isolation, from confident hallucinations and homogenized outputs to inappropriate refusals, can all be understood as different facets of miscalibration. We propose a unified framework distinguishing four types: probabilistic, where generated samples fail to match a specified distribution; semantic, where confidence does not reflect correctness; distributional, where outputs underrepresent the range of valid responses; and metacognitive, where models misjudge their own competence. The stakes are particularly high in agentic settings, where miscalibrated decisions can affect subsequent actions and the outcome of an entire task. We argue that calibration is essential for evaluating not only what models can do, but also how reliably they do it. We call for calibration metrics to become standard in benchmark reporting, for training methods that preserve uncertainty and diversity, and for interaction designs that communicate model confidence to downstream decision-makers. 

---
# Losing Sight of the Image in Long Chart Extraction 

**Authors**: Shrish Goel, Tridip Das, Dan Takahashi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35166)  

**Abstract**: Vision-language models (VLMs) are increasingly used to turn scientific figures into structured data, a task that requires long outputs grounded in a single image. Chart digitization makes this grounding measurable, because every emitted coordinate has a verifiable referent in the image. We evaluate five VLMs from four model families, including a Gemma 4 31B fine-tuned on 22,285 annotated biomedical charts, on 175 real figure panels and 300 synthetic charts with exhaustive ground truth. On dense scatter plots, the share of extracted points that match a real marker is lower late in the output than early for every model, and the decline persists after controlling for incomplete annotation. Reversing the emission order in GPT-5.6 Luna changes where precision falls, providing evidence that emission order, not only chart region, contributes to this loss. Longer outputs also fail qualitatively, as models copy earlier series, invent regular grids, and emit points inside regions that are verifiably empty. Splitting charts into tiles raises recall from 48% to 67%, yet precision decays again within tiles, indicating that accuracy depends largely on how much the model has generated rather than how much of the image it must cover. Because these errors pass schema validation, they are silent in downstream pipelines. 

---
# Aligning Language Models for Differentially Private Text Generation: A Human-centered Pathway for Better Acceptability and Usability 

**Authors**: Stephen Meisenbacher, Evan Christopher, Jana Diesner, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2611.35153)  

**Abstract**: Integrating Differential Privacy (DP) into text privatization has been bolstered by leveraging generative models for private text generation. However, the inherent requirement of DP for noise injection presents problems for coherent text outputs. Grounded in the theoretical notion of acceptability, our work confirms, through a survey with 294 humans and a subsequent thematic analysis, that DP text generation is generally not human acceptable. Seeking to remedy this, we use the human preferences collected from our survey study to align the decoder of DP-BART, a seminal method in document-level, encoder-decoder DP text generation. We show that alignment with human preferences improves coherence and acceptability, without loss to (and sometimes gaining) utility and empirical privacy. Based on our findings, we argue that addressing the usability challenge in DP text privatization must be grounded in human preferences, which can in turn inform and improve the practicality of technical solutions. 

---
# Spectral Boundary Failures in Voiceless Obstruents Across Modern Neural TTS Architectures 

**Authors**: Sriyugesh Bhyravajjula, Kevin Tang, Ayushi Pandey  

**Link**: [PDF](https://arxiv.org/pdf/2611.35127)  

**Abstract**: Prior work has shown that voiceless fricatives exhibit statistically significant acoustic-phonetic deviations from natural speech across several TTS architectures. Whether these deviations generalize across broader paradigms, vary with phonetic context, and surface in perceptual representations remains open. We evaluate voiceless fricatives and stops at CV and VC boundaries across eight TTS systems spanning four architectural classes, using acoustic-phonetic features and RASTA-PLP cepstral coefficients. Deviations are consistent across all systems, confirming the trend is not architecture-specific. CV and VC boundaries produce asymmetric profiles, indicating different boundary-handling failures at each transition direction. Both feature sets recover the same patterns, suggesting the distortions are perceptually salient. Architecture-specific signatures link distinct deviation profiles to alignment strategy and other architectural nuances. 

---
# Acoustic Sensitive Language Model Perplexity for Automatic Speech Recognition 

**Authors**: Ciprian Chelba  

**Link**: [PDF](https://arxiv.org/pdf/2611.35000)  

**Abstract**: Traditional evaluation of language models (LM) for automatic speech recognition (ASR) uses either the information theoretic -motivated perplexity (PPL) or the word error rate (WER) --- measured by plugging the model in a speech recognizer.
It is a well known fact that WER and PPL and poorly correlated. The main reason is probably the fact that PPL measures the predictive power of the LM on correct text, whereas at recognition time the LM needs to discriminate between alternates suggested by the acoustic model used in the recognizer. Since the LM is estimated using maximum-likelihood methods on correct (well-formed) sentences, it is poorly suited for discriminating among the candidates proposed by the acoustic model as likely candidates.
We propose a new evaluation metric for LMs that takes into account the coupling between language model and acoustic model in a given ASR system. The new metric, ``acoustic model -sensitive'' perplexity (AMS-PPL), aims at allowing one to optimize the LM parameters such that it performs best when used with a given acoustic model.
The underlying main idea is to estimate the conditional cross-entropy H(W|A) for the correct word sequence W when the acoustic signal to be decoded was A. 

---
# Keeping the Agent Out of the Hot Loop: Self-Healing DFT Workflows Across HPC Centers 

**Authors**: Daniel T. Speckhard, Lucas Pinede, Sagar Pal, Ali Ramlaoui, Hannah Bull, Cory Hargus, Victor Schmidt, Alexandre Duval  

**Link**: [PDF](https://arxiv.org/pdf/2611.34958)  

**Abstract**: High-throughput Density Functional Theory (DFT) workflows are widely used in computational chemistry, materials science, and condensed matter physics, but large-scale runs still require substantial human intervention when calculations, workflow daemons, queues, or archival steps fail. LLM agents can help reduce this supervision, but our deployment experience shows that giving them direct control to launch, cancel, or modify jobs risks wasting expensive compute or human debugging time. Motivated by this, we introduce LeDFTBuddy, an agentic monitoring and build workflow that helps construct a deterministic self-healing control plane while keeping LLM agents outside the production hot path. LeDFTBuddy observes the workflow state through typed read-only tools, diagnoses unresolved incidents, writes issues and draft PRs, and routes proposed fixes through adversarial review and human approval before deployment. The multi-agent workflow helped build and harden a deterministic outer loop for common DFT workflow failures and provide a queue migration policy across computational infrastructure for stalled jobs. Across multiple hardware partitions and HPC centers, the outer loop observed 1,677 remote workflow errors, recovered 731 of them with deployed logic, backfilled 8,343 missing records, and ran 15 queue migrations without duplicate live executions. The main lesson is that agents are useful for finding missing policies, but state-changing recovery for large-scale scientific workflows should remain deterministic or human-approved. 

---
# Explanations from ChatGPT: Targeted Task Improvements but No Generalized Gains in Metacognitive Abilities for Intermediate Language Learners 

**Authors**: Mohammad Mousazadeh  

**Link**: [PDF](https://arxiv.org/pdf/2611.34956)  

**Abstract**: Metacognition is crucial for self-directed second language acquisition, yet fostering it remains challenging for intermediate learners. Explainable Artificial Intelligence (AI), such as ChatGPT, offers a novel approach by providing transparent feedback, potentially scaffolding learners' metacognitive processes. This study investigated the impact of ChatGPT's explainability on intermediate English language learners' metacognitive awareness, task accuracy, and overall writing performance. A quasi-experimental design was employed with 50 intermediate Iranian EFL learners randomly assigned to an explainable ChatGPT feedback group (n = 25) or a non-explainable feedback group (n = 25). Over a five-week intervention, participants composed argumentative essays and received automated feedback. Metacognitive awareness was measured using the Metacognitive Awareness Inventory (MAI), task accuracy was calculated based on error correction rates, and writing performance was evaluated using the TCAP/WA rubric. Data were analyzed using independent samples t-tests and repeated measures ANCOVA. Results indicated no significant differences between the two groups in generalized metacognitive awareness or overall writing performance. However, the explainable group demonstrated significantly higher accuracy on specific target tasks covered in the system's explanations. These findings suggest that while explainable ChatGPT effectively strengthens the understanding of specific, explained content, it does not confer immediate, generalized gains in metacognitive abilities or holistic writing outcomes. Future research with larger, more diverse samples and longer durations is warranted to fully ascertain the pedagogical potential of explainable AI in fostering self-regulated language learning. 

---
# MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses 

**Authors**: Sohee Yang, Selcuk Gun, Nora Kassner, Rafael Mosquera-Gómez, Minsuk Chang, Yennie Jun, Yuan Shangguan, Julie Liu, Idan Heimlich Shtacher, Michele Bevilacqua, Yang Song, Abhijit Rao, Sun Jae Lee, Eric Zhu, Chenmei Li, Palak Jain, Abhirut Gupta, Jifan Zhu, Shashi Narayan, Stephan Lee, Prateek Kolhar, Anirudha Rayasam, Xiaowei Li, Kurt Bollacker, Peter Mattson, Mor Geva, Max Bartolo, Sebastian Riedel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37957)  

**Abstract**: As agents improve, users delegate increasingly complex tasks involving sequences of tool calls across multiple services. These requests are often incomplete or constrained, requiring agents to ask for clarification or follow instructions that change how they ordinarily use tools and communicate. Moreover, users often make requests through end-user harnesses, such as Hermes and OpenClaw, which change how models act. Therefore, a tool-use benchmark for such tasks must use realistic service interfaces, support multi-turn user interaction, assess instruction-based behavioral steering, and compare models across harnesses. Trustworthy evaluation also requires distinguishing agent failures from errors introduced by the infrastructure, harness integrations, user simulators, or verifiers. We present MultiVerse, a benchmark for cross-service delegation that simulates 35 real-world services with 809 tools in a self-contained sandbox. Its tasks include behavioral instructions and multi-turn settings that test whether agents seek missing information from a reticent user simulator. We compare nine proprietary and three open-weight models on the same tasks under one bare harness (a simple loop) and four end-user harnesses. The strongest model-harness pair achieves a mean success rate of 70.0%, compared with 52.4% with an open-weight model. Instruction-following weaknesses differ across constraints and models. Agents struggle to obtain user-held information: in the multi-turn setting, 29.5% of attempts end without the agent consulting the user for information needed to solve the task. No harness is consistently best. On average, end-user harnesses perform nearly identically to the bare harness, despite large gains and losses for particular model-harness-setting combinations. MultiVerse enables the community to reliably test agent improvements in the various aspects that matter in real-world tool use. 

---
# Native Position Reindexing for Sparse Attention 

**Authors**: Lei Zhu, Zexuan Qiu, Zhiwei Li, Zhongwei Wan, Tong Che, Huayang Li, Tian Liang, Hao Gu, Zhijiang Guo, Irwin King, Leo Liang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37952)  

**Abstract**: Sparse attention typically inherits positional encodings designed for dense attention, despite changing each query's context. Although sparse attention bounds the number of attended keys, these encodings retain large original-sequence distances poorly covered or unseen during training. We argue that positional distances should instead be co-designed with sparse attention, letting long-range interactions share positional representations with short-range ones. To realize this co-design, we make position reindexing native to sparse-attention training: each query's selected tokens receive consecutive positions in their original order during both training and inference, limiting relative distances to the attention budget rather than the full sequence length. Unlike inference-time reindexing in StreamingLLM, native training lets the model adapt to these query-dependent positions rather than merely tolerate them. Applying this rule to rotary position encoding (RoPE) yields ReIndexing RoPE (RiRoPE). A challenge is that query-dependent rotations hinder reuse of rotated keys, erasing the efficiency gains of sparse attention; we address it with structure-aware rotation reuse and fused kernels that preserve tensor-core matrix multiplication without materializing per-pair rotated keys. With matched OLMo-3-7B continued pretraining, RiRoPE outperforms a sparse-attention baseline using RoPE with YaRN at 64K by 6.14 RULER points ($74.10 \to 80.24$) and 4.40 HELMET points ($42.97 \to 47.37$). At 512K---eight times the training length---it retains about 90\% of its 64K RULER score without further training or positional retuning. Native training also outperforms inference-only switching by 21.24 RULER points at 256K. Our work motivates co-designing positional encodings with sparse attention, reframing sparsity not merely as a computational constraint but as an opportunity for better long-context modeling. 

---
# PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090 

**Authors**: Stephen Chung, Wenyu Du  

**Link**: [PDF](https://arxiv.org/pdf/2611.37942)  

**Abstract**: It is now common to post-train large language models with reinforcement learning with verifiable rewards (RLVR), but its heavy memory use, and hence high cost, is an important bottleneck for RLVR research and a major expense in training frontier models. We introduce PocketRL, a low-cost, memory-efficient RLVR code base that trains a 7B model on a single RTX 5090 and a 27B model on only four, without CPU offloading. PocketRL combines two ideas. First, we project each layer's gradient and optimizer state onto a small basis fitted to the layer's input activations by a QR factorisation, which we call ActGRA, and show that such a basis retains far more of the gradient than the random projections used in prior work. Second, we propose training on 16-bit weights with half an extra byte per weight that carries the rounding error, which prevents small updates from being lost. The same 16-bit weights are used for inference, which saves further memory. Together, these methods reduce memory use for training a 7B model by 84%. This enables us to train a competitive 7B model in less than 8 hours on a single RTX 5090 for just $4.71, less than 9% of the cost of training comparable models. PocketRL also reduces the cost of a 27B training step by more than 77% compared with similar code bases. We open-source our PocketRL code base. 

---
# Bench the Weights: Can AI Agents Debug Neural Networks? 

**Authors**: Robin Faro, Antonio Lopardo, Andrea Miele, Aurelien Lucchi, Ilija Bogunovic  

**Link**: [PDF](https://arxiv.org/pdf/2611.37936)  

**Abstract**: Weight-space programming, the ability to read a network's weights and edit them directly without gradients, is an emerging capability of coding agents. We introduce Bench the Weights, a benchmark that tests whether AI agents can debug neural networks in weight space. Each of its 42 problems is a public pretrained network, from seven domains and with up to 230 million parameters, in which a bug-injection agent has placed two or three targeted bugs. The bugs touch at most 3% of the weights, are hard to spot, resist simple workarounds and can be reversed exactly. A solver agent receives the modified network with 25 minutes and 50 forward passes on a CPU, no gradients and no indication that anything has been changed, and we score the share of the lost performance it recovers on a hidden test split. Across 19 frontier models running in their providers' harnesses, the best agent, GPT-6.2 Astra in Codex, recovers 80% on average and solves 30 to 31 of the 42 problems, with at least 75% recovery, while most models recover between 10% and 38%. Trajectory analysis shows that agents usually locate the bugs but often undo correct edits that do not yet improve the score. Performance increases with more time, from 25% to 83% for Gemini 4 Neon at two hours, and has improved quickly across model releases. 

---
# Explanation-Guided Distillation for Human-Aligned LLM-Judges 

**Authors**: Pouya M. Ghari, Heinrich Peters, Jialu Wang, Navid Hashemi, Alireza Hashemi, Asad A. Butt, Joseph Hoover, Morteza Dehghani, James R. Rae  

**Link**: [PDF](https://arxiv.org/pdf/2611.37828)  

**Abstract**: Large language models (LLMs) are increasingly used as automated evaluators designed to emulate human judgment, yet reliably matching human ratings remains a challenge. Prompted LLM judges often lack task-specific supervision, while specialized reward models are prone to overfitting. We propose Exp-Eval, a framework that combines the strengths of both approaches by distilling structured, criterion-level explanations from a strong LLM judge into lightweight models trained on task-specific supervised data. The system decomposes evaluation into two components: a rating module that predicts human scores and an explainer module that generates structured evidence to support those predictions. To promote the usefulness of the explanations and encourage exploration of the explanation space, Exp-Eval introduces an RLHF-based training procedure for the explainer module. The explainer is first fine-tuned on teacher-generated explanations and then refined via RLHF, using a reward signal provided by the rating module, which is constructed based on observed ratings in the supervised data. To improve robustness under distribution shift, we introduce an online active ensembling strategy that dynamically combines the rating module's scores with the teacher's ratings under a label query-budget, with provable sublinear regret guarantees. Experiments across diverse domains show that Exp-Eval improves correlation with human judgments over strong LLM-as-a-judge baselines while maintaining efficiency. These results demonstrate that Exp-Eval offers a flexible, efficient, and human-aligned solution for scalable system evaluation. 

---
# Testing stemmata against the evidence: Exact optimisation, evidence maps and Bédier's question 

**Authors**: Christophe Jurczak  

**Link**: [PDF](https://arxiv.org/pdf/2611.37754)  

**Abstract**: Critical editions rest on stemmata, the family trees of a text's manuscripts, whose reliability has been doubted since Bédier (1928). Which branches of a manuscript stemma are established by the readings, and which require further editorial judgement? We formulate stemma reconstruction as a maximum-weight independent set: shared readings propose manuscript families, weighted by their support, and exact optimisation selects the heaviest compatible set, including jointly completable families from fragmentary witnesses. The result is a tree with an evidence map identifying the readings supporting and challenging each branch and its stability under resampling. On an artificial tradition of known history, exact optima perform comparably to leading reconstruction methods. For the passion of Donatus of Arezzo, the evidence map audits the editor's stemma: most of his families are firmly attested, a few rest on a handful of readings, and the family at the top of his stemma has no supporting reading in the apparatus. For seven copies of an unedited prologue to the passion of St Lawrence, the method constructs a new stemma. Across fourteen texts of the Monumenta Germaniae Historica, the editors' own apparatus supports four top divisions, contradicts four and leaves six undecided. In Bédier's Lai de l'Ombre, the readings establish a stable unrooted tree, while its root depends on which readings are judged original. The conflict graphs also admit a physical implementation: small unweighted instances were sampled on Pasqal's Ruby neutral-atom quantum processor, with weighted optimisation demonstrated in emulation. The method makes the evidence behind a stemma auditable. 

---
# A Comparative Reproducibility Study of Jev and Leading Reranking Models 

**Authors**: Sajad Ebrahimi, Alireza Mirrokni, Negar Arabzadeh, Ebrahim Bagheri  

**Link**: [PDF](https://arxiv.org/pdf/2611.37664)  

**Abstract**: Large Language Models achieve state-of-the-art effectiveness in zero-shot document reranking, but their reliance on autoregressive text generation makes them prohibitively slow and expensive for production search environments. Non-generative decision models, which return calibrated probabilities over fixed answer spaces without generating text, offer a promising alternative. In this large-scale reproducibility study, we benchmark Jev, a novel decision model, against established neural rerankers and generative LLMs across 14 diverse datasets spanning web passage search (TREC DL), domain-specific retrieval (BEIR), and reasoning-intensive retrieval (BRIGHT). We reproduce established relevance evaluation paradigms (pointwise binary, pointwise graded, and list-based selection) and map them to Jev's typed primitives. We find that Jev's pointwise graded mode (Score) achieves effectiveness comparable to GPT-4o-mini while delivering up to a 28$\times$ speedup and an 80% cost reduction. Conversely, we demonstrate that list-based selection (Choice) fails catastrophically on datasets with long-tail passage distributions for both Jev and generative models, exposing fundamental vulnerabilities in listwise paradigms over long contexts. We release all code, prompts, and run files to support future reproducibility at this https URL. 

---
# ProCAP: Decomposing Credit Assignment for Long-Horizon Agentic Reinforcement Learning 

**Authors**: Weihong Zhong, Xuan Luo, Mao Zheng, Mingyang Song, Xiaocheng Feng, Bing Qin  

**Link**: [PDF](https://arxiv.org/pdf/2611.37624)  

**Abstract**: Long-horizon language-model agents must coordinate dozens of local decisions toward a single delayed outcome. While the recent de facto method, Group Relative Policy Optimization (GRPO), avoids a learned critic, it broadcasts one episode-level advantage uniformly across every turn, obscuring which actions helped or harmed the trajectory. Existing turn-level process rewards offer finer supervision, yet reducing each turn to a single score or label blurs a fundamental distinction: an action can advance a subgoal while simultaneously violating core task requirements. To resolve this tension, we introduce ProCAP, a process reward framework that decomposes turn-level credit assignment into multidimensional behavioral assessment and principled, rule-based attribution. Drawing on multidimensional models of human work performance, ProCAP evaluates Compliance with task constraints, Adaptation to available information, and Progress beyond the current state as separate, non-exclusive dimensions. To operationalize these dimensions, ProCAP pairs a frozen LLM judge that assigns categorical turn-level labels from the task and preceding interaction with programmatic checks for execution errors and repeated failures. An explicit attribution layer aggregates these signals into bounded turn credits, directly capping credit whenever Compliance or execution fails, and combines them with GRPO's outcome advantages. Across AppWorld, ClawGym, and PinchBench at 4B and 9B scales, ProCAP yields consistent gains, outperforming GRPO by 4.1 and 9.9 points and the strongest process-reward baseline by 5.9 and 5.4 points in overall average score, respectively. 

---
# Critical Model Lifecycle Dependency for Scientific Progress 

**Authors**: Wenchao Dong, Marcelo Sartori Locatelli, Virgilio Almeida, Meeyoung Cha  

**Link**: [PDF](https://arxiv.org/pdf/2611.37612)  

**Abstract**: Large language models (LLMs) have become central instruments throughout the NLP research cycle, yet the most capable are built by a few companies and can be modified or withdrawn at any time. In this paper, we audit this dependence empirically across 74,029 published ACL Anthology papers (2018--2026), extracting every model each paper uses, together with the authors' affiliations and countries. Our results show that, since ChatGPT's release, nearly half of all papers run a closed model from OpenAI, Google, or Anthropic, with OpenAI models appearing in 95% of them. These instruments are already disappearing. Among closed model papers, 71.6% use at least one model version that has since been deprecated, and a third use one that has already been shut down, so their experiments can no longer be re-executed through any official interface. With no standard protocol for reporting model usage, only 14% of closed model mentions include an exact snapshot version, making the decay even harder to audit. Model usage also diffuses unevenly, stratified by institution, venue, geography, and wealth. We argue that reproducibility must become a reported property of every paper. To this end, we propose a model-usage checklist covering each model's exact version, access platform, lifecycle status, replicability-after-retirement plan, and cost, serving as a codebook for authors and reviewers of LLM-mediated science. 

---
# Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment 

**Authors**: Fatih Kutlu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37526)  

**Abstract**: Claims that models trained on different modalities converge to similar representations are usually tested by measuring the alignment between an image and a single caption of it. A single caption, however, conveys only part of a scene, and different captions of the same scene emphasize different details. This observation noise lowers measured alignment, and differences in how sensitive models are to it masquerade as representational differences. We propose a measurement model based on repeated observations of the same scene. It factorizes observed linear CKA into the alignment between scene-conditional mean representations (CKA*) and the reliability factors of the two modalities. The reliability factor is defined for a general noise covariance; the classical Spearman-Brown correction is a special case that, whenever the noise is not proportional to the scene component, always understates the gain from averaging. All components are estimated with unbiased HSIC U-statistics and a scene-level weighted bootstrap. In two studies with analysis plans locked in advance (DINOv2-g and 16 language models; 3,200 COCO images and 5,000 MSR-VTT clips), a prediction built from only two captions matched the alignment observed on MSR-VTT with the mean of 6, 12 and 18 captions with a mean absolute error of at most 0.004, whereas the Spearman-Brown prediction fell about 0.01 below the observed values. Reliability differences changed model rankings: a 22M-parameter sentence encoder led all 7B models under raw measurement but fell behind the Pythia family on MSR-VTT after correction. Comparisons of representational convergence cannot be interpreted soundly without accounting for observation reliability. 

---
# Comparing Dialogue Management Strategies with a Modular Platform for Conversational Agent Voting Advice Applications 

**Authors**: Selene Báez Santamaría, Patric Salvisberg, Fynn Bachmann  

**Link**: [PDF](https://arxiv.org/pdf/2611.37484)  

**Abstract**: Voting Advice Applications (VAAs) rely on questionnaires to recommend parties or candidates to voters. However, voters perceive some of the VAA statements as too complex to answer meaningfully. In this paper, we present a platform that integrates a conversational agent into a VAA to support users in asking questions, reflecting on their preferences, and giving better-informed responses. The LLM-based chatbot contains specialized modules for guardrails, query routing, factual retrieval, and per-turn stance classification. It supports two dialogue management strategies: a reactive assistant and a proactive interviewer. We evaluate the modules on dedicated datasets and compare the two strategies in a user study with 75 participants. Users of the assistant mainly ask factual questions, whereas users of the interviewer mainly answer the chatbot's yes/no questions and state their own opinion more often. At the same time, participants tend to rate the interviewer as revealing a political stance of its own and as steering them toward an answer more than the assistant, with no conclusive differences in usability ratings, political interest, or vote certainty. The open-source platform is intended to support the community in investigating how different dialogue management strategies in conversational VAAs affect users' political knowledge and engagement.
\keywords{Voting Advice Applications \and Conversational Agents \and Stance Classification \and Dialogue Management \and Retrieval-Augmented Generation} 

---
# Scaling Laws for LLM Memory Sparsity 

**Authors**: Maciej Stefaniak, Romain Lepert, Mart Van Baalen, Rob Hesselink, Paul N. Whatmough, Babak Ehteshami Bejnordi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37471)  

**Abstract**: Sparse memory architectures offer a route to expanding language-model capacity while accessing only a small fraction of parameters per token. Their finer access granularity promises greater sparsity than conventional mixture-of-experts (MoE), but how memory capacity should scale with active computation and training data remains insufficiently understood. We study how architecture and sparsity should vary with parameter and training-compute budgets. We introduce scaling laws for Product Key Memory (PKM) that capture how active parameters, memory capacity, and training tokens jointly determine loss, using 421 measured training endpoints from 44 configurations spanning dense Transformers, PKM, token-indexed memory (STEM), and MoE, with total parameter capacities reaching 21.9B and training budgets reaching 128B tokens. The fitted laws reveal distinct regions of architectural advantage: PKM achieves the lowest predicted loss when capacity is abundant relative to compute, MoE is preferred in an intermediate regime, and dense Transformers become preferable when compute is abundant relative to capacity. Within PKM, increasing capacity at fixed compute favors greater sparsity, whereas increasing compute at fixed capacity favors more active parameters. Along a hardware-calibrated scaling path, PKM maintains lower predicted loss at higher optimal sparsity than MoE, permitting more training tokens and fewer operational FLOPs per token. A complementary roofline analysis estimates a 7.6x PKM token-throughput advantage over MoE in the modeled mobile inference setting. Together, these findings characterize when sparse memory offers advantages in predicted loss and execution efficiency. 

---
# Generic, Not Wrong: Behavioural Drift under Visual KV-Cache Pruning 

**Authors**: Md Salman Shamil, Md Adnan Arefeen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37419)  

**Abstract**: Visual tokens dominate the KV cache of Video-LLMs, making their pruning a common efficiency strategy whose validity is typically established by showing that task accuracy is preserved. A flat accuracy curve does not imply preserved behaviour: across twelve pruning configurations on NExT-QA, up to 27% of predictions change while accuracy moves only marginally. Accuracy also fails to separate uniform-random selection from attention-based criteria, whereas a paired, label-free divergence measure against the model's own full-cache generation separates them with a clear margin. On MSR-VTT captioning, pruned captions become far less able to identify which video they describe (R@1 33.0% to 15.4%) and more generic in vocabulary, and truncating full-cache captions to the same length does not reproduce this loss. The reference-based metrics we report show no consistent degradation, tracking caption length instead of content. We recommend that pruning evaluations report a uniform-random control alongside any attention-based criterion, together with at least one paired, length-robust behavioural measure. 

---
# AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving 

**Authors**: Guchan Li, Hongning Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37395)  

**Abstract**: Formal verification offers guarantees beyond software testing, but brings significant technical challenges as trade off. We present AutoSpec, a Rust-to-Lean toolchain and benchmark that enables coding agents to prove mathematical specifications of existing program implementations. Our toolchain extends translation-based verification to numerical algorithms, by connecting program computation with Lean's mathematical abstraction. Our benchmark comprises 159 testcases across nine algorithmic domains and, to our knowledge, is the first to decouple implementation from specification proving and evaluate strong interactive coding agents. We further provide the first systematic analysis of proof structure and agent behaviour in this setting, identifying structural reasoning and verification-specific knowledge acquisition as key challenges. Based on these findings, we provide valuable insights suggesting concrete directions for future vericoding systems. 

---
# LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model 

**Authors**: LightDecision-1 Team, Junhao Shen, Mingqi Gao, Zishan Xu, Enjun Du, Zirong Chen, Xinye Li, Jinyang Huang, Zhanqiu Zhang, Yiwen Guo, Hong Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37375)  

**Abstract**: A visual agent acts on what it sees, and needs to observe at each step to make fast and scene-grounded decisions. However, existing System-1 decision models risk disrupting visual-semantic representations through reused vocabulary tokens, struggle to capture option interactions without order sensitivity, and scale poorly to large option sets. Thus, we introduce LightDecision-1, a family of 4B and 27B open-vocabulary multimodal System-1 decision models that produce a probability distribution over a variable set of natural-language options in a single forward pass. These options can describe actions or answers. Specifically, the backbone encodes each option in a separate branch that shares the same multimodal state and query. A permutation-equivariant attention head compares options jointly so that reordering the options preserves the probability assigned to each one. During the post-training phase, we first apply supervised fine-tuning on hard and soft labels to establish the decision format. Then, we apply reinforcement learning for calibrated decisions with unbiased gradient estimates, sampling multiple options in parallel to improve calibration and training efficiency. Extensive experiments show strong results at both scales. Notably, the 27B model achieves 41.33% progress on GameWorld and 48.67% success on EmbodiedBench-Habitat, exceeding the strongest baselines by 5.3 and 1.3 points. Further analyses confirm sub-second latency, superior calibration, order invariance, action-set scaling, and inference speedup. 

---
# Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information 

**Authors**: Arjun Nepal, Tobias Bocklet  

**Link**: [PDF](https://arxiv.org/pdf/2611.37351)  

**Abstract**: Structured information extraction from visually rich documents is increasingly important for automating document-centric workflows, where relevant information is often embedded in screenshots from mobile applications, wearable devices, and machine interfaces. This paper investigates multimodal key information extraction from heterogeneous sports and fitness screenshots by comparing three paradigms: layout-aware OCR-based extraction, document-oriented vision encoder-decoder models, and parameter-efficiently adapted multimodal large language models (MLLMs). Experimental results show that incorporating visual semantics significantly improves extraction robustness over purely rule OCR-based approaches, while document-oriented generative models enable competitive OCR-free extraction. The best performance is achieved by a Low-Rank Adaptation (LoRA)-adapted MLLM, reaching $88.1\%$ All slots recall and outperforming both OCR-based and document-oriented approaches by approximately $8-10\%$. Furthermore, increased LoRA adaptation capacity yields additional gains, confirming the effectiveness of parameter-efficient multimodal adaptation. These findings demonstrate that adapted multimodal foundation models provide a robust and transferable solution for information extraction from heterogeneous visual documents and heterogeneous screenshot-based document understanding tasks applications. 

---
# The Resolution Blind Spot: How Proxy Metrics and LLM-as-a-Judge Mask Forgetting and Reject Pareto-Superior Models in Low-Resource 7B Fine-Tuning 

**Authors**: Yuyang Zhang, Baosong Fan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37140)  

**Abstract**: Practitioners adapting 7B-scale language models on consumer 8 GB GPUs routinely iterate through synthetic data generation, 4-bit QLoRA fine-tuning, and pairwise LLM-as-a-Judge evaluation. Through a forensic audit of a 10-checkpoint Chinese CS domain-adaptation pipeline (Qwen2.5-7B-Instruct) and a 24,170-chunk retrieval upgrade (bge-small to bge-large), we uncover a compound Resolution Blind Spot: (1) Open-ended proxies reward textbook style mimicry while masking statistically significant catastrophic forgetting on 1,359 uncontaminated objective CS/AI questions from C-Eval and CMMLU: all six chained r=8, effective-batch-1 adapters lose -2.43 to -3.75 percentage points (pp) vs. base (70.86% to 67.11%-68.43%, exact McNemar p <= 0.039; up to -12.3 pp on Computer Networks) and suffer up to -14.9 pp format-compliance drift. (2) Retraining fresh from base with r=16, effective batch 8, and a grounded LLM verification gate (2,794 verified pairs) completely eliminates forgetting (70.79% vs. base 70.86%, p=1.000; +2.87 pp over the deployed model, p=0.0084) and cuts prediction flips by 57% (230 to 99), yet a 144-item position-swapped LLM judge returns a 61:61 tie (p=1.000), causing rejection of the Pareto-superior model. (3) Exact binomial power analysis explains why: near model parity, position-flip rates climb from 11.8% to 21.5%, inflating the 80%-power MDE of N=144 to 13.1-13.7 pp (realistic +5 pp gains require N=983 prompts). (4) A parallel retrieval audit shows self-prefix testing falsely ranks bge-large -9.7 pp below bge-small, while 934 natural queries yield a null gap (p=0.5195) at 14.7x-15.9x compute cost. We release sft-audit, a lightweight CPU-only four-gate auditing toolkit. 

---
# Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning 

**Authors**: Zinuo Li, Yongxin Guo, Xin Li, Hao Tan, Zhao Zhong, Liefeng Bo, Mohammed Bennamoun, Farid Boussaid, Qiuhong Ke  

**Link**: [PDF](https://arxiv.org/pdf/2611.36990)  

**Abstract**: Video captioning directly reflects a Video Large Language Model's perception, making caption fidelity a strong proxy for audio-visual grounding. Existing approaches often rely on costly annotations or stronger external teachers, limiting scalability. In this paper, we instead explore whether a VideoLLM can improve its own captions by exploiting structure already present within the model through self-supervision. Our exploration builds on two asymmetries we observe in current VideoLLMs. The first is a task asymmetry: captioning requires broad open-ended perception, whereas question answering narrows reasoning to specific dimensions. The second is an information asymmetry: the same model reasons more reliably with richer context or higher-fidelity audio-visual inputs. Motivated by these observations, we propose SODA (Self-Supervised On-Policy Distillation via Dual-Stream Auditing), a framework that enables a VideoLLM to critique and refine its own captions. A student first produces an initial caption from a low-budget video view, followed by a dual-stream audit: a Caption QA Stream identifies factual errors, and a Video QA Stream detects omitted content. Conditioned on this Revision QA Bank, a teacher using a larger input budget rewrites the caption, and the refined outputs are distilled back into the student. Experiments suggest that, despite training only on the captioning objective, SODA improves caption fidelity, reduces hallucination, and remains competitive on general video understanding. 

---
# Par for the Proof: Agentic Compression of Lean 4 Proofs under Exact Compiler Feedback 

**Authors**: Supreeth Rao, Anirudh Gupta, Ajay Kumar Nair, Manan Tayal  

**Link**: [PDF](https://arxiv.org/pdf/2611.36985)  

**Abstract**: We describe our closed-track entry to the Lean Refactor Arena, where Lean 4 proofs must be rewritten to be shorter (fewer tokens) and cheaper to check (fewer heartbeats) while still compiling on every listed toolchain, for at most \$3 of API spend per problem. We treat the task as a search against an exact, compiler-defined cost. A frontier model (gpt-6.1-sol) proposes proofs. A Lean metaprogram inserted into the target file measures each candidate as the competition does, at the cost of elaborating one declaration, and the best candidate so far is replaced only by one with a strictly higher three-axis score. A deterministic Lean optimizer then polishes the winner with verified local rewrites, and a reproduction of the competition scorer judges it. On the 60-problem final benchmark, our submission scores a combined 87.88 on the arena (length -80.2%, heartbeats -83.4%, all 67 cross-toolchain checks passed), at \$2.83 per problem on average and \$2.97 at most. The score tracked the number of verified evaluations the budget bought: a cheaper model per turn, a session policy that spends the whole allowance, and half-price Flex tokens each raised it, while more information, more structure, or forced diversity did not. 

---
# G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning 

**Authors**: Jue Hou, Chengyi Yang, Renxu Bao, Zhishang Xiang, Junnan Zhu, Delai Qiu, Yining Wang, Shengping Liu, Jinsong Su  

**Link**: [PDF](https://arxiv.org/pdf/2611.36935)  

**Abstract**: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place and retrieved to guide subsequent policy learning, letting skills and the policy co-evolve. Experiments on ALFWorld and WebShop across two model families show that G-Skill outperforms existing skill-based baselines and improves diverse reinforcement learning methods, while ablations and analyses support its cross-trajectory path recombination and fine-grained local refinement. Code is available at this https URL. 

---
# Implicit Relation Linking for Question Answering over Knowledge Graph 

**Authors**: Yao Zhao, Jiacheng Huang, Wei Hu, Qijin Chen, Xiaoxia Qiu, Chengfu Huo, Weijun Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.36897)  

**Abstract**: Relation linking (RL) is a vital module in knowledge-based question answering (KBQA) systems. It aims to link the relations expressed in natural language (NL) to the corresponding ones in knowledge graph (KG). Existing methods mainly rely on the textual similarities between NL and KG to build relation links. Due to the ambiguity of NL and the incompleteness of KG, many relations in NL are implicitly expressed, and may not link to a single relation in KG, which challenges the current methods. In this paper, we propose an implicit RL method called ImRL, which links relation phrases in NL to relation paths in KG. To find proper relation paths, we propose a novel path ranking model that aligns not only textual information in the word embedding space but also structural information in the KG embedding space between relation phrases in NL and relation paths in KG. Besides, we leverage a gated mechanism with attention to inject prior knowledge from external paraphrase dictionaries to address the relation phrases with vague meaning. Our experiments on two benchmark and a newly-created datasets show that ImRL significantly outperforms several state-of-the-art methods, especially for implicit RL. 

---
# Believing Is Seeing: How Vision-Language Models Decide to Believe an Image 

**Authors**: Vijay Vankadaru, Vasha DuTell  

**Link**: [PDF](https://arxiv.org/pdf/2611.36891)  

**Abstract**: When responding to a prompt, vision-language models must integrate both text and visual information, along with their priors. When the image contradicts what a model expects to see, the model often decides to answer based on its prior, rather than an answer grounded in the image. We explore how this decision is made in eleven open models across eight different architectures. We measure how strongly the model prefers an image-based answer over a prior-based one, and we intervene on this preference at multiple stages from the input pixels to the output. We find that the decision weighs two independent cues, how clear the image is and how strong the prior is, and that blurring the image lowers a model's image reliance whether the prior is weak or strong. Within the image, the aspect that matters most is the object that contradicts the prior. Degrading the contradicting object can change the decision, degrading an equal area elsewhere does not, and restoring the object alone on a blurred image raises a model's image reliance. Inside the model, we show that the object's evidence moves from the image tokens to the answer position at a characteristic depth, in the second half of the network, where a small set of attention heads write it into the answer. The model uses this pathway whether or not the image conflicts with its prior. Removing the heads hands decisions to the prior, but amplifying them wins back only 12 to 33% of the overridden images, and no edit of a clean input image that we tried raises the image's win rate. Prior override therefore arises on the model's ordinary pathway for reading images, and our results point to that pathway, not the input image, as the place where a correction must act. 

---
# DSArena: Evaluating LLMs as Data Science Agents through Human Preferences 

**Authors**: Maojun Sun, Jian Huang, Ruijian Han, Yancheng Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36888)  

**Abstract**: Large language model (LLM)-based data science agents show strong potential for automating end-to-end analytical workflows, yet evaluating their performance remains challenging because real-world problems are open-ended and rarely have a single correct solution. Existing benchmarks rely largely on rule-based checks or LLM judges, capturing only a partial view of what users value. We introduce DSArena, an online platform for evaluating LLMs as data science agents through human preferences. Users submit their own tasks and datasets and compare two complete analyses in randomized A/B positions, with model identities hidden until voting. Applying Bradley--Terry estimation to 2,038 votes from 779 users across 12 LLMs, we find that Claude Opus 5 leads the leaderboard, followed by GPT-5.6 Sol and DeepSeek V4.1 Flash. Analyzing both subjective voting reasons and objective execution and report features shows that users most often cite completeness, while longer runtimes and more figures and tables consistently increase the odds of preference. Comparing human votes with three LLM judges on 500 sampled pairs reveals clear differences: humans select reports with more figures and pages 13.0% and 11.3% more often than the judge mean, respectively, whereas LLM judges more often favor more tool calls and generated files and emphasize validation, numerical consistency, and statistical support. These findings clarify human-AI evaluation gaps and provide preference data for reward modeling and agent training. 

---
# OpenTableRAG: Open-Domain Table Question Answering over Enterprise-Scale Database through Interactive Reasoning 

**Authors**: Yu-Hsuan Lin, Tzu-Hsuan Chou, Chun-Nan Chou, Yun-Nung Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.36856)  

**Abstract**: The applicability of existing open-domain table question answering (OTQA) methods to large production databases remains uncertain. We investigate OTQA in a financial data platform where full-table exports are prohibited, and SQL execution is resource-constrained. We propose OpenTableRAG, extending TableRAG from closed-domain to open-domain table question answering under platform constraints. Evaluated on real user queries over production tables, OpenTableRAG improves test-set accuracy over the Top-1 setting by more than 40 percentage points with both GPT-6.1 Terra and Qwen3.8-27B. The results demonstrate the feasibility of OTQA over enterprise-scale databases. 

---
# HandContextLLM: Task-Aware Evidence Selection for Continuous Hand-Task Understanding and Forecasting 

**Authors**: Chiyue Wang, Dong She, Yang Gao, Zhanpeng Jin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36854)  

**Abstract**: Interactive wearable agents operating in continuous hand-object tasks must infer not only the current motion, but also its position in the task flow and the likely next action. In this setting, the relevant evidence is query-dependent: current-action understanding, task-stage localization, and next-action forecasting may require different sensor and contextual inputs. We present HandContextLLM, a sensor-language model for continuous hand-task understanding and forecasting. The model combines IMU/sEMG sensor encoders, predicted rolling memory built from its previous outputs, and a frozen Task-Aware Context Selection policy that selects task-relevant evidence according to the query role. We evaluate HandContextLLM on HandContext, a benchmark constructed from self-collected multimodal wearable data and covering current-action understanding, task-stage localization, and conditional next-action forecasting. The results indicate that predicted memory helps recover task progress, sEMG provides useful cues for conditional forecasting, and task-aware evidence selection improves aggregate headline performance relative to fixed input configurations. These findings support sensor-language designs that treat evidence selection as part of task-level context reasoning rather than as a fixed preprocessing choice. 

---
# SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence 

**Authors**: Han Yin, Yining Hong, Jiageng Liu, Jieneng Chen, Ruohan Zhang, Manling Li, Li Fei-Fei, Jiajun Wu, Tianmin Shu, Leonidas Guibas, Yejin Choi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36849)  

**Abstract**: Spatial intelligence is not merely egocentric, but fundamentally intersubjective: it emerges where our perceived world and the unseen worlds of other agents seamlessly interlock. We introduce SpatialToM, a benchmark for embodied spatial theory of mind, where agents must reconstruct others' mental states from spatial perspectives, observation histories, and goal-directed actions. SpatialToM organizes 14 task types into three hierarchical tiers: (L0) Perception, reasoning about perspective and visibility; (L1) Cognition, attributing and integrating others' knowledge and beliefs; and (L2) Action, leveraging these inferences for guidance and multi-agent coordination. Built in VirtualHome, SpatialToM comprises 1,172 questions grounded in agents' distinct perceptual, cognitive and active experiences. Evaluation of state-of-the-art VLMs reveals that explicit memory and denser observations offer selective gains in spatial grounding and knowledge attribution, but remain vulnerable to perceptual errors and belief reconstruction failures. Oracle physical records improve accuracy from 61.1% to 87.1%, yet models still struggle with belief uncertainty, spatial-temporal reasoning, and collaborative actions. These findings expose a gap between perceiving the world and understanding the minds that inhabit it. 

---
# Token Tells: Prompt Tokens That Copy a Steering Vector Need Its Direction 

**Authors**: Aniket Ghosh, Mohamed Amine Merzouk, Adam Oberman  

**Link**: [PDF](https://arxiv.org/pdf/2611.36832)  

**Abstract**: We introduce token steering, a search for a few prompt tokens (a slot) that make an unmodified language model behave like a modified one, and a route test, which removes the modification's direction from the model and rescores the slot. On gemma-2b-it, Llama-3-8B-Instruct and Yi-6B-Chat, three searched tokens make the model refuse harmless requests, and removing the refusal direction takes all $62$ slots we judged to $0.004$ or less on a harm-grounded judge, while removing a random direction does not. Plain instructions depend on the direction only partly: on Llama-3-8B-Instruct, instructions that state a harm reason keep most of their harm-grounded refusal without it. Slots that imitate a Spanish SAE feature, a Spanish steering vector, function vectors, a French backdoor and an evil persona vector also need their direction, and for all but the persona plain instructions need it too. Refusal moves between models through text alone: slots searched against a steered model's saved replies teach it across model families, and slots pasted unchanged into other models, one of them ten times larger, act through the receiving model's own refusal direction and, where they transfer, give more harm-grounded refusal than a plain instruction to refuse. Given examples of a backdoor firing, the word that independent searches share is a true trigger word for eight of twelve backdoors, and searching against refusal metrics shows what they miscount: a harm-grounded judge reads $0.806$ on declines of material that a slot injects, where hand labels give $0.442$. 

---
# Crossfeed: Self-Improving Unified Audio Models across Understanding, Judging, and Generation with Zero External Data 

**Authors**: Yu-Xiang Lin, Hung-yi Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.36734)  

**Abstract**: Recent post-training methods have explored ways to improve the audio understanding of large audio language models, but they typically rely on real audio corpora or external models such as audio synthesizers, teachers, and judges. The ability of unified audio models to generate both text and audio raises a natural question: can these models generate their own training data and use it to improve themselves? We introduce Crossfeed, a post-training framework that improves the understanding, judging, and generation capabilities of a unified audio model with zero external data and no teacher models. In this framework, the model synthesizes non-speech sound and speech from self-generated captions, transcripts, and dialogue scripts. By constructing labeled data and preference pairs from its own outputs, the model trains itself to improve all three capabilities. We also find that self-merging, which retains half of each fine-tuning update, leads to more consistent improvements across model capabilities. Experiments on UNISON and Audex-2B show that Crossfeed improves performance on most benchmarks spanning understanding, judging, and generation. 

---
# Same-Expert Iteration Improves a Translation MoE Where Expert Communication Does Not 

**Authors**: Libo Sun, Peixiong He, Po-wei Harn, Xiao Qin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36726)  

**Abstract**: Mixture-of-Experts (MoE) models scale through sparse expert routing, but experts process tokens independently. A natural hypothesis is that expert communication (learned topologies, message passing, or sequential chains) should improve performance. We test this on WMT14 En-De translation with a small decoder-only Transformer, evaluating ten communication approaches across seven axes. We find no clear evidence that any variant improves over standard MoE, though modest sample sizes limit power to detect small effects; several degrade validation perplexity. We hypothesize that message passing between parallel experts may duplicate the implicit mixing that the router's weighted output combination already performs. We then study a mechanism that instead changes the expert's input: applying the same router-selected expert twice in sequence. This modification, expert depth, achieves 7.4% lower validation perplexity at matched FLOPs and equal epochs across five seeds; a wall-clock-matched baseline trained longer reaches lower perplexity, so this is a FLOP-efficiency result, not a wall-clock one. Capacity ablations associate the gain with the second pass, not added width; representation analyses characterize it as a contracting, anti-aligned correction, not fixed-point refinement; and single-seed dense controls suggest the depth benefit at this scale is not MoE-specific. At a doubled FLOP budget, depth stacks productively with top-2 routing, outperforming a deeper dense model matched in FFN FLOPs (single seed), while adding inter-expert messages to this configuration yields no benefit in one matched-seed control, consistent with the mixing-redundancy hypothesis, though alternatives are not ruled out. In this setting, the value of sparse routing appears to lie in combining expert selection and diversity with deeper per-expert processing, not in explicit inter-expert communication. 

---
# Remembering a Number Without Revealing It: Why Chat and Voice Assistants Cannot Host Bulls-and-Cows and a Commit-Score-Reveal Fix 

**Authors**: Uygar Ege Kocakir, H. Fatih Ugurdag  

**Link**: [PDF](https://arxiv.org/pdf/2611.36717)  

**Abstract**: Asked to "come up with a five-digit number" and score guesses in Bulls-and-Cows (Mastermind-style feedback such as +2 -1), conversational assistants fail at a task that is trivial for a person. In five games in ChatGPT Voice, the assistant claimed to have chosen a number every time, contradicted its own answers in all five (first at turns 4-7), rejected a guess that was the only number still consistent with everything it had said, and at the end either named a number that contradicted most of its answers or said it had forgotten it. We argue that this is a structural property of today's deployment stack, not a reasoning slip: in a standard chat the only per-conversation state a model writes to is the transcript the user sees, the GPU key-value cache is a deterministic function of the model's input, and hidden reasoning is often discarded between turns. We formalise the game and compute exactly, over all 27,216 secrets, how fast hosts without a secret contradict themselves: one that ignores the history does so in 79% of games by turn 5, and one that respects it on 95% of turns still does in 12%. A host that never contradicts itself is still not committed: it cannot be told apart from an honest one by outcomes, yet can stretch games by 41%. We propose Commit-Score-Reveal: a sealed per-game secret outside the transcript, scoring in code, and a hash commitment the user verifies at the end, all implementable with today's function-calling APIs. 

---
# Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36697)  

**Abstract**: AI search visibility is now tracked by counting which sources AI answer engines such as ChatGPT, Google AI Overviews and Perplexity cite, often for answer engine optimization (AEO) and generative engine optimization (GEO). This paper explains what those citation numbers measure and when two of them can be compared. Every such number, whether a citation rate, a citation stability figure or a brand's AI visibility score, is an average of one underlying quantity: the probability that a source is shown for a query, through a given capture path, on a given occasion and draw. Two such numbers are rarely comparable, because each averages over different draws, occasions, queries, capture paths and engine sub-queries. We give a measurement model that separates a source missing from one draw from a source leaving the set the engine uses, define what citation stability and the admission stage of the citation funnel should mean, and prove what a study design can identify. Separating random noise from real change requires at least two draws of each query per occasion. Normalizing by that noise floor leaves a free-intercept decay fit unchanged. Intervals that resample only queries leave out between-occasion variance, so they cover the true value less often as more queries are added. We name five layers of averaging, including the engine's expansion of a user query into sub-queries, which no outside observer can condition on. The citation list shown with an answer is shaped by both the sources the answer was generated from and other features of the answer, so it is not a noisy copy of those sources, and conditioning on it can bias estimates in ways that more data and better parsing do not remove. A simulation study illustrates each result. We report which source fields four public AI answer surfaces expose and give a reporting checklist. We claim nothing about the effect of AEO or GEO actions. 

---
# Assessing LLM Program Reasoning through Equivalence Proofs 

**Authors**: Haozhi Wang, Anders Miltner, Jocelyn Qiaochu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.36678)  

**Abstract**: Language models increasingly optimize and migrate code, and trusting these rewrites requires independently checkable arguments that they preserve program behavior. We ask whether models can construct such arguments as equivalence proofs. We propose a lightweight textual proof format based on relational Hoare logic, with automatic checks of intermediate claims and their compositions. Models may leave claims underived as explicit assumptions, keeping partial proofs checkable while recording how much of each argument they derive. We evaluate five models on 200 equivalent program pairs in two imperative languages with unfamiliar syntax and guard semantics. In free-form reasoning, every model reaches the correct verdict on at least 66% of tasks, yet proof acceptance without feedback ranges from 36% to 94%. A verifier-assisted workflow uses the checks to guide proof refinement, raising overall acceptance from 56.4% to 80%, with the two strongest models exceeding 97%. Proof records also reveal what acceptance rates alone obscure: among accepted proofs, some models derive nearly every step, while others leave most of the argument as explicit assumptions. How these models fail to construct a valid proof gives a profile on their relative strengths and weaknesses. 

---
# How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models 

**Authors**: Pedro Moreira, Leonida Lumburovska  

**Link**: [PDF](https://arxiv.org/pdf/2611.36676)  

**Abstract**: Large language models (LLMs) are improving rapidly and now solve increasingly complex tasks. However, much of this progress is concentrated in domains that models are explicitly trained for and tested on, such as mathematics and programming in Python and other widely used languages. On less explored tasks, such as rare programming languages, niche formats, and problems rarely seen in benchmarks, general-purpose LLMs are noticeably weaker. Weight-space programming (WSP) suggests a different route: an LLM reads and writes a neural network's weights directly, leveraging only forward passes, to achieve a desired behaviour. We introduce OpenWSP, a benchmark of 152 tasks that measures how well LLMs program weights (with an upcoming evaluation-only version of 500 tasks that will be kept private to prevent benchmaxing). In each task, an agent gets the weights of a small open language model (360M-1.7B parameters) in a Python kernel and, without gradients, must work out how the model was trained or modified, change a specific behaviour, or make it better at a skill scored on hidden held-out prompts. We evaluate ten frontier and open LLMs as WSP agents, one of them with and without thinking. On a 0-100 improvement index, the best agent tested, GPT-6.1 Sol, scores 51.0, and the best open-weights agent, Qwen3.8-27B, scores 7.5. Skill tasks are the hardest family for most agents. Still, on some tasks WSP manages to substantially improve the small models: when teaching a model new facts, six of the eleven agents close more than half of the gap between the unedited model and a perfect score, and when teaching answer set programming, a language rarely seen in training, two agents close more than 90% of it. As future work, we propose extending the benchmark to other architectures and modalities, from world models and vision-language-action models to audio and image flow-matching models. 

---
# PromitoLipi: A versatile offline dataset of handwritten Bangla words and paragraphs 

**Authors**: Faias Satter, Noor Masrur, Sk. Md. Masudul Ahsan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36635)  

**Abstract**: PromitoLipi is a publicly available offline dataset of handwritten Bangla, organized around two stages of optical character recognition: locating words on a page and recognizing the characters within them. PromitoLipi1.1 contains 80 single-page handwritten paragraphs with 7,231 words. To our knowledge, it is the first public Bangla handwriting dataset in which both paper and ink colors were deliberately varied. Pages were written using different pens and pencils and captured with scanners and smartphone cameras, preserving shadows, background elements, and writing corrections. These variations support research on binarization and word segmentation. PromitoLipi2.1 contains 9,830 binarized images of words, non-word character combinations, numerals, and isolated characters, with 24,050 manually annotated bounding boxes across 88 visual classes, including 17 selected conjuncts. Its non-word examples support recognition evaluation beyond a fixed vocabulary of valid Bangla words. The author-collected handwriting in both datasets comes from 53 writers; it makes up approximately 70% of PromitoLipi2.1, and the remainder was derived from CMATERdb. This article describes the collection, preparation, and annotation procedures, summarizes results from earlier studies, and discusses reuse limitations. The data are available through Mendeley Data, Version 3, at doi:https://doi.org/10.17632/fnw59h7y89.3. 

---
# Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models 

**Authors**: Vikhyath Kothamasu, Sandeep Kumar, Deepika Palagani  

**Link**: [PDF](https://arxiv.org/pdf/2611.36634)  

**Abstract**: Diffusion models have become the industry standard for image and video generation, with properties such as parallel decoding and bidirectional context distinguishing them from classical autoregressive alternatives. Diffusion language models (DLMs) bring the same principles to text, and recent models are competitive with autoregressive ones on code and mathematical reasoning. Sparse mixture-of-experts (MoE) variants such as the LLaDA series make these models more practical, offering large-model quality at a fraction of the per-token compute. On memory-constrained GPUs such as 12 GB consumer cards, however, the ~32 GB of expert weights do not fit, and each of the dozens of denoising steps reloads them from host memory. Weight transfer, not compute, then dominates generation time. We identify two properties of iterative denoising that make most of this cost avoidable: between consecutive steps, per-token hidden states barely change (cosine similarity 0.97), and each layer routes to nearly the same set of experts (Jaccard overlap 0.94-0.97). We exploit this temporal locality with three mechanisms: per-expert output caching that skips unchanged tokens, temporal weight prefetching driven by previous-step routing, and a CPU SwiGLU fallback for misses. Across two LLaDA-mini models, two GPU architectures (L40S and A6000), and seven benchmarks, the combined system is a median 9x faster end-to-end than HF Accelerate at a 12 GB budget, with task accuracy preserved within run-to-run variance. 

---
# Iris Content Guard: Conversation Review at Scale 

**Authors**: Anaelia Ovalle, Drew Proud, Mart Bakler, Christopher Grimm, Shomik Jain, Ben Batten, Nick Fram  

**Link**: [PDF](https://arxiv.org/pdf/2611.36611)  

**Abstract**: Teams that review logged conversations between users and AI assistants need a classifier that catches policy violations without flooding reviewers with safe content, at a cost low enough to run over large volumes of logs. We introduce Iris Content Guard (ICG), an open-weight safety classifier that scores user requests and assistant responses across 14 harm categories in a single forward pass, reading no policy prompt and generating no text. We built ICG by pruning an in-house mixture-of-experts language model to 18 layers (28.7B total parameters, 3.2B active per token) and fine-tuning it on labeled conversations and soft targets distilled from a larger teacher model. Because ICG outputs continuous scores rather than written verdicts, teams can set a threshold to match their false-positive budget. On our Iris Safety Evaluations (ISE) benchmark, ICG achieves higher F1 than all seven open safeguard and general-purpose models we tested, reaching 88.8% on requests and 89.0% on responses while using about 2 to 14 times less compute per item. When each model may flag at most 5% of safe items, ICG catches 78.6% of harmful requests and 93.2% of harmful responses, ahead of 66.1% and 65.7% for the next best models; prompted reasoning models drop sharply under this limit because their verdict probabilities cluster near 0 or 1. Across ten public safety benchmarks filtered for agreement with our policy, ICG leads all specialized classifiers and matches much larger reasoning models at a fraction of their compute. We release ICG's weights under the Apache 2.0 license. 

---
# ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent 

**Authors**: Jiahao Lu, Shicheng Fang, Jiajun Chen, Chuanyuan Tan, Chunbiao Feng, JingJing Gong, Yining Zheng, Yuxin Wang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36517)  

**Abstract**: Frontier AAA games provide a challenging testbed for artificial general intelligence (AGI), requiring agents to master diverse skills, interact with dynamic environments in real time, and pursue complex objectives over extended temporal horizons. While recent game agents have demonstrated promising capabilities in small-scale games and isolated segments of AAA titles, sustained gameplay remains challenging due to highly state-dependent action semantics and the tension between real-time responsiveness and long-horizon reasoning. To address these challenges, we introduce ZETA (Zeroth Embodied Task Agent), a generalist embodied agent powered by our trained vision-language model, MOSS-ZETA-preview. ZETA adopts a dual-system architecture that decouples fast, reactive control (System 1) from long-horizon reasoning and memory management (System 2), allowing the agent to respond to immediate environmental changes while maintaining persistent task awareness. Furthermore, we introduce a dual-path inference infrastructure that addresses KV cache inconsistency arising from history compression, enabling efficient inference over prolonged interactions. ZETA successfully completes 20 hours of main-story gameplay in Grand Theft Auto V (GTA V) and demonstrates promising cross-game generalization to Grand Theft Auto VI (GTA VI) in live-streamed gameplay. We release our dual-system agent framework and inference infrastructure, with the model weights to follow upon the official model release. As a bonus, we release gameplay trajectories collected by ZETA in GTA VI to facilitate future research on world models. 

---
# An evaluation study of consonants in synthetic speech: fricatives stand out 

**Authors**: Sriyugesh Bhyravajjula, Ayushi Pandey, Kevin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36516)  

**Abstract**: Text-to-speech (TTS) quality is conventionally assessed at the utterance level, which does not localise where synthetic speech departs from human speech. Earlier work on one speaker and older systems implicated fricatives, and we test whether this generalises. We compare human speech with 11 TTS systems, three of which clone a voice, on two corpora (VCTK with 30 speakers, and LJSpeech) and five phoneme classes: fricatives, stops, affricates, nasals and approximants. Paired statistics and one classifier per speaker and system quantify the differences. Six acoustic features (five spectral or energy features and duration) give a mean area under the ROC curve (AUC) of 0.95 for fricatives, against 0.85 for affricates, 0.83 for stops, 0.76 for approximants and 0.71 for nasals. With these features, fricatives lead in every context and voicing category and in 15 of 16 system configurations. The lead persists for the voice-cloning systems (0.95) and without root-mean-square (RMS) amplitude (0.94). Class-neutral features raise the separability of the other classes: fricatives stay first under linear-frequency cepstral coefficients (LFCC; 0.98, against 0.92 to 0.96) and tie with nasals under mel-frequency cepstral coefficients (MFCC; 0.91 and 0.88). Fricative cues also generalise to unseen speakers better than those of other classes (0.86, against 0.55 to 0.77). Cues do not transfer between corpora: obstruent classifiers score below chance on the other corpus, and sonorant classifiers at chance. Fricatives are therefore the most discriminative consonant class under the class-specific and LFCC representations, but the cues must be learned in the target domain. 

---
# Jevidence: Evidence for System One Model Decisions 

**Authors**: Andrew Cheng, Jonathan Geuter, David Alvarez-Melis, Adityanarayanan Radhakrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36493)  

**Abstract**: System One models (such as Jev) are emerging as an effective and efficient classifier built by fine-tuning language models. Unlike language models, these models do not output text prior to classification, and as a result, inference is orders of magnitude faster than that of language models. Despite these advantages, System One models still lack important capabilities present in language models such as the ability to retrieve evidence (references) relevant for evaluating their output. In this work, we introduce Jevidence, a method to provide evidence for System One model outputs in a single forward pass. Specifically, Jevidence involves training and applying linear probe to predict Leave-One-Out (LOO) attribution scores from attention features for segments of input context. As such, Jevidence does not require any human-labels for producing evidence, adds little latency overhead (2-7%) to System One model inference, and can be readily integrated with any open-weight System One model. In an evaluation across System One models from the Gemma family and seven datasets, Jevidence outperforms nine existing baselines in accurately recovering human-annotated evidence relevant for classification while being nearly two orders of magnitude faster than the second best method. On the same benchmark, Jevidence is also competitive with the closed-development method Locate from Perplexity while being twice as fast. Lastly, we show that Jevidence is interestingly capable of identifying evidence for correct classification even when the model produced incorrect outputs. Together, these results show that Jevidence enables fast and accurate evidence retrieval for general System One models. 

---
# iLens: Decoding and Editing Large Language and Vision-Language Model Representations through Isolated Computation 

**Authors**: Mohammadali Banayeeanzade, Hosein Hasani, Reihaneh Zohrabi, Mahdieh Soleymani Baghshah  

**Link**: [PDF](https://arxiv.org/pdf/2611.36483)  

**Abstract**: Readout tools play an important role in mechanistic interpretability by mapping intermediate transformer representations to interpretable concepts. Existing linear readouts may miss concepts recoverable through nonlinear computation, while unrestricted nonlinear decoding can retrieve additional information from other prompt positions. We introduce iLens, a training-free mechanistic interpretability tool for reading and editing concepts in intermediate transformer representations. By applying attention knockout to block access to other token representations in the remaining layers, iLens makes the readout depend only on the selected residual embedding while retaining the model's pretrained nonlinear transformations. This isolation strategy also supports targeted interventions that inject or suppress specified concepts through a regularized gradient update based on the first-order Taylor approximation of concept log-odds. Extensive experiments on five textual and five visual concept-decoding tasks across 18 LLMs, 12 LVLMs, and two unified vision models show that iLens improves Pass@10 and Confidence over baseline readouts, with target concepts often recoverable at earlier layers. Intervention experiments across LLMs, LVLMs, and unified vision models further demonstrate that iLens enables more effective concept editing than baseline methods. 

---
# Ternix: Learning and Deploying Ternary Language Models with Shared Scaling 

**Authors**: Guoxiang Xu, Guozhen Ji, Qi Sun, Cheng Zhuo  

**Link**: [PDF](https://arxiv.org/pdf/2611.36480)  

**Abstract**: Demand for running large language models (LLMs) on edge devices has continued to grow recently. CPU-centric deployment extends on-device intelligence to hardware without dedicated GPUs, as CPUs are the most ubiquitous processors across these systems. We present Ternix-9B, which jointly learns ternary connections and shared group and source scales across all text parameters through online distillation from Qwen3.5-9B. To improve CPU inference efficiency, we combine compact weight encoding, table-lookup computation, and parallel scheduling. Evaluations across seven full benchmarks and nine x86 and ARM CPUs show that Ternix-9B achieves a 50.16% mean score (76.9% of the BF16 teacher) with a 2.53 GB CPU execution weight file, while decoding at 32.19 tokens/s on an Intel Core Ultra 5 laptop and 51.85 tokens/s on Apple M6. 

---
# G3PO: Leveraging a Hybrid Use of Verifiability and Preference in Reinforcement Learning 

**Authors**: Massimiliano Pronesti, Angelo Miculescu, Mohsin Kapdi, Anya Belz, Yufang Hou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36404)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) has shown strong performance in eliciting reasoning in LLMs on tasks with deterministic outcomes, while Reinforcement Learning from Human Feedback (RLHF) has remained a viable option for more subjective, reasoning-based tasks. This is especially true when paired with Process Reward Models (PRMs), which are generally trained on human preference data and are increasingly used to shape policy optimisation. However, the two signals are rarely combined beyond a weighted sum, and little work has investigated whether doing so would lead to more stable training signals. To address this gap, we introduce Group verifiability-Prioritised Preference Policy Optimisation (G3PO), a lexicographic policy optimisation strategy that ranks completions first by verifiable correctness and then by PRM preference. We evaluate G3PO on three tasks: Medical Risk of Bias Assessment, Medical Reasoning, and Mathematics. Across these domains, our hybrid strategy is shown to consistently improve on standard baselines as well as domain-specific alternatives, demonstrating that prioritising correctness while preserving preference order yields stronger and more effective training signals. 

---
# ProvenanceTrace: Atomic Claim Verification Across Financial and Open-Domain AI Systems 

**Authors**: Krati Saxena, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2611.36371)  

**Abstract**: Enterprise use of Large Language Models (LLMs) is expanding rapidly, but high-stakes deployment in enterprise information systems (EIS), especially in domains like finance, remains constrained by auditability and accountability requirements. Existing provenance systems are mostly document-level, leaving claim-level evidence gaps that increase review effort and governance risk. In this vision paper, we present \textbf{ProvenanceTrace} as an enterprise integration framework that decomposes outputs into atomic claims and links each claim to evidence (or flags it unsupported) through retrieval and verification. We present preliminary proof-of-concept (PoC) evidence intended to validate architectural feasibility and integration viability in both a financial agentic system and open-domain question answering. These early results suggest that claim-level provenance can operate across heterogeneous workflows, improve audit readiness through evidence links per claim, and support architectures integrated with governance, risk, and compliance processes. 

---
# Grouped Mixture-of-Experts 

**Authors**: Chao Wang, Tao Zhou, Jiaqi Zhang, Han Lu, Yuwei Jiang, Mingliang Zhang, Hong Liu, Chang Lu, Weilin Cai, Gang Liu, Bole Zhou, Tao Li, Ge Li, Yipeng Mei, Yifan Lu, Xue Wang, Peng Pei, Yuchen Xie, Xunliang Cai  

**Link**: [PDF](https://arxiv.org/pdf/2611.36205)  

**Abstract**: Fine-grained expert segmentation has become a cornerstone of modern mixture-of-experts (MoE) architectures. Extending this design along an orthogonal dimension, we introduce Grouped Mixture-of-Experts (GMoE), which projects the hidden state into multiple low-dimensional groups, each with an independent router and dedicated expert pool, before merging their outputs back into the residual stream. To integrate this grouped architecture into established fine-grained MoE training recipes, we develop a training-aligned parameterization that enables their reuse without additional hyperparameter tuning. Together, the architecture and its tailored parameterization improve sparsity scaling at a constant active-compute budget. Power-law fits indicate that fine-grained MoE requires approximately 1.79 times GMoE's sparsity ratio to achieve the same validation loss. Scaling up to 69B parameters, GMoE outperforms its fine-grained baseline on all 13 benchmarks after 5T training tokens and surpasses LatentMoE on 10 of 13 benchmarks after 1.4T tokens. At the systems level, placing each group's expert pool on a single rank under expert parallelism keeps dispatch and combine local, eliminating routing-dependent workload imbalance across ranks, while kernel optimizations further accelerate local execution. Collectively, these results demonstrate that GMoE improves both model performance and distributed training efficiency. 

---
# Origami as a Real-Image Benchmark for Procedural State-Transition Reasoning 

**Authors**: Ikumi Numaya, Reina Akama, Kise Yoshida, Yuka Saito, Sumika Tsuda, Takahiro Shimizu, Miori Sagara, Jun Suzuki  

**Link**: [PDF](https://arxiv.org/pdf/2611.36124)  

**Abstract**: General-purpose embodied AI systems are increasingly expected to interpret multimodal instructions and perform fine-grained physical tasks. However, many manipulation benchmarks provide limited support for jointly evaluating procedural correctness, local geometric sensitivity, and human-guided correction. We propose origami as a benchmark based on real images for procedural state-transition reasoning. Origami requires precise operations such as tucking, inserting, reversing, and folding overlapping layers, making it a focused domain for studying physical state transitions. We introduce OrigamiTrace, a dataset of step-by-step folding images, textual entries, and difficulty annotations, and define two tasks, i.e., autonomous state transitions from multimodal instructions and human-guided collaborative transitions. Unlike crease-pattern- or diagram-based origami benchmarks, the proposed benchmark is grounded in photographs of actual intermediate folding states. In an initial simulator-based evaluation, we use three multimodal LLM controllers to evaluate procedural understanding, action-interface grounding, and retry-based correction. 

---
# When Data Selection Pays for Itself: Fixed-Budget Value, Evidence, and What to Test Next 

**Authors**: Yuxiang Luo, Zhengxuan Zhang, Chen Wang, Zhuowen Liang, Xiaotian Lin, Zechao Chen, Nan Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36110)  

**Abstract**: Selection already improves the data a model trains on, and the improvements are not one kind of gain. Deduplication and coverage, quality and diversity, and target relevance remove different examples, pay for the decision in different places, and leave different objects to reuse. A retained fraction of the pool does not say which of those gains was bought. Once the cost of choosing the data shares a budget with training, the same budget also changes which data are worth choosing, so subtracting a selector's cost from a subset chosen in advance is only one of the decisions. Deduplication that counts its overhead, compute-constrained comparisons, and selectors that update during training already locate pieces of this map. The practical value of a plan is the performance it attains under a stated total budget and a stated reuse condition: where the gain comes from, where the cost is paid, what can be reused, and which change of model, target, pool, or stage triggers a re-check. 

---
# Codec training with implicit bandwidth extension for high fidelity speech synthesis 

**Authors**: Thomas Merritt, Rasmus Dall, Felipe Espic, Vivian Hu, Felix Vaughan, Ger Carney, Marco Marchini, Erik Henriksson, Moritz Haller  

**Link**: [PDF](https://arxiv.org/pdf/2611.36094)  

**Abstract**: Many modern state-of-the-art speech synthesis systems are based on two independently-trained components: 1) a neural codec, 2) an LLM-like model which predicts codec codes given the text to be generated. Whilst effective on lower fidelity speech, to achieve highly natural high fidelity speech we need to scale the approach to output high fidelity waveforms. The standard approach is to provide the target waveform at the input to the codec model during training, relying on the model to learn codes that reconstruct speech well and are predictable by downstream models. Instead, we propose a codec approach which trains on lower fidelity speech at the input and outputs high fidelity speech. This requires the model to implicitly learn the task of bandwidth extension (BWE). The proposed approach is demonstrated to outperform the standard approach for speech synthesis and achieves state-of-the-art BWE performance without requiring additional components. 

---
# Video MLLMs Are Implicitly Early In-Fusion: Architectural Lessons for Native Video Training 

**Authors**: Keye-Video Team, Luoyuan Zhang, Xuanyu Zheng, Yancheng Long, Haoyang Xu, Bin Wen, Tingting Gao  

**Link**: [PDF](https://arxiv.org/pdf/2611.35913)  

**Abstract**: Most video multimodal large language models (MLLMs) process vision with a standalone encoder, or duplicate modality-specific parameters in every layer. Recent work on static images shows that placing dedicated visual capacity only in the early decoder layers, a design called early in-fusion, is sufficient. Video additionally requires binding information across frames, and whether early in-fusion extends to video remains open. In this paper, we examine where this binding occurs in existing video MLLMs. We analyze five open-weights models from the Gemma 4 and Qwen3-VL families, spanning encoder-free, ViT-equipped, dense, and sparse MoE designs. Using training-free prefix attention knockouts and forward-versus-reversed frame drift on Video-Index, we find three consistent patterns. First, cross-frame attention matters only in the lower half of every model: blocking it beyond half depth shifts decision preservation by at most 3.1 points. Second, in encoder-free Gemma 4 12B, the first eighth of layers encodes each frame independently of other frames and of the prompt, retaining 91.2% of baseline decisions under joint isolation. Under the same isolation, however, Qwen3-VL loses 16-23 points more than under either single-axis knockout, for reasons not yet determined. Third, in hybrid sliding-window decoders, temporal drift peaks at global attention layers. Together, these measurements inform three design choices for native video MLLMs: how deep dedicated visual capacity should extend, when joint visual isolation is safe, and where global attention layers belong. 

---
# A low-cost LLM method to extract lifespan curves from published articles 

**Authors**: Edouard Debonneuil  

**Link**: [PDF](https://arxiv.org/pdf/2611.35839)  

**Abstract**: Science builds on the results of earlier studies. In aging research this is hard: the vast majority of survival plots come in widely varying formats and were never extracted, so past lifespan results are known only in part, as a vague impression, and cannot be pooled or re-analysed. We present a method that reads all survival curves of a figure with a single prompt to a low-cost vision-language model. Each figure is read twice, the reading that lies closer to the figure is kept, and an automatic check flags doubtful figures for manual review. On synthetic Kaplan-Meier plots, its accuracy matched that of a recent agent-based method at about a thousandth of its cost. On published lifespan figures of mice, voles, flies and worms, compared with deposited individual data, the extracted curves deviated from the truth by about 2% of the plot area on average. On a random sample of the mammalian aging literature published between 1961 and 2021, processed after the method had been developed on another sample, 97% of survival figures were read correctly, and the 3% clear failures were all among the 29% of figures flagged for manual review. Survival curves can thus be extracted from the whole aging literature for a fraction of a cent per figure, towards aging research that is better grounded in the work of past generations of researchers. 

---
# EvoKIE: A Co-Evolutionary Framework for Document Key Information Extraction 

**Authors**: Shuyi Liu, Qi Yao, Jun Ma, Yanbing Chou  

**Link**: [PDF](https://arxiv.org/pdf/2611.35795)  

**Abstract**: Document key information extraction (KIE) at enterprise scale demands accurate and scalable processing across diverse layouts. Many existing methods group documents by layout and reuse group-specific extraction programs to accommodate this diversity while enabling efficient extraction. However, predefined grouping criteria may not support both reliable routing and program reuse, limiting extraction accuracy. We propose EvoKIE, a co-evolutionary KIE framework that jointly refines document grouping, the router, and extraction programs. First, the framework uses routing and extraction failures to refine group boundaries, allowing document grouping to adapt to the performance of the router and extraction programs. Second, an agentic module optimization mechanism refines the router and synthesizes group-specific extraction programs as document grouping evolves. This co-evolution aligns document grouping with the router and extraction programs to improve extraction accuracy. Experiments on three diverse document datasets demonstrate consistent improvements in field-level F1 and substantial gains in document-level accuracy, with improvements of up to 27.67 percentage points over the strongest baselines. 

---
# Bayesian Evidence Fusion for Uncertainty Quantification of AI Agents 

**Authors**: Artem Vazhentsev, Viktor Mazanov, Aleksandr Kutsakov, Denis Son, Daniil Maslov, Vladislav Smirnov, Timothy Baldwin, Theodore Papamarkou, Artem Shelmanov  

**Link**: [PDF](https://arxiv.org/pdf/2611.35777)  

**Abstract**: AI agents complete tasks through sequences of diverse actions: large language model (LLM) generations, tool calls, and revisions. Existing uncertainty quantification (UQ) techniques typically assess the reliability of individual LLM generations, leaving open how to aggregate and propagate uncertainty across different types of actions within an agent trajectory. We formulate UQ for LLM agents as Bayesian belief tracking over final task correctness, integrating generation-level uncertainty with tool outcomes through Bayesian updates. Our framework requires no changes to the agentic harness or LLM, and can be applied post hoc without additional agent executions, thus introducing negligible latency. We conduct an extensive evaluation across five LLMs, eight agent harnesses, and 15 agentic environments spanning coding, retrieval, and interactive tasks. The basic Bayesian fusion achieves the highest average outcome-ranking scores on coding and retrieval, while a variant that separately models trajectory length, history, and final-step evidence leads on interactive tasks. Bayesian fusion generalizes well across models, harnesses, and datasets within the same domain. For larger environment and domain shifts, adaptation with little or no labeled target data improves performance. 

---
# The question of AI authorship: Literary-theoretical perspectives 

**Authors**: Cagdas Duman, Imke van Heerden, Anil Bas  

**Link**: [PDF](https://arxiv.org/pdf/2611.35708)  

**Abstract**: In this article, we focus on the conceptualization of Artificial Intelligence (AI) as a literary author. Although it has received consideration in other disciplines, the conceptual issues remain comparatively underexplored in literary studies. In an era that challenges the hegemony of the human, how should we posit AI as author? What possibilities, or impossibilities, could be offered by way of literary approaches to generative AI? Our exploration engages with an array of theoretical frameworks on authorship, text and textuality, readership, and interpretation. We revisit critical perspectives from the first and second halves of the twentieth century as well as more contemporary turns in literary theory to reflect on computer-generated text and ensuing interpretive methods. In doing so, we place the rethinking of authorship within a history of thought from which AI scholarship can still learn. 

---
# Behavioral Traits as Privileged Supervision for Self-Distilled Reasoning 

**Authors**: Fulin Lin, Yunkun Xu, Yang Ye, Mengtian Wu, Tingyu Xie, Jian Dong, Hao Jiang, Chong Chen, Hongwei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35669)  

**Abstract**: Behavioral traits are commonly studied as alignment targets for large language models. These general dispositions also shape how models approach reasoning and problem solving, motivating their use as reusable teaching principles. We propose trait-guided on-policy self-distillation ($\tau$-OPSD), which converts behavioral traits into privileged supervision for reasoning. A trait-conditioned self-teacher provides dense token-level guidance on student-generated trajectories, enabling the student to learn from these qualities without retaining trait instructions at inference. We instantiate the framework with truthfulness, encouraging justified inference, uncertainty checking, and self-correction. To adapt this guidance, $\tau$-OPSD uses hard-sample learning to provide local-progress instructions for budget-exhausted trajectories and an outcome-aware stance gate to reinforce, suppress, or exclude supervision according to its consistency with task outcomes. Reference answers are used only for verification and never enter the teacher context. Across Qwen3 models from 1.7B to 8B, $\tau$-OPSD leads the compared methods in average math accuracy and improves abstention under insufficient evidence. Gains with additional behavioral traits, including planning and exploration, demonstrate that the framework generalizes beyond truthfulness. 

---
# Interactive Prompting Assistant: Just-in-Time Requirement Clarification for Agentic Software Development 

**Authors**: Cuong Chi Le, Minh Le-Anh, Long Vu, Tien N. Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35585)  

**Abstract**: As LLM-based software agents increasingly generate code from natural-language requirements, developers need assistance not only in writing code, but also in writing the prompts that specify what the code should do. We introduce the Interactive Prompting Assistant (IPA), an IDE-like assistant that provides just-in-time requirement clarification while a developer is still composing a problem description. IPA continuously observes the evolving prompt and selectively surfaces clarification questions when potential omissions or inconsistencies become sufficiently evident. To provide timely assistance without invoking an expensive reasoning model at every token, IPA separates when to verify from what to ask. A lightweight interaction controller processes the prompt token by token and learns to Wait, Track, or Verify an emerging concern; a larger reasoning model is invoked only when verification is warranted to determine whether an issue is genuine and generate an evidence-grounded question. We evaluate IPA on 100 HiL-Bench software-engineering tasks containing 353 requirement blockers, using LLMs as simulated prompt authors. Across three author models, incorporating within-turn IPA before a matched post-hoc clarification stage improves blocker response by 4.5-13.0 percentage points over post-hoc clarification alone. Blocker-level transitions further show that IPA acts particularly strongly as a contextual reminder: recovery of previously omitted requirements occurs 2.3-5.0x more often than newly activated repairs of ambiguities or contradictions. These results demonstrate the complementary value of progressive, within-turn clarification for prompt authoring in agentic software development. 

---
# SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches 

**Authors**: Minsub Kim, Jaeeun Kil, Sungjae Lee, Jiwon Ryu, Jeongtae Lee, Hanbae Seo, Hoseung Kim, Sunghwan Shim, Jaegwang Lee, Hyunjoon Jeong, Junhee Yoo, Sunghyeon Woo  

**Link**: [PDF](https://arxiv.org/pdf/2611.35534)  

**Abstract**: Recent speculative-decoding drafters such as EAGLE-3 and DFlash learn from the hidden states of the target model. Offline training computes and caches these hidden states once, and therefore needs 2-3x less GPU time than online training, which recomputes the hidden states at every step. For a standard training corpus, however, the BF16 cache takes 34-55 TB and does not fit on the local disk of an 8-GPU node. The cache can be compressed with methods developed for KV caches, but quantizers that spread bits equally across dimensions substantially shorten the acceptance length of the drafter. We trace this loss to two properties of the cache. First, as in a KV cache, 99% of the variance of target hidden states lies in 32% of the principal components, and compression must therefore allocate bits by variance. Second, unlike a KV cache, the cache is training data: the drafter learns without the low-variance components but receives the full hidden states at serving, causing a train-serve mismatch. Based on these observations, we propose SpecZip, a system for training drafters on a compressed cache. SpecZip compresses the cache with PCA and reverse water-filling (PCA-RWF), which allocates bits by variance without per-token scales and thus keeps more components at the same size, and can additionally project the removed components out of the first layer of the drafter. Because SpecZip decodes only the kept components on the GPU and overlaps the decoding with training, decompression adds almost no time to a training step. A 16x cache of 2.2-3.4 TB fits on a single node, and DFlash drafters trained on this cache retain 99-101% of the BF16 acceptance length across four targets, including a 122B Mixture-of-Experts (MoE) model. SpecZip thus enables offline training from a single local disk, with 1.95-3.25x higher training throughput than online training. 

---
# Universal scaling law 

**Authors**: Zhiqi Bu, Junlin Han, Zeyuan Allen-Zhu, Ashok Cutkosky, Aaron Defazio, Mike Lewis, Lin Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2611.35517)  

**Abstract**: Scaling laws are the bedrock for foundation model training, yet standard scaling laws are largely restricted to evaluating cross-entropy loss at terminal checkpoints -- leaving the continuous dynamics of general observables under-explored. In this work, we establish universal scaling laws across large language models (LLM) and multi-modal language models (MMLM) that accurately characterize the any-time-any-scale trajectories of losses, evaluation metrics, and parameter norms. To establish this unified framework, we integrate three key pillars: conventional end-point scaling laws, convex optimization theory, and an enhanced collapse transformation. We systematically validate this framework across diverse model architectures, optimizers, training hyperparameters, compute regimes, and modalities, providing a principled recipe for universal scaling. 

---
# When Accuracy Is Not Enough: Evaluating Trustworthiness in High-Stakes Lease Interpretation 

**Authors**: Bin Liang, Yuxi Lu, Jin Wang, Zhidong Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.35494)  

**Abstract**: Large language models are increasingly used to explain legal and contractual information, but standard evaluations centred on answer accuracy can miss failures that are consequential in high-stakes settings. In lease interpretation, a response may appear correct while relying on inapplicable legal material, unsupported evidence, or an inappropriate decision to answer. We present an evaluation framework that characterises trustworthiness along three dimensions: legal correctness, evidence integrity, and decision safety, together with explicit hard-failure criteria for serious errors. We study this framework in New South Wales residential tenancy using a 2,000-question benchmark and a stepwise comparison of progressively safeguarded system configurations, from direct generation to applicability-aware retrieval, evidence-first generation, evidence checking, and selective response behaviour. On the protected test set, answer accuracy increases only from 82.3% to 84.0%, while the Trustworthy Response Rate (TRR) rises from 58.7% to 82.3% and the Hard Failure Rate (HFR) falls from 20.7% to 5.7%. Two configurations with identical 83.7% Answer Accuracy achieve different TRR (72.0% versus 78.0%) and HFR (11.7% versus 8.0%). These results show that configurations that appear equivalent under answer accuracy can differ substantially under response level trustworthiness measures. 

---
# MoEXViz: Interactive Visualizations of Sparse Mixture-of-Experts 

**Authors**: Chinmayee Raman, Hazim Hasan Bajamal, Reza Rawassizadeh  

**Link**: [PDF](https://arxiv.org/pdf/2611.35407)  

**Abstract**: Sparse Mixture-of-Experts architectures have become a prominent strategy for scaling large language models without proportionally increasing inference cost. By routing each token through a sparse, input-dependent subset of expert subnetworks, these models increase total parameter capacity while limiting active computation. However, their fragmented routing pathways make them difficult to inspect, audit, and debug. We present MoEXViz, an open-source, browser-based visualization platform for analyzing sparse MoE models at the per-token and per-layer levels. MoEXViz separates model execution from visualization through a three-stage pipeline: offline PyTorch extraction, compact JSON serialization, and low-latency browser playback. This design removes the need for live GPU access during interactive analysis while preserving traceability to real model forward passes. MoEXViz supports multiple visualization views, including expert UMAP projections, per-layer expert activation grids, average activation trends, per-domain expert rankings, prompt-level inspection, and animated routing diagrams. The system dynamically derives layouts from model metadata rather than relying on hard-coded expert counts or routing widths. We demonstrate MoEXViz on three architecturally distinct open-weight MoE models: OLMoE-1B-7B, JetMoE-8B, and DeepSeek-MoE-16B. Code is available at this https URL and a live demo is available at this https URL 

---
# Token-Level Credit Assignment via In-Context Value Learning 

**Authors**: Rohin Manvi, Joey Hong, Kevin Frans, Sergey Levine  

**Link**: [PDF](https://arxiv.org/pdf/2611.35388)  

**Abstract**: Reinforcement learning has proven extraordinarily effective at fine-tuning large language models to align to human preferences and elicit reasoning capabilities. However, when training policies for long-horizon tasks, a sparse outcome reward provides poor credit assignment, resulting in unstable and inefficient learning. In such settings, value functions are a natural tool for providing token-level training signals and stabilizing learning. Our work addresses how to learn value functions that are powerful enough to perform such token-level credit assignment. Our key insight is that value functions make strong usage of privileged information, which can be provided in-context to base language models. In our approach, we allow the value function access to multiple auxiliary rollouts and their rewards, such that the model can leverage counterfactual futures and semantic structure to produce more meaningful value estimates. We show that value function accuracy scales with the number of in-context rollouts. At sufficient scale, this unlocks accurate per-token advantage estimates: orders of magnitude denser credit assignment than outcome reward alone. These value estimates can then be combined with an off-the-shelf policy improvement method to perform fine-tuning. Empirically, we demonstrate that value functions learned via our approach perform more accurate token-level credit assignment and accordingly result in faster policy improvement. Especially motivating, we find that value functions can be reliably pretrained on offline data, and then later used for rapid adaptation from limited online samples by providing lower variance targets for policy learning. 

---
# Customer Segmentation and Purchase Prediction Using Explainable AI 

**Authors**: Tsion Melkamu Abay, Melkamu Abay Mersha  

**Link**: [PDF](https://arxiv.org/pdf/2611.35373)  

**Abstract**: Customer segmentation can reveal differences in observed purchasing behavior without necessarily improving individual-level prediction. We investigate this distinction using a single simulated cohort of 10,000 customer records generated from fitted class-conditional Gaussian mixtures. Four classifiers are evaluated with original predictors, cluster memberships, centroid distances and matched random-anchor distances. Five stratified folds each contain 8,000 training and 2,000 test observations; nested training subsets assess sample-size sensitivity without changing the test partition. Random forest achieves mean AUROC of 0.8500 with original predictors, 0.8528 with centroid distances and 0.8530 with random-anchor distances. Its original-feature AUROC increases from 0.8264 to 0.8500 across the training-size sweep. Three-means yields the highest sampled silhouette (0.5034), while DBSCAN exhibits pronounced sensitivity to neighborhood parameters. Exact finite-background SHAP and a weighted mask-based local surrogate reveal model-specific reliance on spending and purchase history. These findings distinguish descriptive cluster quality from predictive utility and demonstrate the importance of matched nonlinear controls. Conclusions are conditional on the fitted synthetic distribution and do not establish effectiveness in independently observed customers. 

---
# TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model 

**Authors**: Jerry Cheng, Tiantong Lu, Adam G. Anderson  

**Link**: [PDF](https://arxiv.org/pdf/2611.35339)  

**Abstract**: Transcription of cuneiform tablets requires solving spatial localization, reading-order reconstruction, and sign recognition across substantial variations in image quality, tablet condition, and scribal style. Most current approaches are detection-based, relying on sign-level bounding-box supervision, but existing cuneiform datasets often contain incomplete box annotations and inconsistent sign labels, limiting the reliable supervision available for training in this already low-resource domain. Obtaining additional sign-level annotations requires costly and time-consuming manual work. End-to-end image-to-sequence models offer an alternative by learning transcription directly from paired images and text; however, learning sign appearance, spatial alignment, and sequence structure jointly from limited full-tablet supervision remains challenging. We propose TabletVLM, a vision-language model for cuneiform transcription, and investigate how various training curricula can help improve convergence and transcription performance. On 4,805 held-out tablet-side images, the full curriculum achieved a pooled sign-error rate of 30.01 $\pm$ 1.03%, compared with 77.08 $\pm$ 0.05% for the recent eBL detector fine-tuned on our data, and 105.20% for TabletVLM trained without curriculum pretraining. On 879 held-out annotated signs, the full curriculum achieves 70.99 $\pm$ 2.09% peak-in-box localization during free generation. More broadly, our results suggest that end-to-end VLMs trained with structured curricula can help address limited and uneven supervision in low-resource visual recognition tasks. 

---
# From Signs to Sequences: Compositional Synthesis for Cuneiform Recognition Across Periods and Collections 

**Authors**: Tiantong Lu, Jerry Cheng, Adam G. Anderson  

**Link**: [PDF](https://arxiv.org/pdf/2611.35319)  

**Abstract**: Training data that pair cuneiform line images with sign sequences are scarce, even though isolated sign images and machine-readable texts are available separately. We introduce a compositional supervision method that combines these independently available resources. Given a normalized sign sequence from a text corpus, we sample corresponding real sign crops from a tablet-disjoint visual dictionary (augmented for rare signs) and compose them into a synthetic line image. These image-sequence pairs pre-train three recognition architectures (a CRNN, an SVTRv2-inspired CTC model, and PaddleOCR-VL) before adaptation on a limited number of annotated tablets. In the principal evaluation, sign locations come from ground-truth annotations. With a fixed sign inventory, adaptation on 100 Ur III tablets yields sign error rates (SER) of 18-25% on in-period data. Removing compositional pre-training increases error by 24-52 percentage points across architectures and evaluation domains. On natural line images cut from the tablet without stitching, compositional pre-training lowers the SVTRv2-inspired model's in-period SER from 89.2% to 52.8%. Controlled experiments further show that multi-sign sequence training provides substantially greater benefits than isolated-sign training, whereas preserving attested sign order and co-occurrence produces smaller, domain-dependent gains. Adaptation primarily improves recognition within the target period, while cross-period and cross-collection transfer remains difficult. A modular pipeline with predicted sign locations and reading order reaches 38.05% whole-side SER on reused in-period tablets, versus 68.92% for its strongest original geometric baseline; its compositionally pre-trained sequence verifier also lowers SER on source-disjoint tablets. These results show how existing Assyriological image and text collections can serve as sequence-level supervision. 

---
# Understanding Sparse Autoencoder Dictionary Size for Unlearning and Mechanistic Interpretability in LLMs 

**Authors**: Amartya Hatua, Filip Cano, Badri Narayan Subudhi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35253)  

**Abstract**: Machine unlearning aims to remove targeted knowledge from language models while preserving retained capabilities. This paper studies how sparse autoencoder (SAE) design choices of dictionary size and layer placement affect SAE-guided unlearning and mechanistic interpretability. With task of ficticious unlearning for LLMs (TOFU) as our benchmark, we train SAEs across layers and dictionary sizes from 4K to 64K for GPT-2 Small, Medium, Large, and Llama 3.2 1B, then suppress features most specific to forget examples during inference. Results show that dictionary size has a scale-dependent effect: larger dictionaries substantially improve forget-retain selectivity in larger models, but provide little or no benefit for smaller models. This pattern aligns with interpretability measurements, where larger dictionaries reduce feature overlap in large models. Layer choice also affects unlearning, but no consistent cross-model pattern arises. 

---
# Judge AI: A Case-Study of Large Language Models as Judges 

**Authors**: Eric A. Posner, Shivam Saran  

**Link**: [PDF](https://arxiv.org/pdf/2611.35187)  

**Abstract**: Can large language models (LLMs) replace human judges? By replicating a prior 2 x 2 factorial experiment conducted on 31 U.S. federal judges, we evaluate the judicial ability of OpenAI's GPT-4o. The experiment involves a simulated appeal in an international war crimes case, with two altered variables: the degree to which the defendant is sympathetically portrayed and the consistency of the lower court's decision with precedent. We find that GPT-4o is a competent judge who applies precedent correctly. GPT-4o disregards the illegally irrelevant factor of sympathy, similar to students who were subjects in the same experiment but the opposite of the professional judges, who were influenced by sympathy. 

---
# Silicon Formalism: Rules, Standards, and Judge AI 

**Authors**: Eric A. Posner, Shivam Saran  

**Link**: [PDF](https://arxiv.org/pdf/2611.35183)  

**Abstract**: This paper replicates a judicial experiment originally conducted on 61 U.S. federal judges, this time with GPT-5 as the decision-maker. The experiment involves a choice-of-law dispute in a hypothetical automobile accident case, where three variables are manipulated: (1) whether the applicable doctrine is a rule or a standard, (2) whether the plaintiff or defendant is portrayed more sympathetically, and (3) the location of the accident, which affects the legal outcome under different states' choice-of-law rules. Consistent with our prior work, we find that the LLM adheres to the legally correct outcome, as determined by the experimental design, significantly more often than human judges. In fact, the LLM makes no errors at all. 

---
# Learning Graph Representations via Predictive Language Supervision 

**Authors**: Jongwoo Kim, Chanjae Song, Jeongwhan Choi, Woosung Kang, Noseong Park, Mun Yong Yi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35168)  

**Abstract**: Graph-language pretraining typically relies on autoregressive token prediction or graph-text alignment. Token prediction ties supervision to a particular linguistic realization, while alignment may suppress information that is unnecessary for matching but useful for downstream graph tasks. We introduce GL-JEPA, which uses a frozen Text Encoder to define a continuous target for each description and a Predictor to reconstruct this target from graph states. Predicting the full description latent reduces dependence on surface form while encouraging graph states to capture description information that may otherwise be suppressed by alignment. For downstream adaptation, query conditioning allows the Predictor to extract task-relevant information from frozen graph representations. Compared with token prediction, GL-JEPA improves by 25.2-43.8 percentage points the rate at which two valid descriptions both outrank a negative. In a controlled diagnostic, latent prediction achieves 95.6% probe accuracy on a target-relevant factor, versus 12.7% for alignment with easy negatives. GL-JEPA also outperforms direct alignment on node-, link-, and graph-level tasks and supports query-conditioned graph question answering across nine tasks with a frozen Graph Encoder. 

---
# Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost 

**Authors**: Jakob Gruber  

**Link**: [PDF](https://arxiv.org/pdf/2611.35121)  

**Abstract**: Chatbots and AI agents often answer from the few passages that a search puts on top, so the order of the search results decides what they can use. Rerankers set this order. Decision models are AI models built for one type of task: given a question about some input, they answer yes or no, pick one of several options or give a score, with a probability for each answer. Because they write no text, they are fast and cheap, typically \$0.01 to \$0.10 per million input tokens. This makes them suitable for reranking. This paper tests two variants, one yes/no question per passage or one multiple-choice question per query with the candidates as options. It compares 22 such setups, built on 19 decision models from 12 vendors, with nine dedicated rerankers on 35 test sets from four benchmarks. The best decision models, Perplexity Decider v1.2 and v1.3, score as well as the best commercial rerankers tested, at 20 to 45% of their cost. Averaged over six families of test sets, Perplexity v1.2 with one question per passage reaches an nDCG@10 of 0.540 (ranking quality, 0 to 1), as do Voyage Rerank 3 and Cohere Rerank 4 Pro. Decision models lead on reasoning-heavy queries, where 17 of the 22 setups score above the best dedicated reranker. On BEIR, dedicated rerankers lead by 0.02. Three findings matter in practice. First, with multiple choice, some models score lower when the candidates arrive shuffled, so the candidates should keep the first-stage order. Second, a high position on a public leaderboard gives no assurance. With multiple choice, the top decision model of the Artificial Analysis Decision Index on 13 November 2026 is the weakest reranker of 14 indexed models, but third per passage. Third, some providers refuse or block queries. Google's content filter blocks 6.8% of all queries to Gemini Decision 1, and GPT-6 Luna refuses 2.4%. 

---
# Capturing Design Intent Before The Code 

**Authors**: Jens Krijgsman, Gideon Maillette de Buy Wenniger, Clara Maathuis  

**Link**: [PDF](https://arxiv.org/pdf/2611.35056)  

**Abstract**: Generative AI is transforming software development, but its impact on early stage engineering practices remains limited. This contributes to a growing disconnect between architectural intent and implementation. To this end, this research introduces Sdlicit as a knowledge-grounded multi-agent framework designed to enforce traceability across software engineering artifacts throughout the design phase. Integrated with Visual Studio Code and exposed through the Model Context Protocol (MCP), the system supports the transformation of unstructured client briefs into structured Statements of Work, Software Requirements Specifications, architecture decisions, and parser valid Gherkin scenarios. The evaluation shows that LightRAG-based grounding over engineering standards achieves high retrieval reliability, yielding a RAGAS faithfulness score of 0.974. Moreover, by maintaining artifact relationships by construction, Sdlicit produces dependency networks 5.4 times denser than conventional workflows (85.6 versus 15.8 links). Additionally, replay comparison of generated architectural decision records based on an input brief showed a fair amount of matching against ground-truth values; as assessed by a LLM-as-a-judge based evaluation. These findings reflect that knowledge-grounded and traceability-centric AI systems have the potential to strengthen pre-implementation software engineering processes and mitigate documentation drift. 

---
# NetCanvas: Interactive Visual Working Memory for LLM-Based IP Network Fault Localization 

**Authors**: Manjing Cai, Chenwei Wu, Qiheng You, Weijian Sun, Xin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.34951)  

**Abstract**: Cross-device IP network fault localization requires large language model (LLM) agents to maintain topology understanding across multi-device, multi-path scenarios. However, mainstream agents keep command-line interface (CLI) output in textual context, so spatial relations such as device adjacency, path forks, and regional hierarchy must be repeatedly reconstructed from scattered text - a failure mode we call topology amnesia. We propose NetCanvas, an interactive visual runtime that maintains Interactive Visual Working Memory as probe-synchronized topology images in the agent's context. Through a Probe -> Ingest -> Render -> Act loop, NetCanvas converts CLI observations into an interactive visual topology that updates synchronously with probing. On the CTBench fault localization subset, the interactive visual chain significantly outperforms text-only and structured-graph baselines with fewer average probing steps, and the advantage persists under an additional multimodal LLM backbone. Ablations further attribute the benefit to two sources: probe-synchronized interactive views (vs. one-shot static global snapshots) and domain-aligned layouts (vs. generic force-directed layouts). 

---
