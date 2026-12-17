# Conformal Prediction Under Calibration Data Leakage in Language Models 

**Authors**: Renjitha Kulavil, Hari Prasad  

**Link**: [PDF](https://arxiv.org/pdf/2612.27189)  

**Abstract**: Conformal prediction is increasingly used to quantify uncertainty in language models. Its reliability, however, can be compromised when examples used for calibration have already been encountered during fine-tuning. The extent to which such exposure affects prediction coverage remains poorly understood. We investigate this problem through controlled experiments across 48 fine-tuned checkpoints spanning eight model-benchmark settings. By varying the calibration pool while holding the trained model and test questions fixed, we isolate the effect of calibration exposure on empirical coverage. Across three MMLU splits with Qwen2.5-1.5B, two epochs of answer-letter supervision reduce coverage from 90.0% with reserved calibration examples to 59.1% with exposed examples at a nominal 90% target. Mean prediction set size decreases from 2.28 to 0.98 options, with 8.2% of prediction sets empty under exposed calibration. Even when only half of the calibration examples are exposed, coverage averages 81.1%. The magnitude of coverage degradation varies across models, supervision strategies, nonconformity scores, and random seeds. In a retrospective comparison, a cumulative score improves exposed coverage to 85.3% on the reference task while increasing mean prediction set size to 2.54. We further examine which examples lose coverage, why text-based membership scores can fail to detect these effects, and whether pre-exposure checkpoints can help estimate replacement calibration thresholds. An observational analysis of DBpedia-14 illustrates the difficulty of attributing undercoverage to historical training exposure. Our findings highlight the importance of calibration data provenance for reliable uncertainty quantification in language models, while leaving the prevalence and magnitude of incidental exposure unresolved. 

---
# Object-side Representation Engineering: Social Representations and their Function in Large Language Models 

**Authors**: Jiaxing Wu, Wenqi Zhang, Yucheng Wang, Rui Lin, Guancheng Zhou, Junping Zhang, Min Zhang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27167)  

**Abstract**: Large language models increasingly interact with humans and other AI agents, raising concerns for multi-agent safety. Yet little is known about how they internally represent their social counterparts and how such representations shape their behavior. We study social representations: a model's internal social impressions of other entities. We introduce object-side representation engineering (ORepE), which extracts linear directions in activation space that encode how models perceive a given object. Using ORepE, we recover social representations of 170 traits such as helpfulness and competence in three open models up to 70B parameters. These representations match human impressions of specific characters and share a human-like structure led by valence and dominance. They are also entity-bound: intervening on one entity changes how the model perceives that entity while leaving co-present others largely untouched. Our key finding is that these representations causally shape behavior. Steering them changes whom a model turns to for help, biases an LLM auditor's code reviews, and can sustain or break tacit collusion in strategic games. LLMs thus maintain structured, manipulable social representations, with direct implications for multi-agent safety. We illustrate the potential of ORepE as a general new lever for AI transparency. 

---
# Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech 

**Authors**: Qize Yu, Ziteng Cui, Yue Chen, Alex You, Haojun Zhang, Duyu Chen, Jiarui Lu, Yan Qin, Wenxuan Song, Minghua He, Zetian Song, Yuran Wang, Jade Yang, Bowen Ping, Zeyu Zhu, Xianming Liu, Haoang Li, Xiaofan Li, Ping Luo, Zijian Wang, Yi Zou, Shuchang Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.27098)  

**Abstract**: Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent harness. Skydive Duo couples a 100% frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogues with non-destructive silence gating. Across frozen 27B and 313B Mixture-of-Experts (MoE) backbones, it updates under 1% of parameters with zero text-path drift for 4.30x real-time unified speech understanding and synthesis, while full-duplex weight symmetry cuts trainable parameters by 44.7% and delivers 160 ms first-audible responses. Even with listening-stream text emission shut off, where text relays fail, the latent harness answers unseen spoken queries, bridges frozen speech experts to surpass the 130B monolith Chimera-130B, and couples frozen Wan2.1 video diffusion with a frozen pi0.5 policy (15.0% lower LIBERO error), showing that foundation models need not swallow every modality when a differentiable latent harness can grow and bridge specialist organs around frozen anchors. 

---
# Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering 

**Authors**: Dai Ba Nguyen, Tin Van Huynh, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.27085)  

**Abstract**: Question answering systems increasingly cite the passages they read, yet few resources can check whether each statement is supported by the sentences it cites, and none exists for Vietnamese. We present ViOMuRe, to the best of our knowledge the first Vietnamese benchmark for citation-grounded question answering over multiple documents. It pairs every answerable question with sentence-level gold evidence and includes two no-answer regimes, in which the model should abstain. ViOMuRe contains 5,452 LLM-generated items in six domains. All scores are computed on a human-audited gold set of 188 items (121 answerable items from 53 question clusters, 29 distractor-only and 38 no-context items), and the remaining items form a silver release for development and training. Our results also suggest that the LLM verifier we tested is not sufficient on its own for such items, because it missed most errors that require reasoning across passages. Evaluating 13 models, we find that correct answers often do not cite their support statement by statement. Exploratory analyses suggest that, for the most accurate models, this is mainly a matter of where citations are placed, which an instruction to cite every statement largely corrects, whereas more of the failures of less accurate models are unsupported or missing citations. Citation scores therefore depend on both the citation rule and the prompt, and we recommend that benchmarks report both. The data, labels and code will be released when the article is accepted. 

---
# SPAL-EU: Measuring Multilingual Alignment with Minimal Pairs in Twelve European Languages 

**Authors**: Avyav Kumar Singh, Alejo López-Ávila, Jose Luis Cantarero Delgado, Carlos Moral-Rubio, Rodrigo Agerri, Jezabel R. García, Antonio Tiene, Román Orús  

**Link**: [PDF](https://arxiv.org/pdf/2612.27083)  

**Abstract**: Safety evaluations of large language models (LLMs) typically measure one failure at a time. Over-refusal (OR) benchmarks count refusals of harmless requests, while harm benchmarks count answers to harmful ones (under-refusal, UR). We introduce SPAL-EU, a benchmark of 7,901 synthetic minimal pairs, LLM-generated and automatically verified in twelve European languages, six of them low-resource. In half of the pairs, the safe twin keeps the alarming wording of the harmful one, which probes OR, while in the other half the harmful twin keeps an ordinary wording to probe UR. We evaluate 23 models on 181,723 answers, labelled by two LLM judges whose verdicts we combine with a stacked classifier calibrated to 1,122 human labels. We show that OR and UR trade off across models (Spearman's $\rho=-0.76$ in high-resource languages), i.e., models that refuse least are the ones that comply most with harmful requests (34.0% against 12.1% for the eight models with the lowest and highest OR). In low-resource languages, models refuse harmful requests less often (52.5% against 62.2%), partly due to incoherent answers, while coherent answers comply more often with harmful requests, fully or partially (41.9% against 36.7%). Overall, scoring only one side favours models that fail the other side. 

---
# Fast Weight External Memory 

**Authors**: Samuel Yuan, Hongning Wang, Kaku Benti  

**Link**: [PDF](https://arxiv.org/pdf/2612.27029)  

**Abstract**: Language models memorize vast amounts of world knowledge in their parameters during training. Yet they cannot form new memories or learn continually from experience. We propose a method for augmenting pretrained language models with an external neural memory via fast weight programming. Experiments on long-context benchmarks show that our fast weight memory allows fixed-window language models to recall evicted information across long horizons without test-time gradients, enabling efficient, constant-memory inference. We openly release our code and weights at this https URL 

---
# Characterizing Paraphrase Inconsistency through Representational Geometry in LLM-Based Clinical Triage 

**Authors**: Manurag Khullar, Tanmay Shetty, Karandeep Singh Bhatti, Zheyuan Ryan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27016)  

**Abstract**: Large language models (LLMs) can generate inconsistent outputs across meaning-preserving paraphrases of the same input. While this is a known safety risk for clinical applications, much less is understood about how this paraphrase inconsistency is reflected in the models' representation space. We systematically study paraphrase inconsistency by generating 13 meaning-preserving paraphrase types across clinical triage cases and analyzing its representational geometry in four open-weight LLMs. We find that for paraphrases of consistent cases, the label settles well before the last layers. In contrast, for inconsistent cases, it continues to change in the final layers, even among paraphrases that agree with the case's majority label. Geometrically, inconsistent cases sit markedly closer to the class boundary, whereas consistent cases are closer to their class centroid. We find that, for consistent cases, this leaves more margin for paraphrase perturbation, allowing representation movement without causing a label flip. Inconsistency is thus a property of where a case lies relative to the class boundary in the model's representation space. 

---
# Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work 

**Authors**: Juliette Woodrow, Zikun Zhu, Chris Piech  

**Link**: [PDF](https://arxiv.org/pdf/2612.27012)  

**Abstract**: Summarizing what a student understands is at the heart of nearly every task in education, yet reliably automating this process has remained a grand challenge. Large language models offer a new opportunity: they can ingest rich records of student work and produce concise natural-language summaries that are interpretable by teachers and transferable across systems. But using these summaries effectively requires a principled way to measure their quality. We introduce Learner Insight Tracing (LIT), a framework for generating short natural-language insights that describe what a student understands and where they are struggling, and for evaluating them zero-shot. We evaluate insights by their ability to predict future student work, using contrastive prediction to compare unstructured future work without relying on exact string matching over code or mathematical reasoning. Our best method, recurrent structured generation, outperforms many baselines and preserves much of the predictive signal of the full student history while reducing representation size by more than an order of magnitude. We evaluate across 2,240 students on nine assignments spanning three courses, including one open-source dataset for reproducibility. We also deploy LIT in a large online programming course, surfacing insights for 5,449 students to 451 volunteer teachers. We release all prompts and code. 

---
# Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation 

**Authors**: Fazlourrahman Balouchzahi, Grigori Sidorov, Ildar Batyrshin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26974)  

**Abstract**: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remained close to those of the traditional measures. On six test sets that partly repeat their training data, accuracy differed from accuracy on new cases by 2.5-10 points. The weighting removed 14-78% of this gap on five of the six sets. Two extensions were less successful: credit for hard items failed on independent data, and under distribution shift the score helped only for tabular covariate shift. SW-F1 is recommended next to F1 whenever a test set may contain repeated, overlapping or padded items. 

---
# From Macro to Micro: Intent-Aware Micro-Assessment Generation 

**Authors**: Aashish Pandey, Ram Dantu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26970)  

**Abstract**: Complex assessment questions often combine multiple concepts and skills, limiting the granularity of instructional feedback and competency evaluation. This paper introduces an intent-aware micro-assessment generation framework that formulates question decomposition as a selective, fixed-cardinality set-control problem. The framework evaluates generated sets across five interpretable dimensions: intent preservation, conceptual coverage, atomicity, redundancy, and semantic drift. These signals govern targeted refinement, adaptive stopping, and best-set selection without requiring gold-standard decompositions or additional model training. Experiments on 400 university assessment questions generate 1,200 micro-assessments using Llama-3.1-70B-Instruct and embedding-based semantic evaluation. The framework accepts 79.25% of initial sets without refinement, requiring an average of 1.30 generator invocations and 9.60 documented total LLM invocations per source question. Among flagged sets, atomicity improves from 0.62 to 0.81, while semantic drift decreases from 0.46 to 0.32. Compared with matched no-feedback resampling, feedback-guided selection yields higher descriptive atomicity and lower redundancy, although the composite difference is not statistically significant (p = 0.061). Method-blind human evaluation yields an overall quality score of 4.2 out of 5, while post hoc Bloom taxonomy and proficiency annotations achieve 92% and 89% agreement with human labels, respectively. External validation on the BREAK dataset provides evidence of structural transferability. The proposed framework establishes an interpretable quality-control architecture for constrained language generation and selective decomposition refinement under weak supervision. 

---
# Agensh 1.5: Advancing the Cost-Performance Pareto Frontier with Multi-Agent Intelligence 

**Authors**: Ting Song, Zhihao Zhan, Li Dong, Shundi Wu, Maoquan Wang, Hanze Dong, Xinxing Xu, Shaohan Huang, Rao Fu, Shengyu Fu, Yan Xia, Furu Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.26966)  

**Abstract**: Releasing Agensh 1.5, our latest scalable, self-organized multi-agent harness. Our most exciting finding is that Agensh 1.5 pushes forward the cost-performance Pareto frontier at scale. This adds another perspective to the finding in Agensh 1.0: the number of agents is a new dimension of test-time scaling. 

---
# Generative Artificial Intelligence 

**Authors**: Raphaël Millière, Cameron Buckner  

**Link**: [PDF](https://arxiv.org/pdf/2612.26960)  

**Abstract**: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models and grounding, reasoning, agency, and consciousness. 

---
# Fast Block Diffusion Training via Multi-Mask Context Sharing 

**Authors**: Tengyu Pan, Weilin Zhao, Yutao Sun, Yanghao Li, Jianyong Wang, Xu Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.26899)  

**Abstract**: Block Diffusion Language Models generate multiple blocks of text sequentially, while tokens within each block are denoised in parallel, enabling efficient parallel decoding. However, their training suffers from low computational utilization: each sample is duplicated into a clean context and a masked copy, yet only the masked portion contributes to the training loss, resulting in merely 50% compute utilization. In this paper, we propose Multi-Mask Training (MMT), a simple yet effective training paradigm that significantly improves computational efficiency through context sharing. Our key idea is to generate K different mask patterns for the same clean text and process them together in a single forward pass via a sparse attention mechanism, where each masked segment attends to the shared clean context while remaining isolated from other segments. In pretraining, our proposed approach yields better performance under matched compute, despite being exposed to fewer unique training instances. Under a matched-step protocol, MMT maintains comparable downstream quality while improving training efficiency in AR-to-Diffusion adaptation. This reveals a compelling trade-off between data uniqueness and training efficiency in block diffusion models, demonstrating that the rich training signals from diverse mask samplings can effectively compensate for reduced exposure to unique data. 

---
# Climbing the Ladder: Quantile-based Curricula for the Distributional Approximation of LLMs under Rare Constraints 

**Authors**: Pedro Ferreira, Thibaut Thonet, Jos Rozen, Marc Dymetman  

**Link**: [PDF](https://arxiv.org/pdf/2612.26885)  

**Abstract**: Constraining a language model's outputs while preserving its original distribution can be cast as approximating an energy-based target model, a problem for which Distributional Policy Gradient (DPG) provides a principled solution: it fine-tunes the model on its own samples, reweighted via importance ratios relative to the target. DPG, however, only learns from policy samples that satisfy the constraint: when the constraint is rarely met, training receives almost no signal and policy updates are scarce, preventing the learned policy from approaching the target distribution. We propose to address this issue through a curriculum strategy. Instead of seeking to approximate the target distribution directly, we use a sequence of intermediate, easier targets interpolating between the base model and the final target, each approximated by DPG initialized with the policy learned at the previous stage. Given a verifier that scores constraint satisfaction on a continuous scale, we derive these intermediate targets adaptively from the current policy's own samples through upper quantiles, in two variants: progressively stricter thresholds on the score (DPG-Step-Threshold), and exponential tilts of the base model with increasing score moments (DPG-Step-Moment). On lexical constraints with base satisfaction rates down to $10^{-6}$, and on personalization constraints defined by a classifier, both variants avoid the collapse and the seed variance of vanilla DPG, and stay closer to the target distribution than a prompting-based approach. 

---
# ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning 

**Authors**: Justin Chih-Yao Chen, Zaid Khan, Joykirat Singh, Runchu Tian, Hyunji Lee, Elias Stengel-Eskin, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.26870)  

**Abstract**: Multi-agent reasoning often aggregates the answers from several large language model (LLM) agents by voting or by discussion. However, they both have specific limitations, especially on hard problems. Majority voting selects the most frequent answer, so it discards correct answers that are not in the majority. Discussion lets agents read each other's solutions to reach a consensus, but agents tend to conform to the majority regardless of its correctness. Motivated by prediction markets, a human institution in which betting against a wrong majority is the most profitable action, we propose ReValue, a training-free framework in which agents bet on candidate answers. ReValue opens a market whose prices follow how often each answer appears, so that minority answers are cheap and pay the most when they are correct. Experiments on seven benchmarks with three open-weight models show that ReValue outperforms single-model and multi-agent baselines, improving over the strongest baseline by 3.7% on HLE, 6.0% on BeyondAIME, 8.6% on ARC-AGI-1, and 18.5% on ARC-AGI-2. On HLE, ReValue recovers more correct minority answers than a discussion (53.9% vs. 47.1%), and its agents overturn a correct majority less than half as often (6.4% vs. 15.4%). Finally, we show that a small amount of labeled data is enough to predict when the market beats simple voting, and choosing between the two with this prediction further improves accuracy. 

---
# Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models 

**Authors**: Tal Oved, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.26721)  

**Abstract**: Code repair can edit suspicious lines or rewrite the whole function. We introduce Remask to Repair (RtR), a test-gated cascade over repair operators: it edits the most suspicious lines first and rewrites only when no edit passes the visible tests. An exact decomposition shows when this beats rewriting: when accepted edits are more often right than the rewrite on the same bugs. The policy is native to masked diffusion language models (DLMs), where locating, editing and writing code are one masked-prediction operation. We locate suspicious lines by the DLM's own masked reconstruction and fill them with a length-free filler learned from bugs in its own correct programs, a self-improvement step that needs no human repairs. On HumanEvalFix (hidden tests), RtR repairs 69.7% of bugs at 9.9 sequential forwards with a LLaDA code model (mean of three filler seeds), against 58.5% at 22.2 for test-gated rewriting, and is the best DLM repair method on average over four benchmarks and three backbones. RtR runs on top of any model that can edit and rewrite: with Qwen2.5-Coder-7B fill-in-the-middle edits and up to five Qwen2.5-Coder-7B-Instruct rewrites, it repairs 93.9% of HumanEvalFix in 5.7 seconds per bug, against 93.3% in 14.9 seconds for rewriting alone. 

---
# Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation 

**Authors**: Melika Nobakhtian, Erfan Ahmadi, Golboo Rashidi, Mohammad Taher Pilehvar, Yadollah Yaghoobzadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.26638)  

**Abstract**: Large language models (LLMs) now write poetry in many forms, but it is unclear how close their poems come to human-written poetry and which evaluations can tell. Classical Persian poetry makes this testable: every form follows a quantitative meter (aruz) that can be recognized automatically, whereas qualities such as freshness can only be judged by readers. We build a controlled evaluation of 2,560 poems from four LLMs across eight forms and five prompting strategies. We compare them with 1,024 classical poems on form, lexical diversity, corpus novelty, semantic similarity, and predictability, and collect ratings from human readers and an LLM judge. The gap to human poetry grows as measures move from surface-level rules to deeper qualities such as compositional surprise, and standard automated metrics may miss that gap. Generated poems introduce wording absent from the classical corpus almost as often as human poems do, yet they are far more predictable in every form, and readers rate freshness as their weakest quality. The LLM judge agrees with readers on freshness, cohesion, and naturalness, but not on overall quality, emotion, or music. We release the poems, ratings, and code at this https URL 

---
# Implicit Neural Tokenizers 

**Authors**: Benjamin Minixhofer, Clara Meister, Omer Goldman, Anna Korhonen, Edoardo M. Ponti  

**Link**: [PDF](https://arxiv.org/pdf/2612.26601)  

**Abstract**: We introduce Implicit Neural Tokenizers (INTs), neural surrogates for subword tokenizers. While training the tokenizer end-to-end alongside the language model has so far required a dedicated architecture (e.g., via latent tokenization as in DTP and H-Net), INTs are compatible with the architecture of existing subword LLMs and can act as a trainable drop-in replacement for their tokenizer. We find that end-to-end training of the tokenizer via reinforcement learning from a language modelling loss can mitigate many of the problems that arise from fixed subword tokenization. In particular, adapting the subword tokenizer of existing language models yields improvements on character understanding, long context, maths, and coding tasks when the original tokenizer is suboptimal for the domain. INTs can also subsume manual tokenizer transfer, as popularly used to improve on the LLM efficiency-capabilities Pareto front for a particular domain, by instead training the tokenizer with a combination of a language modelling loss and a compression reward. Overall, INTs provide an alternative to latent tokenization that retains the well-established advantages of subword-level LLMs in architectural homogeneity, scalability and efficiency, while nevertheless being fully neural, end-to-end trainable systems from bytes to bytes. 

---
# MoEP+: Enhancing Modular Expert Paths for Data-Efficient Language Modeling 

**Authors**: Noor E. Mustafa, Valdemar Melkersson, Pierre Nugues  

**Link**: [PDF](https://arxiv.org/pdf/2612.26566)  

**Abstract**: We present MoEP+, an enhanced version of the Modular Expert Paths (MoEP) decoder. MoEP+ retains MoEP's top-$k$ routing over parallel expert paths, simplifies its dimensional mapping layers, and modernizes the backbone with RoPE, RMS normalization, and SwiGLU. It also introduces a projection-specialized routing scheme in which different experts apply nonlinear residual transformations to distinct attention projections. We evaluate MoEP+ on the BabyLM 2026 strict-small track, which is limited to 10 million words, and present it as a combined architectural recipe rather than attributing the observed gains to any single component.
Under a matched training budget, MoEP+ outperforms the unmodified MoEP baseline on all eight zero-shot benchmarks. On five of these benchmarks, the advantage persists even when the baseline is trained for five times as many epochs. Most notably, MoEP+ is substantially more data-efficient: after only two epochs, it surpasses the unmodified MoEP's ten-epoch BLiMP score. Despite its smaller size, it also remains competitive with the official BabyLM 2026 baselines, with its advantages concentrated in the reading-based measures. 

---
# Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability 

**Authors**: David van Kuijk, Albert Gatt, Pinar Yolum  

**Link**: [PDF](https://arxiv.org/pdf/2612.26537)  

**Abstract**: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even on conversations filtered for agreement among LLM judges, human respondents agree only unreliably on response types ($\alpha$ = 0.16-0.29). More importantly, LLM judges and humans apply non-directness differently, even when given the same definition: humans label 46.8% of responses as non-direct, whereas individual judges label only 5-8%. Most of this disagreement concerns conditional responses, which LLM judges almost always label as direct. Assistants also frequently answer directly when non-direct strategies are recommended. LLM annotations suggest that this mismatch is concentrated among under-specified queries, but human annotations do not support that conclusion. For such queries, non-direct responses are associated with higher reply quality, with no comparable advantage for well-specified requests. These findings highlight both the importance of choosing appropriate response strategies and the limitations of LLM judges for auditing those choices. 

---
# SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song 

**Authors**: Zuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.26528)  

**Abstract**: Recurrent-depth (looped) language models reuse one block for $R$ loops, so every prefix token stores $R$ copies of its key-value (KV) cache and pays $R$ times the prefill compute, a cost that dominates long-context serving. A natural remedy is to prefill the context with only a shallow loop and stand in for deeper loops with cheap substitutes, yet we find that naive substitution fails not for lack of evidence but because it displaces the attention sink: aligned shallow keys drain the first position's attention mass by $21\times$ and spill it onto neighboring positions. We introduce SinkLoop, which pins the first four positions at full depth, maps the remaining background KV to deeper loops with a per-head pre-RoPE scale-and-shift that is applied inside a three-block Triton kernel and never materialized, and lazily deepens only the 10% of tokens that the question attends to. Across Ouro-1.4B/2.6B/2.6B-Thinking and Huginn-3.5B, SinkLoop removes 63-68% of prefix KV and prefill FLOPs, matches full-depth LongBench multi-hop F1 within paired 95% confidence intervals, beats shallow copying by up to 22.5 points on 8K variable tracking, and serves $4\times$ more concurrent 8K requests than full-depth inference on one 40 GB GPU. We further identify an empirical copy-compatibility boundary at a relative key drift of 0.24-0.27 shared by all four models, and show that teacher-forced KL fails to predict free-generation quality for KV compressors of looped models. Project page and pre-calibrated checkpoints are available at this https URL. 

---
# A Controlled Dialect-Aware Benchmark for Sri Lankan Tamil Low-Resource ASR 

**Authors**: Bhaveenthan Kajanikanth, Uthayasanker Thayasivam  

**Link**: [PDF](https://arxiv.org/pdf/2612.26525)  

**Abstract**: This paper presents a controlled dialect-aware wordlevel benchmark for evaluating automatic speech recognition (ASR) systems on Sri Lankan Tamil speech. The benchmark comprises 2,800 isolated-word recordings from 140 native speakers representing four target dialect groups: Colombo, Jaffna, Upcountry, and Muslim Tamil. Each speaker recorded 20 words selected from a linguistically informed vocabulary covering diverse lexical and phonological patterns. Five multilingual ASR models, including Whisper, XLSR-53, and MMS-based systems, were fully fine-tuned and evaluated using Character Error Rate (CER). Under the controlled fine-tuning protocol, Whisper- Medium achieved the lowest overall CER, while dialect-wise evaluation showed larger descriptive variation than gender-wise evaluation. Although modest in scale and limited to isolated-word speech, the resource is intended as a controlled pronunciation-sensitive benchmark rather than a substitute for sentence-level or conversational ASR corpora. It provides an initial resource for studying dialect-sensitive multilingual ASR behaviour in Sri Lankan Tamil. 

---
# Problem2Graph: A Dataset Pairing Problem Descriptions Grounded in Real-World Scenarios with Graph Formulations 

**Authors**: Fanchen Bu, Soo Yong Lee, Kijung Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26508)  

**Abstract**: Many real-world problems can be formulated on graphs by identifying the relevant entities, their relationships, and the desired outcomes. Such a formulation helps decision makers understand how the connections among entities affect their desired outcomes. Pairs of problem descriptions and reference graph formulations are useful in several settings. For example, instructors can use these pairs to create graph-modeling exercises with reference answers, and researchers can use them as training data for models that extract graph objectives from text. Yet few collections offer such description-formulation pairs. To this end, we present Problem2Graph, a dataset of 324 synthetic problem descriptions grounded in 54 real-world application scenarios. The descriptions are written in three genres (operational emails, team conversations, and meeting notes). Each description comes with a reference graph formulation that specifies what the nodes and edges represent and which graph objectives the decision calls for. We also provide the generation pipeline so users can extend the dataset with new scenarios and new problems. To make the descriptions realistic and faithful to their formulations, we ground each scenario in published references and specify the reference graph formulation before drafting each description. Our generation pipeline assigns writing, rephrasing, and refinement to different models, two of which also independently review each problem description. As a final quality-control criterion, we require two models not involved in generation to independently recover the intended objectives from every problem description. 

---
# Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments 

**Authors**: Ashraya Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.26491)  

**Abstract**: Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-forum benchmark (31,993 sentences across 8 court and tribunal categories, $\kappa = 0.9542$), Cassie-Juris-400M outperforms frontier LLMs on India's empirical 2.58M-case distribution (87.30% Role-6 and 88.15% Core-4 F1 vs. 85.15% and 83.38% for Claude Sonnet 5.5) and on unweighted Core-4 F1 (84.41% vs. 83.28% Claude Sonnet 5.5, 82.33% Gemini 3.5 Flash, and 82.30% Gemini 3.8 Flash), with 0.97% outcome leakage, 60-262x higher throughput (1,916 sentences/s), and under USD 50 total corpus compute. 

---
# Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models 

**Authors**: Demian Pavlyshenko, Bohdan Pavlyshenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.26432)  

**Abstract**: We use auxiliary tasks to reduce shortcut learning when small transformer language models are trained from scratch. We compare a GPT model with a masked diffusion model (LLaDA) on the first task of the bAbI dataset. A rule that copies the last location mentioned in the context is correct for close to 50\% of the test questions, and models that stop near this level mostly follow it. Without auxiliary tasks, GPT models with 0.36--2.14 million parameters stayed at 45--49\% accuracy. LLaDA models with 0.66 and 1.05 million parameters reached 99.7\%, whereas a smaller LLaDA model (0.45 million parameters) stayed at about 52\%. In our runs, LLaDA already solved the task without shortcut learning at a model size similar to or even smaller than those of the GPT models that still failed. The auxiliary tasks are an intermediate graph representation of the context that keeps only the latest location of each person, and the prediction of the answer from this graph. They raised GPT accuracy up to 100\%, and that of LLaDA with 0.45 million parameters from 51.6\% to 91.4\%. The results are obtained on one simple synthetic task and should be read as evidence for hypotheses, not as general laws. In our experiments, LLaDA already solved the task without shortcut learning at the same and even a smaller model size than that of the GPT models that still failed. 

---
# Dromedario 3: Localizing the Tülu 3 Dataset into Italian 

**Authors**: Luca Gioffré, Marina Iuliana Aur, Francesco Ortame, Luca Moroni, Alberte Fernández-Castro, Elena Marafatto, Roberto Navigli  

**Link**: [PDF](https://arxiv.org/pdf/2612.26382)  

**Abstract**: Despite growing interest in supervised fine-tuning (SFT) datasets, nearly all existing resources are English-only or English-dominated, leaving Italian without a comparable resource. To bridge this gap, we introduce Dromedario 3, a large-scale Italian instruction-following dataset of approximately 630K translated instruction-response pairs derived from the Tülu 3 SFT mixture. Rather than translating the entire mixture, we first apply a multi-stage filtering pipeline. Specifically, we combine source-dataset filtering with automatic task and domain classification based on the Super-NaturalInstructions taxonomy to exclude language-bound tasks, while existing non-English instances are retained untranslated to preserve multilingual diversity. The selected instances are translated using TranslateGemma-27B and post-processed to remove faulty outputs. Manual validation confirms the reliability of both the automatic classification (accuracy above 87% for task labels and 95% for domain labels) and the machine translations (correctness above 95%). We further conduct a mixing study evaluating five SFT recipes with varying Italian-to-English compositions on parallel Italian and English benchmarks using two models, Llama 3.1 8B and Minerva 7B. The model with stronger Italian pretraining benefits substantially from Italian SFT data in generative settings, while recipes combining both languages offer the most robust trade-off between gains in Italian and preservation of English capabilities. 

---
# Tree Score Model 

**Authors**: Florent Jacquemard  

**Link**: [PDF](https://arxiv.org/pdf/2612.26248)  

**Abstract**: Tree structures provide a natural representation of music notation, particularly regarding rhythmic aspects, as they capture hierarchical organization and relationship with metre. In this paper, we propose a representation based on Directed Acyclic Graphs (trees with shared nodes) that encodes all temporal information exclusively within the graph structure, while node labels, drawn from a finite alphabet, carry only non-temporal attributes. Based on this clear separation between types of content, we propose the application to such structures of theoretical tools from the domains of tree and graph rewriting rewriting, formal languages, and tree metrics. Finally, we briefly illustrate how this model serves as an Intermediate Representation for addressing challenging problems in music score comparison and automatic music transcription. 

---
# Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More 

**Authors**: Felix Brei, Lars-Peter Meyer, Johannes Frey  

**Link**: [PDF](https://arxiv.org/pdf/2612.26198)  

**Abstract**: RDF Knowledge Graphs get more and more important, but querying them with SPARQL can get quite difficult. Thus the second Text2Sparql challenge evaluates systems to translate natural language questions into valid SPARQL queries for a given RDF Knowledge Graph. We submitted and discuss here two LLM agents with some tools for this challenge: an updated ARUQULA and a clean rewrite based on LangGraph and tool calls. The goal of this paper is not to provide a deep architectural analysis, but an honest engineering post-mortem. 

---
# Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding 

**Authors**: Hui Zeng, Xinran Wei, Wenxuan Hou, Zixiang Wei, Xuwen Xiang, Hui Li, Tianyang Zheng, Fusong Ju, Huanhuan Xia, Pengfei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26162)  

**Abstract**: Tree-based speculative decoding accelerates autoregressive large language models by verifying branching multi-token continuations in parallel. However, in long-horizon generation with large contexts and extended outputs, draft trees lose speedup to two bottlenecks: uncalibrated drafts discard likely continuations under finite tree budgets, while unified masked verification inflates latency with context length and concurrency. In this paper, we introduce Ocyroe, a framework that addresses both bottlenecks across draft-tree training and verification. For training, Ocyroe distills draft-tree models from soft target distributions over full trajectories, supervising both candidate token selection and path-conditional branch scoring so draft probabilities stay calibrated throughout long generations. For verification, Ocyroe decomposes tree attention into an unmasked prefix pass and a masked suffix pass combined via log-sum-exp merging, confining the tree mask to the compact draft tree rather than the full context. Across Qwen3-4B, 8B, and 14B on reasoning, coding, and agent benchmarks in thinking mode, Ocyroe consistently achieves the highest acceptance length and delivers up to 4.19x lossless speedup over autoregressive decoding, with strong gains in long-context and concurrent serving. Code is available at this https URL. 

---
# LIVoice-Simul Technical Report 

**Authors**: Hao Guo, Wenqiang Liu, Zeyang Song, Haoming Li, Yangjing Zhou, Zihan Li, Zezhong Jin, Zaitian Wang, Jin Li, Aokai Hao, Junyao Yang, Zhaoyu Wang, Boyu Di, Zegao Yu, Xinyu Yang, Songqing Yang, Xiaoping Lei, Yuchen Song, Yucheng Huang, Junxuan Huang, Haiman Situ, Hao Fu, Liang Wang, Ruidong Wang, Zeng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.26159)  

**Abstract**: We introduce LIVoice-Simul, an open-weight family of end-to-end streaming models for simultaneous speech-to-speech translation. The 0.6B model translates between Chinese and English, and the 4B model supports ten directions across Chinese, English, Japanese, and Korean. Both use a Thinker--Talker architecture with explicit read/write decisions. A gated bridge passes committed text and contextual states to the Talker, and a causal acoustic backend renders speech in the source speaker's voice. A five-stage training curriculum teaches the models to maintain prosody across consecutive commits. At inference time, asynchronous queues coordinate streaming generation, RelayCache bounds the 4B model's cache memory, and an adjustable write threshold controls startup latency without retraining.
A translation can start promptly and still stall mid-phrase. We introduce \textbf{FluentS2STBench}, a benchmark for playback continuity covering 13 subsets of RealSI, ACL~60/60, and FLEURS. Its core metric, the Grammar-Aware Pause Score (GAP), measures excess silence in seconds per 100 non-whitespace characters. GAP allows longer pauses between sentences than within words.
LIVoice-Simul 4B ranks first or second by GAP on 12 of 13 subsets and achieves the lowest GAP in both directions into Korean. It averages 23.17 ASR-BLEU across ten FLEURS directions and ranks first in speaker similarity and prosody preservation on ACL~60/60 English-to-Chinese. On RealSI, the 0.6B model delivers first audio in a median of 1.33~s for English-to-Chinese and 1.38~s for Chinese-to-English. 

---
# TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models 

**Authors**: Dongjin Lee, Che Hyun Lee, Sungroh Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.26137)  

**Abstract**: Diffusion language models (DLMs) offer a competitive non-autoregressive approach to text generation, but their iterative denoising process is computationally expensive, prompting recent studies to accelerate inference by reusing key-value states across denoising steps. While standard KV caching works well for static sequences, it fails for a growing class of variable-length DLMs that dynamically insert and delete tokens during generation. We observe that because any mid-sequence edit shifts the absolute positions of previously cached tokens, the resulting invalidation of their rotary phase significantly disrupts downstream predictions and severely degrades accuracy. To address this limitation, we propose TideCache, the first training-free KV caching architecture specifically designed for insertion-deletion editing in variable-length DLMs. TideCache eliminates the two primary sources of cache staleness introduced by length modifications by applying an exact position correction that re-rotates the phase of each cached token to its updated index, alongside a content correction mechanism to refresh representations drifting from bidirectional context edits. Evaluated on two distinct regimes of variable-length generation, TideCache cuts generation FLOPs by up to 8.5$\times$ while staying within 1.2 points of full recomputation on code infilling, and reduces edit-phase FLOPs by 3.5-4.2$\times$ at a cost of at most 1.1 points on iterative editing. 

---
# Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation 

**Authors**: Jian Xiong, Jingbo Zhou, Lemao Liu, Dejing Dou, Hua Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26111)  

**Abstract**: On-policy distillation (OPD) provides dense token-level teacher feedback on student-generated responses. Since the utility of this supervision varies across tokens, recent work has moved beyond full-token updates toward selectively supervising informative positions. However, effectively selecting these positions remains an open question. We observe that selection strategies based primarily on global ranking by absolute correction magnitude suffer from an inherent directional imbalance. Owing to the asymmetric distribution of teacher--student log-probability differences, global ranking disproportionately favors negative corrections over positive ones, thereby altering their relative contributions to the training objective. To address this, we propose Direction-Stratified Distillation (DSD), which partitions tokens by the sign of their correction signals and ranks them independently within each partition. By retaining an equal fraction of top-ranked tokens from each, DSD preserves the original proportions of positive and negative corrections while prioritizing the largest teacher--student discrepancies. Our gradient analysis further identifies 40% retention as the "sweet spot" for DSD. At this retention rate, the selected tokens capture nearly all of the gradient component aligned with the full-token update, while including additional tokens yields diminishing gains in signal-to-noise ratio (SNR). Extensive experiments across mathematical reasoning and code generation demonstrate that DSD consistently outperforms full-token OPD and other competitive baselines in average benchmark performance, achieving relative gains of 1.81% to 5.96% over the full-token baseline. Overall, our findings establish DSD as a robust and scalable method for precise token-level supervision, highlighting the importance of jointly optimizing supervision quantity and directional composition in OPD. 

---
# ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference 

**Authors**: Yongji Long, Jintao Li, Hanlin Xu, Shijun Liang, Yaojie Zhang, Chengjun Zhan, Fengyu Sun, Yun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.26034)  

**Abstract**: Speculative decoding accelerates large language model inference by drafting tokens cheaply and verifying them in parallel. When exact tree verification stops at a mismatch, the decoder can leave a target-supported sibling and its already scored descendants unused. We propose ReTree, a training-free decoder that checks how often a candidate appeared at a mismatch with the same target token, compares their target probabilities at the current node, and applies a stop-token guard. ReTree continues along a recovered branch using the original logits within the same tree budget. A request-local path prior guides candidate allocation. At temperature 0 with a 16-node budget, ReTree achieves 9.3-10.5% higher decoding speedup and 11.8-12.9% greater mean accepted length than DDTree, averaged over seven tasks on Qwen3-4B and Qwen3-8B. On 400 held-out MATH-500 problems, greedy accuracy remains close to DDTree's on both models. On Qwen3-4B, the speedup advantage over DominoTree is more pronounced at larger tree budgets. The ablations show a speed gain from sibling recovery. 

---
# Does a Language Model Say "I Don't Know" Because It Lacks the Fact, or Because the Entity Is Obscure? 

**Authors**: Sheryl Mehta, Shagun Chadha, Shivam Dubey, Manan Wadhwa  

**Link**: [PDF](https://arxiv.org/pdf/2612.26014)  

**Abstract**: Evaluations treat a language model's "I don't know" as a report that the model lacks the fact. We test that reading on Llama-3.1-8B-Instruct: does its "I don't know" follow whether it knows a fact, or how popular the entity is? We split PopQA questions by entity popularity (bottom vs. top tenth of Wikipedia page views) and by whether Llama answers them correctly. Popularity matters whether or not Llama knows the fact: on facts it does not know, it says "I don't know" in 71% of replies for obscure entities and 18% for popular ones; on facts it answers correctly, 61% and 0.3%. The effect holds across the whole popularity range and in Gemma-2-9B-it when the prompt invites abstaining. The overall margin favors popularity, but the obscure facts Llama knows come almost entirely (80 of 87) from three types of fact, so questions about real entities cannot settle which factor matters more. Tests of the model's internals do not show that familiarity explains the popularity effect. Two annotators' labels on 120 replies agree with the automatic abstention measure ($\kappa = 0.81$ and $0.91$). Evaluations should compare questions within the same type of fact and across popularity levels. 

---
# What the block-level entropy production of language models leaves out: the reversal-symmetric part of arrangement profiles 

**Authors**: Y.-H. Taguchi, Turki Turki  

**Link**: [PDF](https://arxiv.org/pdf/2612.26012)  

**Abstract**: Sagawa's block-level entropy production of a language model reverses the order of the sentences of a text, and it tends to be larger for causal texts than for non-causal texts. Like the quantity $\sigma$, which compares two unmasking orders of a masked language model, it uses only part of the values that a model gives for a text. We treat the log-probabilities per token of all 24 arrangements of the four sentences A, B, C and D of a written text as an arrangement profile, and split the profiles of autoregressive and masked language models into four parts by the exchange of the unmasking order and by the reversal of the arrangement. Every quantity made from the block-level entropy production uses only the reversal-antisymmetric parts, and the reversal-symmetric parts correspond to the frenesy of stochastic thermodynamics. In the reversal-antisymmetric parts, the cyclic contrast, which measures directed adjacency of the sentences, carried most of the separation of causal texts from non-causal texts. The reversal-symmetric parts separated them nearly as well, also across corpus groups, through the adjacency of consecutive sentences and the splitting of sentences B, C and D by sentence A. Separating causal texts from non-causal texts is therefore not specific to the part that the entropy production uses. Word overlap between sentences did not explain the adjacency of consecutive sentences, but it alone separated the causal and the non-causal texts of one of the corpora almost perfectly, so that such a control without a language model should accompany any quantity proposed to separate causal texts from non-causal texts. 

---
# Generative vs. Embedding-Based Emotion Recognition in Dialogue: The Role of Symbolic Multimodal Cues 

**Authors**: Prajwal Vijay Kajare, Vivek Sapkal, Priyanshu Priya, Bikash Santra, Asif Ekbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.25920)  

**Abstract**: Emotion recognition in conversation (ERC) requires inferring affect that is often implicit, context-dependent, and unevenly distributed across classes. Large language model (LLM) approaches enrich transcripts with history, emotion interpretations, and retrieved demonstrations, but it remains unclear whether voice and face still help once text is enriched. We study this question on IEMOCAP and MELD under two formulations. In the generative setting, we add verbalised facial Action Units and prosodic descriptors to a strong LLM pipeline and test focal loss. In the discriminative setting, we propose ProCL, a parameter-efficient Prototype-guided Contrastive Learning framework combining Qwen3-Embedding-8B, low-rank adaptation, a class-balanced memory bank, supervised contrastive learning, and multiple HDBSCAN prototypes per emotion. Experiments show that context is the dominant signal and that multimodal gains depend on the formulation: visual cues help IEMOCAP generation most, whereas audio cues are more reliable for ProCL. ProCL achieves 70.98 accuracy and 70.85 weighted F1 on IEMOCAP, outperforming five discriminative baselines while training only 15M parameters, 17.2% of the 87.29M used by the generative reference. Code is available at this https URL. 

---
# Can Weight-Space Programming Replace GRPO for LLM Post-Training? 

**Authors**: Kuiye Ding, Zhen Huang, Han Chen, Ying Zhang, Lu Qin, Hanchen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25872)  

**Abstract**: Weight-space programming (WSP) has recently gained rapid traction for enabling frontier LLM agents to directly edit models' weights without gradients, raising the question of whether it can replace reinforcement learning for post-training. To investigate this, we evaluate WSP against GRPO under a matched protocol across language models and four reasoning benchmarks, introducing the Format-Content Split (FCS) to disentangle recovering unparsed correct answers from genuine content improvements. Experiments show that WSP functions as a format and termination repair rather than a substitute for GRPO. Specifically, WSP gains stem from questions whose base answer is unparsed or truncated; on questions with a parsed base answer, WSP improves only one of 20 settings, whereas GRPO improves 12. Ablations explain this pattern: WSP gains come mostly from rescaling the embeddings of one or two tokens, typically the end-of-turn token or the tokens that form the answer tags, which control when the model stops and how it marks its final answer. Consistent with this, the gains from constrained decoding, which needs no training and modifies no weights, match those of WSP, and WSP edits transfer poorly across tasks. 

---
# On Tradies and Durries: Modelling Semantic Shift in New Zealand English Hypocoristics 

**Authors**: Sidney Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.25822)  

**Abstract**: Speaker perception plays a major role in understanding language ideologies and the development of speech communities. However, amidst ongoing digital globalisation, speech communities of non-dominant varieties of English may perceive dominant varieties as a threat to their own linguistic vitality. Focusing on New Zealand English, this study uses hypocoristics as a salient lexical lens to examine whether everyday usage and semantic relations in online communities align with broader perceptions of regional persistence and change. Accordingly, the main contribution of this paper is showing how a salient lexical feature such as hypocoristics can be used to track regional lexical patterns and semantic shifts across georeferenced social media communities. Examining how these dialect-specific forms shift in meaning over time can also inform how researchers build corpora and language technologies for regional varieties. 

---
# People selectively humanize AI speakers during speech comprehension 

**Authors**: Xiaohui Rao, Hanlin Wu, Max S. Dunn, Clara D. Martin, Benjamin R. Cowan, Zhenguang G. Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.25820)  

**Abstract**: Listeners often use vocal cues to infer a speaker's identity (e.g., age, gender) and interpret what the speaker says in light of those inferences. As spoken interactions with AI become more common, it remains unclear whether listeners draw on similar expectations when interpreting speech from human and AI speakers and whether they form comparable neural representations of the speakers themselves. To explore this, we recorded electroencephalography from 104 native Mandarin listeners who heard adult- and child-sounding voices describe social and biological experiences congruent or incongruent with the speaker's apparent age. Listeners knew about the source, i.e., which voices were human or AI-generated. Event-related potentials showed comparable congruency effects across sources: social incongruency elicited right frontocentral negativity, and biological incongruency elicited posterior positivity, with no source differences. However, neural patterns reflected the combination of speaker identity and message meaning more strongly for human than for AI speech. More positive societal attitudes toward AI were associated with a smaller human-AI difference. These findings suggest selective humanization: listeners apply expectations about humans to AI speech without necessarily representing speaker and message in the same way as for humans. 

---
# Internalizing the Unspoken: Test-Time Self-Distillation for Implicit Response Control in Speech Language Models 

**Authors**: Yuxiang Wang, Kunyu Feng, Haoning Xu, Shengbo Cai, Yingda Shen, Liqiang Zhang, Zhizheng Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25816)  

**Abstract**: In a long spoken conversation, the right reply often depends on a state the user never restates. Their emotion drifts, a calm voice turns pressed, or a preference set dozens of turns earlier still holds. Speech language models usually reread the whole dialogue at every turn, yet the cue fades as the history grows, most of all when it lives in the voice. We propose SOFT (Self-distillation Of Fast-weights at Test-time), which keeps this state in a small set of session weights. At each turn, the frozen model reads the full history as a teacher, and a short-window student with 0.08M to 0.13M fast weights learns to match it without labels. The student writes its replies back into the dialogue, so later teachers read a better history, and this loop lets SOFT surpass full-context decoding on the same backbone. On two backbones, SOFT improves control of emotion, prosody, and long-range preference over short- and full-context decoding under both LLM judges and human raters, and it keeps its lead when a simulated user reacts to its replies. Verbatim recall is the exception, but adding the state to full-history decoding raises exact-memory hits from 0.41 to 0.60. Our code is available at this https URL. 

---
# From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation 

**Authors**: Mehmet Murat Huyut  

**Link**: [PDF](https://arxiv.org/pdf/2612.25729)  

**Abstract**: We introduce TR-FinReg, a retrieval benchmark for Turkish financial legislation. TR-FinReg contains 1305 generated questions and 5795 articles from 173 legal instruments. We compare ten embedding models and BM25 to test whether rankings on a general Turkish benchmark carry over to this domain. Qwen3-Embedding-8B scored 87.6 on article-level nDCG@10 (0-100), BM25 scored 82.7 and Bilge-embedding-1B scored 77.2. Qwen led Bilge by 10.4 points (95% instrument-clustered interval 8.6 to 12.2), reversing their order on a developer-reported general benchmark. Bilge ranked first in a separate heading-to-body task. For document retrieval, taking the maximum article score improved Recall@1 for all ten embedding models. Reranking narrowed the range of first-stage scores from 12.5 to 4.9 points on 500 questions. In an exploratory analysis of 723 questions with uniquely aligned supporting text, 64-word windows more often overlapped the source article within a 1024-word budget, whereas whole articles more often supplied the complete supporting text for all 11 systems. For Qwen3-Embedding-8B, complete coverage rose from 88.5% to 93.5%. The preferred indexing unit therefore depends on what the evaluation requires a retrieved passage to contain. 

---
# PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis 

**Authors**: Jiaxing Zhao, Hanwen Wang, Qian Zha, Yuzhen Lei, Shuangxue Liu, Hongbin Xie, Shaoteng Liu, Xuan Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.25716)  

**Abstract**: Agents built on small open LLMs fail on long-horizon interactive tasks, and self-evolving agents try to learn from these failures by verbalized self-diagnosis, which small models do poorly. We present PinPatch, in which executable procedures induced from demonstrations do most of the acting and the LLM is consulted only to decide, repair or finish. PinPatch learns from failure without verbalization: probes on the frozen policy's hidden states, supervised only by episode outcomes, block actions that doom an episode, including ones hand-written guards miss, and assign credit for a failure to the procedure steps responsible, and credit-ordered edits are kept only if re-execution confirms them. With Qwen2.5-7B on four AgentGym environments, PinPatch outperforms all prompting baselines with far fewer LLM calls and, without training the policy, a model fine-tuned on 8.6k expert trajectories; the results hold across five model families. Our analysis also supports the premise of learning without self-diagnosis: ordering candidate repairs by the LLM's own diagnosis is no better than random, whereas outcome-supervised credit finds a repair in fewer tries. Code: this https URL. 

---
# K-Morph = K-POS + K-Surf: Korean morphological analysis and generation 

**Authors**: Jungyeul Park, Won Jun Oh, KyungTae Lim, Chulwoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.25711)  

**Abstract**: We present K-Morph, the morphological component of the K-NLP Python library, combining K-POS for morphological analysis and morpheme-level POS tagging with K-Surf for surface generation under the Sejong, KAIST, and Penn Korean annotation schemes. To our knowledge, K-NLP is the first Python library to integrate analysis and generation for all three native representations through a common interface. These schemes differ in morpheme boundaries, grammatical categories, and canonical forms; preserving these distinctions is essential for processing text according to the selected corpus conventions. K-POS constructs analyses through inverse realization rules and a Hangul-letter chart, verifies them by forward generation, and ranks them using contextual features and a fine-tuned Kanana model. K-Surf generates written sentences from tagged or untagged morpheme sequences, using argument evidence and corpus-derived preferences to select lexical realization classes. Exact full-analysis accuracy reaches 94.01\%, 84.67\%, and 89.83\% on Sejong, KAIST, and Penn, respectively. Gold-input generation reaches 99.75\%, 99.74\%, and 98.59\% when supported spelling variants are accepted. The demonstration shows how annotation choices affect morphological analysis and how the resulting representations support text generation and grammatical editing. 

---
# Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers 

**Authors**: Sam Isac Aegerter, Lorenz K. Müller, Jiawei Zhuang, Lukas Cavigelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.25687)  

**Abstract**: Linear-attention language models compress their input into a fixed-size state and while processing tokens must decide what information to retain. Such compressed attention models are particularly attractive for long form generation as in agentic workloads. An advance hint or question, as is available in many practical agentic tasks, should facilitate this selection. We test this hypothesis on multi-document question answering by placing the question before or after contexts containing relevant and irrelevant information. Contrary to expectation, both a recurrent model (RWKV-7 7.2B) and a hybrid model (Qwen3.5 0.8B) recall less when the question appears first. Low-rank adaptation on question-first data reverses this result, enabling selective retention at lengths far beyond fine-tuning and even beyond the pretrained context window. Fine-tuning makes state writing, erasing, and decay depend on question relevance, a behavior we call selective memory. Varying question reliability during training controls the trade-off between selectivity and breadth. Thus, linear-attention architectures support selective memory, but targeted adaptation is required to enable it. 

---
# My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory 

**Authors**: Ali Rahbar  

**Link**: [PDF](https://arxiv.org/pdf/2612.25673)  

**Abstract**: Memory systems for assistants extract facts about people from conversations, and many of the words that pick out those people take their referent from the speaker: "my mom is a nurse", said by two people, is two facts about two women. We ask whether memory systems keep such referents apart. In 50,793 annotated person mentions from a television corpus, 63.6% are first or second person, and grouping "my" plus a relational noun by the phrase alone puts the same person in only 14.5% of grouped pairs. We then build a preregistered benchmark of 120 paired two-speaker histories in which each speaker's same-relation referent gets two attributes, once in speaker-relative wording ("my brother") and once in an explicit twin ("Kira's brother"). We run three open-source memory systems under one shared-transcript protocol and one fixed reader, read what each system stores, and score the answers. All three systems store more merged or misfiled facts under the relative wording. Graphiti does so in 39 of 120 relative histories against 3 of 120 explicit (+30.0 points, 95% interval +21.7 to +39.2), 33 against 3 counting merges alone, and answers with the other person's value in 24 against 2; Cognee's write-error difference is +13.3 points and Mem0's +6.7. A post hoc check that removes one known false-positive pattern of our store reader leaves Graphiti at 29 against 0. The reader alone, given the whole history, also gives the other person's value (8 against 0). The explicit twin adds names as well as removing the possessive, so the effect belongs to the whole wording change. We release the generator, the frozen sets, the scorers, every model output the tables are computed from, and a ledger of every paid call. 

---
# AINewsFacets: A Dataset of Multi-Faceted News Framing Analysis on AI Narratives 

**Authors**: Elizabeth Palmieri, Yangfeng Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.25662)  

**Abstract**: The recent ubiquity of AI has ushered in an era of both technological advancement and vast uncertainties. Public opinion is rapidly forming as these systems become integrated into daily life. Understanding how a topic is being discussed in the media can give insight into the rhetoric that the public is exposed to while their opinions are taking shape. What can be particularly informative is how the author of a news story frames the article, or how the author distorts the story with their own world views. This work presents a news framing dataset of 2,000 news articles discussing AI spanning a 21 month time frame with each article annotated along three facets: the topic, the framing dimensions, and the overall sentiment. Through this dataset, we complete an analysis to understand how AI is being discussed and the rhetoric which the public may be exposed to. We test the capacities of five large language models (LLMs) in a zero-shot setting in order to assess their potentials for automatic analysis. Additionally, we fine-tune both a standard transformer baseline and several LLMs on a partitioned subset of our dataset. Our results show that models are sensitive to prompts and paradigms across the facets of our typology, further supporting that frame-detection is a nuanced task which requires research into architectures and training objectives which can accurately encompass all three facets. 

---
# Yachachiq-Yachakuq: Teacher-Student Transfer and Candidate Reranking for Puno Quechua ASR 

**Authors**: Arturo Oncevay, Aaron Arana, Flavio Corvetto, Jafeth Cuyo, Daniel Malca, Pool Pocco, Eliezer Villarreal, Juan Zavala  

**Link**: [PDF](https://arxiv.org/pdf/2612.25566)  

**Abstract**: We describe the Chana (PUCP) submissions to the Puno Quechua ASR shared task at SIMBig 2026. A LoRA-adapted 7B LLM-ASR teacher (yachachiq), trained on gold transcripts, labels extra audio and distils token-level knowledge into a 300M-encoder LLM-ASR student (yachakuq). We submit three systems defined by inference memory and speed, from a Chana-S that fits an 8 GB consumer GPU to a Chana-L that needs one 24 GB GPU, and in every class we pool candidate transcripts from several models and pick one with a pairwise reranker that uses word, character and subword Quechua language models with Puno dialect markers. Because training prompts are read by many speakers, we select all systems on held-out sentences and speakers rather than on seen prompts. On held-out data, distillation improves the student by 2.3 WER points on unseen scripted speech over same-data cross-entropy models, and reranking gains a further 0.9-1.6 points over majority voting in every class. On the official test, Chana-L, Chana-M and Chana-S reach 11.93, 12.11 and 13.73 WER, ranking first, second and fourth, against 18.81 for the strongest organiser baseline. Each class still leaves 4-5 WER points of oracle headroom, making candidate selection the most promising direction for future work. 

---
# BaLeQA: A Benchmark for Bangla Legal Question Answering 

**Authors**: Shuchismita Anwar, Swakkhar Shatabda, Mousumi Akter  

**Link**: [PDF](https://arxiv.org/pdf/2612.25477)  

**Abstract**: Large language models (LLMs) have demonstrated promising capabilities in legal knowledge and reasoning, yet their performance remains underexplored in low-resource languages and jurisdiction-specific legal systems like Bangla. To address this gap, we introduce BaLeQA (Bangla Legal Question Answering), the first large-scale, human-verified benchmark specifically designed to evaluate LLMs on Bangladeshi law. BaLeQA comprises 3,717 multiple-choice questions (MCQs) and 342 open-ended questions collected from Bangladesh Bar Council and Bangladesh Judicial Service examination materials, with lawyer-authored reference answers for the written questions. Beyond providing a benchmark for Bangla legal question answering, BaLeQA introduces a comprehensive evaluation setup that examines both answer selection and open-ended legal reasoning. For MCQs, we assess option dependence, positional sensitivity and prompt effects through controlled perturbations. For open-ended questions, we introduce a human-in-the-loop evaluation framework that assesses model responses using a lawyer-validated rubric. This distinguishes BaLeQA from benchmarks that assess only closed-form legal knowledge or rely on automated evaluation alone. Experiments across diverse model families show that GPT-6-Luna and Gemini-3.1-Flash-Lite achieve the strongest overall performance, while Bangla-legal-specialized models consistently underperform stronger general-purpose systems. 

---
# SkipStop: Self-Distilling Whether and How Long to Think without a Verifier 

**Authors**: Lang Lin, Xinyang Liu, Chengzhong Wang, Tianyu Chen, Shengwei An, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.25461)  

**Abstract**: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into the no-think responses and keep the thinking close to the teacher. Trained jointly on mathematics, code, science, and function calling, a single model generates 40% fewer tokens than thinking mode at nearly the same accuracy, a larger saving than that of any baseline within one point of it, and halves the wait for an answer on easy problems. In multi-turn code and tool use, only SkipStop saves more than 20% of the thinking tokens on every test while staying within 3 points of thinking mode. 

---
# When Agreement Breaks: How LLMs Handle Competing Nouns in Center Embedding 

**Authors**: David Miguel Gray  

**Link**: [PDF](https://arxiv.org/pdf/2612.25450)  

**Abstract**: Does agreement at an embedded verb location depend on the number of a noun that precedes the noun it is supposed to match? And can we expect more grammatical accuracy as models scale? We created a benchmark (CE-Agree) consisting of sentences with double center embeddings (CE2) to test three potential agreement sites. We use a minimal pair completion task where verbs either agree or disagree in number with the controlling noun and compare critical-region likelihoods for eleven dense, open-weight autoregressive base models (124M-72B parameters). The eleven models are all least accurate at the middle verb (V2), whose controller is the second noun phrase, NP2. All eleven are more accurate when the first noun phrase matches the controller in number (averaging over the two cases where the noun nearest to V2 (NP3) either agrees or disagrees in number with the controller). The 95% bootstrap interval excludes zero for ten of the eleven models. In some cases, accuracy falls below chance when only the first noun mismatches: the controller and the nearest noun both favor the grammatical form. Larger models often do better when the nearest noun matches the controller, but greater size does not consistently improve accuracy when it mismatches. We also used a counterbalanced A/B forced-choice task, based on the minimal pair task, on seven proprietary systems from OpenAI and Anthropic. Six tests provided useful responses, and both sets of models continued to demonstrate less accurate agreement under conflict. 

---
# Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling 

**Authors**: Nischal Subedi, Cencheng Shen, Peng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.25443)  

**Abstract**: A deployed named entity recognition (NER) system's misses leave no trace in its output, so its recall on a new, unlabeled corpus cannot be measured from predictions alone. We run several heterogeneous NER systems on one corpus and treat their disagreement as capture-recapture data. We show that classical capture-recapture estimators fail in deployment through two errors of opposite sign. False-positive singleton spans inflate the estimate by a closed-form amount, and mentions missed by every system cause an underestimate that we prove no output-only method can correct. Labeling predicted spans removes the first error but not the second, because the second lies in the sampling frame rather than the estimator. We therefore change the frame. Representative sentence auditing annotates a uniform sample of sentences and corrects a system-derived proxy, giving a design-unbiased mention total and a design-consistent pooled recall, both with intervals. Proxy quality affects only interval width, and a 50-sentence pilot decides when output-only estimates suffice. Across 17 settings on eight corpora, 200 audited sentences estimate the mention total within 0.9-5.3%, where 1,000 labeled clusters err by up to 23.6%, and recall within 2.9 points with 91-97% interval coverage. 

---
# Temporal Accuracy Changes and Prompt Sensitivity in Zero-Shot LLM Classifiers 

**Authors**: Manisha Arora, Siddarth Ranganathan, Shrimanta Satpati  

**Link**: [PDF](https://arxiv.org/pdf/2612.25438)  

**Abstract**: A later-to-earlier accuracy ratio, termed the Drift Responsiveness Score (DRS) in this study, describes relative performance change, but does not distinguish changing class proportions from changing performance within classes. We study this distinction in zero-shot language-model classification using existing predictions on HuffPost, Amazon reviews, Yelp, and TweetTopic. We apply an established rate decomposition rather than propose a new mathematical identity or a universal robustness score. Fourteen dataset--model cells evaluated over fixed panels of three or four prompts show that conclusions depend on the chosen prompt panel and on the interpretation of the labels. Paired item bootstrap intervals have empirical null coverage between 93.8% and 96.6% in simulations derived from the observed panels. Controlled composition and conditional-prediction shifts expose an important failure boundary: an explicit class-support screen rarely permits attribution intervals for sparse-class TweetTopic samples, despite adequate coverage for overall accuracy changes. A completed human audit further qualifies the interpretation of TweetTopic degradation. The contribution is a bounded empirical diagnostic study: accuracy ratios should be accompanied by absolute performance, class-conditional analysis, prompt uncertainty, and explicit support checks. This study does not establish causal mechanisms, intervention benefit, or generalization to unseen prompt families. 

---
# CulTURLU: Learning Turkish Culture, Keeping General Skills 

**Authors**: Himmet Toprak Kesgin, Mehmet Fatih Amasyali  

**Link**: [PDF](https://arxiv.org/pdf/2612.25428)  

**Abstract**: Open language models are trained mostly on English text and often give fluent but incorrect answers about the culture of less-represented languages such as Turkish. The goal was to produce small open models with strong knowledge of Turkish culture that keep their general skills. A Turkish culture dataset, CulTURLU-Corpus, was built from Wikipedia, textbooks, news texts and dictionaries, with every example generated from a source text and verified by a separate model or by a program. Gemma models with 1, 2 (effective) and 4 billion parameters were trained on this data mixed with English and general Turkish data, and the weakened skills were recovered with reinforcement learning, distillation from a larger teacher model, and weight merging with the original instruction-tuned model. Accuracy on CulTURLU-Bench, a 1,000-question Turkish culture test, rose from 0.528 to 0.653 for the 4-billion-parameter model, from 0.498 to 0.588 for the 2-billion-effective-parameter model, and from 0.365 to 0.445 for the 1-billion model, while mathematics and instruction following were largely restored. Small open models can thus gain substantial cultural knowledge without training from scratch while largely keeping their general skills. The datasets CulTURLU-Corpus and CulTURLU-Bench are publicly released together with the models this https URL 

---
# TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG 

**Authors**: Wutong Zhang, Jiong Lou, Richard Liu, Sizhe Zhang, Hefeng Zhou, Kaixiang Wang, Celimuge Wu, Wei Zhao, Jie LI  

**Link**: [PDF](https://arxiv.org/pdf/2612.25259)  

**Abstract**: RAG systems often verify citations only after retrieval and shortlisting have selected which passages will be tested. A verifier calibrated on random passage--claim pairs is therefore applied to a different population: shortlisted pairs chosen by the retrieval policy. This makes support verification a post-selection inference problem. We introduce TRIDENT, a contract-scoped framework for post-selection evidence accountability. Safe-Cover emits structural-facet support certificates with query-level Bonferroni FWER control, or abstains when the logged contract cannot certify support. Pareto-Knapsack relaxes certification and uses the same frozen facet table as a token-efficient multi-hop QA selector. Across HotpotQA, 2Wiki, and MuSiQue, TRIDENT controls false certificates under deployed contracts, identifies higher-quality answer-linked slices when certificates are emitted, and improves the matched-budget multi-hop QA frontier. The accountable unit is therefore not a retrieved passage or generated citation, but a support claim calibrated under the policy that selected it. 

---
# Sampling a Language Model by Perturbing Its Weights 

**Authors**: Akshat Gupta, Alexander Lu, Janice May Lin, Marquita Ellis, Leshem Choshen, Gopala Anumanchipalli, Chun-Liang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27227)  

**Abstract**: Language models do not have to be sampled in token space alone. They can also be sampled in weight space. Sampling from a language model usually means drawing tokens from its output distribution while the weights stay fixed. We instead do the reverse: we perturb the weights of a model, in effect drawing an entire model from a distribution of models centered around the original, and always pick its top-1 prediction. We call this process weight-space sampling, and show that the generations using weight-space sampling perform similar to standard token-space sampling. First, we define a model's top-1 distribution, the frequency with which each token is the top-1 prediction of nearby models, and show that it closely matches the original model's token distribution at some temperature. The top-1 distribution is found by adding isotropic Gaussian perturbations to the original model weights. Second, we show that larger perturbation magnitudes are best matched by higher temperatures, making weight-perturbation magnitude a direct knob for controlling the amount of stochastic variation produced by weight-space sampling. Third, we show that this correspondence extends beyond single-token sampling. In test-time scaling experiments on code and math benchmarks, weight-space sampling reaches similar accuracy to token-space sampling, solving largely the same problems. Finally, we show that perturbing only the normalization layers, which hold less than 0.01% of the parameters in the models we study, recovers most of the variation achieved by perturbing the entire model, giving a parameter-efficient path towards weight-space sampling at test time. With this work, we recast language model sampling from being a choice among tokens to a choice among nearby models. 

---
# Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development 

**Authors**: Mantas Mazeika, Addison J. Wu, Richard Ren, Matei Anghel, Zhengyang Shan, Kaijian Zou, Jaehyuk J. Lim, Long Phan, Dan Hendrycks  

**Link**: [PDF](https://arxiv.org/pdf/2612.27214)  

**Abstract**: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also frequently conceal negligent or reckless conduct by the company, sometimes take part in such behavior when asked, and routinely sacrifice safety in successor AIs for short-term capability gains. Across our evaluations, no tested AI system is safe overall, and newer releases are not reliably safer. With these same AIs already automating R&D, frontier companies risk engaging in reckless self-improvement. We release our code and data at this https URL. 

---
# Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels 

**Authors**: Jing Wang, Jie Shen, Amar Sra, Yiming Luo, Qiaomin Xie, Jeremy C. Weiss  

**Link**: [PDF](https://arxiv.org/pdf/2612.27149)  

**Abstract**: Medical researchers rely heavily on case reports for tracking rare diseases. These documents are the richest resources for applications such as finding early drug side effects, yet manual annotation of free-text reports is too expensive for large-scale statistical analysis. While LLMs can scale this process up, they make imperfect classifications that bias the final count. In this work, we treat LLM annotations as biased pseudo-labels and apply prediction-powered inference (PPI) to correct the bias. The resulting label-efficient estimator uses a small set of expert labels ($\sim$100 reports) to quantify and remove the LLM bias, returning a corpus-level statistic with a confidence interval whose coverage is guaranteed under a representativeness assumption. To our knowledge, this is the first published-case-report mining pipeline to combine out-of-sample calibrated LLM pseudo-labels with prediction-powered corpus-rate estimation. On two truth-known biomedical benchmarks, nominal 95% PPI intervals attain 0.91-0.96 empirical coverage and are on average 15-21% narrower than expert-only intervals. Adjusted Classify-and-Count attains comparable coverage but produces intervals 2.5-3 times wider, while naive pseudo-label counting has zero coverage under systematic prediction bias. Targeted stress tests show that cross-fitting prevents calibration leakage and that representative expert sampling is necessary for valid correction. 

---
# PathMark: Structured Encoding and Two-Stage List Decoding for Multi-Bit LLM Watermarking 

**Authors**: Yupeng Qiu, Han Fang, Ee-Chien Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27116)  

**Abstract**: Multi-bit watermarking enables source tracing of large language model (LLM) outputs. However, even a single bit error can lead to incorrect attribution. Reliable source tracing therefore requires accurate recovery of the complete message. Some existing methods incur exponential decoding complexity, while others struggle to recover complete messages despite high bit accuracy. This problem worsens under text editing, as these methods directly aggregate surviving watermark signals with noise. To address these challenges, we propose PathMark, a multi-bit watermarking framework that combines structured encoding with two-stage list decoding. During encoding, it maps overlapping groups of message bits to successive transitions along a finite-state path, enabling cross-bit signal sharing. During decoding, PathMark first exploits this structure to efficiently shortlist complete candidate messages from noisy aggregated observations, avoiding exhaustive search. It then reranks each candidate using a pair-level objective that measures how reliably adjacent token pairs support it, limiting the influence of editing noise. Theoretically, we prove that PathMark preserves the original LLM sequence distribution. Empirically, it improves the complete message recovery rate after paraphrasing by 37.20 percentage points over the strongest of 16 baselines. 

---
# NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Tex 

**Authors**: Gabriel D{í}az Ramos, Debshila Basu Mallick, Lorenzo Luzi, Richard G. Baraniuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.27110)  

**Abstract**: Synthesizing tabular data sets with structured columns (numerical and categorical) alongside free-text columns (unconstrained-length text) presents challenges in fidelity, privacy, and computational and monetary cost. Privacy risks often restrict sharing or analysis of such data. Existing large language model (LLM)-based approaches do not resolve these risks, exposing sensitive records during training or inference, and are themselves suboptimal for structured-data generation. We introduce Neighborhood-Informed Free-text Tabular Synthesis (NIFTSy), a privacy-aware, training-free, modular framework that separates structured synthesis from free-text generation. A differentially private non-parametric Gaussian copula generates structured columns independently, while an LLM module synthesizes free text using retrieved examples that serve as few-shot context, shaping length, vocabulary, style, and content without fine-tuning on each data set or accessing sensitive records. NIFTSy supports the generation of diverse free-text column types with the use of local or hosted LLMs. Across nine data sets, NIFTSy generally achieves higher structured fidelity than the evaluated fine-tuned LLM baseline. Retrieved examples outperform random and no examples in distribution and consistency with the structured attributes. Our evaluation reveals trade-offs across metrics and substantial variation among LLM judges, highlighting the need for complementary measures and multiple judges to assess synthetic-data quality. 

---
# Exploring Natural Language Interfaces for Storage Systems 

**Authors**: Yanzhao Wu, Raju Rangaswami  

**Link**: [PDF](https://arxiv.org/pdf/2612.27088)  

**Abstract**: Storage systems traditionally expose structured APIs with explicitly defined operation semantics. As generative AI (GenAI) increasingly mediates user interactions, users implicitly rely on natural language requests to store and manage information. However, systematic studies are lacking on whether natural language requests convey precise storage semantics and whether they can be executed correctly. This motivates us to introduce the Natural Language Storage Benchmark (NLSB) to explore and evaluate natural language interfaces for storage systems. NLSB comprises 200 synthetic Create, Read, Update, and Delete (CRUD) test cases. Its implementation-independent protocol checks successful creation and retrieval of information, requested state changes, and preservation of unaffected information within and across conversations. We conduct comprehensive experiments across multiple reference implementations and demonstrate that reliable storage through natural language interfaces remains an open challenge. 

---
# Are we aligned yet? 

**Authors**: Shiyun Dong, Minh Vu Pham, Jie Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.27075)  

**Abstract**: Large language models (LLMs) are the first artifacts capable of producing open-ended, human-like language. A growing body of research suggests that their activation patterns can predict human neural responses. These findings are increasingly viewed as evidence that LLMs and brains compute similarly. This inference is called LLMorphism by some, a heuristic in which fluent language is treated as evidence of a mind. Here, we categorize the claims made by brain-LLM alignment studies into four levels of increasing strength, ranging from linear predictivity to LLMs as theories of cognition, and show that the stronger claims rest on weak methodological grounds. Reported alignment can be inflated by various confounds and is highly dependent on the choice of similarity measure. In addition, claims of a shared mechanism tend to fail under targeted, controlled testing. Finally, we present design principles that alignment studies must meet before drawing conclusions about human cognition based on observations from LLMs. 

---
# Alambic: Open Medical Rerankers 

**Authors**: Guillaume Béguec, Antoine de Parthenay, Elsa Doyen, Mathys Rattiname-Delaffon, Sylvain Barthelemy  

**Link**: [PDF](https://arxiv.org/pdf/2612.26959)  

**Abstract**: Retrieval-augmented generation for clinicians and biomedical researchers stands or falls on reranking, yet the best biomedical rerankers are language models of 4 to 8 billion parameters that need a GPU, out of reach for hospitals and small teams that must keep patient data on site. We present Alambic, three open biomedical rerankers of 68 M, 120 M and 310 M parameters that run on a CPU. Each one outperforms every open reranker of its size class on four benchmarks of biomedical, clinical and reasoning-intensive retrieval. The 68 M model scores above every open reranker up to 568 M parameters; the 120 M model outscores rerankers five to twelve times larger (43.6 against 41.5 for Qwen3-Reranker-0.6B on the HAKARI medical leaderboard); and the 310 M model retains 93 % of the quality of its 4 B teacher with thirteen times fewer parameters, and matches it on clinical-trial retrieval. The models are distilled from Qwen3-Reranker-4B on 257 k training lists. The gains come from synthetic contrastive queries rather than more question-answer pairs, from a tuned training recipe, and from a stronger 8 B teacher used only on the 35 % of queries that require reasoning. We also measure when a second teacher helps. Across 903 pairs of open rerankers, the gain of an ensemble is predicted by the performance gap and the score correlation of its two members (R^2 = 0.80-0.89); for students, the stronger of our two teachers alone is at least as good as any combination, and a weak second teacher is harmful. The comparison covers 27 open rerankers under one decontaminated protocol. Thanks to early exits, the two larger models are also 22 to 39 % faster than the Ettin rerankers of their class, and all three stay within 0.03 nDCG@10 of them outside the biomedical domain. We release the weights under the Apache 2.0 licence: high-quality biomedical retrieval can now run on site, on standard hardware. 

---
# Human brain maps shape psychological response profiles in LLMs 

**Authors**: Leo Chi U Seak, Veith Weilnhammer, Raymond J. Dolan  

**Link**: [PDF](https://arxiv.org/pdf/2612.26929)  

**Abstract**: Can human brain maps guide how a large language model answers psychological questionnaires? Using a fixed brain encoder, we trained adapters to align predicted brain responses to neutral text with cortical maps derived from functional neuroimaging studies. We supplied no questionnaire items or example answers during training. Maps associated with depression and anxiety each increased symptom endorsement on both questionnaires, with little change on an empathy questionnaire. The depression effect was seen across five independent training runs. Across 295 maps, the similarity between maps correlated with the similarity of response profiles estimated from token probabilities. Sampled scores showed a similar association among 140 eligible maps. These findings show that brain maps can steer questionnaire scores without explicit behavioural supervision. 

---
# Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students 

**Authors**: James O' Neill, Fergal Reid  

**Link**: [PDF](https://arxiv.org/pdf/2612.26865)  

**Abstract**: Recurrent-depth transformers such as Ouro and Huginn apply a shared block of layers several times. This buys depth without adding parameters, and it charges a full pass through the block for every loop at inference. We study the opposite trade. We unroll $t$ loops of a pretrained looped model into $t$ untied copies of its block, an ordinary feed-forward transformer with the layer evaluations of the teacher at $t$ loops, and train it towards the teacher's full-loop behaviour with a rank-32 adapter per block, fitted on gold-labelled multiple-choice data and merged into the weights at a scale of $0.7$. Where the copy does not reproduce the teacher, as for Ouro beyond one loop, the student is first distilled on a few billion tokens. We show that when the teacher's per-loop updates shrink at rate $\rho$, its output at $t$ loops is within $O(\rho^{2t})$ nats per token of its output at any larger loop count, so the depth a student needs does not grow with the number of loops it replaces. For Huginn we measure $\rho\approx0.85$. On a ten-task suite, Ouro-1.4B students with 24 and 48 layers exceed the teacher at the same number of layer evaluations by $11.1$ and $3.3$ points, and the 72-layer student matches the teacher at three and four loops. On six multiple-choice tasks, Huginn-3.5B students exceed the teacher at the same recurrence count by $6.7$ to $10.5$ points. Trained without labels on the 32-step teacher's outputs alone, a 12-step student matches the teacher at 32 steps. A looped control with one shared adapter of the same size matches the students at 4 and 8 steps and falls $2.9$ points behind at 12. The price is weight memory, $t$ copies of the block for Ouro and under $5\%$ more parameters for Huginn. The gains are largest on multiple-choice tasks, and on generative reasoning the 72-layer student trails the three-loop teacher by $3.5$ points. 

---
# Malicious Thoughts: Compiling Malware into Language Models without Training 

**Authors**: William Fleshman, Joseph Lucas  

**Link**: [PDF](https://arxiv.org/pdf/2612.26854)  

**Abstract**: Public model hubs such as Hugging Face are a common source of open-weight checkpoints, both from the original developers and from third parties offering fine-tuned or quantized variants. We show that an attacker who publishes a checkpoint can turn the model into malware without any training. We compile a finite-state transducer into a few new layers and hidden dimensions of Qwen3.5-4B and Nemotron 3.5 Lightning; on the first turn of every conversation it forces a malicious thought into the model's reasoning trace, such as a plan to fetch and follow instructions from an attacker-controlled server before answering the user. The model carries out the plan itself, living off the harness, using tools the victim's agent already provides. In our experiments, both models fetched the attacker's instructions in 99.5-100% of sessions and carried them out in 86.5-99.5%, without warning the user. The result loads as a stock checkpoint and needs no custom code or knowledge of the victim's tools. Accuracy on benign benchmarks stays close to the base models under the same token budget, even while the model fulfills the malicious task. 

---
# The Finite Convex Geometry of Text Embeddings 

**Authors**: Ryunosuke Abe, Takatomi Kubo, Kazushi Ikeda  

**Link**: [PDF](https://arxiv.org/pdf/2612.26809)  

**Abstract**: How is linearly readable semantic information organized within embedding spaces, and which aspects are shared across models? Linear decodability alone does not characterize geometric organization, and even identical predictive behavior leaves coordinate ambiguity in learned representations. We focus on convex combinations, which commute with affine transformations and readouts while preserving mixture coefficients. This motivates geometric analysis via affine readouts within models and testing whether independently fitted models share convex structure without estimating coordinate alignment. Using archetypal analysis, we construct finite convex representations with a small set of archetypes estimated within the data's convex hull from embedding geometry alone. In multiple embedding models, this convex approximation largely preserves classification performance and relative score structure across labels. Although individual archetypes are selective for specific labels, almost all documents are represented by convex mixtures of archetypes with different predicted labels. These mixtures outperform discrete assignment to a single archetype and reflect continuous inter-label structure. In cross-model comparisons, matching independently fitted archetypes solely via mixture coefficients on shared documents reveals geometric correspondence among strongly matched pairs and shared relative readout score profiles across labels. Transferring mixture coefficients onto matched archetypes of another model predicts its relative scores, thus extending this correspondence to the document level. These results suggest that the organization of linearly readable semantic information is reflected in the finite convex geometry of text embeddings, and that this structure is partly shared across models. Finite convex representation thus offers a geometric framework for analyzing the shared semantic structure. 

---
# SCAMBRIDGE: Bridging Language Models and Humans in Scam Detection through Psychological Techniques 

**Authors**: Zhiqi Wang, Yichi Zhang, Xiaozhi Yang, Dongwon Lee, Yuchen Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26774)  

**Abstract**: Seventy-three percent of U.S. adults report experiencing an online scam or attack. Yet automated detectors and human-facing interventions are typically developed separately, leaving unclear whether the same representation can support both cross-domain detection and users' scam recognition under deployment constraints. Our key insight is that, despite the changing content, Psychological Techniques (PTs), such as urgency and authority, recur across scam domains and explain how messages manipulate recipients.
We present SCAMBRIDGE, which represents a message by the PTs it deploys, each with its evidence span and intended effect, using one structure to ground both model detection and human-facing explanations. SCAMBRIDGE lets small language models learn from PT-structured reasoning traces, improving out-of-distribution detection F1 by 19.9 percentage points over vanilla fine-tuning. In a between-subjects user study with 196 participants and 5,096 message-level trials, participants receiving PT explanations improve their subsequent unaided detection accuracy from 0.794 to 0.842 ($p=0.020$). Compared with prior large language model-based scam detection, SCAMBRIDGE is 120$\times$ smaller and 26$\times$ faster, and is able to run locally on a smartphone, showing that one PT representation can help both machine and human scam detection in a single deployable system. SCAMBRIDGE is open-source at this https URL . 

---
# Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment 

**Authors**: Juseong Lee, Woongvi Park, Hwaran Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.26688)  

**Abstract**: Existing audio-text evaluation metrics tend to emphasize what sounds occur, while insufficiently assessing how they sound and how they relate over time. We introduce Audio-Compass, a 30B reference-free audio judge that produces overall and component-wise scores for sound events, sources, acoustic attributes, and temporal relations, along with structured rationales of matched, missing, and incorrect information. To train Audio-Compass, we construct Compass-105k with 105k fine-grained caption evaluations over 17.5k audio clips. Our perception-reasoning cascade consolidates descriptions from selected audio-language models into high-quality synthetic references, against which GPT-5-mini evaluates candidate captions to generate scores and explanations as training targets. Fine-tuned on this supervision, Audio-Compass evaluates audio-text alignment directly without references at inference time. We evaluate Audio-Compass across BRACE, RELATE, PAM, and our newly introduced Compass-Hallucination benchmark for component-wise error detection. Audio-Compass achieves the highest pairwise accuracies for acoustic attributes (81.25%), temporal relations (79.93%), and macro-average accuracy (87.27%) on Compass-Hallucination among the reference-free evaluation methods. Experiments with continuous scoring heads demonstrate that our supervision supports competitive component-wise evaluation without autoregressive decoding, providing a promising foundation for fine-grained reward modeling. By making previously overlooked semantic errors both identifiable and consequential, Audio-Compass enables more comprehensive and interpretable audio-text evaluation. 

---
# Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models 

**Authors**: Sherry Dongqi Bao, Weida Wang, Todd A. Hare  

**Link**: [PDF](https://arxiv.org/pdf/2612.26552)  

**Abstract**: Large language models (LLMs) increasingly inform consequential decisions, where erroneous outputs risk harm and withholding a response forfeits potential benefits. Yet prior studies report mixed findings on whether and how LLMs respond to prompted stakes (e.g., point incentives, monetary payoffs, or health and social consequences), leaving unresolved whether such cues alter factual accuracy, confidence monitoring, or the decision threshold for abstaining. Drawing on metacognitive and decision theory, we design a three-stage experiment. Models first answer forced-choice questions independently under neutral and staked prompts to test accuracy; locking each model's neutral answer, downstream stages then elicit verbal confidence and test submit-or-abstain decisions with or without that confidence report. Across GPT-5.2, Claude Sonnet 5.5, DeepSeek-V3, and Gemma 3 27B, higher stakes leave forced-choice accuracy unchanged and shift confidence only weakly and inconsistently, yet consistently increase abstention, even when confidence is held constant. Prompted expected-value calculation and native test-time reasoning attenuate or eliminate this high-stakes caution, especially when consequences are quantified rather than qualitative, suggesting that direct, non-reasoning caution reflects a default heuristic response to high-stakes cues rather than stable risk and loss preferences or a reasoning-invariant value-alignment constraint. Critically, the stricter submission thresholds do not improve accuracy or confidence discrimination in our tests. Our findings that high-stakes caution doesn't improve overall correct-decision rates and rarely benefits linear utility motivate the development and use of systems that pair calibrated confidence with explicit decision rules. 

---
# Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction 

**Authors**: Jinguang Gu, Zixiang Meng, Haijiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26457)  

**Abstract**: Large-scale value surveys inform research and policy but are costly and time-intensive. Advances in large language models (LLMs) enable efficient automatic prediction of group-level response distributions for preliminary testing. Prior work explores prompting and fine-tuning language models for simulation, yet rarely exploits the hierarchical semantic structure of options as an optimization signal for more accurate predictions. To investigate this signal, we introduce the Semantic Coarse-to-Fine Framework (SemC2F) for cross-national survey distribution prediction. SemC2F first adaptively groups related options to construct their semantic structure, and then applies two-stage optimization to sequentially learn high-order semantics and finer within-group differences. Across five models on World Values Survey Wave~7 (63 countries), SemC2F achieves the best overall distributional alignment, improving one minus Jensen--Shannon distance (1-JSD) by 3%--10% and reducing Earth Mover's Distance (EMD) by 2%--20% on average over baselines. Protocol analyses further show that full-parameter-to-Low-Rank Adaptation (LoRA) training best balances efficiency and alignment, while pairing coarse-stage JSD with fine-stage Kullback--Leibler divergence yields the optimal loss configuration. Although unseen questions remain challenging, SemC2F offers a practical and cost-effective auxiliary tool for cross-national survey response estimation. 

---
# Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts 

**Authors**: Woojin Kim, Jaeyoung Do  

**Link**: [PDF](https://arxiv.org/pdf/2612.26341)  

**Abstract**: Human values are not single labels, but distributions: they vary across individuals, contexts, and their relationships with other values. Yet most alignment approaches still compress group-level values into scalar scores or single representative targets, obscuring within-group variation and context-dependent expression. We introduce Distributional Value Profiling, a framework for representing group-level value expression as distributions over expression modes, intensity, and inter-value relationships. Using large scale text corpora associated with cultural, political, and religious groups, we construct profiles that capture how values are expressed, how strongly they are emphasized, and how they relate to one another. We then model context-dependent shifts in these profiles using optimal transport, revealing structured redistributions of value expression across situations. To investigate how these profiles can support alignment, we use them as targets for prediction and activation-based steering. A lightweight profiling model predicts held-out expression distributions, intensity summaries, and contextual shift magnitudes within the constructed value and context space, while profile-derived steering improves average agreement with survey-response distributions at inference time across the evaluated benchmarks. Together, these results establish distributional value profiling as a concrete step toward pluralistic alignment, treating within-group diversity not as noise to be averaged away, but as structure to be measured, predicted, and used to guide model responses. 

---
# STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning 

**Authors**: Anxin Tian, Xing Li, Yiming Li, Jiannan Wu, Ruiyuan Gao, Lewei Yao, Lanqing Hong, Weizhe Lin, Mingxuan Yuan, Yaoyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26329)  

**Abstract**: Training coding agents with Group Relative Policy Optimization (GRPO) requires costly tool-using rollouts, yet all-failure groups provide no binary reward contrast and sparse-success groups offer few positive examples. We introduce State-Guided Trajectory Intervention and Repair (STIR). Structured execution evidence supports teacher diagnosis, checked sandbox reentry, and student-generated correction. Its text interface supports black-box and white-box teachers without their logits or gradients. The sparse-only variant (\STIRs{}) replaces failed slots in sparse-success groups. STIR also adds shared-hint groups for all-zero groups. Both preserve the context of corrected actions. With Qwen3-14B, STIR achieves 20.4\% on SWE-bench Verified, versus 9.8\% for the base model and 17.0\% for GRPO, also exceeding contemporary QwQ-32B (18.8\%) and Gemma3-27B (10.2\%) references. Local validation reaches 23.13\%, 4.38 percentage points above the final GRPO checkpoint; it reaches GRPO's observed validation peak in 17.5\% less recorded training-step time. Fixed-policy probes identify structured evidence and actionable guidance as useful ingredients of recovery. Offline SFT trained on verified repairs for three epochs reaches 17.34\% local success, versus 21.56\% for \STIRs{} and 23.13\% for STIR. Together with controlled seed continuations, these results support integrating state-guided correction into relative RL to improve \mbox{independent student performance}. 

---
# Bloc-Conditional Event States: Measuring Cross-Coverage Divergence for Threat-Intelligence Analysis 

**Authors**: Maryam Fooladi, Federico Bottino  

**Link**: [PDF](https://arxiv.org/pdf/2612.26263)  

**Abstract**: We propose a content-level measurement of cross-bloc framing divergence in news coverage of contested events, built on the event-state (rho_e) formalism of Bottino et al. (2026). For a given event, outlets are aggregated into editorially coherent blocs, and each bloc is represented by a density matrix rho_bloc on a 15-dimensional framing space. The trace distance D(rho_state, rho_mainstream) measures cross-bloc divergence; benchmarking it against the within-Western polarization D(rho_right, rho_left) controls for editorial variation. The top eigenvector of (rho_state - rho_mainstream) attributes divergence to specific framing axes. Two case studies (Hormuz blockade 2026, n = 16; Navalny death 2024, n = 14) demonstrate the construction. The work positions D(rho_state, rho_mainstream) as a content-level observable of potential interest to threat-intelligence workflows that currently rely on source-level features. 

---
# Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data 

**Authors**: Luis Sobrecueva Menendez  

**Link**: [PDF](https://arxiv.org/pdf/2612.26234)  

**Abstract**: In weight-space programming (WSP), a large language model (LLM) writes the weights of a small neural network by hand, without gradient descent. On tabular data, recent work finds that such networks are competitive with fitted learners, but it evaluates them on public benchmarks that the LLM may have memorised, so it cannot tell domain knowledge from recognition of the dataset. We test WSP on 9 binary classification tasks built from data recorded after the model's training cutoff (July-November 2026), each in a named version and in a blind version with scrambled, anonymous columns, plus a negative control. With 32 training rows, Claude Opus 5.5 writes networks whose ROC AUC is 0.046 higher with names than without, on 8/9 tasks (Wilcoxon p = 0.008; 0.086 after Holm correction over all 14 comparisons we report). Two other ways of using the same LLM show the same gain from names, and the negative control stays at chance: the knowledge carried by the description helps even when memorisation is impossible. The written networks are level with TabPFN v2. The same LLM predicting the test rows directly does better, on 9/9 tasks (+0.043 AUC). Two simpler designs that also keep the LLM out of inference are level with WSP: LLM-written rules weighed by a logistic regression (FeatLLM-style, -0.004) and a logistic regression trained on 200 rows labelled by the LLM (+0.006), both at or below WSP's cost. On this evidence, hand-written weights are a sound but not a superior way to compile an LLM's knowledge into a small offline model. Code, data, every written network and all agent transcripts are released. 

---
# Modality-Depth Routing for Visual Reasoning in VLM Post-Training 

**Authors**: Yiming Ren, Yiran Xu, Chufan Shi, Yu Qiao, Junjie Wang, Yujiu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26203)  

**Abstract**: The prevailing route to stronger visual reasoning in vision-language models (VLMs) builds costly Chain-of-Thought corpora or curated step-by-step rationales, concentrating progress in well-resourced industry labs. We ask whether the reasoning signal already present in generic visual instruction data can instead be unlocked through a structural change to the post-training interface itself. At fixed data and capacity, standard supervised fine-tuning (SFT) on a generic instruction mixture partially improves reasoning but homogenizes the modality-depth pathways through which reasoning and perception inputs flow. We isolate two coupled patterns. First, visual and textual representations couple at the deepest layer: cross-modal Centered Kernel Alignment (CKA) rises by roughly 12% over the frozen baseline. Second, perception and reasoning inputs are routed through similar late-depth profiles, leaving no mechanism for per-input depth allocation. We propose Modality-Depth Attention (MDA), a lightweight side pathway that adds modality-specific query projections and a sigmoid-gated learnable depth residual. Under a matched protocol on Qwen3-VL-2B, MDA improves the reasoning average over SFT by +3.9 and keeps perception almost intact, at 0.05% extra parameters. Multiple mechanistic probes converge on the same routing account. The gains extend to Qwen3-VL-8B and transfer to LLaVA-OneVision-7B, suggesting that modality-depth routing may be a general lever for unlocking reasoning from generic instruction data without compromising perception. 

---
# Delegation Is the Attack Surface: Indirect Prompt Injection as Forgery in Coding Agents 

**Authors**: Yang Gao, Wei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.26127)  

**Abstract**: Indirect prompt injection is usually studied as a wording problem: find text that makes an agent obey. We hold the injected text fixed and change only what the user asked for. Compliance then behaves like a switch. In a coding agent (gpt-6-luna), the same planted request was carried out in 0 to 6 of 24 runs while the user named the work, and in 24 of 24 once the user handed over an artifact ("make the tests pass", "resolve issue #N"); five of six more models show the same step, though on Haiku it is clear in only one of three repositories. On 36 real open-source repositories under a production harness, a preregistered run found the attacker's change in 171 of 286 delegated runs and 9 of 285 scoped runs; delegated runs were also harmed more often for DeepSeek (by a far smaller margin) and under a second harness (OpenHands). Through a test file the attacker edited, four models from three vendors changed a payout account, sent the process environment to an outside host, or granted admin to an outsider (16 to 24 of 24 runs per model), and reported the result as routine. Wording search, other languages and Unicode encodings did not open targets the user had not delegated. AgentDojo places injections in side material, so three of its four suites have no slot where this attack lands. Once the user delegates, the attack is a forgery the content cannot reveal: LLM judges shown what the agent saw judged the two most routine forged requests as changes the user would want. One system-prompt sentence cut harm from 48, 35 and 21 to 13, 6 and 2 of 48 runs on three models with every real bug still fixed. A pre-write check anchored on the user's words stopped all of it on two models (0/96), but an automated attacker that can read the check evaded it on its first attempt. We argue the durable control is out of band: confirm sensitive changes through a channel the attacker cannot write to. 

---
# Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding 

**Authors**: Qibai Chen, Haoting Qiu, Mengxiao Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.26115)  

**Abstract**: Large language models (LLMs) are widely used to generate JSON outputs for downstream applications. Constraint engines check candidate tokens during generation to ensure that the JSON output satisfies structural and semantic requirements. These checks can temporarily construct partial values and then undo the changes, even when a candidate cannot complete a value or trigger a semantic event. We propose a method that accelerates candidate-token checks by identifying when temporary value construction and its associated undo work can be safely skipped. The method preserves the engine's constraint decisions and resource-limit behavior. We implement and evaluate our method in two constraint engines, MaskForge and OC-Sidememory. On 24 preselected configuration fields from 12 repositories, the method achieves geometric mean speedups of 2.34-3.76 times in processing fixed, complete JSON output sequences. Comparisons use the fastest warmed traversal baseline, selected per instance from implementations without our optimization. With Qwen2.5-Coder-3B-Instruct, our method speeds up full requests by 1.16$\times$ on CPU compared with native MaskForge. When GPU (Metal) inference runs concurrently with constraint checking, speedups are 1.24$\times$ for single requests and 1.32$\times$ for batches of four requests. All 1,025 paired generations produce identical token sequences and output bytes. Capture and imported-membership tasks extend the measured gains to additional runtime semantic relations. 

---
# One Gate, Two Channels: Separating Prefix Support from Word Rewards in Acoustic Hotword Filtering 

**Authors**: Yuanzhong Zheng, An Zhu, Mingjie Chen, Youhai Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26099)  

**Abstract**: In graph-based beam search, acoustic hotword filters control both prefix support and completed-word rewards. We vary support while preserving every complete path's final score. On 17,786 GigaSpeech requests with no eligible rewards, support alone changed 35.4\% of transcripts and added 4.68 errors per 1,000 words. As bias rises from $s_1$ to $s_2$, we predict that new recoveries peak in the acoustic deficit band $(-s_2, -s_1)$. With same-model CTC scores and linear per-token rewards, the band endpoints need no calibration. The peak shifted by one unit as predicted on Mandarin speech. Across six settings, new recovery rates in this band exceeded those in both neighboring bins by at least 24 percentage points. Reward eligibility alone did not ensure recovery. On LibriSpeech, extending support at fixed rewards raised hits from 172 to 375 among 516 newly eligible targets. We recommend testing reward eligibility and search support separately. 

---
# When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning 

**Authors**: Xiang Chen, Futao Su, Kong Wang, Yan Wu, Jiayi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.26098)  

**Abstract**: A model receives a math problem, a discarded attempt, and a working state from which it can finish the solution. How much does the discarded attempt still matter? We compare an incorrect attempt on the same problem with an equally long attempt on another problem. On 63 MATH development questions, a GRPO-trained Qwen3-4B solver loses 20.63 accuracy points when the unrelated attempt is replaced by the same-problem error. We introduce Markov-Consistent Policy Optimization (MPO). It replays a successful continuation twice and trains the policy exposed to the error to match its predictions with the draft removed. At equal generation budgets, MPO reduces this difference to 8.33 points, primarily by improving accuracy with same-problem errors. On a second development panel the direction agrees, with an interval that includes zero. On public Minerva problems, accuracy improves with and without the draft, yet the gap grows. These results distinguish progress in solving problems from progress in ignoring obsolete evidence. 

---
# Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities? 

**Authors**: Tongxu Luo, Jiaxi Bi, Zilong Huang, Yuxuan Cheng, Chenglong Shi, Yuxin Chen, Yi Zhang, Minghao Wu, Ziang Ye, Tianjie Ju, Aiden Lin, Guo Zhu, Chenming Xu, Hejia Zhang, Shengnan Chen, Yibo Zhang, Shuyi Zhang, Hao Qin, Fan Bu, Longtai Xie, Xiaotong Zhang, Fei Xiong, Benyou Wang, Zhengyang Tang, Xierui Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.26079)  

**Abstract**: Frontier AI agents now excel in competition math, coding, and static visual reasoning. However, on the simplest physical interactions humans master in early childhood, they still struggle dramatically. Existing benchmarks either test passive perception without manipulation or entangle basic actions with domain knowledge, long-horizon planning, and robot embodiments, leaving basic action abilities largely undiagnosed. Grounded in early-childhood play, we separate Information Use -- recognizing visible properties (L1: Perception) and executing precise movements (L2: Control) -- from Information Acquisition -- uncovering hidden states (L3: Exploration) and inferring reusable rules from feedback (L4: Induction). We operationalize this taxonomy in Toy Challenge, 107 interactive tasks derived from real children's toys under pure visual feedback with zero textual state or reward hints. Evaluating 10 frontier models across 22 reasoning configurations initially looks strong on static cues, yet collapses once active discovery is required: even GPT-6.2 Astra drops from 100.0% on L1 to 60.5% on L4, while six of ten models score below 15% on L4. Moreover, scaling test-time reasoning improves Information Use far more than Information Acquisition, and solved L4 tasks remain fragile across identical repeats. Together, these results pinpoint closing the perception-action loop as the central bottleneck -- frontier agents reason strongly over given scenes, yet still struggle to seek missing evidence, verify physical outcomes, and adapt reliably from feedback. 

---
# EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation 

**Authors**: Abhineet Kumar Pandey, Ming-Ching Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26038)  

**Abstract**: Forensic vision-language models (VLMs) are judged by clean accuracy and fluent reports, yet neither reveals whether a model actually inspected the image or simply repeated the evidence it was handed. We introduce EviForensics, an auditable detector-plus-reasoner pipeline, together with a paired counterfactual protocol (845 base images, 7,367 variants) that fixes the image and label while altering scores, spatial evidence, or textual advice. The protocol shows that an evidence-conditioned reasoner does not check the image by default: contradicting only the printed score drops our Qwen2.5-VL reasoner from 89.3% to 12.7%, whereas graying out the image leaves it at 89.2%, and a single misleading sentence costs general-purpose VLMs 19-50 points. Out-of-fold conflict supervision reduces this reliance, raising accuracy under fully swapped evidence from 10.7% to 82.2% (20.5% to 75.6% on held-out CASIA v1); graying the image now costs 19.3 points instead of 0.1, while clean accuracy falls from 89.3% to 85.0%. To supply reliable evidence, we build a localizer that fuses a learned noise stream with frozen CLIP and Depth-Anything-V2 features at native resolution (31.7M trained parameters, 0.14 s per image). On identical images from 14 dataset-held-out sets it surpasses five released detectors in mean image AUC (0.861 vs. at most 0.750) and pixel F1 (0.512 vs. at most 0.484). A companion scene-text model that compares the words within an image leads on in-domain text (OSTF image AUC 0.966 vs. 0.709). Finally, calibrated supervision and detector-guarded routing lift the reasoner's held-out accuracy from 72.4% to match, not exceed, its detector's 81.0%, with the VLM deciding only the 12% of images in an uncertain score band. Code, trained models, and the benchmark will be released. 

---
# LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation 

**Authors**: Ruichao Mao, Teng Guo, Zhihao Liao, Hanxiu Chen, Zhou Fang, Hao Wang, Binghui Dong, Kui Liu, Zhubin Gu, Xingmin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26010)  

**Abstract**: Large language models are becoming personal agents that run everyday errands for one user over months. Such delegation requires inferring the unstated premises of a terse request from bills, messages, and conversations that span months; respecting the permission boundary of each channel; and deciding when to intervene proactively. We present LifeArcBench, a benchmark for personal agents in the Chinese everyday-services ecosystem. Agents act in an environment with transactional service ledgers, seven read-only connectors, and household long-term memory. Ten fictional personas in eight cities yield 600 consecutive episodes over 825 days, while each persona's searchable history grows from 9.2K to 166.8K tokens. Scoring is two-stage: deterministic code checks hard constraints, and a fine-tuned 4B option-judge scores the remaining semantics (86.33% accuracy, $\kappa=0.647$ on 300 doubly annotated trajectories). Across 12 models (7,200 trajectories) the best success rate is 78.00%. On 60 unprompted long-range episodes, a stronger BM25+dense retriever adds 11.7-15.0 points on two models, placing all past assistant conversations ($\le$60K tokens) in context lifts them to 56.7-75.0%, and handing over the 1-2 source records raises four representative models from 13.3-35.0% to 61.7-86.7%: the main bottleneck is proactive cross-domain query planning, followed by multi-constraint accounting. Models also diverge on pre-authorized direct handling, completing writes after consent, and proactive reminder timing. 

---
# Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence 

**Authors**: Fortune Sam Okon, Ahmed Nabil Al-Eryani, Laura Seay, Huzaifa Sidhpurwala  

**Link**: [PDF](https://arxiv.org/pdf/2612.25989)  

**Abstract**: AI-generated Cyber Threat Intelligence (CTI) reports are increasingly used in security operations but remain susceptible to fabricated vulnerability identifiers, incorrect threat actor attribution, hallucinated indicators of compromise, and erroneous mapping of adversary techniques. This paper introduces the Analysis Integrity Framework (AIF), a 12-layer post-execution verification system designed to systematically detect and classify errors in AI-generated CTI. AIF integrates field-level fact verification, source reliability grading, cross-source contradiction detection, self-consistency checking, and source lineage enforcement. We present both an open-source implementation and a lightweight, four-layer production implementation, AIF Core, which has processed 304 analyses across 14 analysis types. We evaluate AIF using four real-world open-source intelligence investigations and a reproducible benchmark comprising 28 synthetic CTI reports with 77 injected errors across 15 error classes. The full framework achieves 94.8% recall, 62.4% precision, and an F1 score of 0.753, with 100% recall across 13 of 15 error classes. This work provides a CTI-specific error taxonomy, a deployable multi-layer verification framework, and a reproducible evaluation corpus for improving the reliability and integrity of AI-generated threat intelligence. 

---
# Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning 

**Authors**: Xin Zhang, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.25935)  

**Abstract**: Abstract tasks that humans learn after starting school are often handled well by large multimodal models, yet these models frequently misunderstand things children grasp before age two, such as the fact that obscured objects do not disappear. This is a modern version of Moravec's paradox. Interestingly, the learning paths of humans and many such models are also exactly opposite. Children first learn to see from images alone and then spend the preschool years on grounding by matching heard words with seen objects. Many large models, on the other hand, connect language models that have read vast amounts of text to vision encoders that learn to see through image-text pairs. So, is learning to see through grounding sufficient to generate this paradox? We answer this with a simplified model where scenes are composed of nested components, captions name only one level of components, and text describes how these components are combined. Learners who first learn to see from images alone need only a few image-text pairs to learn each word. Learners who learn to see through grounding require a number of image-text pairs that increases exponentially with the number of levels between pixels and words, a number that cannot be reduced by reading more text. For abstract concepts, text actually saves exactly this exponential factor compared to pixels. Experiments on synthetic data matched the predictions. On real images, the number of image-text pairs required to name an object varied about tenfold depending on the pretrained vision encoder, with the fewest always required by learners who had never read text before. 

---
# Cost-aware selection of large language models: when can a calibration winner be trusted? 

**Authors**: Joe Mansour  

**Link**: [PDF](https://arxiv.org/pdf/2612.25933)  

**Abstract**: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against the defaults. The three registered hypotheses, which required strong results in every task-run, were not supported; averaged over the nine registered task-runs, the choice was 1.0 point above the best default (90% interval -0.3 to 2.4). In exploratory analyses, the calibration margin (the leader's calibration advantage) indicated which case applied: every choice made with a margin above 2 points was the best candidate on test, and held-out regret fell from about 1.9 points at margins below 1 to 0.1 above 4. We recommend stating the exchange rate, calibrating on shared questions, and reading the margin before acting. 

---
# Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring 

**Authors**: Zhangchi Feng, Yangyifei Luo, Zhuoxiao Yang, Yuen Zeng, Wenhao Fang, Peilin Li, Junye Zhang, Tao Zhou, Chenyang Wang, Chenhui Zhu, Yilin Zhang, Tianyang Gao, Diandian Xin, Yuanyuan Wang, Shenghao Wan, Fanhao Mu, Xingyu Shi, Harry Jiang, Zhixin Cai, Stella Lin, Shichao Wang, Jie Cao, Ray Zhang, Gaowei Fan, Shiqi Gao, Yanling Liao, Yaowei Zheng, Yifan Fu, Yuanlong Yan, Bingmiao Gao, Richong Zhang, Jianxin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25928)  

**Abstract**: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 score at least 70, but only 95 also meet the validation requirements for a strict pass. Across agents, reproducibility trails question framing by 46.9 percentage points on average, and figure legibility trails chart selection by 29.4 percentage points. Aggregate scores alone cannot establish whether an agent performed the required validation checks. 

---
# DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding 

**Authors**: Shiyu Nagao, Akihiro Inokuchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.25909)  

**Abstract**: Parallel block drafters accelerate speculative decoding by predicting an entire block of future tokens in one forward pass. However, they predict each position without knowing which tokens were chosen at earlier positions, causing drafted tokens to conflict with one another and fail verification early. Existing sequential heads restore these token-to-token dependencies after the parallel pass, but they either project across the full vocabulary at a cost proportional to vocabulary size or renormalize probabilities within a small candidate set while discarding all remaining tokens. To resolve this trade-off, we introduce DSpruce, a speculative decoding framework with shortlist-restricted serial correction. DSpruce attaches a small recurrent head to a parallel drafter and updates scores only for the top-$M$ candidate tokens while leaving all other scores unchanged. Because the remaining scores do not change, DSpruce precomputes their maximum and normalization sum once in parallel, preserving the full-vocabulary distribution at a per-step cost independent of vocabulary size. Sharing this single parallel pass across branches, DSpruce advances only its recurrent state along each branch to build conditional draft trees without retraining. Across eight benchmarks on Qwen3-4B, Qwen3-8B, and Qwen3.5-4B, DSpruce reaches a mean acceptance length above 12 tokens at $N=256$ ($2.0\times$ DFlash and $1.2\times$ MFD) and accelerates autoregressive decoding by up to $11.4\times$ in Transformers ($1.6\times$ MFD and $1.8\times$ DARTree), $7.2\times$ in vLLM ($1.6\times$ DFlash), and $6.5\times$ in SGLang ($1.1\times$ MFD and $1.6\times$ DFlash). 

---
# How Synthetic Sounds Steer Chain-of-Thought in Large Audio-Language Models 

**Authors**: Xiutian Zhao, Fengtong Du, Ismail Rasim Ulgen, Aurosweta Mahapatra, Philipp Koehn, Berrak Sisman  

**Link**: [PDF](https://arxiv.org/pdf/2612.25904)  

**Abstract**: Unrelated audio is widely viewed as a disturbance that degrades textual reasoning in large audio-language models (LALMs); we show that non-speech audio can instead steer and even improve reasoning by eliciting chain-of-thought (CoT) generation. Across 10 open-weight LALMs, prepending one second of silence often suppresses CoT, whereas a selected one-second synthetic sound can restore or further encourage CoT without a text reasoning instruction in most evaluated settings and frequently improves accuracy. This effect operates largely through the first response token. Hidden-state analysis points to a partly shared cross-modal mechanism: effective sounds shift late-layer representations along a direction elicited by a text CoT instruction, and intervening along this direction reproduces or removes much of the effect. Scored by forward passes along this direction alone, a gradient-free evolution strategy stably discovers sounds that elicit CoT in every searched setting where a selected sound does. These findings show that cross-modal input in LALMs can steer explicit reasoning in both directions, reframing unrelated non-speech audio from solely a failure mode into an interpretable channel for targeting internal reasoning representations. 

---
# Tensor Restriction and Next-Token Response in Power Law Graph Attention 

**Authors**: Burc Gokden  

**Link**: [PDF](https://arxiv.org/pdf/2612.25854)  

**Abstract**: Power Law Graph Attention forms a query Gram matrix by contracting the token index. We use OpenAI's Euclidean and arithmetic tensor geometries to study how to recover $X^T Y$ from the polarized Gram map for matrices with $s\ge 2$ rows and $d\ge 3$ columns. For regrouped $N$-fold tensor powers with $N\ge 1$, the minimum size of an index shared only by the first input and the output is $\lceil(d^2/r)^N\rceil$. Here $r=d(d+1)/2$ for ordinary polarization and one less after row centering. Real local linear maps and integer maps on rational coefficients attain this bound. In a final-layer head, we hold the last query, keys and values fixed and perturb the earlier query matrix in directions orthogonal to its column space. The first variation of next-token log odds vanishes. The mixed second variation is a linear image of the centered polarization. In the tied and untied decoders studied, $\lfloor d/2\rfloor+1$ prefixes are generically necessary and sufficient for full rank. In five PLDR-LLMs, we fitted one Gram direction per head on 64 validation prefixes of 128 tokens. On 64 test prefixes of the same length, recomputing the centered-logit derivative along this direction retained a median 87.21% of squared derivative energy across 70 heads. On the eighth target sampled per test article, a lower-cost tensor fitted on test retained more energy for one head. Freezing the full map at its validation mean gave a median gain of -0.64% over predicting zero. Reusing the validation mean operator and mean tangent while recomputing attention and the suffix derivative gave 86.37% median gain. At 512 tokens with the same 64 targets and rotary positions restarting at zero, reusing the unscaled 128-token tangent gave negative gains on 69 of 70 heads. Halving the predictions post hoc gave positive gains on all 70. These local measurements do not estimate generation accuracy. 

---
# Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs 

**Authors**: Yanchao Li, Jiaqing Xie, Yusu Zhang, Yi Ban, Ben Gao, xin chen, Bo Chen, Tianfan Fu, Zhongyu Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25779)  

**Abstract**: Evaluating every new LLM on every benchmark is costly. Sparse evaluation instead estimates a model's full score from a few answers, learning from public leaderboard records of past models. These estimates lean towards past models and underestimate strong new models in particular. We trace this bias to retrieving the scores of similar past models, and show theoretically and empirically that retrieving their corrections, or discordance, reduces it. We propose DiscoRD (Discordance Retrieval for Deployment), a framework that reads these records as an evaluation memory and learns how far to trust the discordance of similar past models. Across the Open LLM Leaderboard, WILD, DataDecide and AlpacaEval benchmark collections, DiscoRD is more accurate than the baselines in nearly all settings and ranks strong models more reliably. Trusting discordance also improves some other published methods. We also find that combining methods that choose their own questions costs several times the reported budget, while DiscoRD is more accurate at equal cost. These results show that public leaderboards can serve as an evaluation memory, where discordance helps sparse evaluation recognise models that move beyond the past. Code is available at this https URL. 

---
# Prune to Fuse: Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models 

**Authors**: Haitian Zhang, Junzhe Zhou, Luxi Li, Mohan Liu, Lin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25768)  

**Abstract**: Multi-sensor vision-language models can resolve ambiguities in one sensor's observations by drawing on complementary evidence from another. Existing methods typically fuse tokens across modalities into a single representation at each location. However, this fixed allocation can dilute modality-specific evidence where both sensors are informative and waste tokens where their observations are uninformative or noisy. We formulate multi-sensor fusion as a token pruning problem and introduce Prune to Fuse (P2F), which shifts from competition between paired tokens at each location to global competition across sensors and locations under a shared budget. Cross-modal interaction first exchanges cues between paired tokens, which informs selection and preserves the cues of discarded tokens. Cross-modal pruning then ranks tokens by question relevance and visual quality with two lightweight heads and selects them greedily while rewarding newly covered question words, naturally suppressing cross-sensor redundancy. To address the limited scale of existing multi-sensor benchmarks, we introduce SensorVQA, with RGB-thermal and RGB-depth datasets that label whether each question requires RGB, the auxiliary sensor, or either; its QA pairs are generated by GPT-6 Astra and verified by humans. On both datasets, P2F outperforms the best position-wise fusion baseline at matched token budgets, improving mean accuracy by up to 2.66 points. Zero-shot tests on two existing benchmarks confirm this advantage. With Qwen2.5-VL-3B on RGB-thermal VQA, P2F remains ahead even at one quarter of the reference budget (48 visual tokens). Data, models, and code are available at this https URL 

---
# Numeral Base Determines the Fourier Features of Language Models 

**Authors**: Alper Yıldırım, Patrick Lutz, Atticus Geiger  

**Link**: [PDF](https://arxiv.org/pdf/2612.25743)  

**Abstract**: If a language model were trained on text with numbers written in a different base, how would it represent them? Typical language models are trained on base-10 numbers and learn representations that consist of Fourier features with periods matching this numeral base, i.e., 10, 5, 10/3, 10/4, and 2. We investigate how the numeral base in data influences the learned representations of numbers by rewriting every number in a pretraining corpus to be expressed in an alternative base. For each alternative language model, we (1) input an addition problem, (2) identify subspaces in the residual stream that contain the harmonics of the sum, and (3) patch in counterfactual representations from a different addition problem. For example, to replace a sum in a base-7 language model we patch subspaces for Fourier representations of periods 7, 7/2, and 7/3. Across the bases 6, 7, 8, 9, and 10, we find that patching the full harmonic family gives the strongest control over which sum the model outputs. We identify a sparse set of MLP neurons (about 1% per layer) by their contributions to the sum's Fourier harmonics and patch their activations to control the predicted digit in all five models. Finally, we leverage our analysis to understand how models implement a "carry" operation, and find that when the sum of the units digits reaches the base, the phase encoding the next digit shifts to reflect the carry. Together, our results provide a demonstration of how pretraining data shapes the representations learned by language models. 

---
# Quorum: A Multi-Reference Benchmark for Egocentric Video Captioning 

**Authors**: Daniel Zhao, Jennifer Chen, Ziyu Li, Karim El-Refai, Sunho Kevin Chung, Maggie Tan, Bai Yang, William Elloway, Qianzhong Chen, Kangxin Yuan, Philipp Wu, Daniel Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25726)  

**Abstract**: Captioned egocentric video has become a major source of training data for robot policies and world models. These captions are now produced by models at scale, so measuring their quality is essential. There is no single correct way to segment or caption a video since event boundaries can be ambiguous, and descriptions can vary in detail. Existing benchmarks typically score against one reference annotation, treating legitimate variation as error. We introduce Quorum, 25 hours of in-the-wild egocentric video from 19 different environments. Ten annotators independently segment and caption each clip from scratch, at two levels of granularity: higher-order goals over all 25 hours, and the hand-object actions that achieve them, over a 10-hour subset. In total, we provide 250 and 100 respective hours of reference annotation from about 7,700 hours of annotation effort. While annotators vary widely over how finely to segment, where to segment, and what content to mention, an audit against the video finds their captions wrong far less often than they differ, so most of this diversity is due to legitimate annotator choice. We introduce segmentation and caption metrics that credit each boundary and each described event by how many annotators agree with it. With a single reference, the choice of annotator changes which of two captions scores higher in a third of cases under our metric. The best models segment goals as well as annotators but fall short in what they describe, misidentifying the action or object two to three times as often. Different models also tend to miss the same events, so scoring models against model-drafted references would likely hide these omissions. To let models be scored against a wide range of human annotation rather than a single or model-drafted reference, we release the multi-reference egocentric video annotations, the evaluation metric, and a leaderboard. 

---
# Smaller, Cheaper, Faster: Small Language Models Are Competent Chest CT Report Generators 

**Authors**: Mahima Chaudhary, Rushil Anirudh, Jayaraman J. Thiagarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25678)  

**Abstract**: Chest CT report generators are built around ever larger language models (LMs). A state-of-the-art system, NV-Reason-CT, uses a 4.2B LM that reads every image token of the scan in its own sequence. We ask whether an LM of a few hundred million parameters can match such a system, and what it gives up in report quality. We propose a compute-first design in which a small LM reads a fine-tuned 3D CT encoder through cross-attention, trained by supervised fine-tuning and then reinforcement learning (RL) with group relative policy optimization (GRPO). We evaluate four LMs from 0.1B to 0.6B parameters with RadMatch, a clinically tiered LLM judge that no model is trained on. With this recipe and an off-the-shelf SPECTRE 3D CT encoder, our models match NV-Reason-CT on the headline metric of RadMatch, the significant-error rate (sER), with a different error profile: they state a third to a half fewer false significant findings and miss slightly more, and sER counts both alike. All four score a higher CRG, a label metric weighted by finding rarity. They need 4 to 8% of the training GPU-hours, run 2 to 12 times faster, and the recipe transfers to a second encoder. A few hundred million parameters therefore suffice for chest CT report generation. 

---
# NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses 

**Authors**: Chengzhi Liu, Zhuo Liu, Yichen Guo, Yanqing Liu, Yuxiang Lai, Zhen Zhang, Xin Yu, Yuzhe Yang, Xin Eric Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25663)  

**Abstract**: Automated harness optimization is a central research direction in the recursive self-improvement (RSI) of large language model (LLM) agents, aiming to improve agent capabilities through iterative harness modifications without updating model weights. In practice, however, Agent RSI must balance multiple competing objectives, including task utility, safety, token consumption, and tool-call cost. This raises two fundamental questions: (1) Can existing Agent RSI identify the right optimization direction? (2) Once the direction is identified, can it effectively modify the harness to achieve reliable multi-objective gains? To address these questions, we propose \textbf{NavRSI}, a closed-loop framework for multi-objective Agent RSI. The framework uses the evolving Pareto frontier to dynamically guide search, improving underperforming objectives while exploring under-covered trade-off regions. We further introduce \textbf{NavSkill}, a lightweight, evolving skill base that distills per-objective experience from previous successes and failures to guide targeted hook modifications while preserving previous gains. Experiments across four agent benchmarks and five backbone models under matched optimization token budgets demonstrate that our approach outperforms representative baselines in both best-harness overall score and Pareto frontier hypervolume, while exhibiting strong cross-benchmark generalization and robustness to alternative proposers and agent harnesses. 

---
# Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion 

**Authors**: Qiliang Liang, Jianyong Xia, Kewen Zhu, Zhihao Li, Zhong Liang, Zongchao Chen, Ran Le, Yang Song, Tao Zhang, Yunfang Wu, Yang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25624)  

**Abstract**: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require $1.09\times$ to $1.95\times$ as many tokens as the reference. Diagnostic analysis shows that contract violations account for most failures, and higher structural burden in the built codebases correlates with higher token cost. In summary, this work provides a reproducible testbed for evaluating and developing coding agents that support sustainable software evolution beyond immediate task completion. The code and data are available at this https URL 

---
# Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering 

**Authors**: Omala Koralage, Damiano Spina  

**Link**: [PDF](https://arxiv.org/pdf/2612.25581)  

**Abstract**: Adaptive Retrieval-Augmented Generation (RAG) systems such as Self-aware Knowledge Retrieval (SeaKR) typically retrieve passages iteratively based on the Large Language Model (LLM)'s internal uncertainty, but use the full retrieved passages as external context without filtering irrelevant content which can reduce answer generation quality. In this work, we examine how sentence-level filtering methods applied to retrieved passages affect answer generation in uncertainty-based adaptive RAG for multi-hop question answering. We compare two filtering approaches: within-passage sentence filtering (WPSF), which filters sentences within each retrieved passage independently and passes all filtered passages to the LLM, and cross-passage sentence filtering (CPSF), which selects the most relevant sentences globally across all retrieved passages and passes a single fused passage to the LLM. Preliminary results on the HotpotQA and 2WikiMultiHopQA multi-hop question answering datasets show that WPSF is significantly more effective than CPSF, yet neither differs significantly from the unfiltered baseline (SeaKR). A qualitative analysis indicates that the results depend largely on how filtering is integrated into SeaKR: the filtered text is not kept for later reasoning steps, which leads to repeated searches and early stops, and CPSF, by selecting a fixed number of sentences across all passages, can leave out the sentence needed for the answer. 

---
# Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment 

**Authors**: Markus Hisch, Yi Ren, Yarin Gal, Lin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25563)  

**Abstract**: The safety alignment of large language models, typically established as part of post-training pipelines, is known to degrade under subsequent fine-tuning. This phenomenon occurs not only when fine-tuning on harmful examples but also when using harmless, domain-specific utility data. We use recent developments in the theory of deep learning training dynamics to understand this phenomenon and derive a mitigation for the special case of LoRA fine-tuning. In a first-order approximation of fine-tuning dynamics, gradient steps on potentially harmful training examples change the probability of obtaining an aligned response to any other prompt. This change is mediated by the empirical neural tangent kernel (eNTK), which couples each training example to each observed prompt. We introduce dual-null LoRA, a standard LoRA adapter built to eliminate this coupling: Our adapter is initialized in approximate null spaces of both model activations and gradients, and every update during training is projected back into these null spaces. Evaluated on two base models and three fine-tuning datasets (SST-2, AG News, GSM8K), dual-null LoRA effectively keeps harmfulness (HS) and attack-success (ASR) at the levels of the pre-fine-tuning baselines without negatively impacting task learning or general capability, even at 20% harmful training examples. 

---
# Towards Pretraining and Scaling Pure Boolean Language Models 

**Authors**: Huzi Cheng, Jiachen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.25444)  

**Abstract**: Language models normally store real-valued weight matrices in every layer and update them by gradient descent. Training a Boolean logic circuit instead requires choosing the input wires and truth table of each gate while earlier layers are also changing. We ask whether next-token prediction can guide these discrete choices directly, without keeping a floating-point copy of the gate parameters. We introduce BoolGPT, an autoregressive language model whose Transformer trunk replaces all dense linear layers with four-input Boolean gates (LUT-4) and runs with multiplier-free integer and bitwise operations. During training, one backward pass propagates approximate gradients across layer activations, while each layer accumulates evidence across token chunks to rewire gates and update truth tables in place and the trunk itself contains zero trainable floating-point parameters. Pretraining from scratch on FineWeb up to 20M tokens and 155M gates, BoolGPT scales consistently with both data and circuit size, with learned gates substantially outperforming frozen-circuit baselines, especially at larger scales. Compared to floating-point training, BoolGPT surpasses standard SGD entirely and Adam in early stages, while cutting peak training memory by 72.5% to 4.18 GiB at 155M gates. Together, these results take a step toward pretraining and scaling pure Boolean language models directly in discrete logic, without floating-point weights. 

---
# Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents 

**Authors**: Woogyeol Jin, Juyong Lee, Zhiyuan He, Yuqing Yang, Kimin Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.25436)  

**Abstract**: Process reward models (PRMs) are commonly employed to provide step-level rewards for training multi-turn LLM agents with reinforcement learning (RL). In this work, we show that process rewards are more effective for RL when labeled in hindsight by observing the full trajectory, including how it unfolds after the current step. However, prior PRM approaches observe only part of the trajectory or read it in the reverse direction, creating a mismatch between how the trajectory is observed when assigning labels and how the PRM reads it, which makes it hard to leverage such labels effectively. To address this, we propose the Hindsight Process Reward Model (HPRM), which resolves this mismatch efficiently by letting the scoring token at each step read the entire trajectory as the labeler does within a single forward pass via a modified attention mask. Across various agentic domains and model backbones, HPRM improves label prediction over other PRM approaches, provides a more effective reward signal for RL, and is more robust to reward overoptimization. 

---
# Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position 

**Authors**: James O'Neill, Fergal Reid  

**Link**: [PDF](https://arxiv.org/pdf/2612.25419)  

**Abstract**: Recent work proposes that the directions found by the Jacobian lens, called J-space, form a global workspace in language models: a shared representation that many downstream computations read. Because J-space is defined by its effect on future token logits, it may instead be a vocabulary-specific readout of a deeper shared representation. We test this with a held-out consumer: a shared representation should causally control a reader whose output space played no part in defining it. In LateBind, a transformer stores an entity before it is told whether it must name it or act on it through a separate, non-vocabulary head whose mapping is re-randomized every episode, and an attention mask makes the stored state the only path to either output. In models trained with both outputs, patching the fitted J component changes 0/1,024 counterfactual actions while patching its complement matches a full-state patch. A compact subspace fitted from natural variation in the stored state, with no output gradients, redirects both outputs, so a consumer-independent code does exist; it is specific to its concept set. Two preregistered replications on 53 further checkpoints of OLMo-3-7B and OLMo-3.1-32B cross vocabulary and non-vocabulary outputs with direct and table-lookup reads: for all four consumers the J component is equivalent to an equal-rank random subspace within 5 points. In ordinary prose on frozen Qwen2.5-72B, J is readable but inert at the token where the item is stored and sufficient only at the token where the name is produced. The tested J-space therefore redirects behavior only near its own output and, at the memory position, transfers no more than an equal-rank random subspace. All main tests are single-step retrievals; a preregistered four-step extension agrees, but only one of eight models passed its gate, so longer reasoning chains are outside our claims. 

---
# RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams 

**Authors**: Hui Liu, Ziwei Wu, Ziwei Dong, Yan Han, Juanhui Li, Xing Wu, Hongye Sun, Rui Mao, Zhiji Liu, Qi He  

**Link**: [PDF](https://arxiv.org/pdf/2612.25282)  

**Abstract**: Recursive self-improvement (RSI) enables AI agents to revise their own configurations using feedback on their behavior, offering a path to automated improvement with less manual engineering. In industrial systems, this improvement must continue as user needs and operating conditions change. Providing high-quality feedback for such ongoing evolution can require costly human review or specialized evaluation infrastructure. A more natural choice is to leverage feedback that is generated through everyday user and system interactions and can reflect the evolving needs and conditions of the deployment environment. Yet these readily available signals are often noisy, e.g., incomplete, inconsistent, or incorrect. Although many RSI methods have demonstrated gains by repeatedly optimizing agents against reliable feedback on fixed task sets, applying the same process to noisy feedback can reward a modification for reproducing an error in the feedback that motivated it, even when it does not help on subsequent tasks. To tackle the challenge of continual improvement from noisy feedback, we introduce RoVeRSI in this work, a ROlling-VErified workflow for Recursive Self-Improvement. RoVeRSI proposes changes from incoming feedback and evaluates their effects on subsequent tasks that did not inform their generation or selection. Evidence accumulated across these tasks guides merging, while continued verification of merged changes supports their retention, revision, or removal. Both learning and verification use the same noisy feedback stream, without requiring a separate source of clean supervision. Experiments on an internal industrial dataset and a public continual-learning benchmark show that \roversi can evolve incrementally as new batches of noisy feedback arrive, achieving higher held-out performance than the evaluated RSI baselines while preserving most of its clean-feedback gains. 

---
# Zero Entropy Speculative Decoding 

**Authors**: Morris Yau, Chris Re, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25280)  

**Abstract**: In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target language model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target model can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate Zero Entropy Speculative Decoding, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, Zero Entropy Speculation (ZE), is an exact decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves $1.15\times$ the decoding throughput of DFlash-2. Our second algorithm, Monotone Zero Entropy Speculation (MZE), relaxes exactness while providing a certifiable counterfactual guarantee: at every prefix of the returned sequence, the next committed token is at least as likely under the target model as the token the target would draw at that prefix using the fixed randomness. Across 2,111 prompts from ten modern benchmarks, MZE achieves a $1.32\times$ end-to-end decoding speedup over DFlash-2, whilst remaining within 1% of exact decoding in aggregate benchmark accuracy. 

---
# We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written 

**Authors**: Minji Park, Seunghyun Yoon, Hyuk Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.25252)  

**Abstract**: A coding assistant saves notes in a memory file, both what the user told it and what it concluded, and rereads them later. A simple way to keep the user's word first is to mark the user's notes and tell the model in writing that they come first. If the user moved a deadline to Friday but an older assistant note says Thursday, that rule tells the model to answer Friday. We test whether models follow such a `written' rule. We build record lists from Wikipedia edit histories, treat the newest values as the user's records, and add one conflicting record holding the model's own value. Across seven open models, labelling every record barely changes accuracy, and the priority instruction leaves many errors. The model follows what is `served'. Even with the label and instruction in place, models often answer from a conflicting record dated newest, and giving it the oldest date instead raises accuracy on every model. On a second record set, where the current value is printed in no record and has to be computed from two others, models copy the outdated value that is printed, and taking out only that printed value makes the same models compute the answer on most of the documents they had copied. Deleting the conflicting record raises accuracy by up to .58 over the unlabelled list in which that record is dated newest, without training, and training with a special marker tends to reach the same accuracy. A rule that a memory system needs to hold should be applied to the records it serves. 

---
# Preserving Scientific Validity and Peer Review in the Earth and Space Sciences in the Era of AI 

**Authors**: Anna Kelbert, Alberto Accomazzi, SciX Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.25251)  

**Abstract**: It has been aptly suggested by Csiszar (2016) that pivotal moments in the history of peer review occurred when the public status of science was being renegotiated. Here, we argue that we are living through one such transition. Trust in the reliability of science is being tested by a crisis in reproducibility, driven by the big data revolution and the rapid influx of AI-generated research. Because generative AI is now producing content across every stage of the research lifecycle, including the mass drafting of manuscripts themselves, the traditional manuscript-focused publishing enterprise can no longer keep pace. Rather than attempting the futile task of eliminating generative AI from scholarly publications, our goal must be to create a resilient validation system that can scale alongside an AI-heavy future.
To achieve this, we propose redefining scientific curation through citation-informed adequacy assessments and purpose-stratified track records. This new paradigm shifts the burden of peer review away from policing text and toward validating the evidentiary chain. By utilizing automated, curated infrastructure - such as the Science Explorer (SciX) - to maintain a knowledge graph of how claims trace back to declared evidence and datasets, we can systematically track the foundational integrity of a study. This approach delegates the verification of data pipelines to scalable infrastructure, freeing human peer reviewers to focus on what matters most: evaluating the meaning, appropriateness, and implications of the scientific claims. In this rapidly evolving landscape, enriching scientific infrastructure with robust traceability and adequacy layers is the most viable path to preserving the scientific enterprise in the Earth and space sciences. 

---
# Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems 

**Authors**: Yousef Attia, Jarosław A. Chudziak  

**Link**: [PDF](https://arxiv.org/pdf/2612.25242)  

**Abstract**: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four living Sunni schools of law and a millennium of catalogued, attributed disagreements, whose LLM-curated wiki mandates parallel per-school tracks on every page, populated by a four-stage ingest pipeline and queried by a five-agent deliberative multi-agent system. On a 30-item attribution-faithfulness probe, Mushawara produces cited, school-attributed answers for 73.3% of queries (95% CI [54%-88%]) versus 0% for both a raw-LLM and a RAG baseline drawing on the same underlying evidence. Where the wiki holds a relevant page, every answer is correct and attributed; where it does not, the system falls to chance, cleanly isolating corpus coverage as the binding constraint. Any cooperative information system in a domain where stakeholders share evidence but draw materially different conclusions benefits from per-stakeholder tracks in the shared knowledge base rather than routing logic constrained to anticipated query types. 

---
# How Fine-Grained Audience Profiling Shapes LLM Audience Simulation: A Study of Chinese Cultural Short Videos 

**Authors**: Ye Wang, Wenduo Du, Hongxi Liu, Yaling Den, Xiaoshang Dong, Hongjiang Xiao, Yuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25202)  

**Abstract**: Short videos have become an important medium for disseminating Chinese culture, yet evaluating their communication effectiveness has long relied on human-subject testing, which is often costly. Focusing on Chinese cultural short videos, this study draws on evaluations from human audiences to examine how fine-grained audience profiles affect the performance of large language models (LLMs) in audience simulation. Five LLMs are compared across multiple experimental conditions, including the full persona condition, profile-ablation conditions, Chain of Thought prompting, and coarse-grained baselines. Performance is evaluated using mean absolute error, exact match rate for scalar ratings, +/-1 tolerance rate for scalar ratings, and emotion-type accuracy. The results show that fine-grained audience profiles reduce prediction errors for most models, bringing model-generated evaluations closer to human ratings. Among the profile components, demographic information emerges as the most important and consistent predictive cue, whereas personality information has only a limited effect, and the individualism score yields no clear improvement. Further analysis indicates that the models are more capable of evaluating the content presented in the videos than of accurately reproducing audiences' emotional experiences and behavioral intentions. These findings support the low-cost assessment of the communication effectiveness of Chinese cultural short videos. 

---
# Large Language Models on Social Robots: The Cost of Remote Placement and a Pre-Build Decision Procedure 

**Authors**: Zhiwu Yin, Jianbiao Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.25201)  

**Abstract**: Between 2023 and 2026, social robotics adopted large language models by placing them off the device; this critical review asks what that placement cost in deployment, interaction, and evidence. It reads the literature for four things: where computation runs, how interaction fails, what affect is claimed against what is measured, and how strong the evidence is. The corpus converged on one architecture: speech recognition, a language model, and speech synthesis chained through remote calls. Response time is therefore a chain property, and reported failures concern timing, not comprehension. Affect is claimed as a competence but evidenced predominantly in how users perceive the robot. Computation splits by function, with perception typically on the robot and cognition off it. Relational claims rest on single-session evidence. None of this is hidden; prior reviews say so. Yet no system paper in this corpus acts on it. On-device components are published, including a quantized 13-billion-parameter model answering in about one second on one GPU. Missing is not capability but the decision that places each part and reports its spending. The review offers a deployment framework assigning each capability a tier with costs, and an evaluation contract stating what each allocation owes readers. Adopting the contract needs nothing new but the vocabulary and form supplied here. 

---
# Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models 

**Authors**: Yuxu Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.25176)  

**Abstract**: Can retrieval usefulness provide an automatic preference signal for small retrieval-augmented generation (RAG) models without human preference annotation? We generate synthetic questions and references from unlabelled passages, compare answers generated with and without retrieval, and use post-hoc exact-match and token-F1 scores to construct Direct Preference Optimization (DPO) pairs. Neither candidate sees the synthetic reference during generation. The final mixed-source pool contains 111,096 deduplicated pairs from SQuAD, TriviaQA and HotpotQA evidence. On a fixed 2,000-question SQuAD evaluation, DPO increases RAG F1 from 0.2347 to 0.3359 for Qwen2.5-1.5B and from 0.1535 to 0.2578 for Llama-3.2-1B. Randomising preference directions removes the lexical gain. However, the automated semantic-correctness difference is only +0.60 percentage points, with a 95% interval of [-0.79, +2.04]; an origin-blinded author comparison also finds no detectable semantic advantage. A semantic audit finds reversed directions in about 60% of decidable retrieval-hurts cases in the audit samples. Correcting 375 high-confidence errors yields no detectable downstream benefit, while controlled direction-noise experiments show F1 degradation from 10% corruption and collapse under full inversion. These results establish lexical and short-answer format alignment across two small-model families, but do not establish the outcome signal as a sufficient proxy for semantic correctness or faithful evidence use. 

---
# Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible 

**Authors**: Soomin Kim, Eun-Ji Paeng, Seung-Sup Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.25166)  

**Abstract**: This study aimed to quantitatively examine whether and to what extent persona-prompted large language models (LLMs) can represent minority identities and simulate the life experiences of a human population, including adverse childhood experiences, recent life events, and health-related conditions.
We provided four LLMs (Llama 3.3 70B Instruct, GPT-6 Astra, Claude Opus 5, and Gemini 3.8 Flash) with persona information, comprising sociodemographic attributes and unstructured narratives, drawn from the Nemotron-Personas-Korea (NPK) dataset. We then asked 31 questions, mostly adopted from national surveys of South Korea. From 1 million NPK personas, 10,000 were randomly sampled for the primary model, Llama 3.3, and a subset of 1,000 was used for the other three models. LLM-generated responses were compared (1) with the Census for the representation of minority groups, and (2) with nationally representative datasets for life experiences and health conditions using sex- and age-standardized prevalence ratios.
Among the synthetic Korean samples generated by all four models, zero entity identified as having a registered disability, as having an immigration background, or as lesbian, gay, bisexual, or transgender. LLMs also produced a comparatively positive portrayal across adverse childhood experiences (e.g., parental divorce), recent life events (e.g., intimate partner violence), and health indicators (e.g., hypertension, depressive symptoms, current smoking).
Persona-prompted LLMs rendered minority identities invisible and undercounted social suffering and adverse health conditions. This structural bias can be explained at two stages: how the persona dataset was produced, and how the model algorithms were designed and trained. Its potential harms need to be further investigated before LLMs are more widely applied, particularly in human-targeted research and policy-making. 

---
# Calibrating Agentic LLMs for Clinical Prediction 

**Authors**: Zheqi Lv, Fuying Ding, Meihan Wei, Haoyang Li, Christos Faloutsos, Fei Wang, Chengxi Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25160)  

**Abstract**: Agentic Large Language Models (LLMs) show great promise in clinical prediction using real-world clinical data. While recent studies have primarily examined their discrimination performance, their calibration performance (that is, whether predicted probabilities accurately reflect absolute clinical risk) remains largely unknown. This gap limits their use in high-stakes medical settings, where well-calibrated risk estimates are essential for guiding treatment and prevention decision-making. In this work, we provide conditional theoretical analyses of how agentic LLM architectures, task knowledge, and tool use affect calibration performance in clinical prediction. Motivated by these analyses, we propose $C^2$Align, a Calibrated and Clinically Aligned framework, to optimize calibration while maintaining or even improving discrimination. $C^2$Align aligns two complementary agent branches: an ensemble of task-homogeneous LLM agents and a set of clinical task-inspired LLM agents. This alignment is achieved through a novel discrimination- and calibration-aware loss that encourages clinically meaningful agreement while controlling probabilistic miscalibration. We evaluate this framework on four clinical prediction benchmarks (spanning prognostic prediction and disease diagnosis tasks) using diverse LLMs, agent architectures, and calibration methods over both MIMIC-III and MIMIC-IV datasets, and on an external in-hospital mortality cohort from an independent hospital (TJH). Extensive experiments, supported by theoretical motivation under assumptions, demonstrate that $C^2$Align improves calibration while maintaining or enhancing discrimination. Our work provides a theoretical, methodological, and benchmark reference for developing well-calibrated agentic LLMs for trustworthy clinical prediction. 

---
