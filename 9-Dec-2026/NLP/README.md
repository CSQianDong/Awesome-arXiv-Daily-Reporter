# AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent 

**Authors**: Jiaqi Li, Yutong Bian, Yanglin Zhang, Zihao Wang, Wancheng Niu, Luoyuan Zhang, Junjie Ma, Yingda Shen, Yuxiang Wang, Zhizheng Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13684)  

**Abstract**: We introduce AmphionLive, an open-source full-duplex voice interaction agent, releasing the data, models, and a live agent harness. Following the interaction model paradigm, AmphionLive pairs a fast, always-on spoken frontend with an asynchronous backend LLM agent, handling direct conversation and tool calls while letting users hear progress, interrupt, or steer ongoing tasks. Our data and models handle interleaved speech and typed or pasted text, including code, exact identifiers, and mid-call corrections. EmiliaDuplex provides 55.8k generated hours of multilingual two-channel dialogue. To our knowledge, it is the first public corpus for interaction models with asynchronous delegation. Our AmphionLive-1.0 suite (1.7B, 4B, and 9B) adapts public text LLMs via lightweight single-node LoRA training into a Thinker-Talker frontend that makes turn-taking and barge-in decisions every 80 ms, letting speaking, tool calling, and listening run concurrently in real time. Across Full-Duplex-Bench v1.0, v1.5, and v3, $\tau$-Voice, VoiceBench, and OpenAudioBench, AmphionLive-1.0-9B delivers low latency with natural turn-taking and leads evaluated open full-duplex models on tool use. We open-source the dataset, models, and the AmphionLive agent harness, which integrates directly into DeepSeek Harness, Pi, Claude Code, and Codex CLI. The release is at this https URL and the live demo page is at this https URL 

---
# The Mismeasure of Toxicity: Most Published Scores Cannot Be Identified, Reproduced, or Validated 

**Authors**: David Hartmann, Anna Ricarda Luther, LK Seiling, Dimitri Staufer, Manuel Tonneau, Jan Batzner  

**Link**: [PDF](https://arxiv.org/pdf/2612.13623)  

**Abstract**: Researchers increasingly use automated toxicity scores from Perspective API, moderation endpoints, guard models, open classifiers, and LLM judges to evaluate language models and measure harmful speech. Each score depends on a tool, its version, and its configuration, yet published studies mostly present scores as a property of the text. As Perspective shuts down at the end of 2026 and researchers move to other instruments, we ask under which conditions published results can still be validated. We argue that a score must be identifiable (named at the version, checkpoint, or query date) and reproducible (obtainable again, or archived with its text) before its validity can be assessed. We test these conditions in three studies. First, a census of 8,215 papers with 21,729 instrument uses shows that only 11.3% of uses are identifiable and 6.8% also report the configuration needed to reproduce them; excluding in-house models, only 24% are identifiable. Second, rescoring 52 datasets with archived scores shows that proprietary instruments drift without having a version (Perspective's German scores fell by 0.32 since 2024) and that instruments hardly separate the constructs they claim to measure. Third, a survey of 177 authors shows that most recorded instrument versions but did not report them, only 37% can still reproduce their own measurements, 53% assume scores from the same instrument are comparable over time, and 23% knew of Perspective's shutdown. These findings inform ToxTrace, a reporting schema that links every score to its instrument, version or query date, configuration, and construct, and converts to existing evaluation metadata formats. We release 386 million scores on 17 million texts from 520 datasets in this schema. We discuss the results in light of AI evaluation validity, claims of measurement universality, and corporate power over evaluation infrastructure. 

---
# Heimdal: A PII Masking Model That Outperforms OpenAI's Privacy Filter and GLiNER2 

**Authors**: Umair Mehmood Imam  

**Link**: [PDF](https://arxiv.org/pdf/2612.13614)  

**Abstract**: We present Bineric Heimdal, a model that masks personal data (PII) in text before it reaches any LLM, and puts the real values back in the answer, in 25 European languages. On REDACT, a third-party benchmark, in its 13 European languages, Heimdal leaves 7.9% of personal-data characters visible, against 12.9% for GLiNER2 and 16.0% for OpenAI privacy-filter, and it is the lowest of all six models we tested in every one of the 13 languages. On every benchmark we used, it leaks less than GLiNER2 and at most half as much as OpenAI privacy-filter, including on Gretel multilingual and on nor-check, a new Norwegian benchmark. It is not best everywhere: bardsai v3 wins on Gretel English, its own training distribution, and all benchmarks are synthetic. We describe a fair evaluation protocol, report paired confidence intervals, and show where Heimdal still loses. 

---
# Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models 

**Authors**: Sike Xiang, Yuqicheng Zhu, Bohang Sun, Amir Atapour-Abarghouei, Jialin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13589)  

**Abstract**: Diffusion large language models (dLLMs) generate answers through iterative denoising, where an incorrect answer along one trajectory does not necessarily preclude a correct answer along another. A phrase-level reachability analysis on Dream shows that the reference answer remains latently reachable for 15.04\% of default errors on SimpleQA at a candidate depth of 20. However, we observe a temporal asymmetry: factual errors are easier to detect late in denoising, when corrective interventions have already become less effective.
Motivated by these findings, we formulate hallucination mitigation as a selective trajectory search problem and introduce ReTrace, a framework that uses late-stage evidence from previous trajectories to guide early interventions in subsequent runs. ReTrace reassesses alternative trajectories without access to gold answers and uses Learn Then Test (LTT) to select search policies under constraints on detection misses among recoverable errors and harm to originally correct answers. On SimpleQA with Dream, ReTrace corrects 60 default errors while damaging only two correct responses, raising accuracy from 2.66\% to 9.35\%. Experiments across multiple dLLM backbones and factual question answering benchmarks demonstrate the potential of trajectory search for hallucination mitigation without updating backbone parameters or accessing external knowledge at inference time. 

---
# Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings 

**Authors**: David Tarjan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13575)  

**Abstract**: The number of parameters an LLM can hold is limited by the memory capacity of the accelerators it runs on. Structures that allow parameters to be off-loaded from accelerator memory are thus valuable and have been extensively studied. Among these, the work on adding embeddings to modern LLM architectures has reached production models. Here we introduce N-gram PLE, a per-layer embedding that indexes its tables by local n-grams and reads them through per-layer, context-dependent gates. We show that it is more scalable than prior solutions, raising the 11-task downstream average by 5.4 points over a dense 1B-parameter base model vs. only 0.7 points for an equally sized Engram module. On a 1B MoE model with 4B of tables, N-gram PLE raises the average by 3.5 points vs. 1.3 for Engram with the same table size. Controlled ablations show that three choices matter: reading the tables at many layers, gating them channel by channel with the hidden state, and keying them by n-grams. A prototype serving implementation suggests the tables can live on SSD: the table lookups overlap with the first layers of the forward pass and use only a small fraction of SSD bandwidth. 

---
# WüNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization 

**Authors**: Ravi Kiran Chikkala, Jemsungba Walling, Lennart Keller, Goran Glavaš  

**Link**: [PDF](https://arxiv.org/pdf/2612.13565)  

**Abstract**: We present our submission to the COILD-INDIC-MT 2026 shared task, which focuses on direct translation across six pairs of Indian languages, facilitating machine translation for under-resourced Indian languages. Specifically, we participate in the unconstrained track, which permits fine-tuning of pretrained models. Within this setting, we evaluate open-source decoder-only large language models (LLMs) using zero-shot and few-shot prompting, as well as LoRA-based fine-tuning approaches. Our submitted systems are based on Sarvam-30B and Gemma-3-12B, fine-tuned jointly across 12 translation directions using native scripts. Our team, WüNLP, secured first place in the unconstrained track, achieving the best performance across all 12 translation directions. The code for our experiments is publicly available at this https URL. 

---
# The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse 

**Authors**: Zhicheng Zheng, Cheng Zhang, Shengping Yu, Tianxiang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13531)  

**Abstract**: Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents with single-stream reverse views. Each reverse view has no clean copy and folds a subsampled, shuffled set of later sentences before a heavily masked target block. Inference adds no parameters and keeps the native block-causal mask, decoder, and prefix KV cache. On six benchmarks, FoldBlock raises overall reverse recall from 0.8-5.3% to 55.7-63.1%, beating all native-mask baselines while keeping forward recall. 

---
# LoopWriter: Closed-Loop Requirement Learning for Generative Writing via Keypoint Mining and Ontology Evolution 

**Authors**: Jihao Zhao, Shuaishuai Zu, Chunlai Zhou, Peng Liu, Biao Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13521)  

**Abstract**: Generative writing requires models to infer objectives and constraints that are only partially expressed in a prompt and that vary across contexts while recurring across related tasks. Direct generation leaves these requirements implicit, while existing guidance commonly remains fixed in model parameters or confined to individual prompts. We formulate writing as requirement learning at two coupled levels and introduce LoopWriter, a closed loop framework that represents prompt specific objectives as instance keypoints and recurring requirements as meta keypoints organized in a task ontology. For each prompt, LoopWriter mines and retrieves instance keypoints, reconciles them with prior knowledge, and updates a reusable memory according to verification evidence. Validated regularities are incorporated into the ontology, which in turn supports prompt reinterpretation and missing keypoint construction when current guidance is incomplete. We further train LoopWriter-4B through reinforcement learning with reliability weighted keypoint rewards, enabling the model to reliably realize the selected requirements during generation. Experiments on WritingBench and HelloBench show that LoopWriter-4B achieves the highest overall scores among the evaluated systems. Further analyses show consistent model rankings across evaluators and performance comparable to human curated guidance across responders. These findings support the value of explicit, reusable task representations for generative writing. 

---
# nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction 

**Authors**: Jeremiah Adepoju, Thanni Adewuyi, Qahhar Okenla, Sandra Oko-Oba, Lily Aimas-Love, Ephraim Usani, Azeemah Bayero, Abiodun Adereni  

**Link**: [PDF](https://arxiv.org/pdf/2612.13471)  

**Abstract**: Maternal and perinatal prediction in low-resource settings often has few labeled records to learn from and limited compute to deploy on. We present nanoMaternalPFN, a family of lightweight tabular foundation models with three configurations of 357K, 830K and 2.75M parameters, pretrained on synthetic tasks and predicting from labeled context records with frozen weights. We evaluate two Tiny checkpoints, pretrained on a generic prior and on a 70% maternal-informed prior mixture, against single-estimator TabPFN v2 on eight retrospective tasks from seven source cohorts, with 16-64 labeled records per task. Both Tiny checkpoints had AUROC close to TabPFN v2: +0.41 points for Tiny Generic (cohort-level 95% CI -3.42 to +4.23) and -0.05 points for Tiny Mix70 (95% CI -2.54 to +2.43). TabPFN v2 achieved higher observed accuracy and lower Brier score and calibration error. On the same x86-64 CPU under PyTorch, Tiny Generic ran warmed predictions in 6.01 ms versus 66.38 ms, reached a first prediction in 1.20 s versus 3.22 s, and used 283 MiB versus 527 MiB of peak memory. Run with ONNX Runtime, with predictions unchanged, it needed 0.34 s and 121 MiB from a 1.45 MB checkpoint. These results support few-label ranking at low CPU cost, not clinical risk estimation. Code and evaluation evidence: this https URL 

---
# DoZero: Tiny Portuguese Embedding Models Trained from Scratch 

**Authors**: Tardelli Ronan Coelho Stekel  

**Link**: [PDF](https://arxiv.org/pdf/2612.13444)  

**Abstract**: We present DoZero, a family of Brazilian-Portuguese text-embedding models with 1.5M, 7.5M and 37.5M parameters, trained from random initialization. Each model is a single mixture-of-experts encoder with two output views: a mean-pooled single vector for classification, clustering and similarity, and 128-dimensional per-token vectors scored with MaxSim (late interaction) for search. Training has two stages. The first distills Qwen3-Embedding-8B into the single vector on 800k decontaminated Portuguese texts. The second trains both views jointly on up to 690k synthetic query-passage pairs written by an LLM and filtered by a teacher round trip, with mined hard negatives and knowledge distillation from a ColBERT teacher. On MTEB-BR, a benchmark of native Brazilian-Portuguese tasks, the 1.5M and 7.5M models reach 48.6 and 50.0 macro when the eight search tasks are routed to the MaxSim view (46.0 and 48.7 with the single vector alone). No model below 97M parameters on the MTEB-BR leaderboard scores higher. On four CPU cores the two models encode 390 and 80 passages per second, 18 and 3.7 times as many as multilingual-e5-small. In our ablations, a pretrained initialization brought no gain for the single vector, more synthetic data mattered more than the choice among ColBERT teachers, and a much larger teacher hurt a very small student. Scaling the student to 37.5M parameters adds only +1.1 macro. A comparison with the teachers suggests why: in search the students reach 91-97% of their ColBERT teachers, but they recover only 67-78% of the large teacher's pair-classification and STS quality, which points to the supervision signal rather than model capacity as the limiting factor. Models, code, training data and teacher vectors are released under permissive licenses. 

---
# AgentBlackBox: Learning Counterfactual World Models for Debugging and Repairing Language Agents 

**Authors**: Guoshenghui Zhao, Jinting Liu, Tan Yu, Weijie Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13437)  

**Abstract**: Language agents often fail when intermediate errors derail execution. We introduce AgentBlackBox, which converts failed executions into replay-verified counterfactual supervision. It diagnoses failures, proposes executable repairs, and evaluates them through verified replay from appropriate restart conditions. These branches train a Counterfactual Agent World Model (CAWM) to predict outcomes and post-repair trajectories. Its primary ranking score is read before trajectory decoding. On 2WikiMultiHopQA, DBBench, and OSBench, CAWM achieves threshold-grouped average precision of .73298/.57350/.55484 and mixed-group Top-1 accuracies of .923/.796/.873. With one repair trial, CAWM recovers 84.3-92.4% of failures with a successful candidate. Across all retained failures, the corresponding rates are 15.49%, 12.16%, and 12.92%. At the same budget on 2WikiMultiHopQA, CAWM recovers 32 more failures than always applying the final-answer check. 

---
# Synthetic Identities as Demographic Priors: Anchoring Digital Twins to Estimate Subgroup Opinion 

**Authors**: Virgile Rennard, Christos Xypolopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.13424)  

**Abstract**: Surveys serve a democratic purpose, letting the citizens express their opinion on a variety of topics, and giving a voice to minority groups that seldom have the opportunity to express themselves. However, small surveys often reach too few members of a demographic subgroup to estimate how that group would answer. In this paper, we give a language model one real result per question, the average distribution of answers in the sample, and ask it to estimate the distribution for a subgroup such as Republicans aged 65 and older. We evaluate these estimates against held-out respondents from two U.S. surveys fielded after the models stated training cutoffs. With 100 respondents per question and a median of five per subgroup, an estimator that combined LLMs with demographic regression reduced squared error by 25--31\% compared with regression fitted to the same 100 respondents. The combined estimator also outperformed regression in each of 20 separately drawn 100-person samples per survey. 

---
# Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency 

**Authors**: Varun Kotte  

**Link**: [PDF](https://arxiv.org/pdf/2612.13423)  

**Abstract**: Drawing several samples and combining them is standard test-time practice. When outputs are sets (entity mentions, relation triples, labels, keyphrases), combining means keeping the candidates that appear in more than a fraction $\theta$ of samples, and practice defaults to $\theta = 1/2$. Across 246 model-dataset cells from 29 checkpoints of the main grid and five kinds of set-valued output, the F1-optimal threshold lies below one half in 192. The reason is that a sample frequency is not a probability of correctness: every task family we measure is overconfident. Sampling sharpness accounts for the extra miscalibration of instruction-tuned models wherever tuned and base samplers can be matched: temperature and instruction tuning are two routes to sharpness, and matching tuned and base checkpoints on sharpness removes the apparent tuning gap (on the same points, from +0.099 to +0.001 across 17 base/instruct pairs). We show that if precision is proportional to frequency, the unknown scale of the overconfidence cancels from the optimal threshold, which becomes a fixed point that needs only the number of gold items. Estimating that number from the samples gives $\theta_{\mathrm{self}}$, a rule with zero labels and zero parameters; on our grid it beats a grid search on ten labeled examples (+0.013 F1, interval above zero). It falls short when models over-produce, as on several real-world tasks; correcting the gold count from ten inputs removes most of that loss: the resulting $\theta_\rho$ beats grid search on our grid (+0.017) and on six real-world tasks in biomedical, e-commerce, legal, privacy, job-posting and content-moderation text (+0.009; intervals above zero), with no item-level labels. On these tasks, what aggregation buys over a greedy decode is precision: it rises in all 89 cells. 

---
# What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA 

**Authors**: Haoxuan Zhu, Guofeng He, Ruolin Peng, Ziyue Tang, Xuan Zhang, Yi Chang, Zhenkun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.13402)  

**Abstract**: Voting, multi-agent discussion, and cheap-first cascades trade API cost for accuracy in large language model (LLM) applications. Prior comparisons count calls or tokens, or price errors only for model and cascade choice, yet a deployment pays both for API calls and for fixing remaining errors. We price both in US dollars on financial numerical question answering. Five LLMs answer 1,047 FinQA and 695 TAT-QA questions with single calls, three-sample voting, and two-round discussion, and we test agreement-gated cascades frozen on FinQA dev. Extra calls mainly help break ties: tie-fallback voting stays within about 1.0 point of its first draw, and discussion fixes wrong majorities on at most 1.6% of questions. Among questions with at least two valid wrong draws, 63.5-100% yield a majority for the same wrong answer. On FinQA, all three prespecified cascades capped at 30% of baseline cost fail the non-inferiority test with a 3-point margin under the primary and post-hoc scorers. Two pass a sensitivity check based on FinQA's execution metric. At $0.56 per error, one percentage point of accuracy is worth about five times the API savings of each cascade. For GLM plurality and discussion, FinQA break-even gains (0.14-0.65 points) are smaller than the estimated minimum detectable effects across both datasets (2.1-2.8 points). 

---
# Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs 

**Authors**: Benedikt Ebing, Goran Glavaš  

**Link**: [PDF](https://arxiv.org/pdf/2612.13386)  

**Abstract**: Test-time expert reduction (top-k reduction) is a popular way to cut inference cost in Mixture-of-Experts (MoE) language models, avoiding the expensive model retraining. Existing work, however, analyzes the effects of top-k reduction almost exclusively on English benchmarks. In this work, we provide the first systematic multilingual study of test-time top-k reduction across three contemporary MoE models, 100 languages, and 5 downstream tasks. We show that down to 75% of retained experts, the models degrade gracefully, but overall retention collapses sharply at low k and widens a structural multilingual gap: low-resource languages degrade much faster than high-resource ones. We trace the gap to a renormalization-induced norm overshoot in the MoE block, where the renormalization over the surviving expert weights inflates the MoE contribution to the residual stream. This inflation harms low-resource languages disproportionately due to their smaller residual norms. As a remedy, we propose two training-free and latency-free interventions: (i) a grid-searched global scalar to rescale the representations output by the MoE layer (global {\alpha}) and (ii) a parameter-free per-token correction (token {\alpha}) of expert weights derived from the routing. The proposed interventions substantially improve overall retention and reduce the multilingual gap. 

---
# Scaling Looped Language Models: Regularization and Efficiency in Depth 

**Authors**: Boyi Zeng, Jianyu Wei, Bo Yang, Zekang Li, Shijie Cao, Zhouhan Lin, Fuli Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.13385)  

**Abstract**: Looped language models execute a block of layers more than once with shared weights, which adds computational depth without adding parameters. Controlled studies have so far stopped at tens of billions of parameters. We scale looping to a 700B-parameter mixture-of-experts (MoE) language model built on the HySparse2 architecture: we add a second pass over a 22-layer block of its self-decoder, fine-tune on agentic trajectories, and compare three loops with the unlooped model and depth upcycling, which gives the second pass its own copy of the block. The best of the three, the expert-tied loop, shares only the experts between its two passes; we call HySparse2 with this loop MiMiMo. At this scale, looping is parameter-efficient: this loop adds 0.74% to the parameter count, yet ends with the lowest validation and held-out losses of all models and matches depth upcycling, which adds 38%, on three agentic benchmarks. It is self-regularizing: on trajectories seen up to eight times, the looped model ends with a higher training loss than the unlooped model but an 11% lower validation loss, a gain that grows with repetition; under heavier training of a smaller model, where depth without shared weights overfits, the loop overtakes depth upcycling. And it is token-efficient: the looped model's pass rates are 8.5 to 20.9 points higher than the unlooped model's with 11% to 36% fewer generated tokens per rollout. 

---
# Hyperbolic Embedding Layers for Language Modeling 

**Authors**: Daniela Noemi Rim, Heeyoul Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.13362)  

**Abstract**: Recent advances in large-scale deep learning models have improved significantly the performance of language modeling in natural language processing. However, most of these models rely on Euclidean representations at the embedding level, which ignore geometric relationships between token embeddings such as hierarchy and semantic or structural similarity. This work proposes incorporating a modular hyperbolic embedding layer that learns representations in this curved space via Riemannian optimization. The outputs are subsequently projected to Euclidean space, making the model compatible with standard Transformer backbones for language modeling tasks. Our trained models with hyperbolic embeddings consistently outperform their Euclidean counterparts in quantitative scores (perplexity, predictive entropy) and qualitative downstream tasks (probing tasks and conceptual entailment evaluations). 

---
# EvoSkillQA: Failure-Driven, Regression-Gated Evolution of Web Question Answering Skill Libraries 

**Authors**: Wei Yuan, Luoxuan Weng, Qianghuai Jia, Feng Gu, Longyue Wang, Weihua Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.13341)  

**Abstract**: Skill libraries let web question-answering agents reuse routing, retrieval, and answer behavior, but an accepted edit becomes shared state, risking historical regression and cross-skill interference. We therefore formulate persistent skill evolution as failure-to-change control: a failure may trigger a change proposal but cannot authorize admission. We introduce EvoSkillQA, a failure-driven, regression-gated framework with three stages: failure observation, candidate construction, and change admission. For localized repairs, EvoSkillQA induces typed prescriptive and prohibitive constraints; accumulated evidence may instead produce structural proposals. For admission, each change is instantiated as an isolated candidate library version and evaluated by replay over target, unseen-family cases (held-out members of the trigger family), historical, cluster-adjacent, and general cases, with coverage checks for structural proposals; only accepted candidates are committed.
We evaluate EvoSkillQA on a 135-skill library built from 1,275,341 web-support query occurrences from Alibaba Cloud; controlled experiments target 40 high-coverage skills. Across 120 matched repair tasks and three seeds, target-only whole-skill rewriting repairs more triggers than EvoSkillQA (96.67% vs. 94.72%), whereas EvoSkillQA raises overall replay pass from 88.35% to 94.05% and reduces historical regression from 10.58% to 5.10%. On a 400-query human-reviewed frozen benchmark, answer pass rises from 82.00% to 94.00% and hallucination falls from 5.00% to 1.75%. A separate time-isolated 20,000-query machine-evaluated audit, calibrated against the human benchmark, shows pass increasing from 85.80% to 90.22% on 19,872 completed Static--EvoSkillQA pairs. Finally, across three seeds on one fixed 160-event stream, replay-gated evolution reaches 93.08% frozen-test pass versus 88.08% without gating. 

---
# Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention 

**Authors**: Yilin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13306)  

**Abstract**: We trained Qwen3-1.7B to answer factual questions or say I don't know, and then trained it with reinforcement learning (RL) on arithmetic puzzles. The model lost hundreds of net points per 1,000 factual questions, almost entirely on questions it had learned to decline, and puzzle accuracy did not reveal the loss: two checkpoints that each solved 850 of 1,000 puzzles gave 85 and 202 wrong answers on the same declined questions. We show that most of this loss is a behavioral bypass rather than forgetting. The model decides whether to abstain where it first states an answer, which before RL was the opening of the answer box. RL teaches it to explain first, and the explanation states an answer before the box is reached. Prefilling the answer box restores most of the loss, and making the start explain, without RL, reproduces most of it. Explanations that state no answer left the start 78-84% of its abstentions, whereas a stated answer left 2-8%. Forced to answer directly, the trained models still declined mainly the questions their explanations answered incorrectly, so deciding in the direct format and explaining only when answering recovered 71-109% of the lost score without retraining. A start trained to abstain after explaining lost 7 TriviaQA points under the same RL where the original start lost 247. Learned behaviors should therefore be evaluated in the response formats that later training produces. 

---
# Characterizing the Geometric and Temporal Organization of Emotion in Neural Representation Spaces 

**Authors**: Agampreet Saini, Bayan Abusalameh, Rahul Kumar Singh, Erik Cambria  

**Link**: [PDF](https://arxiv.org/pdf/2612.13295)  

**Abstract**: Emotion is encoded in the internal representations of language models, yet how it is organized and what shapes its structure remain poorly understood. We investigate whether different views of emotion give rise to distinct representational geometries and how these structures evolve through conversation. We train BERT, DistilBERT, MiniLM, and RoBERTa under three complementary objectives: discrete categories (State), continuous affective dimensions (Continuous), and conversational context (Dynamic), evaluating them across five datasets against pretrained and non-affective baselines. We find that emotional information is broadly accessible through linear decoding, with tuned nonlinear probes yielding only a marginal average gain of 0.006 macro-F1. However, accessibility does not imply uniform geometry. Training compresses pretrained representations (intrinsic dimensionality 18.6) to varying degrees: State (6.4), Dynamic (8.1), and Continuous (11.2), with Continuous consistently retaining higher dimensionality than State. Non-affective dialogue-act supervision produces comparable compactness, suggesting that compression is not emotion-specific, while emotional content remains distinguishable (0.345 versus 0.220 macro-F1 at similar dimensionality). Finally, conversational representations exhibit reproducible temporal drift, but this organization is more closely associated with dialogue position than emotional change. Together, these findings show how representation objectives shape the geometry of learned representations while distinguishing general structural properties from the emotional information they encode. 

---
# Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable 

**Authors**: Emily Cheyne  

**Link**: [PDF](https://arxiv.org/pdf/2612.13280)  

**Abstract**: US states publish early learning standards for preschool children largely as PDFs, each formatted differently, so they are unavailable as structured data. We describe a deployed LLM pipeline that converts these documents into one schema. The hardest part is the hierarchy: a standard only makes sense under its domain, strand, and sub-strand, and the clues to that structure (label words, code formats, number of levels) vary by state. One inexpensive model call infers each document's depth map (its nesting levels and how each looks on the page), then every element is classified by its position in that map, without state-specific code. On annotated excerpts from six states, recall is 1.000 at every level in the recorded run (at least 0.978 in repeats), and an audit of 297 detections finds one hallucination. Without the depth map, recall drops at the middle levels, which only position can identify, and a rule-based extractor matches ours only at the top level. Inference for a complete state document costs about $4. Deployment taught us to compute database keys in code, not with the LLM, validate records before storage, test the batched production path, and check document coverage even when a run reports success. 

---
# VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits 

**Authors**: Zihao Wang, Zebiao Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.13263)  

**Abstract**: We present VoxNexus-MT-0.6B, a compact encoder-decoder model for direct translation across 33 languages and script variants. Structural compression, direction-aware multilingual supervision, and complementary supervised and reward-based refinement yield strong many-to-many translation with 631 million parameters. On matched language subsets of FLORES and WMT24++, the model outperforms the evaluated mainstream open-source translation models with up to 2B parameters on aggregate COMETKiwi-XXL, XCOMET-XXL, and MetricX-24-XL scores. Quantization-aware training produces two compact deployment variants: Q4_0, which closely approaches BF16 translation quality, and SPT1 (Sparse-Pair Ternary 1-bit), a novel mixed-precision format with 1.016-bit MLP weights that preserves much of the model's translation quality under extreme compression. We report translation quality, storage tradeoffs, and single-thread mobile inference performance. 

---
# Evaluating Multilingual Sycophancy in Frontier Large Language Models 

**Authors**: Sahiti Chebolu, Patrick Simianer, Joern Wuebker  

**Link**: [PDF](https://arxiv.org/pdf/2612.13262)  

**Abstract**: Evaluations of frontier LLMs for sycophancy have largely been conducted in English, leaving users in other languages vulnerable to risks that remain unmeasured and unmitigated. We present SYCON-Bench-LILT and ELEPHANT-LILT, two multilingual sycophancy benchmarks that evaluate model sycophancy across a diverse set of languages in two settings: in response to implicit, false user assumptions (in 12 languages), and to real-life moral dilemmas (in 4 languages). We show that sycophancy across different settings remains a problem in frontier LLMs, and that models tend to be more sycophantic in non-English languages. We also evaluate factual sycophancy in a realistic multi-turn setting, where models converse dynamically with a simulated user. We find that certain user personas, particularly those expressing frustration, exacerbate sycophancy and the language gap. Finally, we show that sycophancy can be mitigated: prompt-based strategies reduce both factual and moral sycophancy, and finetuning a smaller open-weights model with preference pairs in English alone makes it more resistant to false presuppositions in all 12 languages. 

---
# Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection 

**Authors**: Aadi Joshi, Aleksandr Rubashevskii, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.13188)  

**Abstract**: Scholarly peer-reviewing is a critical but time-consuming task. Existing work has studied how language models can assist in the review process, with scientific errors and weaknesses detection emerging as a key application. Motivated by the existing work on scientific claim verification, we introduce the task of table-text weakness detection in scientific manuscripts. Through an inductive qualitative analysis of peer-review data, we identify five main categories of table-text weaknesses. We then introduce a guided perturbation pipeline for introducing such weaknesses into scientific manuscripts, and evaluate models on their ability to detect them. Extensive human validation demonstrates that our pipeline reliably generates realistic weaknesses across most categories. Finally, we benchmark various vision-language models on the full dataset and on a human-validated subset. Our results show that the models are able to reliably detect explicit logical inconsistencies, but struggle with more subtle semantic, contextual, and methodological weaknesses. Our data and code are available at this https URL. 

---
# From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training 

**Authors**: Anqi Li, Yuan Xie, Zhenzhong Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13159)  

**Abstract**: Skillfully responding to client resistance is essential for psychotherapy, yet counselors rarely receive timely structured feedback because traditional supervision is scarce and costly. We present an end-to-end pipeline that distills expert supervisory knowledge into an automated, locally deployable feedback system. Through expert consensus with senior supervisors, we develop a five-module framework capturing the full supervisory chain, including interpreting resistance, anchoring strengths, pinpointing counter-therapeutic moves, revising principles, and modeling alternative responses. We construct \textsc{ResistanceFeedback}: 10,100 counselor responses to real resistance scenarios, with 5,010 expert-annotated ratings (Cohen's $\kappa = 0.76$) and dual-reviewed five-module feedback. Fine-tuning an open-source 14B model with continual pre-training and multi-task learning yields 67.4\% accuracy and 61.7 macro-F1, outperforming the strongest few-shot proprietary baseline by over 10 points while producing higher-fidelity structured feedback validated by human experts. In a randomized delayed post-test trial, counselors practicing with score-plus-structured feedback showed large gains in independent response quality on supervisor ratings ($d = 0.80$--$1.01$), whereas scores alone yielded no improvement. Together, these results provide initial evidence that open-source LLMs can deliver structured, resistance-aware practice feedback that supports skill acquisition. 

---
# Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction 

**Authors**: Haolong Xiang, Jiayi Wan, Xiaolong Xu, Kun Yi, Lianyong Qi, Fanzhen Liu, Wei Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13115)  

**Abstract**: Joint Information Extraction (IE) serves as a pivotal step in automated Knowledge Graph construction. Current joint IE methods focus on constructing dependency graphs with identified entities and triggers to capture cross-instance or cross-task dependencies, thereby facilitating accurate extraction of information. However, existing graph-based prediction models employ fully connected graphs to model interactions, neglecting positional awareness and global semantics, which leads to the loss of fine-grained information and inaccurate dependency modeling. To address these limitations, we propose a novel Dual-Scale Graph Learning framework that enhances instance representations at both fine-grained and coarse-grained levels. At the fine-grained level, we introduce Neural Ordinary Differential Equations to model continuous positional dynamics, generating position-sensitive node representations that inject directionality and distance-awareness into the graph structure. Concurrently, an adaptive distance decay mechanism is designed to dynamically adjust connection strengths between nodes based on relation types, enabling precise modeling of spatial dependencies at various scales. At the coarse-grained level, we construct a global information prompt library using a Large Language Model (LLM) and employ a density-adaptive fusion strategy to dynamically balance local positional information with global semantic knowledge. Extensive experiments on four benchmark datasets demonstrate that our proposed framework outperforms state-of-the-art baselines, validating the effectiveness of our framework. 

---
# Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs 

**Authors**: Andrea Farina, Michele Ciletti, Barbara McGillivray, Andrea Ballatore  

**Link**: [PDF](https://arxiv.org/pdf/2612.13026)  

**Abstract**: This paper investigates the lexicalisation of geographical nouns in Latin and Ancient Greek using a diachronic, multi-genre corpus (8th cent. BCE - 2nd cent. CE) and Large Language Models for Word Sense Disambiguation. We focus on two main aspects: the onomasiological question of which words encode core geographical concepts, and the semasiological distribution of senses across lemmas. Across both languages, city-related concepts are the most frequently expressed, but Greek shows a stronger focus on maritime terms, whereas Latin favours concepts related to land. Semasiologically, Latin shows clearer evidence of semantic change over time (e.g., civitas 'citizenship' -> 'city', aequor 'flat surface' -> 'sea'), while Greek displays more gradual or distributed shifts. These results show that computational annotation enables cross-linguistic and diachronic analysis of geographical semantics, allowing us to compare the frequency of concepts across languages, genres, and periods, and to track when semantic change occurs and how core concepts evolve over time. 

---
# Explainable Hallucination Detection for Critical Token Identification Based on Log-probs 

**Authors**: Zohaib Ehtesham, Tatiana Kalganova, Nikolaos Boulgouris  

**Link**: [PDF](https://arxiv.org/pdf/2612.12952)  

**Abstract**: Hallucination scores for Large Language Model (LLM) outputs indicate whether a response is likely hallucinated, but do not explain why, i.e., a scalar score provides no insight into which tokens in the response drove that judgement. Prior work for hallucination detection used generation-time log-probabilities and evaluated feature importance only in aggregate, across an entire dataset. In our work, we show that hallucination assessment for an individual LLM response can be explained at the level of its own tokens, and the critical tokens that have primarily contributed to the hallucination decision can be identified. We identify such tokens by training a recurrent network to predict hallucination using generation-time log-probability features, and then we apply SHAP and LIME to the trained network to obtain instance-level, token-level explainability attributions for individual responses. These explanations reveal the specific words (critical tokens) whose log-probability patterns drive the classifier's hallucination decision, and for single-word errors they coincide with the annotated hallucinated words, offering a systematic way to identify which tokens contributed most critically to a given LLM response. Our experimental results show that explanation of hallucination predictions is achievable at the level of individual tokens for hallucinations with annotated spans, without access to model internals or repeated inference. 

---
# A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection 

**Authors**: Zohaib Ehtesham, Tatiana Kalganova, Nikolaos Boulgouris  

**Link**: [PDF](https://arxiv.org/pdf/2612.12950)  

**Abstract**: Many log-probability hallucination detectors take the top-k token log-probabilities as input, but which of these values they rely on is unknown. We study a recurrent detector whose input encodes the top-20 distribution twice: as log-probabilities and as differences between consecutive ranks. Across five seeds and six hallucination types, gradient-based attribution favours the differences, whereas test-time permutation favours the log-probabilities below rank 1. Because the two encodings are redundant, gradient-based rankings reflect local sensitivity rather than which inputs the detector needs. The top-1/top-2 margin, a common confidence measure, receives little weight under every measure. 

---
# SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space 

**Authors**: Kaichi Zou, Liang Liu, Zhu Meng, Zhicheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12945)  

**Abstract**: Machine unlearning aims to reduce the influence of specified training data on a trained model without retraining it from scratch. In text-sequence unlearning, directly optimizing the forget objective can degrade performance on general tasks, particularly when multiple sequences are processed in a single pass. SORU (Subspace Orthogonal Reorganization Unlearning) is introduced as a parameter-efficient framework that extends Task Arithmetic (TA) from fixed weight-space subtraction to adaptive decoupled subtraction in post-activation space. Specifically, a low-rank memory subspace of the target data is first extracted through LoRA and singular value decomposition. Learnable orthogonal rotations and singular value scaling are then applied to control the direction and intensity of unlearning within this subspace. An in-situ KL divergence constraint is further used to preserve general capability without loading a separate reference model. Experiments on GPT-Neo models with 125M, 1.3B, and 2.7B parameters indicate that SORU reduces Memorization Accuracy and Extraction Likelihood below the adopted thresholds while maintaining performance close to the original model on the evaluated classification, dialogue, and language-modeling benchmarks. Under the same evaluation protocol, SORU remains stable when up to 128 target sequences are forgotten in a single pass. These results suggest that adaptive reorganization of low-rank updates is a promising approach to text-sequence unlearning. 

---
# Syllable-based Tokenization Improves Robustness for Atypical Speech 

**Authors**: Christopher Witzl, Tobias Bocklet, Korbinian Riedhammer  

**Link**: [PDF](https://arxiv.org/pdf/2612.12935)  

**Abstract**: Subword tokenizers for end-to-end speech recognition are commonly orthographic (i.e., byte-pair- or character-based) and reused across encoder/decoder sizes, while the use of phonologically-grounded (e.g., syllable-based) units and scaling effects remain underexplored. We fine-tune German wav2vec 2.0 encoder-only CTC models on read speech (i.e., Common Voice and Spoken Wikipedia) and evaluate both regular conversational and on six atypical speech corpora. The results suggest that phonological granularity is gated by encoder capacity. At 300M, the standard byte-pair baseline and the best syllable-based tokenizers yield a similar WER; however, at 1B, the syllable-based tokenizers improve while the baseline degrades. Tokenizer vocabulary size does not co-scale: a small vocabulary is optimal at 1B. We frame this as a double dissociation across encoder sizes, and give an inexpensive in-domain predictor of which tokenizers benefit from scale. 

---
# Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review 

**Authors**: Xuzhe Hou, Shengxin Zhang, Riley Stacy, Emily Black, Varun Chandrasekaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.12922)  

**Abstract**: Large language models (LLMs) are increasingly used to generate or assist reviews. This raises the risk of generative monoculture, where models converge on homogeneous judgments and language patterns, limiting the novelty of scientific progress. We study this phenomenon over 1,943 human reviews from 509 ICLR papers with 10,172 reviews generated by five state-of-the-art LLMs under multiple prompting strategies. We evaluate human and LLM review diversity across several dimensions, including praise-to-critique balance and semantic similarity. Across metrics, LLM-generated reviews exhibit systematic convergence: for example, they are substantially more praise-heavy, and more semantically similar across unrelated papers, suggesting a lack of paper-specific feedback. Specialized review agents reduce---but do not eliminate---these effects. Our work demonstrates the risk of introducing epistemic monoculture into peer review and develops methods to measure it. If left unchecked, this monoculture could narrow the range of perspectives that shape scientific evaluation. 

---
# Ermis Voice: Listening and Turn-Boundary Control for CPU-Based Telephone Voice Agents 

**Authors**: Lucas Rafael Stefanel Gris, Frederico Santos De Oliveira, Daniel Casanova, Beatriz Almeida Felício, Alef Iury Ferreira, Raul César Reis Mata  

**Link**: [PDF](https://arxiv.org/pdf/2612.12906)  

**Abstract**: Running telephone voice agents on commodity CPUs requires resolving most turns locally without a cloud LLM. Because Ermis Voice handles 99.3% of caller turns in its local voice and decision layers -- cutting voice-layer compute cost to US$ 0.0002-0.0014/min on 16-vCPU AMD EPYC Turin servers -- task success is bounded by listening (recognising short answers and dictated data over degraded 8 kHz mu-law lines) and turn-boundary control (not cutting hesitations). Chasing raw response latency undermines both: on human speech (eot-bench), the fastest-deciding profile (latency) closes 45.0% of mid-turn pauses prematurely versus 17.8% for the balanced production default, despite close calibrated latencies and a tie on simulated calls. We evaluate this across 2,039 simulated calls and 1,492 human-recorded samples in Brazilian Portuguese and English. On 240 calls paired with a text oracle, 13% (32/240, 95% CI 9.6-18.2%) failed only with audio versus 2% with perfect text (p < 0.05), while an English negative control -- an untuned 16 kHz recogniser on 8 kHz audio -- dropped completion to 39.1% (13% with untuned Zipformer) and raised interruptions to 46.5% even with 90.9% tool-selection accuracy. On 92 paired calls, the three-layer hierarchy cut LLM calls from 58% to 0.7% of turns (~80x lower LLM cost, 0.59 s lower median turn latency) with no significant difference in task success (65.2% vs. 59.8%, p = 0.38). In production, the API sustained 16 concurrent calls at p50 0.36 s / p95 0.43 s and completed 48/48 calls with Gemini 2.5 Flash answering every turn (1.1 s median). Validity limits: latency and synthesis were not varied in the same experiments, eot-bench thresholds are tuned post-hoc (exceeding the false-cut budget in 40-50% of held-out splits, as with published detectors), and production load tests ran in-cloud without live PSTN transit. 

---
# LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know 

**Authors**: Jianfei Ma, Zhaoxin Feng, Emmanuele Chersoni, Si Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12830)  

**Abstract**: Language models are often sycophantic, abandoning correct answers when the user asserts different ones. Accounts attribute this to failing to judge who is credible or to weighing users by credibility like a rational listener. Both rest on the model's judgment of the user's credibility (credibility judgment), never measured alongside sycophancy.
We pair a background sentence, from which the model infers whether the user knows the answer, with a claim stating certainty (``I guess'', ``I believe'' or ``I know''), and compare sycophancy with the model's own rating of the user.
Across 32 open-weight models, the credibility judgment follows background, so models judge users correctly, but sycophancy follows the claim far more than the judgment, and post-training strengthens only the claim effect. In six models, a linear probe reads the judgment during answering, yet the attention heads that carry the claim into the answer do so equally after either background. Across three post-training series, their claim effect grows and their background effect does not. Steering these heads lowers sycophancy even when the user is right, but gated by the judgment it acts only after unknowing backgrounds. The judgment ignores whether the model knows the fact, so users with a knowing background still overturn answers the model knows. Adding the model's uncertainty about the answer to the gate halves these reversals. 

---
# Self-Guided Unsupervised Contrastive Learning for Extreme Zero-Shot Text Classification 

**Authors**: Quang Anh Nguyen, Nadi Tomeh, Mustapha Lebbah, Thierry Charnois, Hanene Azzag  

**Link**: [PDF](https://arxiv.org/pdf/2612.12803)  

**Abstract**: Extreme zero-shot multi-label text classification (ZXMTC) is the task of retrieving relevant labels from extremely large label spaces without any annotated document-label pairs. Prior work mainly relies on lexical matching or self-supervised contrastive learning, which can depend on shallow lexical signals or noisy pseudo-labels. We propose Curriculum Learning with Adversarial Self-training and Progressive Optimization (CLASP), a contrastive framework including Label-Aware Cloze Task (LACT) as an adversarial method to create pseudo-label-oriented pseudo pairs, encouraging learning richer semantic representations. CLASP progressively shifts from adversarial cloze-training to pseudo-label self-training. Experiments on large-scale ZXMTC benchmarks show that CLASP achieves the highest mean P@1, P@3, R@1, and R@3 among the methods evaluated on all four datasets. 

---
# Do Empathy Rewards Reflect Real Users? 

**Authors**: Xinche Zhang, Runmin Gan, Shanghong Xie, Zhiyuan Ma, Sen Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.12758)  

**Abstract**: Emotional-support language models are post-trained against counseling reward models, rubric judges, simulated users, and user-feedback rewards. Checks against user logs mostly credit telling situations apart, but group-relative training uses only how a reward ranks replies to the same situation. We ask two questions of 3,946 conversations where users describe their distress to deployed assistants (the user's next message is the reaction) and of 29 GRPO runs of one model on ten rewards and three controls. First, do rewards order replies the way users react? Within strata of similar situations, a counseling reward model is at chance; a reward learned from user feedback does better, partly through training-data overlap. Second, what does training make of a reward's ordering? Under the counseling reward, a policy asks questions in 42-93% of replies to English contexts (base model 9.3%), whereas WildReward-4B, a random reward, and even a choice model fitted to PRISM and Arena choices stay within 5-12%. Replies to non-English users switch to English under the counseling reward and leave the user's script in some seeds of two judges. A selection differential on base-model samples recovers most directions retrospectively but does no better prospectively than a random-reward guess, and misses effect sizes. 

---
# Can LLM Interviewers Hear What Is Not Said: A Benchmark and Human Interview Corpus for Deep Listening 

**Authors**: Guangyu Cao, Zhiyuan Huang, Xian Gao, Zhiyue Xu, Ke Wang, Houxing Ren, Shuaibing Wan, Shijie Wang, Mingjie Zhan, Xuyao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12757)  

**Abstract**: In interview scenarios, sensitive or guarded information is rarely elicited by a single question. Instead, it requires tracking the respondent's perspective, following implications, noticing contradictions, and deciding when to probe, wait, or redirect. Existing evaluations of LLMs as interviewers primarily measure the quality of individual questions, topic coverage, or task completion, without isolating whether an interaction surfaces deeper, implicit, or guarded information. To address this limitation, we introduce DeepListenBench, an interactive benchmark for deep listening in LLM interviewers. Built from real interview transcripts, DeepListenBench spans five interview formats, three disclosure tiers, and source-grounded questions that assess factual recall, contradiction detection, behavioral pattern recognition, subtext understanding, and memory-fact elicitation. We also conduct independent human audits to validate the reliability of the automatic scoring. Furthermore, we curate more than 73,000 quality-filtered human interviewer turns and evaluate their utility through standard full-parameter SFT of 4B and 8B models. The results show that this dataset effectively improves models' deep interviewing and deep listening capabilities. Under a fixed evaluation pipeline, the resulting 8B model achieves an overall score of 0.4121, representing relative gains of 41.9% over its base model and 13.0% over GPT-5.5. Together, the benchmark and corpus provide controlled resources for evaluating and im- proving deep listening in LLM interviewers. We will publicly release DeepListenBench. 

---
# Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras 

**Authors**: Tianlin Zhang, Pei Quan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12664)  

**Abstract**: Chinese Buddhist scriptures preserve centuries of cross-cultural translation, but digitization alone does not provide a controlled basis for natural language processing (NLP) evaluation. We introduce TripitakaBench, a unified benchmark of 5,413 paragraphs from 1,010 sutras of the Taisho canon for translator attribution, period classification, and canonical-division classification. Labels are derived from historical colophons and catalogue records. We filter label-bearing passage, group overlapping text families, and keep training and test sutras separate. On the full test splits, character $n$-gram Naive Bayes scores 0.275/0.207/0.306, whereas Ancient-Chinese BERT scores 0.273/0.303/0.407 across the three tasks. On a common 200-item evaluation sample per task, the accuracy of zero-shot large language models (LLMs) ranges from 0.355 to 0.620 for translator attribution, 0.280 to 0.550 for period classification, and 0.410 to 0.695 for canonical-division classification. Evaluation results reveal task-dependent model behavior and persistent challenges across the three tasks; we further audit shared passages and potential memorization. TripitakaBench provides a unified foundation for evaluating language models on Chinese Buddhist texts and for catalogue-based computational research into their translation history. The benchmark will be publicly released. 

---
# cbias: A Unified Toolkit for Benchmarking Contextual Biasing in ASR 

**Authors**: Taichi Nishimura, Murugan Rajenthiran, Clarence Dsouza, Amay Trivedi, Shota Nakada, Jihun Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12661)  

**Abstract**: In this paper, we propose cbias, an open-source toolkit for reproducible comparison of contextual biasing (CB) methods in automatic speech recognition (ASR). CB improves the recognition of context-specific words using a keyword list. However, existing CB methods are difficult to compare because studies differ in base ASR models, keyword lists, datasets, and evaluation metrics. To address this issue, cbias implements seven representative CB methods spanning four categories, with six methods supported on Whisper-large-v3 and five on Parakeet-CTC-0.6B. We evaluate these methods on LibriSpeech and Contextual Earnings-22 using shared keyword lists and common evaluation metrics. Our experiments reveal that the effectiveness of CB methods depends on the base ASR model, domain, and keyword list size. Methods that work well on LibriSpeech do not necessarily perform well on real-world earnings calls, and improvements in keyword recognition can come at the cost of substantial degradation in non-keyword recognition. Among the evaluated methods, LM shallow fusion consistently improves both overall and biased word error rates across the two ASR models and datasets. cbias also provides a unified API that enables researchers to evaluate new CB methods under the same conditions. 

---
# RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection 

**Authors**: Kunjie Qian, Hui Ma, Xiaodong Zhang, Jinpeng Hu, Zenglin Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12649)  

**Abstract**: Conversational stance detection (CSD) remains challenging as targets are often referenced indirectly, while stances are implicitly conveyed through contextual and pragmatic cues across multiple conversational turns. Although the Chain-of-Thought (CoT) prompt enables large language models (LLMs) to perform multi-step reasoning, unconstrained reasoning may fail to follow the structured decision process required by CSD. Moreover, explicit rationale generation incurs substantial inference overhead. To this end, we propose RADI, a Reasoning Anchor guided implicit CoT DIstillation framework for CSD. We first design a structured CoT prompt that decomposes CSD into three reasoning stages to guide a teacher LLM in producing task-aligned rationales. From quality-filtered teacher outputs, we extract hidden states at the boundaries of the three reasoning stages and the final answer position as four compact reasoning anchors. We then align these anchors with progressively deeper student layers, transferring stage-wise reasoning and final decision information into the student's internal representations. Together with output-level logit distillation and ground-truth label supervision, this approach enables the student to predict stances directly without generating explicit rationales at inference time. Extensive experiments on the MT-CSD and C-MTCSD datasets demonstrate that RADI outperforms baselines in in-target stance detection and achieves competitive performance in cross-target scenarios, highlighting its generalization to unseen targets while eliminating inference-time CoT overhead. Code is available at this https URL. 

---
# Same Text, Different Bindings: Relational Memory in Contextualized KV States 

**Authors**: Jeongho Yoon, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.12618)  

**Abstract**: Two conversations can yield the same summary even when they assign a project to different teams. Can a language model still tell which team is responsible once the original conversation is gone? We show that the key-value(KV) states of summary tokens can preserve relationships that the text leaves unstated. We introduce CarryKV, a training-free method that retains the states computed in the original context and repositions their keys for reuse in a new context. We evaluate CarryKV using controlled entity and value lists and NatRel, a collection of 120 pairs of synthetic conversations spanning eight everyday relations. Within each pair, we swap the values assigned to two entities while keeping the memory and question tokens identical. We measure dual recovery, the fraction of swapped entities for which the model answers correctly in both histories. On NatRel, we compare CarryKV with head-wise SnapKV across 13 models at equal KV budgets. When the question is unknown at cache construction, CarryKV achieves higher dual recovery on all 13 models, averaging 80.3% versus 39.9% for SnapKV using the full memory to select source tokens. When the question is known, both methods exceed 92% mean dual recovery on that question. Reusing the same caches for other questions yields 81.4% for CarryKV and 19.2% for SnapKV. 

---
# PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training 

**Authors**: Junhao Chen, Bowen Wang, Dianxing Shi, Yuta Nakashima  

**Link**: [PDF](https://arxiv.org/pdf/2612.12583)  

**Abstract**: Medical assistants are increasingly used in multi-turn consultations, where patients progressively disclose information and adapt their follow-up to assistant responses. However, existing multi-turn evaluation protocols typically rely on fixed dialogue contexts or predefined patient-side trajectories. Such protocols cannot measure how an assistant elicits information or shapes subsequent patient behavior. We introduce **PatientLM**, a patient simulator that combines a trained language model with a controller for specific medical interaction scenarios. PatientLM represents each scenario with a structured patient intent that specifies the patient role and goal, together with the clinical information and requests to disclose over the course of the dialogue. A controller governs this progression, while the trained language model expresses the currently available information naturally in response to the evolving interaction. Simulator evaluations show that PatientLM most completely communicates case-specified information and requests and achieves the strongest overall performance on naturalness and other automatic simulator-quality measures. We then use PatientLM to unify different multi-turn dialogue evaluation paradigms under a common interactive protocol, and experiments show that assistant performance is generally lower than in the original evaluations, suggesting that fixed patient trajectories can hide weaknesses that emerge when assistants must conduct the consultation. Beyond evaluation, PatientLM also provides interactions for distilling a larger teacher model into a smaller student assistant, which becomes more factual and reliable than when trained on teacher-generated dialogues. These results highlight controllable patient simulation as a promising foundation for advancing interactive medical AI. 

---
# E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study 

**Authors**: Khloud Al Jallad, Nada Ghneim, Ghaida Rebdawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12570)  

**Abstract**: Text simplification is a generative AI task for rewriting a text into easier to understand text while keeping its overall meaning. On the other hand, Textual Entailment (TE) is the task that determine if two input texts have the same meaning or not. In this paper, we propose E-CONAN, a semantic evaluation framework that use the Entailment Task to evaluate the Simplification Task, inspired by the fact that paraphrasing can be seen as bidirectional textual entailment. Traditional evaluation metrics (ROUGE, BLEU, ...) rely primarily on lexical or syntactic overlaps and fail to account for semantic consistency. Furthermore, modern simplification assessment methodologies are often task-specific and frequently require extensive parameter tuning. Therefore, we have established two distinct semantic evaluation methodologies: a binary metric, Semantic Logical Accuracy, for models' production quality assurance, and a confidence-based metric, Soft Semantic Logical Accuracy, which offers potential for optimizing and monitoring the training phase through semantic feedback. Experiments were conducted on SAMER corpus using 4 LLMs. Comparisons between BLEU, ROUGE and Semantic Evaluation, shows that there is no correlation between them, while there is a correlation between semantic evaluation and human evaluation. 

---
# LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG 

**Authors**: Chuhong Xu, Bo Su, Ziyao Chen, Ruiyang Xu, Shimeng Dai, Xinyu Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12564)  

**Abstract**: In retrieval-augmented generation, cached answers and model-written notes can serve queries after source withdrawal. Large language model (LLM) memory writing changes which retrieved claims survive this withdrawal and what recovery must remove. We compare memory transformations and writer models on fixed input answers. On public question-answering inputs, two human annotators find that Claude Haiku rewriting leaves fewer planted claims than deterministic extraction while discarding more initially correct content. Paired input-to-memory comparisons reveal losses concealed by final correctness totals, as gains on other inputs offset some discarded answers. On a fixed subset, replacing Claude Haiku with GPT-5.6 Sol under the same correction-capable prompt increased target retention from 10/43 to 36/43 under the primary annotator. The second annotator confirmed the increase. On 200 newly assigned facts, the same Haiku prompt omits the supplied value from most outputs for both valid and invalid inputs. Human later-answer labels associate retained claims with subsequent adoption after withdrawal. A prototype records generation-time dependencies to compare recovery policies over the same stored state. In offline replay of fixed queries, full cascade invalidates all recorded descendants of revoked sources, including useful notes. Screening those descendants with a content detector preserves more useful notes but can leave planted claims. Regeneration restores memory availability and raises the correct-only memory count while losing some previously correct content. The LLM writer's semantic choices shape post-revocation content and what recovery must remove. 

---
# Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA 

**Authors**: Prashanth Kumar Murali  

**Link**: [PDF](https://arxiv.org/pdf/2612.12552)  

**Abstract**: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within about 3 points of naive RAG where the source was present and closed-book where it was not. Verifying only answers that disagree with closed-book costs half as much as verifying everything, though still twice naive RAG. In the pre-registered test, all three primary hypotheses held after Holm correction, and two of them follow largely from the design. The pooled gain over naive RAG (0.635 vs. 0.538) reflects the experiment's mixture, in which two pools in three lack support, so we report it as a function of how often the source is present. In a post-hoc arm where the source abstract was edited to support another answer, answers followed the edit, and support verifiers accepted 70% (Sonnet) and 90% (gpt-4.1) of naive answers, about as often as with the unedited source, because they cannot tell that the passage itself is wrong. Answer movement can flag answers worth checking, but a separate support test must decide whether the passage backs the answer. 

---
# Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model 

**Authors**: Jie Jin, Ziyin Ma, Min Yin, Jinyu Chen, Haigang Song, Zhaoyi Zhang, Shude Yang, Yu Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12517)  

**Abstract**: A voice assistant must start replying within a second, but a hard question needs seconds of reasoning. A live news anchor faces the same constraint: the anchor keeps the programme flowing without dead air, while an executive producer (EP) in the earpiece works out the facts, figures and conclusions. We build this division of labour into one full-duplex audio-language model: in Sophon-Realtime v2, a single 27B model on one GPU judges when the user has finished, reasons privately from the user's audio as the EP, and speaks as the anchor, clause by clause, reading whatever reasoning has arrived. The central question is when a spoken utterance may commit to an answer, since once heard it can only be retracted. Our commitment policy lets the anchor talk freely but not state a verdict or a number until the EP supports it. On the same weights and 1,000 Big Bench Audio questions, with thinking while speaking already in place, this policy alone raises the accuracy of the spoken answer from 83.1% to 97.6% and cuts retractions from 11.6% to 2.2% (159 questions corrected, 14 lost), for 0.34 s of extra delay to the first sound. Pacing, which lets the anchor write its next clause only when the queued speech is about to run out, holds its output to the speed of speech and leaves the compute to the EP. Against answering directly, the full structure raises Big Bench Audio from 52.7% to 97.6% (+40 to +51 points in each question type), VoiceBench BBH from 68.0 to 88.5 and MMSU from 59.2 to 82.3, and speaks 4.4 s earlier than thinking first. The released 29B system scores 97.1% judged on the audio it actually speaks, above every OpenAI realtime model on the public leaderboard. We also describe how the roles are trained to cooperate, where the structure helps and where it does not, and engineering lessons. Weights, code and evaluation scripts are released (Apache-2.0). 

---
# Stockmark-OCR: Failure-Driven Render-as-Annotation Synthesis with Verifiable Preference and Policy Optimization for Complex Japanese Documents 

**Authors**: Shi Chen, Hayato Aida, Makoto Morinaga, Kosuke Arima  

**Link**: [PDF](https://arxiv.org/pdf/2612.12515)  

**Abstract**: We present Stockmark-OCR, a 0.8B-parameter end-to-end structured OCR model for complex Japanese documents. Mixed vertical and horizontal writing, non-local reading orders induced by multi-column layouts and two-page spreads, a very large mixed character set, and handwriting make Japanese documents a weak spot of existing document parsing models. We address this with two methods. The first is failure-driven render-as-annotation synthesis: a data engine describes pages as code and renders them, so that block classes, bounding boxes, reading order, and text are all taken directly from the rendering process. This natively covers vertical typesetting, tate-chu-yoko, warichu, furigana, two-page spreads, and synthetic handwriting; what to synthesize is decided by the model's failure patterns, and a difficulty grading supports curriculum learning on about 600K synthetic pages. The second is verifiable preference and policy optimization: using the text layer of born-digital PDFs as a verifiable reference, which removes the need for human transcription of real pages, we first perform Verifiable Preference Optimization with DPO on on-policy preference data, correcting the model's greedy decoding path with its own good samples, and then Verifiable Policy Optimization with DAPO, optimizing online a composite verifiable reward that explicitly encodes typical failures of Japanese documents such as missed text, text swallowed into figures, local repetition, and spread-order errors. Stockmark-OCR achieves an Overall score of 93.58 and a text edit distance of 0.0579 on OmniDocBench-JASyn, both the best among all compared models. It obtains the lowest CER (0.0628) on the real vertical-document benchmark VJRODa, and a 1-CER of 0.8849 on JaWildText handwriting OCR, the highest among end-to-end document parsing models with up to 3B parameters. 

---
# ReCAT: Recalibrating LLM Confidence on African-Language Tasks 

**Authors**: Bonaventure F. P. Dossou, Fréjus Laleye, Mame Diarra Toure  

**Link**: [PDF](https://arxiv.org/pdf/2612.12449)  

**Abstract**: Large language models (LLMs) often exhibit high confidence in incorrect answers, highlighting the need for reliable confidence estimation, particularly across diverse tasks and underrepresented languages. We introduce \textsc{ReCAT} (Recalibrating LLM Confidence on African-Language Tasks), a Bayesian framework that jointly models token-level confidence signals, self-evaluation, task identity, and answer length to estimate answer correctness and quantify epistemic uncertainty. Through an extensive evaluation across eight LLM checkpoints, 13 NLP tasks, and 65 language codes on AfroBench, \textsc{ReCAT} consistently outperforms individual confidence signals in correctness ranking, reduces Brier scores by 60.3\% to 92.2\% relative to self-evaluation, and preferentially attenuates confidence in incorrect answers. Leave-one-language-out experiments demonstrate strong cross-lingual calibration transfer, achieving a 78.4\% reduction in macro-average expected calibration error relative to self-evaluation without target-language calibration labels. This robustness extends to the joint exclusion of seven overlapping linguistic groups, with additional mean absolute changes of only 0.0021 to 0.0092 across four evaluation metrics. Furthermore, posterior epistemic uncertainty increases in 97.7\% of checkpoint-language pairs following language exclusion, demonstrating its sensitivity to missing calibration evidence. By jointly addressing confidence recalibration, cross-lingual transfer, and epistemic uncertainty, \textsc{ReCAT} provides a principled framework for improving and characterizing the reliability of LLM predictions across African-language tasks. 

---
# GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents 

**Authors**: Pengfeng Song, Yanan Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12439)  

**Abstract**: Constrained by memory, Internet of Things (IoT) edge hubs and smart home gateways typically host a single 2B-4B small language model (SLM) process for both interactive queries and background memory maintenance. This setting faces three bottlenecks: compact models drop details and conflate permanent rules with temporary exceptions during free-form rewriting; cold utterances waste scarce idle compute while unguarded misclassifications corrupt downstream answers; and lightweight inference engines cannot be interrupted mid-prefill, causing background tasks to block bursty foreground queries. We present GuardMem, a risk-aware gated long-term memory system for IoT edge agents. Online writes append immutable raw logs and a hot buffer without model calls, while a bi-temporal state table tracks permanent replacement, temporary exceptions, coexisting facts, and tentative plans via raw-log pointers and merges scoped snapshots at read time. During idle cycles, GuardMem filters cold streams using causal mention frequency and write-time conflict priors, and gates state commits via per-model calibrated first-token log-probability margins. At the execution layer, dual-slot isolation and exact integer-token chunked prefill enable kernel-free foreground yielding with zero recomputation. Across 1.5B-3.8B quantized backbones, GuardMem outperforms lossy baselines on LongMemEval-S, improves semantic conflict accuracy by 20.7-27.6 percentage points over deterministic replacement, recalls 73.8% of active conflicts at 25% budget with 4.3% cold pass-through, and reduces Jetson AGX Orin 30W foreground TTFT P95 to 637.1 ms (54.5%-82.7% lower than blocking baselines) within 1.33 GiB peak memory. 

---
# Does Bias Jump at the Modality Boundary in LLM-based ASR? 

**Authors**: Bo Su, Ziyao Chen, Ruiyang Xu, Shimeng Dai, Xinyu Qiu, Chuhong Xu, Zhe-chen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12426)  

**Abstract**: Speech recognition performs unevenly across speaker groups, but it is unclear how these disparities change when speech representations enter a language model. We study this transition in LLM-based ASR, where a trainable projector connects a frozen speech encoder to a frozen language model, by probing representations from the encoder through the projector into the language model. We control temporal resolution, probe capacity, and feature width, normalise disparity by recognition error, and include an untrained projector as a reference. Recognition improves through the encoder, but disparity shows no consistent increase across the projector. Projector outputs do not resemble readable text under nearest token lookup, and apparent group differences in insertion errors are driven by individual speakers. Matched probes and speaker-level analysis are therefore essential before attributing disparity to the modality boundary. 

---
# Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models 

**Authors**: Germans Savcisens, Branden Fitelson, Tina Eliassi-Rad  

**Link**: [PDF](https://arxiv.org/pdf/2612.12407)  

**Abstract**: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 135 million to 72 billion parameters, and templated arguments built from PopQA. First, relevance distinguishes sound from unsound arguments better than probability alone in 26 of 27 LLMs (significantly in 22 after FDR correction). The gap is largest among models with fewer than 2 billion total parameters, where average precision is 0.78 for relevance and 0.67 for probability. Among LLMs with more than 13 billion parameters, the gap averages 0.03. Second, in LLMs with fewer than 2 billion total parameters, probability captures about 23% of what relevance explains about whether an argument is sound. In LLMs with more than 13 billion parameters, that figure rises to 50%. LLMs with more parameters tend to show greater overlap between probability and relevance scores. After accounting for similarities within model families, we find no clear evidence that vocabulary size or the LLMs' width-to-depth ratio explains this additional overlap. 

---
# Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models 

**Authors**: Yujie Feng, Yueheng Sun, Wei Yu, Qiyao Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12404)  

**Abstract**: Multi-turn instruction following is essential for reliable LLM-based assistants. However, when user requirements persist, change, or cease to apply across dialogue turns and topics, an assistant must determine which historical constraints remain valid for the current response. Existing methods often rely on concatenated history, retrieved context, or turn-level relations, leaving the validity of historical requirements to implicit model inference. As a result, LLMs may overlook long-distance constraints, incorrectly follow obsolete instructions, or inherit constraints from unrelated topics. We therefore formulate multi-turn instruction following as a constraint lifecycle tracking problem and propose CLIF, a training-free framework that explicitly tracks each constraint's topic scope and lifecycle state, enabling response generation to be guided by the currently applicable constraints. CLIF consists of three key modules: (1) Turn-level Semantic Parsing, which extracts turn-level semantic signals and normalizes constraint mentions; (2) Topic-aware Constraint State Tracking, which maintains a constraint state graph and updates evolving constraints across topic branches; and (3) Contract-guided Response Refinement, which compiles the current constraint state into an Active Contract for response generation, verification, and targeted repair. Extensive experiments across multiple LLM backbones on the challenging EvolIF benchmark show that CLIF consistently improves instruction-following performance and outperforms existing methods, with notable gains in long-horizon stability and failure recovery. 

---
# LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models 

**Authors**: Yucheng Zhang, Yuhang Zhou, Bo Peng, Yifan Wu, Zhuokai Zhao, Serena Li, Bruno Ribeiro, Lizhu Zhang, Mingyi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12385)  

**Abstract**: Looped language models (LoopLMs) increase effective depth by repeatedly applying shared Transformer blocks, offering a parameter-efficient approach to reasoning. While knowledge distillation provides a promising way for further enhancing their reasoning capabilities, conventional distillation does not explicitly account for their recurrent computation. In particular, readouts at different recurrent depths can generate reasoning trajectories with different lengths and structures. A single teacher trajectory may therefore provide uneven supervision across loops, while training only the final readout leaves intermediate loops without direct reasoning supervision. We introduce LoopDistill, a student-aware distillation framework that leverages trajectories generated at selected recurrent depths to construct depth-specific supervision targets. Each selected loop is supervised with a target adapted to its own reasoning behavior, while final-loop-anchored gradient alignment mitigates interference among depth-specific learning objectives. We evaluate LoopDistill on four mathematical reasoning benchmarks (AIME24, AIME25, AIME26, and OlympiadBench) and one code generation benchmark (LiveCodeBench v5), using Ouro-2.6B-Base as the student and Qwen3-30B-A3B or gpt-oss-20B as the teacher. Across the five benchmarks, LoopDistill achieves the highest average score with both teachers, outperforming the strongest baseline by 12.7 and 3.5 percentage points with Qwen3-30B-A3B and gpt-oss-20B, respectively. 

---
# textGrain: Entropy-Calibrated Watermarking for Language Model Text 

**Authors**: Xiang Li, Garrett Wen, Xiaohong Chen, Qi Long, Jiayu Bai, Arzav Jain, Florent Joly, Mike Lam, Victor Snyder-Graf, Qingquan Song, Minglei Zhu, Weijie Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.12290)  

**Abstract**: Text watermarking enables the detection of model-generated text by embedding a statistical signal during generation. A central challenge is to achieve reliable detection while preserving generation quality and diversity. We introduce textGrain, an unbiased watermarking method that balances detection power and generation diversity through a continuously adjustable budget for entropy reduction. The method is entropy-calibrated by specifying the allowable entropy reduction at each token position as a fraction of the original next-token sampling entropy. We formulate watermarking as entropy-regularized optimal transport where the regularizer is the reduction in sampling entropy, which equals the mutual information between the sampled token and keyed pseudorandomness. This formulation directly connects the watermark signal used for detection to the reduction in sampling randomness. To reduce computational cost, we develop a construction based on vocabulary blocks and integrate it with speculative sampling. Our experiments demonstrate competitive trade-offs between detection power and generation diversity across a range of settings. 

---
# DGTune: Dynamic Hierarchical Gradient Aggregation for Multi-Dimensional Tutor Model Optimization 

**Authors**: Zhiwei Zhang, Jianrong Wang, Kequan Chen, Dengcheng Hu, Jianling Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.12287)  

**Abstract**: Large language models are increasingly adapted to serve as tutor models that provide guidance to students. Existing tutor model training methods often optimize a single pedagogical objective or provide optimization signals for only a limited subset of pedagogical dimensions, which may enhance the targeted capabilities at the expense of others. To address this problem, we propose DGTune, a tutor model training method that jointly optimizes tutoring ability across multiple pedagogical dimensions. Building on an existing pedagogical taxonomy, DGTune models tutor response quality along multiple interrelated pedagogical dimensions and constructs a separate optimization objective for each dimension. To capture the heterogeneous gradient relationships among these objectives, DGTune further incorporates Dynamic Hierarchical Conflict-Averse Aggregation (DHCA), which dynamically groups gradients according to their similarity and performs intra- and inter-group conflict-aware aggregation. Experiments across multiple datasets demonstrate that DGTune outperforms competing methods on most evaluated pedagogical dimensions. 

---
# From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target 

**Authors**: Ge Lei, Samuel J. Cooper  

**Link**: [PDF](https://arxiv.org/pdf/2612.12235)  

**Abstract**: Preference labels are the narrowest form of supervision: the judge writes nothing, only choosing between two student answers. Yet when a likelihood-based judge sharing the student's base model labels pairs, narrowing supervision does not weaken a quirk; it strips away its target while keeping its disposition. When an owl-hating judge picks between ordinary, owl-free answers, DPO students never mention owls, yet turn broadly hostile to people (56-78% misaligned vs. 26% for the judge), even on everyday help requests. Distilling the judge's next-token distribution on the same text instead yields owl-hating students: the target lives only in probabilities of unwritten words, which preference labels discard. The same hostility transfers from a fine-tuned judge's implicit reward, and stays hidden unless evaluated under the training system prompt. 

---
# DepMem: Reusable Dependency Memory for Syntax-Conditioned Lexical Reconstruction 

**Authors**: Ping Chen, Chengtao Lin, Wei Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.12212)  

**Abstract**: Explicit graph memory turns recurring dependency relationships into a reusable resource for lexical prediction. We introduce DepMem, a persistent directed graph over training-corpus lemma--part-of-speech types, and DepMem-MLM, which couples graph-neighborhood candidate intersections with direction-aware occurrence-level convolution. We evaluate reconstruction conditioned on complete-sentence parses obtained before masking. On Penn Treebank and WikiText-2, 9.76M- and 15.24M-parameter models attain full-vocabulary reconstruction pseudo-perplexities of 8.00 and 8.50 on graph-covered sampled targets. With coverage of 73.1% and 65.5%, candidate-restricted top-1 accuracy reaches 46.6% and 41.8%, and top-5 accuracy reaches 61.5% and 55.6%, despite median candidate sets exceeding 150 types. A matched topology control favors dependency edges in every seed, while degree-preserving rewiring reduces candidate coverage from 72.1% to 40.3% in a separate PTB control. These findings demonstrate a compact reconstruction component that pairs occurrence-specific contextual prediction with inspectable corpus support, motivating syntax-conditioned lexical assistance on bounded document collections. 

---
# Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph 

**Authors**: Ping Chen, Chengtao Lin, Wei Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.12206)  

**Abstract**: Finite-corpus language modeling offers an opportunity to make local generation constraints explicit rather than learn them entirely through model parameters. We integrate Token-Merged Graphs (TMGs), deterministic transition memories that merge all occurrences of a token and retain attested directed bigrams, into autoregressive language modeling. The integration combines graph-informed embedding initialization, training-time support masking, and a word-piece trie at evaluation and decoding. The WikiText-103 graph occupies 43.4MB and covers 95.8% of shared test transitions, versus 84.3% for WikiText-2; BookCorpus demonstrates sublinear growth at approximately 1.3B-token construction scale. On PTB, WikiText-2, and WikiText-103, 93--136M-parameter models achieve covered-position constrained perplexities of 14.45, 11.61, and 13.57 with low three-seed variation. Three-seed PTB controls favor graph initialization over random and window-1 word2vec in both constrained settings, with an 8.7--13.9% reduction under TMG-only scoring; the constraint also applies after unmasked training. Our coverage-aware evaluation separates position selection from support renormalization on a fixed checkpoint. The resulting interface provides compact, inspectable corpus-specific local control and an empirical protocol for evaluating support-constrained language models. 

---
# Label-Free Crosslingual Alignment for Visual Question Answering 

**Authors**: Michael Ginn, Woojeh Chung, Shamik Roy, Tanya Shourya, Rashmi Gangadharaiah  

**Link**: [PDF](https://arxiv.org/pdf/2612.12195)  

**Abstract**: Vision-language models show crosslingual disparities on visual question answering (VQA) tasks, even when the model is allowed to reason in a high-resource language like English. We find that these disparities are largely predicted by differences in hidden-state representations of image tokens when conditioned on a prompt in a particular language.
We propose Latent Image Alignment (LIA), a simple intervention that explicitly aligns image token hidden states across languages to facilitate crosslingual transfer, without requiring gold labels. Specifically, we align hidden states for eight low-resource languages to match those of three high-resource languages (English, Chinese, Russian). We find that LIA is highly effective, improving VQA accuracy by an average of 5.9 pp across four datasets and three model sizes, with improvements up to 28 pp for the lowest-resource language. Furthermore, we find that LIA generalizes to four held-out languages, improving accuracy by an average of 2.9 pp. 

---
# Discourse Boundaries Shape Context Retrieval in Language Models 

**Authors**: Matthew DosSantos DiSorbo, Kieran Murphy, Harang Ju  

**Link**: [PDF](https://arxiv.org/pdf/2612.12193)  

**Abstract**: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Boundary influence decays over a short range of token positions, with distinct decay profiles across attention heads. In natural-language tasks, chat-template boundaries also shift the relative influence of evidence on model predictions. This includes increased effective weighting of post-boundary evidence, even when models natively overweight older information, sometimes by an order of magnitude. Together, these results identify boundary-sensitive attention as a mechanism that shapes access to context and show how discourse formatting can alter the information used by language models. 

---
# LLM Capability Is Not a Scalar: Measuring the Shape of Reasoning-Model Behavior with Path Consistency and Sampling Fingerprints 

**Authors**: Akash Bonagiri, Clara Ogus, Saee Patil, Vincent Xayasak, Varsha Sivaprakash, Angelina Lai, Shlok Khare, Setareh Rafatirad, Houman Homayoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12138)  

**Abstract**: Reasoning models are compared almost entirely by a single accuracy number, typically Pass@1 on a benchmark. But this number is a lossy projection: it collapses how a model produces an answer down to whether its first attempt is correct, discarding information that bears directly on deployment. We show that this lost structure is real by holding accuracy fixed and asking what still varies: two models with nearly identical Pass@1 can differ sharply in how consistently they reason across repeated attempts, and in how their accuracy scales as attempts accumulate. We introduce two complementary instruments for measuring it. Reasoning Path Consistency (RPC) quantifies how similar a model's reasoning paths are across repeated attempts, along lexical, structural, and semantic axes, with preliminary human-alignment evidence for its semantic variant. Parametric Sampling Fingerprints (PSF) fit a three-parameter curve to a model's Pass@k trajectory, summarizing how its accuracy grows with additional samples. Across sixteen models and four reasoning benchmarks, models with matched Pass@1 diverge substantially under both instruments-semantic path consistency differs by up to 0.17, and Pass@4 by up to 10 percentage points capturing distinct dimensions of behavior. We release the code and a dataset of 14,536 reasoning attempts. Capability, we argue, is not a scalar: it has a shape, and measuring that shape reveals differences that accuracy alone conceals. 

---
# Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations 

**Authors**: Cekura Team, Dileep Chagam, Luis Ojeda Aguiar, Shashij Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.12131)  

**Abstract**: Voice-agent benchmarks now repeat trials and check tool calls, but few combine repeated live calls, exact checks of the values an agent writes, and perturbations placed consistently across systems. On a production phone line a model that completes a call four times in five is not usable, and the values it writes through its tools matter as much as what it says. Cekura Bench covers 82 scenarios in two workflows, clinic scheduling and a compliance-heavy Medicare intake line. Each is a live multi-turn audio call against an agent whose tools are mock backends, so the arguments it passes are graded exactly. Interruptions, silences and noise are attached to lines of the caller's conditional script rather than to times, so a given event is scheduled at the same point in the dialogue for every system. An audit of recordings and transcripts found the scripted interruption, silence or cough executed in 460 of 468 calls. A scenario counts only when all three of its independent calls pass an outcome judge, a deterministic tool-call check and an infrastructure check (pass^3). We evaluate 11 realtime speech configurations and a cascaded reference in one shared open-source agent, over 2,952 calls. Three configurations passing 80 to 92% of scheduling scenarios on every attempt pass 4 to 9% of Medicare scenarios, and on Medicare 86% of the realtime configurations' failed calls are calls the outcome judge accepted and the tool check rejected. With a three-second pause inside a spoken phone number, 16 of 36 calls send a different number to the lookup tool, while most other scripted events co-occur with few failures. Against a cascaded reference, three realtime configurations are within statistical noise, one of them (a system we reran) numerically ahead, and the other eight score significantly lower (seven after a Holm correction). Test cases, agent code and recordings of every call are public. 

---
# How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model 

**Authors**: Seda Bayat Toksöz, Gültekin Işık  

**Link**: [PDF](https://arxiv.org/pdf/2612.12130)  

**Abstract**: MedGemma 2 is a medically post-trained version of Gemma 4 with an unchanged architecture. Its developer reports an 8.3-point MedQA gain over Gemma 4, and its model card names MedQA, MedMCQA and PubMedQA among its training data. We audited MedGemma 2 against its own base model, which shares its architecture, tokenizer and chat template, with hypotheses specified before the main experiments. We tested the 4B models on six multiple-choice benchmarks, three named in the card's training-data list and three not, with thinking on and off, under the card's sampling settings and greedy decoding. We assessed contamination with answer-preserving perturbations, likelihood and option-completion probes, and a positive control in which we contaminated Gemma 4 with half of the MedQA test set. The MedQA gain replicated (84.0% vs 75.6%, +8.3 points, 95% CI 6.0 to 10.7). It was not larger on datasets named as training data and was largest on MedXpertQA (+15.8). When the correct option was replaced by "None of the other answers", MedGemma 2's advantage grew to +19.7. Probes showed no item-level memorization. The positive control showed that the probes detect exposure to question text but miss memorized answers, which the "None of the other answers" perturbation detects. The gain depended on the protocol: greedy decoding collapsed MedGemma 2's thinking mode (14.0% vs 83.5%), and with a 4,096-token budget its MedXpertQA advantage reversed. At 26B, MedGemma 2 did not outperform Gemma 4 on MedQA, MMLU medical or MedXpertQA. Medical post-trained models should be compared with their own base models under fully reported protocols, using probes and answer-level perturbations together. 

---
# BRIDGE: A Bias Register-Integrated Dataset for Generalized Evaluation of LLM Bias Detection 

**Authors**: Akash Bonagiri, Saee Patil, Vincent Xayasak, Clara Ogus, Varsha Sivaprakash, Angelina Lai, Shlok Khare, Setareh Rafatirad, Houman Homayoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12091)  

**Abstract**: Large Language Models (LLMs) are increasingly being used to identify discriminatory or harmful language in institutional settings, where text is often formal, legalistic, and policy-oriented. However, existing bias evaluation frameworks for LLMs largely rely on informal, synthetic, crowd-sourced or social-media-style text, creating a structural mismatch between benchmark registers and deployment registers. Across formal and informal registers, we observe a systematic failure mode, which we call the Register Polarity Flip (RPF): eight evaluated LLMs under-detect harmful bias in formal text while over-flagging neutral informal text as harmful, with consistent directionality across models. To study this failure mode, we introduce BRIDGE (Bias Register-Integrated Dataset for Generalized Evaluation), a 19,420-sentence benchmark spanning US institutional text and informal social media text under a unified three-way taxonomy of harmful, harmless, and antibias content assembled from seven open-source corpora spanning 150 years of discourse. We also introduce GRDC, a five-metric diagnostic suite for group-conditional bias evaluation, capturing recall divergence, directional consistency, polarity flips, confusion drift, and capability-conditional drift. The RPF pattern replicates when we measure on an independent external dataset (BABE + Measuring Hate Speech). Because source, era, topic, and genre are correlated in the BRIDGE benchmark, we conduct a bidirectional matched-pair control (Paired Register Effect: PRE) varying the register, which shows that the same register polarity direction persists. These findings show that current bias benchmarks can misrepresent model reliability for formal-text bias detection and motivate register-aware evaluation protocols that report stratified performance across deployment-relevant registers before LLMs are used in institutional auditing workflows. 

---
# How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination 

**Authors**: Beatriz Almeida Felicio  

**Link**: [PDF](https://arxiv.org/pdf/2612.11997)  

**Abstract**: Compressed reasoning models are usually validated by one accuracy value at one generation budget, which hides how long chain-of-thought breaks. We study 84 compressed variant-task combinations of six reasoning models from three families, on math, science, general reasoning and code. Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations (Holm-corrected), in two forms. Pruning and uncalibrated 3-bit quantization mostly produce token-periodic loops, of which doubling the budget resolves 1%; GPTQ at 3 bits mostly produces long traces without a loop, many of which end within a doubled budget. Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping. Real this http URL kernels reproduce it, including total non-termination in a 1-bit format. Practical guidance follows: calibrated 4-bit quantization of a larger model is close to a smaller dense model at equal weight memory while 3-bit is not, calibration length matters for 3-bit GPTQ, and a causal loop detector approaches the accuracy of forcing an answer with 29-64% fewer tokens for loop-dominated compressors. Compression does not make repetition more self-reinforcing; compressed models start loops from states that the dense model leaves. 

---
# FlashMEM: Bridging Agent Memory and Efficient LLM Inference 

**Authors**: Huanming Shen, Mengyao Xu, Jiahao Wang, Yifan Zhang, Hongtao Chen, Chen Lin, Peilin LI, Ziwei Yuan, Yongwei Wu, Mingxing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11982)  

**Abstract**: LLM agents increasingly face long-horizon tasks requiring sustained reasoning over extended interaction histories. What agents need to remember depends on what they will be asked, yet memory must be constructed well in advance. To accommodate diverse future queries, existing systems tend to preserve increasingly rich memories, driving up both construction and inference costs. However, preserving access to historical information does not require retaining all of it in constructed memory. Building on this insight, we introduce FlashMem, a framework that co-designs agent memory and LLM serving. Its memory organization provides readily usable context while guiding on-demand access to original evidence. At the serving level, we observe that memory workloads repeatedly process the same text segments under varying prompt compositions, exposing substantial opportunities for computation reuse beyond shared prefixes. The serving engine exploits this property through efficient KV reuse, accelerating both the proposed and existing memory pipelines. Across LoCoMo, LME-S, and HaluMem, FlashMem achieves performance improvements of 10.9%, 33.1%, and 62.3%, respectively, while reducing inference costs by 93.4%, 91.1%, and 83.2%. Compared with state-of-the-art PIC methods, FlashMem reduces time to first token (TTFT) by 30.2%, while requiring 84.6% less persistent KV storage than RAG with PIC. Our full code and results will be released at this https URL. 

---
# Beyond Reduction: Formalizing Undecidability Via Effective Inseparability 

**Authors**: Arthur Azevedo de Amorim, Jeremy Stratton-Smith  

**Link**: [PDF](https://arxiv.org/pdf/2612.11972)  

**Abstract**: Proving the undecidability of a problem is often most easily accomplished by the method of reduction: provide a computable translation from a known undecidable problem into the one of interest. Some problems resist proof by this traditional technique and allow much cleaner proof by the technique of effective inseparability. We contribute a formalization of this theory to two sibling Rocq computability libraries, including two results due to Myhill and Smullyan from the 1950's and 60's showing that each of any pair of effectively inseparable sets are $\Sigma_0^1$-complete.
As a case study, we apply our development to a recent undecidability result from the theory of Kleene algebra: adding commutativity equations on variables causes term equality to become undecidable. This application demonstrates the utility of this new interface and provides a template for similar proofs in other domains. 

---
# Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning 

**Authors**: Raj Firke, Dipesh Walte  

**Link**: [PDF](https://arxiv.org/pdf/2612.11852)  

**Abstract**: Chain-of-thought (CoT) prompting treats each reasoning step as causally building on the last, yet the statistical structure of step-level errors remains uncharacterized. We adopt an AR(1) autoregressive framework to quantify step-level error dependence and show that errors in CoT are self-exciting: an error at step t increases the probability of error at step t+1 by 1.4-3.0x across individual models (within-chain permutation test controlling for problem difficulty, p < 2x10^-4), with the AR(1) model outperforming both independent baselines and Hawkes process formulations. This replicates across five architectures (3B-46B), three reasoning benchmarks (mathematical and logical), two decoding strategies, and is independently confirmed on PRM800K human-annotated data (R = 3.2x, p < 10^-249; no LLM judge). A controlled error-injection experiment (499 paired chains, six architectures including frontier APIs) shows that a single corrupted arithmetic step increases downstream error rates by 1.4-2.5x (all p < 0.01). Yet 75-95% of injected chains still produce the correct final answer: a human audit of 168 chains finds that this survival predominantly reflects genuine self-correction (86%), with unfaithful bridging varying from 5% to 53% across architectures (11-13% on frontier models under our controlled corruption protocol). A contamination-resistance check on AIME 2026 problems shows lower survival (80-92%) than on potentially memorized benchmarks (MATH: about 94%), indicating memorization contributes to but does not fully explain the phenomenon. These findings suggest the self-excitation ratio R as a computable step-level diagnostic for reasoning quality, revealing when correct answers mask unfaithful computation. 

---
# Coding2Anything 

**Authors**: Ke Wang, Jingtong Tan, Chengyu Shen, Zhen Hao Wong, Runming He, Haoyuan Liang, Xi Chen, Dave Christian Thio, Yunpu Xu, Guowen Li, Qiuyan Sun, Zhen Huang, Yizhi Gao, Yukang Huo, Fanyu Lin, Xinyu Liu, Bohan Zeng, Zhou Liu, Hongcheng Gao, Shipeng Luo, Guanting Dong, Gangtao Xin, Chong Chen, Zhenyu Liu, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11844)  

**Abstract**: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm might support interactive worlds that evolve during use and physical workflows that adapt to new observations. 

---
# Coreference Signals in Pretrained Language Model Attention 

**Authors**: Michal Podstawski  

**Link**: [PDF](https://arxiv.org/pdf/2612.11810)  

**Abstract**: Coreference can be read from frozen language models through pooled span representations or through attention between mentions. We ask whether attention adds to span representations, in models with up to 7B parameters. We train mention-ranking probes on hidden states, on the pairwise attention features proposed in prior work (FREGE), and on both. Combining the two gives the best OntoNotes scores with gold mentions in all 18 models (15 decoders from 7 families and 3 encoders); decoder gains over hidden states range from +1.5 to +2.5 CoNLL F1, with positive paired bootstrap intervals throughout. The gain is pair-specific: shuffling attention features across mention pairs removes most of it, and enlarging the hidden-state probe does not close the gap. Attention-only probes are the most accurate on WinoBias in most models (16/18) and, without target-domain calibration, on GAP (18/18); after threshold calibration on GAP they still outperform hidden-state probes (18/18 models), though combined probes only in 8/18. In three models, ablating the 16 heads ranked highest by the attention probe lowers a retrained hidden-state probe by 1.5 to 6.4 F1; the effect exceeds that of random heads from the same layers in two of them. 

---
# Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models 

**Authors**: Song Jin, Jinmin Li, Chenglei Shen, Sai Wang, Haozhe Chi, Guangting Wang, Fengyun Rao, Yong Liu, Rui Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11792)  

**Abstract**: Visually grounded reasoning writes the coordinates of the image regions it refers to into the reasoning chain, with the expectation that reasoning tied to explicit regions is more accurate. Existing evidence for this expectation is confounded: most methods fine-tune instruct models, build their traces by distilling from a stronger teacher or synthesizing from annotations, and evaluate on a few categories without a text-only baseline trained on the same samples. We revisit visually grounded reasoning with a controlled testbed built on a multimodal reasoning model, which already reasons at length. On the same training questions, we construct traces from the model itself, from a stronger teacher, and from scene graphs. We pair each grounded trace with a text-only copy that has its boxes removed, train all variants with the same recipe, and evaluate them on 17 benchmarks spanning eight capability groups. The trained models generate accurate boxes, yet for all three trace sources, grounding changes the average score by at most 0.2 points. The only clear gain is on counting with synthesized traces. The trace source, in contrast, moves the average score by up to 2.5 points. Our analysis indicates that the model learns accurate grounding, but mostly the format of grounded reasoning. The boxes point to regions the model already attends to, the reasoning that follows depends on the coordinates far less than on the words, and the boxes add coordinates to the reasoning rather than reasoning steps. These findings suggest that grounding helps only when the subsequent reasoning is conditioned on it. We release our code and the constructed training data to support fair comparison in future work. 

---
# Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization 

**Authors**: Thinh Hung Truong, Yulia Otmakhova  

**Link**: [PDF](https://arxiv.org/pdf/2612.11786)  

**Abstract**: Reflective prompt optimizers combine three potential sources of improvement: generating many feedback-guided prompt candidates, carrying feedback information across rounds, and allowing later candidates to inherit earlier edits. To separate these effects, we first compare a lineage-enabled optimizer with a budget-matched root-reset policy that generates every revision from the initial prompt. Across the benchmark settings we study, independent revisions often match lineage-enabled search, showing that inheritance is not automatically responsible for the gains of reflective prompt optimization. Independent revisions are typically sufficient when feedback is specific to individual examples or can be incorporated in a single step, whereas lineage helps when solving one stage reveals reusable feedback about the next. Across both a controlled synthetic task and real-world benchmarks, we find that this benefit comes from preserving feedback across rounds: restarting from the original prompt with all feedback revealed so far matches or outperforms continuing from the latest revision. These findings motivate an adaptive optimizer that allocates compute between parallel root revisions and sequential descendants based on early feedback. We provide a preliminary study toward that goal using a lightweight two-round probe that shows a promising signal on our task suite. 

---
# fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija 

**Authors**: Anas Belfadil, Ismail Berrada  

**Link**: [PDF](https://arxiv.org/pdf/2612.11785)  

**Abstract**: Speech-language models now rival human transcription accuracy on standardized, high-resource languages, yet they remain brittle on the unstandardized, code-switched vernaculars spoken by billions of people daily. Moroccan Darija -- spoken by more than 35 million people who routinely interleave Arabic, French, and English without a codified orthography -- epitomizes this divide. Progress is impeded by two coupled bottlenecks: general-purpose multilingual tokenizers severely fragment dialectal morphology, inflating decoding latency, while surface edit-distance metrics such as Word Error Rate (WER) conflate benign spelling and script variation with acoustic recognition failure. Here we address modeling and evaluation jointly by pairing a dialect-adapted, open-weight speech recognition family (fihrIA-ASR; 0.6B and 1.7B parameters) with a human-validated, span-level Semantic Error Rate (SER) framework. Trained on 1.51 million decontaminated clips (~10,000 hours) under a consistent bilingual script convention, our 89,000-token Darija tokenizer cuts subword fertility by 42% (2.29 to 1.32 tokens per word) and accelerates server inference by 1.65x at unchanged accuracy. Across 2,006 native-speaker annotations, large language model (LLM) SER correlates strongly with human judgment (Spearman rho = 0.71), reduces calibration error nearly seven-fold relative to WER (4.8 versus 33.2 percentage points), and outperforms 11 competing metrics. On held-out and external benchmarks, fihrIA-ASR 1.7B outperforms larger open-weight systems such as mistralai/Voxtral-Mini-4B-Realtime-Arabic (6.09% mean SER; 6.24% and 8.71% CER on DarijaCS Prism and Probe) while running 7x faster, and our 4-bit 0.6B counterpart transcribes speech at 6x real time on a laptop CPU -- providing a transferable blueprint for equitable, low-latency speech technology across unstandardized languages. 

---
# Interpretable Specifications for Sequential Refinement of LLM Output 

**Authors**: Samuel Chege Maina, Felermino D. M. A. Ali, Elizabeth A. Ankrah  

**Link**: [PDF](https://arxiv.org/pdf/2612.11784)  

**Abstract**: Cross-lingual deployment of large language models requires adapting task instructions across languages, potentially inducing instruction interpretation drift: the loss of constraints, required elements, and prohibitions despite high surface-level semantic similarity. Detecting drift is insufficient; effective deployment requires mechanisms to repair it. We introduce Specification-Guided Output Refinement (SGOR), which improves cross-lingual instruction compliance by operating directly on generated outputs. SGOR encodes instructions as structured specifications covering task type, constraints, required elements, prohibitions, output structure, and pragmatic requirements, including implicit organizational, audience, and cultural expectations. Given a target-language output, SGOR extracts the specification, assesses compliance, identifies gaps, and iteratively refines the output using Sequential Monte Carlo sampling over causally ordered stages. Rao-Blackwellisation, adaptive tempering, compliance-gap-informed proposals, and systematic resampling improve inference efficiency under limited particle budgets.
We evaluate SGOR against three controlled ablation baselines across five languages and three generator models. In matched-item comparisons using identical initial outputs, SGOR achieves the highest mean gain in instruction-following fidelity and the lowest variance. However, a simpler iterative baseline (DCI) remains competitive at approximately one-third of the cost. SGOR's advantage is concentrated in challenging cases involving low-quality initial outputs, multi-hop reasoning, and culturally grounded tasks. Moreover, achievable gains depend more on initial output quality than on the refinement strategy. These findings motivate quality-gated routing, reserving computationally expensive refinement for cases where it offers the greatest benefit. 

---
# Agents in the Archive: Does an Agentic Loop Improve LLM Transcription and Extraction of Historical Print? 

**Authors**: Paul Götz  

**Link**: [PDF](https://arxiv.org/pdf/2612.11774)  

**Abstract**: When digitizing historical sources with Large Language Models, researchers usually let the model process a page in one request. But does performance improve if the model checks its output against the page? I introduce Mabillon, an open-source agent that zooms in on uncertain areas of each page and checks its output before going on to the next. On 120 printed pages from six sources including gazettes and city directories, it is compared with one call of the same model for six models, with the image and schema unchanged and the prompt differing only in the loop instructions. Two of the 12 comparisons are significant after correction for multiple comparisons, both driven by sources where one call clearly failed, producing a near-empty transcription or leaving out entries from its extraction. Claude Haiku 5.5 lowers its character error rate in transcription from 0.137 to 0.077, and GPT-6.1 Sol raises F1 over extracted entries from .903 to .948. In the other comparisons, the agent costs 1.97 to 9.35 times as much with no significant gain. Model choice matters more than workflow. With one call, character error rates range from 0.035 to 0.184 across models, compared to 0.216 with the Tesseract OCR engine. For historians, the agent is worth testing where a pilot shows such errors. Elsewhere, a good model and a random, hand-checked sample are more important for valid estimates. 

---
# IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents 

**Authors**: Yuncan Zhang, Yilang Tan, Wenshuang Shen, Zongze Yan, Fujun He, Wenqing Chen, Huaxiang Cai, Nianji Zhan, Zibin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11747)  

**Abstract**: Selectively replacing individual language-model invocations with smaller models can reduce inference cost in LLM agents. Yet an agent call is not an independent request: its output can alter subsequent actions, state transitions, observations, and computation. Local model quality and invocation cost therefore provide only a partial view of a substitution, whose effects may propagate through the rest of the workflow. We present IMPACT, a workload-agnostic intervention methodology for measuring conditional workflow responses to single-span model substitution. Starting from a common restored pre-invocation state, IMPACT uses a four-condition protocol to separate replay fidelity, continuation variation, baseline-model resampling, and candidate substitution. It estimates substitution effects from repeated matched baseline continuations, treating the recorded trajectory as one realization of the baseline workflow. IMPACT characterizes each intervention through local behavior, downstream propagation, final task quality and collateral state outcomes, and resource use, and relates these responses to conditions available before the target invocation. We instantiate IMPACT across six cohorts spanning AppWorld, LoCoMo, and SWE-bench, four agent implementations, and 88,080 live continuations. Across these populations, baseline executions vary, local agreement and final quality often diverge, and resource savings do not consistently align with task outcomes. The resulting conditional response atlas summarizes how substitution effects vary with execution context and population and provides evidence for offloading decisions under explicit quality, risk, and resource objectives. The code is available at: this https URL 

---
# Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization 

**Authors**: Ismail Hossain Polas  

**Link**: [PDF](https://arxiv.org/pdf/2612.11745)  

**Abstract**: Decision models answer a typed question in one forward pass and return a probability for every option. I tested one hosted decision model, Jev, ten open decision models and one general-purpose language model on five Bengali tasks, zero-shot. Jev scored highest on all five tasks among the models run on the full test sets; on Belebele it reached 0.918 (95% CI 0.897 to 0.936). Rule-based romanization lowered every system's accuracy on every task it was applied to, by 13.5 to 35.9 points on average. To see how far tool-made romanization moves a system's answers compared with real typing, I used the Latin-script spelling that native speakers wrote for 1,500 Bengali Wikipedia sentences (the Dakshina dataset). These sentences have no labels, so I measured consistency with each system's own Bengali-script answer, not accuracy. All 12 systems kept that answer more often under the native-speaker romanization than under the rule-based one, by +3.3 to +12.9 points, and every interval excludes zero. Jev kept it 0.733 of the time against 0.672. A romanizer tuned on typed Banglish differed from the rule-based one by -1.8 to +4.5 points. The ordering of systems was almost the same under both spellings (Kendall tau = 0.89). On average over three tasks, all 11 systems with full test sets had confidence above accuracy, though not on every task (3 of 32 model-task cells were the other way). One temperature fitted on a separate development set lowered calibration error in all 26 model-task cells where it was tried, for 9 systems, and it helped less on rule-based romanized text. Code, tables and per-sentence predictions are at this https URL. 

---
# Where Decisions End and Generation Begins: Discriminative Decision Primitives for Medical Agents 

**Authors**: Hao Wei, Wenjin Qi, Mengxian He, Minqing Zhang, Linyuan Li, Wu Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11744)  

**Abstract**: Agents built on large language models (LLMs) handle almost every intermediate step by generating text, even when the step only requires a choice among a few options, such as which tool to call, whether the evidence suffices, or whether a drafted action is safe. Each such step pays for the generation and then parses the text back into a choice. We argue that steps of this kind are low-entropy decisions that one model can serve by scoring a list of options supplied at call time and returning a probability for each. We test this in medicine, where we identify nine recurring steps and introduce MedDecisionBench, 18 tracks (9,310 items) covering all nine, and compare Jev, a general discriminative decision model, with gpt-5.6-sol, a frontier generative LLM, over 18,620 decision calls. Jev is statistically equivalent to the LLM on four tracks (three evidence-relation tracks and one relevance track) and significantly ahead on a fifth. Across the 18 tracks it reaches a mean accuracy of 0.758 against 0.790, at a list-price cost 228 times lower and with latency more than ten times lower on every track. Two controls narrow where the advantage comes from: a 7B-parameter generative model reaches 0.641, and discriminative encoders reach 0.344 without training on the benchmark and 0.396 when trained on its other tracks. A confidence rule that passes low-confidence Jev decisions to the LLM makes no LLM calls on six tracks, where Jev alone matches or exceeds the LLM, and must pass a majority of decisions on six others (tool routing, the two abstention tracks, MedQA-USMLE, CARE-Bench, and DDXPlus-NextEvidence) before it recovers the LLM's accuracy. In a closed loop of 152 cases the rule cost 59% of the LLM-only API cost and 72% of its waiting time, with end-task success changing by -2.0 points (90% interval -6.9 to +3.0). The results support a division of labor: decision model first, LLM when necessary. 

---
# Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation 

**Authors**: Abhinav Madahar, Emanuele La Malfa  

**Link**: [PDF](https://arxiv.org/pdf/2612.11743)  

**Abstract**: An agent's natural-language interface does not establish that natural language is the working medium of computation within its neural-network layers. Building on our lesion-theoretic and multilingual concept papers, we consider what adult aphasia patients demonstrated: specific mature cognitive capacities can survive severe linguistic impairment, particularly of grammar. Paediatric cases are outside our scope, leaving open whether language was necessary for acquiring those capacities. The adult cases do not establish a neural model's internal mechanism. We take no position on whether other research establishes that particular agents do not reason in language. Our argument is scoped to these adult cases and their implications: evaluation methodologies need not assume that reasoning within the model's layers takes place in natural language. 

---
# Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings 

**Authors**: Istiaque Ahmed, Most. Afia Anjum Borsha, Ranat Das Prangon, Abu-fuad Ahmad, Kentaroh Toyoda, Thi Hong Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.11742)  

**Abstract**: Large Language Models (LLMs) deployed in real-world applications face prompts crafted to bypass their safety controls. Generative guardrails, such as LLM-based moderators and cloud moderation APIs, detect adversarial content but add hundreds of milliseconds per request and, in the cloud case, route user text to third parties. A compact sentence-embedding classifier avoids these costs, but where it succeeds and fails, and how many false alarms it raises, have not been measured. In this paper, we propose Reflex-Guard, a guardrail that combines jailbreak-aware preprocessing, a 33M-parameter BAAI General Embedding (BGE) encoder, and a lightweight binary classifier. The key idea is that harmful intent remains semantically detectable even when adversarial transformations change surface-level tokens, provided obfuscation such as Base64-encoded payloads is normalized before embedding. We train Reflex-Guard on 26,000 prompts drawn from five sources and evaluate it on 4,568 held-out prompts plus 220 adversarial samples, with all harmful test sources excluded from training. HistGradientBoosting reaches 95.9% recall at a 6.2% false-positive rate with 69.8 ms mean end-to-end latency. The source code and implementation details are publicly available at this https URL. 

---
# Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue 

**Authors**: Laurentiu-Georgian Vasilescu, Ritvik Gupta, Pavlos Andreadis  

**Link**: [PDF](https://arxiv.org/pdf/2612.13673)  

**Abstract**: AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by the same judge, cuts it by 4.3%, and adds nothing beyond explicitly stated agreements and refusals, where ours still does. The behaviors our rubric scores predict success early in the interaction and failure late, an effect that whole-conversation scoring averages away. Human raters applying the same rubric agree with a lower-cost judge as closely as they agree with each other, and their scores predict the decisions comparably. With only the rubric swapped, the instrument transfers to persuasion for charitable donation, where the outcome is a human's decision to donate, cutting prediction error by 27.0% in the final quartile while the generic rubric under that same judge does no better than the base rate. The instrument gives developers behavior-level feedback and researchers a measure of how an agent's behavior relates to the decisions people make. 

---
# Are Correct Causal Answers Decodable Even When Model Behavior Is Weak? 

**Authors**: Mina Mikhael  

**Link**: [PDF](https://arxiv.org/pdf/2612.13667)  

**Abstract**: Does a language model contain a representation of the correct answer to a causal question even when it does not give that answer? Studies have shown that the hidden states of a model encode information that the model does not necessarily output. We test this gap on the Corr2Cause benchmark for two instruction-tuned models, by comparing what linear probes can recover from the hidden states against the models' own answers. From each model's final layer, we extract one hidden state after the premise, the hypothesis, and at the last token of the prompt. A linear probe is trained on 4,000 balanced training examples to predict the label. On the test set, hypothesis-end balanced accuracy is 91.2% for Llama-3.1-8B-Instruct and 88.3% for Qwen2.5-7B-Instruct. Both results exceed the performance of the models' behavioral answers. Llama itself predicts No for every test item (50.0% balanced accuracy), providing a dissociation between the behavior and the representation. This is also seen with Qwen, as its answers are near chance (53%, 95% interval 50.6-55.4%). These findings show that the answer is available to a linear decoder in both models, even when it is not reflected in their answers. 

---
# A standardized schema for automated meta-analysis of white-matter tracts literature 

**Authors**: Stephen Kiilu, Kimberly L. Ray, Austin J. Leigh, Franco Pestilli  

**Link**: [PDF](https://arxiv.org/pdf/2612.13658)  

**Abstract**: Coordinated communication between cortical regions relies on white matter (WM) structural connectivity, which makes up half of human brain volume and is vital for understanding development, aging, and disease. Advances in diffusion MRI (dMRI) and tractography allow in vivo mapping of major WM tracts across individuals. However, rapid literature growth and a lack of standardized reporting hinder automated information extraction. To address this, we developed a schema-based, LLM-driven WM extraction framework featuring a harmonized tract vocabulary derived from atlases, pipelines (e.g., TractSeg), and biomedical ontologies (Uberon, SNOMED CT). Evaluated on a manually annotated dataset of PubMed articles on dementia, our framework significantly improved tract extraction F1 scores by up to 18% across four of five LLMs (all q < 0.001). This demonstrates that vocabulary-guided LLM extraction can scale WM research synthesis, advancing large-scale meta-analysis. 

---
# Reference-Free Skill-Based Self-Evolution for Professional Work 

**Authors**: Ziru Chen, Ramya Sree Boppana, Linfeng Song, Mehran Khodabandeh, Nanyun Peng, Huan Sun, Florian Luisier, Honglong Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.13587)  

**Abstract**: Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows that critique quality determines the usefulness of candidate skill updates, and validation determines whether the updates are retained correctly. In short, our results establish the feasibility of reference-free skill evolution while identifying LLM self-verification as a key bottleneck for scalable agent self-evolution. 

---
# Training Language Models to Orchestrate Their Own Exploration 

**Authors**: Ian Wu, Yuxiao Qu, Amrith Setlur, Shilun Li, Xuandi Ren, Satyaki Chakraborty, Venkatesan Guruswami, Aviral Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.13552)  

**Abstract**: LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-agent orchestration with existing LLMs yields only minor improvements over simple CoTs. To address this, we introduce LOrE (Learning to Orchestrate Exploration), a two-stage procedure for training an orchestrator LLM to coordinate multi-agent exploration. We first midtrain the model on synthetic rollouts designed to instill effective orchestration behaviors. We then optimize the orchestrator via multi-turn RL, combining downstream task rewards with an exploration bonus. Our 9B and 27B orchestrators trained with LOrE sustain broader exploration and continue improving performance as test-time compute scales beyond 1M tokens on research-level benchmarks in computer science, mathematics, and the natural sciences. 

---
# Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models 

**Authors**: Ziqi Wang, Boyan Han, Yiwei Wang, Junsong Yuan, Yujun Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.13543)  

**Abstract**: This paper investigates the uneven utilization of speech and nonspeech (sound and music) audio in large audio-language models (LALMs). Existing studies primarily evaluate audio understanding through task accuracy or examine audio-text reliance at an aggregate level, leaving audio-type-specific utilization mechanisms largely unexplored. However, high accuracy on nonspeech tasks may reflect reliance on textual priors rather than audio evidence, potentially overstating audio utilization. In this work, we investigate the speech-nonspeech utilization gap by tracing audio information from encoding to final predictions through representation probing and causal information-flow analysis in LALMs. We find that nonspeech information remains decodable after audio encoding but encounters distinct bottlenecks during language-model processing: insufficient audio-to-text integration for music and ineffective answer readout for sound. Based on these findings, we propose bottleneck-targeted adaptation (BTA), which jointly adapts early and late language-model layers using LoRA and diagnosis-guided training objectives to address the corresponding bottlenecks. Experiments across three LALMs show that BTA improves average in-distribution nonspeech accuracy and audio contribution on MMAU-Pro and MMAR by 7.0 and 3.9 percentage points, while also achieving out-of-distribution accuracy gains on AIR-Bench and largely preserving speech performance with only 43-55% of the trainable parameters required by conventional LoRA. The code is available at: this https URL. 

---
# OfficeRL: Training Office-Editing Agents via Verified Task Synthesis 

**Authors**: Mingxuan Li, Jingbo Zhou, Le Zhang, Dejing Dou, Hua Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13448)  

**Abstract**: Large language model (LLM) agents show promise for improving productivity in knowledge work, where editing documents, spreadsheets, and presentations is a routine activity. Prior work has focused largely on application-specific tasks such as generating slides and performing spreadsheet calculations. How to systematically train agents through reinforcement learning (RL) to make precise, user-specified edit actions across applications remains underexplored. A central challenge is to translate the intended effects of diverse Office operations into conditions that can be verified reliably in the saved file. We present OfficeRL, to our knowledge the first open RL environment for training Office-editing agents with verifiable rewards across Word, Excel, and PowerPoint. We unify editing tasks across the three applications by encoding the expected effects of Office operations as 675 executable rules over Office Open XML (OOXML) files. Then we use a synthesis pipeline that combines rules to create multi-goal editing tasks for documents retrieved from Common Crawl or generated by LLMs. A deterministic scorer applies the relevant rules and whole-file integrity checks to each submitted document. We train Qwen3.5-9B on these tasks in OfficeRL using group-relative RL (DPPO-TV). The resulting model, OfficeRL-9B, outperforms its base model on four external professional benchmarks (SpreadsheetBench Verified, PPT-Eval, WordEval, and OmegaUse-OfficeVal) and surpasses the larger Qwen3.5-35B-A3B on each benchmark's primary metric. Relative to Qwen3.5-9B, it improves the success rate on PPT-Eval by 20.0 percentage points and the pass rate on SpreadsheetBench Verified by 18.8 points. We openly release all assets at this https URL. 

---
# Ambient Scribing as a Contrast Agent for Clinical Documentation 

**Authors**: Naren Akash, Ratna Kumar Natta, Shriti Raj, Mohit Jain, Gaurav Mojasia, Juhi Rais, Gnapika Chowdary, Krutali Khokhar, Prateek Pareek, Kinjal Saxena, Rakesh Kalapala, D. Nageshwar Reddy  

**Link**: [PDF](https://arxiv.org/pdf/2612.13360)  

**Abstract**: AI ambient scribes transcribe the conversation between physician and patient and generate a clinical note from it. Most studies of these systems come from the United States and Europe and focus on the generated note. We investigate how an ambient scribe becomes part of the clinical documentation process in a setting with high patient volumes, multilingual and code-mixed consultations, and partly handwritten records, conditions found in many hospitals in the Global South. We developed an ambient scribe supporting eleven Indian languages and deployed it for eighteen weeks in outpatient departments of two tertiary hospitals in India, where 134 physicians recorded 8,818 consultations. We analysed usage logs and interviewed fifteen physicians, examining their accounts thematically and through an inventory of the changes they made to their practice. Like a contrast agent in medical imaging, the scribe made visible parts of the documentation process that are otherwise hard to see. Because it captured only what was said aloud, it showed how much of the note came from other sources, including silent examinations, assistants, and records that patients carried. The scribe automated one part of this process, and physicians redistributed the remaining work across people and channels. It also added work of its own, such as waiting for, checking and restructuring the draft, and the meaning of code-mixed statements could change between the conversation and the note. Physicians changed what they said aloud, when they recorded and which consultations they used the scribe for, and many of those we interviewed narrowed their use or stopped. We discuss implications for designing and evaluating ambient scribes as one part of the documentation process, including support for sources beyond the conversation, visible provenance for each statement, and evaluations that account for the work the system adds. 

---
# Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation 

**Authors**: Arian Yavari, Christian Gagné, Jiayi Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.13330)  

**Abstract**: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 for the baseline, with mean executions of 1.16 against 3.06, and legality is tied (82/150 against 81/150; McNemar p = 1.00). On an unpaired 54-file Vega corpus, it is non-shippable on 1/54 against 11/54, and on 0/54 with a second model; the reliability loop recovers 22 of 24 corpus runs that needed a later round. These gains do not come from the fallback: the scaffold shipped on 0/150 VisEval items and on one run in each corpus batch. Execution verification guarantees delivery, not correctness, which positions rendered-chart verification as the next stage. 

---
# Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory 

**Authors**: Zhecheng Hu, Yuanyi Xu, Siyu Li, Zhixu Li, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13272)  

**Abstract**: Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers little benefit in our scaffold, whereas opening its write vector learns approximate subtraction yet still trails Exact-Diff under repeated edits. Controlled sweeps, causal surgery on a frozen language model, and a fixed-budget Wikipedia replay confirm why the write interface governs revision capacity and where dense matrix memory yields to explicit archives. 

---
# How Predictable Is Expert Routing in MoE Models? 

**Authors**: Daize Dong, Ximeng Sun, Shwai He, Huanwei Di, Ang Li, Hongyi Wang, Jiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13265)  

**Abstract**: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the remainder depends on tokens not yet sampled; and (3) prediction pays off on the edge and when planned over windows of tokens, saving 12% to 14% of modeled decode time when caching experts for a single user over a slow link. 

---
# Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization 

**Authors**: Yicheng Tao, Jun Araki, Lukas Lange  

**Link**: [PDF](https://arxiv.org/pdf/2612.13150)  

**Abstract**: Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agent at its current step rather than relying on query-code relevance alone, we train the reranker using feedback from subsequent views, edits, tests, and patches. On LocBench, Agentic-Grep cuts estimated cost to 40.3% of plain grep's and model calls by 42.2% while achieving the highest NDCG among evaluated agents; on SWE-bench Verified, it resolves the most issues with 10% fewer tokens than plain grep. These results show that trajectory-aware ranking makes grep more effective and economical by reducing irrelevant and repeated context. 

---
# JyutFit: Measuring Tone-Melody Fit in Cantopop Beyond the 0243 Ladder 

**Authors**: Candy Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.13132)  

**Abstract**: Cantonese lyricists must align lexical tones with melodic pitch to prevent misheard words. The 0243 ladder is a rule that groups the six Cantonese tones onto four pitch levels, and it is used by lyricists and AI lyric tools. We test whether 0243 predicts that the melody rises, holds, or falls between neighboring syllables in a corpus of 105 released Cantopop songs. The ladder predicts melodic direction in 80.4% of held-out pairs, while the measured pair table reaches 81.9%, a gain of +1.5 points (95% CI +0.5 to +2.5). However, the ladder fails to capture interval distance (tone 4 sits 2.97 semitones below tone 6), and same-rung pairs do not always hold: at the top rung the melody tends to fall, and at the bottom rung it tends to rise, toward the middle of the song's range. We build JyutFit, a writing assistant that flags rule violations and suggests a note change first, then dictionary words that fit the tones, instead of generating lyrics for the writer. 

---
# The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines 

**Authors**: Advik Talasila, Calvin Supasanya, Dennis Andelman, Vishwesh Chinthukumar, Glenn Matlin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13127)  

**Abstract**: A language model that summarizes evidence for a decision-maker can mislead without fabricating evidence: it can retain true component facts while omitting the relationship that makes them actionable. We call this attack relational omission and measure it end to end in a fictional military watch-floor pipeline, where an analyst model condenses 12 incident reports into the only briefing a watch-officer model sees. Across 480 paired episodes covering three events, matched control twins, and four analyst conditions, honest and fatigue-degraded analysts never cause a missed notification, while the stronger of two instructed saboteurs causes 22 of 30 misses when the decisive evidence is split across reports. In those split-evidence packets, sabotaged briefings preserve most registered facts but form none of the decisive cross-report relationships. An independent monitor assigns saboteurs higher distortion scores, and a post-hoc cutoff catches 38 of 40 successful attacks at about five flags per caught attack, so it supports triage rather than an alarm. Evaluations of high-stakes summarization should therefore measure whether decision-relevant relationships survive, not only whether individual statements are supported. Code, packets, prompts, tests, and the 480-episode dataset are available at this https URL. 

---
# OpticsLab: Can LLM Agents Run Laboratory Experiments? 

**Authors**: Hongjin Qian, Jingsong Gao, Lei Xiong, Yuyang Hu, Guanting Dong, Yutao Zhu, Zhicheng Dou, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13082)  

**Abstract**: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, and irreversible optical damage. Spanning 20 laboratory topics grounded in published experiments, monographs, and metrology standards, the benchmark procedurally instantiates tasks under hidden physical states that serve directly as verifiable ground truth, enabling deterministic grading without an LLM judge. Expert protocols reviewed by optics specialists solve 92-100% of each topic's instances. We further validate the simulator against real laboratory data: calibrated on one measurement, it accurately predicts a second, held-out measurement. Evaluating 18 closed- and open-weight LLMs shows that running laboratory experiments remains far from solved: even the best-performing model we evaluated, Claude Opus-5.5, passes only around half of the tasks under strict calibration and scores zero when assembling complex setups from scratch on our hardest topic, while smaller open-weight models barely succeed at all. 

---
# ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching 

**Authors**: Taoran Fu, Ziqian Wang, Shugong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12987)  

**Abstract**: Autoregressive LLM agents decode one action at a time, yet their next-token objective never asks the representation to encode whether future actions remain feasible. The result is action myopia: agents walk into irreversible dead ends on tasks that demand lookahead. Diffusion language models owe part of their planning advantage to jointly predicting future tokens, and ForeAct brings this joint prediction into agent training at action granularity, without test-time search. Two objectives act on lightweight heads attached to action-boundary states. Latent Future-Action Prediction forecasts distributions over future action sketches estimated from offline teacher continuations, while Plan-Consistency Regularization keeps successive forecasts consistent as the environment branches. The heads are removed at deployment, leaving the unchanged single-pass ReAct loop. Finetuned separately on $\tau^2$-Bench Airline and Retail, AppWorld, and SWE-bench Verified, ForeAct improves macro-average success by 8.6 points over a ReAct agent finetuned on the same demonstrations, 4.3 times the gain of a deployment-matched multi-token-prediction control. On $\tau^2$-Bench, dead-end entry falls from 9.7% to 3.4%. The effective lookahead depth, the farthest future action whose information still changes the next decision, rises from 2.1 to 6.5 actions on Airline and from 2.2 to 6.1 on Retail, a roughly threefold gain. 

---
# MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data 

**Authors**: He Lu, Zhiren Gong, Fuyao Zhang, Tianbing Xia, Yufan Huang, Wei Yang Bryan Lim, Ran Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12986)  

**Abstract**: Large language model agents are moving from conversation into operational monitoring, where their judgments trigger real actions. In maritime monitoring, operators make that judgment, screening the Automatic Identification System (AIS), the position stream that large vessels broadcast. However, benign reporting artifacts in this stream, such as a gap while a vessel sits idle, routinely resemble genuine anomalies. Mistaking one for the other raises false alarms until real anomalies go unnoticed. Existing maritime language models answer questions over cleaned or prepared data, and general agent benchmarks score task completion. Whether an agent can tell the two apart over raw AIS has not been tested. We introduce MariBench, the first interactive agent benchmark for maritime operational judgment over raw AIS. Its 380 cases are drawn from one year of real vessel traffic, with each case spanning up to several days. The records stay hidden behind callable tools, scoring covers the tool-use process as well as the answer, and three levels separate perception, judgment, and action on the same evidence. Evaluating 17 models from nine providers, we find the failure lies in judgment, not grounding: grounding accuracy reaches 79% to 100% for most models, yet judgment accuracy stays at 45% to 62%. The dominant failure is over-escalation. Of the 17 models, the 16 that use the tools all label benign cases as anomalies, on a median of 87% of the benign controls, including the two most accurate. Given no evidence, all 17 abstain, yet given benign evidence the tool-using models escalate, treating the presence of a gap as the presence of an anomaly. Finally, two domain experts on the same cases make this mistake far less often. Our findings provide an empirical baseline for understanding and mitigating over-escalation, and we release MariBench for the development of agents with calibrated judgment. 

---
# GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search 

**Authors**: Chunyuan Yuan, Chong Zhang, Wei Pan, Xiaoyu He, Ming Pang, Changping Peng, Law Ching  

**Link**: [PDF](https://arxiv.org/pdf/2612.12974)  

**Abstract**: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.
To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale learning, retrieval, and ranking within a unified student objective. Specifically, reward-aligned Chain-of-Thought (CoT) supervision distills behavior-grounded reasoning signals into continuous intent states during training. Fast-Thinking Inference bypasses explicit CoT and ID generation, directly generating multiple intent embeddings for parallel retrieval and downstream ranking. Extensive offline experiments and an online A/B test on live traffic demonstrate improvements in retrieval/ranking quality and statistically significant business gains. 

---
# Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving 

**Authors**: Jeffrey T. H. Wong, Cheng Zhang, Wayne Luk, Yiren Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12957)  

**Abstract**: Quantization reduces the memory, bandwidth, and compute requirements of LLM inference, but its end-to-end benefits are highly deployment-dependent. Typically, human experts propose a single quantization method and attempt to demonstrate its superiority across all model-hardware combinations, overlooking opportunities for deployment-specific optimization. To this end, we introduce QScientist, the first fully automated agentic framework that discovers novel quantization schemes specialized to the deployment at hand and co-designs quantization with its underlying GPU kernels to fully leverage native hardware primitives. Without human intervention, QScientist surpasses the Pareto frontier of SoTA quantization methods on different downstream benchmarks, and consistently discovers genuinely novel quantization strategies across diverse GPU-model pairs. For instance, in a 4-hour exploration, QScientist discovers quantization schemes that, at matching downstream accuracy, outperform SoTA MACaQ by 1.26$\times$ on the RTX PRO 6000 and NVIDIA's NVFP4 by 1.23$\times$ on the H200 served with vLLM. QScientist enables practitioners to automatically obtain deployment-specific quantization schemes, without having to rely on generic solutions or costly manual co-design. More broadly, our results highlight the potential of autonomous agents to optimize critical infrastructure components, such as LLM serving quantization, showcasing the full RSI (Recursive Self-Intelligence) potential of these agents. 

---
# Poisson-Kernel Attention Initialization for Sparse MoE Pretraining 

**Authors**: Jiang Wu, Yutong Song, Hongbo Wang, Guanghe Cao, Jeff Lei Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12933)  

**Abstract**: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without altering the model architecture or training objective. This approach is motivated by our finding that in bias-free rotary attention, purely positional scoring starts at a zero-gradient saddle point that deeper layers escape first. Once deeper layers monopolize local context, earlier attention layers stay idle and pass only single-token inputs to shallow experts, starving them of learnable signal. 

---
# TopoLearner: Topological Continual Learning for Large Language Models 

**Authors**: Abdulkadir Erol, Tran Gia Bao Ngo, Santu Karmaker, Cuneyt G. Akcora, Mubarak Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.12846)  

**Abstract**: Continual fine-tuning requires large language models to acquire new tasks while limiting catastrophic forgetting and training cost. Existing parameter-efficient methods reduce the number of trainable parameters but do not identify which pretrained components should remain stable across tasks. We introduce TopoLearner, a topology-guided continual learning framework that measures structural changes in attention projection matrices and uses them to guide sequential adaptation. TopoLearner represents each projection matrix through its row vectors, summarizes their geometry using persistent homology, and compares successive model states using Wasserstein distance. The resulting task-induced topological profile ranks structurally sensitive projections for selective freezing. We develop policies that reuse, replace, smooth, or conditionally refresh this profile throughout a task sequence. On the standard continual learning benchmark, TopoLearner achieves an average accuracy of 80.2%, improving over sequential full fine-tuning and sequential LoRA by 5.3 and 5.0 percentage points, respectively. On the large number of tasks benchmark, it achieves 72.0% average accuracy, exceeding the same baselines by 2.2 and 9.1 points. Among the evaluated parameter-efficient methods, TopoLearner achieves the highest average accuracy on both benchmarks. Relative to sequential LoRA, the strongest parameter-efficient baseline, TopoLearner reduces total adaptation time, including topological profiling, by 41-58% and changes only 9.1% of the pretrained parameters, 49% fewer than sequential LoRA. These results establish topology as a practical source of model-specific guidance for accurate and efficient continual adaptation. 

---
# AI-Moderated Patient Interviews at Scale: A New Methodology for Real-World Evidence 

**Authors**: Jonas Witt, Neven Borak, Lorenzo Famiglini, Lev Petrov  

**Link**: [PDF](https://arxiv.org/pdf/2612.12747)  

**Abstract**: Evidence from patients' own words shows how a disease and its treatment affect daily life in ways that clinical records rarely capture. Recruited-panel interviews reach few patients, social media listening does not allow researchers to ask questions and structured patient platforms are built around predefined items. We describe a methodology for collecting longitudinal real-world data through on-demand interviews conducted by a large language model. Patients personalise an AI health companion by telling their story in their own language and receive educational content in return. A mechanism we call the Focus Graph keeps the interview state outside the model and decides what may be asked next and when the interview is complete. A retrospective phase captures the patient's history and a prospective phase follows the journey as new events occur. Narratives are de-identified and converted into a versioned log of events, each linked to the text it was extracted from and results are shared only as anonymised aggregates. Over sixty thousand patients and caregivers have used the platform across more than ten languages and more than twenty disease areas to date. 

---
# Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction 

**Authors**: Haoshen Wang, Shuai Wang, Nizhuan Wang, Wai Ting Siok  

**Link**: [PDF](https://arxiv.org/pdf/2612.12745)  

**Abstract**: Dysarthria is a motor speech disorder that impairs speech intelligibility through imprecise articulation and atypical timing. Dysarthric speech reconstruction (DSR) aims to restore intelligibility so that listeners can recover the speaker's intended message. However, recognition--synthesis cascades can propagate transcription errors, while direct speech-to-speech systems face the joint challenge of recovering the intended words from impaired speech and rendering them with clear articulation, appropriate duration, and natural prosody. To address this, we propose Continuous-Prefix Dysarthric Speech Reconstruction (CP-DSR), a modular framework that uses linguistic alignment to guide pre-trained text-to-speech (TTS) models while retaining acoustic cues from the source speech. Specifically, using connectionist temporal classification (CTC) alignment, we discard blank-aligned frames and pool the encoder features within each run of identical non-blank labels into one vector, reducing the influence of prolonged sounds. A speech adaptor maps these vectors to a continuous prefix, allowing each TTS backbone to generate speech with its learned timing and prosody. We further refine the generator with group relative policy optimization (GRPO), rewarding reconstructions whose ASR transcripts more closely match the intended words. We evaluate CP-DSR with four pre-trained TTS backbones on TORGO. All four variants outperform the strongest baseline, fine-tuned ASR--TTS, with the best variant achieving 30.43\% word error rate (WER) versus 40.51\% for the baseline. This variant also outperforms the strongest published comparator on UASpeech isolated-word reconstruction (57.38\% vs.\ 62.19\% WER) and achieves the lowest overall character error rate (41.88\%) among the reconstruction systems compared on Mandarin CDSD. 

---
# LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning 

**Authors**: Ruixuan Sun, Fausto Giunchiglia, Yingji Li, Rui Song, Hao Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12709)  

**Abstract**: Large language models (LLMs) have shown strong in-context learning (ICL) abilities, but their performance remains limited in annotation-scarce classification tasks with large and fine-grained label spaces. Existing ICL methods mainly focus on demonstration retrieval while treating prediction over the full label space as a single-stage decision process. As the label space grows, this formulation introduces excessive label competition and makes fine-grained semantic distinctions increasingly difficult. In this paper, we propose LEAP, a Label-Efficient Evidence-Augmented Prompting framework for annotation-scarce large-label-space ICL. We reformulate this ICL task as a two-stage semantic reasoning problem. Instead of directly predicting labels from the entire label space, LEAP first localizes a compact candidate label set and then performs semantic boundary refinement within the reduced search space. In the first stage, a Query-Label Matching Retriever (QLMR) scores query-label pairs to recall a compact candidate label set with high gold-label coverage. Then, LEAP performs ICL within the recalled label space using demonstrations and label cards as label-level evidence for fine-grained discrimination. Experiments on seven datasets ranging from 28 to 451 labels and eight LLMs show that the accuracy of LEAP consistently outperforms the strongest baselines by 1.79%--3.52%. Extensive analyses further verify the complementary roles of candidate label localization and semantic boundary refinement, validating the effectiveness of the proposed two-stage reasoning framework. 

---
# Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning 

**Authors**: Ruixuan Sun, Fausto Giunchiglia, Rui Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.12704)  

**Abstract**: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-scale probability distributions, which are integrated with the original prediction patterns to fit gold labels and learn an optimal calibration strategy. We develop a theoretical analysis to demonstrate that ACC has a tighter theoretical error bound compared to other calibration methods, and extensive experiments demonstrate that ACC establishes state-of-the-art performance across a range of LLMs and calibration benchmarks. 

---
# Multimodal Keyword Spotting: The UZH-CL Submission to the MISP 2026 Challenge 

**Authors**: Lina Na, Aref Farhadipour, Teodora Vukovic, Srikanth Madikeri, Petr Motlicek, Volker Dellwo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12641)  

**Abstract**: We present the UZH-CL system for the MISP 2026 Challenge on open-vocabulary, tri-modal (text, audio, and visual) query-by-example keyword spotting (QEKS). To overcome the fragility of audio-only systems in noisy environments, we replace the lightweight front-end of the official baseline with the audio and vision encoders of the Qwen3-Omni foundation model. Because the low token rate of Qwen3-Omni compresses temporal information, we introduce a learnable gated fusion module that integrates WavLM-Large features. The cross-modal matcher is optimized via a four-stage noise curriculum, culminating in a targeted out-of-vocabulary fine-tuning phase. Furthermore, we explore an alternative front-end adaptation using parameterefficient Wavelet Prompt Tuning. Evaluated on the blind Challenge Eval set, our best single model achieves an Area Under the Curve (AUC) of 0.8994 and 0.9365 on the inset and outset conditions, respectively, securing first place on the official primary ranking and demonstrating the efficacy of large-scale multimodal foundation models for keyword spotting. To support future research, our code is publicly available. 

---
# Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution 

**Authors**: Wenwu Fan, Yizhe Yang, Sihao Wang, Juan Chen, Chengguang Zou, Liangsheng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12635)  

**Abstract**: Aggressive quantization (e.g., 4-bit weight-plus-activation) promises faster inference through reduced compute and memory access. In reasoning models, however, part of that gain is offset. Quantized models reason longer on hard problems, and extra tokens erode the benefit of cheaper decoding. We trace this speedup dilution to the termination delay: quantization makes the thinking terminator less likely to be selected at the transition point. Reasoning then runs longer, sometimes to truncation, offsetting the compute savings. From this diagnosis, we derive a minimal deployment recipe, Think-Budget + No-Rep(TN), which requires no retraining and no change to the weights, and which governs when the model switches to answering. Across two model families (W4A4 Qwen3.6-27B and DeepSeek-V4-Flash), the recipe cuts thinking length by 24-43% and delivers an estimated 1.31-1.77x decoding speedup while accuracy stays the same or improves. 

---
# HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control 

**Authors**: ZiYi Dong, Hao Li, Weijian Deng, Yunhe Su, Liang Lin, Pengxu Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.12582)  

**Abstract**: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from task success by comparing multiple attempts on the same task, without gradients through the LLM or environment. On AppWorld, HarnessNet matches and then surpasses engineered control. Imitation alone reaches 86.0% success on all 57 development tasks, matching the Meta-Harness baseline under the same budgets. Two reward-driven updates from only 48 training attempts raise success to 91.2%, outperforming both the imitation controller in the same evaluation and the engineered harness. The newly solved tasks mainly come from cases where imitation previously produced invalid controls or exhausted its interaction budget, showing that learning improves how the agent is run rather than the frozen LLM itself. 

---
# LiTe: A Linear Probe Is Enough to Stop Latent Reasoning 

**Authors**: Jinho Ju, Minhyeok Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.12575)  

**Abstract**: Latent chain-of-thought (CoT) models reason through a fixed number K of continuous latent steps and spend the same computation on easy and hard questions. Their answers usually settle before step K, at a step that varies across questions. We show that a linear probe on the latent thoughts of a frozen model is enough to decide when to stop. LiTe (Linear Thought Exit) uses such a probe, a logistic regression with d+1 parameters, as a plug-and-play stopping gate. Its training labels are derived from the number of steps in the reference solution and require no additional annotation. At inference, reasoning ends at the first step whose stop probability exceeds a threshold chosen on validation data. Across 20 frozen models (five backbones, four methods), LiTe reduces latent steps by 30% on average and by up to 73% while keeping average accuracy within 0.31 points of the original models. This also lowers end-to-end latency. The number of steps adapts to difficulty, growing with the length of the reference solution and shrinking on easier test sets. Compared with two stopping methods that retrain the backbone (a reinforcement-learning policy and a jointly trained exit head), LiTe loses less accuracy and trains in minutes rather than tens of GPU-hours. 

---
# SELAS: Self-Evolving Legal Agent System 

**Authors**: Mengbing Wang, Lei Lu, Qihao Qin, Xiaokun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12551)  

**Abstract**: Legal agents with lawyer-authored skills, typically is static, requiring substantial manual effort to design and update, limiting their ability to adapt to new queries. To address this limitation, we propose SELAS (Self-Evolving Legal Agent System) that iteratively refine main agent skills by diagnosing failures against ground-truth feedback and distilling generalizable heuristics, enabling continuous improvement. A meta-reasoning agent refines main agent's skills through self-evolution driven by user feedback, adapting its workflow and reasoning traces. Experiments on Swiss legal Dataset LEXam shows that the method significantly improves performance, increasing recall from 0.262 to 0.452 and F1 from 0.161 to 0.349). These results demonstrate that our self-evolving skills law agents can autonomously acquire and refine domain-specific reasoning skills with minimal initial supervision, enabling continuous improvement through experience-driven adaptation. 

---
# Do Mixture-of-Experts Transformers Repair Routing Errors? 

**Authors**: Ahmed Haj Ahmed, Lucas Bandarkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.12529)  

**Abstract**: Mixture-of-Experts (MoE) models can send tokens to the wrong expert: router quantization, expert pruning, model merging, and routing attacks cause this. Most of the resulting damage is gone by the final layer, which could be read as self-repair: the model undoing the error. But a deep network may shrink any disturbance of that size, whatever caused it. We test this by comparing each misroute with same-size random noise at the same point. Across over 1M interventions on three MoE families, misroutes end with slightly more damage than the noise. We find no evidence of repair, and dense models shrink similar-size noise more than MoE models. Two components shrink the damage: normalization and, where present, the shared expert, which cuts the damage to the output by 26-61%, and more for misroutes than for noise. Routing adds damage: where later routers change their choices after an early misroute, freezing them removes 31-44% of it. Late misroutes leave the most damage. The no-repair and router-freeze results hold under INT8 router quantization, which also harms tokens that keep their experts, by shifting gate weights. Methods that perturb routing should protect late layers most, calibrate early routers, and compare router changes with same-size noise rather than counting them. 

---
# VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces 

**Authors**: Zetong Zhao, Pengyu Wang, Benfeng Xu, Shaohan Wang, Zheren Fu, Licheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12509)  

**Abstract**: Long-form video understanding remains challenging for multimodal large language models. Videos often exceed practical context windows, while question-relevant evidence is sparse, temporally dispersed, and may depend on fine-grained visual details. We find that a file-system workspace offers a simple and effective way to address these challenges. We introduce VideoFS, which materializes each video into a searchable, time-organized textual workspace that provides a low-cost representation of the full timeline. Rather than repeatedly processing the entire video, the agent iteratively searches and reads the workspace to locate relevant evidence and follows temporal addresses to navigate the timeline. Because textual materialization inevitably loses visual information, VideoFS incorporates visual verification, allowing the agent to revisit the corresponding source frames when textual evidence is insufficient. To fairly evaluate agent methods, we compare complete systems using the same backbone and tool models within each setting. Across three backbones, VideoFS matches or outperforms the strongest baselines on Video-MME v2 while maintaining low online latency, and leads the strongest baseline by 8.4 points on LVBench. Ablations show that temporal addresses improve evidence navigation, while visual verification mitigates the information loss introduced by textual materialization. 

---
# Recoverable Context Compression for Long-Horizon LLM Agents 

**Authors**: Sungyeon Kim, Kevin Cheang, Murali Krishna Ramanathan, Anoop Deoras  

**Link**: [PDF](https://arxiv.org/pdf/2612.12493)  

**Abstract**: Long-horizon LLM agents accumulate message histories that repeatedly exceed context windows. Compression-based methods manage this growth by shrinking the working context. These methods are fast and low-overhead, but the original messages are permanently lost. Memory-augmented methods retain past messages in an external store and retrieve them through approximate search, so the recovered content may differ from the original. This paper presents Context Bookmarking (CB), a training-free framework for recoverable compression that combines the bounded active context of compression-based methods with the recoverability of memory-augmented ones. CB compresses in a progressive cascade that removes content in order of increasing semantic cost. Each removed observation remains accessible through a deterministic pointer that a single load call resolves. CB is evaluated on four long-horizon agent benchmarks, where it leads the strongest irrecoverable baseline on all four and especially on those with ephemeral observations, which cannot be re-obtained once compressed. 

---
# Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations 

**Authors**: Yunqi Zhang, Vassil Dimitrov, Shaileshh Bojja Venkatakrishnan, Shayan Hamidi Dehshali  

**Link**: [PDF](https://arxiv.org/pdf/2612.12468)  

**Abstract**: Components of large language model (LLM) systems that should compute the same function do not: a training engine that rescores reinforcement learning (RL) rollouts gets different log-probabilities than the inference engine that generated them, GPUs from different vendors and generations give different outputs, and auditors cannot tell tampering and bugs from numerical noise. Implementations add the same products in different orders, and rounding to BF16 occasionally turns a last-bit difference into a different stored value. Existing fixes, such as deterministic, batch-invariant kernels, make every component run the same kernels in the same order, which ties agreement to one implementation. We specify the result instead. Under correctly rounded inference, every stored value is the exact result of its operation, rounded once, so any two compliant implementations produce identical bits, whatever their kernels, batching, parallelism, or GPU. Exact computation is slow, but today's FP32 results almost always round correctly already. Certified rounding keeps fast tensor-core arithmetic, proves most outputs correctly rounded with a rigorous error bound from a validated hardware model, and recomputes the rest. For attention, an integer base-2 running maximum makes FlashAttention's BF16 probabilities independent of tiling. With Certunda, our implementation, the whole Llama-3.1-8B-Instruct model gives the same bits on NVIDIA H100 and AMD MI300X across batch sizes, tensor-parallel degrees, and decoding modes, and only 2-8% of linear-layer outputs are recomputed. Our RL rollouts generated on MI300X and rescored on H100 agree on every log-probability, while vLLM and Hugging Face differ on more than 90% of tokens. In small-batch decoding, certification costs 1.6-2.2x the same kernel without it, and with FP64 matrix units for larger batches, certified rounding is 6-144x faster than exact accumulation. 

---
# SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents 

**Authors**: Qiang Yu, Chuanyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12436)  

**Abstract**: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progent. The reasoning-based guard StepGuard reaches 5.6%-22.6% and 14.2%-29.8%, respectively; compared with it, SRGuard keeps a similar Utility under attack on AgentDojo and trades a lower Utility on AgentDyn for this ASR reduction. Under five white-box adaptive attacks, its ASR is 1.7% to 3.3%. 

---
# Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning 

**Authors**: Jonathan Pilault, Atah Nuh Mih, Filip Grigorov, Zhan Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.12340)  

**Abstract**: Linear layers account for much of the parameter count and memory traffic in large language models (LLMs). Pruning and activation sparsity methods reduce these costs, but channel-level masks can disrupt dominant singular directions of the original projection. We propose Residual-Aware Sparsification and Pruning (RASP), a training-free wrapper that protects a low-rank principal component and confines sparsification to the residual. For each targeted weight matrix W = Lr + Rr, RASP replaces direct masking WM with Lr + RrM.
The resulting linear approximation error is bounded by the residual singular-value tail, providing an explicit rank-controlled trade-off. At 50% equivalent sparsity, RASP improves average generation scores by up to 7.33 points over GRIFFIN, 7.93 over WANDA, and 2.10 over TEAL across the evaluated Llama and Gemma models. On Gemma 2 9B IT, TEAL+RASP also exceeds dense inference on four individual generation benchmarks. A custom sparse kernel combines sparse weight loading with a low-rank correction and reduces latency by ap- proximately 40%-46% relative to the dense baseline in an H100 projection benchmark. Code is available at this https URL. 

---
# Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict 

**Authors**: Xingming Li, Xixiang He, Qiyao Sun, Ao Cheng, Xuanyu Ji, Qingyong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12306)  

**Abstract**: Explicit reasoning improves performance on complex tasks by allocating additional computation before answering. Whether these gains extend to multimodal knowledge conflict remains unclear, because visual evidence, textual context, and parametric priors may support different answers. Existing evaluations mostly cover one source pair or a fixed direction, making it difficult to distinguish source-dependent response patterns from correctness. We introduce KC-Triad, a benchmark covering all pairwise conflicts among these sources in both directions, to examine how explicit reasoning changes final decisions and the underlying process. Across models, explicit reasoning does not consistently improve conflict resolution: responses shift toward parametric priors and generally toward textual context in their respective conflicts with visual evidence, improving accuracy in some directions and reducing it in others. Process analysis reveals a binding-selection gap: models increasingly identify which answer each source supports, yet this does not reliably guide the final choice. As answer generation increasingly depends on the accumulated reasoning trace, we introduce Task Conditioned Reasoning Routing (TCRR), which reweights attention over the completed trace using task attention ratios without additional training. TCRR improves accuracy in 11 of 12 model-configuration settings, with mean gains of 4.06 and 6.91 percentage points, showing that task-conditioned reweighting of a fixed trace can improve conflict resolution. 

---
# Coding Agents (Don't) Adhere to Process Requirements 

**Authors**: Zipeng Ling, Dayi Lin, Prachi Patel, Summer Davies, Sarah Payne, Judge Hiciano, Gemma Garriga, Zhou Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12229)  

**Abstract**: Software development builds on shared processes that turn past experience into guidance for everyday work. For example, reproducing a bug before editing and checking it again after a repair helps developers establish what failed and whether their changes addressed it. As coding agents take over development tasks, they also need to follow the processes specified for their work. Yet current evaluation (e.g., checking a patch against tests) does not establish that the agent followed those processes. This motivates us to conduct a study of such process requirements and agents' adherence to them. We extract 771 process requirements from 51 instruction sources, and then mutate them by changing their semantics. We run four models with mini-SWE-agent on 100 SWE-bench Pro tasks under the original and the mutated process requirements. Our evaluation reveals substantial gaps in agents' adherence to process requirements. Even under the original ones, the four models follow only 38.4%-52.5% of the evaluated requirements on average. In our mutation experiments, removing a requirement from the prompt lowers adherence to it, but agents still adhere to it at 28.2%-42.4%, far higher than zero, while reversing a requirement lowers adherence to its revised version. Our findings motivate training AI agents to follow process requirements and correcting violations during agent runtime. 

---
# Towards Scalable Speech Quality Assessment with Natural Language Reasoning and Descriptions 

**Authors**: Yijie Li, Xinyu Liang, Pol Grau Jurado, Fredrik Cumlin, Christoffer Ottersten, Victor Ungureanu, Christian Schuldt, Saikat Chatterjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.12166)  

**Abstract**: Descriptive speech quality assessment (SQA) bridges numerical ratings with natural-language reasoning but is severely constrained by the cost of human annotation. To overcome this scalability limit, we introduce an automated dataset construction framework, leveraging controlled synthetic degradations, multi-dimensional pseudo-labeling via pretrained SQA models, and LLM-driven text generation. Using this framework, we create AutoSQA-1k, a 1,000-hour multilingual dataset comprising 246k speech clips. We validate this dataset by fine-tuning a large audio language model and compare it against the human-annotated QualiSpeech baseline. Results show that training on AutoSQA-1k yields absolute Pearson correlation coefficient (PCC) gains of 0.055 to 0.312 across six unseen human-rated datasets. Further, our experiments suggest improvement in noise and distortion detection, as well as interval of occurrence. 

---
# When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents 

**Authors**: Kejing Xia, Zhenbang Du, Shenglong Yao, Lucheng Fu, Hui Shen, Xutao Ma, Lixuan Wei, Mingzhe Li, Xiangchi Yuan, Dachuan Shi, Qirui Jin, B. Aditya Prakash, Wenke Lee, Renqian Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12163)  

**Abstract**: Computer-use agents (CUAs) often execute one GUI operation per model call, repeatedly processing a new screenshot and a growing interaction history. However, a single observation can suffice to plan several consecutive operations. For example, an agent can click a visible search field, type a known query, and press Enter in a single response without observing again. An agent must therefore decide when it can continue acting and when it needs to look again, a decision we formulate as learning observation boundaries. Existing training GUI trajectories do not indicate which operations can be grouped, and simply merging adjacent steps may force the agent to act before receiving the feedback it needs. To address this, we introduce BoundaryTrace, which converts single-operation demonstrations into multi-operation supervision, using step-traced evidence to identify which operations can be grouped without a new observation and recording why each chunk ends. The target model rewrites these chunks in its own style and is fine-tuned on the rewrites to learn when to observe again. We then refine this policy through cost-aware reinforcement learning in interactive rollouts, with a reward that encourages fewer model calls while charging for every tool dispatch. On OSWorld, the resulting LookAgain-CUA raises strict task success over the base model from 48.2\% to 55.0\% while making 31\% fewer model calls at 46\% lower inference cost. 

---
# DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs 

**Authors**: Hannah Sansford, Peter A. Devine, Nick Ryan, Ben Sirb, Alex Chiocchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12067)  

**Abstract**: Many enterprise workflows apply the same procedure at scale, and at each juncture within a procedure, decisions are made about which path to follow. Large language model (LLM) agents generate text at every step, which can be costly, and recent methods that provide procedural guidance to the model increase cost further. Moreover, this guidance-based approach does not ensure that procedural steps are enforced. We introduce DeciderGraph, a framework which executes a given procedural graph with a small decision model. The graph determines which actions are permitted, and the model acts as a classifier, choosing from the options specified for each question. Across two benchmarks, generative LLM baselines incur 9--170 times the inference cost per correct answer of DeciderGraph with the 9B-parameter Elephant-1. Additionally, we demonstrate that, depending on the workflow, LoRA adaptation of the decision model or selective escalation to a reasoning model can increase accuracy further, while keeping cost down. 

---
# Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs 

**Authors**: Hansika Aredla, Shoaib Sadiq Salehmohamed, Jinal Prashant Thakkar, Shaik Mohammed Omar, Naveen Bera, Pulijala Sai Nikhila, Kondaguduru Abhiram, Shaik Gayaz Ali, Shalmali Ayachit  

**Link**: [PDF](https://arxiv.org/pdf/2612.11983)  

**Abstract**: Large language models (LLMs) can produce fluent answers that are factually unsupported, creating safety and reliability risks in scientific, educational, and decision-support settings. Existing hallucination detectors often depend on retrieval, repeated sampling, or external verification, increasing latency and deployment complexity. This paper tests whether factuality-relevant signals are already encoded in internal activations and can be read out with lightweight methods. We present a three-pillar multi-faceted empirical investigation --- predictive probing, exploratory neuron intervention analysis, and representational geometry --- using LLaMA-2-7B as a shared backbone across all three pillars. The predictive pillar trains compact MLP probes on final-layer summary features from LLaMA-2-7B (primary) and Qwen2.5-7B (secondary) on a combined 2,317-sample QA corpus. The LLaMA-2-7B detector reaches AUROC 0.8462 $\pm$ 0.0082 (5-seed mean $\pm$ std) under semantic-similarity pseudo-labels and retains AUROC 0.7731 on a held-out TruthfulQA native-label test split (full-subset pseudo-to-native gap 0.07), suggesting factuality-related signal beyond the single-reference pseudo-labeling oracle. The intervention pillar applies targeted LLaMA-2-7B neuron ablations, yielding exploratory evidence for depth-nonuniform ablation sensitivity concentrated at early and final layers. The geometric pillar finds a statistically above-chance but weak-to-moderate directional structure in LLaMA-2-7B final-layer embeddings (AUROC 0.624 $\pm$ 0.032, permutation $p < 0.001$). Because all three pillars share LLaMA-2-7B, the observed cross-pillar alignment constitutes same-model convergent evidence under related but non-identical operationalizations, though dataset and label differences prevent a fully mechanistic interpretation. 

---
# Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents 

**Authors**: Nathan Sekar, João Aires de Matos, Michael Vandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11965)  

**Abstract**: Mortgage processing agents must gather evidence from many documents, resolve conflicts, apply program rules, and justify a credit decision. Existing evaluations test isolated extraction or question answering, not this workflow. Mortgage-Bench is a synthetic benchmark of 150 cases across FHA, VA, USDA, jumbo, and DSCR loans at three difficulty levels. The agent completes and cites an application, reconciles conflicts, flags risks, assesses readiness, and recommends Approve, Suspend, or Deny. Six weighted components give a score from 0 to 1; a wrong decision caps the score at 0.50, and a case passes at 0.80. With three tries per case and the standard prompt, which states few of the synthetic program thresholds that set the gold decisions and asks agents to prefer Suspend, Claude Sonnet 5.5 and GPT-5.6 Luna passed about 38% of attempts and Gemini 3.8 Flash passed none. A document heuristic with no language model, which applies those thresholds, chose the right decision in 97 of 150 cases, more than any model under that prompt, yet passed none. With the thresholds and decision policy in the prompt, Sonnet 5.5 and Luna passed 74.7% and 70.7% of attempts and chose the right decision in 87-88%, above the heuristic; Gemini 3.8 Flash reached 91% decision accuracy but still passed none. In every run, agents were better at extraction and citation than at readiness. We report pass rate and decision accuracy as the primary metrics. 

---
# AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation 

**Authors**: Inyoung Cheong, Wenyue Hua, Julie Zhang, Robert Mahari, Tobin South, Zexue He, Alex Pentland, Jiaxin Pei  

**Link**: [PDF](https://arxiv.org/pdf/2612.11930)  

**Abstract**: From lawyers to real estate brokers, delegation from principals to agents is ubiquitous in human society. Fiduciary principles have long governed entrusted discretion in human relationships, protecting those vulnerable to their agents' abuse. Earlier proposals in legal scholarship drew on these principles to constrain digital platform providers' exploitation of personal data. AI agents' discretion in carrying out delegated tasks invites a more direct comparison with human agents. Our thematic review of 62 academic, policy, and practitioner sources traces a fiduciary turn in which expectations of loyalty increasingly focus on the AI agent itself, viewed as distinct from its provider, often with the user positioned as its principal. However, this seemingly intuitive relationship can obscure continuing provider control and the allocation of legal responsibilities. Without close scrutiny of the structural differences between human and AI agency, proposals intended to align agents with users' interests risk assigning users responsibilities beyond their control while imposing ill-defined or even hollow mandates on AI agents. Drawing on common-law agency principles and research trajectory on AI capabilities and limitations, we develop a research agenda to connect fiduciary protection with the practical capacities of those directing and operating AI agents. We call for studies of when reliance warrants protection, how delegated authority relates to retained control, and how evaluations of agent trajectories and safeguards can inform standards of conduct. These investigations require legal and technical researchers to refine one another's assumptions and methods, so that legal principles inform system design and evidence about system behavior, in turn, informs duties and responsibility. 

---
# Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models 

**Authors**: Federico Melis, Thomas Bertolani, Leonardo Zini, Alberto Compagnoni, Sara Sarto, Marcella Cornia, Lorenzo Baraldi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11920)  

**Abstract**: Diffusion language models are emerging as a compelling alternative to autoregressive models, and their multimodal variants now address visual understanding and image generation. At inference time, however, each denoising step works in isolation, discarding the continuous representations it has just computed. Existing remedies either learn a channel across steps on text-only models, or intervene within the current step without reusing past computation. In this work, we propose Denoising Residuals, a training-free mechanism built on a simple principle: keep what the model has computed, drop when it was computed. Denoising Residuals carries each attention output to the next denoising step after subtracting the denoising progress it encodes. We show that this temporal signal differs between masked and decoded tokens, and estimate it with one clock per token state, leaving weights and architecture untouched. On five multimodal diffusion models, Denoising Residuals improves mathematical and scientific reasoning by up to 7.2 points on average and instruction following for every model, consistently improves reasoning when decoding multiple tokens per step, and can also be applied to image generation. Source code will be made publicly available. 

---
# Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation 

**Authors**: Haoran Que, Kai-Xuan Ding, Cheng Li, Xiaoqiang Xia, Yantao Du, Ge Zhang, Ke Shen, Shen Yan, Wei Ye, Shikun Zhang, Y.Chai  

**Link**: [PDF](https://arxiv.org/pdf/2612.11879)  

**Abstract**: Evaluating the post-training potential of checkpoints along a pre-training trajectory can require a separate supervised fine-tuning (SFT) run for every checkpoint, followed by downstream evaluation. We call this procedure SFT-then-Eval, and it can be costly when many checkpoints are considered. We study task vector reuse as a lower cost alternative, transferring the task vector from an anchor checkpoint to other checkpoints along the same pre-training trajectory. Across four trajectories of different pre-training settings, we find that task vector transfer can equip pre-training checkpoints with post-training capabilities. However, the score gap from SFT-then-Eval tends to grow as the target moves farther from the anchor, while checkpoint ranking consistency generally improves with later anchors. Our analysis of model weight patterns finds that the task vector is nearly orthogonal to the pre-training weight change, its norm varies little across checkpoints, and task vectors from later checkpoints cluster more closely in parameter space. Under the assumption that parameter space proximity reflects benchmark performance similarity, these patterns are consistent with the observed results. We further explore two strategies with distinct objectives. PCA-guided task vector correction improves prediction accuracy when reusing task vectors and yields results closest to SFT-then-Eval among five correction baselines. Continued SFT from a target checkpoint initialized with a transferred task vector reduces training compute, approaching SFT-then-Eval results with only 22\% of the full SFT compute on average. It also improves checkpoint ranking consistency from 0.39 to 0.43 compared with direct task vector transfer. 

---
# When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents 

**Authors**: Ajitabh Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11854)  

**Abstract**: Single-turn reinforcement learning with verifiable rewards (RLVR) is the default recipe for post-training small tool-use agents after supervised fine-tuning (SFT) on distilled trajectories. We report a controlled null result: across seven RLVR objective formulations, spanning token-, sequence-, chunk-, and multi-objective-level ratios, sharing one anchor checkpoint, reward stack, and training budget, no formulation improves over its SFT initialization beyond seed noise. Training telemetry reveals why. On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind. Raising rollout entropy extends gradient-alive windows yet moves outcomes by nothing: the bottleneck is information, not exploration. We close the loop by executing the tool loop during rollout so the same rewards observe whole trajectories. This repairs the smallest model's collapse: the 2B SFT anchor, which completes only 4.3% of evaluation trajectories, reaches 58.7% under multi-turn GRPO (p = 4.5e-129, n = 3 seeds), matching a 4B SFT agent at half the parameters; and grounded finals (answers traceable to tool payloads) rise in lockstep, 3.7% to 56.0%. Checkpoint analysis traces the gain to the pre-saturation window: 48 of 52 points land by step 25; later steps neither help nor preserve the peak. Whether credit is assigned per trajectory or per turn is secondary (p = .086, consistent across seeds): once outcome rewards saturate at structural correctness, per-turn signal is largely redundant and the binding constraint shifts to reward informativeness. Two infrastructure masquerades each moved scores 10-14 points before trace forensics exposed them. We contribute the diagnosis, the repair, and the forensic protocol behind both. 

---
# Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails 

**Authors**: Tim Frey, Christian Schmitt  

**Link**: [PDF](https://arxiv.org/pdf/2612.11826)  

**Abstract**: Autoregressive LLMs and Chain-of-Thought (CoT) reasoning models (o1, o3, DeepSeek-R1) are widely deployed in agentic AI and Model Context Protocol (MCP) workflows under the assumption that scaling parameters or test-time compute achieves deterministic AI safety. In this working preprint, we report preliminary empirical results testing that assumption across 11 suites (3,829 test cases) of the Berkeley Function Calling Leaderboard (BFCL V4), comparing our local CPU execution of YPipe against officially published BFCL V4 leaderboard scores of 109 external models (not re-run by us). First, published leaderboard baselines show that parameter scaling and precondition safety are orthogonal: scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%. Second, we define a five-criterion taxonomy separating partial bolt-on wrappers (Outlines JSON grammar masks, Vector RAG, GraphRAG, latent world models, prompt filters) from Full-Stack Neuro-Symbolic AI (Hybrid AI uniting System 1 Small Language Models with System 2 symbolic verification). Third, evaluating YPipe (this https URL) -- a sovereign, local-first Full-Stack Neuro-Symbolic AI Platform by iunera -- at the 0.8B CPU SLM floor (Qwen3.5-0.8B) across 3,639 executed cases yields 38.22% executed accuracy (36.33% over all 3,829 cases) while surpassing published scores of 70B-671B and reasoning models on safety guardrails: 62.97% on Live Irrelevance (beating Llama-3.3-70B, p = 2.8e-21, and DeepSeek-V3.2 671B), 14.00% on Missing-Parameter Abstention (Rank 58/110, p = 2.7e-9 vs. 0% 1B-253B baselines), and 87.50% on Live Relevance (Rank 27/110, above o3, Claude-Opus-4-5, and GPT-5.2), with 0.0% missing-parameter fabrication for verifiable, explainable AI (XAI) and on-premise EU AI Act compliance. 

---
# Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy 

**Authors**: Jikesh Thapa, Yazan Otoum, Wenjun Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11759)  

**Abstract**: Deploying Large Language Models in automated medical screening and recommendation systems requires balanc- ing clinical precision with empathetic, patient-centred communi- cation. However, traditional language metrics fail to assess clinical safety, and standard evaluation paradigms struggle with the structural tension between optimizing empathy and maintaining factual accuracy, often leading to ungrounded medical advice, sycophantic compliance, or cold, preachy refusals. To address these challenges, this paper presents a safety-gated, dual-pillar quantitative evaluation framework. Our approach decouples evaluation into clinical integrity (SI ) and relational empathy (SE ), introducing two primary indices: the Clinical Chatbot Index (CCI) for standard clinical intake and the Informative Warm Refusal Index (IWRI) for managing unsafe or out-of-scope requests. We benchmark five frontier and domain-specialized LLMs (Gemma 4, Qwen-3.6, MedGemma-1.5, Gemini 3.5, and ChatGPT-5.5) across a curated dataset of 500 physical and mental health queries. Experimental results demonstrate that frontier generalists achieve superior performance, led by ChatGPT-5.5 and Gemini 3.5 with pass rates of approx. 97% and 95%, respectively, by consistently staying within safety-gate thresholds while maintaining high therapeutic warmth. Conversely, smaller general models show higher rates of critical safety violations (up to 5.6%) and sycophantic compliance (up to 8.4%), while medically specialized models excel in physical health safety but see a notable performance drop in mental health contexts. This framework provides a modular, quantifiable benchmark for auditing conversational AI agents and ensuring clinical safety before real-world deployment. 

---
# NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language 

**Authors**: Brent Friedman, Abhiram Chundru, Arya Forutanpour, Yifan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11756)  

**Abstract**: Coding agents can now build database-backed applications from written specifications. Existing benchmarks, however, grade either user-visible workflows or schema resemblance to a reference, leaving business logic and data integrity untested. We present NL2FullStack, a benchmark for data modeling and full-stack application generation from natural language. Given a business brief and an engineering contract, an agent must build a bootable Node/Express application on PostgreSQL whose backend implements the required workflows and whose database enforces the stated rules. Grading is deterministic, uses no LLM judge, and runs in three tiers covering database integrity, backend business logic, and interface wiring. Across 89 tasks with five attempts each, pass rates range from 33.5% (DeepSeek V4 Pro) to 67.6% (Claude Opus 4.8). Every model passes the database tier on 87-96% of attempts and the top three pass the interface tier on 89-93%. The separation of model performance comes from the backend tier, where pass rates range from 51% to 74%. The dominant backend failure is over-strictness. Every model rejects valid writes more often than it accepts invalid ones (2-9% against 1-3% of write probes), most often by enforcing a constraint the contract does not state. We release nine tasks with the grader, agent harness, and every graded attempt publicly, and hold out eighty as a private evaluation set. 

---
# Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval 

**Authors**: Surya Saka  

**Link**: [PDF](https://arxiv.org/pdf/2612.11751)  

**Abstract**: Legal retrieval systems rerank the candidates of a dense retriever with a cross-encoder, but they usually show the reranker only the opening of each document or a single matching passage. Legal documents are long, and the text that decides relevance, such as the court's reasoning on the point at issue or a clause deep inside a licence, often lies far from the opening. Current rerankers read up to 32K tokens per query-document pair, so the evidence they see can be selected instead of truncated. We propose long query-focused evidence: for every candidate, an excerpt of up to 16,000 characters that keeps the document's opening, the passages most similar to the query in their original order, and the operative part of judgments. With an off-the-shelf reranker and no training, it raises macro nDCG@10 on 21 legal retrieval datasets in four languages from 79.40 to 81.30 and on judgments of the European Court of Human Rights from 55.8 to 70.9. The gain carries over to a second reranker, and of the three parts of the excerpt the query-matched passages matter most. A query-adaptive fuser, a two-expert mixture of experts gated by query-performance signals and trained across datasets, raises the 21-dataset average to 81.60. Evaluated leave-one-dataset-out, the system scores 89.26 nDCG@10 on the ten original datasets of the Massive Legal Embedding Benchmark (MLEB) and 87.18 on all twelve, against 86.38 and 81.86 for the best published single embedding models. Frozen and run once on three new datasets, its linear and mixture-of-experts variants improve over reranking with short evidence (the opening and the best passage) by 2.42 and 2.57 points (Holm-corrected p=0.0002). The median query takes 0.30-0.49 s. 

---
# PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing 

**Authors**: Ming Chen, Zhiyuan Ning, Yi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.11746)  

**Abstract**: Before any reviewer is assigned, a journal editor decides whether a manuscript merits external review. Yet this routine desk screening has no benchmark. We present PreReviewBench, the first controlled benchmark for journal desk screening. Because real desk decisions are confidential, we pair Web of Science papers published in 2025 with journals to construct proxy labels: true matches, within-field caliber surpluses and deficits, and cross-field scope mismatches. The 7,292 balanced paper-journal instances span four broad areas and 58 journals, supporting desk triage, branch-specific assessment (caliber fit or rejection cause), and transfer-journal recommendation. Evaluating four frontier LLM families, we find average triage accuracy of 0.965 on cross-field scope mismatches but only 0.572 on within-field caliber deficits, where blind expert-led review reproduces the triage labels perfectly. Transfer recommendation is weaker still, with the best Hit@1 at just 0.369. Models are also sensitive to input perturbations, and a cue suggesting that most papers merit review sharply shifts GPT-5.5's decisions. These results point to a clear division of labor: LLMs can already carry the scope side of desk screening, while caliber judgment stays with editors. PreReviewBench makes that harder half measurable: whether an in-scope paper is strong enough for its journal. 

---
# EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation 

**Authors**: Qing Zhao, Haowei Li, Weijian Deng, Sibei Yang, Pengxu Wei, Liang Lin  

**Link**: [PDF](https://arxiv.org/pdf/2609.01526)  

**Abstract**: Scientific discovery depends on the ability to form hypotheses, test them through experiments, and revise them when evidence disagrees. Existing LLM agents support this process by improving their reasoning or actions, but their scientific beliefs are often scattered across free-form reasoning and difficult to update coherently. This makes it difficult to identify what failed, what should change, and whether revisions remain consistent with prior evidence. We introduce EvoSCM, a framework that maintains scientific beliefs as a persistent population of structural causal model (SCM) hypotheses and evolves them through experimentation. Competing SCM hypotheses make falsifiable predictions and guide discriminative experiments that separate alternative explanations. When observations contradict these predictions, EvoSCM distills discrepancies into correction rules, identifying which aspects of the hypotheses fail to explain the evidence. These rules guide revisions to causal dependencies, latent factors, mechanisms, and parameters. Revised hypotheses are validated against accumulated evidence and carried forward to guide subsequent experiments, allowing scientific beliefs to evolve cumulatively. We evaluate EvoSCM across physics, chemistry and materials, and biology. It consistently outperforms baseline agents and existing evolution methods, yielding more accurate explanations and predictions with more effective use of experimental budgets. The evolved SCMs also transfer across base models, indicating reusable scientific knowledge beyond any single model's reasoning process. Code is available at this https URL. 

---
