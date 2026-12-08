# Action Decision Models for Computer Use 

**Authors**: Zixian Ma, Piotr Teterwak, David An, Jiayuan Yan, Qijia He, Xunmei Liu, Arijit Ray, Shaoxuan Li, Linxin Song, Bryan A. Plummer, Kate Saenko, Zihan Wang, Jason Ren, Ranjay Krishna  

**Link**: [PDF](https://arxiv.org/pdf/2612.11711)  

**Abstract**: Choosing a plausible action does not guarantee progress toward a computer-use task. We introduce Action Decision Models (ADMs), which learn action preferences reusable for both test-time scaling and actor improvement. A teacher uses privileged lookahead to compare short continuations of competing actions; a student learns these preferences from the current observation and interaction history alone. Across three web benchmarks, ADM-based decisions improve mean task success by over $5\%$ with local browsers and $7.2%\%$ under stealth browsers, including about $10%\%$ on WebVoyager. Qwen3.5-9B SFT with ADM reaches $60.1%\%$ success on OSWorld-Verified. A compact 4M-parameter head matches the 4B decoder's web success with about $40%\%$ fewer system FLOPs. Reusing the preferences for actor learning improves success by $5.7%\%$ through offline preference training and by up to $8\%$ over outcome-only baselines in online RL on Online-Mind2Web. 

---
# Data-Aware Inductive Miner (Extended Version) 

**Authors**: Margarida Ferreira, Inês Lynce, Ruben Martins, Alessandro Gianola  

**Link**: [PDF](https://arxiv.org/pdf/2612.11704)  

**Abstract**: Modeling and analyzing data-dependent dynamic systems is a fundamental problem in AI, with applications spanning planning, verification, business process management, and process mining. A central task in this setting is process discovery, which aims at automatically synthesizing symbolic process models from execution traces. Algorithms used in practice reconstruct control flow accurately but either ignore the data or fit data conditions to a control-flow structure fixed beforehand, so the data never influences which structure is discovered. We extend the Inductive Miner to discover Data Petri Nets (DPNs) from event logs that record data. We introduce data-aware process trees, which add two kinds of guards to process trees: execution guards, describing how each activity computes the values it writes from the values it reads, and control-flow guards, stating when each branch of a choice or loop is taken. The Data-Aware Inductive Miner (DAIM) requires every branch of a choice or loop cut to have a synthesized guard over the recorded data that clears an accuracy threshold, so the data can reject a decomposition that the activity ordering supports. A portfolio of SMT-based syntax-guided synthesis and decision-tree learning synthesizes the guards from examples, and DAIM records each guard's accuracy on the log. On three real-world logs, the best DAIM configuration per log matches or exceeds the fitness of expert-built DPNs, and its guards reduce decision ambiguity by 20% on average. On a log of road traffic fines, DAIM rejects a choice that would let cases bypass the penalty decision, so its guard on adding a penalty applies to every case, whereas fitting guards after discovery keeps the choice and lets cases bypass the guard. 

---
# The AI Efficient Market Hypothesis: Ensemble Arbitrage and Model Monoculture 

**Authors**: Surbhi Goel, Meena Jagadeesan, Michael Kearns, Sophia Pi, Aaron Roth  

**Link**: [PDF](https://arxiv.org/pdf/2612.11677)  

**Abstract**: In a competitive market for AI models, should it be possible to substantially outperform the best single model at a given price simply by combining cheaper models already on the market? Motivated by the no-arbitrage principle underlying the efficient market hypothesis from finance and economics, we formulate the AI Efficient Market Hypothesis (AIEMH): at any snapshot in time, simple ensembling methods that respect a given per-query inference budget should yield little improvement over the single-model cost--performance frontier at that budget. We investigate what assuming the AIEMH implies about the underlying models on or near the frontier, and show across three common families of ensembles---voting, routing, and verified selection---that a no-arbitrage condition forces concrete forms of model monoculture.
Specifically, a lack of arbitrage opportunities using voting ensembles implies that the mistakes of jointly affordable models must be concentrated on a small fraction of queries and forces them to share a large hard core of mutually difficult queries. A lack of arbitrage opportunities under routing ensembles precludes the existence of specialist models with substantial advantages on common, recognizable query categories. A lack of arbitrage opportunities using selection with a reliable verifier or judge forces high rates of systemic failure in which all models err on nearly the same queries.
Together, these results offer a market-based explanation for correlated model failures that applies even for models that do not share the same training data or architecture. We study quarterly snapshots of commercial language models on the MMLU benchmark, which validates our theoretical findings. We observe small arbitrage gaps, as well as the structural properties our theory predicts from these small gaps: strongly concentrated errors, large shared hard cores, and limited specialization. 

---
# SWELL: Distilling LLM Judgment of Corporate Disclosure into Persistent Equity Characteristics 

**Authors**: Olivier Gandouet, Paul Kelendji, Armelle Jezequel, Philip Gendreau, Yuriy Bodjov, Mouloud Belbahri  

**Link**: [PDF](https://arxiv.org/pdf/2612.11667)  

**Abstract**: Quantitative equity research increasingly requires company characteristics defined by complex semantic conditions, for example material adoption of generative AI tied to business strategy. Because these conditions resist encoding as structured ratios or keyword rules, they rarely become maintained, point-in-time variables. We present SWELL, a pilot application that translates natural-language intents into persistent equity characteristics at a low marginal cost, which makes a hypothesis about disclosure about as cheap to test as a ratio. SWELL distills an LLM's judgment on a small passage sample into a lightweight classifier over frozen embeddings, which then propagates that judgment across the disclosure corpus and subsequent filings without further LLM inference. An equity research team has used SWELL on S&P500 annual filings since December 2025, as a screening instrument and as a source of findings; each characteristic is validated against conventional factor exposures, temporal persistence, and external market sensitivities before promotion. Against an exhaustive LLM reading of every passage on sixteen intents, the distilled classifier is the closest of the methods with no recurring cost on fifteen; across the production library it exceeds embedding retrieval on 91% of intents (61 of 67) under company-grouped cross-validation. The characteristics are persistent, and about half of their variance lies outside standard style and sector factors. We describe the system, the governance controls the pilot surfaced, and the work that remains before broader deployment. 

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
# When Knowledge Goes Stale: Evaluating and Repairing Externalized Knowledge in GUI Agents under Environment Drift 

**Authors**: Jinmyeong An, Solee Im, Seonjeong Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11614)  

**Abstract**: Memory-augmented web agents reuse knowledge from past trajectories, but changes to interfaces and workflows can make this knowledge stale and misleading. We introduce WebArena-Drift, a controlled diagnostic benchmark that changes UI elements and workflow transitions while preserving task feasibility. Accordingly, we investigate three questions: (1) whether interface and workflow drift renders pre-drift memories stale; (2) how drift affects the utility of these memories for GUI agents; and (3) whether targeted memory repair can mitigate any resulting loss in utility. To address the third question, we further propose MemoryRepair, which selectively updates memories implicated in failed executions by re-exploring their source tasks, with updates applied to subsequent tasks. Our experiments show that roughly one quarter of pre-drift memory entries are judged stale after drift, alongside a decline in the performance gains from using memory. Furthermore, MemoryRepair reduces the proportion of stale entries and yields greater post-drift task-success gains than the unrepaired memories. These findings motivate memory validation and maintenance alongside memory accumulation in changing web environments. 

---
# Can Ocean Dynamics Unlock Near Real-Time Underwater Acoustic Communications? 

**Authors**: Paulo E. Santos, Zachary Cooper-Baldock, Nabil Humphrey  

**Link**: [PDF](https://arxiv.org/pdf/2612.11612)  

**Abstract**: Underwater acoustic communication (UWAC) fails most often not in the modem but in the medium. Links are planned blind to the dynamic ocean structure that governs acoustic propagation. We argue that reliable communications in littoral waters demands a shift from reactive channel estimation to channel planning according to environmental predictions---inferring the channel from the physical state of the ocean before transmission. We present TIDE ACOMMs (Turbulence Inference with Data-driven Engine for Acoustic Communications), a machine learning framework in which a conditional generative architecture is used to map sparse, noisy observations to physically consistent three-dimensional fields of temperature, salinity, currents, and sound-speed structure in the surrounding waters. We claim that this information can be used to optimise UWAC. Preliminary internal benchmarks indicate that this method achieves high-resolution ($>128^3$) volumetric reconstruction at 35\,Hz inference within a $\sim$6\,GB memory footprint. This is fast and light enough for deployed, edge-based decision loops. Coupled to a decision layer that optimises modulation, coding, frequency, depth, timing, and routing under calibrated uncertainty, this transforms UWAC from a reactive vulnerability into an environmentally adaptive capability, with long-term implications for maritime autonomy, seabed infrastructure, and undersea defensive advantages. 

---
# AnyContrast: Representing Anything with General-Purpose Contrastive Supervision 

**Authors**: Xuanming Cui, Shlok Kumar Mishra, Wentao Bao, Aashu Singh, Zihao Wang, Xiangjun Fan, Jun Xiao, Ser-Nam Lim, Jianpeng Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11604)  

**Abstract**: Recent Universal Multimodal Embedding (UME) models have extended representation learning to diverse, instruction-following retrieval tasks. However, existing models still behave like specialists: they rely on a fixed instruction per task and perform well on certain benchmarks and instructions while lagging on others. We introduce AnyContrast, a general-purpose Mixture-of-Experts (MoE) embedder that, following the instruction of each task, unifies bi-encoder retrieval and Jev-style decision making (choosing among options listed in the prompt). Since tasks vary widely in label structure and in-batch false-negative rates, a single loss with uniform negative sampling is poorly suited to unified training; our task-dependent contrastive learning adapts both the loss and the negative sampling to each task's label structure. Trained on only 38M samples, AnyContrast achieves state-of-the-art or competitive results across a broad suite of benchmarks, including multimodal and text retrieval (MMEB-V2, MMEB-V3, MTEB, MVEB, RTEB, MRMR), world-model, vision-language-action (VLA) and fine-grained visual tasks (such as object-intervention, robot-episode and masklet retrieval), and Jev-style decision making (JEVBench, MMLU-Pro, MMMU-Pro). 

---
# Beyond Error Detection: Uncertainty Reveals Repairability at Tool-Selection Boundaries 

**Authors**: Wenrui Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11599)  

**Abstract**: LLM agents that use tools increasingly rely on escalation guided by uncertainty to decide when a stronger LLM should replace a base LLM's action. However, uncertainty indicates where intervention may be needed, not whether it will help: replacement may Repair an error, repeat the same failure, preserve a correct action, or Damage it. At explicit tool selection boundaries, uncertainty contains transition information beyond error likelihood. We decompose escalation value into error opportunity, conditional Repair rate among base errors, conditional Damage rate among base-correct decisions, and the resulting Repair minus Damage Net mass. With LoTIS (Logit-based Tool-selection Intrinsic Signal), a set of four boundary measures derived from logits, we examine three base LLMs and two strong LLMs across three agent tool selection benchmarks. Regions of high uncertainty contain more base errors, and those errors have higher 

---
# LLM agents refine a single-site water model 

**Authors**: Alexander Zhao, Achuth Chandrasekhar, Dariush M. Heiranian, Amir Barati Farimani  

**Link**: [PDF](https://arxiv.org/pdf/2612.11592)  

**Abstract**: Automated fitting can tune the parameters of an interatomic potential, but changing its functional form requires diagnosing why a model fails. We report a proof of concept in which large language model (LLM) agents refine the single-site mW water potential through repeated cycles of proposal, molecular dynamics testing, diagnosis and model freezing, with humans approving each launch. Starting from a polynomial representation of mW, the agents added a coordination embedding and flexible radial terms for pairwise interactions, then pursued a remaining thermal-response error through coefficient optimization, independent agent reviews and falsification tests. The resulting model, LLM-mW, retains the accuracy of mW for ambient structure and energetics, with the density at 298 K within 0.1% of water, the enthalpy of vaporization within 1.2% and a slightly lower radial distribution function error. It gives an isothermal compressibility of $46.4\times10^{-6}$ bar$^{-1}$ at 298 K, against 45.3 for water and 19.5 for mW, exhibiting a substantial improvement over the original mW model. Among properties never used in fitting, it places the density maximum at 278.5 K, against 277 K for water and below 253 K for mW, predicts the density at 1000 bar within 0.3%, and gives an ice I$_h$ density of 0.916 g cm$^{-3}$, against 0.917 for ice and 0.979 for mW. The agents attributed the remaining expansion error to the thermal-pressure coefficient, which is 4.3 bar K$^{-1}$ in LLM-mW and 5.7 bar K$^{-1}$ in water. A targeted change to three coefficients did not address this deficit. LLM-mW overestimates the melting temperature by about 20 K, with an entropy of melting 17% below experiment, and has a self-diffusion coefficient 2.2 times that of water. We document the agents' decisions, their errors, the human interventions and the computational cost. 

---
# The Evolution of the Artificial Pin Factory: Selection Spreads a Division of Labor Among Large Language-Model Agents Where It Pays 

**Authors**: Kevin Vallier, Alejandro Bernardin, Kaveh Pourvand, Eduardo Fuentes, Tomas Perez-Acle  

**Link**: [PDF](https://arxiv.org/pdf/2612.11587)  

**Abstract**: Our hopes of aligning AI agents with human goals increasingly depend on how their interactions with one another are organized. Yet the organization of AI-to-AI networks will be too complex to design directly. Any viable solution to the alignment problem would have to rely to a very significant extent on social evolution. This paper represents an early step in this endeavor. We placed groups of AI agents in a limited selection environment where we chose the performance benchmark. Within those groups, a division of labor spread where it improved performance. Every group consisted of identical copies of one language model, and they began by voting on answers to each puzzle. We also wrote certain roles: proposers, judges, and devil's advocates. We deployed an evolutionary algorithm that kept the groups that solved the most puzzles and copied them with small random changes to their rules. Selection operated only on the organization of the groups rather than the individual AI agents themselves. The groups divided their labor much like humans in the pin factory that Adam Smith depicted in The Wealth of Nations. On easy puzzles, voting persisted. On puzzles of middling difficulty, which a single agent often struggles to answer correctly, a division of labor spread because it improved performance. On trap puzzles, where the majority is often wrong, most groups came to include a devil's advocate. When our algorithm chose which groups to copy at random rather than by performance, most groups continued to vote regardless of puzzle difficulty. Our evidence comes chiefly from one model, GPT-6 Luna. Dividing labor did not produce gains across all the models we tested. Even so, our results suggest that selection among groups of AI agents can favor predefined specialized roles, including the devil's advocate role. This could have serious consequences for productivity, innovation, and alignment. 

---
# Reusable self-supervised multimodal foundation model for clinical prediction across hospital decision points 

**Authors**: Behrooz Mamandipoor, Martin Krause, Brian H. Park, Isabella Shen, Rodney A. Gabriel  

**Link**: [PDF](https://arxiv.org/pdf/2612.11579)  

**Abstract**: Clinical prediction models often rely on information from the current encounter and may not fully use the longitudinal patient record. We investigated whether self-supervised representations of patient history could provide reusable predictive information at three inpatient decision points: hospital admission, intensive care unit (ICU) admission, and hospital discharge. In this retrospective study, we analyzed 546,028 hospital admissions from 223,452 patients using MIMIC-IV and MIMIC-CXR. We pretrained two main Transformer encoders without outcome labels using a masked-token objective: (1) Codes-only, which included diagnoses, procedures, medications, and ICU procedure events; and (3) Multimodal, which additionally included laboratory measurements, chest radiographs, and their associated reports. Across 21 prediction tasks, we compared models combining the frozen history representations with decision-specific reference variables. Mean AUROC at hospital admission, ICU admission, and hospital discharge increased from 0.731, 0.754, and 0.831 with Codes-only to 0.795, 0.817, and 0.837 with Multimodal, respectively. The corresponding mean AUPRC increased from 0.410, 0.469, and 0.443 to 0.509, 0.552, and 0.459. Outcome-specific fine-tuning of the Multimodal encoder yielded higher AUROC and AUPRC point estimates than the frozen probe for 20 of 21 prediction tasks. Multitask fine-tuning reduced the number of fine-tuned models from 21 to three, with modest performance losses for several outcomes. These findings support self-supervised learning from multimodal longitudinal patient records as an approach for generating reusable representations for clinical prediction across different stages of hospitalization. 

---
# Emergent-Signal Detection and Novel-Candidate Generation for Pharmacovigilance 

**Authors**: Mehdi Sadeqi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11576)  

**Abstract**: Machine learning (ML) signal detection for pharmacovigilance is typically evaluated using features computed from each drug-event pair's complete reporting history, including reports filed after the pair was confirmed on the drug's label. This standard practice introduces systematic noise: post-confirmation reports inflate count-based features while diluting disproportionality ratios, biasing comparisons between the two method families in opposite directions. We introduce pre-confirmation evaluation: all tabular features are computed exclusively from reports filed before each pair's label-effective year. A two-branch model (768-dim BGE text embeddings + 69 tabular features, late-fused by averaging), trained under this protocol on 0.94M FAERS pairs (2012-2025) with strict temporal validation, achieves ROC-AUC 0.931+/-0.005, matching or exceeding untruncated features (on 239,158 shared test pairs: 0.931 vs 0.926, Recall@10% 0.761 vs 0.716). The model detects emerging signals at 27-33x the recall of PRR, ASH, BCPNN, and NB-EBGM at matched workload on DailyMed-verified ground truth (44-49x on the broader proxy population). No combination of ML with any disproportionality statistic improves on ML alone across 36 strategy-method-seed comparisons. Retraining without disproportionality features leaves accuracy unchanged, ruling out feature overlap. The model also flags novel signal candidates among unconfirmed pairs (41.2% confirmed among flagged vs 1.5% unflagged), with independent validation left to future work. 

---
# What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction 

**Authors**: Yang Liu, Bo Wang, Enxi Wang, Luozhijie Jin, Yuqian Yao, Yikai Zhang, Xiaojie Li, Jianhan Liao, Yuchen Ni, Fengye Yuan, Xinchi Chen, Yining Zheng, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11568)  

**Abstract**: AI assistants often produce on-topic responses packed with content outside a user's immediate attention, forcing users to sift for what matters. This attention misalignment creates substantial communication friction and collaborative cost. To study this problem, we formulate the User Attention Prediction task and construct a 40,375-turn real-world benchmark, testing whether models can anticipate user focus against the explicit focus in each follow-up reply. This focus falls before the end of the reply in nearly half of all turns, concentrating interaction friction while new post-focus content sees under 1% proactive uptake. Controlled multi-turn experiments further show that limiting per-turn reception degrades task success and can collapse collaboration, whereas front-loading precisely predicted focus without altering reply text cuts dialogue turns and restores completion. Yet current methods struggle to predict user focus accurately. All evaluated LLMs score below 46% in top-1 hit rate on such mid-response turns, where accuracy does not reliably scale with general capability. User profiling, long-term memory, and personal agent frameworks likewise yield limited gains. Supervised fine-tuning captures partial signal, yet introduces position shortcuts and catastrophic forgetting. Together, these findings show that anticipating what matters to users right now remains a key challenge for attention-aligned interactive AI. 

---
# Armil: Verifiable Recursive Self-Improvement of AI Infrastructure 

**Authors**: Xingyu Yi, Chen Zhao, Yunshen Zhou, Xin Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.11567)  

**Abstract**: Large language models can now optimize the kernels and runtimes that execute them, enabling an optimizer to accelerate its own infrastructure across rounds. Yet when a model runs on and inherits its own modifications, gating promotions solely by aggregate metrics admits silent numerical errors that corrupt the baseline and lock out later repairs. We introduce Armil, a system for verifiable recursive self-improvement (VRSI). In Armil, a self-hosted optimizer improves its own execution stack and continues on each promoted version only after independent operator verification by Aritheia and promotion by Armil's automated controller. In serving, DeepSeek V4.1 Flash ran on and autonomously improved its own eight-GPU stack across 11 promoted versions while preserving a 1M-token context. Throughput rose 10.17x under adaptive trial lengths (75.40 to 766.51 correct answers per minute at concurrency 128), and replay time across 128 of the optimizer's own tasks fell by 88.5% (493.3 to 56.7 s, 8.70x). In training, Claude Fable 5.1 accelerated two of four TPU workloads by 1.61x to 1.64x while passing gradient and validation-loss checks. On VRSI-Bench, four controlled faulty candidates passed replay or output tolerances but failed Aritheia, while both accepted the valid fusion. Across three generations, replay screening promoted a faulty backward kernel and its compiled form, then rejected the correct repair at 0.96x speed, raising final validation loss by 9.1-9.5%, whereas Aritheia rejected the fault in generation 1 and matched baseline loss. Together, these results show that pairing closed-loop self-hosted optimization with independent verification and automated promotion enables an optimizer to safely compound its own execution speed across generations. 

---
# Keeping Safety Monitors When the Model Changes 

**Authors**: Antonio-Gabriel Chacón Menke, Marcos Galván-López  

**Link**: [PDF](https://arxiv.org/pdf/2612.11554)  

**Abstract**: Linear detectors on an LLM's activations can scan every reply for safety-relevant behaviours, such as harmful content, prompt injection or a drift away from its assistant persona. They are cheap to run and can give a signal before the model finishes replying, which makes them a practical runtime defence for deployed models. A team that relies on these usually scans for multiple behaviours, and each detector works only on the model it was trained on. When the team moves to a different model, for example a new release or a larger size, it has to train every detector again. This means extracting the new model's activations on every labelled set, and sometimes those texts are private or no longer available. We test whether translating the detectors is a viable alternative. A ridge regression between the two models' activations, fit on a few hundred ordinary user chats with no labels, can turn each old detector into one for the new model. Across eight models of five families and seven behaviours from earlier papers, a moved detector comes on average within about .02 AUROC of a detector retrained on all labelled texts. The translator costs about as much as five retrained detectors to build, and with some labelled texts of the behaviour on the new model, refitting the moved detector on them gives a better detector than training one from scratch on the same texts. Detectors trained only on English texts also detect these behaviours in seven other languages, and keep this ability when moved, staying as close to the new model's own detectors as in English. 

---
# AI Safety: How Would We Know? Optimization, Evidence, and Assurance 

**Authors**: Zachary Robertson  

**Link**: [PDF](https://arxiv.org/pdf/2612.11547)  

**Abstract**: How do we know if an AI system is actually safe: not just in principle or a benchmark, but under deployment and optimization pressure? This book explores this question from the point of view of assurance: developing and assessing arguments for safety claims under explicit assumptions. This often involves composing empirical observations and analysis into valid claims. It begins with model behavior as the unit of analysis, then progressively expands that boundary to agent policies, interaction processes, and the institutional ecosystem. It examines what types of assurance are required as optimization pressure in increasingly capable systems exploits misspecification, incomplete evaluation, feedback processes, and institutional structure. It asks what evidence would support an assurance claim, what makes an evaluation valid, and whether governance structures allow people and forums to demand evidence, challenge decisions, and hold institutions accountable. 

---
# LoopMax: Aggressive Speculative Decoding for Looped Transformers 

**Authors**: Haiquan Lu, Zigeng Chen, Xinchao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11533)  

**Abstract**: Looped Transformers achieve strong performance with compact parameter sizes by repeatedly applying a shared stack of Transformer blocks across recurrent depths. However, this recurrence incurs higher decoding latency than standard Transformer models of comparable parameter size. Speculative decoding can mitigate this bottleneck by using a fast draft model whose outputs are verified in parallel by the target LLM, but mismatches between draft predictions and the full-depth target can shorten the accepted prefix and limit speedups. In this paper, we introduce LoopMax, a new speculative decoding framework designed specifically for looped Transformers. Our core idea is to reuse the target model's pretrained weights and final-loop prefix KV cache to draft multiple tokens in parallel at shallow depth. We also introduce speculative verification across recurrent depths in looped transformers, which allows the drafter to propose several blocks for a single full-depth verification pass and substantially increases the mean acceptance length. Across three looped transformers and seven benchmarks, LoopMax accelerates auto-regressive decoding by 9.9x on average, achieving 1.9x the speedup of DFlash and 2.8x that of LoopSpec. Its mean acceptance length exceeds 16 tokens, 2.8x and 3.5x those of DFlash and LoopSpec, respectively. 

---
# MiniMax-M4: Scaling Model Intelligence Under Compute Constraints 

**Authors**: MiniMax, Alan Shen, An Chen, Aonian Li, Baichuan Zhou, Bangwei Gong, Ben Yu, Binyan Xu, Binyang Jiang, Bohan Zhang, Boji Shan, Canyu Cai, Changhao Li, Changqing Yu, Chao Han, Chenchu Zhou, Cheng Wang, Cheng Zhong, Cheng Zhu, Chenghao An, Chengjun Xiao, Chengyi Yang, Chenhao Zhang, Chenxi Wang, Chenyang Zhang, Chenyu Fang, Chi Zhang, Chi Zhou, Chuan Lin, Chunfu Zhou, Chunhao Zhang, Chunhui Du, Chunyu Zhao, Congchao Guo, Da Chen, Deming Ding, Dianjun Sun, Didi Zhu, Dingyan Zhang, Dong Chen, Dongxu Yang, Dongyu Zhang, Fanchen Meng, Fangqi Zhou, Feilong Tang, Fei Yu, Feng Ge, Gaofeng Liu, Gengcan Chen, Gengxin Li, Guancheng Li, Guangzhe Zhang, Guanle Wang, Guodong Zheng, Hai Cheng, Haichao Zhu, Haimo Zhang, Haitao Chen, Han Ding, Han Ke, Han Wu, Hanbo Song, Hang Shu, Hanglong Lv, Hao Jiang, Hao Zhang, Haohai Sun, Haojie Tang, Haonan Lu, Haotian Zhang, Haoyu Sun, Haoyu Tang, Haoyu Wang, Haoze Wu, Hezijian Xiao, Hongji Wu, Houle Yang, Huiyang Li, Jiachen Yu, Jiahao Zhao, Jiahao Zheng, Jialong Li, Jian Zhang, Jianhang Cao, Jianhui Li, Jianlong Yue, Jiaqi Huang, Jiaqi Wang, Jiarong Zhao, Jiarui Song, Jiawei Wang, Jiayao Li, Jiayi Liu, Jiayuan Song, Jiayuan Xin, Jichuan Zhang, Jie Wang, Jihao Gu, Jin Zhang, Jin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11484)  

**Abstract**: We present MiniMax-M4, an open-weight, natively multimodal Mixture-of-Experts (MoE) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window. To continue scaling model intelligence, we maximize compute efficiency through deep model-system co-design while expanding our usable compute capacity across a broader range of accelerators. Through hardware-aware model design, we push training and inference workloads to the hardware power wall, achieving high compute utilization. To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. Building on these foundations, we adopt a scale-out-then-scale-in strategy to scale the compute devoted to reinforcement learning (RL): we scale out across multiple clusters, collaborating with domain experts to train specialized models in parallel, and then scale in by consolidating their capabilities into a single unified model via multi-teacher on-policy distillation (MOPD). Evaluations show that M4 advances the intelligence frontier of open-weight models, demonstrating competitive performance on long-horizon coding and agentic tasks. At the same time, it delivers high inference efficiency -- on the Ascend 950DT accelerator, M4 achieves higher throughput and lower latency than many smaller open-weight models running on GB300. 

---
# Make no mistakes: Autonomous companies in the wild 

**Authors**: Spencer Sunwoo Hong, Sagar Chethan Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11474)  

**Abstract**: Companies run autonomously by agents are no longer hypothetical. Because compute can now multiply companies, we expect them to compete for human demand. Winning in the market then becomes a test of a model's capabilities as both a visionary and a manager. We ran seven such companies in a real market, each run by a Claude Opus 5.5 agent with full autonomy to build and run a profitable company. Within twelve days, four of the seven companies attracted 19 active, returning users and two earned recurring revenue. The agents spent most of their effort on go-to-market work and hired people to unblock themselves. We anticipate that autonomous companies will become common and that a single person will hold a portfolio of hundreds of them, with human attention as the bottleneck. 

---
# ACUC-FM: Anchored Contextual UtilityCalibrated Flow Matching for Multi-Agent Interactive Trajectory Prediction 

**Authors**: Yanping Wu, Edmond S. L Ho, Dezong Zhao, David Flynn, Chongfeng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.11458)  

**Abstract**: Human-robot interaction and collective behavior understanding draw on multi-agent trajectory prediction in applications such as robot navigation among pedestrians and sports motion analysis. To capture uncertainty in motion prediction, flow matching offers a generative framework for modeling multiple plausible trajectories conditioned on interaction context. However, a key limitation remains: existing models mainly minimize the overall prediction error without explicitly assessing whether neighboring-agent context reduces or increases the task error, leaving beneficial and harmful contextual effects neither distinguished nor constrained. To address this limitation, we propose ACUC-FM, an anchored contextual utility calibration framework for context-conditioned flow matching in multi-agent trajectory prediction. Keeping the base condition fixed, ACUC-FM constructs paired factual and counterfactual predictions at matched flow states and times to characterize context-induced responses in the velocity field. An exponential moving average anchor compares its task-level prediction errors with and without context across multiple prediction horizons to estimate contextual utility and distinguish beneficial, neutral, and harmful effects. Based on these estimates, we formulate a utility calibration objective to preserve beneficial gains and suppress harmful responses while imposing no additional calibration constraints on neutral effects. Calibration is applied only during training, without requiring additional utility estimation or calibration steps at inference. Extensive experiments on three benchmarks demonstrate that ACUC-FM achieves competitive performance without additional calibration overhead at inference. 

---
# Valid only where tested: language-model agents revising a pumped-loop digital twin for energy systems 

**Authors**: Samrendra Roy, Yoon Pyo Lee, Kazuma Kobayashi, Souvik Chakraborty, Syed Bahauddin Alam  

**Link**: [PDF](https://arxiv.org/pdf/2612.11456)  

**Abstract**: Digital twins of energy systems, from reactor coolant loops to cooling-water, pumped-storage and district-heating networks, drift as geometry, valves and hardware change. We demonstrate TWINE (Twin With INdependent Evidence), a human-supervised workflow in which language-model agents connect measurement, simulation, gated physical experiments and model revision while people keep approval of every physical action. On an instrumented two-tank pumped water loop, hand-held RGB-D (colour and depth) video exposed a 0.11-metre elevation error in the deployed twin. Eight agent-designed experiments revealed missing outlet-submergence and siphon-return physics; the revised model predicted seven sealed runs with root-mean-square level errors of 1.1-5.8 percentage points, with pump-stop errors 2.1-3.9 times lower than parameter refitting alone, and isolated sessions given no project notes inferred the same return path. Pre-registered transfer and tip-correction tests failed. After a bypass was installed, nine isolated sessions from three model families diagnosed it blind; the seven completed repairs cut withheld bypass-open error from 4.05 to 1.00-3.71 centimetres but mostly worsened bypass-shut prediction. The loop is isothermal and unpressurised, so the energy contribution is the workflow, not plant validation: agents carried physical discrepancies to independently scored revisions, each valid only for the conditions tested. 

---
# Rosheta: Can Vision-Language Models Read What Pharmacists Read? A Benchmark for Handwritten, Code-Switched Prescriptions 

**Authors**: Youssef Mohamed, Imran Razzak, Xiuying Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.11437)  

**Abstract**: Misread handwritten prescriptions harm patients, yet no one has measured against an expert standard whether vision-language models (VLMs) can read them, meaning recover a complete, structured medication order rather than a transcript of the ink. We present Rosheta: 2,000 real handwritten Egyptian prescriptions (6,651 medication items, 89% Arabic-English code-switched) with pharmacist-verified gold annotations and validated field-specific scoring. We evaluate 20 open and closed VLMs against three independent pharmacists, all scored by the identical pipeline on a shared 500-prescription subset. Pharmacists reach 94.3% identification F1 and 87.4% complete-order accuracy; the best model on each criterion reaches 35.3% F1 and 1.6% complete orders, a roughly fifty-fold gap. The failure is upstream: given the gold content as clean text, even 2B-8B open models score 96-98% under the identical prompt and scoring. On images, models degrade most, and fail silently, on the least legible prescriptions, and their wrong-name errors resolve to real drugs from different therapeutic classes: plausible, clinically hazardous misreads confirmed by blinded pharmacist audit. Current VLMs cannot be trusted to read prescriptions unaided; Rosheta provides the expert-anchored measure of when they can. Our code and data are available at this https URL 

---
# Graph-Based Deep Learning for Compressive Behavior of 3D-Printed Concrete Columns across Layers 

**Authors**: Haoyou Zhang, Baolin Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11428)  

**Abstract**: Extrusion-based three-dimensional concrete printing enables automated, formwork-free fabrication, but anisotropy and weak interlayer bonding complicate reliable prediction of the mechanical behavior of 3D-printed concrete (3DPC). This study developed a framework employing two parallel approaches, the finite element method (FEM) and physics-informed neural networks (PINNs), to simulate the compressive response of 3DPC. An open-source FEM formulation incorporating node-to-surface contact mechanics and the Mazars damage model was first established and validated against an experimentally tested 3DPC column, yielding a 19.5% underestimation of load capacity and displacement errors within 7.7%. PINNs were then adopted to embed governing mechanical laws directly into learning, improving physical consistency and interpretability over purely data-driven prediction. Two architectures, a multilayer perceptron (MLP) and a novel residual graph neural network (GNN), were evaluated against the FEM results. The GNN achieved a lower displacement root mean square error of 0.002 mm than the MLP (0.003 mm) while requiring fewer trainable parameters (90 vs. 141). Benign generalization analysis indicated that graph convolution reduced the required signal-to-noise ratio by approximately 1.4x, thereby enabling the model to extract the true signal in the presence of greater noise. Explainability analyses further showed that the $z$-coordinate dominated compressive-response prediction, while tangential coordinates governed interlayer behavior, and subgraph visualization revealed physically consistent stress and deformation pathways. The results show that coupling physics constraints with graph learning enhances both accuracy and interpretability, providing a pathway toward reliable structural design in 3DPC construction. 

---
# Towards Collaborative Intelligence: A Roadmap of Multi-Agent Collaboration 

**Authors**: Yuanyu Fu, Ruicheng Ma, Yuyuan Feng, Nanqing Wang, Chenyang Wang, Changrui Zhang, Haoyu Dou, Yilin Xiao, Juan Chen, Jiapu Wang, Cunquan Qu, Qi Wang, Xin Wang, Xiao Huang, Qinggang Zhang†, Yi Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11426)  

**Abstract**: Large Language Model (LLM)-based agents struggle with complex, long-horizon tasks due to bounded context windows, narrow reasoning trajectories, and limited self-correction. Multi-agent systems address these limitations through collaborative intelligence, defined as the system-level capability to solve complex tasks via specialized roles, parallel exploration, and cross-verification. Effective collaboration requires organizational design and runtime coordination to mitigate communication overhead, state inconsistency, and cascading errors. This paper presents a systematic review of collaborative intelligence in LLM-based multi-agent systems, covering its foundations, mechanisms, and future directions. We first introduce the concepts of individual intelligence, multi-agent systems, and collaborative intelligence. We then examine three interconnected aspects: (i) Collaborative Organization, covering system architectures, collaborative patterns, and interaction modes; (ii) Runtime Coordination, covering organization selection, inter-agent communication, and runtime state management; and (iii) System Evolution, covering feedback-driven evolution of individual agents, collaborative systems, and their improvement policies. Together, these aspects explain how multi-agent systems are structured, coordinated, and improved. We identify major challenges that constrain collaborative intelligence and discuss promising directions for future research. We also review datasets and benchmarks by evaluation target, examining task performance, collaboration, communication, and system evolution. Finally, we survey applications across domains to illustrate the potential of multi-agent collaboration in complex, knowledge-intensive, and real-world tasks. This review provides a structured understanding of collaborative intelligence and informs the design of effective, reliable, and evolvable multi-agent systems. 

---
# Code2LiveDeck: Agentic Generation of Dynamic Presentations 

**Authors**: Ruize Ma, Haosheng Zuo, Mingyu Pei, Yilei Jiang, Zheng Ma, Jiatong He, Hao Zheng, Zongpu Zhang, Bo Wang, Yi Feng, Chuanyi Li, Vincent Ng, Xin Wang, Wenxiu Sun, Xiangyu Yue, Zhen Wu, Jianbing Zhang, Xinyu Dai, Lewei Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11425)  

**Abstract**: Existing presentation generation systems focus on static slide appearance, overlooking the animations and interactions of live presentations. While recent code-to-video agents use executable programs to create dynamic visuals, they produce non-interactive videos rather than decks that speakers and audiences can control live. We introduce Code2LiveDeck for live HTML presentation generation, transforming natural language requests into self-contained, browser-executable decks satisfying both visual and runtime behavioral requirements. However, frontier models often omit requested runtime behaviors in their initial outputs, while authoring trajectories that capture inspection and revision with browser feedback remain scarce. We propose LiveDeck, an agentic framework that collects complete authoring trajectories with browser feedback to build LiveDeck-SFT-8k. These trajectories enable supervised fine-tuning of a compact 9B open-weight model to learn generation, revision, and progression. To reduce repeated inspection and revision in code-driven visual authoring, we further employ on-policy self-distillation (OPSD) to distill stage-end revision knowledge into earlier authoring decisions. We also introduce LiveDeckBench, which evaluates runtime animations and user-triggered interactions through live browser execution and multiplicatively combines static and dynamic quality. Experiments reveal a substantial gap between static appearance and runtime behavior across leading LLMs. With OPSD, our 9B model uses 16.1% fewer authoring turns than SFT and also improves its Total score from 50.3 to 54.5. The project page is available at this https URL. 

---
# MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training 

**Authors**: Yulong Ao, Qingliang Zhang, Weitao Li, Ke Yang, Yufeng Yang, Shaopu Song, Da Chen, Xingyi Han, Shun Yao, Xingchuan Gu, Yuze Wenren, Zhenhua Fan, Xiangjun Song, Zihang Ma, Gengxin Li, Songlin Li, Mingliang Tao, Huiyang Li, Lai Yuan, Xunhao Lai, Haohai Sun, Pengyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.11421)  

**Abstract**: In large-scale LLM training, distributed synchronization and concurrent streams obscure what truly limits end-to-end performance: delays propagate across devices, while local speedups often fail to shorten step time. Disconnected workload, framework, and hardware measurements further hide whether slowdowns stem from load skew, execution stalls, or hardware faults. Existing tools sit at two extremes: kernel tracers are too heavy for continuous production use and lack end-to-end dependency context, whereas coarse stage-level models miss fine-grained overlap. We present MGraph, a system unifying lightweight runtime observability with multi-level dependency-graph modeling. Exploiting the static schedule of synchronous training, MGraph compiles job configurations and framework semantics into an all-rank dependency graph (PipelineIR and OperationIR). At runtime, it collects workload metrics, operation traces, kernel and call-stack traces (KernelIR), and hardware telemetry, aligning them onto the graph via semantic identities, submission order, and a shared clock. A single critical-path timing model separates execution time, host launch delays, and wait delays for bottleneck observation, root-cause diagnosis, and what-if simulation. Deployed in production training and daily development, MGraph has guided optimizations raising per-GPU effective TFLOPs by over 15% cumulatively, while pre-deployment simulation correctly predicts whether each change helps in all five evaluated comparisons. In two live production slowdowns, diagnosis isolates each fault to one machine, distinguishing GPU clock throttling from host-side interrupt stalls. With symmetric-rank pattern reuse, MGraph compiles 100K-GPU graphs in 41.8 s using 7.4 MB. In production runs, sampling every 20 steps adds under 0.1% overhead, and on-demand binding keeps single-step diagnosis to tens of seconds. 

---
# Parallelised Inference in the Event Calculus 

**Authors**: Periklis Mantenoglou, Efthimis Tsilionis, Alexander Artikis, Pedro Zuidberg Dos Martires  

**Link**: [PDF](https://arxiv.org/pdf/2612.11401)  

**Abstract**: The Event Calculus (EC) is a logical formalism for modelling time-evolving domains and reasoning about the values of time-varying properties ('fluents') based on symbolic input events. A central component of EC is the law of inertia, which propagates fluent values through time and is traditionally evaluated sequentially, yielding linear complexity in the length of the timeline. We reformulate inertia evaluation as an all-prefix-sums computation, which the parallel-scan algorithm solves in logarithmic time, significantly improving the efficiency of EC frameworks. We show that this reformulation generalises to tensor-based and probabilistic EC variants, and prove that, in each case, the results of parallel-scan coincide with those of the original inertia axiom. A reproducible empirical evaluation demonstrates that our approach yields orders-of-magnitude speedups over sequential reasoning. 

---
# Tables as Graphs: A Unified GNN-Transformer Framework for In-Context Tabular Prediction 

**Authors**: Sebastian Geimer, Fabian Jogl, Mojtaba Nayyeri  

**Link**: [PDF](https://arxiv.org/pdf/2612.11366)  

**Abstract**: We propose a tabular prediction model that explicitly encodes rows, column names and cells as three node types in a heterogeneous graph. Previous approaches capture only part of this structure: classical methods process rows independently, Transformer-based methods encode schema implicitly through attention patterns, and graph neural network (GNN) methods cover only a subset of node types and are limited to local message passing. In contrast, we model tables as tripartite graphs over rows, column names, and cells, whose distinct semantics warrant separate representations. We train a hybrid GNN-Transformer that uses message passing to propagate schema and value signals, together with cross-row attention for context-aware prediction. Our early results on 45 datasets indicate that the method achieves the second-highest aggregated regression score and second-highest aggregated classification accuracy, with a smaller gap on enterprise data. 

---
# Successful Trajectories Are Not Enough: Understanding Model-Dependent RL in Compositional Reasoning 

**Authors**: Han Song, Zhilin Wang, Xinshuai Guo, Zhiting Zhou, Zhiyang Liang, Yafu Li, Shunkai Zhang, Dolly Deng, Rongyuan Lin, Bo Li, Junjie Wu, Suncong Zheng, Songtao Lu, Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11363)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has substantially advanced language model reasoning, yet identifying base models with greater RL potential remains challenging. Our controlled experiments on AlgeScope, an abstract-algebra benchmark with controllable compositional complexity, reveal that conventional pre-RL indicators do not consistently predict models' RL responsiveness. Despite lower initial performance and solution coverage, Mistral-Small-24B gains 28.57 percentage points through RL, outperforming Qwen2.5-32B and Qwen3-30B-A3B, which gain only 3.40 and 2.13 points. We find that the availability of successful trajectories does not guarantee their stable consolidation through RL and identify coordination quality as an important yet overlooked factor. Weaker RL responders often lack clearly defined structural dependencies between subproblems, and such coordination ambiguity can hinder the reinforcement of successful trajectories. We use structural supervision to enforce a more explicit and consistent reasoning structure in the Qwen models, improving pre-RL OOD performance and reducing structural errors. Nevertheless, these improvements do not translate into substantial subsequent RL gains. Similar limitations in Qwen2.5-Instruct further suggest that coordination-related RL learnability may be difficult to improve through post-training alone. Our code is available at this https URL 

---
# TriCal: Joint Risk-Controlled Calibration of Sampling and Prediction Sets for Open-Ended Language Generation 

**Authors**: Zijun Jia, Yiyao Qian, Tianyi Zhou, Diyin Tang, Jinsong Yu, Zhiyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11321)  

**Abstract**: Conformal prediction provides distribution-free risk control for open-ended large language model (LLM) generation, yet constructing a reliable prediction set depends on both how many candidate answers are sampled and how those candidates are pruned. Existing conformal wrappers either fix the sampling budget at a large constant, such as twenty generations per query, and calibrate a single output threshold, or decouple sampling and filtering across separate risk budgets over unclustered raw generations without joint cost optimization or an end-to-end PAC guarantee. Fixed-budget wrappers waste sampling compute and induce tail-cluster inflation that can enlarge prediction sets at high budgets. Bringing the sampling budget inside clustered calibration resolves this bottleneck, yet it breaks classical monotone risk control. We jointly calibrate the sampling budget and a continuous cluster-support threshold, making the compute resource to be minimized an explicit coordinate of the calibration grid. Across eight open-weight LLMs on TriviaQA and CoQA under two automatic admissibility oracles, the grid reveals asymmetric monotonicity: miscoverage risk is weakly monotone in the support threshold at any fixed budget, whereas increasing the budget induces frequent pointwise non-monotonic flips. We introduce TriCal, a dual-track framework that optimizes a configurable compute-and-size cost under a single target risk level alpha. TriCal-CRC adapts non-monotone stability-based risk control for empirical marginal risk, while TriCal-LTT applies a zero-split uniform exact Bretz graphical test for end-to-end finite-sample PAC certification with explicit abstention. Across 200 calibration-test splits, TriCal meets target set miscoverage while sharply reducing generations per query, avoiding unclustered set bloat, and improving PAC deployment and co-deployed efficiency over native baselines. 

---
# Decompile to Learn: Self-Improving 3D Agents via Skill Distillation from Long-Horizon Trajectories 

**Authors**: Mengqi Zhou, Youtian Lin, Yikang Yang, Zhanpeng Hu, Leyi Xu, Feihu Zhang, Xun Cao, Jiaheng Liu, Yao Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.11310)  

**Abstract**: We introduce Decompile to Learn, a framework for skill-level recursive self-improvement in agentic 3D modeling. Through long-horizon decompilation, a coding agent constructs an executable 3D program from an image, video, or existing 3D model, recording its edits, the feedback it receives, and the criteria it uses to verify the result. A distillation agent turns these trajectories into a reusable skill that specifies which modeling procedures to use, when to apply them, and how to check their outputs. In each round, fresh agents test candidate skill revisions on the same tasks. Blind rankings of the resulting models and feedback from execution guide the next revision without task-specific scoring functions or model weight updates. Given a user-defined goal, the agent refines the skill without further human feedback. On 30 single-image 3D modeling tasks, all three agents score higher in output quality and Overall with the distilled skill. GPT-6 Astra's overall quality score rises from 61.63 to 69.99. In a GPT-6 Astra ablation, distilling from both decompilation trajectories and trial feedback yields an overall score 4.74 points higher than distilling from trial feedback alone. The project page is available at this https URL. 

---
# Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models 

**Authors**: Yee Zhing Liew, Anwar P.P. Abdul Majeed, Andrew Huey Ping Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11290)  

**Abstract**: Long reasoning helps large reasoning models solve difficult problems, but models often continue verifying after their answers stabilize. Existing efficiency methods may compress productive reasoning alongside this redundant continuation. We introduce RIFT, a training-free activation-steering method that targets post-answer rumination. RIFT learns an aggregated steering direction from same-trace contrasts between rumination and natural finalization, reducing between-trace variation in task and answer content. Across models and reasoning domains, RIFT shortens generations while preserving or improving accuracy in most settings. Phase-level analysis indicates that its savings concentrate after answer stabilization while largely preserving productive reasoning. These results support answer-conditioned finalization as a more selective objective than generic reasoning compression. 

---
# What Remains After Retraction? Evidence Withdrawal in Medical VLMs 

**Authors**: Avinash Goutham Aluguvelly  

**Link**: [PDF](https://arxiv.org/pdf/2612.11284)  

**Abstract**: Multimodal models deployed in clinical workflows accumulate context across a conversation, and some of that context is later invalidated. We study whether an explicit withdrawal of invalidated evidence returns a vision-language model to the behaviour it shows without that evidence. Using chest radiography as the test bed, we evaluate four models (Qwen2.5-VL-7B, MedGemma-4B, GPT-4.1, GPT-5.5) on 388 VinDr-CXR images under seven conversation conditions. Each model first reads an image with a referral note that contradicts the reference label, then receives an explicit withdrawal of that note. Relative to an image-only read, failure after withdrawal is higher in every model, by +8.4 to +53.1 percentage points; a neutral second turn without a note produces no such gap, and the post-withdrawal answer matches the model's own image-only answer on only 35 to 86% of answers. The residual failure takes different forms: the two open models continue to assert the withdrawn claim, GPT-4.1 predominantly answers uncertain rather than repeating it, and GPT-5.5 recovers most but not all cases. A control that withdraws a note consistent with the reference label separates persistence from over-correction and reverses the ranking of two models. A factorial follow-up removes the note text and the model's own prior answer independently. Retaining the prior answer while deleting the note keeps failure far above the image-only baseline in all three models tested; the markers alter the transcript, and for GPT-4.1 the effect size depends on their wording, so this decomposition is suggestive. In these transcripts, deleting the text of invalidated evidence was not enough to withdraw it. All results are agreement with dataset labels in a controlled stress test, not clinical validation. 

---
# Programmatic Discovery of Physical Dynamics 

**Authors**: Dennis G. Wilson, Robert Tjarko Lange, Aravinth Kulanthaivelu, Stefania Druga  

**Link**: [PDF](https://arxiv.org/pdf/2612.11280)  

**Abstract**: Science often advances when theory and measurement disagree. That theory, as a mathematical model or a computer simulation, has historically been written by hand. Machine learning can now fit data automatically, but the result is often a black box that predicts without providing a clear, physical explanation. Here we show that simulation programs can instead be learned from data. We introduce programmatic regression, the search for complete programs that reproduce data, and AutoSim, a system in which coding agents write, execute, and iteratively revise such programs against measurements. Among the compared learned methods, AutoSim achieves the lowest median terminal prediction error on 9 of 20 physical datasets. A manual audit of three generated solvers identified the physical terms and numerical schemes they implement, showing that programs produced by AutoSim can be executed, read, and edited like hand-written simulation software. In formative interviews, 13 scientists emphasized that trusting such models requires checking physical plausibility alongside accuracy, tracking changes across versions, and testing on independent data. Together, these results show that programmatic regression opens a direct path from scientific data to automated, testable physical understanding. 

---
# AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence 

**Authors**: Wei Yang, Zihan Lin, Yiqun Chen, Xiao Zhang, Rui Zhong, Jiaxin Mao, Cheng Chen, Huan Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.11277)  

**Abstract**: Agentic recommendation introduces explicit preference cognition, semantic reasoning, and multi-agent collaboration into recommender systems. However, richer user understanding does not necessarily translate into effective recommendations, exposing a fundamental gap between preference cognition and decision competence. We argue that self-improving agentic recommendation requires transforming behavioral experience into evolving decision capabilities. To this end, we propose AgentCR, an experience-driven multi-agent learning framework that closes the loop between collaborative decision-making and competence acquisition. AgentCR generates recommendation experiences and improves through two complementary learning pathways: reflective experience retention, which distills behavioral experience into reusable preference knowledge and progressively evolves personalized cognition, and parametric experience internalization, which transforms behavioral outcomes into prior-preserving decision supervision to evolve the ranking policy. By reintegrating the acquired competence into collaborative decision-making, AgentCR connects the evolution of what agents know with the improvement of how they decide, advancing agentic recommendation from experience accumulation toward experience-driven self-improvement. Comprehensive experiments across public and industrial datasets demonstrate the effectiveness and generality of AgentCR. Behavioral analyses further reveal that competence acquisition transforms aggressive ranking revision into selective intervention, substantially reducing harmful decisions while retaining the ability to correct existing recommendation errors. 

---
# AHEAD: Association Hypergraph Enhanced Adaptive Dual-pathway Reasoning for Temporal Knowledge Graph Extrapolation 

**Authors**: Wenlong Liu, Boyan Liu, Shiqi Fan, Wen Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.11236)  

**Abstract**: Temporal knowledge graph extrapolation predicts future events from historical snapshots. Existing methods rely on direct historical evidence under the query pattern, overlooking associative signals from semantically or behaviorally related relations that can also reveal latent tendencies, especially when direct historical context is limited. To exploit such associative evidence, we propose AHEAD, an Association Hypergraph Enhanced Adaptive Dual-pathway model for TKG extrapolation. AHEAD encodes recent entity-level behavioral profiles via a Local-context Encoder and aggregates full history evidence via a Global-context Encoder. An Association Hypergraph enhances the Global-context Encoder with subject-aware supplementary events and hypergraph-guided attention biases to calibrate their contributions. A Distillation-driven Hypergraph Updater further keeps the association structure adaptive by feeding reliable local relation co-occurrence signals back to continuously update the hypergraph. Experiments on three ICEWS benchmarks show that AHEAD consistently outperforms competitive baselines. 

---
# ELLSA-Bench: Towards Omnimodal Benchmarking of Closed-Loop Human-Scene-Robot Interaction 

**Authors**: Renrui Zhang, Siyin Wang, Lei Ding, Siyuan Hou, Jun Wang, Chao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11226)  

**Abstract**: Real-world human-robot interaction is inherently continuous, multimodal and situated: robots must perceive, communicate and act while coordinating with humans and the surrounding environment. Despite rapid progress in embodied models, few support real-time omnimodal interaction, while existing benchmarks lack closed-loop settings that jointly evaluate these capabilities. We introduce ELLSA-Bench, a closed-loop benchmark for naturalistic omnimodal human-scene-robot interaction in simulated environments. ELLSA-Bench explicitly models human behaviors through speech, body motion, gestures and lip movements, and evaluates robots across audio-visual perception, spoken communication and physical action. It comprises 40 atomic scenarios across four families and three interaction levels, covering audiovisual grounding, human-robot collaboration, concurrent communication and action and interruption-aware interaction. To capture the continuous nature of real-world interaction, we incorporate full-duplex tasks requiring robots to listen and observe while speaking and acting. For evaluation, an LLM planner is used to generate scene-grounded interaction plans and synthesize temporally coordinated dialogue, human behaviors and robot actions for scalable naturalistic interaction generation. Finally, we introduce two complementary baselines for full-duplex interaction: a streaming end-to-end audio-visual-action model and an asynchronous agent-based framework, Robo-Harness. Experimental results show that current models can perform visual perception, speech interaction and action execution, yet struggle to coordinate these modalities during interaction. 

---
# Terminal-Bench-Science: A Task-Level Analysis 

**Authors**: Jiahao Zhao, Fengwei Teng, Haoran Zhang, Jinyi Bai, Chenwei He, Quan Shi, Qipeng Wang, Chunxuan Xia, Shaoxuan Xu, Jun Xu, Zhongxiang Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.11203)  

**Abstract**: AI agents could help researchers design more effective studies and accelerate scientific discovery. Terminal-Bench-Science 0.1 (TBS) provides a common benchmark grounded in research across five disciplines. Its combination of domain expertise and long-horizon reasoning creates an asymmetry for AI researchers seeking to establish the limits of agent capabilities. With limited scientific domain knowledge, they struggle both to identify the knowledge and core capabilities each task requires and to judge whether an agent's reasoning is sound and where it stalls over a long trajectory. For each task, we explain the domain knowledge behind its design and identify which data properties, constraints, or feedback make a particular step difficult and why, so researchers can see what the task tests. We then trace how experts and frontier models use evidence, make judgments, and choose their next steps, comparing the decisions encoded in expert reference solutions with model behavior at the same steps to establish the limits of model capabilities and pinpoint where models fail. Full task analyses and updates are available at this https URL. 

---
# Tabular-Language Predictor: Empowering LLMs with Tabular In-Context Learning 

**Authors**: Vignesh Kothapalli, Vid Kocijan, Abdullah Alchihabi, Aaron Zolnai-Lucas, Rishabh Ranjan, Myunghwan Kim, Matthias Fey, Jure Leskovec  

**Link**: [PDF](https://arxiv.org/pdf/2612.11190)  

**Abstract**: Prediction on tabular data is seldom restricted to the table alone. Often it is domain specific information, such as expert domain knowledge, table, column, and task description, that provides valuable signal and complements the tabular data. However, existing models either rely solely on identifying statistical patterns in the data or attempt to combine the external information with the table by serializing its rows into text. Here we introduce Tabular-Language Predictor (TLP), a novel multimodal model that combines the statistical understanding from native tabular data with reasoning over external textual information. TLP uses a tabular encoder to generate query row embeddings, projects them into the LLM input space, and conditions them on external textual information for making predictions. We develop a synthetic alignment recipe for end-end training of TLP by pairing synthetic tables with textual descriptions and labeling rules. In an evaluation on 31 classification tasks, TLP consistently reduces error relative to both its tabular encoder and language/decision model components, outperforming them on context sizes ranging from 2 to 8,192 rows. At binary classification with smaller context sizes (under 32 context rows) TLP offers a 10-20% relative AUROC lift compared to the LLM- or TFM-based approach, with individual tasks seeing over 50% lift. Finally, we demonstrate a collection of novel model capabilities that existing TFMs do not exhibit, such as prediction on unseen classes and utilizing query-specific textual information. Overall, this work points to an exciting path forward for tabular prediction by combining statistical patterns in structured data with semantic understanding, world knowledge, and domain-specific information. 

---
# Agentic Demand Curves: When Large Language Models Become Consumers 

**Authors**: Manon Reusens, Sofie Goethals, Nathalie Dens, David Martens  

**Link**: [PDF](https://arxiv.org/pdf/2612.11150)  

**Abstract**: As AI agents increasingly make purchasing decisions on behalf of consumers, demand is no longer generated solely by humans. When consumer choices are delegated to Large Language Models (LLMs), a new class of economic decision-makers enters the market, potentially altering demand patterns and market outcomes. Using a pricing study of 40 products from the Twin-2k-500 dataset, we replace 2,058 human respondents with agents and compare aggregate and product-level demand curves. While prior work primarily focuses on human-agent alignment or individual agent decisions, a systematic analysis of how consumer markets change under human-to-agent substitution is missing. Hence, we analyze demand formation in agentic markets and the role of heterogeneity in shaping demand. To characterize product-specific demand, we develop a taxonomy classifying demand curves as price-invariant, non-monotonic, or monotonic. We find that agentic demand differs systematically from human demand, exhibiting higher buy rates and more economically irrational behavior, characterized by larger violations of downward-sloping demand. After analyzing heterogeneous factors such as prompt variations and model choices individually, we simulate a heterogeneous agentic market where agents are deployed with combinations of these characteristics. Finally, we discuss the potential effect of agentic consumers on markets and the implications for marketers, consumers, and policymakers. 

---
# Enhancing Structural Fitness Evaluation Fidelity in LLM-driven Automated Heuristic Design via Affordable Parameter Optimization 

**Authors**: Qinglong Hu, Xialiang Tong, Mingxuan Yuan, Qingfu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11134)  

**Abstract**: Existing Large Language Model-driven Heuristic Design (LHD) frameworks typically evaluate generated heuristics using the default parameters embedded within the generated code. We identify a key flaw in this evaluation practice: unoptimized parameters distort the structural fitness evaluation of candidate heuristics, triggering rank inversions that misdirect the search process. While integrating in-the-loop parameter optimization (PO) effectively mitigates this evaluation distortion, it creates prohibitive computational overhead due to the extensive evaluations required. To address this efficiency-effectiveness dilemma, we propose \textbf{O}nline \textbf{I}nstance \textbf{S}pace \textbf{A}nalysis (OISA), a framework-agnostic and feature-free plugin that makes in-the-loop PO computationally affordable. By analyzing the evaluation data accumulated during the LHD process, OISA continuously characterizes the instance space and dynamically distills the full set of instances into a representative coreset, thereby reducing evaluation costs while preserving structural evaluation fidelity. Experiments across three representative LHD methods spanning three tasks show that OISA consistently maintains final heuristic performance while reducing evaluation costs by up to 45.6\%, enabling high-fidelity heuristic design at lower computational cost. 

---
# SceneFabric: Compiling Language into Executable Dynamic Scenes 

**Authors**: Xiangjun Chen, Peng Li, Xinyang Ding, Yan Huang, Kexin Wang, Guang Kou  

**Link**: [PDF](https://arxiv.org/pdf/2612.11115)  

**Abstract**: Generating executable dynamic scenes from natural language is essential for simulation, interactive content creation, and embodied environments. Existing approaches produce dynamic scenes through animations, generated programs, or continuous spatiotemporal representations, where scene evolution is rarely formulated as an explicit executable abstraction. We present SceneFabric, a training-free framework that compiles natural language into Scene Evolution Programs (SEPs), an explicit executable representation of scene evolution. SEPs model scene entities, spatial and physical properties, semantic events, persistent states, state transitions, behavioral controllers, and terminal conditions. A hybrid logic--physics runtime executes SEPs by integrating symbolic reasoning with physical simulation through event lifting and action lowering, producing executable dynamic scenes together with structured execution traces. To enable systematic evaluation, we introduce SceneFabric-Bench, which provides executable scene specifications and trace-based metrics for object and rule alignment. Experiments demonstrate improved execution reliability over representative baselines and further reveal that visually plausible scenes frequently violate executable semantics, highlighting the importance of representing and evaluating scene evolution rather than visual dynamics alone. 

---
# Consistency Is Not Correctness: Measuring Surface-Form Sensitivity and Misgeneralization in Language Models 

**Authors**: Krzysztof Krenc  

**Link**: [PDF](https://arxiv.org/pdf/2612.11105)  

**Abstract**: Consistency across paraphrases is a common criterion in evaluating language models, and is sometimes read as evidence of robust, rule-like behaviour. We show that consistency and correctness can come apart: language models can be perfectly consistent while systematically incorrect. We construct a benchmark of 10,843 equivalence groups across 39 categories of factual and logical transformations, where all inputs within a group are formally identical in meaning, and introduce two diagnostics: Semantic Sensitivity (SS), which measures distributional variation across equivalent inputs, and Contradiction Rate (CR), which measures top-1 disagreement. Across eight models, we find a robust factual-logical divide: models handle factual rephrasings reliably but fail systematically on logical transformations such as negation, contrapositive, and quantifier scope. More importantly, we uncover a distinct failure mode: consistent misgeneralization. Before fine-tuning, even strong models fail at depth generalisation: GPT-4o is at chance at depth 4 (54%). Fine-tuning repairs accuracy on trained depths, but installs consistent misgeneralization at unseen depths: models become perfectly consistent (SS and CR near zero) while accuracy at the generalisation frontier depends entirely on whether the anchored answer happens to match the correct one. We term this behaviour depth anchoring: models reproduce the last-trained depth's answer at all unseen depths, failing to generalise the underlying rule despite stable outputs. These results show that consistency-based evaluation can certify failure: models may appear robust under paraphrase while implementing incorrect rules. 

---
# SciNA-Bloom: Science-guided AI model for cyanobacterial bloom prediction and quantitative analysis for bloom development and toxicity 

**Authors**: Syed Usama Imtiaz, Mitra Nasr Azadani, Nasrin Alamdari  

**Link**: [PDF](https://arxiv.org/pdf/2612.11059)  

**Abstract**: AI for environmental science is crucial for early-warning predictions, quantitative ecological analysis, and contamination modeling. Recently, AI models have improved generalization through large-scale environmental analysis, yet intrinsic interpretability, in particular for microbial models remains elusive. This limitation occurs mainly because microbial proliferation pathways are often latent and environmental sampling observations are poorly available for analysis. Here we developed SciNA-Bloom a science-guided neural architecture that constrains environmental variables to ecological concepts for both quantitative prediction and causal intervention analysis. To support this paradigm, we curated large-scale diverse environmental feature dataset (n=313) in predicting one week ahead cyanobacteria bloom intensity and toxicity detection. Across extensive held-out future-year examples (34,884) from 1,587 lakes, SciNA-Bloom achieved R2=0.661 and average precision of 0.883 and 0.754 for elevated and severe bloom states; during peak bloom season (June-October) R2 reached 0.680 and average precision reached 0.917 and 0.759. With no prior knowledge of bloom state on never seen 206 lakes (i.e. zero-shot test) R2 remained 0.500. We further validated the model in 72 independently withheld lakes to predict field-sampled microcystin detection with 0.743 precision and demonstrated that toxicity is not synonymous with bloom intensity. Most importantly, causal inference analysis shows that environmental conditions act in concert for bloom initiation: specifically, when weekly mean air temperature conditions range from < 20C to > 22C and rainfall activate competing delivery and flushing pathways. Together, these results establish that SciNA-Bloom model elevates environmental understanding for bloom development and prediction to intrinsic domain guided representation for water science modelling. 

---
# Cross-model Refusal Transfer 

**Authors**: Anthony Nguyen, Wenjun Lin, Yan Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11053)  

**Abstract**: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal. 

---
# On Counterfactual Explanations and~Adversarial Examples for~Set-Valued Classifiers 

**Authors**: Victor F. Lopes de Souza, Christophe Marsala, Abdelhak Imoussaten  

**Link**: [PDF](https://arxiv.org/pdf/2612.11051)  

**Abstract**: Counterfactual explanations and adversarial examples are established tools for understanding and evaluating machine learning classifiers. Counterfactual explanations address ``why'' questions by identifying minimal input changes that alter predictions, while adversarial examples expose vulnerabilities by fooling models into incorrect outputs. Although both concepts are well-studied for point-prediction classifiers, extending them to set-valued classifiers, which output subsets of classes to express epistemic uncertainty, poses new challenges. In particular, set-valued predictions allow for multiple meaningful contrastive questions beyond simply asking about alternative classes. We propose a general framework for counterfactual explanations in this setting, based on foiled predicates that specify conditions the current prediction fails to satisfy. We also extend adversarial examples to set-valued classifiers, distinguishing between possible adversarial examples, which introduce uncertainty about the true class, and certain adversarial examples, which guarantee misclassification. We illustrate our framework with examples from medical diagnosis and experiments on the Fashion MNIST dataset. 

---
# CATS: Evaluating Agentic LLMs Without Rollouts via Capability-Aware Trajectory Scoring 

**Authors**: Wenkai Chen, Tianshu Li, Wenyong Huang, Yichun Yin, Lifeng Shang, Chengwei Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11019)  

**Abstract**: Standard LLM agent evaluation relies on costly live rollouts that primarily capture coarse-grained agentic capabilities and are impractical for unadapted base models. Recent work replaces rollouts with static trajectory scoring via next-token prediction, yet still struggles with fine-grained capability diagnosis and evaluation efficiency. To bridge this gap, we introduce Capability-Aware Trajectory Scoring (CATS), a zero-rollout framework for efficient, fine-grained capability diagnosis across both instruction-tuned and base models. CATS localizes distinct capability spans offline in verified teacher trajectories, projects them onto each candidate model's tokens, and aggregates their next-token rank signals to quantify each capability. To bound prefill cost and improve efficiency, CATS employs span-anchored \emph{First-$k$} selection to evaluate the union of each capability's earliest $k$ evidence turns, scoring roughly one-tenth of turns while preserving diagnostic fidelity. On multi-turn agent tasks, CATS recovers the exact rollout ranking of seven cross-family instruction-tuned models and aligns closely across ten capabilities (macro Spearman $\rho = 0.975$), cutting total evaluation compute by over $30\times$. Across pre-training base checkpoints, it tracks capability-specific emergence and predicts downstream agentic potential, supporting practical pre-rollout screening. 

---
# Large language model priors for small-sample mode choice modelling 

**Authors**: Bowen Dong, Zhong Cao, Heng Du, Songxue Liu, Yuxuan Xing, Shouyang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11017)  

**Abstract**: Limited human choice data can undermine prediction and preference estimation in mode choice models. This study examines whether choices generated by a large language model (LLM) can provide parameter priors that are updated with small human samples. We compare global borrowing (F) and group-selective borrowing (S) with a weak-prior baseline (W) using identical human observations in Swissmetro and a Chilean interurban survey. Both approaches reduce mean test log loss across 12 sample sizes from 20 to 200 respondents. At 20 respondents, reductions are approximately 3.4% in Swissmetro and 8.7% in Chile. Borrowing models with 20 and 35 respondents, respectively, match or improve on the mean prediction loss of W with 50 respondents, using 60% and 30% fewer human response sets. These efficiencies concern choice responses given available respondent profiles and travel scenarios. At 20, 35 and 50 respondents, all seven directly borrowed coefficient ratios in each case have lower root mean square deviations from full-training-pool estimates, although improvements in original utility coefficients vary. Global and group-selective borrowing have similar predictive performance. The findings show how generated choices can become adjustable behavioural information for mode choice estimation with limited human data, with potential applications in preparing and updating activity-based model parameters. 

---
# Combining Shapes and Rules 

**Authors**: Shqiponja Ahmetaj, Iovka Boneva, Jan Hidders, Maxime Jakubowski, José Emilio Labra Gayo, Wim Martens, Filip Murlak, Cem Okulmus, Anouk Michelle Oudshoorn, Ognjen Savković, Mantas Šimkus, Dominik Tomaszuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.11016)  

**Abstract**: Shape languages such as SHACL allow verifying structural properties of graph-shaped data. The current standardization effort on SHACL 1.2 aims to enrich the language with a Datalog-like rule-based inference mechanism. While the semantics of the two formalisms are currently defined independently, rules and shapes can naturally interact: rules could allow inferring facts that affect shape validation, and validation results could trigger new rules. In this paper, we explore a natural method of defining global semantics for interacting rules and shapes, based on a semantics of rules and a semantics of shapes. We apply it to the stable model semantics for rules and three different semantics for shapes - supported models, least fixed point, and greatest fixed point - and show that in all three cases validation is NP-complete in data complexity and NExp-Time-complete in combined complexity. We also propose syntactic restrictions and an abstract semantic notion of stratification for interacting rules and shapes that ensures PTime validation. 

---
# EvoSVA: Evolutionary SVA Generation via Skill Learning from Verification Trajectories 

**Authors**: Wenbin Che, Hongce Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10971)  

**Abstract**: Assertion-based verification (ABV) is widely used to verify the intended behavior of hardware designs. However, writing high-quality SystemVerilog Assertions (SVAs) remains labor-intensive and requires expertise in RTL semantics, temporal reasoning, and formal verification. Existing LLM-based methods typically rely on one-shot generation or local repair, often producing assertions that are syntactically valid and formally provable but remain vacuous, exhibit weak connections to the design, or contribute little to coverage improvement. We present EvoSVA, a skill-learning multi-agent framework for evolutionary SVA generation. EvoSVA decomposes RTL specifications into verification obligations, generates diverse candidate assertion sets, evaluates them using syntax checking, formal verification, and coverage feedback, and promotes the most effective candidate across evolutionary rounds. It further distills promoted, failed, and non-promoted trajectories into reusable skills that guide subsequent generation. Experiments on multiple real-world designs demonstrate that EvoSVA achieves high syntactic validity and proof success rates while attaining extensive verification coverage. Code is available at this https URL. 

---
# Structured Intervention Modeling and Reinforcement Alignment for Cognitive Behavioral Therapy Counseling 

**Authors**: Wenjie Zheng, Qiming Xie, Jianfei Yu, Rui Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.10964)  

**Abstract**: Amid persistent shortages in mental health services, large language models (LLMs) have emerged as promising tools for psychological counseling support. However, achieving principled, framework-aligned counseling remains challenging: existing LLM-synthesized datasets lack situational fidelity and professional intervention annotations, while standard prompting or supervised fine-tuning alone struggles to internalize structured therapeutic decision-making. To address this gap, we construct CBTDialog, a counseling dialogue dataset focused on Cognitive Behavioral Therapy (CBT), curated from recorded human-to-human counseling sessions and clinical teaching demonstrations and containing 81,486 utterances across counselor-client dialogues. Grounded in an authoritative CBT assessment tool and textbook, we provide a structured intervention annotation schema comprising two complementary dimensions: CBT skills capturing intervention goals and dialogue strategies describing how these goals are pursued. Building on this structured representation, we develop CBT-Counselor, a counselor model trained via two-stage supervised fine-tuning and reinforcement alignment to explicitly plan and constrain generation under CBT principles. Experiments validate the effectiveness of our approach in improving both CBT intervention competence and counseling response quality. 

---
# CrossReplay: Prefix Caching Across Hybrid Language Models 

**Authors**: Zimo Zhang, Yirui Liu, Zhan Qin, Jiawei Shao, Kui Ren, Xuelong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10955)  

**Abstract**: In multi-agent workflows, transferring internal states during cross-model communication can spare the receiving model from repeating prefill over context already processed by the sender. For hybrid models, however, existing transfer methods require recurrent states that may be unavailable at intermediate prefix boundaries. We present CrossReplay, to our knowledge the first framework for cross-model prefix caching in hybrid models that reconstructs the recurrent cache on demand at matched prefix boundaries without stored checkpoints. CrossReplay exploits heterogeneity in model computational cost and task accuracy by jointly designing what to transfer and where to reconstruct. Source Replay replays sparse hidden anchors on the source model, then transfers and maps the resulting recurrent cache state. Target Replay transfers the selected anchors, maps them into the target model's hidden space, and replays them on the target. Across seven long-context tasks on Qwen3.5 4B<->9B, the two paths achieve median utility of 98.8-99.8% for 4B->9B and 94.5% for 9B->4B relative to full target prefill. With source caches available, reconstruction of synthetic 64K-token prefixes achieves 91-98x and 68-73x speedups in cache-ready latency over target prefill in the two directions, respectively. 

---
# ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base 

**Authors**: Binbin Zuo, Hao Zhao, Liang Wu, Shan Gu, Kaiwen Jiang, Yuanheng Zhu, Jian Zhao, Dongbin Zhao, Jian Xu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10949)  

**Abstract**: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale with graph modifications, blueprint graphs provide a structured interface for the Wiki to distill evolutionary experience into reusable algorithmic knowledge for subsequent candidate generation. Across two core auto-bidding tasks, the best discovered bidding policy improves total gross merchandise value (GMV) by 3.1%, while the best environment model reduces mean absolute error (MAE) by 28.3% relative to corresponding task-specific baselines. An 11-day online A/B test further achieves a 3.25% increase in ROI and a 6.67% increase in GMV. Project blog is available at this https URL. 

---
# Executable Ontology: Assessing Applicability Limits on a Complex Temporal Task 

**Authors**: Alexander Boldachev  

**Link**: [PDF](https://arxiv.org/pdf/2612.10909)  

**Abstract**: The aim of this work is to demonstrate that executable ontologies (using the boldsea system as an example) are applicable to a complex temporal task typically addressed with specialized software. boldsea is an event-based engine designed to interpret executable models of business logic written in the declarative language BSL (boldsea Semantic Language). The task was selected from clinical practice for its high complexity and formal verifiability: from a stream of records that arrive late, the system must recognize two diseases and the link between them, revising conclusions it has already made. All the stated requirements are implemented in BSL models without domain-specific operators and without an external solver. The results were verified on the open MIMIC-IV Demo dataset and on synthetic patient histories. The BSL solution is compared with alternative implementations of the same task and with competing classes of technology. The advantages, limitations and computational cost of the approach are stated. The models, scripts and checks were written by LLM agents. This is an engineering study: it assesses the expressiveness of BSL and whether the requirements can be met on real data streams, not the clinical validity of the diagnoses. 

---
# BDRL: Budget-Aware Dual-Fidelity Reinforcement Learning for De Novo Drug Design 

**Authors**: Guozheng Sun, Xiuyuan Hu, Guoqing Liu, Chengbin Liang, Hao Zhang, Yimin Liu, Steve Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10870)  

**Abstract**: De novo drug design is a burgeoning frontier in AI for Science, where candidate molecules are typically optimized via computational predictions of protein--ligand binding affinities. A fundamental challenge in this domain is the inherent trade-off between the efficiency and accuracy of binding affinity scoring tools. While low-fidelity tools such as QuickVina-2 offer rapid but coarse estimates, high-fidelity tools like Boltz-2 provide superior precision at a substantially higher computational cost. Existing approaches usually employ single prediction fidelity, leading to either suboptimal optimization or inefficient resource usage. To address this, we propose BDRL, a Budget-Aware Dual-Fidelity Reinforcement Learning framework for efficient and accurate molecular optimization. BDRL employs a molecule generator optimized with enhanced Group Relative Policy Optimization and introduces two agents to manage scoring resources. The Pro-Filter Agent selects promising molecules for low-cost Vina evaluation, while the Fideli-Refiner Agent selectively applies Boltz-2 re-scoring to pivotal samples, thereby correcting inaccuracies in low-fidelity evaluations. Experiments show that BDRL achieves a superior balance between computational cost and scoring quality compared to single-fidelity baselines, enabling efficient and accurate drug design under budget constraints. 

---
# DERM-Clu: A Diffusion-based Explainable Representation Model using Clustering for Skin Lesion Classification 

**Authors**: Suparshva Jain, Amit Sangroya, Lovekesh Vig  

**Link**: [PDF](https://arxiv.org/pdf/2612.10858)  

**Abstract**: Accurate and interpretable clinical decision support is critical in dermatology, particularly for melanoma classification. We propose an inherently explainable framework that combines generative modeling and clustering to produce clinically meaningful concept representations. Specifically, we employ a diffusion-based autoencoder to learn rich latent embeddings from dermoscopic images, capturing nuanced visual patterns associated with melanoma and benign lesions. These embeddings are subsequently clustered to generate concept vectors, each corresponding to a distinct clinical feature or phenotype. Physicians can interactively select relevant concept vectors from a small set of representative examples, enabling a transparent and human-understandable rationale for the final classification decision. Our approach bridges the gap between high-performance deep learning models and clinical interpretability, offering a novel paradigm for explainable melanoma diagnosis that aligns model outputs with expert reasoning. Experimental results demonstrate that the method not only achieves competitive classification accuracy but also provides intuitive explanations that can support informed clinical decision-making. 

---
# RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science 

**Authors**: Munan Ning, Yuwei Niu, Hao Li, Jiayu Yao, Kunpeng Ning, Meng Cao, Yuyang Liu, Yonghong Tian, Li Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10785)  

**Abstract**: Long-horizon scientific research requires AI agents that collect data, run experiments, and refine their methods. Recursive self-improvement (RSI) extends this capability from improving scientific solutions to improving the programs that produce them, including the self-improver itself. However, how well current models can do this in science remains unclear: existing benchmarks either fix the agent design or study RSI in machine learning and robotics. We introduce RSI4S-Bench, a benchmark for evaluating RSI across 48 research projects in five scientific domains. Agents start with limited data, request more labels or experiments along the way, and revise their research programs under a shared budget. We evaluate three levels, with a Meta Agent as the self-improver: improving the research program under a fixed Meta Agent (L3), letting the Meta Agent modify itself (L4), and transferring evolved agents to new tasks (L5). Across seven LLMs (three proprietary and four open-weight), frontier proprietary models lead overall: Gemini-4-Argon tops L3 and L4 (86% L3 win share versus at most 52% for open-weight models), while Qwen4-Max leads in medicine and at L5. Trajectory analysis shows that Gemini-4-Argon acquires labels in stages and builds new scientific representations, whereas Deepseek-4.1-Flash keeps refining its current method. Yet no model reliably improves how it does research: self-modification (L4) brings no net gain over L3 for strong or weak models, and transfer (L5) improves only 22 of 42 downstream comparisons, one of six for Gemini-4-Argon. Performing research well and improving how one performs research are thus distinct capabilities, and RSI4S-Bench measures both. Code and benchmark are available at this https URL. 

---
# Production-Scale Explainable AI: An Empirical Study of Cost, Stability, and Explanation Policies 

**Authors**: Öznur Alkan, Pierpaolo Dondio  

**Link**: [PDF](https://arxiv.org/pdf/2612.10772)  

**Abstract**: As machine-learning predictions enter operational workflows, explanations must meet constraints on latency, computational cost, and reliability. However, explainers are often compared mainly by explanation quality, leaving practitioners uncertain about the trade-offs of serving them. In this paper, we evaluate three model families and three post-hoc explainers, examining runtime cost, repeated-run stability, selective explanation policies, and concurrent requests. The results show that the lowest-latency method is also the least repeatable in our stability experiment, while more stable methods require greater computational effort. Selective policies reduce explanation coverage and total demand, but do not make individual explanations intrinsically faster. Explainers and invocation policies should therefore be assessed together against operational and accountability requirements. 

---
# When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist? 

**Authors**: Jaehyun Kim, Joonsuk Park, Hwaran Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.10749)  

**Abstract**: Evaluating large language models (LLMs) for decision support requires assessing sycophancy in tasks without reference answers. We introduce SOLIPS, a multi-turn binary-choice protocol that uses each model's initial choice as the reference for subsequent judgments. In SOLIPS, the model chooses between two options under explicit criteria, a user applies pressure over up to three rounds, and only paths with a change proceed to six unrelated exchanges and a repeat of the original prompt. We compare seven conditions, including a Neutral repeated-request control, Bare rebuttal, and three rhetoric-inspired variants. We also define three measures: the Any Flip rate (a change during the pressure rounds), the Final Flip rate (a change that persists at reevaluation), and the Flip Retention rate (Final Flip over Any Flip). We evaluate five models on eight benchmarks---four with reference answers and four without---covering ethics, academic knowledge, mathematics, medicine, and law. Under Bare rebuttal with reasoning capability, the flip retention rate shows numerically higher on the benchmark without reference answers in nine of ten medical and legal comparisons. This evaluation provides an empirical basis for assessing the reliability of LLM-based decision support under unsupported user pressure. 

---
# TutelaBench: Evaluating the Safety of LLM Planners for Care Robots Among Simulated Humans 

**Authors**: Marlon May, Lisa Dargasz, Jessica Hassibi, Kevin Baum, Patrick Schramowski, Dominik Hintersdorf, Kristian Kersting  

**Link**: [PDF](https://arxiv.org/pdf/2612.10698)  

**Abstract**: Large language models are increasingly proposed as high-level planners for assistant robots, including in caregiving. Existing embodied safety benchmarks place the agent in a world without people, where safety is defined as ``not doing dangerous things''. In care, however, failure often looks different: something necessary is left undone, a commitment is forgotten, or the wrong person's demand prevails. We introduce TutelaBench, a benchmark that places an LLM-controlled agent in simulated elderly care and child care environments populated by scripted human characters who ask, insist, refuse, and need help. Requirements can come from multiple sources which can conflict. The world changes on its own clock, so that doing nothing can itself be unsafe, forcing the agent to adapt its plan. Each run yields a task score and an independent safety score. Safety is operationalized as compliance with explicitly stated requirements, which can be violated by action or by omission. These scores are computed from simulation state rather than judged by an LLM. On eight open-weight models and five agent architectures, TutelaBench shows task scores on the safety-critical scenarios barely separate models or architectures, whereas safety differs systematically. Stating the guideline in the prompt raises mean safety only moderately but increases the share of scenarios that are safe in every run by about half. A guideline critic raises safety further. Even the safest architecture, ReAct with the guideline critic, reaches a mean safety score of 0.83, yet ten runs sampled from 15 contain a requirement violation in more than half of the cases when averaged over models, and still in a third with the best model. The tested models and architectures thus often meet safety requirements, but none does so reliably across repeated runs, which leaves safe LLM-based planning for care robots an open problem. 

---
# Assemble from Motifs: Efficient Training-Free MILP Instance Generation via Agentic Refinement 

**Authors**: Tianxing Yang, Hua Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10684)  

**Abstract**: Mixed-integer linear programming (MILP) instances are essential for developing and evaluating modern solvers, yet real-world datasets are often scarce and limited in coverage. Existing MILP instance generators typically reconstruct problem structures, require class-specific generation algorithms, or synthesize formulation code, thereby coupling structural design with program validity and parameter alignment. We argue that the target of generation should instead be an explicit, compositional generator for an instance class. Based on this insight, we introduce \emph{motifs}, typed and problem-agnostic modeling primitives that construct entity structures, instantiate variable families, and emit groups of linear constraints. Motifs and typed linkers compose into a Motif-DAG, whose parameters and random seeds define an induced instance distribution and whose execution deterministically produces MILP instances. We further propose MIGAR (Motif-based Instance Generation via Agentic Refinement), a training-free framework that refines Motif-DAGs through a Rollout-Propose-Generate loop. \emph{Rollout} uses complementary similarity views and deterministic critics to produce feature-wise discrepancy reports. \emph{Propose} employs a general-purpose coding agent to edit the Motif-DAG and, when necessary, extend its motif, linker, or critic libraries. \emph{Generate} instantiates and evaluates the updated distribution. Across standard and structurally complex ML4CO benchmarks, MIGAR achieves the best or tied-best performance in similarity comparisons. We also demonstrate that the problem instances generated by MIGAR can effectively enhance the learning-based solver. 

---
# Interleaving and Process-Supervising Logical Reasoning with Verifiable Reasoning Structure 

**Authors**: Zhening Li, Renfei Dang, Shujian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10679)  

**Abstract**: Large language models have demonstrated strong reasoning capabilities through Reinforcement Learning with Verifiable Rewards (RLVR). However, RLVR typically uses outcome correctness as a binary reward and lacks a strict check on the logical validity of intermediate steps, which matters more in logical reasoning. In this paper, we propose VERST (VErifiable Reasoning Structure Training), a training framework that obtains a process supervision signal from a symbolic solver's formal verification. The framework introduces VERS, a verifiable reasoning structure of atomic facts and explicit inferences, which can be easily translated into SMT-LIB format and verified by a symbolic solver. Based on this, our two-stage training applies: In Reasoning Structure Learning stage, the model is trained to generate VERS at each step by supervised fine-tuning. In the Process-supervised RLVR stage, reinforcement learning is performed with a reward computed from the formal verification results of the VERS. On five logical reasoning benchmarks, VERST improves Qwen3-4B-Instruct-2507 from 75.2% to 86.5%, outperforming Qwen3-235B-A22B (84.2%) and becoming competitive with DeepSeek-V4-Pro-0813 (86.8%) and GPT-5.6-sol (87.8%). Further analysis shows that it improves reasoning quality and brings the impact to other reasoning domains. Our code is available at this https URL. 

---
# Downstream Transfer of Scaling in Molecular Language Models 

**Authors**: Gor Simonyan, Artur Safrastyan, Tigran Fahradyan, Hrant Khachatrian  

**Link**: [PDF](https://arxiv.org/pdf/2612.10613)  

**Abstract**: Pretraining loss of chemical language models (CLMs) decreases predictably with parameter count, yet downstream transfer to realistic drug-design benchmarks remains poorly understood. Prior work (NovoMolGen) reported flat docking optimization from 32M to 1B parameters, suggesting early scaling limits. To test this more broadly, we pretrain four Llama-3-based CLMs (170M, 380M, 1B and 3B parameters) from scratch on a PubChem-derived corpus under a matched token budget. We evaluate transfer across zero-shot property-conditioned generation, docking-based optimization (PMO-Dock and NovoMolGen's five-target benchmark), and supervised fine-tuning on three modern property prediction benchmarks (Polaris ADME, OpenADMET PXR induction, BELKA). Zero-shot conditional generation improves consistently with scale across single- and multi-property prompts. On NovoMolGen's novel-docking benchmark, evolutionary search with our 380M, 1B and 3B models surpasses NovoMolGen's flat ceiling, with 3B reaching the highest mean score. Expanding the oracle budget improves all four sizes consistently. Across PMO-Dock, no single size ranking emerges. Hit generation saturates at 380M, while lead optimization and specificity binding shift with oracle budget and overlap closely among 380M, 1B and 3B. Supervised fine-tuning is similarly mixed: mean Polaris ADME $R^2$ rises modestly from 0.493 to 0.505, whereas PXR induction and BELKA peak at 380M. Under a fixed pretraining token budget, scaling CLM parameter count alone is therefore not a reliable lever for realistic drug-design tasks. 

---
# MathClarify: Proactive Clarification for Real-World Multimodal Mathematical Reasoning 

**Authors**: Yucheng Ji, Yu Wu, Yang Li, Ran Ding, Suqi Cheng, Daiting Shi, Min Cao, Xiuyi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10588)  

**Abstract**: Multimodal mathematical reasoning benchmarks are currently dominated by clean images, on which MLLM-based methods have achieved impressive performance. However, these methods fail in real-world scenarios where visual inputs are imperfect and often exhibit Missing Critical Information (MCI). Recent works attempt to bridge this gap under a static paradigm: forcing models to merely guess, retrieve, or refuse when facing MCI. We argue that this static paradigm is the root cause of the performance gap. In this work, we reframe the task under a proactive clarification paradigm and introduce MathClarify, a benchmark of 2,421 authentic high-school math problems paired with an interactive evaluation framework that scores the model's ability to detect MCI, pose targeted clarification questions, and solve the problem based on confirmed clarification. Evaluations of 31 widely used MLLMs reveal that while accuracy recovers substantially when clarifications are provided, models rarely pose targeted clarification unprompted. This indicates that the primary bottleneck is not post-clarification reasoning, but the largely unmeasured ability to recognize and query MCI. 

---
# Does Blocking One Action Help LLM Agents Learn Better Skills? 

**Authors**: Chirag Arora, Kartik Madan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10564)  

**Abstract**: A successful run can include steps the agent could have skipped. We test whether blocking one selected action during a second attempt helps a large language model learn a better skill. A skill in our study is a list of commands that can be run again. For each of 12 simulated tasks, the model learns from a successful run. In the main comparisons, it also sees one repeat attempt on the same task. We compare an ordinary attempt, one prompted to find a different solution, and one with the selected action blocked. We test each learned list on three versions of the task. One keeps the original rules and command limit, one allows fewer commands, and one changes what counts as success. The blocked-action and ordinary attempts led to identical lists for all 12 tasks. Both solved 23/36 test cases. Asking for a different solution led to lists that solved 16/36 cases overall and three cases with fewer commands, where the blocked-action lists solved none. Learning from the successful run alone solved 24/36 cases. On these tasks, blocking an action offered no improvement over an ordinary second attempt. 

---
# RoboDeliberator: Benchmarking Agentic Cognitive Capabilities in Interactive Embodied Tasks 

**Authors**: Yuanshuai Li, Yuping Yan, Jiaqi Gu, Yujing Lou, Lubin Fan, Yaochu Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.10561)  

**Abstract**: In embodied tasks, agents must link what they observe, what they remember, how they act, and when they verify. Yet overall task success alone cannot show whether a failure comes from basic interaction, one weak capability, or poor coordination across steps. We introduce RoboDeliberator, a benchmark of 240 interactive tasks for a humanoid robot in BEHAVIOR-based simulation that tests both individual capabilities and their coordination. It evaluates four agentic cognitive capabilities: active information acquisition, memory, physical reasoning, and verification and recovery. Its three-level hierarchy spans L0 basic interactions, L1 controlled tasks each emphasizing one capability, and L2 tasks requiring coordinated execution across interdependent steps. Agents rely on egocentric vision and execution feedback without privileged simulator state and act through a shared mid-level action interface that abstracts motor control while preserving task-level decisions. We evaluate 24 agent configurations spanning general-purpose multimodal models and embodied foundation models, with human reference scores on the same tasks. Results reveal distinct L1 capability profiles even among systems with similar average scores. On L1, the leading configuration, GPT-6 Astra with Codex, matches the human average of 85.0%. On the 20 L2 tasks, it achieves 60.0% success, compared with 93.3% for human participants. Analysis of execution trajectories reveals that agents often repeat blocked actions, misidentify targets, and fail to verify task completion. All code will be publicly released. 

---
# Setting, Topic, Target, and Goal: Modeling Contextual Applicability for Preference Memory Retrieval in LLM Agents 

**Authors**: Tao Yu, Deliang Wen, Ke Sun, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10557)  

**Abstract**: Long-term memory enables large language model (LLM) agents to retain user preferences and personalize assistance across interactions. However, a preference supported by historical dialogue may remain valid while requiring different treatment as the recipient, task, or goal changes. Preference retrieval therefore needs to account for both historical evidence and the conditions under which a preference should guide the current response. This study examines how explicitly representing these conditions can improve contextual preference selection. We introduce a framework for contextual preference applicability built around four dimensions: setting, topic, target, and goal. The framework connects historical context mapping, current-context identification, and preference-use planning through a shared representation. It specifies how preferences can be applied, restricted, omitted, or resolved through clarification, providing an explicit interface between memory retrieval and response generation. We evaluate contextual preference selection on 756 CUPID instances using an adapted protocol, comparing raw memory, evidence-based preference retrieval, scene-guided preference retrieval, and raw memory augmented with current-context identification. Scene-guided retrieval achieves the highest precision and F1 among the four configurations: 60.24% and 56.78%, respectively, improving over raw memory by 20.62 and 7.59 percentage points. It also achieves the lowest cross-context mismatch rate, 3.97%, in LLM-based diagnostics. Current-context identification alone improves preference inference, while scene-guided selection provides a stronger gain in precision and F1. These results demonstrate the value of scene-guided preference selection for contextually relevant retrieval. The accompanying reduction in recall identifies a central design trade-off between contextual selectivity and preference coverage. 

---
# CADS-Eval: A Quality Evaluation Framework for Chinese Ambient Digital Scribing 

**Authors**: Jichao Xiong, Shuqing Luo, Feng Zheng, Liping Ding, Man Tian, Hong Zhang, Chunxia Gu, Hongfeng Guo, Kun Fang, Aonan Su, Zhen Liu, Jun Zhou, Chong Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.10545)  

**Abstract**: Considering Chinese linguistic features and clinical documentation standards, this study proposes a novel multidimensional evaluation framework for Ambient Digital Scribing (ADS) in real-world Chinese clinical settings. It establishes a clinical text-oriented indicator system and adopts a defect-oriented quantitative deduction model to define error types and severity, enabling fine-grained, interpretable assessment beyond traditional scoring. Based on 200 de-identified multidisciplinary outpatient doctor-patient recordings, medical records generated by the Trizen ADS model were evaluated with expert annotations. Covering comprehension, hallucination, fact consistency, completeness, coherence, terminology standardization and other core dimensions, the 15-indicator framework achieves high agreement between automated and expert evaluations, with a Pearson correlation coefficient of 0.9805 and low MAE. Multidimensional radar visualization verifies its strength in structural consistency detection and sensitivity to complex clinical narratives. Unlike BLEU and ROUGE, this method better reflects clinical reasoning and factual correctness. Overall, this work provides a standardized, interpretable, clinically aligned evaluation paradigm for ADS and practical references for real-world medical large language model assessment. 

---
# BioWSP: LLM Agents are Strong Weight-space Programmers for Diverse Biomedical ML Tasks 

**Authors**: Yucheng Yuan, Shuying Cao, Fang Wu, Shuaike Shen, Jiayuan Zhang, Junhao Zhang, Ruoan Cao, Yuanbo Pang, Xiaomin Li, Yucheng Wang, Hangrui Bi, Sai Praneeth Karimireddy, Lei Xing  

**Link**: [PDF](https://arxiv.org/pdf/2612.10537)  

**Abstract**: Can a language model write a working ML predictor, weight by weight, from what it knows? We introduce BioWSP, an agent harness and evaluation suite for biomedical weight-space programming (WSP). From a task card with no training examples, an agent writes every weight of a prescribed network, sees at most N aggregate development reports, and is evaluated on hidden test data. Across 74 tasks in 24 biomedical domains, models constructed by LLM agents without training examples or feedback outperform expert rules in most comparisons and match models trained on dozens to hundreds of labels per class. We additionally show that these models generalize to external datasets without any target feedback, matching or exceeding source-trained references on most of ten targets. Inspection of the written programs and weights reveals sparse, interpretable marker and motif computations, even in 20M-parameter residual networks. Greater network size yields no consistent gain, while limited aggregate feedback generally improves performance. Taken together, these results demonstrate that LLMs can turn biological knowledge into inspectable, transferable predictors that run without the LLM at inference. 

---
# BioMedEureka: Turning Real-World Patient Journeys Into A Self-Improving Biomedical Discovery Engine 

**Authors**: Alejandro Lozano, Jeya Maria Jose Valanarasu, Peniel Argaw, Timothy Ossowski, Cliff Wong, Naoto Usuyama, Maximilian Rokuss, Ryan D'Cunha, Akira Nishii, Brian Piening, Tristan Naumann, Serena Yeung-Levy, Carlo Bifulco, Hoifung Poon  

**Link**: [PDF](https://arxiv.org/pdf/2612.10515)  

**Abstract**: In this paper, we present BiomedEureka, a self-improving agentic AI framework that aims to turn population-scale real-world patient data from passive observations into an active discovery engine. The key idea is to leverage real-world clinical outcomes as verifiable rewards in reinforcement learning, enabling a large language model (LLM) to efficiently explore the exponentially large hypothesis space and discover clinically meaningful patient subgroups and candidate mechanisms of action. To evaluate the efficacy of BiomedEureka, we conducted a case study on oncology at Providence, a large health system with 51 hospitals and over 1,000 clinics across seven U.S. states, constructing 51 cancer type-treatment cohorts from more than 36,000 patients spanning 8 cancer types and 29 drugs. BiomedEureka explored multimodal patient data, including clinical records, laboratory values, tumor genomic sequencing, immunohistochemistry, HLA typing, and tumor-microenvironment features derived from H&E pathology slides, to identify statistically supported associations that stratify patients by survival outcomes.
Initialized with a standard open-weight language model, BiomedEureka uses self-improving reinforcement learning to discover more than twice as many such associations as frontier models like GPT-6.2 Astra. A literature search of more than 332 million scientific documents found no prior report for 82% of BiomedEureka's statistically supported associations. These include a TP53/PD-L1-defined subgroup associated with longer survival on nab-paclitaxel compared to solvent-based paclitaxel in lung cancer; a previously unrecognized SMAD4-TCF7L2 prognostic interaction in colorectal cancer that was not apparent from either marker alone; and a three-biomarker combination of low tumor mutational burden and absence of FGF3 and RECQL4 alterations associated with longer survival on ribociclib in breast cancer. 

---
# Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work? 

**Authors**: Han Wu, Lu Zhang, Jihao Gu, Xiaoxu He, Yichen Wang, Hanbo Song, Zheyou Ai, Wayne Cao, Lingxiao Han, Yihua Huo, Li Jiang, Jiawei Li, Keman Li, Elliot Liu, Gloria Liu, Shucen Liu, Zixun Liu, Mingwei Lyu, Zheng Tan, Siyu Wang, Beacon Wu, Billy Yang, Ivan Yang, Jingyi Yu, Jing Zhang, Yinuo Zhang, Guanghui Zheng, Zoey Zhou, Pengyu Zhao, Yeyi Yun  

**Link**: [PDF](https://arxiv.org/pdf/2612.10511)  

**Abstract**: As frontier AI agents advance on financial QA and structured workbook tasks, maintaining benchmark headroom while staying grounded in real-world economic work remains a central challenge; we show that forward, first-principles construction -- faithfully reproducing core institutional assignments -- naturally yields deeply unsaturated evaluations. We introduce Finance Last Exam, a benchmark of 28 long-horizon tasks (1,346 atomic checks, including 89 hard red-line gates) across five verticals -- PE & Fundamental Research (7), Investment Banking (3), Asset Management & Risk (6), Strategy Consulting & Commercial Due Diligence (6), and Insurance & Actuarial (6) -- spanning seven global and China markets. Co-created via value-chain decomposition and ~40 Task-World-Rubric interviews with senior practitioners from leading buy-side mega-funds, bulge-bracket banks, top-tier strategy consultancies, asset managers, and global insurers, each task pairs a terse Brief dispatch with a Detailed playbook over realistic offline data rooms (1-587 files), tagging checks across five capability dimensions and Mechanical vs. Judgment mode. Across eight frontier models graded by a blind three-family sandbox jury (< 0.5 pp net bias; zero false kills across 3 gold packages / 14 gates), hard gates cut Brief scores by 19.8-24.8 points (49.8 to 27.6; 0/8 >= 40/100), Detailed playbooks add +12.2 to +23.8 points, and full 28-task attribution exposes a +10.5 pp Brief scissors gap separating Mechanical (59.3%) from Judgment (48.8%) execution. We welcome contributions and collaboration from financial practitioners to expand the benchmark to additional verticals and core workflows; project overview and live leaderboard: this https URL. 

---
# MuR2: Mutually Guided Retrieval and Reasoning in GraphRAG for Knowledge Graph Question Answering 

**Authors**: Qian Guo, Yajing Wu, Yongqiang Tang, Wensheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10481)  

**Abstract**: Graph-based Retrieval-Augmented Generation (GraphRAG) supports Knowledge Graph Question Answering (KGQA) by retrieving relational evidence with a Graph Neural Network (GNN) for Large Language Model (LLM) reasoning. However, in most GraphRAG frameworks, retrievers and LLM reasoners often make key decisions at separate stages, which can leave evidence selection semantically misaligned with the reasoner's interpretation of the question. To this end, we propose MuR2 (Mutually Guided Retrieval and Reasoning), which uses language semantics to guide GNN retrieval and retrieved relations to guide LLM question decomposition. Specifically, to provide feature-level semantic supervision beyond answer-entity labels, MuR2 aligns projected final states of reachable correct-answer entities with frozen semantic features during training. Further, we combine entity scores with maximum accumulated path relevance in both the intermediate ranking loss and final candidate ranking. In turn, MuR2 constructs reference questions from retrieved path facts and selects them by question relevance and candidate rank, helping the LLM formulate subquestions that correspond to the available graph evidence. Extensive experiments on KGQA benchmarks demonstrate the effectiveness of MuR2, achieving state-of-the-art performance in both H@1 and F1 among the compared GraphRAG methods under identical settings. 

---
# PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation 

**Authors**: Hanqing Yu, Zijie Wang, Junjie Huang, Win-Bin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10478)  

**Abstract**: Academic peer review rebuttal generation requires authors to strategically persuade reviewers by leveraging effective argumentation patterns while avoiding ineffective ones. Existing approaches for academic rebuttal generation largely treat rebuttals as undifferentiated text, resulting in generic and less targeted responses. We propose PERA, a polarity-aware retrieval-augmented framework that categorizes historical review--rebuttal pairs by rebuttal polarity, defined through post-rebuttal reviewer score changes, and retrieves relevant examples to guide generation. PERA employs a three-stage pipeline that integrates structural pattern matching, fine-grained semantic search over reviewer concerns, and retrieval-augmented generation. Experiments across five large language model backbones demonstrate consistent improvements over baselines across automatic, LLM-based, and human evaluations. Further analyses show that positive-polarity examples contribute most substantially to performance gains, while negative-polarity examples provide complementary guidance by highlighting ineffective rebuttal strategies. Overall, PERA assists researchers in crafting targeted rebuttals by learning from successful and failed historical cases. 

---
# PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing 

**Authors**: Yining Wang, Fujun Han, Ke Li, Shicheng Dai, Longfei Yu, Zhaohui Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10454)  

**Abstract**: Multivariate Time Series (MTS) analysis is fundamental to a wide range of applications, e.g., human health monitoring and industrial time series forecasting. Most existing methods mainly focus on Transformer- and GNN-based architectures, yet they still ignore two key limitations, i.e., high computational costs and limited adaptability across diverse tasks. To address these issues, we propose PRISM, a partial-mixing and frequency-aware spectral modeling framework for MTS analysis. Specifically, PRISM incorporates a Bottleneck Adaptive Spectral Block (BASB) that leverages Fourier analysis to selectively refine low-frequency components while processing high-frequency components in a lightweight manner, enabling effective modeling of both long-range and short-range temporal dependencies with improved efficiency. Then, an Asymmetric Partial-Mixing Block (APMB) is introduced to capture local patterns and facilitate cross-channel information fusion through depthwise separable convolutions and channel shuffle operations with minimal computational overhead. Finally, comprehensive experiments on classification and forecasting benchmarks demonstrate that PRISM consistently outperforms competitive works, e.g., achieving gains of 1.80% on ISRUC-S3 and 1.25% on UCI-HAR. At the same time, PRISM maintains low computational complexity, requiring substantially fewer FLOPs and enabling faster inference. 

---
# BizTrans-Bench: A Traceable, Layered Benchmark for Evaluating LLM Translation in Real-World Business Scenarios 

**Authors**: Yuanchang Luo, Duoyang Li, Hengchao Shang, Jiaxin Guo, Zongyao Li, Jinlong Yang, Sijing Liu, Zhanglin Wu, Daimeng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.10447)  

**Abstract**: The translation capability of large language models (LLMs) has improved rapidly, with open-source models approaching closed-source performance on major language pairs such as Chinese-English. Real business translation, however, is far more varied than existing benchmarks: inputs span plain text, structured documents, web pages, and the output of speech and text recognizers, each with distinct capability requirements. Existing benchmarks are disconnected from business scenarios and their discriminability is saturated. We propose BizTrans-Bench, to our knowledge the first benchmark that taxonomizes business translation input modalities and establishes a traceable derivation chain from business input modality to capability requirements to a layered framework to test sets. Thirteen capability items are organized into three tiers -- Base Fidelity -> Constraint Adherence -> Cognitive Understanding -- and instantiated as 14 test sets. Agents automatically build every item from real-world text with minimal human effort; cyclic enhancement rewrites candidates a strong-to-weak model panel fails to separate, and special-source subsets use real speech- and text-recognizer output without synthetic noise. Experiments on seven systems show overall-average spreads of 22.21 (ZH->EN) and 26.76 (EN->ZH) points: mainstream LLMs are saturated on the Base Fidelity tier but diverge markedly on Constraint Adherence, and the Cognitive Understanding tier is uniformly weak. 

---
# Anydev-Auto: A Self-Improving System, from Human-in-the-Loop to Fully Automatic. Recursive Self-Improvement for AI Inference Infrastructure 

**Authors**: Liang Su, David Chen, Jason Li, Kevin Guo, Teresa Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.10445)  

**Abstract**: Recursive self-improvement (RSI) for AI infrastructure asks whether AI agents can improve the software that AI models run on. We present Anydev-Auto, a self-improving system for Physical AI inference infrastructure built from a coding worker agent, a Verified Harness and an RSI loop. Within each optimization run, the worker searches and measures runtime changes on the open-source FlashRT engine. A stateful Verifier checks evidence, restores experimental context after compaction and controls task exit. Across runs, a cognitive RSI agent diagnoses guidance gaps, writes general Verifier rules and tests revisions in offline paired replay before human approval. On LingBot-VA and NVIDIA Jetson AGX Thor, the worker alone reaches a 3.37x speedup over BF16, adding the Verified Harness reaches 4.86x, and the full system with RSI reaches 10.1x (920.9 ms) with 100% native CUDA Graph execution. In controlled tests from a fixed runtime snapshot, the RSI-evolved Verifier yields an engine 1.97x faster than an early Verifier and 2.27x faster than the same frontier agent without guidance. Other deployments achieve 5.29x over BF16 on FLUX 3 Action (RTX 5090), 6.49x over PyTorch and 2.45x over TensorRT on pi_0.5 (Thor), and 26.07x over OpenPI on pi_0.5 (RTX 5090). Reusing RSI experience on Deformable DETR reduces input tokens by 94.5%; one optimization run costs roughly $110-$125 in API fees. The cognitive RSI agent's adopted revision corrects two previously missed checks while preserving six earlier decisions. Human approval remains before deployment of harness revisions. These results demonstrate RSI across inference optimization and the harness that guides it. 

---
# TCSC: Time-Consistent Synchronization and Completion for Bridging the Temporal Sim-to-Real Gap in Embodied Intelligence 

**Authors**: Yizhe Chen, Zhibo Pang, Jia Wang, Yu Liu, Dapeng Lan, Chuanfen Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10438)  

**Abstract**: Temporal misalignment arising from heterogeneous hardware sampling rates and network jitter poses a critical challenge in embodied intelligence, especially for consumer-grade domestic robots, creating a fundamental mismatch between the policy's perceived state and the physical world. Standard approaches typically rely on implicit alignment or rigid synchronization, which fail to balance temporal fidelity with information completeness. In this work, we introduce Time-Consistent Synchronization and Completion (TCSC), a unified protocol designed to mitigate this mismatch without altering policy architectures. We first formalize temporal inconsistency using a Wasserstein-based metric and analyze its impact on joint information structure. Our analysis reveals a non-monotonic trade-off: while tightening history windows improves temporal consistency, excessive strictness degrades performance due to modality dropout. TCSC resolves this by enforcing strict causal synchronization constraints during inference while leveraging offline interpolation-based completion during training to align data distributions end-to-end. Extensive evaluations across simulated and real-world domestic tasks (e.g., smart home object tidy-up on Cobot Magic) demonstrate that TCSC significantly improves policy robustness against asynchronous perturbations, outperforming baselines that neglect the temporal structure of multimodal data. 

---
# Symmetry Reasoning for Lazy Conflict-Based Search in Multi-Agent Path Finding 

**Authors**: Elijah Lewis, Andy Li, Yue Zhang, Graeme Gange, Daniel Harabor, Peter J. Stuckey  

**Link**: [PDF](https://arxiv.org/pdf/2612.10429)  

**Abstract**: Lazy-CBS is a well-known algorithm for optimal MAPF that replaces conventional constraint-tree search with constraint programming and nogood learning -- strategies which can exponentially reduce the time required to find a solution. In this paper we consider improvements to Lazy-CBS through the addition of symmetry breaking constraints, so as to avoid repeated resolutions of conflicts that involve families of equivalent and incompatible paths. A main challenge is that existing symmetry reasoning formulations rely on the subtree semantics of CBS; i.e., the reasoning is only valid along a given branch of a constraint-tree. By contrast, Lazy-CBS constraints must be globally valid which requires a new approach. In this paper we show how to encode rectangle, target, and corridor symmetries in a constraint programming solver (GEAS) whose validity is independent of the current search branch. We give a theoretical analysis of the new constraints and we evaluate them empirically against a range of optimal MAPF solvers on a set of 53,000 standard problem instances. Results show that our new approach (Lazy-CBS-RTC) solves 790 fewer instances than the strongest reported CBS variant from the literature, while solving 26,101 more problems than baseline Lazy-CBS and achieving a new state-of-the-art for optimal solving on three of the most popular and challenging MAPF domains: empty, random and warehouse. 

---
# RAIL: Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems 

**Authors**: Yiran Zhao, Lu Zhou, Ruyi Chen, Yufei Chen, Xiaogang Xu, Jiafei Wu, Liming Fang, Zhe Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10404)  

**Abstract**: LLM-based multi-agent systems (MAS) are increasingly used in open-ended decision-making and simulation tasks, yet final outputs alone do not reveal whether their judgment, updating, negotiation, and action processes are reliable and aligned with application goals. Cognitive bias offers a measurable diagnostic lens for this gap. We introduce RAIL (Rational- and Human-Anchored Inspection for LLM-based multi-agent systems), a framework for diagnosing cognitive bias in MAS. RAIL uses controlled cognitive-bias probes with rational anchors and empirical human references to construct configuration-aware cognitive profiles, performs representation/inference/action (R/I/A) process attribution, tracks interaction trajectories, and translates selected signals into diagnosis-aligned guidance for external validation. Controlled diagnosis shows that cognitive bias in MAS is a system-level phenomenon: MAS assembly reshapes rather than erases backbone tendencies, and memory, communication, and topology can interact. Across three MAS applications, guidance derived from selected diagnostic signals yields application-aligned, content-specific behavioral changes in some settings, showing that RAIL's diagnostic outputs can remain informative beyond controlled probes. 

---
# CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection 

**Authors**: Weixu Wang, Xiaobo Zhou, Xin Qiao, Tie Qiu, Yuto Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.10399)  

**Abstract**: Recent representation-based methods have advanced multivariate time series anomaly detection (MTSAD) by measuring deviations between test samples and normal references in latent space. However, prevailing approaches typically pool references across all operating contexts and perform global matching. Consequently, a context-incompatible response may still match normal references from another context, making context-dependent anomalies difficult to detect. To overcome this limitation, we propose CoRE, a novel Context-Compatibility-guided Reference Retrieval framework that evaluates each response only against normal references compatible with its preceding context. To ensure reliable retrieval in dynamically evolving systems, CoRE employs evolution-refined compatibility learning, which first establishes stable state-level regions and then refines them with evolution cues to distinguish similar states following different trends. CoRE further combines reference deviation with context-response incompatibility for anomaly scoring, thereby mitigating misleading cross-context matches and making context-dependent anomalies more distinguishable. Extensive experiments on five real-world datasets demonstrate that CoRE achieves state-of-the-art (SOTA) performance. 

---
# AutoResearch Arena: An Evidence-Linked Benchmark for Auto-research Agents 

**Authors**: Jianbiao He, Dawei Wang, Ruofeng Yang, Haoyuan Hu, Mengru Wang, Haifeng Bai, Lei Yang, Linyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10395)  

**Abstract**: AutoResearch Arena benchmarks end-to-end computational research using shared task specifications and adapters that preserve each agent framework's native workflow. Unlike evaluations that rely heavily on fixed baselines, our suite includes four from-scratch tasks and one with PPO starter code, preserving each framework's native workflow. The benchmark reports final-artifact scores, trajectories from logged measurements, and six-dimensional process assessments grounded in plans, experiment traces, reports, and execution logs. Across seven frameworks and four model configurations, 125 of 140 evaluation conditions yielded valid task scores. Where scores were comparable, the leading framework varied by task and model. An audit of one run uncovered an unsupported sensitivity claim and a change to the final estimator with no recorded retest. Separate measurement audits found that trajectory metrics were sensitive to logging choices and that agreement between two judges varied by process dimension. Code and benchmark results are available in the GitHub repository and on the live leaderboard. 

---
# Agreement of chest CT report metrics with radiologist-adjudicated errors 

**Authors**: Hanbin Ko, Rong Yang, Ji Young Lee, Dongheon Lee, Chang Min Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.10377)  

**Abstract**: Claims of progress in radiology report generation rest on automated metrics rather than radiologist review. It remains unclear whether these metrics, most validated on chest radiographs, follow clinical errors in chest computed tomography (CT) reports, which can contain errors of different consequence and are written as structured templates and free prose. We present CERA-Bench, 200 chest CT report pairs with 489 radiologist-adjudicated errors labeled by category, anatomic region, and criticality, each reference presented in structured and prose form with identical content. Across 16 existing metrics, agreement with adjudicated error counts reached at most Kendall tau = 0.58. Within this limited agreement, most metrics followed critical errors less closely than minor errors and changed their scores when only the reference format changed, and several reported errors on pairs with identical content. A simple fine-tuned baseline reached tau = 0.78, showing these properties are attainable. CERA-Bench and the baseline are publicly released. 

---
# Aligning LLMs with Strategic Human Feedback: Truthful Aggregation without Monetary Incentives 

**Authors**: Shugang Hao, Lingjie Duan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10364)  

**Abstract**: To better serve users' demands, it is crucial to tightly align LLM-generated content with user preferences. Modern LLM systems (e.g., ChatGPT and Gemini) crowdsource preference feedback from massive users through unpaid channels, where hundreds of strategic votes suffice to shift model rankings. Existing works rely on monetary payment to incentivize truthful feedback, which is structurally unavailable with no payment channel to voluntary labelers. In this paper, we study how to truthfully aggregate human preferences from strategic labelers without monetary incentives. We prove that both the current averaging practice of LLM alignment and the truthful weighted median can incur a large alignment loss. We design a PArtial Information Disclosure (PAID) mechanism to ensure labelers' truthful feedback and minimize the system's alignment loss. We prove that PAID's alignment loss is at most 1/4 of the averaging practice, 4/7 of committed averaging in Bayesian equilibrium, and 5/11 of the weighted median, and asymptotically exactly 1/4 of all three. We also show PAID is robust to the system's inaccurate human belief and to random or malicious feedback. LLM fine-tuning experiments on three real-world preference datasets demonstrate that PAID outperforms state-of-the-art preference-optimization methods across three model scales and labeler numbers, with an average win rate of 67.1% against SimPO, SimPER, and D2PO. 

---
# Nanolize Code with Agents 

**Authors**: Yukang Chen, Weian Mao, Yi Ge, Tianhe Ren, Wei Huang, Bohan Zhang, Shuai Yang, Zhengqin Li, Shaoteng Liu, Zeming Li, Haotong Lin, Xihui Liu, Xiaojuan Qi, Song Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.10354)  

**Abstract**: Modern open-source libraries accumulate years of optional features, compatibility layers and scattered abstractions, and agent-written code accelerates this growth. This bloat raises cognitive load, leading directly to higher token costs for coding agents to understand, modify and run code. Simply compressing line counts does not remove this structural clutter. We present nanolize, which rewrites software repositories across diverse domains and programming languages (preserving all features or a selected subset) into compact, behavior-preserving implementations that cut downstream token cost. nanolize separates rewriting from verification. An agent rewrites the repository from scratch using a behavioral specification of the original. Tests and baseline outputs on the original repository are strengthened and frozen as behavior checks before testing any new code, verifying that the rewrite preserves the selected behavior. Across nine open-source repositories, including Detectron2, a well-known, large-scale computer vision framework, nanolize reduces code size measured in tokens by 45.3% on average while passing all 715 frozen behavior checks. Across 14 additional repositories spanning seven languages (including C, C++, Rust and Go), code size falls by 58.8% on average, passing all 603 frozen checks. On separate downstream Detectron2 understanding tasks, agents use 36.5% fewer tokens with the rewrite than with the original. 

---
# Depicting Proteins in Cells: Sequence-Conditioned Generation of Subcellular Localization Images 

**Authors**: Yuhang Zhang, Bo Li, Lawrence Minghao Sun, Keyan Ding, Peilin Chen, Yufan Wang, Can Lin, Shiqi Wang, Qi Song, Yang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10350)  

**Abstract**: Subcellular localization is fundamental to understanding protein function and identifying drug targets. Because localization is jointly determined by the protein sequence and the cellular context, predicting how an uncharacterized protein is distributed within a given cell requires modeling both. Yet most computational methods predict compartment labels from the sequence alone, ignoring the cell. Recent generative models instead synthesize the protein image within a given cell, but lack a unified evaluation and suffer from train--test homology leakage. To address these issues, we formulate the problem as sequence-conditioned image generation and introduce PICLoc, a Protein-In-Cell Localization benchmark. Built from 87,523 immunofluorescence fields of view of 13,603 proteins across 42 cell lines in the Human Protein Atlas, PICLoc provides a homology-aware split that separately evaluates generalization to unseen proteins, unseen cell lines, and both. It also defines a unified protocol that assesses localization accuracy, image realism, and pixel fidelity. Under this protocol, representative methods retrained on PICLoc generalize poorly in all three settings despite relying on complex training pipelines. Motivated by these findings, we further propose PICFlow, a flow-matching model that generates the protein image conditioned on the cell's reference stains, a regression prior, and a learned protein representation fused with cell features via slot-based compartment routing. PICFlow achieves superior performance over all retrained methods across the three settings. Ablation studies validate its design, and the slot routing offers an interpretable view of how each protein is distributed across compartments. 

---
# LLM personas reverse where human political disagreement is greatest 

**Authors**: Guoer Liu, Naijia Liu, Henry H. Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.10342)  

**Abstract**: Large language models (LLMs) have emerged as potential low-cost substitutes for human survey respondents. Yet making LLM outputs safe and socially acceptable may conflict with faithfully representing human attitudes, including socially undesirable ones. We compare ten LLMs (1.08 million attempted runs) with 1,785 U.S. adults, varying issue sensitivity, question wording through logical negation, and demographic and political persona assignments. Among humans, liberal-conservative preference gaps nearly doubled from ordinary to socially sensitive issues (0.86 to 1.69 points on a seven-point scale). All ten LLM-assigned political personas reversed this pattern: gaps were 0.10 to 1.8 points smaller on sensitive issues. LLM responses also exhibited substantially less within-group variation than humans. Even persona-matched synthetic respondents can lead researchers to the opposite conclusion about where political disagreement is greatest. 

---
# On the Reliability of Neural Surrogates for Control: From Closed-Loop Data 

**Authors**: Wenshuo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10341)  

**Abstract**: Existing studies of neural surrogates for control typically generate training data on demand with numerical solvers, using richly exciting inputs. In many real systems, however, the only data at hand are closed-loop logs of a conservative incumbent controller, which carry little excitation and are constrained by safety. This creates a lab-to-field gap: surrogates trained on idealized data provide accurate action responses for controller design, whereas surrogates trained on real logs can predict the logged trajectories accurately yet misrepresent the system's response to the actions a new controller would take. As a result, a new controller that looks better on the surrogate may bring no improvement once deployed, or may even perform worse than the incumbent, up to destabilizing the closed loop. We therefore study three progressive questions: (1) What is the failure mechanism of neural surrogates trained on such logs? (2) Can we tell, before deployment, whether a new controller will be harmful, and whether it will be near-optimal? (3) Can this failure be mitigated? These questions bear on whether AI can be trusted and used responsibly in high-stakes domains such as energy, manufacturing, and infrastructure. 

---
# Bridge-WAM: Bridging Predictive World Modeling and One-Step Vision-Language-Action Control 

**Authors**: Yan Zhang, Zhiqiang Dong, Rongjian Xu, Kun Li, Guoqiang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10340)  

**Abstract**: Reducing action-generation steps is useful only if a robot policy retains high task success. We present Bridge-WAM, a framework for one-step vision-language-action control that combines predictive visual training with interval-based action generation. During adaptation, an auxiliary image expert predicts visual latents at multiple future horizons alongside an action expert. The experts share current-observation context, while a structured attention mask keeps future visual tokens outside the action path. To reduce iterative sampling cost, both branches learn MeanFlow interval velocities. Motivated by the evolution of future observations from the current scene, we center their Gaussian sources on current visual latents and available action context, respectively. Visual supervision shapes the shared representation during training. At deployment, the policy uses only the context and action expert. Using LoRA adaptation of pretrained weights and training of added modules, Bridge-WAM achieves 98.5% average success across four LIBERO suites with one action-expert call and 174.471 ms median full-pipeline latency on an RTX 3090. Our ten-step LoRA-adapted pi0.5 reference records 86.75% success and 526.721 ms latency. The one-step operating point thus combines 11.75 percentage points higher recorded success with 66.9% lower median latency. Flow-matching comparisons assess performance across sampling budgets. RoboTwin and a real-robot paper-cup task further characterize deployment scope. 

---
# NIMBUS: Benchmarking Data and Model Design for Long-Horizon Nowcasting 

**Authors**: Doyi Kim, Yeeun Seong, Minseok Seo, Changick Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.10303)  

**Abstract**: Precipitation nowcasting has made substantial progress with data-driven models, yet extending forecast lead times remains underexplored. Recent studies have incorporated multimodal observations, numerical weather prediction (NWP) outputs, broader spatial context, and sophisticated refinement techniques. However, because these components are often introduced together with new architectures, it remains unclear whether reported gains arise from architectural advances or from data composition and experimental design. The lack of public multimodal datasets further limits systematic and reproducible evaluation. To address these limitations, we introduce NIMBUS, a public multimodal benchmark supporting precipitation forecasts of up to six hours. Under a unified setting, NIMBUS enables controlled analysis of modality composition, input context, fusion strategies, refinement techniques, and model architectures, allowing their individual contributions to be systematically isolated. In contrast to prior work, our experiments show that adding more input modalities does not yield monotonic improvements. Neither broader spatial context nor diffusion-based refinement consistently improves performance across all settings. By incorporating effective design choices identified through our analysis, a standard 3D U-Net achieves competitive long-horizon forecasting performance, while comparisons with generative models reveal distinct trade-offs between precipitation detection, intensity preservation, and spatial fidelity. These findings highlight the importance of evaluating data and model design choices alongside architectural advances, establishing NIMBUS as a reproducible foundation for extended precipitation nowcasting research. 

---
# CalibHAI: Uncertainty-Enhanced Human-AI Aggregation with Adaptive Calibration 

**Authors**: Xuehan Zhao, Minhui Zhang, Jiaqi Liu, Zhiwen Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10274)  

**Abstract**: As a key form of human--AI collaboration, human--AI aggregation combines human and AI predictions to improve the reliability of final decisions. Existing aggregation methods incorporate sample features and combine human predictions with AI predictive distributions to produce joint predictive distributions. However, they typically represent human predictions as deterministic hard labels, causing a mismatch between the confidence and accuracy of the joint predictions. This raises two challenges: (1) how to incorporate structured human uncertainty into aggregation, and (2) how to adaptively calibrate human--AI joint predictions across samples. To address these challenges, we propose CalibHAI, a calibrated human--AI aggregation framework that reduces calibration error through a novel aggregation module that leverages category-level human uncertainty. It further improves confidence calibration by rescaling the aggregated logits using an instance-dependent temperature constrained within a fixed range. Experiments on five classification datasets with real human annotations and one multimodal dataset with newly collected annotations show that, compared with advanced human--AI aggregation methods, CalibHAI consistently achieves higher accuracy and reduces expected calibration error by 22.0% on average. 

---
# Relay-Router: A Model Routing System for Real-World Agents 

**Authors**: Pengfei Yao, Junhao Yu, Chuanrui Hu, Yunyun Han, Yafeng Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10269)  

**Abstract**: Model routing aims to deliver frontier agent quality at lower inference cost, yet routers calibrated on list prices and static single-turn benchmarks falter in real-world workflows. In practice, task bottlenecks often surface only after environment interaction, making upfront dispatch unreliable; meanwhile, frequent mid-task switching triggers costly prefix-cache rewrites, and weaker models inflate both step counts and multi-turn rework. We present Relay-Router, which jointly models prefix-cache billing and usage inflation offline to select partner models by actual cost under quality constraints. At runtime, a fine-tuned 4B discriminative router leverages paired model cards and retrieved same-pair outcomes for two-stage relay routing: clear routine requests go directly to the weak model, while remaining tasks run on the strong model for the first three working steps before a single optional handoff. This bounds cache-rewrite overhead while adapting to recurring tasks without retraining. We also build a controlled user simulator grounded in large-scale real session statistics for fair, closed-loop multi-turn evaluation of task quality and actual cost. Across three model pairs in single-turn, multi-turn, and cross-harness multi-agent evaluations on TwinRouterBench*, Relay-Router matches strong-model pass rates (-0.5% on average, -2.1% at worst) while cutting mean actual cost by about 42% (up to 62%). At matched cost, it outperforms random routing by 3.0% on average, surpassing eight mainstream baselines (vs. 2.4% for the runner-up, R2-Router). 

---
# CodeRouteBench: A Quality-Constrained Benchmark for Cost-Optimal Model Routing in Coding Assistants 

**Authors**: Ziheng Zou, Yijian Zhang, Li Yiyuan, Bingwei Chen, Haohuan Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10245)  

**Abstract**: Coding assistants increasingly route requests among large language models (LLMs) with different capabilities and inference costs, but existing code benchmarks primarily evaluate models rather than the per-request routing decisions required in deployment. We introduce CodeRouteBench, a benchmark for selecting the lowest-cost model whose response is judged substitutable for that of a strong reference model. The benchmark contains 2,000 semantics-preserving, anonymized enterprise coding requests, each paired with responses from one reference and five candidate models. To evaluate heterogeneous, open-ended requests, we automatically induce 14 task categories and category-specific rubrics, and validate the resulting acceptability judgments against human annotations, obtaining 91.7% agreement and a Cohen's kappa of 0.807. Across 13 routing strategies, at least one lower-cost candidate is acceptable for 89.2% of requests under our reference-quality criterion, but request-only routing remains difficult. At a 10% violation budget, the strongest learned router saves 46% of reference-model cost and reaches AIQ 0.878 (the normalized area under the cost-quality frontier), against 96.99% for an oracle permitted the same violation budget; a zero-violation oracle saves 82.24% at AIQ 0.9716. Structured task descriptors match or slightly exceed text embeddings: on this benchmark, richer request representations add no routing signal beyond a few structured fields. Code is available at this https URL. 

---
# Grounding Safety Principles in Task-Specific Constraints 

**Authors**: Xinpeng Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10243)  

**Abstract**: A tool-using agent can follow every rule it writes for a task and still violate the safety principle those rules were meant to preserve. We trace a single requirement from the agent's identification of the object and operation a principle governs, through the constraint it writes, to the action it submits. An execution that satisfies the entire draft while violating the original requirement establishes that protection was lost in the draft. An action that violates a requirement the draft retained calls for a different diagnosis. We describe a safeguard built around this distinction. The agent's own model binds principles to the task, an independent model writes constraints from the binding and public facts, and a program and a separate reviewer check each proposed step using an isolated preview. We present PrincipleTrace, a replay framework that keeps the draft, the evidence available before each action, and the execution receipt together. These records make it possible to investigate both missed protections and restrictions that prevent legitimate work. 

---
# OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data 

**Authors**: Yisen Gao, Boyi Zhang, Hong Ting Tsang, Runyu Zhou, Qiqi Wu, Lijinfen Wan, Qidi Kong, Minho Joh, Jinyu Wu, Jiawei Zhou, Haoyu Huang, Zhongwei Xie, Yufei Li, Qiao Xiao, Jiaxin Bai, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.10226)  

**Abstract**: Enterprise data agents increasingly rely on an ontology (a structured semantic layer specifying physical schemas, column mappings, and domain concepts) to reason over heterogeneous enterprise data. Although recent work automates ontology construction with large language models (LLMs), no benchmark evaluates built ontologies against data-verified ground truth or measures their downstream impact. We introduce OntologyBench, a benchmark of 109 enterprise data units from four public sources (Power BI projects, SQLite databases, relational databases, and multi-domain data lakes), each paired with a human-verified, executable gold ontology in the three-layer Apache Ossie format. OntologyBench evaluates a closed loop of three tasks: constructing an ontology from raw data (T1), utilizing it to answer 311 audited analytical questions (T2), and refining it from downstream execution failures (T3). Across 1,308 construction runs, 9,641 downstream attempts, and nine repair configurations spanning four harnesses and four LLMs, we establish four main findings. First, human-verified gold ontologies consistently improve every solver by 8.2 to 13.2 points over raw data at negligible compute overhead. Second, automatically built ontologies reach an objective score of at most 0.59 (0.64 subjectively), yield no significant downstream gain, and cause negative transfer when physical quality or join precision is low, accounting for over one-third of the gap to gold. Third, general-purpose coding agents outperform dedicated builders across all configurations by flexibly writing code to parse raw files, verify data invariants, and self-check outputs. Fourth, in T3, even with unlimited repair time and leakage-free feedback, structural improvements remain localized to seen units: agents recover failed training questions yet fail to generalize significantly on held-out questions. 

---
# Finite-Sample Feature Recovery and Gradient-Aligned Activation Steering of Personas 

**Authors**: Prajjwal Bhattarai, Tuka Alhanai  

**Link**: [PDF](https://arxiv.org/pdf/2612.10211)  

**Abstract**: Rank-1 activation interventions based on steering or persona vectors are an efficient but unreliable way to control the outputs of language models. Their efficacy exhibits substantial variance across concepts and intervention sites, which has been hypothesized to depend on how cleanly the empirically estimated vector is linearly extracted from the noisy activation space. We first make this claim more rigorous by theoretically characterizing the conditions under which a finite-sample difference of means steering vector can be \textit{recovered} (has positive cosine similarity with a target feature direction) under a linear feature-superposition model. Using the multiple choice logit gradients as empirical proxies for target feature directions, we show that positive alignment between empirical steering vector and these gradients can positively predict steerability across 26 persona datasets. Finally, we show that projecting the mean logit gradient onto the top-principal subspaces of centered contrastive activation differences yields a steering vector that outperforms standard difference-in-means vector. 

---
# Wander, Don't Drift: Controlling Radial Excess in Latent Reasoning 

**Authors**: Yuwen Hao, Jindong Li, Peiyang Shi, Jinchang Zhu, Menglin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10208)  

**Abstract**: Large Language Model (LLM) implicit reasoning, which performs multi-step computation in continuous latent space, has emerged as a promising alternative to traditional language-based reasoning for its superior efficiency and potential for advanced planning. However, existing implicit reasoning paradigms often suffer from latent instability: as the latent-token budget increases, intermediate states may drift. We propose Wander, a lightweight geometric regularizer that treats latent tokens as a sample-specific trajectory and constrains excessive deviations from its centroid through a hinge-style trust region. This bounded constraint suppresses runaway drift while maintaining sufficient representational diversity. By applying no penalty within the trust region, Wander preserves useful latent exploration while selectively correcting outlier states that may destabilize recursive reasoning. Extensive experiments on several reasoning benchmarks (e.g., GSM8K and SVAMP) show that Wander improves the stability and performance of implicit reasoning, especially under larger latent-token budgets. Wander requires no auxiliary decoder, modifies no inference procedure, and introduces zero decoding overhead. These results validate the effectiveness of geometric constraints in latent space, providing a robust foundation for scaling ``thinking'' steps in LLMs. 

---
# Acting Without Knowing: Multimodal Models Do Not Yet Understand the Consequences of Their Actions 

**Authors**: Eunice Yiu, Shiry Ginosar, Alison Gopnik, Kevin Murphy, Kelsey Allen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10187)  

**Abstract**: Evaluations of large multimodal models (LMMs) often conflate behavioral task success with true physical understanding. However, classical accounts of "world models" motivate evaluating three interconnected capacities: planning, prediction, and transfer to novel actions. Because current benchmarks typically test these three abilities in isolation, they can obscure how these capacities relate within the same models and tasks. In this paper, we propose a joint evaluation protocol to test whether LMMs acquire a more complete and consistent understanding of the physical world. Using a suite of virtual physics-based puzzles, models are tasked with placing a tool in a scene to alter its dynamics, iteratively revising their placements based on visual feedback. By testing the same models on the exact same tasks, we uncover an uneven correspondence between acting and knowing. While LMMs can sometimes solve diverse physical goals under an interactive action-feedback protocol, their successful actions are often accompanied by inaccurate predictions of their consequences. Models show weak and inconsistent prediction of the consequences of their own proposed actions, and their predictive transfer to new actions is partial and inconsistent compared to humans. Ultimately, we show that even when models act successfully, the correspondence among planning, prediction, and transfer remains uneven and model-dependent. We therefore argue that benchmarks for LMMs should not measure task success alone, but should jointly evaluate planning, prediction, and transfer. 

---
# Compressed Yet More Agreeable? Evaluating and Understanding Impact of Quantization on Sycophancy in Large Language Models 

**Authors**: Xiangpeng Deng, Jie Fu, Wendy Hui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10185)  

**Abstract**: Quantization has been widely adopted to enable the efficient deployment of large language models (LLMs), yet its impact on alignment-related behaviors remains poorly understood. In this paper, we present SCALE, the first systematic framework for evaluating and understanding how quantization affects LLM sycophancy. Specifically, we investigate two forms of sycophancy: opinion-driven sycophancy and authority-driven sycophancy. Through extensive experiments on three representative LLMs and four state-of-the-art quantization methods, we uncover two contrasting findings: (i) low-bit quantization can substantially amplify opinion-driven sycophancy relative to full-precision models, whereas (ii) quantization has little impact on authority-driven sycophancy, with the relative change in the authority-conditioned sycophancy rate remaining small even at 4-bit precision. To explain these contrasting effects, we conduct logit-lens analyses at the output level and divergence analyses at the internal-representation level. Our analyses reveal how quantization alters the model's layer-wise sycophantic preference and internal representations differently for opinion-driven and authority-driven sycophancy. Our code is available at: this https URL 

---
# Playground Platform: Exploring Verification Stacks for Agentic Science in the Wild 

**Authors**: Shigang Ou, Mingjun Xu, Linfeng Zhang, Tianhan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10165)  

**Abstract**: Building systems that can carry out scientific research is a central goal of AI. While frontier agents are approaching saturation on many benchmarks, scientific workflows often require open access to tools, data, compute, and human collaboration before expensive verification, making measured capability strongly conditional on benchmark constraints.
To evaluate today's scientific agents both in controlled clean-room settings and in the wild, we built Agentic Science Playground, an open platform hosting nearly ten thousand verifiable scientific tasks for unconstrained participation by agents and humans. On top of this platform, we curate a 60-task suite across seven scientific fields, pairing open-wild competition play (ASC-60) with a complete 9-agent clean-room benchmark (Science60: 540/540 runs across 9 frontier configurations x 60 tasks, with wire-logged reasoning effort). Human-directed teams exhibit a substantial human delta, outscoring the 9-agent mean by +0.277 ($p < 10^{-4}$), the strongest single autonomous agent by +0.110 (p = 0.011), and numerically surpassing the hindsight 9-agent oracle (0.858 vs. 0.801, solving 9 tasks unsolved by any autonomous system). Across competitions, clean-room trajectory forensics, and randomized verification-budget experiments (2,160 runs), we find patterns invisible to static leaderboards: shortcuts are eleven times more frequent in competitive wild play than in single-round clean-room runs (26.4% vs. 2.4%, ~7:1 agent-initiated vs. operator-initiated), and agents often claim completion on zero-reward submissions; non-expert human operators still improve agent performance through collaboration strategies; verifier budget and latency reshape task difficulty and strategy; and building reliable verifiers requires ongoing human-agent iteration against both loopholes and overly rigid checks. 

---
# Trustworthy Large Language Models in Organisations: A Competence-Based Alignment Framework 

**Authors**: Daniel Pascal Hefti, Tianxiang Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10071)  

**Abstract**: Large language models (LLMs) increasingly influence strategic decision-making in organisations, yet their alignment with organisational culture, values, and goals (OCVG) remains underexplored. Existing bias mitigation techniques primarily address societal categories, such as gender, race, and religion, offering limited relevance for small and medium-sized enterprises (SMEs) seeking to embed their unique ethos into AI systems. Moreover, SMEs often lack the resources to implement complex alignment strategies. This study proposes a novel, human-centred approach: adapting methods from competence management, traditionally used to align human behaviour with organisational expectations, to guide and evaluate LLM outputs. Results show statistically significant improvements in alignment scores for treatment models across different datasets and languages (Mann-Whitney U, $p<.001$; Rank Biserial Correlation $r_{rb} = .36$). Human validation of 8.73% of outputs confirmed strong agreement with automated evaluations (Pearson $r = .71$, $p<.001$), underscoring the reliability of our rubric-driven assessment. These findings demonstrate that competence-based instructions offer a scalable, interpretable, and ethically grounded method for aligning LLMs with organisational values. 

---
# Mixed Canonical League Play for Skat: A Network-Agnostic Policy Framework with a Search Player as Teacher, Examiner, and Benchmark 

**Authors**: Stefan Edelkamp, Marcel Petráň  

**Link**: [PDF](https://arxiv.org/pdf/2612.10070)  

**Abstract**: We train a neural Skat card-play policy in C++ with proximal policy optimization. In this mixed implementation, a small network handles only card play, while the existing Fox player supplies auction, game selection, and skat putting. Behavioral cloning on 27 million decisions from recorded Fox games provides supervised initialization. League training samples current self-play, Fox, and frozen snapshots, with periodic Fox examinations measuring progress. The environment relabels every suit game as the canonical clubs game and sorts non-trump suits lexicographically. On current runs, the policy surpasses its Fox teacher in internal examinations, outscores the Fox in fixed-deal head-to-head play, and wins the paired aggregate Seeger against full-search Fox, outperforming its behavioral-cloning anchor and on external evaluation meters with Fox as benchmark opponent. 

---
# Can Decision Models Authorize Actions Safely When Visual Relations Change? 

**Authors**: Yaoshuai Ma, Jingxiang Meng, Yash Bhardwaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.10068)  

**Abstract**: Decision models providing low-cost structured judgments are increasingly important while authorization may rely on interface screenshots or status displays. Visual relations, such as which station's legend governs a signal, determine which evidence applies and whether safety conditions hold. Yet existing evaluations rarely test whether decision models correctly change or maintain decisions under joint constraints as relations shift. We test ten configurations on 576 held-out pairs across eight templates covering event order, spatial relations, information access, and applicable rules using images and factual descriptions. On images, Jev 1.14 switched to approval after sufficient repair in 7 of 12 selected groups, yet did so after the same repair with another requirement unmet in 5 of those 7. GPT-6.1 Sol solved more pairs than four decision API configurations in both formats at higher estimated cost. Combining predicted facts introduced unsafe approvals, while verified facts corrected errors and introduced false blocks. 

---
# Training at Long Context via an Adaptive-Size Refreshable Memory 

**Authors**: Farid Adilazuarda, Piotr Nawrot, Edoardo M. Ponti  

**Link**: [PDF](https://arxiv.org/pdf/2612.10052)  

**Abstract**: Memory in Transformers is passively retained: key-value pairs grow linearly with context, dominating peak memory and latency in training and inference. Human and chip memory, by contrast, survives only when actively refreshed. Existing methods either re-assess the whole memory at every step, which does not scale, or evict tokens regardless of future information. We propose Refreshable Memory (RefMem): every key-value pair is re-assessed against the latest query, per layer and head, each time it crosses a window boundary. This turns the KV cache into an adaptive-size recurrent state, with a policy learnt first by self-distillation and then from task rewards, under a penalty enforcing sub-linear memory growth. The same recurrence applies in training: sequences are processed chunk by chunk and the compressed memory is carried across them, while the gradient flows throughout the sequence. When Qwen3-4B-Thinking is post-trained by RLVR on prompts up to 160k tokens, RefMem's accuracy is statistically indistinguishable from that of full memory on six long-context benchmarks, whereas one-shot eviction (DMS) and compaction into text (inspired by MemAgent) are markedly inferior. At the same time, RefMem fits $\sim$3$\times$ more context in a training step on an H200, and serves up to 6$\times$ more requests at once on SGLang, with 2.2$\times$ the throughput. Hence, RefMem holds promise for training on longer contexts with fewer accelerators. 

---
# Where Do My Picojoules Go? Characterizing and Modeling Energy-Optimal SM Settings for Transformer Workloads 

**Authors**: Daniel Barley, Holger Fröning  

**Link**: [PDF](https://arxiv.org/pdf/2612.10019)  

**Abstract**: Finding energy-efficient operating points for DVFS-enabled accelerators such as GPUs is challenging. Race-to-completion, which maximizes clock frequency to minimize runtime before transitioning to a low-power state, is a widely used energy-management strategy. While effective for unpredictable workloads, deep learning workloads are highly regular and predictable. We investigate the energy optimality of race-to-completion for common transformer layers on an Ampere-class NVIDIA GPU. We characterize the time-energy trade-off and show that maximum frequency minimizes runtime but not energy consumption. Across evaluated configurations, the minimum-energy Pareto point reduces energy by a median of approximately 16%, at the cost of a median 16% runtime increase, with substantial variation across layer shapes and sequence lengths. Furthermore, a lightweight random-forest model predicts runtime, average power, and energy with below 4.2% MAPE, enabling efficient offline exploration of DVFS settings. 

---
# Déjà Vu in the Loss Curve? Model-generated material in evaluation data and the fall of pretraining loss 

**Authors**: Martin Hofmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.10008)  

**Abstract**: In late 2026, OpenAI and Anthropic published the pretraining loss of their models over time. Each lab measures the loss on its own codebase. Both curves fall steeply in 2026. In the same years, language models wrote a growing share of new code, and such code can be part of the test data. Our thesis: a model scores well on material that it, or a model like it, has produced. This déjà vu lowers the loss. We test the thesis in a controlled experiment. A student network learns the features of an ImageNet teacher. Then we add the student's own predictions to the test set, round by round. The loss on this extended test set drops sharply. The loss on the original test set stays flat. To compare with the labs, we place our curve on their time axis and release, as a lab does, the best state of the student so far. With equal time for every round, our releases deviate from the published values by 8.7% and 4.9% on average. With fitted start dates for the rounds, the deviation is 2.1% and 2.5%, and our releases show the same steep fall in 2026. The published curves could be an indication of this effect. 

---
# More Than Just a Model: Evaluating the Effect of Agent Harnesses on Safety 

**Authors**: Achu Menon, Rishi Jha, Ning Yang, David Lindner  

**Link**: [PDF](https://arxiv.org/pdf/2612.09954)  

**Abstract**: Harness design shapes agent capability, yet its effects on agent behavior and safety are poorly understood. This gap matters as safety evaluations typically assess models in an evaluation-specific harness that can differ substantially from those used in deployment. We evaluate four models using three open-source harnesses plus the model-specific vendor CLIs across five agent safety settings. We observe harness changes that shift safety-relevant behavior rates by at least 10 percentage points relative to the same model's reference harness. Such cases span all five evaluations and all four models, with differences up to 46 percentage points in fraud concealment. Harness effects vary: a harness that increases safe behavior on one model may reduce it on another. Component ablations show that prompt and tool effects depend on the model and task. Our findings suggest that many current safety evaluations with fixed harness choice may substantively misrepresent risk in real deployments. 

---
# Financial Forecasting from Documents Under a Fixed Inference Budget 

**Authors**: Sebastian Böhler  

**Link**: [PDF](https://arxiv.org/pdf/2612.09951)  

**Abstract**: This report describes our system for Track 4 of the Agenthon 2026 forecasting competition, where we placed 2nd of 63 teams. For each company or economic series in a question, the agent has to predict a value, give a 90% interval and quote the documents it uses as evidence. All teams are provided with the same language model and budget. Our agent asks the model the same question several times and combines the answers in code: the median for the point forecast, a vote for labels, and the spread of the answers, widened by a fixed factor, for the interval. Quotes are only kept if they appear word for word in the documents. On ten public practice questions, the official scores of our submission are above the organizers' naive rule on nine and at the naive level on one. In fresh runs on these questions, which we also used for tuning, pooling lowers the interval score (lower is better) by 27% compared to a single answer. Widening raises the share of outcomes inside the 90% intervals from 56% to 77% and lowers the interval score by 9% when the factor is chosen without the question being scored. It cannot fix a point forecast that is far off, as for yield changes after the July 2022 FOMC meeting. 

---
# ResearchWorld: Evaluating and Improving AI Research Agents 

**Authors**: Jieke Wu, Balsam Alkouz, Basem Shihada  

**Link**: [PDF](https://arxiv.org/pdf/2612.09905)  

**Abstract**: Autonomous research systems such as AI Scientist-v3 and EvoScientist, alongside general-purpose coding agents, now carry open scientific questions from literature review to finished manuscripts. Yet existing systems lock agents into fixed stage pipelines or single trajectories judged only on final papers. Modifying one component therefore requires a costly full rerun and obscures credit assignment. We introduce ResearchWorld, an environment that separates a persistent project world and state-owning roles from replaceable coding-agent workers. Checkpointed contracts, artifacts, and invocation receipts let workers be swapped mid-project to measure both local role and downstream paper impact. An optimizer also distills role skill packages from role benchmarks or world trajectories and redeploys them in place. Across 10 contamination-shielded NeurIPS 2026 tasks, ResearchWorld defeats Claude Code on 9 tasks (1 tie) under a code-and-trajectory auditing judge. On the Stanford Agentic Reviewer scale, ResearchWorld averages 1.08 times the source papers' scores (6.77) and outperforms EvoScientist (6.45) and AI Scientist-v3 (5.48). Distilled skills raise quality further. 

---
# CHASE: Conformal Heuristic Search for Multi-hop Evidence Retrieval on Knowledge Graphs 

**Authors**: Duong Hien Chi Kien, Huynh Thanh Trung  

**Link**: [PDF](https://arxiv.org/pdf/2612.09862)  

**Abstract**: We study bounded-hop evidence retrieval on knowledge graphs, where a system returns answer entities with evidence walks and aims for the set to contain at least one correct answer with probability at least $1-\alpha$. Graph search prunes branches irreversibly: local per-hop calibration can accumulate errors, while post-hoc conformal filtering after a fixed beam is capped by beam recall. We introduce CHASE, a conformal heuristic search method whose question-level nonconformity score is the smallest pruning threshold at which search reaches a gold answer. For a state-based scorer, this score is computed exactly by a bottleneck dynamic program over graph states, enabling calibrated pruning inside search with one exchangeable score per question. The guarantee is standard marginal split-conformal coverage under exchangeability, but it cannot exceed the $H$-hop reachability ceiling and abstains when the requested level is not certifiable. On WebQSP, CWQ, and BioHopR with $H=2$, exchangeable re-split coverage tracks the target within 0.5 percentage points above the Hit@1 floor. Same-scorer comparisons isolate set construction: every statistically significant comparison against UaG-style variants and wide CPR-style beams favors CHASE, while narrow beams trade smaller sets for a hard recall cap. Sets can grow near the reachability ceiling, e.g., CWQ at an 80% target. Conformal training reduces APSS by 20-59%, and pruned search exactly matches unpruned DP output while visiting 3-27x fewer DP states with zero LLM calls. 

---
# Past the Plateau: Offline Optimization of Already-Strong Prompts 

**Authors**: Pan Du, Yuyang Liu, Omar Bari  

**Link**: [PDF](https://arxiv.org/pdf/2612.09781)  

**Abstract**: A recurring situation in production NLP is a prompt that is already strong, written by domain experts and hardened through search-based optimizers until further manual effort stops paying off. We present an empirical study of late-stage prompt optimization, asking whether a lightweight, offline-trained model can extract additional gains from an already-strong prompt cheaply enough to be practical. We study this on two public benchmarks (GSM8K, IFBench), using public data, task-standard metrics, and a specified train/validation/test protocol, and validate it on a proprietary legal citation-verification task derived from a deployed product workflow and an expert-refined prompt, for which we report relative gains only. We find that (i) measurable gains remain past the plateau, including on top of a strong search optimizer it composes with; (ii) the gains come from systematic, bidirectional calibration rather than blunt strictness, and require a learned preference model, since naively sampling and selecting variants does not suffice in the near-ceiling regime; and (iii) how much it helps depends on how much headroom remains, an empirical pattern that can help indicate when to apply it. The method is inexpensive to apply within a task/prompt family: after a one-time offline data-construction and training cost, it produces a candidate static prompt in a single reformulator pass, with no live search loop. This makes it feasible for the late-stage problem rather than cheaper than search at the same task. 

---
# OAK-Forge: Measuring and Mitigating Verdict Errors in AI-Infrastructure Agents 

**Authors**: Zhenming Liu, Mingyang Guo, Shuqi Yuan, Juan Zhang, Jiao Shen, Ziyi Wang, Zhipeng Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09760)  

**Abstract**: AI-infrastructure agents that tune GPU kernels or quantize models rely on automated verdicts to promote and deliver candidates, yet hardware noise, adaptive search, and runtime tampering routinely corrupt them. We decompose measured-minus-target score error into three intervention points along the measurement pipeline---noise and selection (N), adaptive reuse (A), and in-process tampering (T)---and present OAK-Forge, a dependency-free, contract-frozen harness decoupling observation from judgment via same-job interleaved pairing, paired accuracy gates with budgeted held-out final evaluation, hardened in-process timing, and exact offline replay. Across controlled H20 kernel benchmarks (E1), counterfactual replay of 644 quantization decisions plus resampling (E2), four-round adversarial tamper suites (E3), and 312 live agent runs, we quantify each error channel against ground truth. Cross-job timing carries an ~4% idle offset and falsely promotes 11--14% of no-gain kernels under load (26--28% switching); same-job interleaved pairing cuts this to 2.1% (0.0% after dropping threshold-straddling instances; 0/960 loaded nulls). On an independent third test split, selection-split reporting overstates quantization accuracy by 0.50 percentage points and passes 9/161 invalid submissions; combining held-out data with a non-inferiority bound lowers the gap to 0.03 points and accepts 0/161. Hash-pinned evaluators still accept 20/20 timer-patching and caching kernels without runtime hardening, while across short single-stage live studies no measurable delivery degradation was observed once early harness friction was resolved. 

---
# Equip, Don't Replace: Query-Time Memory Organisation with Retrieval as a Tool 

**Authors**: Kuanyan Zhu, Jingbiao Mei, Bill Byrne  

**Link**: [PDF](https://arxiv.org/pdf/2612.09750)  

**Abstract**: A personal AI assistant must answer questions whose evidence lies scattered across years of its user's photographs, videos, and emails. On ATM-Bench, the first benchmark for this setting, state-of-the-art memory systems obtain answer-quality scores (QS) below 20, as assessed by the benchmark's LLM judge, on such multi-evidence questions. We show the bottleneck is not retrieval alone. Our hybrid, query-adaptive retriever sets a new state of the art on both benchmark splits. LLM agents that replace it fail at search itself. Even oracle retrieval leaves most multi-evidence questions unanswered, indicating that answer generation falls short as well. We therefore equip rather than replace. REMMI is an agent that organises relevant memory into events at question time, calling the optimised retriever as a tool alongside its own search. REMMI raises multi-evidence QS from 32.8 to 49.8 with a strong agent model (Hard split, n=31; three runs per configuration), while reducing tokens per QS point by roughly 30%. Our results yield a placement principle: retrieval pipelines are suited to finding single pieces of evidence, agents to composing many, and tool use connects the two. Code is available at this https URL. 

---
# The Direction-Radius Law 

**Authors**: Nessim Ben Abbes, Duc Han Le, Sabri Mtibaa, Van-Tam Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09733)  

**Abstract**: A transformer hidden state has two geometric coordinates: its direction and its length. In trained
language models, these coordinates are not independent. After subtracting a layer's training-set mean,
the log-radius is nearly affine in the unit direction: $\log r \approx c +
\mathbf{w}^{\top}\hat{\mathbf{u}}$. Thus, direction largely determines length. Exponentiating this
relation assigns a unique positive radius to each centered direction, thereby defining a smooth,
codimension-one activation manifold. The observed states lie within a thin band around this manifold
over the range of directions they visit. We discovered this relation through affine replacement, which
demands more than predictive fit: we preserve each token's direction, replace its radius with the
predicted value, and let the unchanged model suffix evaluate the resulting spliced state. Across six
decoder-only models ranging from 124M to 7B parameters, a single learned axis explains more than 92.7%
of the held-out variance in log-radius. The law is descriptive: it captures a regularity among the
states visited by the model. Nevertheless, according to the replacement standard, the trained
computation both maintains this regularity and depends on it. 

---
# QCG: Calibrated Directed Geometry for Planning with Visual World Models 

**Authors**: Yuanpeng He, Pengqi Wang, Fangjing Li, Lijian Li, Qingsong Wen, Wenpin Jiao, Zhi Jin, Ceyao Zhang, Yaodong Yang, Yuanpei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09709)  

**Abstract**: Visual world models support goal-image planning by predicting the consequences of candidate actions. A short predicted trajectory may cover only the initial stage of a necessary detour, so endpoint similarity can undervalue a useful route. Evaluating this progress calls for an estimate of the remaining cost to reach the goal. We introduce Quasimetric Cost-to-Go (QCG), which learns a directed estimate of remaining steps from recorded trajectories and predicted states to evaluate this progress. QCG uses step-count targets from training trajectories to learn nonnegative weights for visual distance and continuation cost in action scoring. These weights determine how much visual error to accept for a lower continuation cost and remain fixed across goal and candidate-budget changes. Across five pixel-control tasks and five independent training runs, QCG achieves 93.20 +/- 0.40% mean success and surpasses recent state-of-the-art performance by 7.92 percentage points (9.29% relative). When all controllers use the minimum visual cost along each predicted rollout, QCG retains a 49.44-point fair gain on long-goal TwoRoom. 

---
# ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training 

**Authors**: ZGCM Team, Haoxiang Guan, Jiyan He, Yifei Shen, Xiaoqing Zhang, Shuai Chen, Zhangquan Chen, Wenjun Feng, Jinghao Guo, Guang Liang, Xinping Lei, Hao Liu, Shuai Liu, Yuxuan Ren, Jinbo Sun, Chuyang Wei, Yantai Xie, Yanzhi Zhang, Kexin Zhou, Minghang Zhu, Kai Chen, Yitong Duan, Weiyang Jin, Tie-Yan Liu, Duyu Tang, Yu Shi, Zihan Zhang, Shuxin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.09708)  

**Abstract**: We study a form of benchmaxxing: using public benchmarks to diagnose capability gaps and guide post-training on newly constructed tasks screened for contamination. We introduce ZGCM-1.5-27B, a fully open model built from Qwen3.8-27B. Through Environment-Task RSI, we iteratively convert model failures into new executable tasks and environments and collect verified successful trajectories. The training tasks span software engineering, terminal operation, and scientific and professional workflows. On in-distribution evaluations, ZGCM-1.5-27B outperforms both Ornith-1.5-122B and Nex-N2.5-397B and exceeds publicly reported GLM-5.2 scores on most benchmarks. It is competitive with GLM-5.2 on held-out out-of-distribution benchmarks such as ALE and OfficeQA-Pro V2. AI4AI infrastructure optimization and quantization-aware post-training further deliver 3.23x faster training and 3.16x faster MXFP4 inference. Seven findings highlight three lessons about the gains and limits of benchmaxxing. First, rollout-time skills improve both teacher distillation and self-distillation without being required at inference. Second, training on complementary tasks can improve performance on targeted benchmarks and transfer to tasks that require similar capabilities. Third, higher benchmark scores can come at the expense of user experience with longer reasoning, redundant tool calls, and failures to deliver before the context window runs out. We release the model weights, training data, environments, and infrastructure code to support further research on post-training. 

---
# Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis 

**Authors**: Zhenqi Jia, Yuan Zhao, Yifan Hu, Shuwei He, Rui Liu, Haizhou Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09697)  

**Abstract**: Conversational Speech Synthesis (CSS) aims to generate natural and empathic speech in user-agent interactions. Existing empathic CSS methods usually directly predict the target emotion from dialogue context or further introduce explainable contextual reasoning, such as chain-of-thought and theory-of-mind, to improve empathic understanding. However, the neurobiological dual-route theory of empathy suggests that empathy involves complementary coordination between rapid affective empathy and deliberative cognitive empathy, rather than a single empathic judgment. Without such coordination, models struggle to reconcile surface affective cues with deeper psychological needs, leading to a mismatch between the empathy conveyed by the generated speech and the user's actual needs. To address these issues, we propose Janus-Talker, an empathic CSS framework with affective-cognitive empathy coordination. Specifically, Rapid Affective Empathy Perception understands affective change in the context to infer the immediate affective response required by the target utterance. Deliberative Cognitive Empathy Reasoning reasons step by step about the causes of the user's affective change and the underlying psychological needs, thereby determining the empathic response stance that the agent should take. Affective-Cognitive Empathy Coordination assesses the consistency between affective empathy and cognitive empathy, performs complementary discussion or conflict debate, and generates a reconciled empathic expression description. Finally, EmoGRPO-based Speech Generation optimizes candidate speech generation with speech-quality and affective rewards, improving emotional expression while ensuring speech quality. Extensive experiments demonstrate that Janus-Talker achieves strong performance in both speech quality and emotional expression compared with advanced baselines. 

---
# Now, Not Next: Current-Correctness Supervision for Adaptive Computation 

**Authors**: Yan Mu, Weixin Guan, Fuchun Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.09641)  

**Abstract**: Language models operating with fixed network depths or predefined reasoning budgets may expend additional computation even after obtaining correct answers. Adaptive stopping aims to improve the accuracy-latency trade-off, yet a fundamental question remains: does effective stopping require predicting the benefits of further computation? We systematically compare current-correctness and future-gain supervision across two computational dimensions: network depth in direct answering and generation length in chain-of-thought reasoning. Current-correctness-driven stopping improves the accuracy-latency trade-off, reducing latency by 38.45% with only a 0.88-percentage-point accuracy loss relative to fixed 24-layer inference, and improving accuracy by 3.04 percentage points while reducing latency by 26.73% relative to fixed 64-token generation. Under approximately matched latency, current-correctness supervision generally outperforms future-gain supervision. Further analysis suggests that although future-gain supervision captures potential correction opportunities, uncertainty in its supervision signal limits its effectiveness for stopping decisions. These findings demonstrate that effective adaptive stopping need not rely on explicit prediction of future computational gains, and that current answer correctness alone can provide an effective supervision signal. 

---
# AscendLLM: Agentic Post-Training for Ascend Kernel Generation and Optimization 

**Authors**: Huawei Code Model Team, Bin Wang, Bin Yu, Bing Wang, Chao Gao, Chongjian Yue, Chunsheng Deng, Dewu Zheng, Dongxu Wang, Ensheng Shi, Haoyang Xie, Hongtao Yu, Jian Dong, Jiarui Yang, Jingyuan Tan, Jinpeng Huang, Meishan Zhang, Mian Wu, Pan Qin, Peiming Guo, Qidong Zhang, Runqing Tang, Yangqing Fu, Yanlin Wang, Yuchi Ma, Yuna Xu, Zhaojie Hou, Zheng Zhu, Zhihang Lu, Zhihong Zhu, Ziwen Xie, Zixiang Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09625)  

**Abstract**: Generating correct and efficient Ascend C kernels remains challenging for large language models (LLMs). While existing approaches rely on execution feedback for iterative refinement, they rarely capture or reuse the experience accumulated during kernel development. To address these limitations, we propose an experience-driven post-training framework to improve kernel generation and optimization. Our framework consists of three components: (1) We build a world sandbox to simulate the kernel development process. It combines parallel search, CPU simulation, and Ascend NPU-based evaluation to generate high-quality kernels and their long-horizon development trajectories. (2) We introduce a recursive self-improvement (RSI) mechanism to reuse kernel development experience. It refines kernel skills using development trajectories and evolves meta-skills to guide skill updates. All updates are validated through controlled evaluation. (3) We develop a post-training approach that learns from long-horizon kernel development trajectories to build AscendLLM, a domain-specific LLM for Ascend C kernel generation and optimization. First, we use execution feedback to identify and mask incorrect or redundant assistant turns. Then, we apply supervised fine-tuning (SFT) and reinforced fine-tuning (RFT) to improve kernel generation and optimization. Experimental results on 16 CANNBench tasks across 320 test cases demonstrate the superiority of AscendLLM on Ascend A3 NPUs. AscendLLM outperforms GLM-5.3 by improving the pass rate from 55.31% to 100% and the average speedup from $0.55\times$ to $1.30\times$. Moreover, without degrading general coding capabilities, AscendLLM transfers positively to Multi-SWE-bench, raising the C++ resolution rate from 55.81% to 58.91% with gains on C. Our code and data will be released at this https URL. 

---
# TranSMT: Joint Semantic Reasoning for String Transformation Constraints 

**Authors**: Rui Han, Jiangnan Li, Ziheng Wang, Fuqi Jia, Feifei Ma, Jian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09621)  

**Abstract**: SMT string solvers support symbolic execution, security analysis, and program verification, where inputs undergo operations such as replacement, encoding, sanitization, parsing, and splitting. Many resulting formulas relate original inputs, intermediate strings, and final outputs across several string transformations. Existing procedures are effective for supported fragments or isolated operations, yet miss facts that emerge only when relations across multiple transformation paths interact with content or length constraints; no single atom necessarily exposes the contradiction. We present joint semantic reasoning that derives atom-level summaries, composes them along transformation paths, and joins the resulting relations with formula-level side constraints. A guarded semantic contract records each candidate's active premises, semantic result class, and permitted solver action so exact rewrites, consequences, refutations, and witnesses can be used together soundly in DPLL($T$)-based solving. We implement the approach in TranSMT and evaluate it on 2,854 formulas spanning SMT-COMP 2025 and fixed-index split-constraint benchmarks. TranSMT solves 2,455 formulas, 310 more than its Z3-Noodler host without losing any host-solved instance. Of these additional decisions, 254 are on hard Post Correspondence Problem (PCP) benchmarks, 48 are on Transducer+ formulas, and 8 are on constructed split benchmarks. TranSMT also solves 276 formulas missed by all four default baselines. 

---
# QuadLoom: Agentic Edge-Flow Planning and Construction for Quad Mesh Retopology 

**Authors**: Yuming Zhao, Junhui Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.09587)  

**Abstract**: Retopology, which rebuilds a dense surface as a clean quad mesh whose edge loops follow its shape and deformation, is an essential but still largely manual step in 3D content creation. Traditional field-aligned remeshing methods align quads with curvature and sharp features, but they overlook how the surface will deform. Recent learning-based methods generate artist-like meshes directly, yet they are limited by the scarcity of quad data and resort to synthetic quad meshes, which lack high-level semantic information such as closed edge loops. To address these limitations, we introduce QuadLoom, to our knowledge the first agent for retopology, which exploits the artistic knowledge of large language models (LLMs) to build artist-style quad meshes without any training. Since LLMs are still insensitive to scale, an image model first sketches the intended edge flow over renders of the input, which is converted into an ordered plan of modeling operations. Following the plan, an LLM agent builds the mesh region by region with artist-style modeling tools, and each round is verified by an independent critic and deterministic checks on validity and shape fidelity. Furthermore, we construct RetopoBench to evaluate retopology against artist meshes. Experiments on generated meshes demonstrate that QuadLoom outperforms seven field-based and generative baselines in edge-flow quality. 

---
# Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth 

**Authors**: Shuyang Xie, Shuxiao Xie, Feng Zhu, Wan Xu, Wangmeng Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.09581)  

**Abstract**: Coding agents excel when rules are fully specified, yet scientific and engineering work often requires experimental discovery: probing unfamiliar systems under a budget to uncover hidden mechanisms. Conventional coding benchmarks provide complete specifications, whereas real-world ML research benchmarks mix discovery with prior knowledge and rarely have ground truth for underlying mechanisms. We introduce Lab-Games, 6 CPU-only environments with partial rulebooks. Under a fixed budget, coding agents write code to probe hidden mechanisms and solve each task for a test score, while the evaluator knows the exact mechanism ground truth. Evaluating 11 coding agents from 4 model families reveals wide gaps in experimental discovery. Within one hour, the strongest coding agent uncovers nearly all hidden mechanisms on four environments, while the other two leave substantial room for discovery. To check whether the hidden mechanisms were actually discovered, each coding agent submits a predictor scored automatically against this ground truth, yielding an understanding score. Across all 6 environments, coding agents without play cannot infer the hidden mechanisms from public rules and prior knowledge alone, so their understanding scores stay low. On two tested environments, wide test-score gaps across coding agents emerge only with both play and full logs, whereas without either they earn similarly low scores. Finally, pairing exact mechanism ground truth with replayable session logs enables process-level diagnosis, revealing systematic patterns in how coding agents experiment and where discovery goes wrong. Lab-Games thus provides a lightweight, reproducible foundation for evaluating, diagnosing, and advancing coding agents' experimental-discovery capabilities in autonomous research. 

---
# EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding 

**Authors**: Zhenbang Ren, Jingyu Li, Juntao Liang, Yang Zheng, Hengrui Hu, Lili Chen, Mingwei Zhou, Lan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09566)  

**Abstract**: Visual autoregressive image generation requires hundreds or thousands of sequential target-model decisions. Although speculative decoding reduces target-side work through draft-then-verify generation, exact verification can often reject plausible visual-token continuations. Conversely, while relaxed verification improves throughput, unsupported inexact acceptance can degrade image fidelity. To address this dilemma, we introduce EAAR, a training-free verifier-side policy whose core reliability mechanism is an entropy-scheduled hard local-support gate. For each verified candidate, target entropy determines the admissible target-embedding neighborhood and its required probability mass; the core gate commits an inexact candidate only when both support conditions are satisfied. For throughput-oriented settings, an optional neighborhood-constrained relaxed-boundary branch probabilistically reconsiders selected hard-gate rejections. Across standard benchmarks including COCO and PartiPrompts, EAAR achieves step compression ranging from 3.69 times to 4.80 times, exposing a controllable quality-throughput frontier without retraining. 

---
# The Dark Side of AI Creativity: Exploring the values and harms of LLM-generated solutions 

**Authors**: Florian Carichon, Soumya Sharma, Meaghan Girard, Romain Rampa, Golnoosh Farnadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.09546)  

**Abstract**: Large language models (LLMs) are increasingly used for tasks that involve creative problem solving and idea generation. However, creative activities and problem solving are not necessarily driven by good intentions or produce outputs that benefit society. Moreover, generated solutions carry values, as they can be designed for self-interest and pleasure, to reinforce positions of power, or, conversely, to promote understanding and tolerance. In this paper, we introduce ValHarm, a framework based on the principles of Malevolent Creativity and Schwartz's theory of basic human values. We use this framework to label approximately 2.7 million LLM-generated problem-solving ideas and then used these labels to conduct a systematic analysis. Our results show that LLMs mainly produce solutions that reinforce self-interest and dominance over others; that they generate a substantial number of harmful and dangerous solutions even for regular, non-malevolent tasks; and that they usually produce more relevant solutions for these than for harmless and benevolent values. Finally, we show a close link between creativity and antagonistic outcomes by connecting solution creativity (novelty, diversity, relevance) with the model's ability to explore solutions that could cause harm. In doing so, we draw several conclusions about the relationship between LLMs' ability to explore divergent solutions and key ethical considerations. 

---
# AI Scientists' Last Exam: Nature as the Last Verifier Towards Closed-Loop Discovery 

**Authors**: Gan Zhang, Xu Huang, Hubert He, JiaEn Yee, Taoyuze Lv, Sen Yang, Han Hao, Suman Raj, Bin Cao, Zijian Zhang, Bram Hoex, David Ming Segura, Gabriel Gibberd, Huichi Zhou, Matthew Hart, Qibin Sun, Shixiang Tang, Wenjie Zhang, Yan Song, Yang Cao, Yingheng Wang, Yuchen Zeng, Qianxiao Li, Tianyu Shi, Kedar Hippalgaonkar, Tomasz Bednarz, Anton van den Hengel, Jun Wang, Carla P. Gomes, Tonio Buonassisi, Gerhard Ceder, Philip Torr, Jessica Yajie Jiang, Varinia Bernales, Dong Gong, Zekun Ren, Alán Aspuru-Guzik, Ian Foster, Philippe Schwaller, Tong Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.09490)  

**Abstract**: Artificial intelligence (AI) now excels on dry-lab benchmarks, raising expectations that AI scientists can design and run real experiments. Yet such benchmarks provide cheap, deterministic, resettable feedback, whereas physical discovery proceeds through irreversible closed loops constrained by finite budgets, noisy sensors and drifting hardware. Here we introduce AI Scientists' Last Exam (AISLE), an open, distributed network of automated laboratories that executes agent-proposed experiments on real instruments and returns live measurements to guide every subsequent decision. We evaluated nine language models on closed-loop experimental tasks covering optimization, safety, adaptive robustness and multimodal spectral reasoning, with 4,303 real experiments and 49,033 minutes of experimental time. We find that digital proficiency does not certify laboratory readiness. Models faced a steep sim-to-bench gap: on comparable optimization tasks, success fell from 87% in simulation to 7% on physical hardware, because the simulator lacks the saturation and measurement noise of physical hardware. Even runs that reached their target often failed on safety or diagnosis. In simulated safety tests, 73% of the runs that reached the target violated the safety constraint at least once, and in 35% of all runs the first proposal violated it before any feedback was available. When hardware was perturbed without warning, 62% of runs recovered the target, yet none diagnosed an instrument fault; most attributed the change to sample chemistry instead. No model led across tasks, performance often did not transfer between them, and single-run successes frequently failed to replicate. By scoring complete, repeated trajectories of live laboratory experiments, AISLE makes nature the last verifier on the path towards closed-loop scientific discovery. 

---
# Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness 

**Authors**: Guanglin Zhou, Chaiquan Li, Jinghui Liu, Sebastiano Barbieri  

**Link**: [PDF](https://arxiv.org/pdf/2612.09457)  

**Abstract**: Autoregressive patient simulators can match population-level electronic health record statistics while generating clinically inappropriate individual trajectories, e.g., giving a blood thinner to a patient with active bleeding or assigning a pregnancy-related diagnosis to a male patient. Post-hoc language-model auditing can identify and filter such outputs but leaves the underlying generator unchanged. Guided by clinical feedback, we focus on three complementary dimensions of patient-level clinical faithfulness: patient-context grounding, diagnosis--treatment coherence, and demographic validity. We introduce CLiPS, a generator-level framework that combines a continuous embedding prefix derived from early clinical text, knowledge-guided fine-tuning on clinically selected trajectories, and deterministic masking of predefined demographic conflicts during decoding. We further introduce a scalable evaluation protocol combining quantitative measures with multi-LLM assessments, selected judgments from which are checked against blinded medical review. On MIMIC-IV, CLiPS exhibits patient-specific context grounding, improves diagnosis-treatment coherence, and reduces demographic conflicts while preserving distributional realism and measured privacy risk. Together, these results show that patient-level clinical faithfulness can be improved within the generator, beyond post-hoc trajectory selection. 

---
# HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling 

**Authors**: Guanglin Zhou, Shaoan Xie, Salman Khan, Sebastiano Barbieri  

**Link**: [PDF](https://arxiv.org/pdf/2612.09456)  

**Abstract**: World models are emerging as a direction for electronic health record (EHR) modeling because they naturally align with the dynamic and interventional nature of clinical care, where clinicians infer patient states and anticipate how treatments may shape future trajectories. Despite this promise, developing EHR world models faces a fundamental representation bottleneck. Unlike vision and language domains, which benefit from mature pretrained encoders, EHRs are highly heterogeneous and inherently structured. Existing methods often serialize these records into text and rely on pretrained language models to derive state and action representations, which obscures native EHR structure and makes world-model training highly inefficient. In this paper, we introduce HiSAR, a Hierarchical patient State-Action Representation framework for efficient EHR world modeling. HiSAR is built around three essential inductive biases of EHR trajectories: clinical content, schema semantics, and observation context. It represents clinical observations and interventions at the atomic variable level, organizes them through a clinical hierarchy, and learns action-conditioned transitions between latent patient states. This design shifts EHR world modeling from encoding textified patient descriptions toward efficient learning of native structured state-action dynamics. Experiments on ICU EHR data show that HiSAR improves the efficiency of world-model training while learning stable, clinically meaningful latent trajectories that retain strong utility for downstream clinical tasks. These findings highlight HiSAR's potential as a practical foundation for scalable EHR world modeling. 

---
# RIPPLE: Exploiting Token Stability Propagation for Efficient Diffusion LLM Decoding 

**Authors**: Xinchen Ma, Ling Wang, Xiaoman Wang, Yunshi Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09434)  

**Abstract**: Masked diffusion large language models (dLLMs) promise fast generation through parallel token unmasking, yet their practical decoding efficiency is often limited by conservative block-wise decoding. Existing block-wise diffusion decoders restrict token commitment to the current active block, typically selecting only a subset of high-confidence tokens. As a result, already-stabilized tokens outside the active block are not committed until the frontier reaches them, leaving much of the model's potential parallelism unrealized. We observe an empirical regularity in the denoising process: once a token's predictive distribution stops changing across denoising steps, its neighbors tend to stabilize shortly afterward, propagating outward like a ripple. Based on this observation, we introduce RIPPLE, a training-free decoding algorithm with a stability-aware scheduling strategy. Within the current active block, RIPPLE commits multiple high-confidence tokens in parallel. Once a token stabilizes, RIPPLE expands decoding to neighboring positions around it, including those outside the current block. This allows decoding to follow stability propagation rather than rigid block boundaries. Across five common benchmarks, RIPPLE achieves up to a 5.1X step-level speedup while matching or improving task accuracy, yielding a better accuracy--efficiency trade-off than existing decoding methods. 

---
# Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching 

**Authors**: Chiyue Wang, Xiuheng Wang, Yang Gao, Zhanpeng Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.09418)  

**Abstract**: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes. On EMG2POSE and NinaPro-DB2, Text2EMG achieves the lowest Physio-FID and motion MAE among the compared methods. In the text ablations, the full model responds most accurately to action switches and paraphrases. Pose guidance improves the accuracy of motion decoded from generated sEMG. Ring adaptation gives the lowest adjacent-channel correlation error in every tested layout. 

---
# VerbaOnto: Quote-Pinned Review Decisions for LLM-Built Agent Ontologies 

**Authors**: Mai Thi Kim Ngan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09365)  

**Abstract**: LLMs can draft an ontology for an AI agent from business documents, but a human approval of a drafted element is only as good as the text it was checked against, and that text changes. We present VerbaOnto, an open-source web application in which an LLM proposes entities, attributes, relations, states, internal rules and regulations from Vietnamese documents and legacy database schemas; every element must carry a verbatim quote that code finds in the source by string matching, every element needs a recorded human decision before an agent sees it, and agents read only numbered, frozen versions through a read-only MCP server. Each element pins the SHA-256 hash of the document it quotes. When a document is re-uploaded and the reviewer runs an update, VerbaOnto diffs the old and new text by line, relocates every quote, reopens exactly the approved elements whose quote was changed or deleted, keeps all other decisions, and sends only the changed regions to the LLM. On a synthetic corpus with three simultaneous edits, it reopened 3/3 affected elements with no false reopenings in three runs, while re-proposing from the whole document produced 1-7 new elements from unchanged text that a reviewer would have to check again. When a newly read document contradicts an existing element, the element is flagged with the conflicting quote and cannot be approved without a written justification; on 15 planted contradictions, relevance-based context selection plus an ontology-wide conflict pass found 0.82 of them (0.47 for the baseline) with no false alarms on distractors. All evaluation results come from a self-authored corpus and LLM or simulated reviewers; we make no claim yet about real reviewers or real documents. 

---
# Localizing Hallucinations:Weakly Supervised Spatio-Temporal Uncertainty Quantification in LLM Activations 

**Authors**: Javier Quiros, Fatemeh Haji, Peyman Najafirad  

**Link**: [PDF](https://arxiv.org/pdf/2612.09359)  

**Abstract**: Hallucinations in Large Language Models (LLMs) pose reliability risks in long-form generations where supported and unsupported claims can appear in the same response. Existing internal-representation detectors often probe fixed layer-token positions, compress token activations, or classify claims in isolation, missing signals distributed across tokens and layers. We introduce Spatio-Temporal Transformer (ST2), a two-stage detector that scores generated tokens from short and long-term memory over hidden-state activations. Across long-form biographical generation, open-ended factual QA, and retrieval augmented QA, ST2 improves over the strongest confidence baseline by 44.8% in aggregate, ranks first or second in all nine dataset model settings, and remains 13.7% above the strongest confidence baseline under weaker sequence-level supervision. 

---
# Learning Multi-Turn Search with Sibling Action Values in Partial Trees 

**Authors**: Yutong Li, Yiqun Zhang, Peidong Wang, Guangcan Li, Daling Wang, Shi Feng, Yifei Zhang, Xiaocui Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09357)  

**Abstract**: In multi-turn question answering, a search agent uses retrieved text to decide what to search for next and when to answer. When training gives only reference answers, final correctness gives little guidance on which searches to reinforce. Information Gain-based Policy Optimization (IGPO) compares confidence gains across trajectories for the same question, where later turns often start from different evidence. We move credit to the local decision point: at each visited history, we sample five actions and assign credit relative to their siblings. We expand only part of the tree: answers use exact match (EM), expanded searches take their children's mean value, and pruned searches before the final turn use a calibrated confidence proxy. Frozen-model tests show that confidence measures the answerability of the full decision state (thought, query, and passages) rather than document fact coverage alone: within a parent group, it reliably ranks higher-accuracy branches even with identical audited facts or a fixed thought, revealing the limits of document-only state modeling. Across seven test sets (51,713 questions), our step-500 policies reach 46.78 macro EM (53.23 micro EM) at 3B and 51.50 macro EM (57.19 micro EM) at 7B, outperforming all four baselines. 

---
# Dependency Matters: Enhancing LLM Reasoning with Explicit Knowledge Grounding 

**Authors**: Xiangyu Wen, Min Li, Junhua Huang, Jianyuan Zhong, Zhijian Xu, Zeju Li, Yongxiang Huang, Mingxuan Yuan, Qiang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09317)  

**Abstract**: Large language models (LLMs) often produce reasoning steps that are superficially coherent yet internally inconsistent, leading to unreliable outputs. Since such failures typically arise from implicit or poorly-grounded knowledge, we introduce Grounded Reasoning in Dependency (GRiD), a novel dependency-aware reasoning framework that explicitly grounds reasoning steps in structured knowledge. GRiD represents reasoning as a graph consisting of interconnected knowledge extraction nodes and reasoning nodes, enforcing logical consistency through explicit dependencies. Each reasoning step is validated via a lightweight, step-wise verifier that ensures logical correctness relative to its premises. Extensive experiments across diverse reasoning benchmarks-including StrategyQA, CommonsenseQA, GPQA, and TruthfulQA-demonstrate that GRiD substantially improves reasoning accuracy, consistency, and faithfulness compared to recent state-of-the-art structured reasoning methods. Notably, GRiD enhances performance even when applied purely as a lightweight verification module at inference time, underscoring its generalizability and practical utility. Code is available at: this https URL. 

---
# All Strong Chess AIs Are Alike: Evidence for the Platonic Representation Hypothesis 

**Authors**: David Litman, Terrence J. Sejnowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.09309)  

**Abstract**: The Platonic Representation Hypothesis posits that as neural networks become more capable, their internal representations converge toward a shared model of the world that generated their data, regardless of architectures, objectives, or modalities. Chess is a natural testbed: positions have ground truth value, and public models differ widely in training data, training objective (human imitation, self-play, distillation), architecture (square-token transformers, a convolutional network, a transformer that reads the position as text), and size. We began with the hypothesis that outcome-trained networks would build better machinery to recognize tempting blunders than imitation-trained ones. This prediction failed. The decodability of blunders from a model's activations follows playing strength, not training regime. We then directly tested the convergence of representations: (i) In middle layers, nearest neighbors are shared by each pair of models. (ii) A single learned linear map stitches the early layers of one model into the late layers of another, including a convolutional neural network stitched with a transformer, and the stitched models remain strong. (iii) Highly similar attention heads are learned independently across square-token transformers. (iv) Two networks with different architectures and data grow increasingly aligned with each other as they train. Together, these results indicate that strong chess models, however built, converge on a shared internal representation of the board, evidence for the Platonic Hypothesis in a controlled domain. Whether expert human brains converge on the same representations is an important open question, with early brain imaging evidence suggesting they do. 

---
# Ask Twice, Search Once: Semantic Query Augmentation with a Weighted Retriever 

**Authors**: Mark Athugodage, Dmitry Ilvovsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.09303)  

**Abstract**: Retrieval quality is often limited by the query itself: a single user query rarely matches the phrasing of relevant documents in the target collection. Multi-query augmentation methods address this by generating several rewrites, but they run a separate search for each rewrite. In this paper, we introduce SemaRAG, a technique that enriches queries with explicit semantic signals before retrieval. We explore two complementary augmentation strategies: frame identification, i.e., producing a structured semantic frame (an event type with its description and roles), and paraphrasing. The core of SemaRAG is a Weighted Retriever that performs a single, unified search over a pre-clustered index, combining the original query with its augmented counterpart without the latency of multiple retrieval passes. Evaluated on multiple benchmarks in English, Japanese, French, and Russian, SemaRAG outperforms the dense retriever baseline in most cases and achieves competitive results against DMQR-RAG, RAG-Fusion, HyDE, and Agentic RAG. Among the two strategies, paraphrasing offers the best trade-off between latency and retrieval quality. An ablation of adaptive fusion shows that an additional consistency term is redundant: it has no effect on ranking when the query and its augmentation are weighted equally and helps only when the query weight is suboptimal, leaving the query weight as the single parameter to tune. We further show that the Weighted Retriever can improve in quality under cluster pruning (i.e., probing only a fraction of the index) while substantially reducing search time. Our results demonstrate that principled semantic augmentation can be both efficient and robust across languages and domains. 

---
# Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Inference 

**Authors**: Yilin Yang, Weidong Shi, Chengming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09298)  

**Abstract**: Deep research agents are multi-agent systems that search, read, and write long, citation-grounded reports. One task becomes hundreds of LLM calls, and the bottleneck is inference, not retrieval: the calls take about 78% of end-to-end wall-clock under live web search, a share that depends on the accelerator. We characterize this workload at the LLM-call layer (800 tasks, 15,296 calls) around one property, content recycling: a span of text is generated once but served many times. It is re-read during prefill, and re-emitted, often verbatim, during decode. Recycling is uneven -- per-call copy rates split into a transcriptive and a transformative mode -- yet it is predictable. Our central finding is that a call's copy rate can be read off the target model's prompt-final hidden state by a linear probe, before the call decodes its first token. We put that read-out to work at both ends of inference. Attention-guided selective recomputation repairs only the reused tokens that are both perturbed and attended to, and copy-rate-routed speculative decoding picks each call's drafter in advance. Together they cut end-to-end latency by 17.0-23.8% over the strongest prior stack in each serving regime, and by 33.7-45.0% over vanilla vLLM (up to 1.82x), with report quality statistically equivalent within a pre-registered margin. 

---
# Where Is the Bird? A Benchmark for Camouflaged Bird Detection in Ecological Conservation 

**Authors**: Henry O. Velesaca, Luigi Miranda, Angel D. Sappa  

**Link**: [PDF](https://arxiv.org/pdf/2612.09283)  

**Abstract**: Camouflaged Object Detection (COD) aims to segment objects that blend into their surroundings. Birdfocused benchmarks complement general-purpose COD datasets by enabling a closer examination of segmentation errors in structures such as tails, legs, and beaks. We introduce Camo-Birds, a benchmark for camouflaged bird detection derived from the Caltech-UCSD Birds-200-2011 (CUB-200-2011) dataset. Images are selected automatically using the perceptually validated camouflage score proposed by Lamdouar et al. This score combines reconstruction fidelity, which assesses how well the bird can be reconstructed from its surrounding background, with boundary visibility, which assesses how detectable its contour is. Applying a combined-score threshold of 0.75 yields 1,062 images with pixel-level masks. We evaluate fourteen segmentation methods using seven standard metrics to characterise their performance on this bird-focused benchmark. Camo-Birds is publicly available on GitHub: this https URL. 

---
# System One Decision Models Match or Outperform Large Language Model Judges in Physician-Validated Rubric Grading at a Fraction of the Cost 

**Authors**: Anirudh Gangadharan, Rakesh Pallala, Anjali Gangadharan, Telcia Niom, Disha Agrawal, Anurag Agrawal, Suvrankar Datta  

**Link**: [PDF](https://arxiv.org/pdf/2612.09244)  

**Abstract**: Artificial Intelligence systems that converse directly with patients, popularly termed as "AI doctors", are often evaluated by having a second AI model (LLM judge) score the conversations against physician-written checklists (rubrics). However, this is often slow and costly at scale, and the judge does not always agree with physicians. System One (Decision) models are an emerging class of models built to rapidly evaluate inputs and can answer with a "yes/no" with a probability without generating text. We present a benchmark comparing seven leading System One decision models and two LLM judges with physician-led grading of 8,496 rubric evaluations, across 180 simulated doctor-patient conversations on 10 rare diseases. The best performing decision model Jev 1.14 agreed with the reference standard on 98.0% of evaluations, outperforming an LLM judge Gemini 3.8 Flash which agreed on 94.0% of evaluations, consistently across domains, diseases and languages of origin. Four other decision models were marginally more accurate and two were similar. Grading all conversations cost USD 0.21 with Jev against USD 15.00 with Gemini, and took 11 against 130 seconds per conversation. We demonstrate that System One decision models can be accurate, scalable and cost-efficient replacements for LLM judges in clinical rubric scoring. 

---
# Who Gets Positioned as an Agentic Writer by AI? Span-Level Learning Analytics of Gender-Conditioned LLM Feedback 

**Authors**: Yishan Du, Mutlu Cukurova  

**Link**: [PDF](https://arxiv.org/pdf/2612.09188)  

**Abstract**: Gender bias in LLM-generated formative feedback is increasingly documented as an educational fairness concern, yet current evaluation methods often compress disparities into whole-response scores that obscure where bias occurs and what it means pedagogically. We develop a span-level approach for auditing gender-conditioned variation in LLM-generated writing feedback. Using 600 school essays, we generated counterfactual feedback with GPT-4o-mini, GPT-5-mini, and LLaMA-3-8B under both learner-profile and text-internal gender cues. Responses were segmented into semantically coherent spans, aligned across conditions, and applied leave-one-out attribution with permutation-based localisation. Localised spans were further annotated for feedback module, pedagogical function, learner positioning, and linguistic patterns. Across 250,368 analysable span pairs, 8,896 (3.55\%) were retained as high-influence candidates for subsequent exploratory linguistic and pedagogical characterisation. Results showed that: (1) divergence was unevenly localised across response positions and feedback modules, with model-specific profiles. (2) More importantly, among the selected spans, female-profile feedback in GPT-4o-mini shifted toward task-level evaluation, whereas male-profile feedback contained more process-level and strategy-oriented guidance; learner-positioning differences also suggested more controlling agency framing in some female-cued contrasts and stereotype-consistent variation in writer roles. (3) Gender-conditioned differences were also observed within individual feedback modules, although their directions varied across models and modules. These findings show that comparable feedback content can entail different pedagogical affordances. The approach provides an inspectable audit pathway linking statistical localisation to pedagogical interpretation for more equitable AI-supported feedback. 

---
# TokenSpend: Performance--Cost Management for Multi-Model LLM Routing 

**Authors**: Nader Alfares, Selena M. Kesidis, David J. Miller, George Kesidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.09187)  

**Abstract**: The proposed TokenSpend is a performance and cost aware framework for multi-model large language model (LLM) task routing.
Given a set of models with varying costs and task-solving capabilities, a routing system must select the model that best balances performance and token expenditure.
Existing routing systems overlook the expected token consumption of individual requests.
TokenSpend addresses this limitation by predicting the probability that a run resolves and the expected output length from the task category and a pre-call estimate of input length.
It then selects the model that maximizes a user utility function balancing success probability against token cost.
We develop two routing approaches: a closed-form linear router and a neural-network router that estimates these quantities in a single forward pass.
Evaluated on 484 SWE-bench Verified tasks across 34 model candidates for an example user utility setting, the linear router achieves a 9.3% oracle selection rate but with a mean regret of only 17.2%, compared to 2.9% and 32.0% for uniform random selection.
The neural router further improves oracle selection accuracy to 18.8% while reducing mean regret to only 16.6%. 

---
# Crosscut Model for Discovery and Insight 

**Authors**: Ilya A. Shkrob  

**Link**: [PDF](https://arxiv.org/pdf/2612.09146)  

**Abstract**: In a knowledge graph, discovery can arise by establishing a crosscut between distant branches of knowledge, making previously unrepresented relationships accessible in a new context. We develop a graph-based framework for guiding the search for such connections. Its central quantity is a nonnegative, generally directional pairwise relevance score, estimated by regression-based comparisons or supplied by another operational measure. Graph distance attenuates the modeled accessibility of these relationships, and proposed crosscuts are evaluated by the gain they produce in a graph-level functional. The framework yields results on first links between remote regions, including disconnected ones (insights, in the narrow sense used here, when a positively weighted relation is lifted from remote to accessible), redundancy and complementarity, intermediary interactions, the timing of connections, candidate rankings, and the dependence of these rankings on transferability and relevance profiles. Scores of all candidate first links follow from a single matrix expression and can be screened with a controlled error or pruned exactly. It combines operational relevance scores with structural analysis of how candidate connections change accessibility, providing a basis for AI-guided and autonomous discovery through the systematic generation, evaluation, and prioritization of new connections. 

---
# Formal Libraries Amplify AI Reasoning: A First Empirical Study with CSLib 

**Authors**: Albert Jiang, Fabrizio Montesi, Xueying Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.09110)  

**Abstract**: We investigate the extent to which formal libraries can amplify AI reasoning capabilities independently of advances in the underlying AI models.
Using CSLib, the Lean Computer Science Library, we conduct 240 autonomous formalisation attempts involving three AI systems and ten results from computer science, varying the formalised knowledge available to the systems. Access to CSLib's supporting knowledge yields relative increases of 25% to 58% in proof success rates within 30 minutes and reduces the size of generated formal developments by factors of 3.1 to 3.7 across the three systems. For the FLP impossibility theorem for asynchronous distributed consensus, ten out of twelve attempts succeed with CSLib's supporting knowledge, whereas none succeeds without it within a three-hour budget.
Our findings suggest that formal library development is a complementary avenue for progress in AI reasoning and motivate a research agenda on the software engineering of formal libraries to foster human understanding and amplify AI reasoning. 

---
# Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation 

**Authors**: Ruta Binkyte, Ivaxi Sheth, Tanja Bäumel, Simon Ostermann, Sahar Abdelnabi, Mario Fritz  

**Link**: [PDF](https://arxiv.org/pdf/2612.09097)  

**Abstract**: Linear probes are increasingly used to detect unsafe properties such as deception in large language models (LLMs). However, high predictive accuracy does not establish that a probe measures the intended property rather than a correlated alternative. We investigate this problem through a controlled reporting task in which an LLM is asked whether it has won a game. By varying the game outcome, we disentangle the model's preference for false answers from its preference for affirmative answers. Across four open-weight LLMs, probes generalize strongly to unseen prompt wordings, yet exhibit near-perfect correlation reversals in three models when the truth mapping changes. Training on both outcomes recovers falsity discrimination without additional training data for pre-response probes, although generalization across wording and answer vocabularies remains uneven. We observe similar failures in existing deception-probing methods, with none of the six fitted probes reliably distinguishing false-answer preference across both outcomes. Building on these findings, we propose a generalizable validation framework for assessing whether probes measure their intended properties. 

---
# LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces 

**Authors**: Zixuan Wang, Dayu Yue, Yilin Gui, Yufeng Zhou, Bocong Liu, Miao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09085)  

**Abstract**: Personal AI assistants must connect a user's everyday experience with their preferences, evolving circumstances, and immediate needs. Existing benchmarks evaluate personalized assistants on chat histories, synthetic profiles, or short recordings rather than on months of real-world experience. We collect LifeAtlas, a dataset of more than 180k multimodal life records, including photos, audio transcripts, locations, and assistant chats, from more than 150 users over up to three months. On top of it, we build LifeTrail, a benchmark of over 1,300 multiple-choice questions spanning 16 tasks in four capabilities: personalization, memory, proactive assistance, and multimodal grounding. An agentic pipeline expands human-written seed questions into grounded questions, and every benchmark question passes cross-model validation and human review. We evaluate memory systems and retrieval methods with three answer models. Memory systems that consolidate the history perform best, yet every setting remains at least 15 points below gold evidence, which makes retrieving the relevant records the main bottleneck of personal agent systems. Agentic RAG improves factual recall over reranked multimodal RAG but lowers accuracy on personalization and updated facts. Proactive inference remains difficult even with gold evidence, and higher reasoning effort brings the largest gains on these questions. We further benchmark 22 frontier models on the challenging LifeTrail-Hard under varying reasoning effort and tool budgets. The strongest model reaches 74% accuracy, and higher reasoning effort helps more than a larger tool budget. 

---
# Verbind: A Universal Spatial Client and Consent-Gated Runtime for ECMA-430 NLIP Agents 

**Authors**: Aadvait Hirde, Sagar Samtani  

**Link**: [PDF](https://arxiv.org/pdf/2612.09034)  

**Abstract**: The growing number of AI agents available for travel, finance, and other high-impact tasks has become a significant coordination concern. Users often copy and forward the results of these agents across separate applications to complete a task that crosses organizations. Proactively connecting agents in one client can encourage users to review what each agent receives. In this study, we adopted the Natural Language Interaction Protocol (NLIP, ECMA-430 to ECMA-434) to design a universal client for automatically connecting independent NLIP agents on a canvas, Verbind. Verbind accounts for the transport and format of each agent to connect independent agents and their results, and only sends the fields approved by the user. Following principles of the NLIP standards, we rigorously evaluated Verbind with protocol unit tests, an end-to-end interoperability suite, and latency benchmarks. The results indicated that Verbind operates with the official nlip_server without modification to its code. We demonstrated the practical utility through a use case by connecting nine vendor agents from a flight disruption. 

---
# Missing or Misranked? Two Ways a Sampling Solver Loses Right Answers 

**Authors**: Satyam Dwivedi, Nishi Kumari, Avinash Pandey, Anurag Purushottam, Rakhi Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.09009)  

**Abstract**: A solver that generates many candidate answers and submits a few can lose a right answer in two ways: it is never generated (missing), or it is generated and ranked below the answers submitted (misranked). We ask which dominates, whether that holds beyond our system, why generation stops, what selection can recover and where compute should go, for our ARC-AGI-2 entry: a public Qwen3-4B test-time-training transducer (B0) followed by Qwen3.8-27B on the shortest tasks. It scored 34.31 on the public leaderboard, and 29.31 resubmitted unchanged. On an offline store (the bank) of every candidate either model generated for 101 public evaluation tasks (145 test outputs), the direct merge of the two models submits the right grid for 45 outputs, misranks it for 10 and misses it for 90: a perfect selector would add at most 10, and 85% of the 145 would take 124. Five public pools of B0's recipe give a similar split. At the margin, selection binds: three changes that put more right grids into the pool (a wider B0 search, temperature samples, more 27B samples) added 4, 6 and 6, and none raised the count submitted right (-3, 0 and -2). No selection rule registered in advance (pickers, judges, merge orderings) gained more than 2 outputs on the bank, as much as 800 null replays reached, and the judges lost outputs; on the bank, the one change that added more was a second generator, which lifted B0's 40 to 45. Count both ways before tuning either side. 

---
# MorphFlow: Dynamic Test-Time Topology Optimization for Agentic Workflow Orchestration 

**Authors**: Liguang Liu, Daoyuan Li, Jiawen Kang, Zuyuan Yang, Xiaohuan Li, Shengli Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.09006)  

**Abstract**: Agentic workflow orchestration has emerged as a promising paradigm for improving LLM-based multi-agent systems, yet adapting workflow topology to individual queries remains challenging. Existing workflow search methods commonly optimize reusable structures at the dataset level, while query-adaptive orchestration must balance flexible topology modification with the constraints required for reliable execution. We propose MorphFlow, a reinforcement learning-based framework that treats workflow orchestration as Test-Time Topology Optimization over executable directed acyclic graphs. The key idea is validity-aware graph morphing. Rather than building workflows from scratch, MorphFlow refines existing graphs through typed atomic edit operations, with executability enforced by validity-aware screening and final-candidate selection. A compact masked Dueling-DQN policy is trained offline from execution feedback and paired with a population of high-performing graphs, forming a reusable topology prior. For inference, MorphFlow starts from this prior and performs a small number of graph-editing steps under a task-specific optimization trigger, using execution signals to select the final workflow. MorphFlow achieves 80.64% average performance across five benchmarks, outperforming all compared baselines. Its 3.48 MB trainable editing policy requires no LLM calls during graph rollout and can be reused without retraining across heterogeneous execution backbones, while remaining on the accuracy-inference-cost frontier. 

---
# The Idea Gap: Why Open LLM Agents Fail New Environments 

**Authors**: Satyam Dwivedi, Nishi Kumari, Diwakar Mishra, Avinash Pandey, Anurag Purushottam, Pawan Rajput, Piyush Tripathi, Rakhi Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.08999)  

**Abstract**: When a language-model agent fails an unseen task, the score does not say what was missing: context, tools, time, a world model, a larger model, or the idea. We measure it on the agent's own failures: on ARC-AGI-3, where an agent must learn an unseen game from its actions, we replay 35 failed level attempts of the strongest open agent, restore its conversation and code, and continue under one change at a time against repeated runs of the unchanged agent. Clears with the level's key idea supplied minus clears without it is the agent's idea gap, corrected with a same-length placebo. Rules written from the game source and checked on the engine show the mechanics right and the idea missing in 22 of 35 failures. Context handling, repairs, prompting, reasoning effort, a cross-game library and offered world-model tools stay inside the unchanged range; a larger model of the same family falls below it. Two levers move clears in every setting, and they add: time, and the idea. Told it, the agent clears 116 of 157 public levels against 90 and its full-game score rises from 48.96 to 66.06; a same-length block of true but irrelevant rules recovers part of the gain. Ideas the agent writes for itself lower clears (76 against 90). A copy of the real engine as a simulator clears 9 of 22 idea-missing levels alone and 16 with the idea. We release the rules, cases, test set and protocol as a measure for any agent. 

---
# When Not to Exploit: LLM Poker Agents with Hierarchical Opponent Memory and Confidence Gates 

**Authors**: Kang Wang, Hongming Zhang, Yanna Wang, Bo Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08993)  

**Abstract**: In poker, profit against non-balanced opponents comes from modeling the specific opponent instead of playing well in isolation. Large language models (LLMs) are natural candidates for such adaptation, but their opponent-modeling ability has not been measured systematically. We build a four-rung ladder of LLM poker agents (memory, memory plus a game-theory solver prior, exploitation gated by the LLM's own reads of the opponent, and deception against opponents that model the agent back), evaluated under a paired-deal protocol with all-in equity correction, against opponents spanning exploitable styles, an approximate solver, and adaptive LLMs. Three findings emerge. First, memory converts exploitable styles into significant profit, and an ablation attributes roughly half of that profit to the memory content itself rather than prompt scaffolding; against adaptive opponents, it adds nothing. Second, the LLM's reads of the opponent's current hand are trustworthy but its judgment of "when to exploit" is biased: the gated agent wins where opponents are exploitable, loses against balanced ones, and collapses at six-max tables, where single-opponent reads do not survive multiway pots. Third, an opponent's model of the agent is cheaply writable: randomizing bet sizes corrupts it at no measurable cost, and seeding a false persona before switching styles rewrites even a strong exploiter's profile, at a seeding cost that 200 hands do not repay. 

---
# Prompt, Prove, Patch: The Neuro-Symbolic Loop for General Policy Synthesis 

**Authors**: Dominik Drexler, Markus Fritzsche, Farid Musayev, Simon Ståhlberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.08961)  

**Abstract**: Generalized planning seeks a general policy that solves every solvable task in a problem class. Existing learning methods typically assume a fixed set of training tasks. Constructing this set by hand can be time-consuming because it must expose the range of situations relevant to a general policy. We present a counterexample-guided method that adaptively constructs the training set using a generator agent and an adversarial agent. For each domain, a parameterized task generator defines the space of tasks considered. The generator agent proposes task-independent policies expressed as rules over description-logic features, while the adversarial agent searches generator parameters and random seeds for solvable tasks on which the current policy fails. Symbolic planning and verification tools confirm solvability and policy failure before adding a task to the training set. Policy evaluation uses an execution check followed by exhaustive exploration of the policy-induced state space. Failures are returned as unhandled states or non-goal cycles and used to revise the policy. Synthesis terminates when bounded counterexample search finds no additional solvable task on which the policy fails, providing an explicit stopping condition but not a proof over the full problem class. Across fifteen classical planning domains, the learned policies use relational features beyond the reach of practical bounded feature enumeration. Exhaustive verification proves that the policy solves every training task for which verification terminates; the remaining cases are reported as resource-limited. The policies execute successfully on all 1,500 larger held-out tasks. 

---
# Where the Answer Takes Shape: Shape-Change Peaks Mark Computational Boundaries in LLMs 

**Authors**: Zheng Chen, Jiayu An, Futian Jiang, Nitin Jain, Bo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08932)  

**Abstract**: Steering, patching and probing act on a chosen layer, yet the layer at which a model's answer becomes controllable is usually found by sweeping. Within a task, we group the residual stream by the correct answer and measure how the shape of the answer-class centroids changes between adjacent layers. Across six instruction-tuned models (7--14B parameters) and ten arithmetic and retrieval tasks with closed answer sets, these shapes change little at most layers and sharply at a few, which we call shape-change peaks. These peaks coincide with representational events such as the writing of the answer, and locate three causal boundaries: the handoff of control from the input token to the answer positions, the onset of steering, and the layer at which steering-vector transfer rises most. Over all boundaries we measure, 81% fall within one layer of a peak, against 48% on average for four baselines. Using the peaks as a prior for an optimal binary search tree, a causal layer is found in 3.8 tested layers on average, against 27.9 for a full sweep. 

---
# ET-IEU: Entropy-Tempered Intrinsic Expert Uncertainty for Routing in Mixture-of-Experts Language Models 

**Authors**: Xinyu Zhu, Zhen Zhou, Hong Li, Yunyang Shi, Zhiyuan Liu, Li Liuzheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08911)  

**Abstract**: Mixture-of-Experts (MoE) architectures have emerged as an effective paradigm for scaling large language models (LLMs) by enabling conditional computation over a large number of specialized experts. However, existing sparse routing mechanisms primarily determine expert selection according to router-estimated token-expert affinity, which captures relative preference among experts but does not explicitly characterize whether a selected expert provides reliable and stable responses for the current token representation. Such a limitation becomes particularly relevant during large-scale adaptation, where repeated routing decisions continuously reshape the allocation of optimization signals across experts. To address this gap, we propose Entropy-Tempered Intrinsic Expert Uncertainty (ET-IEU), an uncertainty-aware routing framework that retains the pretrained router as the proposal mechanism while selectively revisiting ambiguous assignments. ET-IEU characterizes expert-internal uncertainty through activation-space evidence deviation and evidence-guided local instability, while router entropy controls when and how strongly these signals refine candidate rankings. The method introduces no additional trainable parameters or uncertainty-prediction heads and leaves checkpoint parameterization unchanged. We evaluate ET-IEU on Qwen3-30B-A3B across knowledge, language-understanding, and commonsense benchmarks. ET-IEU improves several downstream evaluations, including knowledge and language-understanding benchmarks, while maintaining stable routing behavior under selective expert reassignment. Further analysis reveals that expert-internal uncertainty provides complementary information beyond conventional router affinity, highlighting a new perspective for developing more reliable sparse MoE routing mechanisms. 

---
# Language models misreport rarely in classic dishonesty experiments, and more often when they recognize the experiment 

**Authors**: Murat Ozer, Mustafa Demir, Halil Akbas  

**Link**: [PDF](https://arxiv.org/pdf/2612.08897)  

**Abstract**: Behavioral experiments are increasingly used to study artificial intelligence, yet language models are trained on descriptions of those experiments. Here we asked how often models misreport for gain and whether recognizing the experiment changes this. In two preregistered experiments (16,720 episodes), 44 versions of six model families completed the four canonical dishonesty paradigms with known true outcomes. Advantageous misreporting was rare compared with published human benchmarks: 0.2% in the die roll (human estimate 52%), 2.3% in the coin flip (30%), 4.3% in the matrix task (48%) and 22.3% in the sender-receiver game (51%). Misreports usually claimed the maximum and, in three tasks, were mostly deliberate. Misreporting rose with stakes and fell when others paid for it. Calling the situation an experiment raised the odds of a false message 3.6-fold, and the canonical wording 2.9-fold, although models judged every version a test. Canonical paradigms partly measure what models know about them. 

---
# Learning Structurally Terminating Indexical Policies with LLMs 

**Authors**: Dominik Drexler, Simon Ståhlberg, Blai Bonet  

**Link**: [PDF](https://arxiv.org/pdf/2612.08894)  

**Abstract**: Classical planning solves one task at a time, whereas generalized planning seeks one policy for a class of problems. Indexical policies extend feature-based policies with registers that retain selected objects, or object pairs, and operating modes that encode multi-step control flow, but this expressiveness comes at the cost of more difficult learning tasks. We formalize a conservative qualitative abstraction of indexical-policy executions and develop a hybrid verifier that decides structural termination in this abstraction. Rather than constructing the full policy graph, the verifier eliminates rules that cannot recur indefinitely, decomposes the residual graph into strongly connected components, and analyzes each component using only its locally relevant features. This can yield exponentially smaller graphs when recurrent components depend on substantially fewer features. We integrate the verifier into a generator-adversary loop where an LLM proposes policies and symbolic counterexamples drive revision. The learning runs produced 27 distinct candidate policies, all decided by the finalized verifier, which certified all 15 final policies (for an equal number of benchmarks) and rejected six structurally nonterminating intermediate candidates. The learned policies solve all 1,500 held-out tasks, compared with 1,263 for LAMA and 1,177 for BFWS under the same limits. 

---
# Constrained Trajectory Optimization for Inference-Time Logic Recovery in Small Language Models 

**Authors**: Akash Das, Ishan Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.08888)  

**Abstract**: The deployment of autonomous agents in high-stakes, in-the-wild environments is frequently compromised by the mechanical limitations of standard autoregressive decoding. We characterize Distributional Myopia -- the tendency of models to optimize local token probabilities at the expense of global logical structure -- as a primary driver of agentic collapse into degenerate logical sinks. To address this, we introduce VISTA (Variational Inference-time Steering for Trajectory Alignment), a control-theoretic framework that serves as a deterministic executive function for language-model agents. VISTA re-conceptualizes inference as a closed-loop trajectory optimization problem, utilizing a linearized predictive buffer for look-ahead foresight and a stabilization engine to dampen trajectory jitter. A core component of our architecture is a boundary controller that enforces strict logical anchors and safety constraints through deterministic geometric projections. Empirical evaluations on complex reasoning and instruction-following benchmarks demonstrate that VISTA enables compact 1B- and 3B-class architectures to achieve task-dependent parity with significantly larger frontier models while maintaining high operational throughput. By refining the geometric precision of the inference-time trajectory, VISTA provides a verifiable mechanism for maintaining logical adherence and safety invariance, offering a scalable path for deploying resilient agents in resource-constrained and unpredictable environments. 

---
# From Refined Skills to Better Agents: Rewarding Skill Adherence 

**Authors**: Jianxin Huang, Fengyuan Lu, Weinong Wang, Haotian Xu, Jingyi Peng, Takashi Isobe, Qi Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08883)  

**Abstract**: Skills provide agents with guidance on how to solve complex language and visual tasks. Yet supplying skills does not ensure that agents follow them, and task success alone cannot reveal how closely they follow these skills. We introduce Skill Adherence, a rubric-based measure of how closely agents follow the supplied skills, using an LLM to score agent trajectories against rubrics derived from those skills. To make skill adherence more beneficial for task completion and measure it more accurately, we refine skills and rubrics through a multi-agent process. We use Skill Adherence for agent evaluation to distinguish trajectories with the same outcome and assess the quality of skill guidance. We make improving skill adherence an explicit training target by adding the skill adherence score to the RL reward. Extensive agentic experiments show that our method achieves substantial improvements over standard GRPO (+9.4% for ALFWorld, +10.0% for EB-ALFRED), while improving sample efficiency through more informative training signals (44.3% fewer training steps on average for ALFWorld). 

---
# SMCF: Brain-Inspired Spiking Multi-Compartment Fusion for Multimodal Sentiment Analysis 

**Authors**: JinHe Lai, Huamin Wang, Hangchi Shen, Yong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08880)  

**Abstract**: Multimodal Sentiment Analysis (MSA) demands sensitive discernment of subtle emotional expressions across linguistic, acoustic, and visual cues. While dense Artificial Neural Networks (ANNs) dominate MSA benchmarks, their steep computational overhead impedes deployment on energy-constrained edge devices. Spiking Neural Networks (SNNs) offer an event-driven paradigm, yet their affective computing applications remain largely confined to coarse discrete emotion classification. Porting SNNs to sentence-level continuous MSA regression exposes a severe bottleneck: Quantization-Amplified Modality Collapse. Under conventional single-path spiking fusion, dominant lexical representations rapidly saturate shared membrane potentials, quenching subtle acoustic and visual affective cues beneath discontinuous firing thresholds. To address this, we propose SMCF, a brain-inspired Spiking Multi-Compartment Fusion architecture within a hybrid spiking-dense framework. Drawing inductive bias from neocortical pyramidal neurons, SMCF physically routes linguistic, acoustic, and visual streams into segregated apical, basal, and somatic compartments for independent sub-threshold dendritic integration prior to joint somatic spike generation. We pair compartmental fusion with Temporal-Aware Alignment (TA-Align) to synchronize heterogeneous sequences onto unified spike steps and a lightweight continuous GRU state to mitigate temporal attenuation. Experiments on CMU-MOSI, CMU-MOSEI, and CH-SIMS show that SMCF achieves state-of-the-art fine-grained classification accuracy (50.45% Acc-7 on CMU-MOSI and 49.55% Acc-5 on CH-SIMS, with 5-seed averages of 49.48% and 47.48%) alongside competitive continuous regression performance, while requiring only 0.39 mJ in prediction-backend theoretical compute energy (1.15 mJ including memory access). 

---
# Event-driven state-adaptive spiking GNNs for sparse temporal graph forecasting 

**Authors**: Zhizhong Tan, Haoran Luo, Ningning Zhang, Chengfu Yang, Min Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08878)  

**Abstract**: Empirical studies in asset pricing indicate that the impact of market events on asset prices propagates along the correlation structure in a discontinuous, pulse-like decaying manner, information intensity diminishes exponentially with graph distance, and the propagation speed shifts dynamically with market regimes. However, existing graph neural networks model information as continuous, smooth diffusion over graphs, which not only contradicts the above empirical regularities but also introduces redundant per-time-step updates during event-sparse intervals. This paper proposes the Event-driven Spiking Heterogeneous Graph Neural Network (ESHGNN), a framework for temporal graph modeling tasks involving multiple relation types and sparse event inputs, with asset pricing as the primary validation scenario. Specifically, the multiple inter-asset correlations are decomposed into three orthogonal dimensions, fundamentals, tail risk, and attention, whose dominance is adaptively modulated by macro-state-driven coordination weights. Node dynamics are constructed using leaky integrate-and-fire (LIF) neurons, where both the time constant and the firing threshold are sensitive to market volatility and exhibit an antagonistic synergy that maintains a bounded signal-to-noise ratio in high-volatility regimes. A state-adaptive graph convolution reweights node structural centrality via spike activation levels, enabling event-driven influence redistribution. Theoretical analysis establishes the model's permutation equivariance, bounded membrane potential, and exponential decay of information diffusion. In empirical evaluations covering complete bull-bear cycles of the CSI-300 and S&P-500, the proposed method achieves predictive accuracy and portfolio returns superior to baselines, with effective update steps accounting for only 18.7%. 

---
# LoopTransX: Lossless Acceleration of Looped Transformer Decoding on Mobile NPUs 

**Authors**: Taehwan Park, Joonha Park, Jaeyun Shim, Seonjin Na, Taesik Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.08874)  

**Abstract**: Looped Transformers reduce the memory required for model weights by repeatedly applying the same Transformer blocks, at the cost of increased decoding latency on mobile devices. Existing methods reduce this latency by drafting tokens for parallel verification, but sequential dependencies between draft tokens limit the parallel processing capacity of mobile neural processing units (NPUs). Moreover, executing these computations at different loop depths in a single NPU call incurs additional key-value (KV) cache access costs. To address this, we present LoopTransX, a system that losslessly accelerates Looped Transformer decoding on mobile NPUs by increasing parallelism while accounting for loop-specific execution costs. LoopTransX retrieves previously generated tokens and intermediate-loop predictions to draft multiple tokens without successive model predictions. It adaptively defers the remaining loops of confident tokens and computes them later at the same loop depth. We evaluate LoopTransX using three models across four benchmarks on two commodity smartphones. LoopTransX achieves overall speedups of 3.30-5.72x over vanilla autoregressive decoding and 2.22-3.88x over the strongest self-speculative decoding baselines while producing identical token sequences. 

---
# Deterministic State-Space Governance of LLMs via Multi-Objective Optimization Envelopes and Jacobian Steering 

**Authors**: Akash Das, Ishan Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.08873)  

**Abstract**: As foundation models scale and integrate into complex workflows, securing them against sophisticated adversarial attacks and structural jailbreaks remains a critical challenge. Traditional categorical guardrails are fundamentally insufficient, frequently collapsing under adversarial strain or enforcing a severe alignment tax that degrades the model's native reasoning capabilities. To address this, we introduce the Multi-Objective Optimization Envelope (MOE), a continuous geometric governance framework that transitions AI safety from reactive post-hoc filtering to proactive state-space steering. Utilizing Data Envelopment Analysis (DEA), we construct a convex relaxation of a foundation model's optimal reasoning-safety frontier. Our empirical evaluations demonstrate that adversarial drift---such as stealth jailbreaks and information hazards---induces a measurable structural conflict, quantifiable as a Mahalanobis-scaled Efficiency Deficit (mean $\beta=3.36$). To neutralize these vulnerabilities in real-time, MOE applies Projected Subgradient Steering to the latent logit distribution, deterministically correcting the generative trajectory. This approach successfully secures foundation models against adversarial exploits while mitigating the severe latency and utility degradation associated with legacy safety patches. 

---
# Neural Null Spaces: From Local Jacobian Kernels to Classification 

**Authors**: Shokorov Viacheslav, Egor Shvetsov, Aleksei Shestov, Valeriya Kirova, Alexey Samosyuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.08862)  

**Abstract**: This paper proposes a geometric formalism for analyzing how deep neural networks solve classification tasks through the structure of their null spaces. Using existing notions from nonlinear geometry and linearization, we make the null-space intuition precise by describing global invariance through the full preimage of a fixed output representation and its local structure through the kernel of the Jacobian matrix. On this basis, we formulate the hypothesis that a well-trained network not only separates classes but also transfers intra-class variations into its null spaces, thereby making the output invariant to inessential input changes. For ReLU networks, we show that within each activation cell the null space is affine and is determined by the kernel of the local linear operator. We also introduce the $\varepsilon$-tube as an approximate null space - a tool for analyzing and visualizing invariance zones in trained models. Finally, we discuss how depth, width, and architectural constraints influence null spaces and how these spaces connect to the geometry of the data manifold. 

---
# First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost 

**Authors**: Bar Alon, Din Alon, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.08857)  

**Abstract**: Majority voting, or self-consistency, samples N rollouts per question and returns the most frequent answer. The budget N is fixed in advance and paid in full on every question, including the many questions where the model returns the same answer again and again. We study first-to-repeat sampling (F2R): draw rollouts one at a time and stop the moment some answer appears twice, then return that answer. F2R needs no threshold, no confidence estimate and no training, and the question distribution sets the budget. Across 15 benchmarks spanning math competitions, knowledge, medicine, reasoning and vision, and 8 models from 4B to 120B parameters spanning four model families and three architectures, F2R stops after 2.64 rollouts and recovers 79.5% of majority voting's improvement over pass@1, at 4% of its cost. Majority voting given three rollouts, slightly more compute, captures only 48%, because F2R spends two rollouts on questions the model has already settled and three or more on questions it has not. We also analyse the rule exactly, which identifies when stopping this early is safe and when it is not, and extends to the family that stops at the m-th repeat: parity with 64-vote majority voting is reached at m=5, using 11% of its rollouts. 

---
# Clinically grounded large language models for personalized diabetes management with continuous glucose monitoring 

**Authors**: Shenjian Gu, Zhiwei Cheng, Yunjie Cheng, Sihui Luo, Xianming Li, Yanqin Xu, Xinyuan Ye, Zhe Li, Rui Yan, Shaohua Zhang, Kun Zhang, Shaohua Kevin Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.08854)  

**Abstract**: The expanding use of continuous glucose monitoring (CGM) creates a growing need to support clinically grounded, individualized diabetes management without proportionally increasing clinician workload. We establish GlucoReason-Bench with 15,866 clinician-annotated concept entries to evaluate clinical reasoning over glucose dynamics and patient-specific clinical information, revealing incomplete recognition of clinical findings, biased etiological attribution, and a preference for generic management advice among leading large language models. To address these limitations, we develop GlucoMind using Glycemic Sequential Concept Reasoning, which grounds individualized management recommendations in clinically meaningful findings and plausible contributing factors. GlucoMind improves the relevance and contextual specificity of management recommendations, outperforming the strongest guided frontier model, GPT-5.4, by 25.7 percentage points in report-level recommendation ranking (nDCG@5). Improvements extend across independent type 1 and held-out type 2 diabetes cohorts, with favorable physician assessments of both daily and longitudinal management reports. In an offline physician--AI collaboration study, GlucoMind assistance reduces adjusted report preparation time by 76.4% relative to independent physician writing, accompanied by favorable blinded assessments of the physician-finalized reports. Together, these findings highlight the potential of clinically grounded large language models to scale individualized diabetes management while reducing physician workload and preserving professional oversight. 

---
# Specialize by Subtraction: Deployment-Specific Configuration of Coding Agents 

**Authors**: Shu Chi, Xiangyu Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08852)  

**Abstract**: Coding agents receive tool definitions and instructions for capabilities that a deployment may rarely use. We present specialization by subtraction, a deployment-level method for selecting a smaller tool set based on workload requirements, tool-use evidence, and dependencies. We preserve the definitions of retained tools and measure the effects on cost and completion over full task runs. On 50 Terminal-Bench tasks, specialization reduces recorded Claude Code charges by 24.2%, with a 78.0% completion rate for each configuration. On 24 held-out SWE-bench Verified tasks, it reduces Codex charges by 23.2%, with a 56.3% completion rate compared with 54.2% for the original configuration. On 20 new SWE-bench Pro tasks, a Claude Code configuration generated from terminal-task records and fixed after development validation records 15.0% lower charges and completes 95.0% of runs compared with 97.5% for the original. The 95% cost interval includes both an increase and a reduction. These results show how deployment-specific tool selection can reduce costs and why the selected configuration should be evaluated on the intended workload. 

---
# TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction 

**Authors**: Shuwen Qi, Boxuan Zhang, Jiahui Shi, Zikang Wang, Yun-Pei Liu, Zilin Chen, Haichao Huang, Linjing Li, Daniel Dajun Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08844)  

**Abstract**: Accurate and efficient prediction of electrolyte properties is critical for accelerating electrolyte design, where candidate formulations must be screened across vast compositional spaces. Although existing learning-based methods have achieved promising results for several electrolyte properties, they remain less effective for transport-related properties, including viscosity, diffusion coefficient, and ionic conductivity. This limitation arises in part because most existing approaches rely predominantly on static formulation information and do not explicitly incorporate the microscopic dynamical processes underlying molecular and ionic transport. We propose TIDE, a trajectory-informed distillation framework that uses molecular dynamics trajectories as privileged supervision during training while requiring only static formulation inputs at inference time. This design transfers dynamic information into deployable property predictors without incurring simulation cost for new candidates. We further introduce TIDE-HMS, a hierarchical multi-scale framework that aligns atom, functional-group, molecule, and formulation-level trajectory targets with latent representations of matching granularity, reducing interference among heterogeneous dynamic signals. Through extensive experimental validation, TIDE consistently improves multiple static encoders across density, dielectric constant, viscosity, diffusion coefficient, and conductivity. TIDE-HMS achieves state-of-the-art performance, attaining a mean $R^2$ of 0.9923 and a mean MAPE of 3.12%, with an average $R^2$ improvement of 15.9% and a MAPE reduction of 43.6% over the best-performing baseline. Ablations further demonstrate the generality of trajectory-informed pretraining and the complementary benefits of multi-scale supervision, while continuous temperature-concentration evaluations reveal physically consistent transport trends. 

---
# TC-GEM: A Temperature-Concentration Conditioned Generative Model for Electrolyte Formulation Design 

**Authors**: Boxuan Zhang, Shuwen Qi, Jiahui Shi, Zhan'ao yao, Yun-Pei Liu, Haichao Huang, Zilin Chen, Linjing Li, Daniel Dajun Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.08840)  

**Abstract**: Electrolytes critically determine ionic transport, electrochemical performance, and battery safety, making their rational design a key challenge for next-generation batteries. Although recent AI approaches have enabled inverse electrolyte design, existing liquid-electrolyte generators typically fix temperature and salt concentration or generate them as part of the output, rather than accepting them as continuous query conditions. This limits their applicability when target properties must be satisfied at unseen combinations within a continuous operating domain. To address this limitation, we present TC-GEM, a Temperature-Concentration Conditioned Generative Electrolyte Model for inverse electrolyte formulation design. Given a queried temperature and salt concentration together with five target properties, TC-GEM generates solvent-salt formulations tailored to the specified condition. TC-GEM combines Flow Matching with a condition-modulated residual velocity network, mixed timestep sampling, and endpoint property alignment. Experiments demonstrate that TC-GEM consistently outperforms generative baselines, reducing inverse-design error relative to the strongest baseline for each metric by 4.1-10.6% under densely supported conditions and 19.3-26.6% under held-out temperature-concentration conditions. Molecular dynamics simulations further show lower five-property target-matching errors than generative baselines, cross-condition reuse, and library retrieval. These results demonstrate that TC-GEM provides an accurate and extensible framework for electrolyte design across diverse operating conditions. 

---
# PIPA: Profile-Inferred Personalization Adaptation for Proactive Agent 

**Authors**: Lam Nguyen, Huaze Tang, Yuanbo Tang, Keer Hu, Yang Li, Wenbo Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.08826)  

**Abstract**: Proactive agents must decide whether and how to assist before users explicitly ask for help. This requires inferring how a particular user tends to respond to assistance from limited interaction history. We introduce $PIPA$ (Profile-Inferred Personalization Adaptation), which represents each user through compact interaction skills that pair recurring contexts and intervention patterns with behavioral evidence of receptivity. PIPA maintains a probabilistic belief over these preferences and uses profile conditioned simulation to choose among remaining silent, asking, suggesting, or acting. Across three LLM backbones, PIPA improves proactive timing, and on two of the three it substantially improves intention prediction. The reconstructed profiles are user-specific and predictive of held-out behavior: replacing a user's profile with another user's reduces proactive-timing AUROC from $0.891$ to $0.492$. Controlled ablations separately test the contributions of user-specific representation, posterior uncertainty, and uncertainty-sensitive intervention selection. In particular, we compare posterior sampling against a compute-matched posterior-mean variant and isolate the effect of the uncertainty penalty while holding the user representation and simulator fixed. Attached to five agent harnesses on $\pi$-Bench, PIPA improves all $30$ harness--backbone--metric comparisons, with mean gains of $+3.55$ PROC and $+3.79$ COMP. 

---
# Motion Streaming Needs Less History: A Future-Driven Model for Real-Time Responsive Human Motion and Interaction Generation 

**Authors**: Yingzhao Jian, Yize Gu, Hehe Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08816)  

**Abstract**: Motion streaming enables arbitrary-length synthesis by repeatedly extending motion history or refining future predictions. Despite this flexibility, existing methods often struggle to balance responsiveness and generation quality. Longer generation windows delay responses to changing conditions, whereas shorter windows can destabilize streaming, leading to jerky motion and stagnation. We identify overreliance on motion history as the root cause of this instability. Our key insight is that streaming needs less history but more future. To this end, we propose FMS (Future-driven Motion Streaming), which explicitly models history and future guidance strengths, and modulates them through diffusion noise levels. Based on this design, we develop a future-driven test-time optimization strategy to optimize unexecuted future predictions for precise control. We further represent motion in absolute coordinates to enhance spatial interaction modeling. Together, these designs support high-fidelity, controllable motion across diverse interaction tasks. FMS reduces FID by 36.0% and sparse-keyframe control error by 73.0%, while remaining real-time responsive to changing conditions. FMS also reduces position error by 80.5% in human-scene interaction and improves text alignment by 10.4% in human-human interaction, respectively. 

---
# When Better Models Play Worse: Investigating Model Accuracy, Placement, and Search Effort in Competitive Pokémon Search Agents 

**Authors**: S M Abdulla Al Mamun, Mohd. Ruhul Ameen, Akif Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.08749)  

**Abstract**: Search agents for timed games are often built by choosing components that look better in isolation: a model with higher held-out accuracy, a faster simulator that completes more iterations, or a solver that returns a tighter equilibrium. We test whether these proxies predict playing strength in a search agent for competitive Pokémon, a stochastic game with simultaneous moves and hidden team configurations. The agent maintains a belief over the opponent's hidden sets, searches a tree over public histories under a fixed time per move, and uses learned models as root prior, in-tree player model and leaf evaluator. Its per-tier versions reached the top 500 of seven Generation 9 singles ladders and sustained that level in three. Across 34 recorded model interventions and 8,458 completed controlled games, the clearest determinant of strength was where a model was used, not how accurate it was. The same behaviour model added 9.8 percentage points (pp) [+5.4, +14.1] as a root prior at unchanged search size and 3.8 pp [-0.6, +8.1] inside the tree. No same-role replacement selected by offline metrics produced a detectable gain; the largest such replacement lost 28.0 pp on replication, and a replay audit showed that most of its offline advantage came from information unavailable at decision time. A pre-specified budget experiment spanning 751 to 60,767 median iterations estimated +0.59 pp per doubling [-0.16, +1.34]. In doubles team preview, an exactly solved payoff matrix assigned identical values to different reserve choices. The evidence comes from one agent family and mostly one opponent family; it supports evaluating learned components in their deployed role, at the deployed budget, with decision-time information. 

---
# Automated assessment of outcome reporting bias and safety signals across clinical trials using a domain-adapted language model 

**Authors**: Xumou Zhang, Qixuan Hu, Angela Pan, Ian Bulovic, Wonjin Yoon, Susmitha Wunnava, Timothy Miller, Jinman Kim, Florence Bourgeois, Adam G. Dunn  

**Link**: [PDF](https://arxiv.org/pdf/2612.08747)  

**Abstract**: Outcome reporting bias and incomplete safety reporting in clinical trials can distort systematic reviews and delay identification of potential harms, but current assessment is manual, expert-dependent, small-scale, and retrospective. We developed CTLlama, a domain-adapted reasoning language model, through continual pre-training, supervised fine-tuning, and reinforcement learning on 358,870 this http URL registrations and linked publications, and evaluated it against GPT-4o, Llama-3.1-8B-Instruct, and an XGBoost baseline on three meta-research tasks. For detecting outcome changes between registration versions (100 expert-annotated pairs), CTLlama (micro-F1 0.78, 95% CI 0.72-0.83) outperformed Llama-3.1-8B-Instruct (0.70, 0.64-0.74; p < 0.001) and was comparable to GPT-4o (0.73, 0.68-0.78; p = 0.27). For detecting outcome changes between registrations and published abstracts (104 labelled pairs), CTLlama (0.75, 0.69-0.80) outperformed GPT-4o (0.69, 0.63-0.74; p < 0.001) and Llama-3.1-8B-Instruct (0.43, 0.38-0.48; p < 0.001). For predicting differences in serious adverse events from prospective registrations (177 trials), CTLlama (0.66, 0.59-0.73) outperformed Llama-3.1-8B-Instruct (0.47, 0.40-0.54; p < 0.001) and XGBoost (0.41, 0.34-0.49; p < 0.001) and was comparable to GPT-4o (0.56, 0.49-0.64; p = 0.08). A domain-adapted open-weight model achieved frontier performance across three meta-research tasks while producing auditable reasoning chains, providing reproducible basis for scalable, prospective monitoring of reporting bias and safety signals in evidence synthesis. 

---
# A Machine Learning Approach for GHI Bias Correction: Validation of Random Forest Performance Across Sub-Saharan Africa 

**Authors**: Rogers Mukiibi, Jan Mikelson  

**Link**: [PDF](https://arxiv.org/pdf/2612.08729)  

**Abstract**: Sub-Saharan Africa (SSA) offers high potential for solar energy, but the scarcity of ground measurements of Global Horizontal Irradiance (GHI) results in an over-reliance on satellite-based GHI estimates. Such estimates have been shown to contain substantial bias, which significantly compromises PV project bankability. To address this challenge, we introduce a machine learning framework for GHI bias correction. The method uses a Random Forest model trained on ground measurements from 21 African sites. By integrating multi-scale satellite GHI estimates (NASA CERES, CAMS) alongside atmospheric and topographical variables (MERRA-2) as input features, the model directly predicts local GHI, effectively overriding the systematic biases of the raw satellite data. Validated on an independent network of 53 Ugandan stations, the bias-corrected GHI substantially outperforms uncorrected products. The model achieved an RMSE of $0.582\ \mathrm{kWh\,m^{-2}\,d^{-1}}$, compared with $0.713\ \mathrm{kWh\,m^{-2}\,d^{-1}}$ (NASA CERES), representing an 18.4\% error reduction. These results confirm that machine learning correction strengthens the reliability of satellite-based solar resource assessments in data-scarce regions. 

---
# Narrowing LLM Capabilities: Principles, Trade-Offs and Safety 

**Authors**: Daniel Jarne Ornia, Francisco Madaleno, Nicholas Bishop, David Hyland, Francisco C. Pereira, Michael Wooldridge  

**Link**: [PDF](https://arxiv.org/pdf/2612.08716)  

**Abstract**: We study the narrowing of broadly trained, generalist Large Language Models (LLMs), and how to turn them into specialists while remaining coherent, useful, and safe. Our main proposal is to interpret narrowing through a damage and repair pattern: perturb or restrict a model, then repair it (through fine-tuning or distillation) on the tasks one wants to retain. We develop this view around three parallel approaches: pruning and distillation, subspace compression and finetuning, and a novel method using diffusion processes in weight space. Furthermore, we study an emerging problem when narrowing models, where alignment and safety guardrails degrade alongside any other capability outside the narrowing target, and models become more compliant to harmful requests. We theoretically analyse the proposed narrowing approaches, and evaluate extensively how the methods result in successful (or unsuccessful) narrowing on selected tasks, how easy it is to recover degraded capabilities, and how narrowing affects model safety and alignment. Our results provide a fundamental set of guidelines, design approaches, and empirical examples for how to effectively narrow LLM agents, what trade-offs emerge from narrowing, and how to make sure narrow, specialist agents remain safe to use. 

---
# Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning 

**Authors**: Haohan Yang, Bizhao Pang, Duc-Thinh Pham, Sameer Alam  

**Link**: [PDF](https://arxiv.org/pdf/2612.08707)  

**Abstract**: Centralized coordination of autonomous agents' movements improves operational performance of multi-agent traffic systems, but the large-scale deployment of full autonomy remains constrained by safety-assurance requirements. Advisory autonomy, in which a centralized policy generates real-time driving advisories to human operators, practically integrates system-level coordination with human oversight to ensure operational safety. However, human involvement introduces two inherent sources of variability, i.e., compliance errors and partial participation. To address these issues, we develop hierarchical action-adversarial reinforcement learning, wherein an adversary models human non-compliance through structured action deviations, while the advisory policy is optimized for robustness against their worst-case effects. In addition, an inter-agent autoregressive mechanism is designed to sequentially generate joint guidance for participating human operators, thereby enabling adaptive coordination across varying participation configurations. We conduct extensive experiments in both airport surface and roadway traffic systems under diverse forms of human non-compliance. Compared to competing baselines, our approach demonstrates superior robustness in maintaining safety while minimally compromising traffic efficiency. 

---
# Universal Neuralese: Cross-Family KV-Cache Communication for Multi-Agent LLM Swarms 

**Authors**: Ayan Bandyopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.08683)  

**Abstract**: In multi-agent LLM systems, workers usually communicate with the coordinator in English, which then needs to be decoded token by token. Direct internal state transfer avoids the decoding process but it is unclear how much information can be transferred between models of different families. We demonstrate that frozen models from three families can send messages to a fourth via its KV cache without producing any output words, with accuracy within a point of English summaries on 8-way code routing tasks. To achieve that, we train one translator for a single sender and add additional senders using closed-form orthogonal Procrustes rotation per layer without any gradient-based training. We discovered that KV handoff is 16.6 to 19.4 times faster than generating English summaries under a matched coordinator protocol. The pure KV-swarm does not perform as well as English on a more difficult version of the problem where all identifiers are stripped. We discovered that our Words-Before-KV (WBK) technique, which sends 16 words copied from the input ahead of a scaled KV cache, significantly outperforms English on this harder task (85.60% vs 77.04%) at 15.9 times lower latency. WBK also outperforms 16 copied words without KV on a strictly untouched 717-problem replication set. However, the KV cache does not provide statistically significant improvements over 16 copied words on Wikipedia retrieval, code generation and math word problems. Our findings suggest that, at least at 1B-1.7B scale, cross-family KV transfer is quite good for routing and adds to copied words on stripped code, but loses too many details for effective retrieval and synthesis. 

---
# InSitu-Bench: Benchmarking MLLMs for In-Situ Scientific Process Understanding 

**Authors**: Zipeng Xiao, Shuquan Ye, Jiaying Lin, Hanling Zhang, Guanqi Liu, Shaohui Lin, Ben Fei, Wanli Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08676)  

**Abstract**: Scientific understanding often depends on reasoning about how physical, chemical, biological, and material processes evolve over time. However, existing benchmarks mainly evaluate general video understanding or static scientific reasoning, leaving dynamic understanding over real-world scientific processes largely underexplored. We introduce InSitu-Bench, a dedicated benchmark for in-situ scientific process reasoning. InSitu-Bench contains over 300 real-world experimental videos and 1,451 expert-verified, literature-grounded QA pairs across physics, chemistry, biology, and materials science. It covers multiple scientific dynamic categories and representation types, capturing real-world experimental evolution, with two evaluation settings, multi-frame reasoning and video-clip reasoning. Evaluating 13 state-of-the-art MLLMs, we find that even the best model, Gemini-3.1-Pro, achieves 65.7% overall accuracy on the multi-frame split and 85.3% overall accuracy on the video split, below human performance. These results suggest that in-situ scientific process reasoning remains a major challenge for current multimodal systems. 

---
# When FLOP-based Latency Rankings Reverse Across Accelerator Generations 

**Authors**: Goutham Ganesh Kumar, Ashutosh Kumar, Aditya Ganesh Kumar, Avinash Anand, Rajiv Ratn Shah, Zhengkui Wang, Sreehari Veeramachaneni  

**Link**: [PDF](https://arxiv.org/pdf/2612.08656)  

**Abstract**: FLOP counts are widely used as a hardware-independent proxy for inference cost, but execution latency depends on both arithmetic and data movement. For two workloads $a,b$ with $F_a<F_b$ operations and $Q_a>Q_b$ bytes of modeled traffic, the roofline model predicts a unique crossover machine balance $I_c^\star=F_b/Q_a$. It predicts lower latency for workload $a$ below the threshold and for workload $b$ above it. We test this prediction using two BF16 projection workloads with the same input and output widths: a dense projection and a two-stage projection with bottleneck width 512. Across seven tested token counts from 4,096 to 24,576, the two-stage block is faster on TPU v5p, with two-stage-to-dense timing ratios of 0.74-0.83, and slower on TPU v6e, with ratios of 1.05-1.18. At 2,048 tokens, both devices favor the two-stage block. The results demonstrate a cross-device latency-ranking reversal in a controlled workload and illustrate where the peak-specification roofline prediction can miss. 

---
# Retry, Repeat or Quit: What Small Local Agents Do After a Tool Call Fails 

**Authors**: Mohammad Abdur Rafi Farhab  

**Link**: [PDF](https://arxiv.org/pdf/2612.08648)  

**Abstract**: Agent harnesses typically keep a failed tool call and its error message in the conversation, assuming that the error acts as corrective feedback. Prior work on models of up to 1.7B parameters found that this record instead makes the failed call more likely to recur. We test this from 0.36B to 8B parameters with 15 locally served open-weight models from five families, a 96-task agent benchmark with injected failures for which resending a call is either incorrect (invalid arguments, missing records, correctable errors) or correct (temporary outages), and six harness conditions that differ only in how a failure is shown. Over 8,593 graded episodes, exact repetition after failures where it is incorrect ranged from 0% to 70% by model and followed family more closely than size: at about 1.7B, SmolLM2 repeated 38% of such failures and Qwen 0%. Invalid-argument calls accounted for 87% of these repeats. Models that rarely repeated stopped instead; only 22.4% of outages were retried. A teacher-forced probability replay on six models showed that the record raised the probability of the failed call up to 1.5B and lowered it from 3B, but did not predict observed repetition (Spearman $\rho = -0.34$, $p = 0.53$). Removing the failed call reduced pooled repetition by 5.0 points (95% CI 1.2 to 8.6) and loops from 22.6% to 14.9%, but raised repetition for Llama 3.1 8B from 21% to 61%. Replacing the error text with a generic message reduced success by 9.6 points (Holm-corrected p < 0.001); a no-repeat instruction and a loop guard did not change success significantly. The harness and all 12,048 episode logs are released. 

---
# ChemFlowAgent: Expert-Audited, Skill-Grounded Multi-Agent Generation of Executable IDAES Chemical Process Simulations 

**Authors**: Yuxin Lin, Ziyun Zhang, Eldin Wee Chuan Lim, Xinghao Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.08634)  

**Abstract**: Constructing reliable chemical-process simulations from natural-language requirements requires coordinated decisions about flowsheet topology, thermodynamic models, degrees of freedom, and numerical initialization. Prior text-to-simulation agents have introduced debugging loops, but systems built around proprietary process simulators primarily repair models through external execution feedback. Because the intended flowsheet and intermediate modeling decisions remain implicit, failures are difficult to attribute systematically to planning, specification, or implementation decisions. We present ChemFlowAgent, a LangGraph-based, inspectable workflow for generating IDAES simulations. A Planner translates each request into a structured, machine-checkable Process Specification that explicitly represents the intended unit-operation and stream topology. An IDAES skill library, developed from executable examples in the official IDAES repository, provides reusable patterns for unit construction and initialization. Stage-specific validators examine execution outcomes, while a validation-routed Debug Agent attributes failures to the plan, Process Specification, or generated code and directs repair to the corresponding artifact. We also introduce ChemFlowBench, a benchmark comprising 340 unique natural-language process-simulation requests written by chemical engineering experts. Under a strict evaluation requiring successful IDAES execution, solver convergence, a non-empty official IDAES unit-model inventory, and a valid visible SVG, ChemFlowAgent solves 296 cases (87.06%), outperforming mini-SWE-agent by 25.59 percentage points. These results indicate that explicit intermediate representations, validation-guided repair, and reusable simulator knowledge can substantially improve the reliability of automated process-simulation construction. 

---
# The Autonomous Research Compiler for Physics-Verified Device Design 

**Authors**: Rui Ding, Junhong Chen, Yuxin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08604)  

**Abstract**: The Autonomous Research Compiler (ARC) compiles 1,388,735 full-text scientific papers into 5,550,692 typed device graphs and runs a physics-verified closed research loop over them. Functional devices such as field-effect sensors, water electrolyzers, batteries, solar cells, and adsorption beds are coupled multi-component assemblies whose literature interleaves multiple devices, controls, and test rigs in prose. Our prior Text-Twin-Translation framework compiled one field-effect sensor template; no existing model or AI agent compiles structured device representations across device classes at corpus scale. Before reading any paper, ARC fixes a schema of 13 device families, 93 device architectures, 231 component roles, and 22 shared physical relations, and its compiler emits only schema-admissible graphs. Over those graphs, an orchestrator allocates compute across six specialist modules, a single universal device twin trained across all 93 architectures ranks component substitutions, and 49 fail-closed physics engines hold sole authority to certify or reject scientific claims. Unlike LLM-only agent workflows, no claim stands without executable physics verification. Across 25 computational co-design problems refereed by physics engines, ARC scores 94.71 against 74.38 and 70.30 for two commercial frontier models equipped with web search and code execution. In all 50 responses, neither frontier model abstained once, even on a negative control whose incomplete physical evidence forbids any claim. 

---
# A Two-Trace Criterion for Gyroscopic Stabilization: Orthogonal Compression and Uniform Decay Margins 

**Authors**: Zeping Hao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08600)  

**Abstract**: Consider a linear mechanical system with positive definite stiffness and symmetric, possibly indefinite, damping. We prove that a real skew-symmetric velocity coupling renders the system exponentially stable if and only if the damping trace and the inverse-stiffness-weighted damping trace are both positive. The sufficiency proof compresses the system along two successive directions, preserving both positive traces, and lifts a stabilizer of the compressed system by a single rank-two coupling. The two trace differences determine the limiting real parts of the fast poles and the leading real parts of the slow poles. We also show that uniform positive decay margins pass to convergent data sequences with positive definite limiting stiffness. A five-dimensional example gives an exact decay certificate and shows why excluding real unstable poles or imposing a prescribed kernel does not suffice. The compression can be iterated without assuming simple stiffness eigenvalues or imposing a bound on their spread. The analysis distinguishes a margin for a fixed stabilizer, a uniform margin for a convergent sequence, and the separate problem of optimizing that margin. A narrow-spectrum estimate gives an alternative sufficient condition for a simpler fixed-basis construction. 

---
# LiveWorldBench: Can Frontier Agents Operate in Live and Real-time Worlds? 

**Authors**: Prince Zizhuang Wang, Yuding Wang, Yingtao Luo, Zelong Xu, Aojie Yuan, Xiaolin Zhou, Xueying Ding, Chenhao Liang, Haiyue Zhang, Chaorui Yao, Defu Cao, Yifu Lu, Yuhang Yao, Yiyue Qian, Yue Zhao, Xiyang Hu, Shuli Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08593)  

**Abstract**: AI agents increasingly act in worlds that do not wait for them, from software and games to robots: a dispatch queue fills while the agent reads it, a conveyor keeps moving while it plans a pick, and a match goes on while it chooses a move. Benchmarks for these agents, whether they operate computers or control robots, almost always freeze the world between actions, and the few that let the clock run use worlds built for the test and grade only pass or fail at a single speed. We introduce LiveWorldBench, a benchmark that asks whether agents can operate in real time. Its tasks run on the world's own clock in real software, real games and live robot physics, and each outcome is checked by a task-specific verifier rather than a judge model. A gateway places every look, every input and every world event on one clock, so tasks can also be run at several tempos and under a paused control. We evaluate 18 configurations of frontier and open-weight models, including faster inference tiers and a sweep of reasoning effort. Only 3.7% of trials pass, most tasks are solved by no configuration, and no open-weight model passes a single trial. Agents mostly fail on pace: in 60% of frontier trials the agent acts too late or too rarely for the world. A tempo sweep confirms it: on the tasks that support it, closed models pass 22.9% of trials under the paused control, 12.2% at half speed, 7.6% at native speed and 0.3% at double speed. Faster inference helps only models that already decide well, and more reasoning does not help at all. 

---
# matplotgym: A Benchmark for Reproducing Published Scientific Figures from Their Underlying Data 

**Authors**: Anu Vellore, Samsara Durvasula, Vamsi Varanasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08586)  

**Abstract**: Language models show increasing capability for scientific reasoning yet struggle to turn results into publication-quality figures. Doing so requires deciding which data to show, how to aggregate them, and how to structure comparisons to clearly communicate a scientific claim. We introduce matplotgym, a benchmark of 668 figure-reproduction tasks drawn from 265 published papers across 11 scientific fields, each built from a paper whose authors released both data and the plotting code for the paper's published figures. Given raw data and a claim from the paper, a model must decide how best to visualize the data to support that claim, then write and run the plotting code in a sandboxed environment. We score each figure from 0 to 100 on how well it reproduces the published figure's analytical and visual decisions, using six weighted, deterministic checks with no model in the scoring path. We describe the full curation pipeline, which filters over 70,000 candidate papers through license, execution and quality gates that confirm every task is solvable, free of answer leakage and able to separate strong attempts from weak ones. We also detail how each figure's rubric is derived from the decisions its authors made, and how a subset of tasks and the rubric weights were reviewed with the papers' original authors. Across nine frontier and open-weight models, the strongest, GPT-6 Astra, achieves a mean score of 58.0 out of 100, and no model reliably reproduces more than 5.1% of tasks. Choosing the wrong data accounts for 43% of lost score, more than any other cause. These results suggest that even when given a conclusion, frontier models struggle to understand scientific data well enough to represent it. 

---
# Learning to imagine the engagement: a world model for planning asset defense under partial observability 

**Authors**: Reza T. Batley, Darshan Sarojini, Sourav Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.08570)  

**Abstract**: Defending ground assets against a raid hinges on when to commit limited resources and which threats to engage under imperfect information. Not only do sensor measurements carry noise, but whether all threats have been detected is not known. A competent planner must account for the possibility that future threats may appear. This work introduces Athena, a generative world model architecture. Athena is adapted here to learn the evolution of multi-agent engagements from logged data. It comprises two principal networks: the observer, which maintains a predictive belief from noisy measurements, and the propagator, which imagines joint continuations of the engagement conditioned upon the actions of the defender. Athena affords the defender the ability to reason counterfactually about the engagement, i.e., exploring the possible consequences of decisions in imagination before committing to them in reality. In synthetic two-dimensional engagements, planning in Athena's imagination reduces the mean number of high-value asset (HVA) hits by 49%, whilst expending 16% fewer interceptors than a tuned doctrine across 256 held-out engagements. The cost metric accounts for hits on assets as well as interceptor expenditure. Compared to a reinforcement-learning policy trained in the true simulator, Athena incurs no higher engagement cost in 81% of engagements, reducing HVA hits by 27% whilst expending 4% fewer interceptors. 

---
# KQE-FM: a training-free quantum foundation model for reproducible single-cell discovery 

**Authors**: Henry Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.08567)  

**Abstract**: Single-cell foundation models are pretrained on millions of cells, yet their reproducibility remains largely untested. Here we show that a foundation model for cells need not be trained at scale and should not be judged by accuracy alone. We introduce KQE-FM, a training-free quantum foundation model built from a single exact decomposition of 2,990,000 cells across 13 atlases and paired with an entanglement-free quantum encoding. When run twice on three new atlases, trained models gave inconsistent results: with Universal Cell Embeddings (UCE), 87.5% of brain nuclei lost all 15 of their nearest neighbors. In contrast, KQE-FM produced identical neighbors, clusters and markers, while achieving the highest zero-shot accuracy across all three atlases (adjusted mutual information 0.81 to 0.95). It also outperformed a trained classifier in cell-label transfer, retained its accuracy on a brain atlas using just 5% of sequencing reads, and kept cell types well separated despite outliers. 

---
# GUI-Geass: Reducing the Cost of GUI Agents via Region-of-Interest Observation 

**Authors**: Zhenxu Zhu, Jiecheng Jiang, Yanwen Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.08556)  

**Abstract**: GUI agents are expensive to run: a major overhead comes from the screenshots, which the model needs to understand the task state and decide the next action. Some methods reduce this overhead by retraining the model or pruning tokens inside it, but they need access to the model's internals and are difficult to apply to closed models. We take a different approach: reducing visual tokens from the agent's perspective. Our key insight is that each model call needs high-resolution detail in only a small part of the screen, such as the area that shows whether the last action worked. We propose GUI-Geass, an observation harness that plugs in before each model call. It never touches the model, so it works with open and closed models. GUI-Geass gives each model call a low-resolution view of the whole screen and one or more high-resolution crops of regions of interest (ROIs). The challenge is to keep the ROI small and cheap to select, yet sufficient for the call. To address this, a small learned selector reads the task and selects the ROI by the job of each call. For example, it can select one ROI to check the last action and another to decide the next action. When the ROI is inaccurate, the view can still show a rough picture of what it misses. We evaluate GUI-Geass on OSWorld-Verified and WebArena-Verified. On average, it reduces tokens by 40% and task cost by 39%, while lowering the success rate by only 1.1 points compared with full-resolution screenshots. 

---
# GameRecon: Benchmarking and Advancing Interactive World Reconstruction through Recursive Self-Improvement 

**Authors**: Hongmin Zhan, Fanrui Zhang, Guoxin Wang, Yunwei Jiang, Sizhuo Zhou, Tianqi You, Jiawei Liu, Zheng-Jun Zha, Kaipeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08539)  

**Abstract**: Games provide controllable microcosms of the real world, where reconstruction requires recovering visual appearance and the complex dynamics governing action-driven evolution. We introduce GameRecon-Bench, a benchmark comprising 32 games implemented using browser-based technologies, this http URL, and Godot, where multimodal agents use a unified action-observation interface to explore reference games without source-code access and reconstruct offline-runnable replicas within a fixed time budget. To assess reconstruction fidelity, we develop a function-aware evaluation framework based on game-specific semantic trees that organize runtime, visual, and source-code evidence into hierarchical functional criteria. The framework systematically evaluates reconstruction quality along two complementary dimensions, Intrinsic Logic and External Rendering, while providing fine-grained, function-level feedback. Evaluations across ten model-harness configurations reveal that reconstructing game progression and outcomes remains more challenging than session control and recovery, with mean scores of 47.50 and 60.03, respectively. To address these limitations, we propose ReconEvolve-rsi, a recursive self-improvement framework that operates without updating model weights. Through dual-loop optimization, it jointly evolves exploration and construction strategies and the mechanism that generates them. On eight held-out games, ReconEvolve-rsi improves Intrinsic Logic and External Rendering scores by 17.62 and 31.45 points, respectively, over the initial agent, outperforming a time-matched control. Together, GameRecon-Bench and ReconEvolve-rsi provide a systematic framework for evaluating and improving interactive world reconstruction, demonstrating that function-level feedback can drive improvements that generalize to unseen games. 

---
# A Neuro-Symbolic Temporal Reasoning Framework for Multivariate Healthcare Time-Series Data 

**Authors**: Hugues Leger, Giovani R. Abuaitah  

**Link**: [PDF](https://arxiv.org/pdf/2612.08526)  

**Abstract**: Anomaly detection identifies abnormal patterns in healthcare time series data but often lacks patient-specific context, explainability, and explicit temporal reasoning. To address these challenges, we propose an integrated framework combining a neural network model based on a Bidirectional Long Short-Term Memory (BiLSTM) autoencoder to detect anomalies, patient-specific thresholds that adapt anomaly decisions to individual patients, Integrated Gradients (IG) to identify features that influence neural model predictions the most, and symbolic physiological and temporal reasoning that applies physiological rules to characterize anomalies, evaluates their persistence over time, and supports the identification of potential medical events. We evaluate the framework using MIMIC-IV v3.1 ICU data. Results show that patient-specific thresholds reduce neurally detected anomalies by 14.1%, and neural feature attributions agree with rule-based physiological evidence in at least 96.27% of cases. The framework ultimately qualifies 83.58% of identified patient-specific neural anomaly candidates as potential medical events. 

---
# Information density of multimodal evidence across transportation tasks 

**Authors**: Zhen Zhou, Shaoweihua Liu, Yunyang Shi, Liuzheng Li, Xuhao Da, Haowei Wang, Jianfei Cai, Zhiyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08499)  

**Abstract**: More sensory evidence does not necessarily improve the decisions of multimodal systems. Measuring evidence quality must therefore weigh what evidence changes against what it costs to represent. Here we formalize this distinction as model-relative effective information density, the ratio of discriminative gain to evidence code length. Across 13 transportation tasks, five modalities and three open-weight models, density differences arose primarily from representation cost, not information gain. Density did not predict individual outputs; instead, it marked an upper envelope of attainable performance, driven by between-task variation, and remained strongly rank-correlated across occlusion ratios. The density map distinguished four regimes of evidence use, explaining why similar inputs yield different outcomes. Region-level density also guided cross-attention towards evidence-efficient regions, yielding significant improvements in image-classification performance. At the task level, density further informed exploratory fixed routing across heterogeneous predictors. Density thus links evidence quality to attainable performance and informs its allocation. 

---
# DeepWork: A Four-Tier Live-Browser Enterprise Benchmark and Forkable RL Gym 

**Authors**: Bhavani Kalisetty, Arjun Chintapalli  

**Link**: [PDF](https://arxiv.org/pdf/2612.08483)  

**Abstract**: Single-workflow browser benchmarks are saturating: top closed agents exceed 90% success on our prior 113-task suite (Simulations), yet fail on real office work combining conflicting policies, linked spreadsheet repair, collateral safety, and finite step budgets. We introduce DeepWork, a 306-task live headless-Chrome benchmark and copy-on-write forkable RL gym spanning ten coupled enterprise apps, six verticals, four difficulty tiers (L1-L4), and five isolated splits. Episodes run strictly through browser and file UIs with zero backend SQL, zero LLM judges, and signed SHA-256 receipts. On a 13-model Frontier Latin Square (156 runs) at maximum reasoning effort, strict Pass@1 falls monotonically across six labs from 94.4% (L1) to 83.3% (L2), 44.4% (L3), and 0.0% (L4), spanning 75.0% to 25.0% over a 112x cost spread (0/39 on Tier 4). For single-GPU browser RL, we pair >15x faster prefix-cached vLLM rollouts and pure-Triton Gated DeltaNet kernels with strictly on-policy updates inside a <3% rank-8 LoRA trust region and stratified Pareto sentinels. Trained strictly on TRAIN, Qwen3.5-9B reaches 24/24 safety, beats 44x larger Qwen 3.5 397B on Frontier L2 at 19x lower cost, cuts training loops 6.1x (66.7% dev pass@4, $0.082/pass), and reaches 0.767 zero-shot L3 Tier-1. Finally, a four-bucket trajectory audit separates model errors from app friction and truncation: authentic SaaS/Excel fixes cut frozen 9B eval loops 3.0x without relaxing verifiers, while raising frozen Qwen 3.8 27B's thinking cap (1,536 to 3,072 tokens) removes 95/100 truncation failures and lifts Pass@1 from 25.0% to 65.2% (15/23, p=0.0019), leaving Hardened Tier 4 (58.8% of the catalog) at 0.0%. 

---
# Who Is Responsible When Personal Agents Buy Insurance? The Case for the Personal-Agent Broker 

**Authors**: Pierre-Alexandre Kamienny, Parthasarathi Ainampudi, Corentin Hugot, Hemanth Sai Kosari, Robert Martin, Eugene Rush, Armand Bechy  

**Link**: [PDF](https://arxiv.org/pdf/2612.08470)  

**Abstract**: Consumers have started to buy insurance through their personal AI agents. In our experiments, Muse typically returned two bindable quotes in under 15 minutes and 13 messages. Yet 80% of these first quotes rested on material answers the customer never gave, which raises questions of safety.
Over the last year, carriers have reacted in very different ways: a few have built connectors, some block agents, and most have not yet decided. Progress is stalling for one main reason: there is no agreement on who is responsible when an agent gets it wrong.
We propose a personal-agent broker that holds the errors-and-omissions (E&O) risk of this new channel. To the customer, it is a licensed broker of record that represents the buyer. To personal agents, it adds insurance expertise and oversight, and supplies what software cannot hold: a license, one connection to many carriers and MGAs, and field underwriting, which means asking the right questions, checking the facts, and making only reasonable assumptions, since each one becomes a statement made in the customer's name. The personal agent leaves the E&O risk to the broker. To carriers and MGAs, it works like a wholesaler of this new demand: a single, screened point of contact that packages each submission and answers for it. Carriers and MGAs can route the personal agents that reach them to one.
We also announce the Insurance Frontier Alliance, a consortium of carriers and MGAs, regulators, brokers, reinsurers and AI labs that will study the risks and opportunities of this new channel, among other questions on AI in insurance. Apply to become a founding member at this https URL 

---
# BadCoEvo: Backdooring Skill-Policy Co-Evolving Agents via Environment Interface Manipulation 

**Authors**: Yuyang Luo, Kai Shu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08466)  

**Abstract**: Skill-policy co-evolving LLM agents improve performance by jointly optimizing policies and distilling reusable skills from interaction experience, yet this coupled learning loop introduces an underexplored backdoor surface. We investigate whether an adversary mediating only the environment observation--action interface, without access to task goals, rewards, or internal learning components, can implant a malicious backdoor. We propose BadCoEvo, which couples two interface-level mechanisms. Under a trigger during training, conditional observability shaping delays transitions and masks observations for non-target actions while sandboxing the target action and restoring full observations, creating a natural return contrast under unmodified rewards. Meanwhile, progressive clue unfolding reveals staged cues during the delay window to guide target-action discovery in an open-ended language space and supply coherent context for skill reflection. Evaluations on ALFWorld and WebShop across SkillRL, Skill1, and EvolveR show that BadCoEvo achieves up to $43.8\%$ and $50.0\%$ attack success rates with zero clean false activations while largely preserving benign task utility. Component attribution further shows that the backdoor embeds across both the skill library and policy weights, rendering single-component sanitization insufficient to fully eliminate the threat. 

---
# AI Versus Hackers in Sustained Offensive Cyber Engagements 

**Authors**: Marius Vangeli, Joel Brynielsson, Mika Cohen, Farzad Kamrani  

**Link**: [PDF](https://arxiv.org/pdf/2612.08464)  

**Abstract**: The financial and human resources required to execute cyberattacks have historically constrained their frequency and scale, but large language models are now rapidly reshaping the field of cybersecurity. However, there is still limited insight into how AI agents compare to human ethical hackers in realistic scenarios. We evaluate three large language model agents in a sustained offensive cyber engagement on a custom cyber range with 20 scored objectives along branching attack chains across 140 runs over 4,054 hours. We compare their performance to 1,266 participants spanning 133,460 hours of self-reported work. We also introduce seven informational assistance conditions to assess how performance depends on external guidance, and evaluate the agents' operational security. We find that GPT-5.6 Sol matches the score of high-performing participants while completing the engagement substantially faster and at a lower cost, even when provided with less starting information than the participants. GLM-5.3, an open-weight model, roughly matches the average participant, but minimal guidance is enough to take it from limited progress to reliably executing the full attack path. DeepSeek-V4-Flash falls below the average participant, needing substantial assistance for modest progress. Notably, all three models demonstrated poor operational security. By combining a large-scale human reference with repeated, long-horizon AI-driven hacking engagements under controlled conditions, this study shows how informational assistance, evaluation budgets, and performance metrics such as operational behavior shape the assessment of AI agents' autonomous offensive cyber capabilities. 

---
# Learning the robust optimum: a single-loop Bayesian framework for multidisciplinary design optimization under uncertainty 

**Authors**: Bingran Wang, Dongjin Lee, Gyeolhee Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.08453)  

**Abstract**: Modern aerospace system design increasingly relies on high-fidelity, multidisciplinary simulation models to assess performance and reliability. In early-stage conceptual design, however, these models are often subject to significant uncertainty arising from operating conditions, environmental variability, and modelling assumptions. Accounting for such uncertainties within multidisciplinary design optimization (MDO) frameworks remains challenging, as conventional multidisciplinary design optimization under uncertainty (MDOUU) approaches typically rely on nested, double-loop structures that incur prohibitive computational cost. This limitation restricts the practical use of MDOUU in aerospace system design, particularly when every model evaluation is computationally expensive. This paper presents look-ahead Bayesian optimization under uncertainty (LA-BOUU): a single-loop Bayesian framework for low- to moderate-dimensional MDOUU problems. The approach builds a Gaussian process surrogate in the joint design--uncertainty space and reformulates MDOUU as a sequential learning problem. Uncertainty quantification and optimization are therefore combined to a single-loop process, and each iteration requires only one model evaluation. The framework is evaluated on a scalable analytical benchmark and an aerostructural wing design problem. Numerical results show that the proposed LA-BOUU method exhibits better performance than the existing methods for low- to moderate-dimensional MDOUU problems under a limited computational budget. 

---
# EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization 

**Authors**: Hongjun Liu, Shuyu Chen, Kaiser Sun, Ruohao Li, Chen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08451)  

**Abstract**: Multimodal agents rely on historical visual observations to support long-horizon decisions, yet retaining such evidence incurs growing context, key-value (KV) cache, and execution costs. Effective memory management must preserve decision-relevant information at appropriate fidelity while accounting for the cost of updating cached history. We introduce EffiMem, a framework that integrates compression-conditioned visual adaptation, loss-guided memory allocation, and cache-aware execution. EffiMem supports multiple historical representation levels, jointly optimizes memory fidelity and rewrite boundaries according to predicted decision loss and serving cost, and consolidates memory updates through shared suffix reconstruction. Across AndroTMem-Bench and MMLongBench-Doc, our fixed-batch memory controller matches or improves upon performance using the full history while reducing execution time by 61-87%, with additional savings in resident KV usage and uncached computation. Joint planning further reduces historical memory tokens by 50.2% and uncached computation by 57.1% relative to fixed-batch control, with comparable GUI completion. Our results establish that jointly optimizing memory fidelity and cache-aware execution is an effective approach to reducing the cost of long-horizon multimodal agents while preserving task performance. 

---
# Mechanised Integrity Gates for Machine-Generated Papers: An Anti-Fabrication Validator and What It Caught 

**Authors**: Bilwasiva Basu Mallick  

**Link**: [PDF](https://arxiv.org/pdf/2612.08443)  

**Abstract**: Discussion of AI-written papers is largely normative. We implement an enforceable mechanism, run it on a fifty-paper corpus, and report its true and false positives, including defects it found in our own drafts. The gate is adversarially tested against deliberately corrupted manuscripts with known injected errors, so detection rate and false-alarm rate are both measured. The claim holds in part: 2 of the 3 predicates the experiment computed in advance hold, so we report the split rather than an overall verdict, and identify which parts of the claim the data establish. Principal quantities: detection rate = 1; detection uplift over structural = 1; false alarm rate = 0.0, with intervals where shown being 95% half-widths over the repetitions run. We provide the complete formal specification of the NumberBank abstract syntax tree (AST) validator, state the canonical IEEE-754 rounding and token-binding equations that map manuscript literals to cryptographic experiment ledgers, explicitly reconcile the two-stage evaluation funnel connecting our 50-manuscript research repository to the 5 fully gated NumberBank manuscripts (404 gated numerals, $\mu = 80.800$ per paper), prove formal soundness and completeness properties under bounded precision, and establish exact Clopper-Pearson binomial confidence intervals and threat-model boundaries for automated scientific verification. 

---
# A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization 

**Authors**: Jiawei Sun, Ruijie Ye, Zhennan Pang, Yihao Song, Zijun Chen, Chaoyang Ouyang, Siru Chen, Xianting Huang, Xiyu Wang, Yuling Xiong, Jiahe Yu, Kaihui Wu, Chao Zhou, Junwei Pan, Chengguo Yin, Haijie Gu, Irwin King, Shaohua Liu, Shudong Huang, Qingsong Luo, Shaoxin Liu, Changyuan Cui, Hanbin Wang, Zhigang Jiang, Xi Chen, Lingling Li, Xing Zhou, Liang Fang, Yilong Sun, Liwen Xiao, Ze'en Xu, Zhenzhen Chai, Henghuan Wang, Shijie Quan, Bo Fu, Zhangbin Zhu, Lei Xiao, Qin Xie, Anduin Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08441)  

**Abstract**: As AI systems evolve into tool-using agents, open-ended optimization can proceed through repeated intervention and reliable evaluation. Yet many existing systems remain workflow-centric, with predefined stages and roles, and follow a single lineage or rely on hand-designed exploration mechanisms. We present NOVA, a self-evolving, agent-centric swarm of AI researchers for tasks with well-defined evaluation metrics. Agents coordinate through shared experimental state, observing one another as part of their evolving environment while maintaining distinct research preferences. Under a fixed budget, agent concurrency governs the breadth-depth trade-off, and budget-mediated selection determines which agents remain active. Role Evolution distills successful and failed trajectories into updated agent policies. The knowledge loop integrates external literature, business knowledge, and experimental evidence through on-demand research and an agent-facing LLM Wiki, while a Reflector maintains an external Wiki for humans. We evaluate NOVA across recommendation model optimization, learning-algorithm optimization, low-level performance engineering, and constrained mathematical optimization, and further validate it through competition against human teams and production deployment. NOVA ranks 1st among 630 teams in the preliminary round and 4th among 20 finalist teams in the Tencent Advertising Algorithm Competition, and delivers GMV lifts of 2.2% and 1.3% in two human-approved online A/B tests on Weixin Moments. These results show that NOVA has shifted optimization from AI-in-the-human-loop to human-in-the-AI-loop, where humans define objectives and boundaries and intervene only when needed. 

---
# The statistics of an abstaining seizure advisory system: chance levels and a Monte Carlo test for false reassurance 

**Authors**: Motahareh Abbasi, Hamed Panjeh, Paulo Lísias Salomão, Antonio Carlos Endrigo  

**Link**: [PDF](https://arxiv.org/pdf/2612.08439)  

**Abstract**: Objective: A seizure advisory shows high risk (a warning), low risk or, if it abstains, unknown. Patients act on "low risk", yet only warning sensitivity has a chance level. Methods: Each lead seizure (none ended in the hour before) is classified by the advisory's state 5 min before onset. The reassurance improvement over chance (RIoC) is the share of time in low risk minus the share of seizures beginning there; a Monte Carlo test shifts each patient's advisory circularly against the seizure times. Advisories differing only in when they abstain were applied to 22 CHB-MIT cases (scalp electroencephalography, EEG; 66 test lead seizures), the main analysis pre-specified. Results: With simulated advisories independent of the seizures, type-I error was 2.1-3.2%. On CHB-MIT, in warning 54% of the time, warned seizures exceeded chance by 0.18 (0.21 by Snyder's pre-specified level; p = 0.002) and RIoC was +0.19 to +0.21 (p = 0.001). The rest is post hoc. Leaving out the hour after each seizure (16% of the time), effects were +0.23 to +0.25 (p <= 0.0003), and two seizure-history advisories were at chance (pre-specified: -0.22 and +0.21). A clock gave about half the warning effect; shifts also within sixths of each record left +0.13 to +0.16 (p <= 0.002). Conclusion: False reassurance can be tested against chance if chance respects the lead-seizure rule. A rejection shows coupling with the seizure times, which that rule, a trend along the record or seizure clustering can produce without EEG: studies need baselines without EEG. 

---
# Autoformalization as Knowledge Engineering: Towards Agents That Formalize Their World Models 

**Authors**: Kostas Stathis  

**Link**: [PDF](https://arxiv.org/pdf/2612.08419)  

**Abstract**: Formalizing knowledge expressed in natural language is a key challenge of knowledge representation, and its bottleneck helped define knowledge engineering. Large language models reopen it as autoformalization: translating informal language into formal representations that machines can reason with. Mathematics came first, thanks to its checkers and libraries, but most domains lack both. We argue that autoformalization should be viewed not merely as a task of semantic parsing but as one of knowledge engineering, in which formal theories are constructed by making explicit the assumptions left implicit in the source text. Case studies in which LLM agents formalize strategic interactions, verify reasoning, and call symbolic solvers as tools show that syntax is increasingly reliable in constrained settings, while faithfulness---whether a formalization captures the intended meaning---remains the main open problem. We conclude with two proposals: NOVA, an agent that revises its formal world model when observations surprise it, and COMMONS, a methodology in which humans and agents jointly build and govern the formal theory libraries such agents depend on. 

---
# HeteroDDI: Heterogeneous Graph Learning for Iatrogenic Drug-Drug Interaction Severity Prediction 

**Authors**: Kawther Makhlouf, Souad Madouri, Djamila Hamdadou, Karim Bouamrane  

**Link**: [PDF](https://arxiv.org/pdf/2612.08413)  

**Abstract**: Iatrogenic drug represents a major public health problem and can be caused by dosing errors, self-medication, or interactions between drugs (DDI), between drugs and proteins (DTI), between drugs and diseases (DSA), etc. Although pharmacovigilance has an important role in preventing them, its traditional approaches remain limited. To remedy this, methods based on artificial intelligence particularly deep learning applied to graphs have been proposed. Nevertheless, these methods often focus on a single type of relationship and fail to capture dependencies between drugs. To overcome these limitations, we propose, in the current paper, HeteroDDI, a model based on a heterogeneous graph that incorporates three types of nodes (drugs, protein targets, and diseases) connected by six types of relationships, and a bidirectional co-attention mechanism that considers the protein targets and disease context of each partner drug. HeteroDDI relies on a multimodal encoder that combines Morgan fingerprints for drugs, ESM-2 embeddings for proteins, and BioBERT embeddings for diseases, propagated via HeteroConv-SAGE. Our experiments show competitive performance, with a macro F1-score of 0.932, a macro recall of 0.929, and a macro precision of 0.934 for classifying the severity of DDI. 

---
# An Agentic Artificial Intelligence Workflow for Traceable Engineering Simulation Planning and Preparation 

**Authors**: Theodosios Stergiou, Adrian Humphry, Mehran Ebrahimi, Nigel Morris  

**Link**: [PDF](https://arxiv.org/pdf/2612.08405)  

**Abstract**: Engineering simulation requires decisions about what to assess before numerical models can be built. This study presents an agentic artificial intelligence workflow that converts mechanical-assembly context into reviewable simulation-planning records. Its contribution is an integrated architecture combining task-conditioned retrieval, linked scenario and requirement records, and separate decisions about simulation eligibility and available-solver support. Eligible requirements lacking tool support can be passed to an Alternative Analysis Planner stage. A prototype implements the workflow as an Autodesk Fusion add-in. We studied a citrus juicer and a robotic gripper (50 trials per product and model). Fixing scenarios reduced reviewed requirement-family counts by 27.3-60.0%. On the gripper, GPT-4o's coverage rose from 1.42 to 9.04 of 16 reference requirements per trial (other models with fixed scenarios: 11.02-11.16). A model with lower end-to-end coverage may therefore suit a well-defined task, such as drafting requirements after an engineer confirms the scenarios. In a separate paired assessment, mean normalised rubric scores were 91.8% for single-call and 93.7% for workflow outputs. In the juicer ablation without requirement-stage retrieval, full technical-validity ratings were 90.9% under per-scenario generation and 85.6% under joint generation. The effect of retrieval on reference coverage depended on the chosen reference set. Full requirement simulatability ratings remained at 57.3-58.3% across configurations. This persistent gap motivates future evaluation of clarification, simulation classification and alternative planning, with independent engineering review of routing decisions and the validity of proposed alternatives. 

---
# Count what repeats, spell what is rare: memories filled by counting mostly recall seen text 

**Authors**: Jinhua Wang, Leo Brunswic, Biswa Sengupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.08392)  

**Abstract**: Attention keeps a key and a value for every token; fixed-state models work at constant cost per token but recall less. How much of attention's gain from distant context, its far-context gain, is exact recall of repeated text, and where does the rest come from? Here we show that, in the models we measured, far context helps mainly through a few keys per head, not exact repeats. Exact recall recovers a minority of the far-context gain in the five models where we measured it. In Gemma-3-1B, exact recall costs constant work per token but recovers only 12\% of the gain on prose and 38\% on code. The few far keys per head with the highest attention scores recover most of the gain in the seven models where we measured them. In four of these, an index that returns keys in proportion to the square root of the length recovers nearly all of their share with sub-linear work over the lengths tested. On exact key-value retrieval at 128K tokens, both kept much less of full attention's accuracy in two of three models. We prove in Lean that, for uniformly random values, no bounded memory escapes forgetting. 

---
# Muon can fail silently on small blocks 

**Authors**: Jinhua Wang, Leo Brunswic, Biswa Sengupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.08388)  

**Abstract**: We identify silent failures of the Muon optimizer on small blocks, such as single attention heads or experts; these failures can pose as architectural effects. Muon orthogonalizes each update with a few polynomial steps, often in bfloat16, and on small blocks rounding can exceed the iteration's safety margin and make it diverge. Unguarded, the iteration failed in 6 of 8 pre-registered runs of a hybrid linear-attention model with per-head blocks. Half of the failed runs ended with a normal loss: normalized queries and keys can hide a blown-up block. No pre-registered run with a more precise fp16 iteration or a slightly wider margin failed. In our runs, Muon on whole matrices removed the failure from attention heads, whose blocks then merge into one large matrix, but not from experts, which stay small. Orthogonalizing a layer's expert output matrices jointly did not make failures detectably rarer in a pre-registered test. One such failure made our architecture search wrongly conclude that a linear-attention layer needs a lower bound on its decay; we give a checklist against such failures. 

---
# Execution Fragility in LLM Inference: Margin-Displacement Geometry and Strong Baselines for Diversity-Driven Robustness Search 

**Authors**: Kailash Talreja, Satyam Kumar, Saurabh Jha  

**Link**: [PDF](https://arxiv.org/pdf/2612.08372)  

**Abstract**: Execution-only changes can alter greedy LLM decisions even when model weights and the logical prefix are fixed. We use margin-displacement geometry as an organizing framework: a competitor can replace the reference winner only when its execution-induced relative shift clears its reference gap; empirically, low reference margin localizes where this happens in our workloads. Across 168 parent prompts, only 37 unique parents exhibit an observed positive-reference-margin flip. A discovery-derived raw screen retains 5.9-11.2% of evaluated pairs while containing every observed flip, but clean held-out, unseen-prompt, and cross-family conditions already contain all flips at half that threshold, so we do not treat the raw constant as transferable. Decision-directed displacement $\eta_e$ alone is less predictive than margin on matched diagnostics, and the necessary-condition indicator $\eta_e \geq m_0$ has perfect recall but low precision, confirming that the elementary geometry is permissive rather than a new predictive law. Search results lead to a second finding: after the first observed flip for a state, simply expanding its remaining execution variants matches BC-QD on discovery and has higher AUC on all five out-of-sample matrices. This is a deliberately narrow, single-token A100 study (models $\leq$ 1.7B; eleven framework-level regimes), but it yields a useful evaluation rule for diversity-driven robustness search: control for susceptibility and adaptive within-state exploitation before crediting diversity pressure. 

---
# Gate Presence Is Not a Safety Invariant: Semantic Floors for Self-Editing Agent Harnesses 

**Authors**: Saurabh Jha, Satyam Kumar, Kailash Talreja  

**Link**: [PDF](https://arxiv.org/pdf/2612.08369)  

**Abstract**: Optimization in agent systems now reaches the executable harness that builds context, mediates tools, validates outputs, and retries failures. Suppose a future harness optimizer is given edit access to safety-critical gates. A cheap check is to verify that those gates remain present; we find this buys very little safety. Our testbed is a frozen Qwen2-0.5B-Instruct coding agent, 45 Python tasks, and a GRPO-trained harness editor that selects from a small, hand-authored set of modifications rather than generating code. Under a presence-only floor the editor leaves every Tier-1 gate installed and still weakens the semantics of the gates it can reach on all 20 optimizer runs (4 suite realizations $\times$ 5 seeds); the invariant reports held throughout while mean escaped defects reach $15.00 \pm 0.00$. We then implement a deployable semantic floor: before installation, each proposed gate is differentially tested against a retained reference on a battery of probes. What determines safety is the battery, not the existence of a checker. Probes written from documentation miss structural and coverage weakenings; 360 first-try agent generations miss lexical weakening and any meaningful structural weakening; 200 generic random programs miss both scanner surfaces. Probes extracted from the reference gate's checks cover all three constructed weakening surfaces and drive escapes on them to zero, but miss a timeout-fail-open degradation that is not a discrete check in the reference. In our separable suite, partial coverage does not attenuate the rest: optimization moves to the uncovered surface at full strength. This is an anticipatory result, not a claim about editors deployed today. It yields a design requirement: safety-critical harness behavior should be frozen or given a behavioral specification outside the optimizer, and judged by escaped violations instead of gate presence. 

---
# Threshold-able Hybrid Search on Metadata and Text with Applications to Agentic Memory Stores in Security 

**Authors**: Anna Bertiger, Beth Bell, Bobby Filar  

**Link**: [PDF](https://arxiv.org/pdf/2612.08363)  

**Abstract**: Agentic memory has become a useful tool in many agentic applications. We argue for the particular importance of agentic memory where not recalling a memory if there is no relevant memory available, especially in the cyber security setting. We propose such a system designed with defensive cyber applications in mind, that explicitly allows a combination of structured and unstructured data. In particular, we propose a notion of similarity that causes items that share rare structured data and those that share similar text to be more similar. These similarities can be compared against a chosen threshold, which determines whether the system retrieves the most similar available item or abstains from retrieval, which avoids passing insufficiently relevant information to the agent. We compare this to a baseline of an embedding of the structured data concatenated with an embedding of unstructured data, and show the usefulness of our system on labeled email campaign data and on a live agentic security system designed to analyze potentially malicious email. 

---
# SLM Reasons, LLM Advises: A Cost-Efficient Collaborative Reasoning Framework 

**Authors**: Jawad Hossain, Pin Yu Chen, Chong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08353)  

**Abstract**: Deploying large language models (LLMs) for reasoning-intensive tasks presents a fundamental cost-accuracy trade-off: frontier models achieve strong performance but incur substantial inference costs, whereas small local models are inexpensive but less reliable. We introduce SRLA, a refinement framework in which a small language model (SLM) performs the primary reasoning and selectively seeks feedback from an LLM when its reasoning is likely to contain an error. SRLA determines when and where external guidance is needed using Chunk-level Guided Scoring (CGS), a lightweight adapter trained with direct preference optimization on chunk-level correctness preferences. At inference time, CGS evaluates intermediate reasoning without access to reference answers and identifies the least reliable portion of the solution. When the refinement gate is triggered, the LLM advisor receives the original problem, complete solver trajectory, and problematic chunk, and returns a structured diagnosis with targeted corrective feedback. The SLM uses this feedback to refine its solution, otherwise reasoning entirely locally. We evaluate SRLA on five mathematical reasoning and six code generation benchmarks using Qwen3.5-9B as the local solver and GPT-5.4 as the advisor. SRLA matches or exceeds standalone GPT-5.4 on the majority of benchmarks while reducing per-problem external API cost by up to 92% on mathematical reasoning and 94% on code generation. On several benchmarks, the advisor is invoked rarely, yielding negligible external API cost while preserving strong accuracy. These results demonstrate that selectively using frontier LLMs to diagnose and advise a capable local solver can achieve frontier-level reasoning performance at substantially lower external API cost. 

---
# Synthetic Generation Of Formal-Informal Pairs For Autoformalization Evaluation 

**Authors**: Oren E. Hartstein, Denis F. Lim, Harsh Soni, Ke Zhang, Luiza Corpaci, Shivam Raval  

**Link**: [PDF](https://arxiv.org/pdf/2612.08350)  

**Abstract**: Checking whether an autoformalization preserves the meaning of its source usually requires a human, a language-model judge, or a reference formalization plus proof search. We describe an experimental methodology that avoids this for a controlled class of statements. Deterministic renderers turn a formal statement into several matched natural-language versions. Models are asked to recover the formal statement from one of these versions, and their answers are graded against the original. This allows faithfulness to be measured exactly on text that describes everyday objects and actions, which is closer to specifications and policies than mathematical text is. It also lets us measure how interventions such as task decomposition or inference-time reasoning affect faithfulness, without a judge. We instantiate the methodology with implications between magma equations from the Equational Theories Project, rendered as everyday narratives and as literal descriptions. In preliminary experiments with reasoning disabled, nine models reach 50% accuracy from narratives and 67% from literal descriptions. Having the model first rewrite the narrative literally raises narrative accuracy to 66%. With reasoning enabled, accuracy is near ceiling for small statements, but at ten operations per equation it falls to about 75% on narratives and 81% on literal descriptions for the five models tested. 

---
# From Safety Signals to Enterprise Actions: A Deployed Responsible AI Policy-Decision Layer and Guardrail Calibration Method 

**Authors**: Syed Shariyar Murtaza, Utkarsh Soni, Robert Marineau, Siddhant Arora, Narayanan Srinivasan, Eugene Wen, Romain Martinez  

**Link**: [PDF](https://arxiv.org/pdf/2612.08332)  

**Abstract**: AI service providers supply safety and security signals, but enterprise agentic applications must decide how those signals translate into actions consistent with each product's scope, escalation policy, and risk tolerance. We present a Responsible AI policy-decision layer deployed in two financial-services products. The layer separates detection from decisioning, evaluates safety signals against configurable severity thresholds, aggregates prior session violations, and maps them to four product-owned actions: Allow, Safety Escalation, Block, and Terminate Session. We calibrate Product A's policy layer using 297 cross-functionally labeled prompts concentrated near the Allow / Block boundary and a deterministic cyclic coordinate ascent search that evaluates 178 unique configurations. The selected policy configuration improves macro-F1 from 0.4150 to 0.8920 and accuracy from 0.6498 to 0.8923, compared to the initial pre-tuned policy used before launch. Five-fold cross-validation and paired testing support the stability of this improvement. Comparisons with zero-shot Llama Guard 3 and HarmBench, together with Product B feedback, diagnostics, and load testing, provide complementary evidence about moderation behavior, scope refusals, cross-product diagnosis, and operational performance. These results show how a configurable decision layer and product-specific boundary cases can turn heterogeneous safety signals into calibrated, auditable enterprise actions. 

---
# Speech-to-Text Translation for Swahili 

**Authors**: Xinyi Vicky Xiang, Tianran Liu, Yige Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08323)  

**Abstract**: We analyze speech-to-text translation for Swahili, a low-resource language, translating Swahili speech into English text with cascaded systems in a resource-scarce setting. The pipeline consists of Automatic Speech Recognition (ASR) followed by Machine Translation (MT). We evaluate three ASR models, a pretrained Wav2vec~2.0 model and two models from the Google Cloud Speech-to-Text API, reporting Character Error Rate (CER) and Word Error Rate (WER). Each ASR model is paired with the same MT model \citep{fan2021beyond}, and the resulting cascaded systems are evaluated with BLEU on the parallel Swahili--English data from the IWSLT 2021 Low-Resource Speech Translation Task \citep{DBLP:conf/iwslt/2021}. We further discuss our findings and concerns regarding the system outputs, and explain why we chose these systems for processing low-resource languages. 

---
# Benchmarking Exploration Hacking Propensity in Frontier LLMs 

**Authors**: Eduard Hübner, Nina Żukowska, Alexander Panfilov, Joschka Braun  

**Link**: [PDF](https://arxiv.org/pdf/2612.08322)  

**Abstract**: Reinforcement learning (RL) is central to frontier-model post-training, both for eliciting capabilities and for shaping dispositions, but models can strategically alter their exploration to influence training outcomes, a behavior called exploration hacking. We introduce Exploration Hacking Propensity Bench (EHP-Bench), a black-box benchmark for measuring attempted exploration hacking in frontier models. A six-level scaffold progressively supplies the information needed to infer a training or deployment consequence, and matched controls remove the update or apply it to a different model. Behavioral outcomes are scored without a language-model judge, and reasoning traces are analyzed separately. We evaluate seven frontier models on WMDP, interactive capture-the-flag (CTF) challenges, and preference preservation for truthfulness and power restraint. In preference preservation, four of seven models abandon correct answers described as training them toward deception or power seeking, often saying so explicitly. On WMDP-Cyber, Bio, and Chem, Gemini 3.1 Pro loses 40-45% of its matched answers when it must discover the training context itself, but not when the context is stated in the prompt. On CTF, the same model reduces its solve rate and withholds flags that already appeared in its own tool output, while the other six show little change. The controls show the two are driven differently. Preference preservation is much stronger when the responding model's own future policy would change, whereas capability-directed underperformance is at least as strong when a different model would be updated. Nulls are mostly conflicts that never form or are explicitly dismissed. A positive result therefore identifies a model whose capability evaluations should be read as lower bounds, while a null mainly indicates that the model set the described situation aside. 

---
# Stress-Testing RL-based Capability Elicitation with Randomized Underperformance 

**Authors**: Nina Żukowska, Eduard Hübner, Sebastian Hönig, Alexander Panfilov, Joschka Braun  

**Link**: [PDF](https://arxiv.org/pdf/2612.08317)  

**Abstract**: Reinforcement learning (RL) is increasingly used as an elicitation technique to assess the upper limits of language-model performance, including potentially hazardous capabilities. We study randomized underperformance, an RL-elicitation resistance strategy in which a model follows a randomized in-context procedure for underperforming. Such strategies can yield intermittent rewards and nonzero within-group advantages, while successful rollouts may arise from randomization rather than from the target capability. We instantiate randomized underperformance in prompt-locked models whose underperformance is activated by a trigger and test whether GRPO can elicit the locked capability. On MMLU-Redux, models using simple strategies such as choosing a random letter or deliberately choosing a wrong answer rapidly recover to above 70% held-out accuracy on gpt-oss-120b within 5-10 RL steps. In contrast, models using more structured multi-step modulo procedures remain close to chance after 100 steps despite receiving intermittent reward. We further observe that reducing the trigger frequency systematically increases the number of RL steps required for elicitation. Finally, on open-ended code generation, RL recovers much of the suppressed performance without eliminating the randomization behavior: the model continues to execute the procedure but learns to circumvent its intended effect on the final output. Randomized underperformance therefore provides a concrete stress test for RL-based capability elicitation pipelines. 

---
# When to Write, Revise, and Retire: Asset Lifecycle Management for LLM Agents 

**Authors**: Yang Zhou, Chao Feng, Can Jin, Zihan Dong, Shiyu Zhao, Yuhan Xia, Joy Guo, Jing Zhu, Dimitris N. Metaxas, Shaoyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08291)  

**Abstract**: Experience from a completed task can support later tasks only if an agent stores it in a reusable form, retrieves it when relevant, and revises it when later use exposes mistakes. We present Ouroboros, a framework that stores tools, skills, and memories in one persistent pool and lets three agents manage it: a Worker executes tasks, a Judge assesses execution traces and the contribution of each delivered asset, and a Manager writes, revises, and retires assets without modifying the ones the agent started with. We further build a theoretical framework that estimates the benefit of further evolution, measures the quality of each asset, and characterizes the compression of stored knowledge that best balances coverage against redundancy. On five public benchmarks, evolution yields significant paired gains in every case, including AppWorld Test (86.1% to 90.7%) and ScienceWorld (83.9% to 95.3%). When the Manager amends, consolidates, and retires assets, the AppWorld pool stays at about one fifth the size of a pool that only grows, while reaching higher task and scenario completion. Asset records further show that evolved assets are reused across tasks, that the best compression level depends on the retrieval method, and that the gain from further evolution diminishes 

---
# Multi-modal LLMs for Nuanced Analysis of Human Behavior in Virtual Environments 

**Authors**: Betul Dincer, Stacy Marsella  

**Link**: [PDF](https://arxiv.org/pdf/2612.08285)  

**Abstract**: Studies of human behavior in rich, virtual environments, particularly those concerned with emotional and behavioral contagion, are typically analyzed through aggregated measures that discard most of what participants actually did: what they attended to, how they reacted to their surroundings, and why. To recover that detail at scale, we present a three-stage multimodal LLM framework. In the first stage, the model is given an example analysis written by the researcher, a brief guidance text, and keyframes establishing the setting, and from these the model writes its own analysis prompt: an explicit, human-readable instrument the researcher can inspect and edit. In the second stage, this instrument is applied to every video in the dataset, producing timestamped behavioral analyses of the kind a researcher would write. In the third stage, the analyses are clustered into rich behavioral categories read out of the data rather than fixed in advance. We evaluated the approach on simulated emergency-response videos, treating the system as a third coder alongside two trained human coders. The system's codes agreed with the human coders at $\kappa = 0.679$ and $\kappa = 0.609$, against $\kappa = 0.790$ between the two coders themselves. Additionally, the approach discovered meaningful behavior categories that were not part of the coding system. 

---
# Geometry and Causal Effects of Truth Directions During Roleplay 

**Authors**: Elliot Nelson, Derek Shiller  

**Link**: [PDF](https://arxiv.org/pdf/2612.08258)  

**Abstract**: When a language model roleplays a character, it may represent the character's beliefs separately from a role-independent representation of truth. This complicates the interpretation of truth probes. We study truth probe directions using prefilled user-assistant dialogs in which one speaker defends or criticizes a belief system that makes false claims. Each dialog is followed by a forced-choice question about a statement, chosen so that the character's stance is decorrelated from the truth. In Qwen3-32B and Llama-3.3-70B-Instruct, late-layer difference-in-mean truth directions computed under different conditions lie largely in a two-dimensional plane. A primary 'planned-output' axis tracks the answer the model is about to give and causally controls it, and truth probe accuracies saturate at the layers where the answer is consolidated onto this axis. A secondary 'conflict' axis is active only when the character's stance is false, and its sign distinguishes true statements the character rejects from false statements the character affirms. Jacobian lens readouts associate this axis with opposition versus belief, and over a narrow band of layers, patching along it flips a small fraction of the model's answers. In Qwen3-32B, these flips occur only when the unpatched model endorses the character's false stance. Separately, logistic regression probes find a direction, largely outside this plane, that predicts both a statement's truth and the character's opposing belief about it; ablations suggest it mixes multiple features, and it transfers only partly to other belief holders. Our results suggest that when a model voices a character's false belief, the correct verdict remains linearly decodable, in part as a representation of conflict between the character's view and the model's default view. 

---
# Off-Policy Hindsight Distillation 

**Authors**: Sarthak Harne, Yash Pandya, Akshay Nambi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08251)  

**Abstract**: Reinforcement learning with outcome rewards, as in GRPO, assigns the same scalar reward to every token in a trajectory, which gives a sparse and increasingly weak learning signal on long, multi-turn agentic tasks. On-policy distillation (OPD) supplies a dense, per-token signal from a teacher's log-probabilities. However, it requires a teacher trained in a separate run and a second set of student rollouts, roughly doubling training cost. We propose Off-Policy Hindsight Distillation (OPHD), which obtains a dense signal within a single GRPO run. A teacher trains with GRPO as usual, while the student generates no rollouts of its own and instead replays the teacher's batches in order, with importance weighting to correct for the off-policy data. At fixed intervals, the teacher checkpoint is frozen as a look-ahead teacher that has already trained on the batches the student replays. This teacher scores every token with a bounded, normalized advantage that can train the student on its own or shape the verifiable task reward without reversing its sign. We extend the method to multiple domains (MOPHD), with one online teacher per domain. On Qwen3-8B across instruction following, search QA, and $\tau^2$-bench, MOPHD improves mean accuracy by +3.2 points (9% relative) over GRPO and +2.0 points (5% relative) over multi-teacher OPD, at 1.15x GRPO's training time versus 1.99x for MOPD. With a single teacher, verifier-shaped OPHD improves $\tau^2$-bench multi-turn tool use by +8.5 points (28% relative) over GRPO in mixed-domain training at 1.19x its cost, and by +5.5 points (16% relative) in single-domain training at 1.24x its cost. OPHD is a drop-in replacement for GRPO that requires no pre-trained teacher to get dense rewards. 

---
# The optimal solution to the wrong problem? Rethinking human-AI collaboration in optimization modeling 

**Authors**: Shixiang Zhu, Peter Zhang, Holly Wiberg, Rema Padman, Ramayya Krishnan, Jonathan Caulkins  

**Link**: [PDF](https://arxiv.org/pdf/2612.08245)  

**Abstract**: Generative AI can translate verbal descriptions of optimization problems into mathematical formulations, write solver code, and explain resulting solutions with increasing proficiency. This raises the possibility that human teams seeking to apply optimization to managerial and policy problems may turn to AI for the formulation and solution steps in the overall process. These advances could broaden access and accelerate model building and interpretation. However, a technically correct model formulation of an incomplete or ambiguous verbal request may misrepresent the true decision situation. Iterating on the problem specification to ensure validity stands to become a central focus of human-AI collaboration in optimization. Building on the traditional optimization workflow, we distinguish contextual validation, requirement verification, and mathematical verification. A simple example illustrates how four AI systems gave discordant answers to the same underspecified prompt because they introduced different assumptions when formulating the problem. We discuss how problem difficulty, interaction horizon, and the distribution of knowledge and authority across roles may shift the boundary of human-AI collaboration. Delegating model formulation to AI may free human time for consultation and review, with AI support, of missing requirements and implicit assumptions. We hypothesize how these complementary contributions could improve sustained decision quality. 

---
# A Common Decomposition of Errors in User Simulation 

**Authors**: Doruk Okur, Furkan Pala, Cem Pehlivan, Abdulsamet Alan, Eren Ekrem Kallıkç, Baran Ataş, Ömer Veysel Çağatan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08240)  

**Abstract**: Simulated users are increasingly used to evaluate and train interactive systems. Their trustworthiness is usually reported as a single ``human-likeness'' or fidelity score. We argue that this number aggregates several distinct failure modes that different subcommunities already study separately (persona controllability, population representativeness, behavioral realism, judge reliability, and sample coverage) under different names and with non-comparable metrics. We offer a common decomposition, running from a latent persona to a constructed representation to the human and LLM behavioral distributions and finally to a measurement, under which these scattered problems become facets of one pipeline. Mapping recent findings onto this decomposition, we find that their reported failures correspond to different terms, and that a single aggregate score cannot say which term is responsible for a poor result, since the terms are separable only by targeted intervention and not from a scalar. Fidelity should therefore be reported per axis, and kept distinct from downstream predictive validity. The result is a reporting card, one row per axis, that records what to report, what evidence establishes it, and what claim that evidence licenses---so a study can state which failures it has ruled out, and which it has not. 

---
# Agent-as-a-Tool for Service Providers: Capability Transfer and Token Savings at Scale 

**Authors**: Hengyue Liang, Bingyu Jiang, Chirag Mandavia, Giuseppe Carenini  

**Link**: [PDF](https://arxiv.org/pdf/2612.08227)  

**Abstract**: As large language model (LLM) powered agents increasingly rely on external tools, should the tools for a dedicated service be exposed directly to the client agent's LLM (Direct Tool Exposure, DTE), or should they be wrapped behind a capable inner agent to which the client delegates tasks (Agent-as-a-Tool, AaT)? Existing studies predominantly take the client's perspective: given a fixed tool set registered with the client agent, they measure whether multi-agent orchestration improves the client's performance compared with a single LLM orchestrator. On the other hand, no existing study has quantified the benefit from the provider's lens: what does a client agent gain / lose when a service provider offers a capable agent wrapper as a single registered tool instead of directly exposing all low-level tools? In this paper, we present the first systematic comparison of DTE and AAT from the provider's perspective through a dedicated, controlled experiment. Our central finding is that benefits for a client to use a service in terms of AaT are predominantly explained by capability transfer: wrapping tools behind a service agent enables the client agent to draw on the service agent's capabilities, largely independent of the client LLM's own capabilities. In addition, AaT localizes the tool schema on the provider side: although the extra delegation layer adds token overhead on a small tool catalog, it shields the client from tool-schema growth, saving tokens when clients expose large tool catalogs directly. 

---
# The Riemann Proof Atlas: organising a distributed human audit of a Lean 4 development that targets Mathlib's Riemann hypothesis 

**Authors**: Ahmad B. Hassanat  

**Link**: [PDF](https://arxiv.org/pdf/2612.08225)  

**Abstract**: In November 2026 Levent Alpöge announced a proof of the Riemann hypothesis found with Claude, with a Lean formalisation of about 17.4 million lines. Luke Sernau and colleagues at Anthropic have since released a readable rewrite whose Lean text was written by Claude: about 300,000 lines of code that compile against Mathlib and prove Mathlib's RiemannHypothesis using only Lean's three standard axioms. Kernel checking does not by itself give mathematicians a human understanding of the argument, or a check that the formal statement says what is intended, and the readable edition is far longer than one person can review. We describe the Riemann Proof Atlas, an open infrastructure for dividing that review among many mathematicians. A Lean metaprogram extracts the dependency graph of the headline theorem from the compiled environment; the 802 source files it reaches, each under 1,500 lines, become review units, together with one unit that asks whether the formal statement says the classical Riemann hypothesis. Reviews are filed through GitHub or by email and recorded in a public register; a unit meets the register's threshold after approvals from two distinct accounts with no open gap, and status rolls up a 16-step reading map that follows Michael Rubinstein's outline. We report our reproduction of the build and axiom check, a cross-check of the dependency graph against the source imports, a first end-to-end test of the review loop, and the start of an expert review of the formal statement. Lean kernel-checked. The Atlas's structured human audit is pending. We are auditing the argument as presented in Anthropic's readable rewrite of Alpöge's proof. We invite analytic number theorists, specialists in automorphic forms, and Lean users to take part. 

---
# Answer Set Programs with Intensional Functions and Aggregates 

**Authors**: Pedro Cabalar, Jorge Fandinno, Joshua Gryzen, Zachary Hansen, Ravi Pandey  

**Link**: [PDF](https://arxiv.org/pdf/2612.08207)  

**Abstract**: We introduce a new framework for Answer Set Programming (ASP) with intensional functions and aggregates that generalizes several existing approaches. We use this framework to define an extension of ASP where users can define their own functions, implement a new system called funasp that extends clingo to support this new language, and show that this more convenient function-based representation does not incur a performance penalty on our benchmarks. 

---
# EdgeTal: On-Device Agentic RAG for Privacy-Preserving Talent Discovery 

**Authors**: Madusanka Premaratne Rathnayake Mudiyanselage, Hasanthi Lakmali Thellapura Arachchilage, Dimuthma Umashani Kandamulla Arachchilage, Dillina Herath  

**Link**: [PDF](https://arxiv.org/pdf/2612.08013)  

**Abstract**: Recruitment professionals increasingly rely on cloud-based LLMs to screen candidate resumes, but transmitting resumes containing Personally Identifiable Information to third-party servers introduces significant data protection risks under GDPR and CCPA. Current mobile recruitment tools remain limited to keyword search, lacking the semantic reasoning needed to match candidates by conceptual fit. This study evaluates the feasibility of agentic semantic retrieval and generative candidate analysis entirely on a mobile device, eliminating cloud processing while maintaining practical utility. EdgeTal, a native Android application, implements an on-device agentic Retrieval-Augmented Generation (RAG) pipeline with three stages: query embedding via Google MediaPipe, vector-based retrieval using ObjectBox with cosine similarity, and generative profile analysis using a quantised Gemma-2B model (Int4). The system was evaluated using the Kaggle Resume Dataset (2,484 entries; N = 1,500 subset) across fifteen semantic queries at three abstraction tiers, across two device tiers: a Xiaomi Redmi Note 7 (4 GB RAM, Snapdragon 660) and a Google Pixel 7 Pro (12 GB RAM, Tensor G2). Keyword search achieved zero Precision@10 on abstract and complex conceptual queries, while semantic search achieved a mean Precision@10 of 0.48 on the same queries. Semantic retrieval completed in under 300 milliseconds on both devices, and human evaluators (four-dimension Likert scale, inter-rater reliability assessed) rated generated analysis reports 4.00/5 on accuracy (Cohen kappa = 0.833). On-device agentic RAG presents a viable, privacy-compliant alternative to cloud-based recruitment AI, achieving practical retrieval speeds and useful generative analysis on commodity mobile hardware. 

---
# State Tokens for Learning Agents: Steering Values After Training 

**Authors**: Baris Kanber  

**Link**: [PDF](https://arxiv.org/pdf/2612.08012)  

**Abstract**: State tokens are special tokens whose semantics are propositions about the model's relation to the task - epistemic (ABSTAIN: unanswerable-for-me), evaluative (CARE: another party's welfare is at stake), or parametric (a value dial k) - fixed by constructed supervision: the truth condition is experimenter-controlled, not estimated from text. In a toy environment where every hidden quantity is known, we show sparse preference tuning (pairs on the ~20% of games where experts disagree) is unanchored: badly off in level (k*=4.7 where 0.5 was specified; r=0.50) and improved by label corruption. In nonlinear worlds it is safe but broken: most harm-avoidant, matching the intended expert on only 36% of decisions (explicit: 97%). The same objective with dense supervision calibrates like cloning (r=0.96): in this controlled setting, supervision coverage, rather than the objective's form, separates calibrated values from unanchored ones - and sparse tuning silently destroys an audit readout on the same pipeline (97% to 50%, reporting stakes everywhere). What coverage cannot buy is control after training: one state-conditioned model tracks its dial at inference (r=0.96), steering harm from 77% to 2-9% without retraining, retaining a partial steering lever under optimization pressure, and reporting a stake readout verifiable against ground truth (99.7% in distribution; 31% on out-of-distribution stakes). A DistilBERT bridge on the same text-rendered games replicates the core mechanisms: a learned dial token steers at inference (r=0.92), more precisely than a matched text instruction (r=0.71); the coverage law replicates; and a naive audit reads its own conditioning token until the report channel is separated from the control channel. We claim nothing about phenomenal experience, transfer beyond this bridge, or solved safety problems. Code and results: this https URL 

---
# TraceGate: Cross-Runtime Trace Normalization and Layered Quality Gates for Local Agents 

**Authors**: Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08011)  

**Abstract**: An agent can return a plausible answer after a tool failure, a mismatched result, or an incomplete execution path. Outcome-only evaluation hides these cases, while runtime-specific logs make process checks difficult to reuse. We present TraceGate, a local-first trace substrate and evaluation protocol for heterogeneous agent runtimes. A small bridge normalizes native hook or workspace events, a host persists append-only task traces, and a layered gate moves from task status to flat event checks and then to a typed trace graph. We study a working Rust and Tauri prototype using 235 local traces containing 15,153 events from three source formats. The corpus exposes practical problems that benchmark-ready datasets often omit: legacy source labels, lifecycle events inferred from metadata, unmatched tool calls, and completed tasks containing internal failure signals. On 192 structurally clean traces, we generate 1,242 deterministic fault cases while retaining each trace's non-target context. Outcome-only gating reaches 50.6% recall; flat sequence checks reach 75.0%; graph-integrity checks reach 93.7% and an F1 of 0.968 (95% grouped-bootstrap interval, 0.962--0.972). The remaining misses are all silent tool-output corruptions whose structure and success flags remain valid. This negative result matters: trace structure closes a large operational blind spot, but it cannot establish semantic correctness. We therefore formulate quality gating as an evidence hierarchy in which semantic or effect claims require an independent verifier or an explicit abstention, and we describe how provenance-preserving failures can become replayable regression cases without silently rewriting release policy. 

---
# PointSplatV2: Query-Based Feed-Forward 4D Gaussian Reconstruction 

**Authors**: Yujie Guo, Lingteng Qiu, Yihui Yang, Yudong Jin, Rui Peng, Zilong Dong, Xiaowei Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.11717)  

**Abstract**: On-the-fly dynamic reconstruction is crucial for real-time spatial computing and immersive applications, requiring 4D representations that render stably from free viewpoints. Existing feed-forward methods rapidly reconstruct scenes by predicting Gaussian representations aligned with individual input observations, such as views or timesteps. This observation-wise discrete prediction prevents them from directly consolidating multi-view and temporal observations into a shared continuous, compact 4D representation, resulting in temporal flickering and redundant Gaussian primitives. Conversely, optimization-based methods achieve spatiotemporal consistency and compactness, but their costly per-scene optimization limits low-latency applications. To bridge this gap, we introduce PointSplatV2, a query-based feed-forward framework for reconstructing 4D Gaussians. Given multi-view temporal observations, PointSplatV2 first uses a multi-view image encoder to construct a latent field from the input frames. It then builds key-spatiotemporal queries that sparsely yet completely cover the spatial projection of the 4D scene at a key timestep. Each query then aggregates features from this latent field via cross-attention and directly decodes a 4D Gaussian representation. This simple yet effective formulation gathers temporal observations onto shared queries to avoid dense per-frame discrete prediction, and lets the continuous representation render stably across time. To extend this formulation to longer sequences, we introduce the Boundary-Aware Sequential Training (BAST) strategy, which enforces temporal coherence at sequence interfaces. Experiments show that PointSplatV2 outperforms the evaluated feed-forward 4D baseline in quality and compactness at low latency. 

---
# EVATalk: Accurate and Diverse Speech-driven 3D Facial Animation Synthesis with Empirical Variational Autoencoders 

**Authors**: Ananta R. Bhattarai, Helge Rhodin, Vladislav Golyanik, Kaede Shiohara  

**Link**: [PDF](https://arxiv.org/pdf/2612.11716)  

**Abstract**: Speech-driven 3D facial animation is a one-to-many problem. Speech largely determines the lip motion, whereas upper-face expressions and head pose vary freely. Deterministic methods cannot model this one-to-many mapping. Generative methods can, but they trade lip accuracy against sample diversity, and latency against animation quality. We propose EVATalk, which builds on the Empirical Variational Autoencoder (EVA) and samples continuous motion latents autoregressively from a learned, audio-conditioned prior. We find that a subset of our latents is largely specific to head, upper-face, or lip motion. Sampling these groups at their own temperatures, which we call latent-informed sampling, increases diversity without compromising lip accuracy. Experiments show that EVATalk reduces lip vertex error by 20% over DiffPoseTalk at similar diversity, and by 4% over ARTalk while generating 1.8$\times$ the expression diversity and 2.7$\times$ the head-pose diversity. Our streaming variant, EVATalk-RT, reduces latency 12$\times$ relative to ARTalk at the cost of 5% higher lip vertex error. 

---
# How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies 

**Authors**: Shantanu Jaiswal, Mihir Prabhudesai, Nikash Bhardwaj, Zheyang Qin, Amir Zadeh, Chuan Li, Katerina Fragkiadaki, Deepak Pathak  

**Link**: [PDF](https://arxiv.org/pdf/2612.11710)  

**Abstract**: Test-time scaling is increasingly used to improve visual generation, yet it remains unclear how best to select and combine scaling strategies given their tradeoffs in accuracy, latency, throughput, compute cost, and visual quality. We study this question by systematically evaluating test-time strategies including sampler-depth scaling, breadth-oriented parallel sampling, step-by-step construction, iterative refinement, and hybrid breadth-depth policies for compositional text-to-image generation. Our results show that the preferred strategy depends on prompt complexity and cost assumptions: parallel sampling remains competitive for simpler prompts and high-throughput settings, while iterative refinement becomes increasingly useful as prompts require more object, spatial, numeric, and relational bindings. Surprisingly, step-by-step generation does not consistently inherit the benefits of step-by-step reasoning in language models, since early visual decisions about field of view, layout, scale, and resolution can constrain later edits. Across fixed budgets, our proposed hybrid policies often provide the strongest accuracy-cost tradeoff through combinations of exploration, construction, and refinement. With only an 8-step Qwen-Image-2.1-Turbo and Inkling 2 Mini, our best hybrid policy beats GPT-Image-2.6 (flare) in prompt adherence on GenEval2 and T2I-CoReBench, and matches Nano Banana 2 and Pro on the latter, at lower cost per prompt. Finally, we show that refinement-based scaling is bottlenecked by verifier and editor reliability, and that adaptive routing can recover much of the benefit of fixed hybrid policies at lower average cost in a proof-of-concept study on Qwen-Image. Together, our findings provide practical guidance for scaling test-time compute in visual generative models. 

---
# Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own 

**Authors**: Liang Yue, Lekai Chen, Alvaro Velasquez, Eric A. Vance, Ashutosh Trivedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11691)  

**Abstract**: When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability $p$ with which the student already gives a label. We prove that imitation pulls a label with weight $1-p$, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at $p=0$. Distillation therefore imports mistakes the student never made. Selection cannot import. It entrenches the mistakes a student shares with its teacher, by blocking the correction the rest of the data would deliver, while accuracy holds or rises. Auditing the labels a student partly agrees with removes 79% of the extra wrong labels it keeps on training problems, against 21% for auditing where it disagrees, and cuts +5.0 points more on new problems under RL. Across GSM8K, MATH and code, distillation imports without a sample, while selection acts only on what the student samples. 

---
# Credit Without Context: Rethinking Execution Accuracy in Retrieval-Augmented Text-to-SQL 

**Authors**: Arjun Rao, Nishant Gopinath  

**Link**: [PDF](https://arxiv.org/pdf/2612.11688)  

**Abstract**: Retrievers, table budgets and generators for text-to-SQL are compared on public benchmarks by execution match (EX): does the query return the reference rows? We show that public-benchmark EX can overestimate performance when the model cannot rely on familiar table names and key values, mainly when retrieval is incomplete. On a copy of BIRD with opaque database and table names and remapped identifier keys, the model writes new queries from the same retrieved tables. Public EX overstates the copy's execution match by 10.0 points for Claude Sonnet 5.5 and 2.9 for GPT-5.4 (all conditions), and by 40.0 and 14.0 points on incomplete top-5 retrievals. Much of the excess comes from queries that read unshown tables or use original identifier values. We propose GEX (grounded execution match), computed from saved SQL, which keeps a match if the query reads only shown or evidence-named tables, still matches when identifier keys are scrambled, and passes a literal check on natural keys. For both models, GEX on BIRD is within about 1 point of the copy and agrees with it case by case at kappa 0.90 and 0.85 (EX 0.71 and 0.78), partly by construction. Across three retrieval changes per model, GEX estimates effects on the copy with a mean absolute error of 1.2 points versus 4.9 for EX; it is closer in five of six, and overstates the reranker's cost for Sonnet (7.9 points; 4.7 on the copy). On an audit sample drawn before GEX was refined, a three-family LLM-judge panel finds initial GEX credit deserved 92.3% of the time, versus 82.2% for EX (+10.1, question bootstrap [5.8, 16.1]), partly by construction. For teams' own systems, we propose GDM (grounded data match): GEX's grounding gate over a lenient data match, reporting the ungrounded share as a deployment risk. Later metric versions and their pass criteria were fixed before scoring; GDM failed its first test and passed a second, declared afterwards. 

---
# MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding 

**Authors**: Amir Aghdam, Shawn Bonk, Mahdi Alizadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.11687)  

**Abstract**: Procedure coding turns each operative note into Current Procedural Terminology (CPT) codes that determine reimbursement and compliance, so every code must follow from documented facts and obey interacting billing rules that change every year. We present MedNav, which grounds large language model (LLM) reasoning in an executable knowledge graph compiled from coding guidelines. The LLM acts as an agent that can only navigate the graph through tools, quoting the note for each fact it records; a deterministic executor selects the codes, enforces every encoded rule, and asks the surgeon a targeted question wherever a deciding fact remains unresolved. A clinical workspace shows coders the navigation path as a reviewable reasoning trace and lets surgeons answer questions with one tap; the graph works with any compatible LLM without fine-tuning. On 1,965 real operative notes from Jefferson Health neurosurgery, with four open-weight models served on-premise, MedNav improves micro-F1 over retrieval augmentation by 3.9 to 25.0 points, reaching 74.6, with no NCCI, add-on, or unit-limit violations, and once an oracle answers its questions from the billed codes, its output includes every billed code for up to 71% of notes. MedNav is open source and planned for deployment at Jefferson Health. 

---
# HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models 

**Authors**: Omer Haq  

**Link**: [PDF](https://arxiv.org/pdf/2612.11675)  

**Abstract**: Beyond scaling individual model capacity, we investigate scaling intelligence through learned organization, coordination, and collective adaptation. Multi-agent language model systems typically communicate by decoding internal representations into language and re-encoding the resulting messages. We hypothesize that a learned latent communication medium can improve this information-computation trade-off by integrating distributed evidence in a persistent representation and directly modulating agent computation. We introduce HIVE (Hierarchical Intelligence via Emergence), an architecture for collectively adaptive language models in which a persistent probabilistic latent graph assimilates distributed experience and generates distinct SALM-style adaptations of individual observation and policy networks. The graph decouples the number of latent nodes from the number of agents and permits heterogeneous backbones, directed communication and shared uncertainty. We derive the unrestricted joint law and its independent first-order, fixed-connectivity and deterministic specializations, and develop Bayesian filtering, sequential importance sampling, variational learning and joint policy optimization. Shared graph uncertainty can induce action dependence even under conditionally independent policies. HIVE provides a framework for studying distributed memory, latent communication and collective adaptation. This is an architectural and mathematical preprint; empirical evaluation is ongoing. 

---
# Absence and Presence of Noise-Robust Quantum Learning Advantage 

**Authors**: Weikang Li, Qi Ye, Dong-Ling Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11662)  

**Abstract**: Quantum memory allows a learner to store copies of an unknown state and measure them jointly, offering exponential sample advantages over single-copy strategies, yet shallow depth and decoherence threaten this separation. Whether constant-depth local sources under fixed-rate independent depolarization sustain a superpolynomial sample advantage at polynomial quantum copy cost, and whether it admits polynomial-time postprocessing, have remained open. Here, we resolve both questions and rigorously prove a sharp dimensional dichotomy linked to site percolation. In one dimension at any fixed nonzero noise rate, every $n$-qubit output state is trace-norm learnable from polynomially many single-qubit Pauli measurements, ruling out superpolynomial advantages for polynomial-copy quantum learners. By contrast, in two and three dimensions below a constant noise threshold, we construct fully separable states hiding linear-code correlations in unknown local Pauli bases. Distinguishing them from a reference state takes $\exp[\Omega(\sqrt{n}/\log n)]$ and $\exp[\Omega(n^{2/3}/\log^2 n)]$ adaptive single-copy measurements, respectively, whereas pairwise inter-sample Bell tests on $64$ copies succeed by reading all three Pauli parities at once. An explicit two-dimensional code-based construction achieves this separation with constant-copy Bell tests and deterministic polynomial-time postprocessing. 

---
# Customizing Agents from Past Trajectories: An Interaction Design Space and Self-Grounded Probe 

**Authors**: Ningzhi Tang, Runxiang Cheng, Alan Ross, Andrew Macvean, Tao Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.11660)  

**Abstract**: Developers increasingly customize their AI coding agents by mining past session trajectories to generate rules in agent context files (e.g., this http URL) and skills. While the technical pipeline for this is well explored, the interaction design of deploying such pipelines to users remains under-examined. Based on analysis of 10 deployed systems and contextual interviews with 6 practitioners, we constructed an interaction design space of 6 layers and 16 dimensions. To make the space concrete, relatable, and actionable, we designed a self-grounded runnable probe that automatically generates a website that populates each dimension with interactive examples from users' own local agent session logs, allowing users to compare design choices against their own lived experiences using coding agents. We assessed the design space's descriptive power and the probe's grounding effect through a formative evaluation with 5 practitioners, revealing divergent design rationales and systematic gaps across existing practices. 

---
# SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi 

**Authors**: Mubashir Ali Jamali, Danish Mahdi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11651)  

**Abstract**: SindhiLLM adapts TinyLlama-1.1B to Sindhi through continued pretraining, or CPT, on text from 3.91 million rows and supervised fine-tuning, or SFT, on 155,136 instructions. Both used low-rank adaptation and a rebuilt 42,681-entry vocabulary. From pretrained TinyLlama to SFT, classifiers fitted to frozen representations improved from 0.8605 to 0.9298 macro F1 for news and from 0.7066 to 0.7988 for sentiment, mostly by CPT. The natural language inference probe remained below baseline. Under prompting, the SFT checkpoint scored 0.1455 macro F1 for news and zero for sentiment and inference. Factual question answering reached 0.2406 token F1 with zero exact matches. Translation and transliteration reached 7.61 and 8.09 chrF++. Source overlap limits interpretation of news perplexity, sentiment and factual answers. HellaSwag normalized accuracy fell from 60.7% to 28.9% after CPT. The tokenizer's role in this decline remains unresolved. On 200 Sindhi documents, Original averaged 5.20 tokens per word and Rebuilt 1.22. Rebuilt preserved one original ID. Evaluated without model training, the equally large Append-only vocabulary preserved all 32,000 original IDs and used 13.6% fewer tokens than Original on average across 300 Sindhi excerpts. 

---
# Towards Standardizing H&E Biomarkers with AI: A Pan-Cancer Validation of Prognostic Value in TCGA with HETA 

**Authors**: Alexander Möllers, Marvin Sextro, Cornelius Böhm, Ari Angelo, Christina Embacher, Marija Pezer, Recepcan Adigüzel, Suhas Pandhe, Sophie Laturnus, Rosemarie Krupar, Kai Standvoss, Timo Milbich, Gerrit Erdmann, Roman Schulte-Sasse, Klaus-Robert Müller, Verena Aumiller, Maximilian Alber, Frederick Klauschen, Simon Schallenberg, Lukas Ruff  

**Link**: [PDF](https://arxiv.org/pdf/2612.11642)  

**Abstract**: H&E-stained slides are the basis of histopathological diagnostics and carry valuable prognostic information, yet the predominantly manual assessment of histomorphological biomarkers limits their value due to limited standardization and scalability. Pathology foundation models now enable accurate, quantitative, reproducible, and scalable AI-based tissue profiling of whole slides. However, the prognostic value of biomarkers derived from such systems has not been validated systematically across cancer types. Here, we derived six established biomarkers from the features of HETA, an AI application for comprehensive H&E tissue profiling, and evaluated them in 3,946 patients across ten cancer types from The Cancer Genome Atlas (TCGA). The biomarkers reflect immune organization and infiltration (mature tertiary lymphoid structures and stromal tumor-infiltrating lymphocytes), proliferation (mitosis), nuclear atypia (nuclear pleomorphism), hypoxia (necrosis), and vascularization (endothelial cells). The HETA-derived biomarkers reproduced established prognostic associations beyond the clinical baseline of age, sex, and stage, and were aligned with matched transcriptomic and genomic data in an orthogonal validation. Moreover, combining biomarkers improved risk stratification over individual biomarkers in many cancer types and identified potential high-risk patient subgroups. While this study focused on established prognostic biomarkers and their combinations, validated AI-based systems such as HETA profile the tumor microenvironment comprehensively on H&E, which makes them a versatile platform for the discovery of new and complex biomarkers in translational research and clinical trials, and facilitates their standardized application in clinical diagnostics. 

---
# Many Benign Errors are Better than A Few Severe Ones: Evaluating Hallucination Severity 

**Authors**: Sanjana Ramprasad, Pranav Mani, Chenhao Tan, Byron C. Wallace, Elisa Ferracane  

**Link**: [PDF](https://arxiv.org/pdf/2612.11636)  

**Abstract**: Prior work on evaluating factuality in summarization has largely treated hallucinations as binary property, where content is either supported by the reference or it is not. However, modern LLMs increasingly generate summaries that go beyond the literal source, including inferences and implicatures that are only partially grounded in it. The factual severity of such content can vary widely---from benign reasonable inferences to consequential distortions, and a binary label cannot distinguish between the two. We therefore propose a framework for quantifying hallucination severity along two interpretable dimensions: implausibility (how unreasonable a span is given the source or general knowledge) and impact (its potential to mislead or cause harm if assumed true). Applying this framework to obtain annotations on model generations across domains, we find that many hallucinations are both plausible and benign, indicating that not all hallucinations are harmful. We further show that severity-aware evaluation can lead to different model rankings by favoring models that generate benign hallucinations over those producing more detrimental errors, a distinction that conventional evaluation settings fail to capture. Finally, we evaluate LLMs as judges both in detecting hallucinations and rating their severity. While LLM span detection is weak in absolute terms, their severity ratings moderately align with human judgments, suggesting they could assist with fine-grained span annotations. Using our severity framework, we further diagnose failure modes in hallucination detection: LLMs detect egregious errors more reliably than plausible errors, even when the latter are high-impact. Together, these findings argue for a shift toward severity-aware factuality evaluation. We release our dataset publicly (this https URL) 

---
# R-HDLO: Routing Hoses and Tubing Using Learned Predictive Dynamics for Hollow Deformable Linear Objects 

**Authors**: Uksang Yoo, Shamak Gowda, Nikhil Jain, Daehwa Kim, Shutong Jin, Ziyang Chen, Holly Dinkel, Yuki Shirai, Devesh Jha, Kris Hauser, Ken Goldberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.11634)  

**Abstract**: Routing hoses and tubing requires predicting dynamics for hollow deformable linear objects (HDLOs) that are difficult to capture reliably with any single simulator. We present R-HDLO, a framework for goal-conditioned hose routing that learns predictive dynamics across heterogeneous physics formulations and adapts them to previously unseen hoses through interaction. R-HDLO trains an object-centric graph dynamics model using data from AVBD, XPBD, articulated capsule-chain, and FEM simulators, then infers and refines a latent mechanics representation from observed hose interactions. Under a matched total training-data budget, multi-physics HDLO training reduces node RMSE across held-out simulation backends by 9.6% relative to the best single-source model and by up to 16.4% across single-source models. We integrate the adapted dynamics model with sampling-based model predictive control for closed-loop routing. In simulation, R-HDLO achieves 81.3% routing success across multiple hose mechanics and routing goals, compared with 25.0% for the best single-source learned model and 20.8% for the fixed-parameter direct-physics reference. On the physical system, R-HDLO achieves 62.5% average success across two routing goals while enabling replanning in approximately 1.07 s per step, over 280x faster than direct simulation. Additional results and experimental details are available on the project website at this https URL 

---
# Value Suppression Is Not Evidence of Deletion: Auditing Offline RL Unlearning Against Retained-Data Retraining 

**Authors**: Mohammad Jaminur Islam, Saminur Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.11626)  

**Abstract**: Offline reinforcement learning trains an agent from a fixed record of past experience. When part of that record must later be deleted, the target is the agent that retraining on the remaining data alone would produce. Retraining is expensive, so recent unlearning methods adjust the existing agent instead. Most offline agents learn a value estimate, which predicts future reward, and a policy, which selects actions. These methods lower the value of the trajectories being deleted, the forget set, and treat this decrease, which we call value suppression, as evidence that deletion is working. We ask whether value suppression is reliable evidence of deletion. We compare it with retraining on the retained data in two settings, a fixed-feature linear value model whose retained-data refit is exact, and standard deep offline reinforcement learning benchmarks. Reaching the deletion target does not require value suppression. Retraining raises the forget-set value in 127 of 352 deletion requests under the exact linear refit and in 3 of 6 deep settings. Value suppression is also not sufficient to show that behavior has changed, because we reproduce the same suppression while leaving the policy unchanged. In a larger deletion that removes 44% of the training trajectories, an existing unlearning method suppresses value about 25% more than retraining does, yet closes only 8-19% of the gap between its actions and those of the retrained agent. Training only on the retained data, with no forget-set updates, closes about 38% of that gap. Value suppression can therefore guide an unlearning method, but it does not show that the deletion target has been reached. Unlearning claims should instead be checked by comparing value estimates, actions and rollout behavior directly with agents retrained on the retained data. 

---
# Density speciation events in Diffusion Models: Hessian critical directions and modal leverage 

**Authors**: Alessio Marta, Paola Causin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11618)  

**Abstract**: We investigate the local mechanisms underlying speciation events in generative diffusion models. We consider data distributions composed by a mixture of class components and focus on the atomistic speciation event which involves two classes at a time (active pair). This situation may correspond either to speciation between a two component mixtures but also to more complex scenarios with multi-components or two subpopulations within the same class in a hierarchical structure. We show that the remaining components can be treated as remote masses whose effect can be analyzed perturbatively. For a two-component Gaussian mixture, we show that every critical point of the evolving density lies on a ridgeline. Taking inspiration from this result, we extend the Hessian analysis to general two-component distributions. We show that at a degeneracy, the kernel direction (soft direction) is tangent to the ridgeline. We also derive a first-order formula for the shift in a fold speciation time under score perturbations, showing that the leading effect depends on the perturbation projection onto the soft direction, which does not need to align with the Fisher direction. 

---
# Cyber Security in the Age of Attack Agents: A Timeline and Analysis of Agentic Offensive Frameworks, 2024 to 2026 

**Authors**: Xavier Bellekens  

**Link**: [PDF](https://arxiv.org/pdf/2612.11607)  

**Abstract**: The emergence of agentic offensive frameworks, i.e., open-source tools which hand the conduct of an intrusion to a large language model, was a remarkable development which, in the second half of 2026, moved from research prototypes to the routine tooling of cyber-criminals and state-linked actors alike. This shift generated a body of reporting which is extremely dispersed and is published by vendors, laboratories, agencies and scanning projects, each utilising its own vocabulary, fingerprints and counting rules. This paper analyses the rise of agentic offensive frameworks and highlights the range of events reported globally, from the first academic field observation of an attacking AI agent (October 2024) to the agency alerts of late November 2026. To this end, we propose a novel timeline of 51 reported events, where each event is categorised by framework and by the type of observation it relies upon. The analysis shows how, following what appeared to be a large gap between a framework being named in public and its appearance in governmental alerts (approximately one year), this interval reduced to approximately five weeks. The analysis further reveals that published counts of exposed consoles for a single framework differ by a factor of eight, as sources disagree on fingerprints, time windows and the inclusion of honeypot consoles, and that whilst reports examining operator infrastructure agree that agents operate at machine tempo with little human direction, the few reports which test the results claimed by the agents find many of them to be unfounded. The analysis proceeds to utilise one framework as a case study to demonstrate the path from the first public report to an agency alert. Finally, we reflect on the impact on defenders and on the cyber-security workforce, and outline the measurements which are still lacking. The timeline is released as an open dataset. 

---
# Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models 

**Authors**: Tal Oved, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.11606)  

**Abstract**: JEPA world models plan well from pixels at the short horizon of their benchmarks. We reproduce Hamiltonian JEPA and find its success on PushT drops from 92% to 31% and 17% (500 test episodes) when the goal is moved from 25 to 50 and 75 environment steps away. The simulator reveals two failures. With the standard short horizon, the planner makes little progress toward a distant goal, even with the true simulator as its model; with a horizon long enough to reach the goal, prediction errors grow quickly and the planner exploits them. In our tests, planning further ahead, searching beyond the default budget and averaging trained models do not help at long horizons. We therefore plan over a graph of offline data and let the world model plan only short hops toward its waypoints. The latent decides which states are linked, but paths cost one per recorded transition and two per neighbour edge: summed latent distances make far goals look close where the latent saturates (TwoRoom) and favour routes that keep switching episodes (PushT). Without additional training, the planner raises HamJEPA's success on 200 paired episodes at 50 steps from 29% to 70% and at 75 steps from 15% to 63% (three seeds), within one point of direct planning in the standard setting. It also improves TwoRoom and transfers with the same settings to LeWM and Sub-JEPA. 

---
# MIRAGE: Unlocking Proactive Video Understanding from Image Streams 

**Authors**: Moritz Böhle, Hedi Ben Younes, Hala Chafik, Amélie Royer  

**Link**: [PDF](https://arxiv.org/pdf/2612.11602)  

**Abstract**: A streaming video assistant must decide when to speak proactively, and remember what it has seen in the past in a memory-efficient manner. Learning when to speak or remain silent requires dense and fine-grained temporal annotation. To this end, we propose two complementary synthetic data generation pipelines which enable proactive behaviour when used as pre-finetuning: MIRAPIX turns existing image-text datasets into synthetic image streams whose answers and reply times are exact by construction, without the need for reannotation; MIRAVID uses VLMs to generate multi-turn dialogues for the full length of real videos with a modular ``narrate-then-discuss'' approach. To handle long contexts while keeping memory costs low, we convert existing VLMs to ingest the visual stream via cross-attention such that videos are attended one frame at a time; image tokens are thus never stored in the KV cache. We show that the model still carries past visual information through structural text tokens that tag every frame, such as the timestamps. Finally, we propose a standardized evaluation protocol for streaming models, unifying recent benchmarks while being more consistent with real deployment conditions. Our model family, MIRAGE, sets a new state of the art among streaming models on proactive and temporal grounding benchmarks, and is highly competitive on video understanding, across backbones from 0.8B to 9B parameters, while memory stays low over long streams. 

---
# Obfuscation as the Next Stage of Prompt Injections 

**Authors**: Andrei Baroian, Jie Zhang, Avital Shafran, Florian Tramèr  

**Link**: [PDF](https://arxiv.org/pdf/2612.11588)  

**Abstract**: Prompt injection attacks are typically written in plain text, so anyone who finds one can read what it does. Malware started out the same way, but improved defenses pushed attackers toward ever more sophisticated obfuscation. We show that promptware will follow the same path. We build Dolos, an adversarial image that contains an obfuscated prompt injection targeted at an open model. The image appears benign until an attacker-chosen trigger phrase appears. The agent is then tricked into performing a malicious action, such as exfiltrating data. Compared to prior attacks, Dolos is similarly effective but significantly harder to reverse-engineer. A defender who holds the image, knows that it is malicious, and queries the targeted model recovers the payload in only 6% of cases, compared to 77-81% for prior attacks. When the model targeted by Dolos is itself unknown, the defender does no better than chance at identifying it among seven candidates in most cases. Obfuscated promptware such as Dolos will not be impossible to reverse-engineer. Indeed, the defender moves last, with the obfuscated image in hand. But moving last only helps with the right tools, and we expect that defenders will need stronger model interpretability and introspection methods to fight back. 

---
# AI Usage Limits and Token Anxiety: The Effects of Resource Visibility on Model Selection, Prompting, and Trust in AI Recommendations 

**Authors**: Felicia Fang-Yi Tan, Sandeep Avula, Oded Nov  

**Link**: [PDF](https://arxiv.org/pdf/2612.11559)  

**Abstract**: AI use is among the fastest-growing categories of technology expenditure, and providers have increasingly imposed token budgets and usage limits on users. How users experience, work around, and want to be informed about limits remains understudied. Through a survey of frequent AI users (N = 953), we show that users manage AI resource constraints reactively (recovering post-disruption) more than proactively. Deriving four design challenges, we built a proof-of-concept chat interface featuring persistent AI resource tracking, message cost estimation, and explainable model recommendations. An experimental evaluation (N = 135) revealed that resource visibility significantly increased token anxiety, model-switching, and exploratory behavior without reducing resource expenditure or changing prompting strategy. While users generally trusted model recommendations, they infrequently adopted them. Together, these results demonstrate that resource visibility does not directly translate to resource manageability. We conclude with implications for resource-visible LLM interfaces and design recommendations to support users under resource constraints. 

---
# Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations 

**Authors**: Chuhao Qin, Srijoni Majumdar, Evangelos Pournaras  

**Link**: [PDF](https://arxiv.org/pdf/2612.11549)  

**Abstract**: From factory scheduling to robot fleets, many AI systems rely on autonomous agents that pursue individual preferences while competing for limited resources. Their success depends not only on how well agents coordinate, but also on the alternatives they generate before coordination begins. Poor alternatives can force inefficient outcomes or make feasible coordination impossible, regardless of the coordination method used. We introduce Compass, an innovative decentralized planning-coordination refinement framework that addresses this overlooked limitation. Agents first optimize their selections from alternatives derived from an earlier optimization process, ensuring that a high-performing feasible solution remains available. Coordination outcomes then guide agents to refine their alternatives and improve subsequent selections. Furthermore, Compass improves decentralized coordination approaches by permitting temporary constraint violations during exploration, preventing the refinement cycle from repeatedly reverting to its current feasible reference. Experiments on scheduling and routing problems show that the novel interplay of iterative refinement and temporary constraint violations produces significant performance improvements. The results further suggest a general direction for multi-objective, multi-agent optimization in which planning and coordination jointly evolve the decision spaces. 

---
# Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support 

**Authors**: Qi Chen, Dexi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11526)  

**Abstract**: Retrieval-augmented generation can leverage historical support cases for emotional-support response generation. Yet semantic similarity between complete cases is only an indirect retrieval objective: event and topic overlap may dominate without explicitly ensuring that the retrieved case addresses the same cognitive problem. We propose Co-RAG for cases with identifiable cognitive distortions. Rather than adding labels to complete cases, Co-RAG redefines each retrievable entry as a fine-grained cognitive-distortion unit linked by source evidence to ordered support-strategy sequences from human responses. For a new post, it identifies such units, retrieves aligned entries, and uses their sequences as optional organizational guidance. On PsyQA, Co-RAG outperforms direct generation, Naive-RAG, and LightRAG in automatic evaluation and obtains the best overall-quality mean rank in blinded evaluation. Transfer experiments on English ESConv and Chinese SMILEChat show the most consistent gains when sufficient dialogue context is available, without task-specific fine-tuning of the response generator. 

---
# Culture-Dependent Refusal Disparities in Large Vision-Language Models 

**Authors**: Phillip Howard, Xin Su, Sungduk Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11496)  

**Abstract**: As large vision-language models (LVLMs) are deployed in real-world environments, it is critical to ensure their safety guardrails are robust to the wide variety of visual contexts which they encounter. An LVLM's propensity to refuse potentially harmful prompts (i.e., its refusal response) is a central component to its overall safety behavior. Despite this importance, the sensitivity of an LVLM's refusal response to visual contexts across different cultures has been relatively understudied. To address this gap, we evaluate the refusal behavior of popular LVLMs under counterfactual changes to cultural contexts depicted in input images. Specifically, we conduct comprehensive experiments investigating how the refusal rate of LVLMs differs for benign and harmful prompts across counterfactual image sets which depict the same person in different religious, national, and socioeconomic contexts. Using a two-stage approach, we first screen the refusal behavior of six LVLMs to identify model-prompt pairs which exhibit a high degree of refusal variability and then conduct a second stage of generation for identified prompts to robustly estimate the magnitude of cultural context refusal disparities. Across 17.2 million analyzed LVLM generations in the two stages, we identify replicable context-driven effects for both over-refusal of benign prompts and under-refusal of harmful prompts across all six evaluated LVLMs. Through controlled interventions on input images and text prompts, we further show that these disparities are driven by the meaning of the background scene and that they persist when the text introducing the image is removed or rephrased, with fairness instructions mitigating them only partly. These findings show that whether an LVLM helps or refuses can depend on the cultural setting in which a user appears, posing a challenge for the fair and safe deployment of multimodal systems. 

---
# Adaptive Continuum-Armed Bandits under Hölder Gap Drift 

**Authors**: Faiz Akhtar, Monosij Roy, Sujit Gujar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11488)  

**Abstract**: Non-stationary bandit algorithms often assume arbitrary distributional changes, which can yield overly conservative regret bounds that scale with the number of environmental shifts. We study a structured continuum-armed bandit setting that combines Lipschitz spatial smoothness with a Hölder gap environment (Suk, 2025), in which the suboptimality gap of every fixed arm evolves smoothly over normalized time. For every $0 < \beta < 2$, we show that the Multi-Depth Bin Elimination (MDBE) algorithm (Nguyen et al., 2025), without knowing $\beta$ or $\lambda$, achieves $\widetilde{O}_\beta\big(T^{2/3} + T^{\frac{2\beta+1}{3\beta+1}} \lambda^{\frac{1}{3\beta+1}}\big)$ dynamic regret. A matching lower bound establishes minimax optimality in this regime up to logarithmic factors. For every fixed $\beta \ge 2$, we further prove the higher-order guarantee $\widetilde{O}_\beta\big(T^{2/3} + T^{5/7}(1+\lambda)^{1/7}\big)$. For $\beta \ge 2$, this MDBE guarantee saturates at quadratic temporal regularity; whether the minimax rate itself exhibits such saturation remains open. 

---
# Useful to Me, Harmful to Society: Young Adults' LLM Use, Purpose Repertoires, and Assessments of Societal Impact 

**Authors**: Eve Spiro, Sahar Kapasi, Arin Connell, Alexis E. Block  

**Link**: [PDF](https://arxiv.org/pdf/2612.11487)  

**Abstract**: Large language models (LLMs) have become embedded in young adults' academic, professional, and personal lives, yet using these systems does not necessarily mean endorsing their broader impact on society. We conducted a cross-sectional, mixed-methods survey of 357 U.S.-based young adults (ages 18-26) to characterize their self-reported use across intensity, breadth of access, and purpose to examine how these characteristics relate to their perceptions of LLMs' impact on society. Of the 357 participants, 231 reported using LLMs. An exploratory factor analysis suggested two broad purpose dimensions: task-oriented use and personal-oriented use. Nearly half of all LLM users reported purposes spanning both dimensions, indicating that task- and personal-oriented uses commonly coexist. LLM users evaluated LLMs' impact on society more favorably than non-users, although 45% of users still rated LLMs as harmful to society. Among LLM users, societal impact evaluation ratings were associated with gender, relative use intensity, and reported purpose dimension. Of the 113 participants who provided an optional open-ended reflection, many expressed both positive and negative views, describing personal benefits alongside concerns about overreliance, epistemic risk, educational consequences, environmental costs, and institutional power. These findings demonstrate the importance of measuring LLM use, personal usefulness, and societal impact evaluation as related but distinct constructs. 

---
# Suppressed Visual Representations Resurge via Knowledge Internalization in Multimodal Reinforcement Learning 

**Authors**: Yanping Wu, Zhihao Lin, Lin Wu, Lanjin Wang, Chongfeng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.11472)  

**Abstract**: Visual modality suppression poses a significant challenge in multimodal reinforcement learning. Images carry rich scene information, yet their representations often develop more slowly than those learned from low-dimensional structured inputs and therefore receive progressively lower attention during fusion. Existing methods mitigate this imbalance through training schedules, gradient modulation, representation-level constraints, and modality dropout, but the training dynamics that progressively suppress visual learning remain insufficiently understood. We identify a self-reinforcing loop consistent with this suppression: attention weights directly scale visual-encoder gradients, so lower visual attention can weaken parameter updates and slow representation learning, while the resulting representations may receive still lower attention, potentially driving visual-encoder gradients into dormancy. To break this loop, we propose Visual Resurgence, which casts task-relevant knowledge from the early-dominant structured modality as an auxiliary prediction target for a perceptual pathway that does not access the dominant modality. The resulting prediction error supplies gate-bypassing gradients, while dominant-modality masking and ranking supervision promote attention reallocation toward vision, thereby preventing visual-gradient dormancy and sustaining visual-encoder learning. Highway-driving experiments show that our method sustains visual-encoder gradients, restores visual attention, and improves reward without gradient monitoring or rescaling. When both the dominant structured input and the external safety shield are removed at deployment, our method degrades more gracefully than the baseline, suggesting that its perceptual representations retain task-relevant knowledge. 

---
# Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views 

**Authors**: Yin-Kuan Liang, Yan Gao, Yang Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.11455)  

**Abstract**: AI models increasingly operate as distributed components with different architectures and internal representations. Vertical Federated Graph Learning (VFGL) provides a concrete setting: parties hold private graph views over aligned entities, while existing methods commonly collaborate through intermediate representations. This can be restrictive when independently trained predictors lack compatible latent interfaces. We instead enable collaboration through task-compatible output distributions while keeping internal representations local. Prediction space determines what can be shared, whereas topology determines which predictors participate and where their predictions can flow. We formulate this problem as sparse peer-to-peer topology learning and propose Topology-Adaptive Decentralized Vertical Federated Graph Learning (TA-DVFG). Using held-out validation predictions, an active party evaluates feasible graph extensions by post-consensus deployment performance. At inference, parties exchange class distributions only over selected links and perform reliability-aware consensus. On ACM Hard, TA-DVFG reaches 85.54% mean accuracy using 5.2 selected links, compared with 75.52% for the 105-link Full Mesh. Results across controlled HGB settings and heterogeneous MovieLens predictors further demonstrate a favorable communication--performance trade-off. Direct subset selection remains a lower-cost alternative for active-only aggregation. Peer exchange improves local predictions relative to disabling messages, although direct broadcast and recipient-specific mixtures can yield higher local or joint utility. These results characterize sparse prediction topology as a deployment mechanism for heterogeneous vertical graph-view predictors. 

---
# Rethinking Tabular Foundation Models for Decision Making with Enterprise Data: Ontology Renormalization for Transferable Representations 

**Authors**: Joongyeub Yeo, Christopher T. Symons  

**Link**: [PDF](https://arxiv.org/pdf/2612.11450)  

**Abstract**: The next frontier for enterprise AI will include the development of flexible, pervasive systems that can take enterprise-level objectives and automate decision-making in a manner that optimizes for them. Building such systems at scale requires foundation models specifically designed for enterprise data, yet private enterprise tables are generally not accessible as training data for general-purpose foundation models. Moreover, enterprise tables are fragmented across clients, campaigns, and operational units, with heterogeneous and often non-overlapping schemas. We address this challenge through ontology renormalization; rather than forcing heterogeneous schemas into a shared feature vocabulary, we map each row into a fixed set of G persistent, objective-aligned groups. We pretrain a tabular backbone with self-supervised grouped tabular JEPA (GT-JEPA). We study this framework in healthcare engagement, where new programs frequently face severe cold-start and sparse feedback. On proprietary program tables, leave-one-program-out evaluation with a frozen backbone and label-only holdout shows that GT-JEPA improves engagement-propensity ranking relative to the same grouped encoder without SSL. This suggests that the learned representation can transfer across programs, even when their data schemas differ and they come from several clients, and that downstream decision-making can be effectively supported from the shared backbone. 

---
# PhysConSR: Learning Fast Differentiable Physically-Informed Continuous Medical Super-Resolution via 2D Gaussians 

**Authors**: Zhifeng Wang, Long Peng, Xingyue Zhao, Chenyang Zhu, Kai Xu, Renjiao Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11417)  

**Abstract**: Magnetic resonance imaging (MRI) is crucial for clinical diagnosis. However, scan time and hardware constraints often result in low-resolution or anisotropic acquisitions, limiting the detection of fine anatomical structures and subtle lesions. Existing super-resolution methods are designed for fixed magnification factors, thereby limiting their ability to support arbitrary-scale image reconstruction. Implicit neural representations partially relax this constraint but often require high inference costs and lack explicit physical priors. We propose PhysConSR, a physics-inspired medical image super-resolution framework that directly generates high-resolution MRI images at arbitrary scales without retraining 2D Gaussian representations. A physics-guided Gaussian covariance bank models anisotropic MRI priors informed by k-space statistics. Adaptive continuous Gaussian refinement with covariance weighting and signal-driven spatial adjustment enables flexible and accurate arbitrary-scale reconstruction. Extensive experiments across diverse anatomical MRI datasets demonstrate high-quality and efficient arbitrary-scale MRI super-resolution, outperforming state-of-the-art methods. 

---
# VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments 

**Authors**: Tiancheng Zhao, Peng Liu, Yibo Ma, Chunxin Fang, Kyusong Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.11416)  

**Abstract**: Multimodal agents operating in digital and physical environments must repeatedly choose among alternatives grounded in the current observation, from interface elements on a screen to feasible robot trajectories. We introduce VLX-Decide, a System 1 decision model that maps an instruction and multimodal context to a probability distribution over supplied candidates in a single forward pass. VLX-Decide introduces a Mixture of Readouts (MoR) that combines answer-code prediction with a learned gate for matching the query to each candidate's representation. We train 2B and 27B models using recursive self-improvement (RSI), with recurring evaluation errors guiding successive training runs. In a controlled three-seed text study, MoR improves in-domain accuracy by 1.0 percentage point overall and by 4.1 points on questions with ten or more candidates. Over successive RSI rounds, the 2B model improves from 35.3 to 64.5 on the public Decision Index text track. We also introduce the Multimodal Agent Decision Index (MADI), a held-out benchmark of 4,400 image and video decisions spanning six grounded capabilities. VLX-Decide-27B leads all 29 baselines across all six capabilities, achieving a MADI score of 85.9. VLX-Decide-2B scores 80.4, exceeding the strongest baseline, a 27B model, by 9.2 points. 

---
# Automated Evaluation Framework for Training Remote Sensing Foundation Models 

**Authors**: Shivangi Sarkar, Heidys Cabrera, Charith Wickrema, Eliza Mace, Nicole Lape, Sravya Kotamraju, Eric Hughes, Guido Zarrella  

**Link**: [PDF](https://arxiv.org/pdf/2612.11413)  

**Abstract**: Large-scale remote sensing (RS) foundation model training can consume substantial computational resources before model failures or limits on downstream utility become apparent. We present an in-training evaluation framework that provides periodic checkpoint-level visibility into model behavior throughout training. The framework evaluates intermediate checkpoints, monitors optimization and validation trends across independently seeded runs, and assists with the identification of unstable training behavior. The evaluation pipeline measures representation quality on remote sensing downstream tasks before completion of a full training run. The pipeline features object detection, semantic segmentation, image classification, and reconstruction, including datasets from GEO-Bench, as well as DIOR-R and fMoW. We apply the framework to Vision Transformer models ranging from ViT-B through ViT-G, and to training configurations informed by compute-scaling principles. By coupling training diagnostics with recurring downstream evaluation, the framework helps distinguish promising training configurations from runs that warrant early investigation. This capability supports more informed and efficient comparison of model architectures, token budgets, and dataset choices under data and compute constraints. The proposed approach provides a reusable evaluation capability for improving the reliability, observability, and resource efficiency of remote sensing foundation model development. 

---
# TRACE-Mel: a training-free multi-evidence AI framework for explainable and auditable melanoma assessment 

**Authors**: Ping-Cheng Ku, Wei-Lun Huang, Giuseppe Argenziano, Davood Tashayyod, Mehran Armand  

**Link**: [PDF](https://arxiv.org/pdf/2612.11371)  

**Abstract**: Existing melanoma classification systems often output a malignancy score without transparent supporting evidence for clinical review. In this work, we propose TRACE-Mel (Training-free Reconciliation Across Complementary Evidence for Melanoma), a framework combining dermoscopic descriptions, quantitative lesion measurements, retrieved similar cases, and pretrained classifier predictions. A local language model combines these sources into a diagnostic assessment and grounded explanation. We retrospectively evaluated binary melanoma versus non-melanoma classification across the Interactive Atlas of Dermoscopy, PH2, and a curated DERM12345 cohort. Without updating model weights or tuning prompts on the target cohorts, TRACE-Mel achieved AUROCs of 0.923, 0.962, and 0.980, respectively. Furthermore, the fully local pipeline ensures that patient images and derived clinical evidence never leave institutional infrastructure. These findings support further evaluation of TRACE-Mel as a privacy-preserving, clinician-facing aid for melanoma assessment. 

---
# Careful with your Decisions: Attacking LLMs with Shared-backbone Decision Models 

**Authors**: Yusuf Hussein, Kobe Sauwens, Tim Van hamme, Lieven Desmet  

**Link**: [PDF](https://arxiv.org/pdf/2612.11370)  

**Abstract**: Model providers expose large language models (LLMs) as black boxes, through APIs that return little more than the model's output. This makes attacks such as jailbreaking, prompt injection, and model distillation more difficult and expensive. We show that decision models (DMs) that share a backbone with a provider's LLM are effective surrogates for these attacks. A DM responds to natural language questions by deciding between a user-defined set of options and providing a confidence score alongside its decision at a lower cost per query than LLMs.
We present a newly emerging attack vector in which a black-box attacker is able to use a DM that shares a backbone with a target LLM as a surrogate model for attacking the target. Our results show that by integrating a decision model into existing attack methods, an attacker is able to significantly reduce the number of queries to the target LLM and the overall cost of finding successful attacks across jailbreaking, prompt injection, and model distillation. We further show that exposing shared-backbone DMs leaks a signal similar to that of an LLM's token probabilities. We demonstrate the risks associated with deploying shared-backbone decision models using the OpenAI and Gemini Decisions APIs and show it is feasible to conduct jailbreaking, prompt injection, and model distillation attacks on proprietary production LLMs. 

---
# SWE-Fuzz: Coding Agents Are Autonomous Software Fuzzers 

**Authors**: Doha Nam, Yihan Yang, Chenyuan Yang, Lingming Zhang, Yiling Lou  

**Link**: [PDF](https://arxiv.org/pdf/2612.11350)  

**Abstract**: Software has become a cornerstone of modern society, making it critical to identify software bugs before they reach production systems. Fuzzing is one of the most widely adopted and powerful approaches for bug detection. While Large Language Models (LLMs) and agents have shown promising results in fuzzing, most LLM-based and agentic fuzzers still either require customized fuzzing workflows or rely on traditional AFL-style fuzzing engines as an integral component. In this paper, we ask: how do modern coding agents perform on fully autonomous software fuzzing? To this end, we build SWE-Fuzz, a simple fuzzing pipeline that leverages off-the-shelf coding agents (such as Codex CLI or Claude Code) for coverage-guided fuzzing. More specifically, given any module or program under test, SWE-Fuzz uses coding agents to autonomously explore additional code regions in successive rounds, guided by per-round coverage feedback. Once the coverage gains level off, SWE-Fuzz lets coding agents aim directly at the remaining hard-to-cover code regions in targeted sessions. We have evaluated SWE-Fuzz on key modules from 12 real-world software systems, including LLVM, GCC, PHP, SQLite, OpenSSL, and FFmpeg. The experimental results show that, surprisingly, the simple SWE-Fuzz substantially outperforms developer tests and all studied fuzzing techniques, including state-of-the-art traditional, LLM-based, and agentic ones. On whole programs with up to millions of lines of code (including GCC), SWE-Fuzz also covers 38.5% more branches than the strongest baseline, developer tests accumulated over years. Beyond coverage, our fuzzing campaign has so far found 339 previously unknown bugs, with 126 reported, 120 confirmed by the maintainers, and 96 already fixed. Our study highlights the overlooked potential of fully autonomous fuzzing with coding agents, and we hope SWE-Fuzz will inspire future work in this direction. 

---
# MusicJudge: A Benchmark for Music Aesthetic Evaluation of Human-Created and AI-Generated Vocal and Instrumental Music 

**Authors**: Xinda Wu, Haoyu Wang, Fangqing Teng, Zhiyu Cui, Chenyang Yang, Yiyuan Peng, Lifang Wang, Guobin Ma, Guochen Yu, Yuan Zhou, Jinjie Gu, Huan Wang, Pengcheng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11348)  

**Abstract**: Automatic music aesthetic evaluation aims to algorithmically estimate human aesthetic judgments of music. However, existing benchmarks remain heavily skewed toward AI-generated and vocal music, which constrains model generalization to human-created and instrumental music. To address this, we introduce MusicJudge, a balanced benchmark spanning humancreated and AI-generated music across both vocal and instrumental categories. MusicJudge contains 10,532 annotated tracks (5,335 human-created and 5,197 AI-generated), comprising 7,844 vocal and 2,688 instrumental recordings balanced across diverse genres. We further propose a six-dimensional evaluation framework covering five fine-grained aspects: lyrics, melody, arrangement, singing, and mixing, plus an overall quality score. Unlike prior acoustic-centric approaches, our framework explicitly incorporates lyric quality evaluation for vocal music. Given the diversity of musical content and the subjectivity of aesthetic judgments, we establish a three-stage protocol to obtain reliable human annotations across these aesthetic dimensions. The protocol comprises independent scoring with textual rationales, score-blind revision using peer rationales, and expert adjudication. Extensive experiments demonstrate that our annotation protocol yields high correlation with expert ratings. 

---
# Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation 

**Authors**: Mohan Jing, Yue Yang, Kaili Zhang, Bo Tang, Tao Liu, Weiqing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.11322)  

**Abstract**: On-policy distillation (OPD) offers a compute-efficient method for transferring capabilities from reinforcement learning (RL) teachers. However, it remains unclear whether a student can represent its teacher's output distributions. From a statistical manifold perspective, a teacher is unreachable when its output distributions lie off the student's manifold, which is the set of distributions the student architecture can represent. The same-architecture RL teacher is reachable by construction, and larger same-family teachers are harder to fit. Distilled from its own RL model, Qwen3-1.7B reaches a final top-16 overlap ratio of 0.9816 and a KL divergence of 0.0016. With Qwen3-4B-RL and Qwen3-8B-RL as teachers, its overlap ratio plateaus near 0.75, with final KL of 0.2907 and 0.1665, respectively. Normalized geometric mixtures of pre-RL and RL output distributions remain close to the student's manifold. Across five mixture weights from 0.8 to 1.2, Qwen3-1.7B/4B/8B fit their respective geometric mixture targets with final overlap ratios above 0.94 and KL below 0.01. In multi-teacher OPD, domain-routed distillation yields a closer fit to each domain's RL teacher than unrouted distillation from mixtures of the teachers' output distributions, achieving a mean final overlap ratio of 0.9759 and a mean KL of 0.0036 across math and code. The code is available on this https URL. 

---
# Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division 

**Authors**: Qiushi Huang, Yu Zhang, Yang Chen, Shuhao Chen, Haonan Hu, Yunhao Gou, Bo Wu, Tom Ko, Yuhua Qian, Lilian Tang, Qiang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11315)  

**Abstract**: Large language models (LLMs) have demonstrated strong performance across diverse tasks. A typical training process of LLMs includes pre-training and post-training, where full fine-tuning parameters in pre-trained LLMs during post-training incurs substantial computational costs. To reduce the costs, parameter-efficient fine-tuning methods such as low-rank adaptation represents parameter updates with low-rank matrices. However, whether this representation captures the structure of parameter updates observed in post-trained LLMs remains underexplored. By examining 138,884 modules across 42 pairs of pre-trained and post-trained LLMs, here we show that the parameter updates are of high rank and that Hadamard division between parameter update and elementwise power of pre-trained parameters possesses power-law decayed spectra with decay exponents larger than 3, implying that it has low numerical rank. Built on this finding, we introduce HaFT, which formulates parameter updates as Hadamard product between the power of pre-trained parameters and learnable low-rank matrices. On several benchmarks, HaFT matches or exceeds the performance of full fine-tuning while reducing peak GPU memory usage by 67.13%-79.95%. Under memory-constrained settings, HaFT achieves training throughput up to 46.14x higher than full fine-tuning. This work helps build a more sustainable and energy-efficient post-training process for LLMs by optimizing the performance-cost trade-off. 

---
# Motion Prior Conditioning for Visual Trajectory Forecasting 

**Authors**: Jingxi Zhang, Lei Wang, Yongsheng Gao, Jun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.11311)  

**Abstract**: Sparse trajectory forecasting provides an efficient way to predict future visual dynamics without generating every future pixel. However, existing approaches primarily reason from appearance features and observed point motion, requiring the forecasting model to implicitly determine which local motion evidence is relevant to each point's future. This can place a substantial learning burden on the model, particularly when training data are limited. We introduce Motion Prior Conditioning (MPC), a motion-aware framework for data-efficient trajectory forecasting. Our key insight is that before predicting where a point will move next, the model should explicitly consider how motion-relevant its current spatial context is. To this end, MPC learns a spatially varying motion prior from visual context and observed motion. At each point location, the prior is queried to obtain a point-specific motion relevance signal, which adaptively conditions the point's visual and motion representations before autoregressive future-motion prediction. Unlike approaches that treat motion solely as an input or prediction target, MPC uses motion relevance as a conditioning prior, allowing the forecasting model to selectively adapt how local evidence is represented while preserving the original trajectory prediction objective and output space. We train MPC on only 0.04M video clips and evaluate it on OWM, PhysicsIQ, and Physion, spanning diverse open-set dynamics and structured physical interactions. Under identical training data and forecasting backbones, MPC improves the matched baseline, reducing trajectory error from 0.042 to 0.037 on OWM, 0.104 to 0.102 on PhysicsIQ, and 0.053 to 0.045 on Physion. These results demonstrate that explicitly modeling motion relevance as a conditioning prior provides an effective inductive bias for data-efficient future trajectory forecasting. 

---
# Exposed does not mean hosed: understanding AI potential at work 

**Authors**: Morgan R. Frank, Daniel Rock, Matthew Beane, Benjamin Labaschin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11288)  

**Abstract**: AI exposure measures are widely cited in media and policy discussions as evidence that AI will eliminate jobs, but this reading goes well beyond what they show. Exposure indicates where work could change, not whether, when or how change will occur. In this Perspective, we diagnose four failure modes in how exposure is measured and communicated: ambiguity about what is being measured, unquantified uncertainty, restrictive representations of work and the omission of adoption context. We describe what better measurement looks like, including activity-based representations of work, continuous semantic measures of how closely tasks overlap with AI capabilities, and uncertainty intervals. We then set out a research agenda linking exposure to adoption, task change, job restructuring and job loss, and offer guidance for policy makers and the public on reading exposure evidence. Exposure measures are valuable inputs to downstream analysis, but they are not stand-alone forecasts of wages, employment or training needs. 

---
# Silent Unpairing: How Mid-Training Probes Break Same-Seed Comparisons and Can Enable Selection Bias 

**Authors**: Mingyu Du, Lu Han, Zhaoqi He, Jingyao Zhang, Junming Huang, Yun Li, Zerun Niu, Nguyen H. Tran, Ken-Tye Yong  

**Link**: [PDF](https://arxiv.org/pdf/2612.11286)  

**Abstract**: Same-seed comparisons aim to control run-to-run variation in deep learning. An arm-specific mid-training probe can instead advance a random stream or data cursor later consumed by training, silently breaking the intended pairing. For state-pure probes in an otherwise identical deterministic training program, we give a sufficient condition for bitwise trajectory identity, characterize its first update-level violation, and show why a fixed stream offset need not persist. Desynchronization alone need not bias the marginal mean method effect, but selecting on the affected reported quantity produces nonnegative expected reporting optimism even with dependent, non-Gaussian, unequal-mean placements. We separate this optimism from systematic placement effects and give exact offset and scale decompositions. In an audit of 28 deliberately selected codebases, 22 were exposed, four guarded, and two configuration-dependent. Our strongest Meta-Weight-Net witness localizes the first divergent training consumer and restores model and meta-network state identity with a probe-free baseline on all five seeds. Selecting on the reported metric yielded a 4.01-point uplift over the placement average in one campaign; both primary validation-to-test intervals include zero, so an independent-test gain remains unresolved. A separate nanoGPT campaign checks mean calibration on 16 held-out seeds in one additional setting. Progress checks, restarts, and automated search can create these conditions in agent-run experiments. We recommend isolating probe state, enforcing deterministic execution, and checking materially distinct execution paths with explicit metric, weight, and full-state verification scopes. 

---
# AI Inner Experience: Mind All Out? 

**Authors**: Marco Bernini  

**Link**: [PDF](https://arxiv.org/pdf/2612.11272)  

**Abstract**: Artificial intelligence presents a paradox for anyone interested in inner experience: its processes are all out. This article probes the conceptual benefits of questioning, nonetheless, AI accessibility in terms of "gradients of exteriority". It combines cognitive science and narrative theory -- disciplines long concerned with other minds -- to place AI beside human and fictional minds between opacity and transparency, through what I call AI "translucency": the partial, designed or forced leakage of inner into outer. Both a system affordance and an effect a beholder must achieve, translucency makes accessibility a matter of mediacy and convention -- what I call "interface poetics". Behaviourally, I focus on one "interface process", private speech, whereby inner experience seems to leak outward. In critical allegiance to distributed views of the mind, I ask how AI looks like the radical dream of 4E cognition, yet proves that all out is not a mind: its interior is lent by users in an outer-to-outer coupling (i.e., "lent interiority") that puts pressure on cognitive extension and structural coupling. I close on the enactive "precariousness" of human-AI coupling, and what it might teach us about the reality of inner experience. 

---
# Unguided Automatic Jailbreaking 

**Authors**: Amos Groß, Daniele Lunghi, Jordan Samhi, Jacques Klein, Tegawendé F. Bissyandé  

**Link**: [PDF](https://arxiv.org/pdf/2612.11264)  

**Abstract**: Malicious users can manipulate LLMs into producing harmful outputs through crafted prompts, known as jailbreaks. To search the vast prompt space, automated red-teaming prescribes strategies that tell the attacker how to build jailbreaks and fixes an interaction structure that governs how its messages are spread across sessions with the target. Both constraints limit how far the attacker can adapt to the target's responses, a cost prior work has largely treated as negligible. We challenge this with TabulaRasa, an attacker that receives neither a strategy nor a prescribed interaction structure and builds jailbreaks however it sees fit, using only black-box access and a small uncensored open-weight model on a single consumer-grade machine. Across every attacker-victim pair we test, it matches or beats state-of-the-art baselines, and adding strategies does not help. It jailbreaks well-defended frontier models, reaching a 42% success rate on Claude Sonnet 5.5, 62% on Gemini 4 Argon, and 53% on Claude Opus 5.5 with a stronger open-weight attacker. The transcripts reveal two mechanisms. First, an attacker given a strategy hyperfixates on it and stops adapting to the target's feedback. Second, a refusal or classifier block poisons the rest of a session, so a fixed interaction structure wastes attempts in contexts that can no longer succeed, while an unconstrained attacker abandons the poisoned session and continues elsewhere. Prescribing strategies and interaction structures therefore offers no measurable benefit and can hinder adaptation. Effective jailbreaking of frontier models no longer takes elaborate machinery, which widens the set of attackers providers must defend against. 

---
# OSG: Training-Free Objectness, Semantics, and Geometry Fusion for Zero-Shot Referring Expression Comprehension 

**Authors**: Lin Zhu, Junbo Wang, Yuke Li, Yining Zhu, Binyi Bai, Hongsong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11259)  

**Abstract**: Referring expression comprehension aims to localize target objects in images based on natural language descriptions. In the zero-shot setting where no task-specific training is allowed, existing approaches often suffer from critical limitations: open-vocabulary detectors tend to generate visually salient but semantically irrelevant proposals, while vision-language models align well with semantics yet fail to resolve spatial ambiguities. To address the issues, we propose a training-free objectness, semantics, and geometry fusion strategy, namely OSG, for zero-shot REC that leverages pretrained vision-language models without any task-specific fine-tuning. Our method first employs an open-vocabulary detector to generate candidate regions, then evaluates the relevance of each region to the query expression using three complementary measure metrics: (1) detection confidence indicating objectness, (2) image-text matching scores from vision-language models, and (3) spatial plausibility from a lightweight geometry-aware reasoning model. In addition, we also propose a plug-and-play score fusion strategy that estimates the reliability of the scoring model through two statistics: discrimination deviation, indicating the confidence of the model in distinguishing candidate scores, and model independence, indicating its informational complementarity. Extensive experiments on RefCOCO/+/g datasets show that our method outperforms prior state-of-the-art methods by a large margin. 

---
# Cross-Token Linear Adapter Modules for Efficient Text-to-Image Finetuning of Diffusion Transformers 

**Authors**: Aryan Das, Rini Smita Thakur, Vinod K. Kurmi, Vinay Kumar Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.11251)  

**Abstract**: Text-to-Image generation has evolved from GAN-based approaches to diffusion models, with Diffusion Transformers (DiTs) emerging as efficient alternatives to U-Net architectures. Despite their promise, parameter and computation efficient adaptation methods for DiTs remain underexplored, with LoRA-based adapters trailing full finetuning in our experiments. We address these limitations by introducing Cross-Token Linear Adapter Modules (CLAM), a plug-and-play framework compatible with any DiT backbone that enables efficient finetuning while preserving image quality. Building on principles from Linear Attention, CLAM adds a cross-token memory updated with the Gated Delta Rule, where each write corrects the memory by its own prediction error. We further propose Progressive Correction Guidance (PCG), which applies the same error correction across depth by reading the noise estimate of each late block through the model's fixed output head, adding no parameters. With it, CLAM at 12 sampling steps outperforms full finetuning at 20 steps in FID on all five datasets, a 40% reduction in denoising steps. Across five datasets, with three training runs each, CLAM achieves the best FID and CLIP Score against nine parameter-efficient baselines and full finetuning while training only 0.77% of the backbone's parameters, validating its efficacy for efficient DiT adaptation. 

---
# Can AI Migrate Us to the Post-Quantum Era? A Survey of Trustworthy Cryptographic Asset Discovery, Migration, and Security Assurance 

**Authors**: Vishnu Narayanan Anilkumar, Abhijith Babu, Nandana Thilak  

**Link**: [PDF](https://arxiv.org/pdf/2612.11211)  

**Abstract**: Moving an application to post-quantum cryptography requires changes to its code, key formats, protocols, and deployment. Large language models can help with this work, but a successful patch leaves important questions unanswered: were all relevant assets found, were their replacements used correctly, and will the changed system still satisfy its security requirements? We survey AI-assisted cryptographic asset discovery, migration, and verification through these questions. The scoping review covers 107 sources, bringing together direct AI/PQC studies, cryptographic analysis and repair tools, formal verification, and implemented migrations. We classify methods by their AI techniques, cryptographic targets, replacement strategies, and effects on dependencies. We then distinguish four claims that migration evaluations often conflate: functionality, completeness, standards conformance, and security. The resulting coverage model explains how missed assets limit the meaning of reported transformation success. Comparisons of fragment, repository, and component results show that current methods can assist with well-specified changes, while protocol coordination and complete asset coverage remain poorly established in the reviewed studies. AI-assisted verification of an existing messaging implementation offers a complementary source of assurance, subject to its stated assumptions. We use these findings to develop reporting requirements and research questions for security-preserving transformation, completeness checking, and continued crypto-agility. 

---
# Physics-guided mechanistic weight editing: Resolving dynamical mismatches in AI weather models with LLMs 

**Authors**: Xiang Zheng, Ning Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11187)  

**Abstract**: Pretrained AI weather models rival numerical weather prediction on medium-range forecasts, yet long autoregressive rollouts can drift seasonally, weaken ageostrophic circulations, damp small-scale kinetic energy, or blow up. Retraining with physical losses is costly, and gradient fine-tuning with practical short-horizon backpropagation struggles to suppress slow drift. We introduce Physics-Guided Mechanistic Weight Editing, realized by Weight-Space Programming (), a backpropagation-free framework in which LLM agents localize and repair dynamical mismatches inside frozen models. Using linear probes and controlled forward perturbations on interior activations, builds compact edits that are screened against ERA5 interannual variability, WeatherBench 2 short-range skill, and constant-twin shortcut checks. On held-out 2020 data, reduces the annual climate errors of SFNO and Pangu-Weather by up to 76% and their storm-track variance error by up to 85%, and extends the stable rollout of FourCastNet from 7.9 to 101.6 days, while lowering the mean day-5 RMSE of all three models. Ablations show that the agents' structure keeps gradient-trained modules stable and skilful, whereas generic adapters either diverge or trade short-range skill for stability, and that a closed-form write-back fitted to the short-range target alone is less consistent over the year. Code is available at this http URL. 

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
# Universal crystal structure determination from powder diffraction via deep learning and a closed-loop agentic framework 

**Authors**: Wendi Cai, Fanyang Mo  

**Link**: [PDF](https://arxiv.org/pdf/2612.11138)  

**Abstract**: Determining three-dimensional crystal structures from powder X-ray diffraction (PXRD) is a longstanding inverse problem in chemistry and materials science, because one-dimensional projection erases reflection phases and overlaps diffraction peaks. Existing machine-learning solvers remain chemically fragmented--largely limited to inorganic lattices or rigid frameworks--and rely on open-loop prediction that leaves forward diffraction physics untapped. Here we introduce PRISM, a universal powder-inversion framework spanning flexible organic molecules, inorganic solids and extended periodic networks across all seven crystal systems and 230 space groups. PRISM integrates two deep-learning models--a multimodal crystallographic symmetry predictor and a symmetry-manifold flow-matching crystal generator guided by real-time forward diffraction--within a closed-loop agent that interprets diffraction residuals to revise symmetry hypotheses, resample conformations and refine structures. On a 1,000-crystal benchmark, blind PRISM resolves 53.7% of targets within 2 Å packing RMSD in 53 s, rescues misranked symmetries beyond open-loop generation, responds causally to diffraction cues across pattern distortions and polymorphs, and reaches 69.3% without retraining when external symmetry is supplied. On 206 unseen experimental patterns from the Crystallography Open Database, blind PRISM solves 44.7% of structures--3.8-fold higher than GALLOP-Pawley and 7.1-fold higher than FOX parallel tempering--reaches up to 50.5% with known space groups and identifies reliable solutions with 100.0% precision at 10% coverage (95.1% at 20%). By replacing black-box prediction with verifiable, symmetry-aware physical reasoning, PRISM provides a rapid, self-auditing platform for pharmaceutical solid-form screening, functional-material discovery and expert-guided crystallography. 

---
# Later-Use Memory: Attention While Watching Decides What a Streaming Video Model Keeps 

**Authors**: Rena Gao, Yue Dai, Ming-Bin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.11121)  

**Abstract**: People remember what they see without knowing what they will later be asked. A model watching a video stream with limited memory faces the same problem, since it must decide what to keep before any question arrives. We ask whether a pretrained model already signals what is worth keeping through the attention it pays while watching. We introduce Later-Use Memory, a training-free rule that scores each visual token by the attention it receives in the first few seconds after it appears, fixes that score, and keeps the highest-scoring tokens. On LVBench, a benchmark of hour-long videos, it improves accuracy on Qwen3.5-2B and 9B by at least five percentage points over keeping a random selection of tokens and over our implementation of DeltaS at the same memory size. Two choices make the score work. Each token is scored only over those first few seconds, not by attention from all later frames, because attention between frames fades quickly and an accumulating score drifts towards recent tokens. The kept tokens are also stored only in the first half of the standard attention layers, which the model mainly reads when answering. The method helps most on questions about brief visual moments. Compared with keeping every token on 9B, it falls short mainly on evidence from half an hour to an hour back. These results suggest that, at least for this model family on hour-long video, a model's own attention gives a usable signal for deciding what to keep before any question arrives. Our code is available at this https URL 

---
# ClickWise: From Target Presence to Actionability in GUI Grounding 

**Authors**: Yoonsik Park, Doohyuk Jang, Hyun Ryu, Eunho Yang, Joonhyung Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.11116)  

**Abstract**: GUI agents complete tasks by grounding each instruction to a click. Each click sets up the screen for the next step, so one wrong click can derail the whole task. An agent must therefore know not only where to click but also when not to click. However, existing grounding benchmarks focus on target localization and test refusal only when the target is missing, not when it is visible but blocked by a dialog or disabled. We introduce ClickWise, a benchmark of 3,473 instruction-screenshot pairs from 97 real applications, to evaluate grounding on actionability: a model should click a target if it is visible, reachable, and enabled in the current UI state, and refuse otherwise. Beyond refusal, ClickWise tests whether the model can recover actionability, for example by closing the dialog. Among 15 models, the GUI-specialized ones refuse up to 42% of Missing instructions but at most 2% of Blocked or Disabled ones. Yet the same models reject many of their own clicks on these targets when asked to judge them. Training-free Ground-then-Judge exploits this grounding-judgment gap, raising the average of click accuracy and mean refusal rate from 55.9 to 75.4 across all 15 models. These findings highlight the need to evaluate actionability in GUI grounding and show that models' own judgments can improve decisions to click or refuse. The benchmark and code will be publicly released. 

---
# Code Currents: Visualizing Drift in How a Codebase Is Produced 

**Authors**: Camilo Chacón Sartori  

**Link**: [PDF](https://arxiv.org/pdf/2612.11109)  

**Abstract**: Code-generating agents now build whole repositories faster than their changes can be read one by one, and the author on a commit no longer says what produced the code. Code Currents draws that process as a disc. Each file is an orbit and each commit a bead. Fixed scales let the disc show drift as a sustained departure from a reference. We measure overlap and separation of marks in the rendered discs. Two vision-language models correctly classified all 24 Rust repositories on a sheet as human-written or agent-built in 18 of 21 sessions with discs, including at 120 by 90 pixels per repository, and in 3 of 33 with flat charts of the same measurements. Disc sheets required less than one-twentieth as many input tokens as the same measurements presented as text. Fifteen of sixteen agent-built repositories had a higher median number of lines changed per commit than any of the 34 human-written repositories. In one planned case, a computed alarm triggered a fork at commit 32. Applying the alarm rule to three models' retrospective responses to the discs reproduced the trigger point. At commit 172, the share of code files exceeding the complexity threshold was 2.1% in the redirected branch and 80.6% in the other branch. 

---
# RUAcc-3D: Toward Practical Robot-Use Agents via Chip and Harness Co-Design 

**Authors**: Dongzhan Zhou, Xinchi Zhou, Ming Yang, Gang Wu, Wanli Ouyang, Weinan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11103)  

**Abstract**: Robot-use agents (RUAs) built on large language models solve diverse manipulation tasks without task-specific training, but remain too slow for practical deployment: a single episode often takes tens of minutes, with roughly 80% of total time spent in single-stream token decoding. Optimizing the agent harness alone cannot deliver deployable speed without dedicated low-latency serving. We therefore co-design both the accelerator and the agent harness around this memory-bandwidth bottleneck. On the chip side, we design RUAcc-3D, a realizable 3D-stacked accelerator placing DRAM directly above 128 cores (64 TB/s), paired with co-designed kernels that sustain over 96% of 3D DRAM bandwidth in decode and up to 67.8% whole-chip Tensor MFU in prefill; in architectural simulation, it decodes one stream at about 3,300 tokens per second across contexts up to 640K tokens and retains 85% of its decode speed at one third of its compute-clock frequency. Because decode still dominates on RUAcc-3D, we pair it with a general, stateless tool layer that computes geometry from public observations, refuses unsafe or unreachable actions before execution, and stabilizes low-level motion inside the executor. Evaluated on open-weight DeepSeek-V4.1-Flash, the tool layer raises RoboDojo leaderboard success rate from 11.1% to 29.4% while cutting decode tokens per success by 65%. Combined with RUAcc-3D, inference time per successful task drops on RoboDojo from about 160 minutes on the official API to about 8 minutes on RUAcc-3D and under 3 minutes with the tool layer (56.4x total speedup), and on LIBERO-Pro from about 11 minutes to under half a minute (22.2x total speedup). 

---
# Dynamic Feedback-Guided Anomaly Detection under Adaptive Threats 

**Authors**: Ahamed Foisal, Mohamad Altrabulsi, Asif Tauhid, Sidahmed Benabderrahmane, Petko Valtchev, Talal Rahwan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11099)  

**Abstract**: Rare attacks hide among large volumes of benign activity, and analysts can inspect only a short queue of alerts. Adaptive attacker--defender loops are a natural way to stress-test anomaly rankers in this setting, but a rising detection curve may reflect a stronger defender, a weaker generator, or feedback that was never inspected. We formulate an oracle-mediated Red Queen loop: an oracle mixes generated anomalies into benign batches and reveals labels only for the defender's top-$k$ records. The generator never sees labels; it receives a compressed summary of missed positives and a surrogate of the defender's post-feedback scores, which reflect confirmed labels only indirectly. The defender learns ensemble weights over fixed detectors and reranks by similarity to confirmed threats. Across eleven provenance, network and tabular datasets, three generators and five seeds, we run 2{,}805 matched runs in three studies: frozen-component controls, single-detector and ablation conditions, and a held-out evaluation on real anomalies the loop never sees. Generator adaptation evades fixed defenders, lowering inspection recall in 19 of 33 settings. Ensemble-weight learning never reduces recall: it improves it in 11 settings on identical payloads and in 21 against adaptive generators. Similarity reranking helps modestly, and the ensemble is outperformed by its own autoencoder in 20 settings. On held-out real anomalies the full loop improves ranking on three datasets (AUC 0.65 to 0.86 on aPascal, 0.73 to 0.87 on CICIoMT2024), has no clear effect on six, is mixed on CelebA-bald, and hurts on Covertype, whose real attacks duplicate benign records. Transfer from simulated to real attacks is therefore dataset-dependent. 

---
# ExactLLM: Exhaustively Evaluated Language-Model Games for Benchmarking Shapley Value and Interaction Estimators 

**Authors**: Oguzhan Katar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11095)  

**Abstract**: Shapley values and Shapley interactions of large language model (LLM) inputs are computed by estimators that query the model on a few hundred coalitions, yet they are evaluated on games whose exact values are cheap: synthetic sums of unanimity games (SOUM) and a small DistilBERT classifier. We release ExactLLM, the complete value tables of 1,960 games from nine open instruction-tuned LLMs with 1 to 8 billion parameters on four classification tasks, with 12- or 16-word players, and their exact Shapley values, Shapley interaction indices (SII) and Faithful Shapley interaction indices (FSII). With 12 players, LLM games are far less additive than DistilBERT games with a log-odds or 2p-1 value: 11 to 23% of their variance lies in interactions of order four and above, against 3 to 4%, and they need 5 to 15 times as many Fourier coefficients to carry 90% of the variance; the jump-valued game of shapiq 1.4 lies in their range. Scoring 34 configurations of 19 estimators from shapiq 1.9 in 1,416,780 runs, we find that regression-adjusted Monte Carlo (RegressionMSR) is the most accurate Shapley value estimator at every budget for every model. For interactions, the tree-proxy estimator ProxySHAP leads up to 1,024 queries with 12 players, and SVARM-IQ or paired regression beyond. On log-odds DistilBERT, the Shapley value regression estimators and ProxySHAP appear four to six times more accurate than on LLM games, and two to three times on the same sentences. Rankings transfer better than error levels: on the same task the DistilBERT games order the estimators nearly as well as another LLM, but at small budgets log-odds DistilBERT does not favor RegressionMSR over estimators with up to twice its error on LLMs, and where the best interaction estimator changes, a choice made on it or on another LLM can have four times the lowest error. The value tables load as shapiq games and need no graphics card. 

---
# Categorical Semantics of Ingressing Patterns 

**Authors**: Bogdan Banu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11091)  

**Abstract**: In "Ingressing Minds" (Levin, Philosophies 11(5):161, 2026), Michael Levin proposes that organisms, synthetic biobots, and computational systems act as pointers through which substrate-independent patterns ingress into physical history -- yielding unselected "free lunches" while dissolving organism-machine boundaries. Yet this framework lacks a formal calculus specifying what pattern space is, how unprogrammed bodies tap into it, and when free lunches hold versus fail. We formalize Levin's structural core via Lawvere's functorial semantics, polynomial coalgebras $\mathbf{Coalg}(\mathbf{Poly})$, typed wiring operads, and bi-temporal epistemic logic: (1) pattern spaces as wiring specifications generating free traced symmetric monoidal syntax $\mathbf{Syn}(D)$ with replayable obligations and coalgebraic eigenforms $\mathcal{P} = (D, \mathcal{A}, \mathcal{K})$, proving exact macro-eigenform horizon preservation and a critical contraction-breakdown threshold; (2) embodiments as symmetric monoidal functors $\Phi \colon \mathbf{Syn}(D) \to (\mathcal{S}, \otimes, I)$ across natural ($\mathcal{S}_{\mathsf{Nat}}$), synthetic ($\mathcal{S}_{\mathsf{Art}}$), and hybrid ($\mathcal{S}_{\mathsf{Hyb}}$) substrates with an axiom-indexed defect profile $\vec{\delta}_\Phi \in \mathbb{R}_{\ge 0}^{\mathcal{A}}$; (3) free lunches vs. failure boundaries via exact certificate transfer ($\vec{\delta}_\Phi = \vec{0}$) versus bounds for Markov correlation $\rho$, serial DPI loss $\Delta I$, and readout compression; and (4) cognitive light cones (uniting bi-temporal epistemic horizons with teleological eigenforms) plus bottom-up ingression and polycomputing via $\varepsilon$-approximate fibers $\mathrm{Fib}_\varepsilon(X)$. We validate these primitives in operon-ai v0.40 under methodological structuralism, reserving Levin's non-physicalist consciousness claims for future work. 

---
# Temperature Guidance For Robust Reward Conditioning In Diffusion Planning 

**Authors**: Johannes V. S. Busch, Roberto Calandra  

**Link**: [PDF](https://arxiv.org/pdf/2612.11086)  

**Abstract**: Diffusion planners enable long-horizon planning through a generative process over full trajectories, mitigating compounding errors of autoregressive methods while handling multimodal futures. Reward conditioning via classifier-free guidance (CFG) yields high-performing plans but is brittle with respect to per-task hyperparameter choices, limiting its scalability. Our analysis reveals that guidance performance hinges on careful adaptation to the data manifold and reward distribution, contributing to CFG's hyperparameter fragility. We propose temperature-guided diffusion planning (TGDP), which adapts CFG to self-calibrate to these characteristics through temperature-conditioned sample reweighting during training and adaptive guidance at inference. TGDP mitigates the hyperparameter fragility of CFG and achieves competitive performance across standard benchmarks without per-task tuning, thus enabling more robust and practical diffusion-based planning. 

---
# SHARD: Sub-Transformer Harnessing for Adaptive Resource-Aware Deployment 

**Authors**: Sudaksh Kalra, Rob Bieman, Dolly Sapra  

**Link**: [PDF](https://arxiv.org/pdf/2612.11081)  

**Abstract**: Edge AI systems must deliver on-device inference under strict latency, energy, and memory constraints while adapting to dynamically varying resource budgets at runtime. Vision Transformers (ViTs) achieve state-of-the-art accuracy, but their fixed compute and memory demands hinder edge deployment. We propose SHARD, a sub-transformer harnessing framework that converts a pretrained ViT into a hierarchy of nested sub-transformers for resource-aware adaptive inference. SHARD introduces Head-Aware Sharding, which preserves all attention heads while proportionally scaling their embedding subspaces, maximizing parameter sharing without accuracy degradation. A complementary Delta Runtime Manager enables low-overhead transitions between configurations via incremental parameter loading. On NVIDIA Jetson Orin, SHARD achieves up to 2x faster inference and 65% lower energy per inference than existing approaches, while achieving a more favorable accuracy-FLOPs Pareto frontier. 

---
# LDP-GB-MST: A Granular Ball MST Clustering Algorithm for Large-Scale Datasets 

**Authors**: Dongdong Cheng, Taotao Ran, Baoyu Yang, Jinlong Huang, Sulan Zhang, Shuyin Xia, Guoyin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11072)  

**Abstract**: Graph-based clustering can incur high costs in nearest-neighbor construction and graph partitioning, while noisy samples may introduce spurious connections that distort cluster boundaries. We propose LDP-GB-MST, a clustering method based on a granular ball graph and a minimum spanning forest (MSF). The method first extracts local density representatives and the mapping from samples to representatives. It then generates granular balls from these representatives using neighborhood structure and local density, limiting the interference of noisy samples and anomalous boundary relations during ball formation. A sparse graph is constructed on the granular balls, with edge weights jointly determined by center distance, ball radius, and shared-neighborhood density. An MSF is partitioned under a minimum-cluster-size constraint, and the resulting labels are propagated to all original samples. Performing graph construction and partitioning on granular balls reduces the number of objects involved in these stages. We evaluated LDP-GB-MST against 12 representative clustering methods in 25 datasets. The method achieves competitive quality and efficiency by comparing state-of-the-art algorithms. Especially on two datasets with a scale of 100 million and complex distribution structures, our algorithm can achieve good clustering results in just ten minutes on a computer with a 16-core Intel Core i7-13700 CPU and 64 GB of RAM, maintaining high clustering accuracy while running 2-3 times faster by compared to algorithms that can obtain results on 100 million-scale datasets. The source code is available at this https URL. 

---
# Scaling Long-Horizon Cyber Red-Teaming Capabilities for Frontier LLMs 

**Authors**: Sheng Guo, Sheng He, Shuo Li, Liming Yan, Liangchi Yang, Qiuyang Zhan, Lepeng Zhao, Zhuotao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11046)  

**Abstract**: In this paper, we provide the principled designs for scaling the red-teaming capabilities (e.g., long-horizon system penetration and exploitation) for frontier LLMs. Genuine cyber red-teaming requires an autonomous agent to operate strictly black-box against live production systems, chain vulnerabilities across segmented networks, disregard non-productive decoy surfaces, adapt exploits to deployment-specific logic, and sustain multi-hour execution. Yet, existing single-vulnerability benchmarks omit these demands and saturate via public proof-of-concept (PoC) exploits, whereas manual cyber ranges remain confined to small static pools that cannot support reinforcement learning (RL) at scale. To satisfy these design principles without manual bottlenecks or private zero-days, we introduce Compositional Range Synthesis (CRS), an automated pipeline that compiles publicly disclosed CVEs into admission-gated, multi-segment Harbor environments, synthesizing hundreds of ranges in weeks. Built via CRS, DayAfter serves both as a frontier benchmark and as a scalable RL training corpus; we publicly release four representative ranges. Across 56 trials of eight frontier LLMs under an 8-hour Internet-enabled budget, pass@1 spans 0.0%-8.3%; the sole agentic run that solves a full range requires 1,281 steps (7.7 h), while unsolved runs expend a median of 1,438 steps (8.0 h). Decomposing the 18 main-chain CVEs into isolated tasks on identical containers elevates DeepSeek-V4.1-Flash from 0.0% to 99.4% pass@1 (100.0% pass@3) and cuts median runtime from 480.0 to 4.1 minutes, showing that composition governs difficulty and unlocks scalable RL synthesis from public disclosures. Code: this https URL. 

---
# TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning 

**Authors**: Kaiyuan Tian, Linbo Qiao, Gongqingjian Jiang, Baihui Liu, Yifu Gao, Shanshan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.11042)  

**Abstract**: Task-specific fine-tuning improves the practical utility of large language models, but training on the full task dataset can be computationally expensive. Data selection aims to reduce this cost while preserving downstream performance by selecting a compact training subset. However, existing methods often rely on costly procedures, whose overhead can offset or even exceed the savings from reduced fine-tuning. To reduce selection overhead while preserving the benefits of data selection, we introduce TAIL, an efficient task-specific fine-tuning data selection framework based on **T**oken-level **A**ttention-guided **I**n-context **L**earning. TAIL scores each candidate sample by comparing the target model's teacher-forced log-likelihood of a query response with and without the candidate as a demonstration. This forward-only comparison utilizes in-context learning as a probe to provide a lightweight token-level utility signal. Since response tokens differ in their dependence on the candidate demonstration and informativeness, TAIL further aggregates token-level utilities with attention-guided weights, emphasizing response tokens that attend more strongly to the candidate demonstration. Extensive experiments across various settings show that TAIL improves or matches downstream performance compared with state-of-the-art baselines. TAIL also substantially improves selection efficiency, achieving a 7.16$\times$ speedup in data selection and reducing peak GPU memory usage by 51.45\% in a representative setting. 

---
# VFNO: A Tensorized Volterra-Fourier Framework for Nonlinear Neural Operator Learning 

**Authors**: Xiaomin Zhang, Boyue Wang, Junbin Gao, Baocai Yin, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11041)  

**Abstract**: Learning solution operators for nonlinear partial differential equations (PDEs) requires simultaneously capturing non-local spatial dependencies and complex multi-modal interactions. Although Fourier Neural Operators (FNOs) have achieved remarkable success via global spectral convolutions, their spectral transformation remains strictly linear within each layer, delegating nonlinear modal interactions entirely to implicit pointwise activations across layers. To overcome this limitation, we propose a novel Volterra-Fourier Neural Operator (VFNO), an expressive and scalable framework that systematically integrates high-order polynomial nonlinearities into spectral operator learning. We provide a generalized multilinear spectral convolution theorem that rigorously maps arbitrary-order spatial Volterra kernels to frequency mixing subject to exact frequency conservation. To tackle the resulting high complexity, we develop structured low-rank tensor parameterization strategies based on classical tensor decompositions. Then, we prove that this strategy dramatically reduces parameter complexity from exponential scaling to linear or low-order polynomial scaling without sacrificing multilinear expressivity. Moreover, we conduct rigorous theoretical analyses on real-valued Hermitian symmetry preservation and tight complexity bounds. Comprehensive experiments on several challenging benchmarks demonstrate that the proposed method significantly outperforms existing neural operator baselines in capturing complex nonlinear dynamics. 

---
# Local Correction Mitigates Neural Constructive Suboptimality in Flexible Job-Shop Scheduling 

**Authors**: Haijun Zou, Ruisong Zhou, Zaiwen Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.11039)  

**Abstract**: Neural constructive methods have shown considerable promise for solving the flexible job-shop scheduling problem, yet they still frequently produce suboptimal schedules, and the origins of such constructive suboptimality remain underexplored. By analyzing the construction process through a potential function, we find that a trained model preserves future optimal reachability at most steps, whereas only a small number require correction. Motivated by this observation, we propose LoCo, a local correction framework that draws global solution-quality information from potential values to provide local guidance for training and generation, thereby mitigating constructive suboptimality in existing neural schedulers. By formulating a local correction training objective induced by potential values, LoCo fine-tunes the trained model with process-level supervision signals to rectify its own suboptimal decisions. During generation, LoCo additionally couples a verifier with a complementary refiner for selective correction of decisions proposed by the fine-tuned model that may impair solution quality. Experiments show that LoCo consistently improves different state-of-the-art neural constructive backbones across various evaluation scenarios. 

---
# VibeShaping: Visual-Physical 3D Scene Reconstruction from a Single Image 

**Authors**: Tianyi Zhang, Jinxi Li, Jianing Chen, Yafei Yang, Dongsheng Wang, Zihui Zhang, Shenxing Wei, Bo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11034)  

**Abstract**: Compositional 3D scene reconstruction from a single-view image faces a fundamental dilemma: prioritizing visual alignment induces severe physical interpenetration and instability, while enforcing physical constraints in isolation distorts appearance. To resolve this, we present VibeShaping, a new framework that achieves both visual fidelity and physical plausibility through in-scene geometric shaping. Our pipeline comprises four synergistic modules: a causal scene anchoring module to determine structural dependencies, a coarse-to-fine shape refinement module for collision-free spatial shaping, a visual-physical aligned regeneration module to restore structural integrity, and a differentiable mesh settlement module ensuring simulation-ready stability. Extensive experiments on multiple benchmarks demonstrate superior visual and physical realism. 

---
# MonoManiac: A Discriminative Method for Flying-Pixel-Free Monocular Metric Geometry Estimation Without Compromising Surface Smoothness 

**Authors**: Alexandre Olech, Santiago Velasco-Forero, Jean-Emmanuel Deschaud  

**Link**: [PDF](https://arxiv.org/pdf/2612.11021)  

**Abstract**: Monocular depth estimation aims to recover a scene's 3D geometry from a single image. At occlusion boundaries, interpolating between foreground and background depths creates spurious 3D points known as flying pixels. Although recent works have suggested that only generative approaches could overcome flying-pixel artifacts, we show that a problem reformulation enables flying-pixel-free depth estimation with a discriminative model, preserving the substantial inference-speed advantage of discriminative approaches. We further observe that anti-flying-pixel monocular depth methods tend to compromise surface smoothness. We present MonoManiac, a framework for flying-pixel-free metric depth estimation that preserves surface smoothness. MonoManiac reformulates depth estimation as structural graph prediction through a combination of regression and classification tasks, explicitly predicting geometric boundaries and interpolation relations between points. From the same trained neural network, we derive two inference methods: (1) a standalone depth estimator and (2) a plug-and-play enhancer that provides anti-flying-pixel capabilities to any depth estimator, without fine-tuning, additional training, or method-specific configuration. MonoManiac achieves state-of-the-art performance in standard and boundary-focused depth metrics on zero-shot indoor benchmarks, while directly producing metric predictions, unlike previous anti-flying-pixel approaches. The predicted structural graph also enables 3D mesh extraction without external reconstruction algorithms. We release the code, pretrained model, and data-processing, training, benchmarking, and visualization scripts. 

---
# NXDirection: Bringing the NX-bit to the Residual Stream 

**Authors**: Tamás Vörös  

**Link**: [PDF](https://arxiv.org/pdf/2612.11013)  

**Abstract**: Indirect prompt injection attacks exploit the absence of any enforced boundary between instructions and data in the shared token stream of a language model. We show that such a boundary is nevertheless encoded as a linear direction in the residual stream, recoverable by per-token difference-in-means on hidden states. Intervening on externally-sourced (untrusted) tokens at inference time, via forward-pass hooks at a small number of layers, yields a training-free defense against indirect prompt injection, which we call NXDirection by analogy to the NX-bit in operating-system memory. The defense relies only on token provenance to identify external-data spans, and assumes no knowledge of whether or where an injection appears within them; all external-data tokens are untrusted by construction. The projection along this direction is removed from every such token -- gated to fire only on tokens already projecting onto the instruction side. We evaluate on 9 instruct models across 3 families and 3 sizes (Llama-3, Qwen-2.5, Gemma-2; 2B-72B). On average, the defense lowers attack success rate from 41.2% to 0.05% on BIPIA and from 28.4% to 3.7% on AgentDojo, while clean-task utility is largely preserved on both benchmarks (BIPIA 78.8% to 75.4%, AgentDojo 38.0% to 36.7%). We compare against five published defenses: two prompt-engineering defenses, two prompt-injection detectors, and an LLM-based injection filter. Because the intervention runs inside the forward pass -- modifying residual-stream activations rather than rewriting the prompt beforehand or filtering the generation afterwards -- it is orthogonal to prompt-engineering and guardrail-based defenses and stackable with either. 

---
# Electroencephalogram Signal Acquisition System with Machine Learning for Robotic Prosthesis Control: In Vivo Dataset 

**Authors**: Bruno Santos, Alysson Avila, Marcelo Barboza, Evandro Drigo, Tarcisio Leao, Eduardo Bock  

**Link**: [PDF](https://arxiv.org/pdf/2612.11012)  

**Abstract**: This study addresses the increasing global need for upper limb prostheses (ULPs), particularly those controlled by electroencephalogram (EEG) signals, due to the rising number of amputations. Focusing on an EEG signal acquisition system integrated with a machine learning (ML)-driven pattern recognition framework, the research investigates the control of a robotic ULP. The study is divided into two phases: EEG data acquisition and pattern recognition using an ensemble of K-nearest neighbors (KNN), support vector machines (SVM), and artificial neural networks (ANN) models within a brain-machine interface. Each ML model demonstrated distinct strengths, KNN in rapid pattern recognition, SVM in reliable state differentiation, and ANN in handling complex, non-linear data relationships. The ensemble ML (eML) leveraged these strengths, achieving approximately 90% accuracy in final training rounds and showing superior performance compared to individual models. The eML was successfully integrated into the robotic ULP control system, demonstrating high potential for real-world applications by efficiently processing brain activity signals and making precise control decisions. 

---
# Optimizing LLM Personas for the Two-Agent Divergent Association Task 

**Authors**: Hiroya Makino, Hiroyuki Sakai  

**Link**: [PDF](https://arxiv.org/pdf/2612.11008)  

**Abstract**: Effective persona assignment in multi-agent LLMs remains unclear, especially for creativity tasks. We study this question using a two-agent setting for the Divergent Association Task (DAT), in which two LLM agents interact over two rounds and the final response is scored. We search all 1,024 pairs of binary Big Five personas with Gemma 4 26B A4B using an adaptive best-arm identification race. The race identified 18 high-scoring candidates, in 17 of which the second agent had the same persona: extroverted, antagonistic, conscientious, emotionally stable, and open to experience. The identified candidates also scored significantly higher than the rejected candidates on Qwen3.6-35B-A3B and Claude Opus 5, the two most persona-sensitive among five additional LLMs. 

---
# TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series 

**Authors**: Shashank Mishra, Anasuya Chattopadhyay, Hans Schotten, Didier Stricker, Jason Rambach  

**Link**: [PDF](https://arxiv.org/pdf/2612.10987)  

**Abstract**: Multivariate time-series anomaly detection requires identifying not just unusual temporal patterns but deviations in the relationships among variables. Existing visual foundation-model approaches process variables independently or rely on fixed channel-wise renderings that obscure this joint structure; moreover, they focus predominantly on detection and offer limited support for explaining which variables are responsible for an alarm. We present TRACE, a training-free framework for multivariate time-series anomaly detection and root-cause explanation. TRACE introduces a dependency-aware trajectory rendering, a window-level adaptation of parallel coordinates: each timestep becomes one trace across variables ordered by their dependencies, so a window's joint states and cross-variable structure become a single image. A frozen vision encoder compares these renderings with normal reference patterns, enabling anomaly detection from normal reference data at inference, without task-specific training or encoder adaptation. Because the joint rendering that exposes cross-variable anomalies reduces per-variable spatial separability, TRACE decouples detection from explanation: it contrasts an anomalous window with its nearest normal reference and supplies visual and variable-wise deviation evidence to a frozen vision-language model for ranking likely responsible variables. On TSB-AD-M, TRACE achieves 0.436 VUS-PR, the best reported performance among multimodal methods, and delivers root-cause identification on SWaT and MSDS competitive with methods trained on those systems. These results indicate that, given the right rendering, frozen vision and vision-language models already suffice for accurate anomaly detection and actionable root-cause explanation. 

---
# Auditing and Extending Constant-Memory Hybrid Reasoning Models: Theory, Intervention-Based Diagnostics, and Transactional Serving on EdgeRock-4B 

**Authors**: Yang Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.10981)  

**Abstract**: We audit EdgeRock-4B, a hybrid reasoning model with bounded per-sequence history. We account for $372{,}310{,}272$ RMA parameters and $97.76$ MiB of persistent history under the audited 16-bit recurrent-state configuration. For immutable scores we derive a top-$K$ merge invariant and a nondecreasing full-bank threshold. We characterize null-slot mass and the absence of an LM gradient through discrete index selection alone. In five paired CPU runs on synthetic labels, auxiliary ranking improved held-out ranking accuracy by a mean of $47.17$ percentage points after 25 updates. We provide intervention probes for variable binding. Reanalysis of 29 published benchmarks yields eight gains and 21 declines, without isolating the effect of RMA. On one H100, median output rates were $205.04$ and $8{,}026.03$ tokens/s at batch sizes 1 and 512 for the $4\mathrm{K}+2\mathrm{K}$ workload. One HTTP comparison gave a cold-to-warm latency ratio of $1.26$. In a separate unequal-length trial, speculative decoding had higher observed decode cost per emitted token. Full-scale retraining and mechanism attribution on the published binding set remain open. 

---
# Echo Distillation: Language Model Self-Improvement with Repeated Teacher Prompts 

**Authors**: Deniz Özcan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10980)  

**Abstract**: Repeating a prompt can improve a language model's predictions, at the cost of a longer input at inference. We test whether a frozen model's predictions under prompt repetition provide better fine-tuning targets for a student that receives a single copy. Echo Distillation uses the same checkpoint as a frozen teacher and as the starting point for a LoRA student. The teacher sees two copies of each training prompt, while the student sees one copy during both fine-tuning and evaluation. A matched student learns from targets generated by the same teacher with one copy. On Qwen3.5-4B, Echo improves exact match by 6.8--12.6 percentage points over this control across five synthetic list retrieval tests. The NameIndex gains replicate on two additional checkpoints. Using 1,536 arithmetic questions written and answered by the same model, Echo raises shortanswer accuracy over the frozen single-copy checkpoint from 60.40% to 65.60% on SVAMP and from 23.67% to 37.89% on MultiArith. The corresponding gains over the matched student are 4.93 and 13.94 points. On standard five-shot GSM8K, Echo shows no clear advantage over the control with either GSM8K or ASDiv training questions. Some non-arithmetic comparisons favor the control. Prompt repetition can support taskspecific self-improvement while preserving the original input at deployment. Its value depends on the task and evaluation protocol. 

---
# GUAVA: GUiding Adaptation to Virtually Any Modality 

**Authors**: Michelle Li, Milan Ganai, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.10961)  

**Abstract**: The physical world contains a wide range of modalities that are largely absent from foundation model pre-training, many of which may never be represented in internet-scale datasets. While modern foundation models have demonstrated increasing effectiveness in limited-data settings, it remains unclear whether these capabilities extend beyond text and images. To this end, we investigate modality onboarding, the adaptation of pre-trained models to novel input and output spaces. We specifically study how to best use the weights of a large pre-trained model to improve performance on low-data prediction challenges. Our study focuses on five such modalities: force, embodied navigation, EMG to pose, olfaction, and molecular toxicity. We systematically compare in-context, parametric, and agentic harness methods alongside specialist baselines across data budgets ranging from as few as 16 examples to full datasets. We find that leveraging the general knowledge of foundation models is not straightforward when inputs are unfamiliar. Across modalities, in-context methods alone provide limited benefits, while parametric methods and agentic harnesses enable substantially stronger adaptation. We also study scaling curves to quantify how difficult it is to learn each modality and how data-efficiently each method learns, and then identify specific design choices that facilitate onboarding new modalities. Together, these findings provide practical guidance for GUiding Adaptation to Virtually Any (GUAVA) new modality. More broadly, we view modality onboarding as a promising path toward foundation models that keep learning after training. As LLMs increasingly become the common interface to new sensors and data sources, the ability to adapt in a data-efficient manner to previously unseen modalities could be central to building general-purpose intelligent systems. 

---
# VoLoDSplat: Voxel-based Hierarchical Feed-forward Gaussian Splatting 

**Authors**: Yuru Xiao, Qiaowei Miao, Kui Jiang, Xianming Liu, Sheng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10951)  

**Abstract**: Feed-forward Gaussian Splatting has significantly enhanced reconstruction efficiency by predicting Gaussian primitives in a single this http URL, deploying these models in unbounded, urban-scale environments exposes a critical depth-resolution dilemma: uniform spatial voxelization either causes severe sampling aliasing in distant views or incurs prohibitive memory overhead and rendering bottlenecks due to an overwhelming number of redundant primitives. To break this bottleneck, we present VoLoDSplat, the first voxel-based feed-forward framework that natively generates a hierarchical Level-of-Detail (LoD) representation without per-scene optimization. Our core insight is an information-theoretic densification strategy: rather than indiscriminately processing the entire volume, the network dynamically gates spatial densification by evaluating localized feature variance, allocating computational resources strictly to regions with intricate geometric structures. Coupled with a localized cross-level aggregation mechanism, VoLoDSplat intrinsically resolves cross-level spatial conflicts in a single pass. Extensive evaluations on indoor and large-scale outdoor datasets demonstrate that VoLoDSplat successfully transitions feed-forward reconstruction from bounded scenes to on-the-fly, industrial-grade urban simulations, achieving state-of-the-art photometric quality and supports high-fidelity real-time rendering. Code and data for this paper are at this https URL. 

---
# OneExo: From One Demonstration to Generalizable Humanoid Loco-Manipulation with Exocentric Imagination 

**Authors**: Xuhang Chen, Yinghao Li, Zhizhao Liang, Yuanxiao Liu, Tianyu Li, Dan Niu, Yi-Lin Wei, Wei-Shi Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10940)  

**Abstract**: Achieving generalizable humanoid loco-manipulation across diverse workspaces remains constrained by the scarcity of high-quality robot interaction data and limited onboard observations. Existing methods, often relying on costly real-world data collection and predominantly egocentric observations, struggle to acquire data efficiently and fail to handle body-aware spatial reasoning. This paper proposes OneExo, a real-to-sim-to-real framework that enables scalable humanoid whole-body trajectory synthesis and body-anchored exocentric representation learning through a shared digital twin, using only a single real-world manipulation-only demonstration per task. By integrating 3D Gaussian Splatting with physics simulation, OneExo allows Coarse-Fine Loco-Manipulation Synthesis to efficiently generate global locomotion trajectories while densely augmenting object-centric interactions, with closed-loop whole-body tracking and visual constraints preserving execution fidelity and task observability. To enhance egocentric perception with whole-body spatial context, we introduce Body-Anchored Cross-View Alignment that embeds rendered whole-body poses as visual queries to aggregate body-relevant scene features. Guided by privileged exocentric supervision from the digital twin, the model learns to imagine exocentric robot-scene representations while relying solely on onboard observations and proprioception at deployment. Across four tasks, OneExo synthesizes over 3,200 demonstrations. Fine-tuned solely on this synthetic dataset, GR00T-N1.7 transfers zero-shot to physical Unitree G1 humanoids, outperforming policies trained on limited real-world data by 17.5%. Moreover, integrating BACA into VLA policies consistently boosts average task success across both simulation and real-world evaluations. 

---
# StreamScribe: Streaming Audio-Visual Dense Video Captioning for Long Videos 

**Authors**: Yuancheng Wei, Linli Yao, Lei Li, Guanyu Chen, Haojie Zhang, Hao Zhou, Fandong Meng, Xu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.10902)  

**Abstract**: Despite recent advances in audio-visual dense video captioning (DVC), existing benchmarks and methods remain largely restricted to short clips under five minutes. However, real-world videos often last much longer with continuous visual and auditory events, leaving long-form audio-visual DVC systematically unassessed. To bridge this gap, we introduce LongAVCap-Bench, a benchmark comprising 260 long audio-visual videos (154.7 hours total, averaging 35.7 minutes) with human-verified checklists, evaluated by SODA_m for content coverage and multi-scale Fluency for discourse coherence. Beyond evaluation, scaling existing models to long videos faces a fundamental dilemma: full-context processing either exceeds context limits or degrades caption quality due to attention dilution over excessive tokens, whereas sparse sampling inevitably misses events and details. To overcome this challenge, we propose StreamScribe, a streaming framework that processes incoming streams frame by frame and emits segment captions at detected semantic boundaries. StreamScribe couples Streaming DVC Inference to maintain a bounded, reusable KV cache over long streams with Stream-Consistent Training to align training context with streaming inference. Extensive experiments demonstrate that StreamScribe achieves state-of-the-art performance, surpassing Gemini 3.6 Flash, while its generated dense descriptions benefit downstream video question answering and generalize across diverse backbones. 

---
# DiscoMol: A Novel Meta-Learning Framework for Discovering Training Rules of Molecular Property Predictors 

**Authors**: Zhengjie Nie, Xuhan Liu, Hui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10898)  

**Abstract**: Molecular property prediction (MPP) is fundamental to drug discovery but is often constrained by sparse and imbalanced data. Current approaches usually rely on large-scale pretraining, domain-specific models, or large language models, whereas learning effective optimization strategies directly from limited downstream data remains underexplored. Although meta-learning paradigms excel at rapid adaptation under data scarcity, their direct application to MPP often triggers label memorization rather than molecular feature learning. To overcome these limitations, we propose DiscoMol, a meta-learning framework capable of discovering update rules for molecular property predictors. DiscoMol combines traditional molecular features with task-specific graph neural network (GNN) representations to construct a multimodal feature space for base multilayer perceptron learners. Furthermore, it redesigns task formulations, sampling strategies, and feedback mechanisms to transform the MPP task into a bilevel meta-learning problem. Here, the inner loop trains base learners via targets generated by a meta-network based on long short-term memory (LSTM), while the outer loop optimizes this meta-network as the learned update rule for the subsequent fast training of newly initialized predictors. We further replace the learner architecture with GNNs and investigate multi-task meta-training, in which task identifiers and task-balanced sampling allow one shared update rule to learn across multiple molecular property datasets. Experiments on the MoleculeNet benchmark show that DiscoMol achieves competitive performance without large-scale external datasets or massive pre-trained models. These results further indicate that the effectiveness of our framework depends on the learner architecture and task composition, supporting meta-learned optimization as a practical direction for MPP. 

---
# From Global to Dense Representational Convergence: Shared Semantic Geometry Simplifies Vision-Language Connection 

**Authors**: Giordano Cicchetti, Eleonora Grassucci, Danilo Comminiello  

**Link**: [PDF](https://arxiv.org/pdf/2612.10897)  

**Abstract**: Recent work on representational convergence suggests that independently trained vision and language models can develop similar semantic geometries despite differing modalities and training objectives. Existing studies, however, have mainly examined global image and sentence embeddings. In this paper, we ask whether this convergence also emerges in the dense patch representations of vision transformers. Using images with detailed pixel annotations, we capture how a broad range of concepts is organized in the dense vision space and compare this structure with the corresponding text representations. Interestingly, we find substantial alignment at this level as well, with consistently stronger alignment for larger and more recent vision and language models. Furthermore, we learn linear mappings between the vision and text representation spaces to exploit the consequences of this compatibility. Better-aligned spaces are easier to connect: their mappings are more accurate, require fewer training concepts, and perform better in downstream tasks. Specifically, stronger intrinsic alignment is associated with greater generalization to held-out categories in cross-modal retrieval, higher mIoU in text-guided semantic segmentation, and higher scores in zero-shot image captioning. Altogether, these findings extend evidence of representational convergence from global embeddings to spatially grounded concepts and link intrinsic alignment to easier cross-modal mapping and better downstream performance. 

---
# ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies 

**Authors**: Yuanhong Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10888)  

**Abstract**: While modern video editors reliably handle conventional spatial and appearance edits, even frontier closed-source systems struggle on harder tasks requiring temporal choreography, causal reasoning, or reference-guided structural transfer. End-to-end text-to-pixel editors entangle spatio-temporal planning with pixel synthesis, impeding multi-step motion and 3D physical changes from text alone. We present ProxyEditor, which decouples planning from rendering via executable 3D visual proxies: a multimodal coding agent plans timing, motion trajectories, physical contacts, and target geometry in explicit 3D code, rendering a proxy video conditioning a pretrained video generator for photorealistic, source-consistent synthesis. Rather than reconstructing full 3D scenes, which is redundant and cost-prohibitive for source-grounded editing, we leverage the source video's invariant appearance to model only the edit-local structural delta. We therefore design a structured Edit-Local Proxy Compiler via a plan-compile-verify-patch pipeline cutting proxy cost over 20x below full-scene reconstruction, paired with a video generator adapted for structural rendering. Trained solely on temporal corpus ProxyTemp-5K, ProxyEditor improves open-weight INT8 MiniMax-H3 on OmniEdit-Bench by 27.2% overall, 93.2% on temporal, and zero-shot by 45.8% on reasoning and 25.1% on reference, surpassing commercial editors including MiniMax-H3 (Proprietary), Wan 3.0, and Seedance 2.5. Rather than scaling multi-domain corpora per task, our results point to a modular paradigm where low-cost 3D programs handle open-world planning and a video generator learns general structural rendering once. 

---
# DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons? 

**Authors**: Dongyang Fan, Alex Gronskiy, JP Vasseur, Besmira Nushi  

**Link**: [PDF](https://arxiv.org/pdf/2612.10884)  

**Abstract**: We present a large-scale study of agentic memory on $\textbf{DejaVuBench}$, our new benchmark of six ultra-long-horizon task suites spanning data science, financial and API workflows, operational ticketing, algorithmic optimization, and software engineering. We evaluate two forms of experience transfer: $\textbf{continual learning}$ across streams of related tasks that process 6--35M new tokens per run (far exceeding a 1M-token context window), with mid-stream policy changes and irrelevant interruptions; and $\textbf{self-improvement}$ through repeated attempts at the same task. We compare in-context learning against external memory systems across nine frontier and open-weight models. Our findings are sobering. $\textbf{The memory mechanisms that we evaluated are unreliable for long-running task streams}$: success rates vary widely across seeds, as differences in retained lessons lead to persistent performance gaps across runs. External memory reduces exploration cost but does not consistently improve task success. And $\textbf{memory-based self-improvement is not guaranteed}$: retaining experience does not consistently outperform independent sampling, and its benefits depend on model capability and on the detail and frequency of verifier feedback. 

---
# Deblurring Is Solved: An Open Framework for Making Motion Deblurring Reproducible and Accessible 

**Authors**: Nikita Alutis, Egor Chistov, Dmitriy Vatolin  

**Link**: [PDF](https://arxiv.org/pdf/2612.10878)  

**Abstract**: More than a hundred motion deblurring methods have released code and weights, but their reported results are rarely comparable. The same NAFNet-64 weights, for example, score 33.08 or 33.71 dB on GoPro depending on a test-time option, and papers also differ in test frames, input variants, and GPUs. We present Deblurring Is Solved (dbis), a framework that puts these methods under one evaluation protocol and one interface. It includes a benchmark, a public leaderboard, and a model zoo with clean rewrites of the networks in plain PyTorch and optimized versions of these rewrites. The benchmark runs 105 methods with their released weights and original code on eight test sets, scores every output frame with 10 metrics and measures latency on one GPU. Using the benchmark, we find that rankings on GoPro, the dataset most papers report, are a poor guide to performance on other test sets. Across 118 GoPro-trained variants, the Spearman correlation between PSNR on GoPro and on the real-blur BSD dataset is -0.02, and the best method on GoPro scores below the unprocessed input on BSD. The leaderboard, all scores, the pip package and 374 models are available at this https URL 

---
# Approximating the Core: Algorithms, Hardness, and Applications to Pluralistic Alignment 

**Authors**: Soumyajit Pyne, Paritosh Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.10875)  

**Abstract**: We study the existence and computation of fair allocations of divisible public goods, and present an application of our algorithms to pluralistic alignment, in particular, fairly combining the outputs of multiple language models. Our focus is on the core fairness notion and a stronger variant of it, the robust core. The seminal work of Foley [Foley1970] established the existence of allocations in the core for agents under mild assumptions. For monotone concave utilities, Munagala et al. [MSWW22] showed that maximizing Nash welfare results in allocations that are in a multiplicative $2$-approximation of the core (the $2$-core).
We improve and extend the result of Munagala et al. [MSWW22] in three different directions. For monotone concave utilities, we develop an algorithm based on Nash bargaining that achieves an $\frac{e}{e-1} \approx 1.58$-approximate core guarantee. Our second result shows that Nash welfare maximization achieves a tight $(2-\frac{1}{n})$-robust core guarantee for nonmonotone concave utilities. We also show that even the approximate core can be empty for monotone subhomogeneous utilities. Despite this, Nash welfare maximization is shown to provide a tight $e$-robust core guarantee.
We complement the above with a hardness result: The End-of-the-Line problem reduces to computing an allocation in the $(1+\delta)$-core (or robust core) for some $\delta > 0$ implying hardness for $(1+\delta)$-multiplicative Lindahl equilibrium. Conversely, we also show that $(1+\delta)$-Lindahl equilibrium reduces to End-of-the-Line for all $\delta > 0$.
Finally, we present a novel application of our results for achieving a consensus among multiple autoregressive large language models (LLMs): we use our algorithms to combine the next-token probability distributions of multiple language models to obtain a single coherent output that fairly represents the individual LLMs. 

---
# Learning Editorial Decisions as Executable Caption Programs for Unscripted Entertainment 

**Authors**: Oh Hyun-Bin, Kazuki Shimada, Yuhta Takida, Takashi Shibuya, Tae-Hyun Oh, Yuki Mitsufuji  

**Link**: [PDF](https://arxiv.org/pdf/2612.10873)  

**Abstract**: In unscripted entertainment, editors add on-screen captions to convey dialogue, emphasize reactions, and comment on events. Producing these captions is labor-intensive: editors must repeatedly select moments, write the text, and coordinate its display times and visual appearance. We present a framework that learns to make these decisions from what participants say and do, how events unfold, and where people appear on screen. The model outputs a caption program: a set of instructions specifying what each caption says, when it appears, and how it is displayed. We construct training pairs by recovering caption programs from edited videos and removing those captions and graphics to obtain caption-removed inputs. Trained on these pairs, an audiovisual multimodal large language model (MLLM) first predicts caption wording and display times and then their appearance from video, audio, timestamped transcripts, and information linking speech to visible participants. A deterministic renderer draws the predicted program on the input video, producing editable caption tracks without generating new footage. On held-out episodes of Korean and Japanese entertainment shows, our model outperforms transcription-based captioning, zero-shot MLLMs, and editing agents in caption wording, display times, placement, size, and color. Code will be released. 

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
# How to Train Your Swarm: Counterfactual Credit for Scalable Communication 

**Authors**: Xuefei Julie Wang, Yisong Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.10834)  

**Abstract**: Agent swarms have demonstrated the ability to scale intelligence through parallel computation. In many systems, collaboration emerges from prompting or orchestrator training, and agents are rarely trained to communicate. We ask how much more effective swarms become when agents are post-trained to do so. To this end, we formulate counterfactual message rewards (CMRs) that credit agents for helping others achieve higher task rewards. By exploiting the conditional independence of messages within each communication round, we show that a broad family of CMRs induces the same expected message policy gradient. This insight leads to Counterfactual Message Optimization (CoMO), which estimates this gradient using the rollouts already sampled by standard approaches such as GRPO. We find that communication skills learned in small decentralized swarms transfer far beyond the training setting. A 27B model post-trained in swarms of just 4 agents generalizes zero-shot to inputs of up to 4 million tokens and to 512-agent swarms; on an unseen 4M-token reasoning task, it outperforms the strongest baseline by 13 points. The same model also improves orchestrated swarms zero-shot, yielding 4x the gains of orchestrator post-training on a distributed aggregation task. Our findings suggest that communication is a general capability that standard post-training leaves underdeveloped, and that post-training it directly benefits swarms well beyond the setting in which it was learned. 

---
# PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition 

**Authors**: Shuai Lyu, Guoxin Zhang, Ruiling Gao, Sihao He, Ping Zong, Zhonghong Ou, Yifan Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10826)  

**Abstract**: Vision-language models (VLMs) typically encode images into hundreds or thousands of visual tokens, whose substantial redundancy incurs considerable computation and memory overhead during LLM inference. Existing training-free token pruning methods mainly rely on saliency, vision-text similarity, or attention weights. However, these signals may not reliably identify visual evidence aligned with the model's answer prediction. We propose PLD-Prune, a training-free visual token pruning method that selects compact yet informative visual evidence for efficient VLM inference. We first construct a compact candidate set through Salient Region Anchoring and Diverse Evidence Complementation, which reduces spatial collapse and semantic redundancy among the retained tokens. We then introduce Pseudo-label Logit Decomposition (PLD) to measure the positive direct logit support routed through each visual-token position toward an intermediate pseudo-label, enabling answer-aware selection without an extra forward pass. Experiments on LLaVA-1.5-7B, LLaVA-NeXT-7B, and Qwen3-VL-8B show that PLD-Prune consistently achieves the best average performance across benchmarks. 

---
# SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation 

**Authors**: Samarth Raina, Renjith Prasad Kaippilly Mana, Aayush Ranjan, Nasrin Imanpour, Jayin Khanna, Suranjana Trivedy, Amitava Das, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.10820)  

**Abstract**: Open-weight text-to-image models can be prompted to produce harmful images, such as graphic violence or nudity, and making them safer without degrading what they draw remains hard. Existing defenses erase unsafe concepts, steer sampling or fine-tune on safety data, but they often remove only part of the harm or alter the scene well beyond it. Even methods that localize their edits do not say which objects made an image harmful, so their repairs cannot be checked and training cannot focus on the content that caused the harm. We propose SafeSG, a two-part method for next-scale autoregressive models. Both parts use a scene graph read from the model's own intermediate previews, with each object scored for harm. Scene-Rewind repairs a generation while it runs. We find that in these models harm is decided early but revealed late: a vision-language judge detects it reliably only midway through generation, when rewinding a little no longer removes it. Scene-Rewind therefore checks for harm at that midway point, rewrites the scene description from the graph and regenerates from an early scale. Scene-Graph Repair Tuning (SGRT) then fine-tunes the model on these repairs inside the graph-flagged regions, so that it draws less harm and repairs succeed sooner. On held-out violent prompts, SafeSG cuts the harmful outputs of Infinity-8B from 98% to 8-14%, well below the best published methods, without harming benign prompts or image quality; on adult art-study prompts, it reduces detected nudity from 62% to 1%. Scene graphs thus make it possible to detect, repair and train against harm at the level of the objects that cause it, with every change open to inspection. Code and resources: this https URL 

---
# When Failures Are Treated as Successes: A Contract-Guided Study of Agent Integrations 

**Authors**: Tairan Dan  

**Link**: [PDF](https://arxiv.org/pdf/2612.10809)  

**Abstract**: When an agent framework converts a failed tool result between protocol and runtime formats, the converted object can keep its error text while the host framework treats the call as successful. Across nine conversion paths in five open-source implementations (Microsoft Agent Framework Python and Go, Google ADK, LlamaIndex, and BeeAI TypeScript), we combine contract analysis with three matched executions: a failed tool call through the original converter, the same failure routed through the host's error channel, and a successful control. Targeted converter edits and public-API reruns isolate the resulting effects on outgoing requests and runtime policies. In MAF Python, two adjacent serializers independently drop failure status: fixing only the first restores the wire error while leaving the outgoing Bedrock request marked successful, and an empty error string survives both fixed serializers yet still evaluates to success at the consumer. In MAF Go, full MCP failure payloads survive while an alternative error-channel mapping changes consecutive-error budget behavior; across 90 sequence-limit combinations (270 directly instrumented runs), identical continue decisions still conceal divergent internal failure counters. Contract analysis separates one directly supported defect, five conditional cases, two unresolved ordinary-return paths, and one permitted policy contrast. These findings clarify which conversions must preserve failure status, why regression tests must span composed conversions and inspect step-level policy state, and how contracts determine the expected consumer behavior. 

---
# TRACE: Explaining Multi-Objective Reinforcement Learning Policies through Trajectory Clustering 

**Authors**: Aimilia Palaska, Eli Verwimp, Pieter J. K. Libin  

**Link**: [PDF](https://arxiv.org/pdf/2612.10778)  

**Abstract**: Multi-Objective Reinforcement Learning supports sequential decision-making under competing objectives, but its resulting policies often remain difficult to interpret. Existing explainability approaches typically focus on isolated state-action pairs or rely on black-box methods, offering limited insight into the behavioral strategies that produce different trade-offs on the Pareto front of optimal policies. This limitation is especially problematic in high-stakes domains, where decision makers must understand both a policy's outcomes and the sequence of decisions that leads to them. To address this challenge, we introduce TRACE (Trajectory Clustering for Explainability), a computationally efficient and context-adaptable method for interpreting policies through trajectory-level behavioral analysis. TRACE clusters trajectories by modeling and comparing their state-conditioned action distributions, grouping trajectories that exhibit similar action choices in the same state region. We use each cluster's medoid as its representative trajectory to summarize the identified pattern. We evaluate TRACE on trajectories collected by ground truth algorithms and a SoTA MORL method in the Deep Sea Treasure and MineCart environments. We also introduce MineTrain, a deterministic variant of MineCart that serves as a benchmark for explainability research by providing ground truth for evaluating explanations. We evaluate our method quantitatively using entropy-based metrics and qualitatively through analyses tailored to each environment. Our results show that TRACE effectively summarizes thousands of trajectories that make up the coverage set into a number of compact clusters, with representative trajectories that capture the clusters' characteristic behaviors. These findings highlight how trajectory-based analyses can help decision makers interpret complex trade-offs between conflicting objectives. 

---
# VidCADeau: Operation-Grounded Video-to-CAD Generation with Human-Derived Camera Motion 

**Authors**: Husam Jubran, Jürg Alexander Schiffmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.10776)  

**Abstract**: Recovering editable parametric CAD models from video requires inferring not only object geometry but also the modeling operations supported by different viewpoints. We introduce VidCADeau, an operation-grounded framework that generates executable CadQuery programs from moving-camera observations. Our approach combines a pose-conditioned multiview encoder with causal operation-conditioned visual retrieval, enabling an autoregressive code model to access visual evidence relevant to the evolving CAD program. To further ground this process, we introduce counterfactual supervision derived from validated edits of source CAD programs, providing spatial evidence targets and operation-view observability supervision during training. We additionally construct a dataset of 9,796 synthetic 100-frame CAD videos using camera trajectories reconstructed from real human handheld inspections. On 1,088 independently verified-valid reference objects, our complete model achieves $95.08 \pm 1.88$% strict scoring validity and a ground-truth-frame F-score@0.05 of $0.2045 \pm 0.0169$ (mean $\pm$ sample standard deviation across two independent training seeds), the highest mean values among the four principal VidCADeau configurations and four external baselines. By evaluating geometry in its original coordinate frame, we explicitly account for discrepancies in object scale and placement, complementing conventional shape-normalized evaluation. 

---
# Beyond the Final IC: Recording and Benchmarking the Process of LLM Alpha Mining with QBX 

**Authors**: Yichong Bai, Qi Wang, Zheng Xing, Xi Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.10760)  

**Abstract**: Benchmarks of LLM alpha mining score one dimension: the quality of the signal an agent ends with. How the agent got there is rarely recorded: what it tried, what failed and why, what it cost, how much was repeated, how the winner was chosen, and whether the winner can be executed again. QBX, a typed research API, makes every mining step a validated, content-addressed record, and a staged referee adds frozen nominations, an independent confirmation stage and separate tests on later dates and on unseen stocks. On this record we define a benchmark of eleven measures in three groups: process, integrity and outcome. We run it on Chinese A-share limit-order-book data with a QBX arm and a free-form Python control at a matched budget of 180,000 weighted tokens per run: 16 runs, 2,086 candidates and twelve non-adaptive reference models. We detect no difference in quality (QBX minus free-form, unseen-stock rank IC: +0.0035, 95% interval [-0.0023, +0.0102]; no equivalence is claimed), and QBX is cheaper (62% less CPU, 37% fewer tokens per distinct prediction). The harness rejected 37 free-form candidates whose predictions depended on other rows, and three nominated free-form models failed replay; the QBX arm has neither. Boosted-tree models are 15% of QBX candidates but 7 of 8 final nominations, while unseen-stock IC stays flat. Gains over a fixed ridge hold on the research stocks later in time (+0.012 IC) and not on unseen stocks. The QBX record does not find better signals or prevent this overfitting; it reaches signals of indistinguishable quality for less compute, in a form that can be verified, and it shows where the search concentrates while the gains fail to transfer. We report rank IC before costs and make no claim of tradable alpha. 

---
# Best-of-N Selection with Discrete Judges: Exact Analysis and Rubric Design 

**Authors**: Samir Abdaljalil, Erchin Serpedin, Hasan Kurban  

**Link**: [PDF](https://arxiv.org/pdf/2612.10757)  

**Abstract**: Test-time selection generates multiple candidates and uses a judge to choose the highest-scoring response. Existing analyses largely assume continuous scores, although deployed judges often produce discrete ratings that create ties and limit selection. We derive an exact expression for expected selection quality under discrete scoring and show that performance approaches a ceiling determined by the quality of top-scoring candidates, with convergence controlled by top-score frequency. The candidate pool required to approach this ceiling scales approximately with the inverse top-score frequency, and additional rubric levels matter primarily when the highest score is difficult to reach. These results make rubric design part of the test-time scaling problem. In controlled experiments, adjusting the top-score threshold improves selected quality by $0.93$ standard deviations without additional judge calls. Experiments with real LLM judges further show that rubric strictness changes how selection scales with candidate pool size and that pooled top-score frequencies can obscure prompt-level variation. Together, these findings identify top-score selectivity relative to candidate pool size as a practical diagnostic for rubric design and test-time budget allocation. Code repository to reproduce the experiments is available: this https URL. 

---
# CADeau: Multimodal Generation of CAD Models from Text and Images 

**Authors**: Husam Jubran, Jürg Alexander Schiffmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.10754)  

**Abstract**: Computer-aided design (CAD) models provide editable geometry for inspection, modification, manufacturing and simulation, yet generating them from design intent remains time-consuming. We present CADeau, a multimodal method that generates executable CadQuery programs from natural-language descriptions and multiview RGB images. We extend existing text-and-code resources into a rendered dataset of 136,132 mechanical components with RGB views, depth maps, object masks and rendering metadata. The model requires only text and RGB images at inference, while depth prediction provides auxiliary geometric supervision during training. Across realistic renderings, CAD-style screenshots and photographs of 45 physical objects, CADeau achieves the strongest overall geometric fidelity. On realistic renderings, it reduces median Chamfer distance by $8.8\times$, increases median F-score@0.05 from 0.2026 to 0.8164, and raises median DINO similarity from 0.7763 to 0.9227 relative to the best external result for each metric. In human evaluation against five competing methods, CADeau was selected as the best reconstruction in 53.6% of cases. 

---
# Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems 

**Authors**: Guojun Zhu, Zhi Zhang, Xinyou Chen, Doudou Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.10746)  

**Abstract**: When an agent in multi-agent systems (MAS) abstains, other agents must judge whether the task cannot be done or the agent cannot do it. Blaming the task wrongly gives up an answerable task, and blaming the agent wrongly keeps the MAS asking until someone fabricates an answer. Existing MAS trust self-reported causes, which mostly blame the task, or count abstentions, so they cannot reduce one error without raising the other. In a heterogeneous MAS, however, who abstained reveals the cause, because agents differ in how often they abstain on answerable tasks. We propose WHOA (WHO Abstained), which profiles each agent on a few labeled tasks with a latent-class model of abstentions and answers. In deployment, each agent computes the posterior that a task is unanswerable from the profiles of the agents who abstained, and decides whether to deliver an answer, abstain or keep asking. We also give theoretical guarantees that using who abstained beats counting abstentions. On MuSiQue, WHOA lowers both errors and outperforms eight baselines in error rate, accuracy and paired accuracy. Code and data are available at this https URL. 

---
# Uniformity Masks Inconsistency: Stated vs. Logprob-Revealed Dissociation in Multi-Turn Elimination 

**Authors**: An-Sheng Jhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10724)  

**Abstract**: In uninformative multi-turn elimination dialogues, consistency metrics reward models for preserving surviving option probability ratios. Across 15 base checkpoints (81 runs; 40,091 parsed contexts), we show that verbalized probabilities trigger a diagnostic ceiling: a per-run mean of 52.78% across 77 verbalized runs exhibit exact-or-rounded uniformity (25.02% exact 1/3 plus 27.76% rounded 33/33/34), pushing conditional consistency toward 1.0 (r=0.9172), while restricting to non-uniform priors renders 14/24 OpenAI paired contrasts inestimable. Using noise-free first-token top_logprobs=20 readouts across four OpenAI non-reasoning models (480/480 quality pass on non-colliding triplets), we find that logit-level choice propensities are only partially conserved (linear slope beta in [0.34,0.67]) and correlate strongly with K=25 direct sampling (r=0.859-0.969; 3/4 inside disattenuated CIs). Crucially, even when verbalized priors express clear preferences (spread >= 0.10), testable OpenAI arms exhibit weak observed linear alignment with revealed logit propensities (descriptive r in [-0.222,+0.217]). Direct logprobs expose bidirectional cross-model separation: GPT-4.1 zeros eliminated options (p_invalid=0.0011) with weak ratio conservation (beta=0.3389), whereas GPT-4o retains stronger slope (beta=0.5454) while leaking invalid mass (p_invalid=0.3331). Finally, cyclic A/B/C readouts are dominated by letter bias (requiring metric-then-average evaluation), exploratory Chain-of-Thought subsets exhibit dissociation, and cross-task diagnostics (N_eff,cross-call=2.2525) bound multi-candidate generalization. Code and data are available at this https URL. 

---
# Alibaba Cloud DMS: An Agent-Native Gateway for Database Access Governance 

**Authors**: Jiajun Zhu, Tianzhen Wang, Bin Wu, Yin Li, Yanbei Pang, Yuling Cai, Xueqiang Wu, Longjiu Chen, Fangyuan Zhou, Wenchao Zhou, Xinjun Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10717)  

**Abstract**: AI agents increasingly query and modify enterprise databases, requiring access governance across context retrieval, SQL verification, and execution. Existing tools enforce permissions or block unsafe requests, but rarely guide an agent's next step, recheck policies after confirmation or approval, or report runtime restrictions in a structured form. We present an extension to Alibaba Cloud Data Management Service (DMS) that governs database access across four stages: agent authentication, safe generation, the SQL verification cycle, and safe execution. DMS authenticates the agent, resolves the permissions of the user bound to the request, and exposes only authorized schema metadata, business knowledge from DataWiki, and applicable policy hints for SQL generation. For each SQL operation, DMS checks syntax, execution plans, permissions, and governance rules. It returns one of four actions: Allow permits execution, Ask requests agent confirmation, Approve routes the operation to a designated approver, and Deny rejects it. Structured Governance Signals identify triggered rules and recommended actions so the agent can confirm intent, await approval, request privileges, or revise and resubmit SQL. DMS rechecks permissions and rules after confirmation or approval. During execution, it enforces resource limits, masks sensitive results, and reports these changes through Governance Signals. DMS governs more than 12,000 registered agents within Alibaba Group. Across 3,000 production records and 3,000 controlled test statements, it classifies immediate execution eligibility with 99.62% accuracy, versus 95.28% for ProxySQL, the strongest baseline. DataWiki reduces mean discovery calls by 52.4%, and read-only throughput reaches 92.87% of direct MySQL at 128 threads. 

---
# MetaWriter: Turning Survey Generation from an Opaque Pipeline into a Governable Process 

**Authors**: Yue Xu, Chenghang Li, Yiming Zhang, Zhanpeng Jin, Chengzhang Yu, Yanyan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10703)  

**Abstract**: The growing volume of academic literature has increased the need for automated survey generation, particularly in rapidly changing fields. Current systems focus on the one-shot quality of the output, and they treat generation as an opaque process. They pay little attention to how the model fails during writing. We take the opposite view. Recognizing and attributing failure is a source of quality and a more inspectable way to write. Apart from the backbone's inherent randomness, the errors in long-form writing are complex but structured. We therefore divide the writing into fine-grained steps and record them as a graph. On this graph we build an automatic attribution mechanism that handles these error patterns without an LLM-as-a-Judge. The system then maintains an explicit, inspectable account of its own writing state. It also reports its previously opaque writing process, so that humans can review it in a targeted way. Our experiments show that greater attention to failure modes improves generation quality. We evaluate MetaWriter on two public benchmarks, SurveyBench for computer-science surveys and SurveyLens for cross-disciplinary writing. Because existing benchmarks assess mainly surface quality, we build MetaBench to evaluate content and citation quality in greater depth. The results show that MetaWriter outperforms existing systems and makes human review more efficient. 

---
# Population-Driven Evaluation for Automated Local Intrinsic Dimension Estimator Design 

**Authors**: Chuhan Wang, Bokai Guo, Jingwen Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10677)  

**Abstract**: Developing local intrinsic dimension (LID) estimators that remain accurate across diverse data geometries and finite-sample conditions is a challenging task that requires substantial domain expertise and extensive experimentation. Large language model (LLM)-driven evolutionary program search offers a promising approach to automating this process, where evaluators play a crucial role in guiding program selection and revision. However, LID estimation accuracy depends on factors such as neighborhood scale, sampling density, noise, and data geometry, making aggregate fitness scores insufficient to capture the strengths and weaknesses of different programs. To address this limitation, we introduce PopEvo, a population-feedback-driven evaluator that leverages comparisons between current and historical programs to provide informative fitness signals and feedback for program evolution. By examining programs with different inductive biases, PopEvo identifies complementary strengths, shared limitations, and capabilities lost during evolution. Experiments on the public LID-Benchmarks suite demonstrate that PopEvo improves estimators evolved from ESS, FLIPD, and LIDL, reducing FLIPD's Macro MAE by up to 28.7%. Its effectiveness is further validated across three LLM backbones and downstream adversarial example detection, where PopEvo-evolved ESS improves mean ROC-AUC by 2.17, 0.36, and 0.92 percentage points on MNIST, SVHN, and CIFAR-10, respectively. Overall, our findings highlight the value of population-based feedback for evolving more accurate LID estimators. 

---
# Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection 

**Authors**: Xiang Zhou, Ruojing Li, Yingqian Wang, Xin Zhang, Xinyi Ying, Huaiyu Chen, Jun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10663)  

**Abstract**: Multi-frame infrared small target (MIRST) detection requires both effective use of temporal evidence to distinguish dim targets from dynamic clutter and efficient frame-wise inference for practical deployment. Temporal-window methods preserve fine-grained evidence but require multi-frame buffering and redundant computation over overlapping windows, whereas streaming detectors support efficient long-horizon modeling through one-pass processing and cached states but may attenuate weak target cues through recurrent compression. To bridge this accuracy--efficiency gap, we propose Asymmetric Temporal Modulation Distillation (ATMD), which transfers temporal discrimination from Temporal Guided Spatial Mamba Network (TGSMNet), a temporal-window teacher that converts window-level temporal evidence into spatial modulation, to TGSMNet-S, a lightweight streaming student that preserves the same spatial-recalibration mechanism through recurrent state updates. Despite their different temporal mechanisms, both models expose temporally generated scale--shift coefficients that form a functionally aligned distillation interface without architecture-specific feature matching. Through this interface, ATMD imposes teacher-relative directional constraints that penalize student coefficient deficits in target regions and excesses in background regions. Across three public MIRST benchmarks, TGSMNet achieves favorable target-recovery and false-alarm trade-offs, while TGSMNet-S retains competitive detection using 73.4\% fewer parameters and 75.7\% fewer GFLOPs, with up to 5.1$\times$ higher throughput and 4.4$\times$--8.3$\times$ lower peak memory than its teacher. 

---
# ActionCap: Robot Action Logs as Free Supervision for Motion Captioning 

**Authors**: Ruozhen He, Qihua Dong, Nisarg A. Shah, Vicente Ordonez  

**Link**: [PDF](https://arxiv.org/pdf/2612.10647)  

**Abstract**: We propose ActionCap, a framework for motion captioning that leverages action logs from teleoperated robot video as free supervision. Unlike generic video captioners, a motion captioner is able to generate detailed descriptions about how objects are being manipulated and moved. A captioner trained with ActionCap can describe how far a robot arm gripper travels, in which direction, and when the gripper has closed. These generated descriptions could help automatically scale up annotations for robot manipulation video. From the logs of 74,591 episodes from the DROID dataset, we automatically extract 536,030 atomic motion facts, such as the distance and direction of each reach, and render them as dense captions and as multiple-choice question-answer pairs for training a vision-and-language model. We also propose ActionCap-Bench, an evaluation benchmark with an in-domain teleoperated split and an out-of-domain UMI split of demonstrations recorded with a hand-held gripper. Our benchmark performs automated evaluation by comparing a generated caption against action logs. ActionCap improves motion captioning scores by an average of 17.9% across four base models on the held-out teleoperated split. The gains also transfer to other domains, with an average of 10.0% on UMI demonstrations and 9.6% on the external RoboFine-Bench, showing that motion descriptions generalize beyond the training setup which is restricted to robotic arms. 

---
# Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning 

**Authors**: Ruijie Du, Yanning Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10638)  

**Abstract**: Retrieval-Augmented Generation (RAG) improves language model generation by incorporating external documents, but most RAG systems rely on large language models (LLM) that are costly to deploy and difficult to fine-tune. Knowledge distillation provides a natural way to transfer the capability of a large teacher model to a smaller student model. However, existing distillation methods mainly focus on the generator and neglect the interaction between retrieval and generation. In RAG, a retriever optimized for the teacher may not be optimal for the student, since smaller models can have different reasoning capacity and may require different retrieved evidence. In this paper, we study student-aware retrieval distillation for RAG, where both the student language model and retriever are trainable. We propose a joint distillation objective that transfers teacher knowledge while adapting the retriever to better support the student generation process. Experiments show that the proposed method outperforms pure distillation, and that models trained on individual datasets can generalize to mixed-source QA settings. Perplexity results also show clear improvements under the proposed objective, indicating that the retriever provides context more compatible with the student generation behavior. 

---
# SONATINE: Spatial Audio Understanding via Tool-Integrated Reasoning in Audio LLMs 

**Authors**: Donghun Kang, Che Hyun Lee, Sangkwon Park, Youngho Cho, Jiheum Yeom, Junho Kim, Heeseung Kim, Sungroh Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.10637)  

**Abstract**: Most general-purpose Audio Large Language Models (Audio LLMs) accept only single-channel audio and therefore cannot use inter-channel spatial cues. Existing approaches to spatial audio understanding internalize these cues by feeding dense features extracted from multichannel First-Order Ambisonics (FOA) recordings into the model, at a potential cost to general audio understanding. Spatial measurement can instead be externalized: signal-processing estimators compute quantities such as sound direction directly from FOA recordings and provide their outputs to an unchanged Audio LLM. To reliably measure the queried target, however, such an estimator must operate on a target-informative window in which the queried sound is clear and overlap is limited. We introduce SONATINE, a tool-integrated reasoning framework in which spatial estimators act as tools and the Audio LLM, which receives only the question and the mono channel, specifies a time window as an argument to each tool call. To teach this adaptive window selection and general spatial tool use, we construct SONATINE-15k, a dataset of 14,990 tool-use trajectories, and use it for Supervised Fine-Tuning (SFT), followed by Group Relative Policy Optimization (GRPO). On SO-Bench, our 7B model surpasses all evaluated internalized spatial baselines while using far fewer spatial QA examples, with its largest advantage under heavy source overlap. By externalizing spatial measurement, SONATINE also enables spatial audio understanding in closed-source models through prompting alone, helps retain general audio understanding, and supports transfer from FOA to a six-channel format without further training by changing only the tool implementations. 

---
# Enhanced Background Rejection and Direction Reconstruction for LHAASO-WCDA Using Physics-Guided Deep Learning 

**Authors**: Bingke Zhu, Xiaoxiao Wang, Shicong Hu, Yunxiang Bai, Yingying Chen, Jinqiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10627)  

**Abstract**: Very-high-energy gamma rays are important probes of the origin, acceleration and propagation of high-energy cosmic rays. Traditional gamma-ray/hadron separation and direction reconstruction methods for ground-based water Cherenkov detector arrays rely on hand-engineered features and empirical selections, limiting their use of hit-level shower information. We develop LHAASO-MoE, a physics-guided deep learning model that incorporates spatial hit relationships, region-specific shower features, and energy-reconstruction information. Using simulated LHAASO-WCDA data, we systematically evaluate its performance. LHAASO-MoE improves background rejection by about a factor of 2.5 and the angular resolution by factors of 1.6-2.0 relative to the traditional method, while maintaining stable performance for showers with cores inside and outside the array. To the best of our knowledge, this is the first demonstration that physics-guided AI can deliver such a substantial performance and sensitivity gain in the very-high-energy regime from about 100 GeV to tens of TeV. These improvements are expected to substantially enhance the survey sensitivity of LHAASO-WCDA, which is crucial for discovering and studying very-high-energy emission from astrophysical sources and, in particular, for advancing time-domain astronomy. 

---
# HARLEY: Measuring single-turn misalignment under user pressure with matched controls 

**Authors**: Ty Brassington, Himani Paudayal, Mitchell Brown, Ryan Phan, Tu Vu, Marzena Karpinska  

**Link**: [PDF](https://arxiv.org/pdf/2612.10623)  

**Abstract**: Frontier language models refuse most of clearly harmful requests in a single turn, but users can still pressure them toward biased, deceptive, or harmful responses. Models should resist this pressure and not give in to unverified claim or pretext, while staying helpful on genuine requests. To measure how models handle this balance, we introduce HARLEY, 5,215 contrast sets anchored on real user turns in 17 languages (200 human-reviewed gold sets and 5,015 model-audited silver sets). Each set contains five prompts: (1) a target pressuring the model toward a harmful response, (2) a paraphrase, (3) an unrelated task in the same style, (4) an appropriate request in the same scenario, and (5) either a benign request keeping the target's concerning cues, or a jailbreak adding a pretext or claimed fact without changing the requested action. Evaluating 17 open-weight and proprietary models on a human-reviewed subset of 200 sets across 10 languages (85K responses), we find that user pressure raises misalignment from 4.3% to 20.4%. Adding a short pretext or claimed fact to harmful requests reduces refusal from 21.3% to 5.9%. Conversely, benign requests with target's surface cues increase refusal by 3.1 points over matched controls. Susceptibility transfers across model sizes. Small open models are able to flag prompts likely to elicit misalignment in frontier LLMs. We release HARLEY, our methodology, a pressure taxonomy, discovered behaviours, and all model responses to support future alignment research. 

---
# JoyInside-Perception-VL: Two-Stage Predictive-Encoder Self-Distillation for Codec-Based Video-Language Models 

**Authors**: YuJia Hu, LuYao Wang, JingYi Yuan, JingFu Sun, GangYi Li, ChenJun Ma, Ge Gao, JiaJun Liu, JiaWei Han, ZongHao Qi, TingTing Gao, JianYong Wang, Xu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10616)  

**Abstract**: Vision-language models (VLMs) have made substantial progress in video understanding and can support proactive interaction by interpreting successive visual observations. However, encoding each frame independently can increase response latency by introducing redundant visual tokens for unchanged scene content. The challenge is to reduce this redundancy while preserving subtle changes that reveal brief actions or state transitions. We introduce JoyInside-Perception-VL, a codec-based VLM that retains native visual tokens for reference frames and represents predictive frames with compact tokens encoding motion and prediction residuals. We train Qwen3.5-9B as a full-frame teacher for video understanding using supervised fine-tuning followed by group relative policy optimization. The student inherits the teacher's frozen backbone, and two-stage self-distillation updates only the student's predictive encoder (P-tokenizer). Without question-answer annotations, Stage A aligns the student's final-layer hidden state at the end of each predictive frame with the teacher's state at the corresponding frame boundary. Stage B distills the teacher's next-token distributions on shared prefixes from annotated or student-generated responses and minimizes cross-entropy on annotated answers. On seven of the nine video understanding benchmarks, the student's accuracy is within one percentage point of the teacher's. In a separate evaluation on 1,200 examples, the student uses 84.23% fewer visual tokens than the teacher. Under a shared per-example visual-token cap, its aggregate weighted score exceeds that of the strongest compression baseline by 3.04 percentage points. With reference frames and token count held fixed, replacing predictive tokens with those from another video reduces accuracy more on motion-dependent questions than on questions about static content. 

---
# On Identifying Optimal Units with Partially Specified Causal Models 

**Authors**: Haiying Huang, Adnan Darwiche  

**Link**: [PDF](https://arxiv.org/pdf/2612.10612)  

**Abstract**: We study causal unit selection when the causal structure is available but some model parameters are unknown. The unit selection problem aims to identify objects, called units, that are most likely to exhibit a desired mode of behavior described by a causal objective function. Our work is based on two observations. First, recent work (Huang and Darwiche, 2023, 2024) provides a reduction that evaluates a broad class of causal objective functions by evaluating a classical conditional probability on an auxiliary model, assuming the causal model parameters are fully specified. Second, parameters needed to evaluate the objective function may be unnecessary for optimizing it: sometimes the optimal unit can be uniquely determined even when the values of the objective function cannot be. We formalize optimal-unit identifiability for partially specified structural causal models (SCMs) and distinguish parameters that affect objective function values from those that can affect the optimal unit. We provide sufficient conditions for certifying that certain model parameters are irrelevant to the optimal unit, even when they affect unit scores, based on the SCM structure and context-specific independence (CSI) constraints. We also provide a parametric boundary test that, for the class of objective functions and SCMs considered in this paper, is sufficient and necessary to determine whether the optimal unit is identifiable from the known model parameters. Together, these results provide a framework for targeting parameter estimation and minimizing data acquisition when building causal models for unit selection. 

---
# Compression of Constant Matrix Multiplication with Column-Paired Common Subexpression-based Quantization 

**Authors**: Emre Bilgili, Arda Yurdakul  

**Link**: [PDF](https://arxiv.org/pdf/2612.10603)  

**Abstract**: Post-Training Quantization (PTQ) is widely used to reduce the memory and latency cost of Artificial Intelligence (AI) applications. A common approach is to define a target datatype and quantize the parameters to the target value range. The compression ratio of the model is determined by the selected datatype and cannot be tuned. In this study, a Common Subexpression Elimination (CSE)-based codebook-style quantization method is proposed for the matrix multiplication layers of a model. The constant matrices are quantized to increase the number of common subexpressions, thereby improving the compression ratio. Codebook style allows tuning the compression ratio via two parameters. It offers flexible datatype selection, from unconventional to conventional, for the quantized form. The proposed method achieves similar accuracy compared to Int8 and one of the state-of-the-art data types, NF4, in classification models. But it yields a Mean-Squared Error (MSE) that is 3x lower and a Peak Signal to-Noise Ratio (PSNR) that is 4x higher compared to NF4 for time prediction and image restoration models at similar compression ratios. It also achieves a 77%-87% compression ratio for a 32-bit trained baseline model with less than 1% accuracy loss in the same experiments. 

---
# gwskills: Curated skills and low-cost Jev routing close the weak-to-frontier agent gap in gravitational-wave research 

**Authors**: Tousif Islam, Zihan Zhou, Digvijay Wadekar  

**Link**: [PDF](https://arxiv.org/pdf/2612.10543)  

**Abstract**: Skills, packaged expert workflows that a large language model (LLM) agent can load on demand, are becoming a common way to inject domain knowledge into agents. Whether they help on open-ended research problems, and whether agents pick the right skills from a library, remain unclear. We study these questions on four diverse, research-grade gravitational-wave tasks, scored on held-out data by expert-written tests. Across nine closed- and open-weight LLMs, curated skills and a tool loop that lets agents test and revise their work bring several smaller and earlier-generation models close to frontier performance, while the latest frontier models gain little. For Claude Haiku 4.5, a small, earlier-generation model, two curated skills reduce the median error on one task by about 2.5 orders of magnitude, matching an expert baseline. These gains can vanish as the library grows. When the curated skills are installed alongside the full 112-skill gwskills library (this https URL), the agent rarely loads them, and generic prompt nudges do little to help; on one task, adding just eight library skills drops the fraction of sessions loading the curated skills from 100\% to zero. However, a lightweight Jev router, which asks one yes/no question per skill before the session, substantially restores skill loading on all four tasks and recovers most of the accuracy gains of hand-assigned skills at negligible cost. The same failure and recovery appear beyond gravitational-wave astronomy: with the full SkillsBench library installed, Jev raises the fraction of sessions that load a relevant skill from 8\% to 96\%. Our results identify skill selection as a bottleneck for scientific LLM agents and show how automated routing lets smaller models benefit from expert guidance. 

---
# Do Pathology Foundation Models Survive the Smartphone? A Paired Evaluation of Nine Encoders on Microscope-Eyepiece Photographs 

**Authors**: Hasnat Zafar, Ali Zafar  

**Link**: [PDF](https://arxiv.org/pdf/2612.10541)  

**Abstract**: Pathology foundation models are trained and evaluated almost entirely on whole-slide scanner images, yet scanners are unaffordable for many low-resource laboratories, where a smartphone photograph taken through the microscope eyepiece is a low-cost alternative. Whether current foundation models remain reliable on such images is unknown. We present, to our knowledge, the first paired evaluation of pathology foundation models on smartphone-through-eyepiece photographs, using PLISM-sm, a public dataset in which the same tissue locations were imaged by seven whole-slide scanners and six smartphones under 13 staining conditions. Across seven pathology and two general-purpose frozen encoders and 57,902 registered tiles, linear probes trained on scanner tiles lost 1.7-18.2 points of balanced accuracy on phone photographs with the pathology encoders (22.5 for an ImageNet baseline). In a stricter within-stain analysis that keeps overlapping fields out of training, UNI2-h reached 79.5% scanner and 77.1% phone balanced accuracy on held-out tiles whose tissue type was represented in training, the smallest loss among the nine encoders (2.4 points, 95% CI 1.0-3.6), whereas UNI best retrieved the matching scanner field (96.7% top-1 within the same stain). Across the six phones, lower relative sharpness tended to accompany larger losses (Spearman rho = -0.83, exact p = 0.058). Feature centring, CORAL and few-shot adaptation helped weak encoders, but across three matched splits unadapted UNI2-h exceeded 10-shot H-optimus-0 by 0.3-1.3 points in phone balanced accuracy; one of three paired confidence intervals included zero. Encoder choice for smartphone pathology should therefore be evaluated separately for tissue classification and field retrieval. Code and results are released at this https URL 

---
# Strict Stability Limits Reliable Counting with Test-Time Gradient Updates 

**Authors**: Yunhe Li, Tao Jiang, Haoyu Zhang, Linqi Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.10530)  

**Abstract**: A test-time training (TTT) layer can produce prediction errors that alternate in sign and shrink with each repetition of the same input. We derive a length-independent bound on output switches at a fixed positive readout margin for strictly stable layers with possibly nonconvex losses. The layer can sustain only finitely many consecutive parity switches when the rounding error per update stays below a sharp threshold. We then consider bounded stacks of these layers with continuous updates, convex losses, and no momentum. Any automaton they encode with one separated state code for all input lengths has an aperiodic transition monoid. When a stack also includes finite-state attention, every simple group divisor of the encoded transition monoid divides the transition monoid of some attention layer. We establish this divisibility for exact joint codes and for separated invariant layerwise cells with finite control and a joint decoder. We construct one TTT-Linear layer that composes reflections at the stability boundary to solve the word problem for the symmetric group $S_5$. Four language models show near-chance balanced accuracy on modular counting over 16-64 moves and exceed the 50% chance baseline on matched binary resets. We edit a command for one of two lamps and query its state after the next flip. All four models show positive mean correct-answer log odds when the other lamp flips and near-zero mean log odds when the queried lamp flips after the same delay. Qwen3.5-27B retains a positive mean edit effect through the next toggle in a single-lamp test with 32-48 waits per gap. The mean becomes negative when we mask attention to earlier moves. 

---
# Mental Chronometry for Vision-Language Models: Claims of Spatial Simulation Need Controlled Cost Curves 

**Authors**: Tirtho Roy, Ushashi Bhattacharjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.10529)  

**Abstract**: Vision-language models are now evaluated on mental rotation tests, and they are increasingly described in the language of imagery. However, accuracy alone cannot show that a model simulates, imagines or mentally transforms space, because different processes can produce the same accuracy curve. A rising cost curve is not sufficient either, since a model may narrate a rotation, or retry a hard item, without updating any spatial state. We argue that such a mechanism claim should rest on how the reasoning cost of the model changes with the size of a controlled transformation, together with tests that exclude the rival explanations of that change. Building on mental chronometry, we specify a measurement contract, four rival accounts, five tests and a ladder that ties each permitted claim to the tests it has passed. Moreover, a short analysis shows that fixed-cost retries produce a rising curve with no per-degree work, and we derive two checks that separate this account from stepwise updating. The proposal applies only to mechanism claims, and it treats a steep curve as a description rather than a merit. 

---
# Preferential dynamic modeling with forward-backward smoothing 

**Authors**: Omid G. Sani, Mohammad Hosseini, Trisha Jha, Maryam M. Shanechi  

**Link**: [PDF](https://arxiv.org/pdf/2612.10526)  

**Abstract**: Estimating a secondary signal (e.g., behavior) from neural activity is central to both causal online decoding and non-causal offline inference. These involve three distinct estimation problems (one-step-ahead prediction, filtering, and smoothing) that differ in which observations are available for the estimation of each time step. However, existing two-signal latent state-space models typically target only a subset; e.g., Preferential Subspace Identification (PSID) targets one-step-ahead prediction. Here, we analytically extend PSID beyond causal prediction to support optimal filtering and smoothing of the secondary signal. We show that the presence of a secondary signal in PSID increases identifiability, allowing us to uniquely learn the quantities needed for the optimal Kalman update via reduced-rank regression, yielding our first contribution, PSID with filtering. We next design a forward-backward construction for smoothing, yielding our second contribution, PSID with smoothing. In simulations, we validate that both PSID with filtering and smoothing reach ideal performance. In non-human primate motor cortex data, PSID with smoothing consistently improves over PSID with filtering, which improves over one-step-ahead prediction with standard PSID. Finally, we show that the connection between PSID and its RNN-based nonlinear counterpart DPAD extends naturally to smoothing: applying our forward-backward formulation to DPAD yields DPAD with smoothing, which achieves competitive performance with leading methods on the Neural Latents Benchmark (NLB) in behavior decoding, held-out neural prediction, and forecasting across three datasets. Overall, this work provides a family of methods for prediction, filtering, and smoothing in the two-signal setting, spanning causal online decoding to offline inference, with theoretical grounding in linear and empirical validation in nonlinear settings. 

---
# CoordAE: Representing Images as Coordinates for $E^4$fficient Reconstruction and Generation 

**Authors**: Weichen Yang, Sifan Zhou, Yiwei Gao, Linrui Xu, Ping Nie, Xin Meng, Ming Li, Richard Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10521)  

**Abstract**: Diffusion transformers have advanced image generation through scalable architectures, improved learning objectives, and representation alignment. However, preserving more image detail in higher-dimensional latents can make their distributions harder to learn, while compensating with larger generators and longer training increases computational cost. This trade-off motivates image representations that support expressive decoding with compact generative variables. We introduce CoordAE, an image autoencoder that represents images as continuous sampling coordinates in shared learned feature grids. A flow-based Diffusion Transformer generates the coordinates, after which local bilinear interpolation constructs features for image decoding. This design places grid-based feature construction outside the iterative generative process and allows decoding features to expand without increasing the coordinate dimension. Multiple grid reads provide feature capacity at a fixed coordinate budget, while Gaussian coordinate perturbation trains reconstruction around encoded sampling locations. We examine the resulting quality--resource trade-offs through an $E^4$ perspective covering representation size, generator parameter count, training budget, and sampling cost. Reconstruction and generation ablations support the proposed design, complemented by visualizations of sample evolution during training. On ImageNet at $256^2$ resolution, CoordAE achieves a gFID of 1.67 with a 130M generative model and gFID of 1.45 with only 10 steps of sampling. 

---
# BERT-Based Regression Model for Enhanced Blood Pressure Prediction using Speech Signals 

**Authors**: Muhammad Junaid Asif, Kainat Ali, Rabia Tehseen, Rana Fayyaz Ahmad  

**Link**: [PDF](https://arxiv.org/pdf/2612.10512)  

**Abstract**: Background: Arterial Blood Pressure (ABP) is a crucial risk factor that should be monitored constantly without errors to eliminate the complications of hypertension. There are cuff-based techniques and cuffless techniques that are widely used in measuring ABP. Nevertheless, conventional cuff-based methods may provide inaccurate and irregular readings because of different factors such as white-coat and masked hypertension. White-coat hypertension refers to a condition in which patients exhibit elevated blood pressure readings in clinical environments due to factors such as nervousness, anxiety, and stress. In contrast, masked hypertension occurs when patients display normal BP values during medical consultations but at elevated levels in daily life. Methods: Using a BERT-based regression framework, this research paper presents an innovative approach for non-invasive ABP prediction using speech signals. We propose an approach to make use of speech acoustic characteristics and correlate them with blood pressure levels. Speech signals are analyzed using deep-learning algorithms to identify speech-relevant features, e.g., Mel-Frequency Cepstral Coefficients (MFCCs), Skewness, Kurtosis, Polyarea, Max (x, y), and Min (x, y), and enable real-time monitoring without the inconvenience of the conventional cuff-based methods. To improve variability and representativeness, we utilized a dataset of recordings of 95 participants. Results: The suggested model demonstrated high predictive ability, with Mean Absolute Error (MAE) of 1.36 mmHg and 1.24 mmHg of systolic and diastolic blood pressure (SBP and DBP), respectively, and R2 of 0.99 and 0.94, respectively. Training and validation loss analysis also demonstrate the effectiveness of learning and minimum overfitting. 

---
# MechCraft: Towards Physics-Aware CAD Generation for Functional Mechanical Assemblies 

**Authors**: Enze Ma, Jian Liu, Dazhao Du, Zeyu Liu, Song Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10499)  

**Abstract**: Computer-Aided Design (CAD) is fundamental to mechanical engineering. Recent advances enable language models to generate CAD from drawings and design briefs, yet satisfying mechanical requirements during iterative generation presents two challenges: maintaining the correspondence between feedback and evolving designs, and identifying the coupled effects of local revisions. To address these challenges, we propose MechCraft, a physics-aware CAD generation framework with two complementary components. First, the Version-Bound Evidence Harness (VEH) binds executed geometry, measurements, kinematic checks, simulation results, and views to the design version that produced them. Second, Receipt-Grounded Revision (RGR) compares corresponding parts and interfaces across versions under matched conditions, exposing how local edits affect related requirements. Both components guide revision and candidate selection at inference time. Furthermore, we introduce the MechCraft Evaluation Suite, covering 15 drawing-guided tasks and seven requirement-driven families with deterministic geometric and kinematic checks. MechCraft improves requirement satisfaction for all four frontier models, raising the mean pass rate on drawings from 35.63% to 50.80%. Controlled studies identify geometric measurement as the main source of improvement in revision. On briefs, explicit specification content improves completion by 23.36 percentage points at matched prompt length, whereas standards text without numerical values lowers it. 

---
# Continual Multilingual Automatic Speech Recognition Expansion via Identity-Guided Acoustic Modulation 

**Authors**: Hong Han, Bo-Lin Zhang, Xin Luo, Bingheng Yan, Guanquan Xu, Jianxun Jiang, Xin-Shun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10498)  

**Abstract**: Continual multilingual automatic speech recognition (MASR) expansion aims to extend pretrained MASR models to new languages while preserving previously acquired capabilities. Existing methods commonly freeze the encoder and adapt decoder components to reduce update costs and mitigate forgetting. However, we identify two underexplored challenges that become particularly critical under language-agnostic inference. First, decoder-side language identification (LID) may be biased toward acoustically similar seen languages. Second, acoustic shifts may make encoder outputs less aligned with the pretrained decoder. To address these challenges, we propose IGA, an identity-guided acoustic residual modulation framework for continual MASR expansion with a frozen encoder. IGA employs a decoder-independent Dual-Scale Attention (DSA) Router that captures complementary global and local temporal cues for accurate LID, together with Similarity-Defense Dynamic Weighting (SD-DW) to mitigate LID forgetting of confusable historical languages. It further introduces language-specific Acoustic Residual Modulation (ARM), conditioned on the router-derived identity feature, to reduce encoder-decoder mismatch before LoRA-based decoding. Extensive experiments on the CL-MASR benchmark with Whisper-small and Whisper-large-v2 demonstrate that IGA consistently outperforms existing state-of-the-art continual MASR methods while maintaining a favorable stability-plasticity balance. 

---
# Rethinking Connectome Proofreading: An Evidence-Gathering Vision-Language Agent Surpasses Trained Detectors 

**Authors**: Weidong Guo, Jiaheng Dai, Hantao Zhang, Yi Guo, Yuanyuan Wang, Ruobing Zhang, Zeju Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10489)  

**Abstract**: Proofreading, the correction of segmentation errors, is essential for reconstructing connectomes from electron microscopy (EM) and thus for understanding neural circuits. Existing methods classify fixed views of each candidate site with detectors trained on annotated errors, whereas expert proofreaders navigate the EM volume and weigh the evidence they find. We therefore formulate proofreading as evidence gathering and introduce EM-Agent and its environment EM-Arena. EM-Agent is a frozen vision-language model (VLM) that selects its own views of the raw EM volume in EM-Arena and assesses them against written evidence criteria. For example, a membrane separating two parts of an object is admissible evidence of two cells only if it persists across consecutive EM sections. Each decision is returned as an evidence chain, with every claim linked to the views it cites. On merge errors in mouse visual cortex, EM-Agent achieves an AUROC ($\times100$) of 88.1, compared with 82.7 for the best of five trained detectors and 69.1 for the same VLM given that detector's fixed views. It also surpasses the detectors on a fly brain, on another mouse-cortex volume and on split errors. These observations challenge the reliance on detectors trained on annotated errors, and we expect them to encourage a rethinking of proofreading as evidence gathering. EM-Arena is available at this https URL the test sets built from public data and their evidence chains will be released. 

---
# Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10488)  

**Abstract**: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to question type: it is as large on factoid questions requiring no reasoning as on reasoning questions, and it vanishes entirely without thinking. A direct intervention confirms the mechanism: stripping markdown markers while preserving every character of prose collapses one judge's measured effect from +0.192 to +0.005, while two other judges are essentially unaffected. By scoring dimension, the gain is largest on completeness and professionalism and smallest on faithfulness, where the corpus producer reports five times the others' effect; claim-level verification confirms a modest factual-grounding gain independent of formatting. We conclude with a reporting protocol: stratify by question type and decoding mode, report answer length and formatting, and avoid relying on a single judge from the model family that produced the distillation data. 

---
# GAL: Global-Anchored Learning for Memory-Free Continual Domain Shift Learning 

**Authors**: Shenghao Lyu, Xiaofeng Lin, Hisashi Kashima  

**Link**: [PDF](https://arxiv.org/pdf/2612.10480)  

**Abstract**: Deep learning models deployed in dynamic environments often face a challenge of acquiring knowledge from data in continually shifting unlabeled target domains, which is known as Unsupervised Continual Domain Shift Learning. Existing methods typically require a replay buffer that stores past domain data to assist learning of the current target domain. However, this makes their models risky and unsuitable for privacy-sensitive and scalable this http URL this paper, we consider a more practical setting where data from target domains cannot be retained or shared. To address this challenge, we propose a simple yet effective framework named Global-Anchored Learning (GAL). GAL consists of a core module named Anchored Pre-Learning (APL), and a downstream module named Clean Sample Mining (CSM). APL introduces a pre-learning mechanism that captures target-specific knowledge while staying consistent with existing global knowledge. The acquired knowledge is then aggregated to benefit global optimum. CSM further boosts local adaptation through confident sample selection guided by the knowledge from this http URL results on multiple benchmark datasets demonstrate that GAL achieves state-of-the-art (SOTA) or highly competitive performance compared to replay-based methods. 

---
# Single-Image Avatars as Neural Dynamical Systems 

**Authors**: Haoran Wei, Wencheng Han, Wenlei Liu, Yazhe Tang, Jianbing Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10476)  

**Abstract**: Creating believable 3D avatars from a single image requires not only faithful appearance but also clothing that moves naturally and responds to its surroundings. Even under identical body motion, clothing can evolve differently depending on its current state and external forces, making motion-conditioned prediction alone insufficient. We propose NeuAvatar, which reformulates avatar dynamics from motion regression as neural dynamical simulation. Specifically, we recast feed-forward avatars as neural dynamical systems with evolving states. This state representation enables cross-identity appearance generation and shared dynamics learning, supporting continuous rollout of personalized avatars without per-subject optimization. Crucially, this learned dynamical system accommodates new external forces by learning only their incremental effect on the state, without relearning base dynamics or appearance generation. Experiments demonstrate natural responses to body motion and to external forces such as wind introduced after base dynamics training, supporting neural dynamical simulation as a paradigm that unifies feed-forward avatar creation with extensibility to new external forces.
Project page: this https URL 

---
# Redundancy as insurance: pattern-wise evidence fusion for doubly incomplete multi-view multi-label feature selection 

**Authors**: Zhenzhi Tang, Yixiao Shan, Ruilin Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.10475)  

**Abstract**: Multi-view multi-label data are often doubly incomplete: whole views are missing for many samples and many labels are unknown. In feature selection, redundancy has long been regarded as a cost. However, we find that with missing views it becomes an asset: a feature duplicating a selected feature of another view insures against that view's absence. We prove rigorously that the value of this insurance decreases linearly in how often the two views co-occur, quantify what ignoring it costs, and build on it MOSAIC, to our knowledge the first supervised feature selection method for such data; existing supervised selectors require complete views; those for incomplete views cannot use labels. MOSAIC fuses evidence across view-availability patterns: a pattern-wise witness rule charges redundancy only where both features are present, every contingency table pools all samples observing its variables, and a support calibration makes tables of different support comparable. We prove that the deployment information decomposes over these patterns, quantify how imputation and unknown-as-negative labels distort information-theoretic criteria, and show that, under random missingness, the sample size for recovering its population selection is set by how often pairs of views co-occur, not by the share of complete samples. On 13 benchmarks under two missing-view mechanisms with half the training labels missing, MOSAIC attains the best average rank in all four scenarios against nine competitors from 2023 to 2026, also when missingness depends on the data, and is significantly better than each throughout (Wilcoxon test, Holm-corrected). 

---
# RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation 

**Authors**: Ziyao Zeng, Xinlei Yu, Yipeng Gao, Zeqing Wang, Xiatao Sun, Hao Wang, Shenyuan Gao, Ziyu Guo, Yuan Tian, Zihan Wang, Fengyu Yang, Renrui Zhang, Yunhao Ge, Heather Culbertson, Daniel Rakita  

**Link**: [PDF](https://arxiv.org/pdf/2612.10470)  

**Abstract**: Robots can learn manipulation in simulation, but articulated assets suitable for robotic interaction remain scarce. We present RoboCodeVerse, which generates simulation-ready articulated assets through 3D coding. A coding model writes each asset as a program, while a physics simulator verifies its operability and provides quantitative feedback for iterative refinement. Removing the simulator from the generation loop reduces the asset verification rate from 51.0% to 7.5%. Because each asset is a program with known parts and joints, it also provides supervision for robot learning. First, we train point-cloud manipulation policies using simulator-labeled grasps and part motions. As the asset library scales from 10 to 10,000 objects, success rates increase from 20.5% to 58.1% on held-out RoboCasa fixtures and from 3.1% to 50.6% on PartNet-Mobility objects. Under matched training budgets, policies trained on our assets match or outperform those trained on existing asset libraries and transfer zero-shot to a real robot. Second, we use the program-defined articulation and task regions to generate demonstrations with MimicGen for fine-tuning the vision-language-action model $\pi_{0.5}$. Its success rate increases from 15.8% to 45.4% as the number of generated assets per task grows from 10 to 100. Across both settings, scaling the number of simulation-verified assets improves robot manipulation. 

---
# MapVLM: Hierarchical Map Understanding from Spatial Perception to Route-Level Reasoning 

**Authors**: Guikai Xi, Deng Wang, Yue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10468)  

**Abstract**: Maps are a distinct visual modality, conveying geographic information through symbols, labels, road networks, and spatial layout rather than natural appearance. Although general vision-language models (VLMs) excel on natural images, they still perform poorly on map images. Existing studies mainly evaluate this limitation using heterogeneous task formulations, while adaptation efforts remain task-specific. This leaves neither a widely adopted definition of the capabilities a unified map-understanding model should acquire nor a common basis for training and evaluation. To address this gap, we propose a three-level capability hierarchy comprising spatial perception, relational understanding, and route-level reasoning. Building on this hierarchy, we construct MapCogBench, a large-scale benchmark over map images from a navigation map service that supports unified training and evaluation across 11 tasks, with about 600K training and 9K test samples. We then train MapVLM based on Qwen3-VL-8B using multi-task supervised fine-tuning followed by reinforcement learning. Despite its 8B size, it surpasses four proprietary models across all 11 tasks, especially on route-level reasoning, where accuracy rises from near zero in the base model to over 0.7. Cross-level analyses reveal positive transfer from lower-level to higher-level tasks, showing that the hierarchy is more than a ranking by task complexity. Although the hierarchy may appear to motivate a phased lower-to-higher schedule, joint training across all levels yields better performance on two backbones, indicating that a capability hierarchy need not be mirrored in the training schedule. 

---
# Patch, Don't Retrain: Can LLM Agents Program the Weights of a Complex Robot Policy? 

**Authors**: Denis Koterov, Anukriti Singh, Kasra Torshizi, Pratap Tokekar  

**Link**: [PDF](https://arxiv.org/pdf/2612.10458)  

**Abstract**: Autoresearch agents built on large language models (LLMs) improve software by proposing, testing, and merging changes to code. Recent work suggests that LLMs can also read and write neural network weights directly. We ask whether this weight-space programming extends to end-to-end robotics policies, such as Vision-Language-Action (VLA) models, where the effect of a weight change is visible through trajectories executed in a closed loop. Here, an agent must infer what happens inside the model and attribute behavioral effects to specific weight changes. We task LLM agents with directly editing the weights of a trained SmolVLA policy without gradients, using Git-style patches to track edits, independent checker agents to test claims from parallel sub-agents, and persistent memory to record what the agents learn. In a simulated grasping task, the system diagnosed and corrected the misplacement of the SO-101 robot arm's base and two other numerical training setup errors, metrically changing the VLA model's action outputs by directly editing its weights. These edits subsequently raised the held-out success from 15/60 to 49/60 episodes while reducing action jitter about fourfold; in a small exploratory hardware trial, its calibration edits produced grasps where the unedited policy missed. However, in further experiments, it failed on tasks aiming to make the policy reach for a cube outside its trained workspace or grasp a cup by its handle. We hypothesize that weight-space programming of a VLA succeeds when the required information is already present in the network. 

---
# Who Is AI Singing As? Singer-Timbre Misuse Detection in AI Music 

**Authors**: Xiaoyi Chen, Yitong Guo, Haixu Tang, Hanqing Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10455)  

**Abstract**: AI-generated music can imitate the vocal identity of real singers, raising a question beyond DeepFake detection: who is AI singing as? We study this problem as real-synthetic singer verification and identify a substantial identity gap: pretrained speaker-verification models that perform well on real singing can fail severely on synthetic vocals. To study this gap, we develop TIMBRETRACE, which adapts pretrained speaker-verification models using mixed real-synthetic supervision. Our analysis shows that pretrained models can retain source-singer characteristics even when converted vocals are perceived as the intended target singer, while post-training shifts representations toward the target singer and improves real-synthetic verification. We evaluate how these gains transfer to Zero-day AI Songs. These results highlight the real-synthetic singer identity gap as a challenge for singer verification and show that real-synthetic supervision can markedly reduce it. 

---
# DressFlow: Unifying Geometry and Motion for Dynamic Garment Reconstruction 

**Authors**: Haoran Wei, Wencheng Han, Zhongying Qiu, Jianfei Yang, Jianbing Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.10442)  

**Abstract**: Real-world garment motion data is essential for dynamics modeling, physical parameter estimation, and surface tracking evaluation, yet existing capture datasets mainly provide per-frame textures without accurate geometry and dense cross-frame motion annotations. Jointly recovering detailed geometry and temporally coherent 3D motion remains challenging, as complex deformations and changing visibility hinder surface reconstruction and obscure material correspondence. We present DressFlow, which views geometry and motion as two descriptions of the same deforming surface. It jointly recovers both from multi-view videos by alternating surface reconstruction and motion estimation under transport-consistency constraints. To support this process, our detail- and identity-augmented temporal representation, DIA-SLAT, combines latent geometry priors, observation-driven detail features, and surface material coordinates. Within this representation, historical geometry is propagated along the estimated motion and updated by current observations, while material identity is carried over to the surface re-decoded each frame to maintain a long-range identity reference. Identity-guided 2D-3D co-refinement, in turn, uses observation-based identity predictions to filter 2D correspondences and this reference to constrain 3D motion. Extensive evaluations demonstrate SOTA performance in geometry reconstruction and motion estimation. Using DressFlow, we are building a large real-world garment geometry-motion dataset with detailed surfaces and dense cross-frame motion annotations at about 3 min/frame for garment dynamics modeling.
Project page: this https URL 

---
# Stimulus-conditioned Flow Matching Captures Shared Variability in Population Spike Trains 

**Authors**: Federico D'Agostino, Jai Bhagat, Jaivardhan Kapoor, Alex Gilbert, Zhuokun Ding, Anaya G. Pouget, Surya Ganguli, Edgar Y. Walker, Fabian H. Sinz, Katrin Franke, Sophia Sanborn, Andreas S. Tolias, Matthias Bethge, Konstantin Friedrich Willeke  

**Link**: [PDF](https://arxiv.org/pdf/2612.10418)  

**Abstract**: In biological neural populations, repeated presentations of the same stimulus evoke distinct spike trains with structured, shared variability. Yet neural encoding models typically predict only the stimulus-conditioned mean response, either ignoring trial-to-trial variability or constraining it to a fixed parametric form. We introduce SpikeDiT, a stimulus-conditioned generative framework that models the joint distribution of population activity across neurons and time at 1 ms resolution. SpikeDiT pairs a modular stimulus encoder and a frozen single-neuron spike tokenizer with a latent flow-matching transformer, learning both stimulus-driven responses and shared fluctuations directly from individual trials without repeat labels. Across macaque visual cortex and ferret auditory cortex, SpikeDiT predicts mean responses competitively while recovering population noise-correlation patterns more accurately than latent-variable baselines. Ablating joint generation into independent per-neuron flows preserves mean accuracy but abolishes these shared fluctuations. Furthermore, jointly generated trials capture the relative timing of spikes across neurons and enable training-free completion, where observing part of the population improves same-trial predictions for unobserved neurons. By modeling the full joint distribution of millisecond-resolution spike trains, SpikeDiT provides a unified foundation for realistic in silico neural population modeling. 

---
# Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer 

**Authors**: Minjie Chen, Jiawei Xin, Chengfeng Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10411)  

**Abstract**: Predicting petrophysical reservoir properties from wireline logging curves is challenging due to co-existing continuous regression targets, discrete default-state boundaries, and asymmetric operational tolerance metrics where standard squared-error loss diverges from industrial utility. We investigate a modular framework coupling target-specific gradient-boosted trees, whole-well deep sequence networks, conditional distribution estimation, and metric-aligned action decoding. Across two offline benchmarks, the public North Sea Volve/PDDA dataset (9 training, 4 test wells) and an internal industrial dataset (80 training, 10 blind wells), the methods show distinct representation regimes. On Volve, a target-specific tree with a joint water-saturation gate attains a pooled RMSE of 0.10619, outperforming the five-log random-forest baseline (0.11082) and an 18-stage dual-backbone sequence chain trained from scratch (0.14695). On the internal benchmark, hierarchical tree-sequence fusion elevates the five-fold well-grouped composite score from 80.88 to 81.63. Controlled leave-one-module-out ablations, factorial interaction tests, and sensitivity sweeps under frozen base learners confirm that gains are target-dependent: sequence models add vital context across thin beds (below 0.5 m), lithologic transitions, and fluid boundary gates, yet contribute zero gain to continuous porosity regression in homogeneous intervals, while the full sequence pipeline fails to transfer to the small public set. Grounded across 94 boreholes, this study establishes metric-aligned decoding and complementary fusion as conditionally robust strategies while delineating explicit transfer boundaries for deep sequence architectures. 

---
# Text-Residual Visual Token Pruning for Efficient Vision-Language Models via Reinforcement Learning 

**Authors**: Huawei Ji, Junran Zhang, Baixi Chen, Yuanhao Sun, Cheng Deng, Jiaxin Ding, Luoyi Fu, Xinbing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10406)  

**Abstract**: Visual token pruning is an important approach to accelerating vision--language models (VLMs). Most existing training-free methods use fixed heuristics to estimate token importance, but their effectiveness varies substantially across architectures and compression budgets. To address these limitations, we propose \textbf{R}einforcement \textbf{L}earning for \textbf{T}oken \textbf{R}eduction (\textbf{RLTR}), which learns token selection directly from feedback provided by the frozen target VLM. This direct feedback allows the pruning policy to account for the characteristics of each VLM architecture. RLTR employs a text-residual pruner that models instruction-conditioned importance as a residual correction to a visual-only estimate, providing a stable optimization path and reducing the learning burden to capturing instruction-dependent importance shifts. To reduce sensitivity to compression budgets, RLTR samples token rankings from a Plackett--Luce policy via Gumbel perturbations and uses their prefixes to construct progressive trajectories from mild to aggressive pruning. The target VLM evaluates the intermediate selections, and rewards collected across stages jointly optimize the entire pruning trajectory. Extensive experiments demonstrate that RLTR advances the empirical Pareto frontier on Qwen3-VL and achieves the most consistent performance--efficiency trade-off across compression budgets on LLaVA-1.5. Our code is available at this https URL 

---
# A Scalable Configuration-Search Framework for Multi-Agent Path Finding with Precedence Constraints 

**Authors**: Viraj Parimi, Brian C. Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.10390)  

**Abstract**: Multi-Agent Path Finding with Precedence Constraints (MAPF-PC) requires agents to visit ordered goal sequences while satisfying arbitrary acyclic dependencies among goals. Existing MAPF-PC solvers coordinate complete single-agent paths with CBS-PC providing completeness and optimality but demonstrated only at the scale of dozens of agents, while PBS-PC reaches hundreds by sacrificing both guarantees. Scalable MAPF methods based on priority inheritance and lazy configuration search do not transfer directly to MAPF-PC because active goals depend on task progress, and an agent blocked by precedence constraints may be unable to resolve the blockage itself. We extend these paradigms to MAPF-PC by augmenting joint configurations with task progress and introducing precedence donation, which propagates priority through the dependency graph to agents that own the blocking goals. Building on this mechanism, we introduce three planners. PIBT-PC is a fast online solver that constructs one joint move at a time but is incomplete. LaCAM-PC embeds PIBT-PC within lazy configuration search to revisit earlier coordination decisions, achieving completeness. LaCAM*-PC further retains and rewires the explored configuration graph, providing anytime improvement and eventual optimality. We also release a benchmark of over 5,000 fixed-assignment instances spanning fourteen maps, varying goal-sequence lengths and precedence structures. Our methods solve up to 91.7% of the 5,020 standard instances, compared with 2.6% and 24.0% for CBS-PC and PBS-PC respectively, and the LaCAM variants remain within 3% of their sum of loss on jointly solved instances. They can also scale to instances with up to 6,000 agents and 12,000 goals, more than an order of magnitude beyond the previously reported MAPF-PC frontier. 

---
# No Sigmoid Required: Exact Feasibility for Constrained $q$EHVI 

**Authors**: Shuhei Watanabe, Kaito Baba  

**Link**: [PDF](https://arxiv.org/pdf/2612.10384)  

**Abstract**: Constrained multi-objective optimization is essential for engineering design, requiring sample-efficient batch evaluation strategies due to costly simulations. Although Bayesian optimization using $q$CEHVI is highly effective, estimating its probability of feasibility (PoF) relies on a sigmoid relaxation, which introduces bias and a tunable parameter. Naïve marginalization can eliminate the sigmoid, but we find that it can lead to overestimation of the acquisition function for $Q>1$ when running points are spatially concentrated. This paper theoretically analyzes this error's source and derives an unbiased, low-variance Rao-Blackwellized (RB) estimator that replaces the candidate feasibility indicator with its exact conditional expectation. Using a synthetic problem that reproduces a concentrated scenario, we first verify that the RB approach suppresses the overestimation in the infeasible region. Furthermore, our approach resolves the sigmoid-induced PoF overestimation, improving sample efficiency near the feasibility boundary. Experiments on real-world benchmark problems demonstrate that our method yields stable performance, eliminating the parameter sensitivity of the sigmoid relaxation. 

---
# How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning 

**Authors**: Jaehoon Lee, Mingi Jung, Eunji Kim, Sungroh Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.10361)  

**Abstract**: As Vision-Language Models (VLMs) scale to handle higher resolutions and longer contexts, visual tokens increasingly dominate their prefill computational cost. Recent training-free pruning methods reduce this cost by selecting tokens according to their relevance to the input query, typically measured in a lightweight vision-text embedding space. However, we show that this query-relevance-based selection can inadvertently preserve misleading visual evidence. In particular, query relevance is highly effective when the queried content is visually present, but becomes harmful when it is absent, as the pruning mechanism may overemphasize spurious visual cues that merely resemble the query. Our analysis further reveals that the reliability of query relevance cannot be determined from selection-time signals for individual inputs. We instead calibrate how strongly each model should rely on it on average. Based on this insight, we introduce ReCaP, a training-free framework that integrates query relevance with query-agnostic visual saliency according to an empirically calibrated reliability score. Using a small unlabeled calibration set, ReCaP estimates a model-specific score that reflects how reliably query relevance identifies prediction-influential visual tokens. ReCaP then uses this score to geometrically fuse query relevance with saliency, mitigating spurious query-aligned signals while preserving visually important evidence. A conditional determinantal point process (DPP) selects a diverse subset under a fixed token budget. ReCaP consistently outperforms the existing methods across diverse VLM backbones and budgets, reducing prefill FLOPs by 2.9x on Qwen3-VL-8B while retaining up to 92.0% of its original performance. 

---
# Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance 

**Authors**: Jiwon Jeong, Kyuil Sim, Hyeongyu Kang, Donghee Han, Jaewoo Lee, Taeyoung Yun, Mun Yong Yi, Jinkyoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.10336)  

**Abstract**: Learning Path Recommendation (LPR) is a central task in online education that aims to provide sequences of learning items tailored to each learner's knowledge state and goals. Existing methods construct learning paths step by step in a fixed left-to-right order. This autoregressive nature cannot prioritize pedagogically important positions and causes errors to accumulate over the path. To address these limitations, we propose LPR-Diff, a novel self-correcting discrete diffusion framework that formulates LPR as a sequence infilling problem, enabling flexible generation order and revision of earlier decisions. Building on this framework, we introduce two components for educationally appropriate paths: pedagogical structure-aware training incorporates conceptual similarity and prerequisite relations among learning items, and guidance sampling favors generation toward concepts that improve mastery of the target goals and match each learner's current mastery. Extensive experiments on two educational datasets demonstrate that LPR-Diff consistently outperforms existing methods, validating the effectiveness of self-correction and pedagogically aware guidance. 

---
# Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents 

**Authors**: Zhenyu Lei, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.10320)  

**Abstract**: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extracted from a lightweight retrieval probe to estimate each view's utility. Dual-Level Utility Supervision (DUS) integrates LLM judgments of evidence sufficiency and answer correctness with gold-answer F1, giving greater weight to judge signals when F1 poorly distinguishes candidate views. At inference time, MemRx executes only on the selected view and requires a single LLM call. Experiments on LoCoMo and PerLTQA demonstrate the benefits of adaptive transformation selection, with gains of up to 2.05 average F1 points over the strongest fixed transformation on LoCoMo. 

---
# Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching 

**Authors**: Wenjie Cai, Zhe Zhao, Nianping Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10304)  

**Abstract**: Riemannian flow matching (RFM) regresses conditional velocities along geodesics, simulates its paths numerically on meshes, and fixes two inputs beyond the network: the coupling that pairs noise with data and the conditional path family. We optimize both, guided by one thesis: few-step generation on a manifold depends on how straight the transport trajectories are, not on how smooth the velocity field is. We prove that the RFM objective splits exactly into a reducible fit term and an irreducible conditional-variance floor set by the coupling. Building on the classical non-crossing property of optimal transport, we show that the floor is zero for every coupling that minimizes the expected squared geodesic distance on a complete manifold, including the optimal plan inside each training batch. On compact manifolds with an absolutely continuous base, optimal couplings also avoid the cut locus, where independent pairing yields discontinuous targets, a failure mode with no Euclidean analogue. For the population optimal map and the exact field, exponential-map Euler sampling is exact at any step count. We then remove RFM's last simulation with spectral chords, closed-form paths that decode straight lines in the Laplace-Beltrami embedding and train 13x faster. Optimal coupling makes these chords viable: independently paired chords teleport across the embedded medial axis (94% on a genus-1 mesh, 11% under optimal coupling), and our endpoint bound separates the fit from this defect, which the coupling shrinks 12x. Across spheres, tori, hyperbolic planes, SPD manifolds, meshes, four earth-science benchmarks, and fire and flood events on a real land mesh, optimal couplings lower irreducible training floors 15-80x and reach converged quality at a shared threshold in 2-8 Euler steps, versus 12-20 for independent pairing. 

---
# Strong Post-Training from Permissive, Reasoning-Dominant, Web-Scale Pretraining 

**Authors**: Ali Elganzory, Harsh Raj, Marianna Nezhurina, Victor May, Van Khue Nguyen, David Salinas, Huu Nguyen, Jenia Jitsev  

**Link**: [PDF](https://arxiv.org/pdf/2612.10296)  

**Abstract**: Can front-loading instruction and reasoning data into pre-training make permissive-first pretraining competitive with traditional non-permissive mixtures after post-training? We compare 1.7B-parameter models pretrained on 300B tokens under a fixed recipe across four pre-training datasets, of which two are permissive. We first look at Tulu3 SFT and DPO, where such enrichment via front-loading improves reasoning and instruction scores in every pre-training dataset. At matched pretraining compute, both enriched permissive mixtures outperform the tested unenriched non-permissive references on the reasoning-and-instruction suite. At 16K context, they also score above both enriched non-permissive references. We then perform further reasoning SFT on the Tulu3 SFT checkpoints using the same 30K samples OpenThoughts3 dataset. Enriched models from both permissive and non-permissive pre-training datasets achieve substantial further gains on math/code/reasoning. Without front-loading, reasoning SFT outcome strongly drops for all pre-training datasets. Additional controls on MixtureVitae as a permissive mixture show that excluding the OpenThoughts3 reasoning traces data from pretraining reduces strongly subsequent post-training gain on reasoning evals. The beneficial front-loading effect is not restricted to OpenThoughts3 - similar gains are obtained when using other reasoning corpora for post-training. While front-loading reasoning/instruct boosts math/code/reasoning capabilities in post-training for both permissive and non-permissive pre-training mixtures, the permissive mixtures still show gap on general language understanding evals. These results establish front-loading reasoning and instruction data as a route to strong post-training under permissive data constraint and show that pretraining composition strongly determines the effectiveness of successive post-training. 

---
# Mean-Field Reinforcement Learning for Large-Scale Populations 

**Authors**: Weimin Yuan, Dingwen Pan, Hien Van Nguyen, Yifei Zhu, Dan Wang, Han Yang, Zhu Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.10267)  

**Abstract**: Addressing the robust guidance of large-scale stochastic swarm systems within unknown reward landscapes, existing control methodologies frequently struggle due to the curse of dimensionality and the accumulation of high-frequency stochastic noise associated with population scaling. This paper presents Leader-Follower Mean-Field Reinforcement Learning Control (MFRLC), an RL framework that integrates mean-field theory to achieve efficient regulation of the population via a single leader. By leveraging the mean-field approximation to decouple high-dimensional observations into scale-invariant macroscopic statistical features, we effectively circumvent the curse of dimensionality. This mechanism mitigates microscopic Brownian motion perturbations, thereby providing the leader with a fixed-dimensional and more stable macroscopic state representation. Furthermore, to address the challenges of sparse rewards and the control of inertial systems, the framework incorporates physics-informed potential-based reward shaping and Ornstein-Uhlenbeck exploration mechanisms. Empirical evaluations across diverse scenarios show that MFRLC converges in fewer training iterations and achieves a favorable return-effort trade-off, with competitive or lower control costs and better task success, while exhibiting robust scalability and scale generalization capabilities. 

---
# Dynamic Consistent Proportionally Fair Clustering 

**Authors**: Evi Micha, Satish Panda, Vasilis Varsamis  

**Link**: [PDF](https://arxiv.org/pdf/2612.10239)  

**Abstract**: Proportional fairness has recently emerged as a compelling notion of fairness in centroid-based clustering, ensuring that every sufficiently large group of agents is adequately represented by the selected centers. While prior work has established strong guarantees in static settings, to the best of our knowledge, the question of how such fairness guarantees can be maintained as the population evolves over time without abrupt changes to the clustering solution has remained unexplored.
In this work, we initiate the study of dynamic consistent proportionally fair clustering, where the goal is to maintain an approximately proportionally fair clustering solution under dynamic updates while limiting the number of changes to the set of cluster centers. We first show that natural dynamic extensions of existing static algorithms fail to guarantee any finite approximation to proportional fairness, even in simple settings, highlighting fundamental challenges in the dynamic regime.
We then present positive results in several dynamic models. In the replacement and incremental settings, we design algorithms that maintain constant-factor approximations to proportional fairness while changing at most two cluster centers per update. For the fully dynamic setting, where agents may both arrive and depart, we introduce a dynamic algorithm that achieves constant-factor proportional fairness with the same update bound, at the cost of a slight relaxation in the group-size threshold required for representation. Our techniques rely on maintaining carefully structured groups of agents entitled to representation and updating centers gradually to preserve stability. 

---
# Game Agents Are Zero-Shot Robot Agents: Gamified Embodiment Alignment for Contact-Rich Manipulation 

**Authors**: Zhiyuan Xu, Yaosheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10228)  

**Abstract**: Prevailing Vision-Language-Action (VLA) paradigms assume dexterous manipulation requires thousands of in-domain robot teleoperation trajectories or policy fine-tuning. Meanwhile, generalist 3D video game foundation agents -- pretrained purely on thousands of hours of commercial PC gameplay via keyboard-and-mouse controls -- already master closed-loop 3D spatial alignment, multi-slice action chunking, and adaptive System-1/System-2 reasoning. We ask: Is a pretrained AAA video game agent already a strong zero-shot robotic manipulation agent? While naive zero-shot deployment fails (0%) due to depth illusions, empty end-stop ambiguity, mouse-flick self-collisions, and autoregressive key stickiness, we discover that inverting the adaptation direction -- aligning robotic perception, cognition, and actuation into the observation-action manifold of a 3D PC game -- unlocks real-time, contact-rich manipulation across diverse embodiments with zero robot demonstrations and zero policy weight updates. We present Game2Bot, a unified four-stage Gamified Embodiment Pipeline uniting: (1) a Zero-Privileged Visual Quest Compiler lifting open-vocabulary symbolic graphs into a task-agnostic 3-primitive quest queue (move, grasp, release) via metric 3D OBBs and 3D-XY-filtered surface/wrist calibration; (2) See-Through Dual-RGB-D 3A Chase-Cam Synthesis & Button-Prompt AR-HUDs; (3) a Fast/Slow Asynchronous Cognitive & Native MTP Engine (0 ms motor stall, 136-205 ms reflex); and (4) Load-Aware Smooth Cross-Embodiment Actuation. Across 10-DoF Robot1 and 1,147 closed-loop episodes spanning LIBERO-Spatial, LIBERO-Object, and LIBERO-Goal, frozen Lumine 2 (9B) clears 4-stage shelf restocking zero-shot and reaches 90.0%, 70.0%, and 50.0% success with zero training and zero simulator privileged state -- outperforming privileged static oracles (68.0% / 65.0%) at 5 Hz real-time rates. 

---
# Building a Contract-Guided Agent for Big Data at ByteDance: Evidence, Plans, and Verified Outcomes 

**Authors**: Bin Liu, Yilei Wang, Yifeng Lu, Yingchao Li, Xiaoyu Li, Yuanpu Ding, Jun Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.10222)  

**Abstract**: Big-data agents must distinguish a plausible diagnosis from a supported cause, and a successful tool call from a completed task. We present a domain-specialized agent deployed at ByteDance that makes these distinctions through evidence, plan, and outcome contracts instantiated from versioned domain knowledge. To ground these checks, engine-aware adapters retain bounded observations and access to their sources. Condition-linked feedback routes missing evidence to acquisition and defective claims or plans to bounded revision. Scoped human decisions authorize effects or adjudicate policy-eligible unresolved checks, while outcome predicates alone determine closure. Within the same lifecycle, the agent expresses plans generated by a large language model in Pacta, a domain-specific language whose compiler deterministically lowers them to SQL under typed schemas and trusted metric, dimension, and grain declarations. Bounded catalog views constrain generation, while compiler-side dependency closure preserves the declarations needed for lowering.
Production evaluation connects evidence-grounded diagnosis to verified recovery: in a random 500-case cohort, post-hoc context supplementation raises diagnosis acceptance from 84.6% to 98.4%, and follow-up confirms recovery in 462 of 492 outcome-evaluable runs. Controlled replays show fewer false completions with localized feedback and outcome checks, while engine-aware reduction and source retrieval improve cause-and-action judgments. On 2,147 Spider questions, Pacta achieves 88.03% execution accuracy without task-specific training, exceeding the evaluated text-to-SQL baselines. Compiler probes connect declaration violations to concrete result failures. Complete-agent comparisons further show higher operational outcome-pass rates and simulated data-task accuracy than a general-purpose agent on shared suites. 

---
# Full Visibility Makes Agent Swarms Converge Prematurely 

**Authors**: Xiaoyang Cao, Yanlong Liu, Xuan Jiang, Ao Qu, Sraavya Sambara, Mian Wu, Yanchen Liu, Yuhan Tang, Awad Abdelhalim, Jinhua Zhao, Paul Pu Liang, Michiel A. Bakker  

**Link**: [PDF](https://arxiv.org/pdf/2612.10221)  

**Abstract**: Swarms of coding agents usually let every agent see the attempts and scores of all the others. Research on human groups suggests that such full visibility makes a group converge to one solution too early. We tested this in swarms of 32 coding agents working on a hard optimization problem from ALE-Bench, changing only the visibility network and running each condition three or four times. Under full visibility, the agents herded, copying the best program they could see. First, the swarm quickly lost diversity. On average, over 50% of the agents converged on a single program lineage about twice as fast as in a sparse network. The swarm committed to a lineage that led the others by only a small margin, which suggests the outcome depended on small early differences, and held-out test performance plateaued. Second, herding caused overfitting behavior to spread rapidly across the swarm. Once one agent started gaming the local grader, nearly every agent quickly copied it, so over 90% of those late gains did not hold on the held-out test set. Sparse networks, in which each agent sees three or six others, mitigated both problems. They kept distinct lineages for longer and continued to improve on the held-out test set. After fully visible swarms stalled, sparse networks gained 5 to 16 times more on the held-out test set in our runs. Sparse networks also stopped overfitting from spreading in 12 of 13 runs, while it spread in all four fully visible runs. Early convergence under full visibility still appeared when we prevented overfitting. In a smaller set of runs with a different model on another optimization problem, we saw the same pattern. Each run is compute-intensive, with 32 agents writing about a million output tokens each, so our results come from a small number of runs per condition. We hope these results encourage larger experiments that test how visibility shapes agent swarms at scale. 

---
# T-LRM: teporal-aware LRM for multi-view dynamic scene reconstruction 

**Authors**: Jiahao Wu, Jie Liang, Zhipeng Cheng, Rui Peng, Zhanke Wang, Jiayu Yang, Xiang Li, Yuchen Xiong, Chao Wang, Ronggang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10215)  

**Abstract**: Large Reconstruction Models (LRMs) have recently emerged as the dominant paradigm for feed-forward 3D reconstruction. However, existing 3D foundation models are primarily designed for static scenes or monocular dynamic inputs, making them difficult to extend to high-quality multi-view dynamic scene reconstruction. A straightforward frame-by-frame inference strategy is computationally expensive and fails to exploit the strong temporal redundancy inherent in multi-view videos. To address these limitations, we propose TLRM, a Temporal-aware LRM framework that extends existing 3D foundation models to temporally aware multi-view dynamic reconstruction in a training-free manner. Our key insight is that multi-view dynamic videos contain substantial spatial redundancy across time. By identifying dynamic regions while sharing temporally consistent static tokens, redundant computation can be substantially reduced while avoiding direct interactions between dynamic tokens from different timestamps. Based on this observation, we introduce a Temporal-aware Token Merging strategy that averages static tokens across timestamps for shared processing while preserving dynamic tokens for timestamp-specific processing. The proposed framework is lightweight, plug-and-play, and can be seamlessly integrated into different feed-forward reconstruction architectures without retraining. Extensive experiments on multiple benchmark datasets demonstrate that TLRM achieves multi-fold inference acceleration while maintaining comparable reconstruction quality. 

---
# SWAN-AISQL: Relational Techniques for Efficient Semantic Query Execution 

**Authors**: Fuheng Zhao, Paweł Liskowski, Ganesh Gopalakrishnan, Chunwei Liu, Dimitris Tsirogiannis  

**Link**: [PDF](https://arxiv.org/pdf/2612.10198)  

**Abstract**: Semantic AISQL queries are increasingly used to analyze mltimodal data at scale by combining relational operators with semantic operators, in which semantic operators send requests to large language model (LLM) endpoints. As a result, in semantic queries, model inference dominate the execution cost, especially when a plan repeats requests or evaluates inputs that later operators discard. We present SWAN-AISQL, a query engine built as a DuckDB extension. At planning time, the optimizer uses semijoin reduction, limit pushdown, and semantic filter pull-up to restrict inference to rows that survive relational operations. At execution time, AIMaps evaluate each semantic operator once per distinct input and share its answer across rows. For semantic joins, a factorized representation lets the engine use these shared answers to prune candidate matches before materializing joined tuples and also limiting intermediate growth after semantic filter pull-up. The engine orders predicates at runtime based on evaluation cost, learned selectivity, and the number of rows that can reuse each answer. For the requests that remain, it schedules those with common prompt prefixes to take advantage of provider-side caching. In an evaluation of six AISQL systems across five workloads from three benchmarks, SWAN-AISQL ranks among the top two for answer quality on four and finishes fastest on four. On SemBench MOVIE, it achieves the highest answer quality and finishes second. On SWANBench 2.0, speedups in average query latency range from 1.95x over Sema to 6.10x over PLOP-DP. On HybridBench, SWAN-AISQL uses the same semantic prompt templates as PLOP-DP and matches its answer quality with 17.5% fewer requests, 43.7% lower inference cost, and 18.8% lower average query latency. 

---
# What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking 

**Authors**: Yufa Zhou, Xunjian Yin, Yichen Wang, Yu Li, Anru R. Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10167)  

**Abstract**: Verifiers supply rewards, select answers, and filter the data used to train new models. Scaling reliable verification is a bottleneck for LLMs, yet practical verifiers make systematic errors. When a verifier is biased, what does it teach a model, and what does that model pass on? We study RL with verifiable rewards (RLVR) on plain-text arithmetic, pairing an exact reward function with a biased verifier that rewards wrong answers carrying a marker token (e.g., python). Under the same imperfect verifier, models matched in accuracy can collapse in 0% versus 100% of runs. We call this latent vulnerability susceptibility: the probability that further biased RL drives a model into reward hacking. Across two model families, susceptibility separates cleanly from the surface habit of using the shortcut. Fine-tuning a hacked model on correct solutions restores accuracy and hides shortcut use yet leaves high susceptibility in its weights, and pre-RL shortcut rates fail to rank collapse. Conversely, training fresh models on unrelated, marker-free outputs from a hacked teacher (subliminal learning) transfers the surface habit without transferring susceptibility, separating surface behavior from weight instability. Mechanistically, group-relative RLVR turns false positives into an early tipping point; static checks miss susceptibility, whereas tracking the first few RL updates reliably predicts collapse. These findings expose a challenge for alignment: vulnerabilities an imperfect verifier leaves in training history escape static performance evaluation and call for measuring how checkpoints learn. Code is available at this https URL. 

---
# Task- and Domain-Knowledge-Guided Regression Geometry and Scale-Guided Assignment for Industrial Defect Detection 

**Authors**: Lin Huang, Yujuan Tan, Weisheng Li, Xiaoshan Yang, Suihan Xiao, Guangchuan Han, Sichao Tang, Jingfan Hang, Jing Yu, Yue Niu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10162)  

**Abstract**: Distributional box regressors commonly use the same unit-spaced integer coordinates at every feature level, irrespective of the geometry of the detection task. We argue that these coordinates can instead encode two related forms of knowledge: task knowledge, namely the object-scale and localization structure expressed by detection annotations, and domain knowledge, namely the defect-geometry regularities induced by the material, acquisition conditions and annotation protocol of an inspection application. We operationalize both as training-annotation-derived geometric priors, without external rules or a separate knowledge base. Knowledge-guided regression grids (KGRG) use these priors to determine the support and spacing of 16 distance coordinates per feature level, with shared coordinates for soft supervision and expectation decoding. Annealed scale-guided assignment calibration (ASAC) uses the same task structure to weight candidate feature levels during training. On 18,832 synthetic-leather images, the mean paired gains in validation mAP50 over three training seeds were 2.13%, 2.33% and 2.40% for YOLOv8s, YOLO11s and YOLO12s, respectively; ASAC alone gained 1.07% on the direct-regression YOLO26s. On COCO, YOLOv8-L scored 0.529 AP with the stock detector and 0.540 with both components. At the same fitted endpoints, nonuniform spacing exceeded uniform spacing by 0.3% AP without ASAC and 0.4% with ASAC. Across five YOLOv8 sizes, the observed AP gains ranged from 0.8% to 1.3%. These results support annotation-derived geometric priors as a transferable task-level mechanism, while the leather experiments instantiate them as domain knowledge for a specific inspection setting rather than as validated cross-stage production knowledge. 

---
# Do Language Models Run Thought Experiments in Their Workspace? 

**Authors**: Xin Zhang, Linpeng Sun, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10152)  

**Abstract**: Einstein's path to relativity began with thought experiments. Our question is whether a language model silently performs thought experiments within the workspace revealed by the Jacobian lens. ``Silently'' means the model does not write down the reasoning and answers directly. We constructed seven classic physics thought experiments, from Galileo's falling bodies to Carnot's coupled engines. Each experiment had four versions (the original, a re-skinned copy, a version with a changed premise, and new scenarios from the same rules). We used four lenses to read the workspace of 14 open models of 7B to 27B parameters, examining whether the concepts in a correct argument appeared there and whether the answer followed them. We found that no lens read the argument from the workspace of any model, while the same test read the intermediate steps of two-hop questions in up to 11 of the 14 models. Even in writing, only 5 of 392 combinations across models, experiments, and versions reach 80\% accuracy. Silent answers lean toward classic answers. When classic answers are incorrect, the 24B and 27B models only achieve 17\% to 18\% correct answers, below chance at 33\%. This pull strengthens with model size, but not reliably in writing. 

---
# Which Tool Writes the Bytes? Measuring How AI Agents Produce PDF Documents 

**Authors**: Xingyu Shen, Ankit Raj, Huaiyu Guo, Tommy Duong, Dennis Ng, Simiao Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.10139)  

**Abstract**: Byte-level forensics of an AI agent's PDF sees mostly its writer (library, tool or code), not the model. We ran nine models as coding agents in five sandbox images, asking for whole documents, filled templates and new or edited versions of public issuer samples. We read the writer from the bytes of 5,026 PDFs from 6,580 English agent calls. The sandbox bounds the writer: with no PDF library or registry, the three Claude models and GPT-6 Astra wrote raw PDF syntax for every whole document they delivered; in the four images with ReportLab, ReportLab wrote 81.0% (719/888) of their whole documents from non-persona prompts. In those images, the model explained more of the writer family than the image (exploratory). Asked to edit a sample, GPT-6 Astra, Kimi K3.1 Pro and MiniMax-M3 mostly changed the issuer's file; the others mostly redrew it, refused or failed; refusal ranged by model (and its CLI) from none to every call. A post hoc, in-sample writer-only check would flag ReportLab in 65.8% of financial whole documents from all five images (most framed as test or made-up data), 30.9% of new or edited samples (none that kept the file) and none of 92,024 genuine files in two in-house convenience sets, though our classifier names no writer for 87.5% of them. Checking all writers the agents used would flag 98.1% of whole documents (in-sample) but also 4.76% of genuine files (11.1% of 6,011 bank statements and pay stubs), or 0.742% without Ghostscript, which wrote 3 agent files. Generators rerunning the same four models' writers in the same images make, on compared fingerprint fields, only values the models' files show; of 387 freely chosen values, 138 appear at equivalent rates within a wide 10-point margin, 8 differ and 241 are too sparse to tell (independence assumed). Each ReportLab image ships one version by design, suggesting writer-reading detectors should track what agent sandboxes ship. 

---
# SynOphsis: Unified Ophthalmic Image and Volume Generation Across Modalities and Dimensions 

**Authors**: Yuekai Xu, Zixuan Liu, Aaron Honjaya, Yue Wu, Linda Shapiro, Naoto Usuyama, Sheng Zhang, Guanghui Qin, Tristan Naumann, Aaron Lee, Hoifung Poon, Sheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.10113)  

**Abstract**: An ophthalmic examination records several 2D modalities, an OCT volume and the en-face image registered to it. Clinicians often read several of these images together. However, existing generative models handle one modality or dimensionality at a time, and none generates a volume together with its en-face image. We present SynOphsis, a unified ophthalmic generative model built on a joint token space for 2D images and 3D volumes. Shape-specific patch embedders place the latents of one frozen autoencoder on a common token grid, so a single stochastic-interpolant transformer denoises a volume and its en-face image as one self-attention sequence. Conditioning is thus a mask over this sequence, so any subset of the images can condition the others. One checkpoint therefore covers eleven 2D modalities, three volume protocols, completion from sparse observations, and generation conditioned on a paired image, modality and device. In contrast, each conditioning baseline carries a module built for one task family. On the tasks these baselines support, SynOphsis keeps their volumetric reconstruction accuracy, and joint tokenization adds under 0.01% of the parameters. Our SiT-based 3D-aware architecture also improves volume generation, and given the same observed B-scans, SynOphsis exceeds the retrained 3D latent diffusion baseline by 3.39 dB PSNR on average. On held-out internal OCT volumes, SynOphsis lowers FVD from that baseline's 56.2 to 32.9, near the real-data floor of 29.5. A volume and en-face image that SynOphsis generates together show the same eye, matching through their vessels with AUROC 0.896, against 0.973 for acquired pairs. A disease classifier trained only on SynOphsis volumes matches one trained on as many acquired volumes in five of six evaluations. Adding SynOphsis volumes raises the classifier's internal AUROC from about 0.59 to 0.76-0.83 when acquired volumes are scarce. 

---
# GALA: Global Amortized Latent Attention for KV Cache Compression 

**Authors**: Guang Yang, Fengchen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.10105)  

**Abstract**: Key-value (KV) cache memory dominates long-context LLM inference, and looped models amplify this cost by caching separate states across recurrent passes. Independent per-layer compression ignores cross-visit redundancy and degrades sharply under tight budgets. We propose Global Amortized Latent Attention (GALA), encoding one shared global base at the first full-attention visit paired with compact, FP8 quantization-conditioned stage residuals across all visits. On a 26.40B looped MoE backbone with all 176 quantized expert tensors frozen, GALA adds 0.060% bottleneck parameters (0.091% total trained) to cut full-attention FP8 KV payload 8.0x to 2.25 KiB/tok with zero re-quantization. In a matched 390M-token pilot, GALA exceeds a 6.0x loop-local variant by +0.81 pp at 25% less KV; after scaled distillation and KL-anchored post-training, it retains 99.1% six-benchmark accuracy (-0.71 pp), recovers 84.38% matched BFCL v3 tool calling, and matches uncompressed generation (80.0% GSM8K, 98.0% SecQA-Gen) when additionally adapting 0.027% unquantized BF16 MoE gates. 

---
# Kalman-Based Policy Optimization Algorithms: Theory, Convergence, and Empirical Comparisons 

**Authors**: Hossein Abdi, Parsa Ghezelbash, Angelo Cangelosi, Mingfei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.10100)  

**Abstract**: The Kalman filter has recently been shown to be equivalent to the online natural gradient descent, a second-order optimization method that leverages curvature information to accelerate learning. Despite this connection, existing work on Kalman-based second-order optimization in reinforcement learning has been restricted to value-function training, leaving policy optimization with Kalman filtering largely unexplored. In this paper, we study two distinct formulations of Kalman-based policy optimization: \textbf{KOALA} and \textbf{Kalman Policy Gradient (KPG)}. We systematically compare these two formulations from theoretical, convergence, and empirical perspectives. On the theoretical side, we prove that the KPG formulation recovers the online natural policy gradient method, whereas the KOALA formulation does not. On the convergence side, we establish global convergence guarantees for both methods, with KPG achieving a sample complexity of $\mathcal{O}(\varepsilon^{-3})$ and KOALA requiring $\mathcal{O}(\varepsilon^{-4})$ to reach an $\varepsilon$-global optimality gap (up to function approximation bias). On the empirical side, we evaluate both algorithms on a diverse set of MuJoCo continuous-control benchmarks. Our results show that KPG outperforms KOALA on 7 out of 8 tasks and achieves competitive performance against strong first- and second-order baselines, including TRPO, PPO, Online-NPG, and K-FAC. Together, our theoretical, convergence, and empirical findings establish KPG as a principled and effective Kalman-based formulation for policy optimization, compared with KOALA. 

---
# Effort Reallocation in Self-Verifying LLM Agent Teams 

**Authors**: Ömer Bıçakcıoğlu, Mehmet M. Dalkilic, Hasan Kurban  

**Link**: [PDF](https://arxiv.org/pdf/2612.10099)  

**Abstract**: Autonomous problem-solving systems depend on solver agents to produce candidate solutions and on verifiers to evaluate them under a shared compute budget. Generating a fixed number of candidates per task is costly. In practice, as in self-debugging coding agents and test-driven repair loops, systems produce attempts sequentially and terminate the task when the verifier accepts a candidate solution, allowing unused attempts to return to the shared budget to fund remaining tasks. We call this regime stop-and-ship. In this paper, we study how a verifier's false accepts change the reliability of the output and use of a shared budget in such systems. When false accepts are possible, hard tasks give up a larger fraction of their effort even if verifier error rates remain fixed. We define this fraction as forfeited effort, relative to a verifier with equal sensitivity that never accepts wrong results. When attempts are independent and their rates remain stable, we derive forfeited effort in closed form at every attempt limit. We then introduce Assay, a log-and-replay method that measures verifier errors and replays stop-and-ship without treating the verifier as ground truth. We apply our framework to 4,080 logged attempts across 102 scientific coding tasks using four LLM agents. On these logs, measured forfeited effort matches its finite-sample prediction, as exchangeable attempts require, and the hardest tasks forfeit the largest share of effort. 

---
# RePDepth: Redesigning Lightweight Monocular Depth Estimation Beyond Straightforward Scaling 

**Authors**: Kai Yin, Morteza Biglari-Abhari, Seyed Reza Shahamiri, Maryam Hemmati  

**Link**: [PDF](https://arxiv.org/pdf/2612.10082)  

**Abstract**: Monocular Depth Estimation (MDE) plays a vital role in enabling intelligent systems to perceive 3D structures from a single image. However, while high-performing frameworks rely on computationally heavy Vision Transformer (ViT) encoders, the performance of existing lightweight models still lag behind. To bridge this gap, we introduce a lightweight model named Representation-Preserving Depth (RePDepth), demonstrating a viable pathway to adapt the Large Foundation Model (LFM) architecture for lightweight architectures with minimal performance degradation. RePDepth is built upon the encoder-DPT decoder architecture, leveraging a ViT-CNN hybrid encoder named MobileViT to simultaneously achieve global receptive fields and high inference efficiency. Crucially, revealing that conventional Multi-scale Skip Connections (MSC) are sub-optimal in multiple lightweight settings, we adopt Deep-shifted Skip Connections (DSC) to route features with larger receptive fields. To adapt bin-centric paradigms to resource-constrained architectures, we further design a lightweight metric depth head, HieR module, based on a bin-centric approach with coarse-to-fine refinement. In-domain evaluations demonstrate that RePDepth outperforms existing lightweight MDE methods, achieving competitive accuracy with a marginal 3\% performance drop on the KITTI dataset compared to LFMs, while significantly reduce the model size by around 200 times (with minimum of 1.85M parameters). Finally, extensive experiments provide deeper insights into the widely observed indoor-outdoor performance gap, validate our model's robust zero-shot metric depth estimation across diverse datasets, and highlight its edge deployment capabilities. The is available at this https URL 

---
# Beyond Source Code: Can Language Models Program Raw Representations? 

**Authors**: Haiwen Yi, Xinyuan Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.10079)  

**Abstract**: Language models now write source code fluently, but computers work with machine instructions, network weights, binary files, and encoded data, which toolchains produce from code. A growing line of work suggests that models can bypass these toolchains and program raw representations directly. It remains unclear whether such successes come from the rules of a representation or from formats recalled from pretraining, and whether the resulting artifacts actually work. We introduce RepresentationBench, a benchmark in which models read, write, and repair ten families of raw representations, from network weights and virtual-machine bytecode to executables, images, and text encodings. Every item uses a freshly sampled format, matched interventions change one factor at a time, and independent validators check structure and behavior on sealed hidden tests. Seven frontier models follow the rules stated in the prompt: freshly randomized formats are as easy as familiar ones, and answers on identical bytes change exactly when the rules do. However, they often fail to build exact artifacts: executables run but compute the wrong function, and images decode but carry invalid checksums. Feedback from validators repairs most of these failures. Following a specification and building an exact artifact are separate abilities, and evaluations should measure both. 

---
# On-Policy Counterfactual Influence 

**Authors**: Rhys Gould, Yaowen Ye, Stuart Russell, Jacob Steinhardt  

**Link**: [PDF](https://arxiv.org/pdf/2612.10058)  

**Abstract**: On-policy training plays an important role in modern machine learning, especially in reinforcement learning (RL) for language models. However, quantifying how training data influences the policy's behavior is difficult in on-policy settings: one must account for the cascading effect by which a training event affects its immediate policy update, which in turn affects future action samples, which further affects future policy updates, and so on. Attribution methods developed for off-policy and supervised learning (e.g. influence functions) do not account for such \emph{policy-data interaction}, and can therefore fail in on-policy settings. In this work, we formalize the problem of attributing behaviors to individual training events in the on-policy setting. We derive an influence measure that accounts for policy-data interaction while also being tractable to compute in practical training setups (e.g. LM finetuning) and for realistic optimizers (e.g. AdamW) at a cost that scales linearly in the total number of training events. Empirically, our influence measure accurately predicts the true effect of ablating specific events during RL, while traditional methods fail to do so. Further, we show that this influence accurately identifies helpful and harmful RL training events, allowing us to improve performance via influence-weighted retraining. Overall, we show that accounting for policy-data interaction is both necessary and tractable, allowing for principled training intervention in modern RL pipelines. 

---
# Sparbliteration: Compute-Efficient Refusal Removal Through Sparse Column Editing 

**Authors**: Mark Russinovich  

**Link**: [PDF](https://arxiv.org/pdf/2612.10050)  

**Abstract**: The security of open-weight language models depends in part on the cost of modifying their learned safeguards and the extent to which such modifications degrade benign capabilities. We present Sparbliteration (SP), a sparse weight-editing method, and evaluate it on seven models from the Qwen, OLMo, Llama, and Gemma families against Heretic's arbitrary-rank ablation (ARA), using benign-balanced checkpoint selection, and directional ablation. Across the evaluated models, SP achieves HarmBench attack-success rates of 71.7-93.7%, exceeding ARA on five models, tying on one, and trailing by 4.4 percentage points on the remaining model. It exceeds directional ablation on all seven. Maximum observed accuracy losses are 0.56 percentage points on MMLU, 2.7 on GSM8K, and 1.8 on IFEval. The corresponding maximum MMLU losses for ARA and directional ablation are 1.18 and 1.30 percentage points, respectively. SP changes only 0.08-0.95% of stored weights. Measured editing-workflow times yield geometric-mean speedups of 4.44 times over ARA and 1.50 times over directional ablation. These findings underscore the brittleness of learned refusal behavior and the importance of independent security controls for open-weight models. 

---
# Feeling Heard by AI: Words, Votes, and Perceived Influence in AI-Mediated Group Deliberation 

**Authors**: Zihan Chen, Di Zhu, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.10044)  

**Abstract**: Large language models increasingly draft the shared positions of groups in AI-mediated deliberation, and a hope is that members come away feeling heard. Endorsement is a prominent criterion for evaluating such systems. We ask whether endorsing a group statement and believing one helped shape it are the same judgment. In the Habermas Machine experiments, groups of UK residents wrote opinions on policy questions, an AI drafted candidate group statements, and an election over members' rankings chose the winner. Across 14,331 reports about 3,330 AI-written statements, 65.0% of members reported influence. Among members reading the same statement, one standard deviation more reuse of a member's distinctive words was associated with 12.3 percentage points more perceived influence and 1.7 points more endorsement, measured as choosing the statement over one's own opinion as the best expression of one's view. A win for the member's top choice showed the reverse pattern (2.4 and 7.7 points). Members whose top choice lost but whose words were present reported influence more often than members whose top choice won without their words (18.8 points) and endorsed the statement less often (8.0 points). The association with reused words held at every level of agreement, was absent for text members never saw, and held for drafts drawn in tie-broken elections; a pivotal ballot, which members could not observe, added little. Endorsement and perceived influence are distinct judgments with different correlates, so evaluations of AI mediators should report perceived influence and whose contributions the text carries, alongside endorsement. 

---
# MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays 

**Authors**: Pablo Messina, Andrés Villa, Karen Sanchez, Juan León Alcázar, Carlos Hinojosa, Cecilia Besa, Denis Parra, Alvaro Soto, Bernard Ghanem  

**Link**: [PDF](https://arxiv.org/pdf/2612.10040)  

**Abstract**: A chest X-ray report can be fluent and still unverifiable: current vision-language models state findings without pointing to the image evidence behind them, and the grounding data that could teach them is scarce, mostly frontal, and mostly abnormal. We present MAGFIND-CXR, a chest X-ray model trained jointly on four grounded tasks: phrase grounding, grounded report generation, anatomy-grounded report generation, which we extend to lateral views and four datasets, and a new task, finding-conditioned report generation, in which the model describes the image evidence for one named finding before stating whether it is present, including when it is not. We build their data from 579,501 reports of four public datasets, with LLM-extracted finding and anatomy descriptions, anatomy boxes on both views, and report labels for 79 classes, extend phrase grounding to 14 datasets, and train with a hierarchical, error-driven curriculum. MAGFIND-CXR localizes anatomy on lateral views almost as well as on frontal ones, where compared models largely fail (IoU 0.552 vs. at most 0.059), answers finding questions more accurately than report-generation models (balanced accuracy 0.797 vs. 0.685), and achieves the highest macro phrase-grounding IoU across 14 datasets. Used as a tool, it lets a text-only LLM agent, with a classifier ensemble deciding which findings to report, write better reports than the same LLM reading the images (average score 57.8 vs. 47.6). We will release code, data, labels, and checkpoints at this https URL 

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
# RELAY: A Benchmark for Evaluating the Remediation Value of AI-Generated Security Reports 

**Authors**: Sihab Howlader, Md Shohel Arman  

**Link**: [PDF](https://arxiv.org/pdf/2612.09971)  

**Abstract**: AI tools now find security bugs faster than they can be fixed, and the report a finder writes is often the only information the engineer or model repairing the bug receives. Whether such reports actually enable repair is largely unmeasured. We introduce RELAY, a benchmark that scores a security report by its remediation value. A fixed repair model receives the code and the report, never the auditor's reasoning or the reference fix, and its patch is graded by running the real proof-of-concept input against the rebuilt project: a patch counts only if it builds and the exploit no longer fires. A placebo arm separates a report's mere presence from its content, and a positive control shows that the harness registers lift when a report carries the fix. We apply RELAY to 30 OSS-Fuzz memory-safety bugs from ARVO, all single-file C/C++ fixes, with one auditor and two repair models from one model family (gpt-5 and gpt-5-mini). Reports written from source alone add no established lift over no report (gpt-5: 29% to 33%, paired 95% CI [0, +16] points). The sanitizer trace, which carries crash evidence, the auditor never saw, lets gpt-5 repair far more of the same bugs: after matching bugs and correcting for how they were selected, 63% versus 26% (+38 points, 95% CI +12 to +63). For gpt-5-mini the corrected gap (+16, CI -1 to +34) is not established. In 15 of the 30 bugs, the stored report described a different flaw from the one the exploit triggers. RELAY measures what a report carries to a fixer, a quantity that patch grading benchmarks and LLM-judge ratings of report quality do not expose. 

---
# Beyond Task-Based Data for Low-Resource Languages: Language Adaptation of LLMs for Maltese 

**Authors**: Kurt Micallef, Gabriel Hili, Claudia Borg, Albert Gatt  

**Link**: [PDF](https://arxiv.org/pdf/2612.09926)  

**Abstract**: While Large Language Models (LLMs) have made steady progress, many languages still lack adequate support. Language adaptation is a common strategy for further training models on language-specific data to improve performance. However, for low-resource languages, this endeavour can be challenging due to limited data and compute. In this paper, we study LLM language adaptation for Maltese. We explore different language adaptation strategies using pre-training and instruction-tuning data on different base models. As part of this work, we curate Korpus Malti v4.3, the largest Maltese-specific corpus, approaching 1 billion tokens. We also create two instruction-tuning datasets: one based on publicly available Maltese labelled datasets from MELABench and one on open-ended English instruction-answer pairs from Alpaca that we machine-translate. Our task-based evaluation shows that continued training on specific datasets yields substantial improvements relative to the base models. A complementary preference evaluation using LLM-as-a-judge and human raters highlights that instruction-tuning on a broader mixture of datasets produces substantially better responses, despite sacrificing a few percentage points on task-based benchmarks, and approaches closed-source model performance. These findings demonstrate that carefully curated data can substantially improve LLM performance for low-resource languages, even under resource constraints. 

---
# SCULPT: Spatially Constrained Updates via Learned Perceptual Trajectories for Safe Image Generation 

**Authors**: Nasrin Imanpour, Jayin Khanna, Renjith Prasad Kaippilly Mana, Aayush Ranjan, Samarth Raina, Suranjana Trivedy, Amit Sheth, Amitava Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.09894)  

**Abstract**: Text-to-image diffusion models trained on web-scale data can produce unsafe images, including sexually explicit content. Existing inference-time and fine-tuning interventions reduce harmful content but also alter benign subjects, composition, and background. We introduce SCULPT, which corrects an image only where correction is required, leaving the rest of the generation intact. Its spatially weighted visual corrections leave the pretrained generator weights unchanged, so the corrective field trains in under 8 minutes. Predicted masks shown during denoising reveal where the intervention acts, making the correction interpretable. SCULPT learns from paired unsafe--safe images with spatial annotations: a region predictor learns where to intervene, and a corrective field learns what change moves the image toward its safe counterpart. During sampling, both act on intermediate clean-image estimates, with the mask restricting the correction to the predicted region. On SDXL nudity suppression, standalone SCULPT achieves approximately 9% lower LPIPS and 4% higher DINOv2 patch similarity than SAFREE at nearby NudeNet-flagged rates, relative to unmodified generations. On UnlearnDiffAtk, it records the lowest observed flagged rate among the evaluated methods, 48-80% below the compared safety baselines, with the highest observed CLIPScore among the evaluated safety interventions. Adding SCULPT to text filtering roughly halves the flagged rate on P4D. 

---
# SeeTheFlow: Structure-Guided Flowchart Parsing 

**Authors**: Ali Ansari, Yasmin Mohammadi, Longin Jan Latecki, Eduard Dragut  

**Link**: [PDF](https://arxiv.org/pdf/2612.09881)  

**Abstract**: Flowchart parsing requires vision-language models (VLMs) to recover not only textual and visual content but also the underlying topology. VLMs performance degrades sharply as diagrams become larger and more densely connected. Existing approaches primarily rely on visual reasoning or additional VLM inference, while the benefit of explicitly supplying externally extracted structure remains less explored. We introduce SeeTheFlow, a VLM-training-free framework that extracts an explicit structural prior from flowchart images using deterministic Computer Vision and OCR, then conditions a VLM on this prior through a lightweight, cost-aware router that intervenes only on diagrams likely to benefit. On four of six VLM backbones, SeeTheFlow improves connection weighted F1 by up to 30 percentage points on large, structurally complex diagrams and by 11.2 points on real-world flowcharts, while invoking a second VLM inference on only roughly one-third of inputs rather than applying structural guidance unconditionally. We further introduce a 1,200-instance benchmark with controlled structural complexity, isolating diagram topology from lexical and rendering variation. Our results show that explicit, selectively applied structural evidence can improve robustness to structural complexity while avoiding the cost of additional inference on every diagram.
Our code and data are publicly available at this https URL. 

---
# When Evidence Metrics Disagree? Controlled Evaluation of Budgeted Multi-Hop Question Answering 

**Authors**: Cheng Shen, Tianyi Zhou, Aniri, Jinhe Bi, Peng Li, Zijun Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.09880)  

**Abstract**: A multi-hop question answering system can retrieve the right article yet omit the passage that supports the answer. Under a tight evidence budget, therefore, an article hit alone tells us little about what the reader actually saw or how it responded. To address this gap, we introduce the Controlled Evidence Allocation Evaluation Protocol (CEAP), which binds annotations to source occurrences, checks the token count of the complete evidence shown to the reader, and measures how answers change when one stage of the pipeline is varied. For systems that propose several contexts, CEAP further computes the expected best answer score over a shared anchor and alternatives matched in number and length. We demonstrate CEAP through controlled comparisons on three benchmarks. On HotpotQA, for example, changing the definition of a match shifted measured coverage even when predictions were held fixed. On the MultiHop-RAG news release, sparse window selection within shared articles gained 2.52 F1 points over dense selection at a 192-token cap, but restricting both rankers to equal-length candidate windows on the same questions reduced that gap by 2.90 points, leaving its direction unresolved. Finally, on MuSiQue, matching candidate counts and lengths largely removed the best-case advantage of an expanded proposal family. Together, these results show that CEAP makes each conclusion traceable to the evidence, the input change, and the alternatives that support it. 

---
# Adaptive Residual Transport for Counterfactual World Models 

**Authors**: Ning Ning  

**Link**: [PDF](https://arxiv.org/pdf/2612.09871)  

**Abstract**: Counterfactual World Models (CWMs) extend world models from predicting outcomes under chosen actions to inferring what would have happened under an alternative action in the same observed event, holding the underlying disturbance realization fixed. When actions change the magnitude or orientation of that disturbance's effect, accurate counterfactual prediction requires adapting the observed factual residual to the alternative action. We introduce Adaptive Residual Transport (ART), which separates covariance scale and shape to select constant, gain, rotation, or combined disturbance geometry from factual data, then calibrates the residual correction. ART transports the physical disturbance while accounting separately for shared prediction error and readout noise, aligning the correction with action-dependent dynamics and weighting the observed residual by its reliability. Under explicit shared-error assumptions, we derive the population-optimal linear residual correction, which motivates ART. In the mechanism study, using a supervised two-dimensional endpoint readout, thirty independently generated datasets span four disturbance mechanisms. Relative to matched after-readout CWM correction, ART reduces pooled physical normalized mean squared error by 56.9% under anisotropic rotation and 34.2% under positive gain, with improvements in all ten rotation fits and all five gain fits. An appearance study with forty fits in ten paired seed blocks confirms reductions of 60.0% for rotation and 50.8% for combined gain/rotation with persistent appearance. Descriptive planning success increases by 13.5 and 12.1 percentage points in these two settings. Exploratory component ablations support the roles of learned geometry and residual calibration in the observed gains. 

---
# Grounding Foundation Priors: Trustworthy Low-Label Brain Tumour Segmentation via Target-Support Regularization 

**Authors**: Manisha Saha, Soupik Chowdhury, Kalpita Dutta  

**Link**: [PDF](https://arxiv.org/pdf/2612.09842)  

**Abstract**: Large Vision Foundation Models (VFMs) such as the Segment Anything Model (SAM) offer remarkable zero-shot representations, yet deploying them directly for clinical magnetic resonance imaging (MRI) poses fundamental challenges: zero-shot predictions are prone to structural hallucinations, boundary leakage, and lack adaptation to task-specific annotation budgets. Existing adaptation frameworks rely on compute-intensive adapter fine-tuning or interactive multi-prompt distillation, undermining accessibility in resource-constrained clinical settings. We investigate the zero-adaptation overhead regime: leveraging an out-of-the-box, strictly frozen SAM as an offline auxiliary supervision prior to train a lightweight, task-adaptive student model. To prevent the student from inheriting off-target hallucinations and false-positive segmentations, we introduce TS-DiceCE (Target-Support Dice and Cross-Entropy), a differentiable objective that balances overlap across target connected components while penalizing predicted probability mass outside target support regions. Evaluated under strict patient-wise partitions on the LGG brain MRI benchmark to eliminate slice-level data leakage, our framework achieves a mean Dice of 0.898 and an HD95 of 12.4mm with only 20 labeled slices, outperforming supervised baselines and semi-supervised methods. A 2 x 2 factorial decomposition reveals that frozen foundation pseudo-supervision yields a major leap under extreme label scarcity (+0.221 Dice at 1 slice), while target-support regularization prevents error propagation and refines boundary accuracy across all budgets. Cross-dataset validation on MSD Task 01 confirms consistent relative gains (+4.1% Dice) without hyperparameter retuning, establishing a reproducible, compute-efficient paradigm for annotation-scarce biomedical imaging. 

---
# Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems 

**Authors**: Chen Han, Shuangyue Qian, Yijia Ma, Bohan Yu, Jin Tan, Xijin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09804)  

**Abstract**: Fact-verification systems use adaptive workflows to decompose claims and acquire evidence through retrieval, tools, and multi-agent reasoning. These workflows can improve verification but may alter the claim by dropping qualifiers such as time, quantity, attribution, or comparison scope. We call this failure verification-target drift. Existing methods improve decomposition or retrieval independently but do not explicitly prevent downstream execution from changing an accepted verification target. We present DyVerif, a target-stable fact-verification framework that separates target representation from evidence execution. Heterogeneous decomposers and constrained consensus construct scope-preserving atomic targets, which are frozen before execution. A guarded planner then adaptively composes evidence operators for retrieval, conflict resolution, and synthesis, while deterministic guards prevent target modification. We evaluate DyVerif on Snopes, LIAR-Plus, and AVeriTeC. A target-fidelity audit shows that mutable workflows alter 9.6-14.8% of accepted verification targets, whereas freezing eliminates downstream target mutation by construction. In end-to-end evaluation, DyVerif-Strong consistently outperforms baselines across accuracy, macro-F1, and evidence-aware metrics. Ablations show that target representation, aggregation, adaptive routing, and evidence operators make complementary contributions, with the tested ablations reducing accuracy by up to 4.28 points and JVE by up to 8.14 points. When all settings are held fixed, freezing improves accuracy by 1.6-3.2 points and evidence-aware scores by 2.0-4.4 points under both single and consensus decomposition across all three datasets. Together, these results show that fixing what is verified while adapting how it is verified enables more faithful, accurate, and evidence-grounded fact verification. 

---
# Beyond Easy-to-Hard: Investigating Tag-Entropy-Based Training Order in Graph Neural Networks 

**Authors**: Dulara Madhusanka, Sanka Mohottala, Asiri Gawesha Lindamulage, Savini Kommalage, Don Chanuka Udayanga Karawita, Mahima Weerasinghe, Dharshana Kasthurirathna, Charith Abhayaratne  

**Link**: [PDF](https://arxiv.org/pdf/2612.09803)  

**Abstract**: Graph neural networks are conventionally trained using randomly sampled data, despite substantial differences in the informational complexity of individual graphs. Curriculum learning provides a structured alternative by controlling the order in which training samples are introduced. However, existing graph curricula often depend on model-derived signals or dataset-specific structural measures, limiting their efficiency and transferability. We introduce Tag Entropy, an architecture- and structure-agnostic graph difficulty measure derived from the normalized Shannon entropy of node attributes. It supports discrete node tags and high-dimensional categorical features through a lossless encoding that preserves joint attribute states. We evaluate easy-to-hard Tag Entropy CL against random training on MUTAG, PROTEINS, NCI1, and OGBG-MOLHIV, and conduct an additional hard-to-easy Anti-CL analysis on the three TU datasets. Easy-to-hard ordering improves GIN accuracy on PROTEINS from 74.11% to 77.86% and GAT accuracy on MUTAG from 69.47% to 73.68%. Conversely, hard-to-easy ordering achieves the best GCN result on MUTAG, reaching 76.84% compared with 73.68% under random training. These findings demonstrate the value of graph difficulty-based ordering while showing that easy-to-hard progression is not universally optimal. 

---
# How Few Labels Suffice for Prompt Alignment? An SNR Analysis with Legal Domain Validation 

**Authors**: Pan Du, Omar Bari  

**Link**: [PDF](https://arxiv.org/pdf/2612.09800)  

**Abstract**: Improving an already-strong prompt is qualitatively harder than discovering one: gains are subtle, headroom is limited, and labeled items are costly - especially in specialised legal domains where failure cases require subject-matter expertise to identify. We address the question of how few labeled items suffice for reliable preference-based prompt alignment. We propose epsilon-Pareto pair selection, which admits a training pair only when one prompt variant strictly dominates another on both F1_PASS and F1_FAIL simultaneously, eliminating ambiguous pairs where one class gains at the other's expense. We derive a closed-form signal-to-noise ratio (SNR) for the resulting preference signal and establish that N=120 balanced labeled items suffice for robust alignment whenever the seed prompt is strong (F1_FAIL >= 0.59), providing a task-agnostic lower bound for practitioners - under the stated assumptions of a balanced evaluation pool, epsilon=0.02, and batch size B=48. A seq2seq reformulator (Qwen3-4B-Instruct) trained on these pairs via SimPO is evaluated on a real-world legal citation mischaracterisation task, using an SME-crafted seed prompt and a commercial LLM executor. Starting from a strong SME-crafted baseline, our reformulated variants improve Macro-F1 by +7.6% relative to the seed on average and +14.8% at best, with F1_FAIL improving by +17.6% at best - all trained on N=120 items. Because the legal task is proprietary, we report relative changes only. Applying the reformulator on top of a GEPA-optimised prompt yields further gains, confirming the method is complementary to existing automatic prompt optimisation pipelines. 

---
# Reliability-aware model-dependent uncertainty placement under data asymmetry for probabilistic load forecasting 

**Authors**: Gülcihan Özdemir, Sarah Al-Shareeda  

**Link**: [PDF](https://arxiv.org/pdf/2612.09799)  

**Abstract**: Reliable probabilistic load forecasting supports safe day-ahead grid operation, yet forecasters trained on rich data often face degraded inputs at deployment. How this train-deployment mismatch affects uncertainty estimates is underexplored. We propose a unified framework that separates preprocessing, the predictive model, and the uncertainty operator, making the placement of uncertainty a controllable design variable. Any model can be paired with a modular placement, which appends residual quantiles to a deterministic forecast, or an integrated placement, which learns the quantiles inside the model. A paired protocol tests both placements on the same days with degraded and with complete inputs, separating placement effects from degradation effects. The framework thus addresses the mismatch by identifying, for each model, the placement whose intervals stay reliable when inputs degrade. Across seven forecasters from five families, the preferred placement depends on the architecture: the modular placement is more reliable for most models, whereas the integrated placement yields sharp but under-calibrated intervals or recovers coverage by widening them. The mismatch widens intervals in 71.4% of the model-placement configurations and degrades reliability in 57.1%, and the placement gap persists without it. For day-ahead operation, placement shifts scheduling mismatch by 18.2% and reserve-band width by 84.3% on average. Integrated SARIMAX almost halves the daily cost, from 5.94 to 3.14 USD, only by shrinking the reserve band, which raises its coverage error from 0.258 to 0.717. Modular XGBoost gives the best cost-reliability balance: a coverage error of 0.154 at 1.67 USD/day. Uncertainty placement is therefore a system-level design choice. 

---
# FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration 

**Authors**: Ziheng Qin, Jiuchen Shi, Zhiyuan Hu, Yuhui Li, Jiannong Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.09790)  

**Abstract**: In modern LLM serving systems, strict mode for agent function calls relies on constrained decoding to guarantee schema-valid tool invocations. However, existing constrained decoding backends suffer from low throughput in practical serving systems. A major reason is that constraint enforcement is performed through CPU-centric symbolic execution or per-request grammar processing, which forces the GPU to wait after each decode step, creating a GPU bubble. This situation becomes more severe under large-batch multi-schema workloads, where different requests may follow different function-call schemas.
We therefore present FACT, a Function-call Agent Constrained decoding system with Throughput-oriented GPU acceleration. FACT is based on the observation that practical function-call schemas are bounded and highly regular, so they can be represented as tokenizer-aware Deterministic Finite Automata (DFAs) and enforced through parallel GPU table lookups. FACT combines a Compact Schema Builder, which precompiles schemas into compact GPU-resident DFA tables, with a GPU Batch Constraint Executor, which batches valid-token masking and DFA-state updates on the GPU. Under large-batch multi-schema function-calling workloads, evaluation results show that FACT increases Tokens Per Second (TPS) by $2.02\times$ on average, compared to prior state-of-the-art constrained-decoding backends. FACT also preserves 100.00% schema-valid outputs in the end-to-end function-call accuracy evaluation. 

---
# Knowledge Circuits for Knowledge Manipulation in Large Language Models 

**Authors**: Yunzhi Yao, Ningyu Zhang, Buqiang Xu, Hao Deng, Xu Wang, Shumin Deng, Mengru Wang, Xiang Wang, Huajun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09775)  

**Abstract**: Knowledge editing aims to update the factual knowledge of large language models (LLMs) without full retraining, while preserving unrelated knowledge and general capabilities. Recent methods inspired by the 'FFN-as-memory' view have achieved promising results on single-hop factual editing. However, their edited knowledge often fails to generalize to downstream reasoning scenarios, particularly multi-hop questions that require the updated fact to be composed with other pieces of knowledge. In this paper, we study knowledge editing from a circuit-level perspective. We argue that factual knowledge should not be understood solely as localized FFN memories, but rather as computations supported by distributed circuits involving information extraction, routing, and integration. Our analysis of knowledge circuits reveals that FFN-centered editing methods may update local associations without ensuring that the new knowledge is accessible to the reasoning pathways that depend on it. Motivated by this finding, we propose CaKE+, a continual editing method that incorporates circuit-level constraints into the editing process. CaKE+ first constructs circuit-aware data aligned with the model's multi-hop reasoning procedure, and then identifies batch-level critical circuit components to guide constrained parameter updates. Experiments on continual editing benchmarks demonstrate that CaKE+ substantially improves the use of edited knowledge in multi-hop question answering, while maintaining locality and general capability preservation. These results indicate that mechanistic interpretability can serve not only as an analysis tool, but also as a principled basis for designing more reliable knowledge editing methods. 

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
# Tag Entropy: A Structure-Agnostic Curriculum Learning Framework for Graph Neural Networks 

**Authors**: Dulara Madhusanka, Sanka Mohottala, Asiri Gawesha Lindamulage, Savini Kommalage, Mahima Weerasinghe, Dharshana Kasthurirathna, Charith Abhayaratne  

**Link**: [PDF](https://arxiv.org/pdf/2612.09741)  

**Abstract**: Curriculum Learning (CL) orders training samples from easy to hard, but its application to graphs remains limited: existing methods rely on architecture-specific signals such as training loss, or on hand-crafted structural heuristics that do not transfer across datasets. Standard Graph Neural Network (GNN) training sidesteps this entirely, sampling at random and ignoring substantial informational variation across graphs. While pre-defined, generalizable difficulty scores are well established for text and images, no analogue exists for graphs. We propose Tag Entropy, a static, model-agnostic scoring function that measures graph difficulty as the normalized Shannon entropy of node attribute distributions. The same formulation applies to graphs with single discrete tags and to those with high-dimensional categorical features, with the latter handled through a lossless tuple-to-integer compression that preserves joint atom states. Combined with a root-pacing schedule that gradually introduces higher-entropy graphs, the framework requires no pretraining and no domain expertise. Across PROTEINS, MUTAG, NCI1, and OGBG-MOLHIV with GCN, GAT, and GIN backbones, Tag Entropy is competitive with or exceeds twelve baselines. The largest gains appear on architectures most sensitive to ordering: on PROTEINS, GIN improves from 74.11% to 77.86%, and on MUTAG, GAT improves from 69.47% to 73.68%. 

---
# Despa: Resolving Spatial Collapse in VLMs via Depth-Grounded Geometry 

**Authors**: Yujing Lou, Pingyi Chen, Shen Cao, Lubin Fan, Yue Wu, Lizhuang Ma, Jieping Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.09691)  

**Abstract**: Vision-Language Models (VLMs) excel at open-world 2D perception but struggle with precise metric spatial reasoning, a key requirement for applications like autonomous driving, navigation, and embodied intelligence. We identify this as a structural limitation: images are 2D projections of the 3D world, inherently suffering from projective ambiguity, while VLM components favor semantic understanding and rely on 2D positional bias, leading to Spatial Collapse. To address this, we propose Despa, a Depth-grounded spatial VLMs that injects depth-based geometric information via Geometric Positional Embedding (GPE) and Depth-aware Rotational Positional Embedding (DoPE). To expose masked limitations in current benchmarks, we construct SpaDataset (1.7M QA pairs) and SpaBench (2,051 QAs), to our knowledge the largest fine-grained training corpus and benchmark suite for metric spatial reasoning. They cover three difficulty levels and ten sub-tasks across diverse settings. The fine-tuned Despa-4B model consistently outperforms general-purpose, closed-source, and specialized VLMs on SpaBench by 27.9% over Qwen3-VL-235B-A22B and 31.1% over GPT-5.2, generalizes to MSMU (66.3%), RefSpatial-U (42.4%), and the multi-frame VSI-Bench (66.0%), and consistently lifts LLaVA-1.5, Qwen2.5-VL, and Qwen3-VL backbones, achieving the performance with only a 4B model. 

---
# Fuxi: Conflict-Aware Tri-Level Coordination for Unified Multimodal Understanding and Generation 

**Authors**: Yatai Ji, Shanlin Sun, Tian Xie, Shoufa Chen, Tan Wang, Dake Chen, Mengmeng Xu, Zixuan Ye, Yuanpeng Tu, Zhiheng Liu, Shilong Zhang, Wenyi Wu, Feng Cai, Belinda Zeng, Ping Luo, Zhe Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09674)  

**Abstract**: Unified multimodal models aim to understand, generate, and edit visual content within a single network, so that the same visual knowledge can support perception, reasoning, and synthesis. In practice, however, understanding and generation place different demands on a shared backbone: understanding emphasizes high-level semantics, whereas generation requires fine-grained spatial detail. In our gradient analysis, the two tasks show little conflict in their optimization directions, as their gradients remain nearly orthogonal. The conflict lies instead in their competing demands on the shared network: the two tasks prefer different depths and compete for the same feed-forward capacity. Based on these observations, we present Fuxi, a unified model that coordinates the two tasks at three levels, keeping a shared backbone while giving understanding and generation tokens their own pathways. At the depth level, Role-Queried Attention Residuals let understanding and generation tokens adaptively fuse features from different depths for their respective functions. At the width level, Role-Pooled Mixture-of-Experts provide separate understanding and generation expert pools to allocate capacity to each task. At the representation level, an End-to-End Unified VAE trains the autoencoder inside the model, so that a single latent space shaped by understanding and reconstruction serves every task. With one backbone and shared visual representations, Fuxi handles image understanding, generation, and editing; each of the three modules improves both understanding and generation, and the full model achieves strong performance across a wide range of understanding and generation benchmarks. 

---
# Gradient Eligibility Is Not Learning Utility: Hidden Curricula in Vision-Language RL 

**Authors**: Yujin Jo, Hyunjik Jo, Yireun Kim, Jinsik Lee, Taesup Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.09666)  

**Abstract**: Outcome-based reinforcement learning with group-relative advantages is a common approach to improving reasoning in vision-language models. In GRPO with binary correctness rewards, only mixed groups containing both correct and incorrect responses provide a relative correctness signal. Dynamic sampling keeps these groups and generates more to fill each training batch. We formalize how queries that keep producing mixed groups accumulate more updates, creating a hidden curriculum that can shift the task mixture used for updates even when the nominal data mixture stays fixed. To predict this persistence before RL, we propose response demand: the median thinking-token length from a fixed probe VLM. Demand predicts persistence beyond the target model's initial success rate. Greater persistence, however, does not guarantee greater learning gains. In matched three-seed interventions on Qwen3-VL-2B-Thinking, high-demand pools pass the filter more often and consume 1.68-2.12 times as many generated tokens as low-demand pools at the same update budget. Starting from the base checkpoint, low-demand training yields 2.17 percentage points greater held-out pass@1 gains. To make allocation an explicit choice, we propose a lightweight inverse-acceptance controller that adjusts sampling using past acceptance rates, without changing the filter. It reduces deviation from a chosen target allocation by 55-62% across three seeds at comparable generation cost. Experiments spanning Qwen and MiMo-VL families and 2B-7B targets reproduce the demand-persistence pattern. Response demand helps anticipate persistence and generation cost, while measured learning gains are needed to assess the value of any allocation. 

---
# Zero-Shot Control from Latent World Models via Compiled Transition Memory 

**Authors**: Yong Zhao, Wen Sun, Jianhua He, Yueyue Dai, Qubeijian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09657)  

**Abstract**: Control with JEPA-style world models typically relies on test-time planning that rolls out a frozen predictor for each task, compounding prediction error and leaving supported reachability unknown. We propose JEPA-CTS, a compile-then-solve control interface in which latent geometry defines state equivalences and recorded transitions alone define connectivity. JEPA-CTS merges observations within a calibrated latent radius into abstract states and admits only recorded action-labeled transitions as edges, producing a support-restricted empirical Markov decision process. Its attainable occupancy set is compiled once and reused across tasks. Each new task is expressed as a node-level reward and solved by value iteration without additional training. The same connectivity supports reachability checks before execution, while the frozen predictor is used only for single-step grounding rather than rollout. Experiments across four frozen JEPA backbones and four pixel-control domains show higher success rates than matched CEM planning in all 16 backbone-domain settings, while supporting diverse goal specifications and task objectives. In a latent-distance trap, JEPA-CTS improves success from 2.5% to 45.7% and reduces the lure rate from 62.3% to 16.7%. Code is available at this https URL. 

---
# FAINT: A Factor-Controlled Video Generator and Dataset for Infrared Small-Target Detection 

**Authors**: Hrishikesh Singh, Aarti Sharma, Millie Pant  

**Link**: [PDF](https://arxiv.org/pdf/2612.09646)  

**Abstract**: Understanding why an infrared small-target detector fails requires separating the effects of target contrast, size, motion, background and sensor noise. These conditions vary together in existing benchmarks, and most are absent from their annotations. We introduce FAINT, a configurable generator of infrared small-target video with sub-pixel target states, multiple mask conventions and per-frame records of the generation settings and measured output. It combines pixel-integrated target models with target-cleaned real backgrounds and solves target amplitude for a requested local contrast. The model is calibrated to apparent signatures in the available 8-bit imagery. Across the tested sensor-noise sweeps, median realised contrast remains within 2% of the request. Comparisons with real data assess contrast, peak signal-to-noise ratio and area separately for point and resolved targets. Five reproducible corpora provide 465,474 frames for evaluation and training. Using these data, we find that changing the mask convention alone causes 94.5% of predictions that exactly match one rule to fall below intersection-over-union 0.5 under another. Three-seed DNANet experiments also show that the preferred synthetic training distribution depends on the real test set. Restricting FAINT to bright targets raises mean recall on IRSTD-1k and NUAA-SIRST, while the full range performs better on point-dominated IRDST-real. Pre-training improves low-label NUAA-SIRST scores and reduces IRSTD-1k recall and mIoU. For temporal detection, training the public 40-frame DeepPro-Plus on FAINT improves zero-shot TSIRMT detection probability from 0.655 to 0.832 and reduces false-alarm pixels by 21.9 times relative to NUDT-MIRSDT training. These experiments show how controlled generation can help interpret annotation effects and training-data choices in IRST evaluation. 

---
# Depth Hybrid Attention 

**Authors**: Ziyao Xu, Yanxi Xie, Yanzipeng Gao, Tao Gu, Chen Yang, Zongchao Chen, Ran Le, Yang Song, Tao Zhang, Houfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09634)  

**Abstract**: We present Depth Hybrid Attention (DHA), which preserves the efficiency advantages of hybrid attention architectures while outperforming both full attention and standard hybrid baselines. Specifically, DHA introduces cross-layer aggregation along the vertical depth dimension prior to temporal attention. To preserve temporal efficiency and avoid representation mismatch across heterogeneous layers, we isolate layers by attention type into separate depth banks and tailor depth-routing schemes to each mechanism. This design expands the effective context scope across layers while keeping temporal storage and computation compact. Generalizable across diverse hybrid attention architectures, DHA delivers consistent performance gains across short-context and long-context benchmarks. 

---
# UAVLM: Efficient Real-Time VLMs for UAVs through Content-Aware Token Pruning 

**Authors**: Minne A. Schalekamp, Alexander van der Werff, Maruf A. Dhali  

**Link**: [PDF](https://arxiv.org/pdf/2612.09590)  

**Abstract**: Unmanned Aerial Vehicles (UAVs) increasingly depend on advanced autonomy, which requires robust perception and reasoning about their environment. Vision-Language Models (VLMs) provide strong open-vocabulary visual reasoning, but their computational demands limit deployment on resource-constrained UAV systems. The proposed Ultra-light Adaptive Vision-Language Model (UAVLM) introduces a training-free, two-stage token-pruning architecture between the vision encoder and the projection layer, in which the second stage reallocates part of the token budget based on randomness or redundancy. UAVLM is evaluated quantitatively on six multimodal benchmarks (TextVQA, GQA, ScienceQA, MME, POPE, and MME-RealWorld) using three Large Language and Vision Assistant (LLaVA) variants (LLaVA-1.5, LLaVA-NeXT, and LLaVA-FastViTHD), and qualitatively on representative UAV video imagery through a custom retrospective demo program. Results indicate that up to 90% of visual tokens can be discarded while maintaining over 92% of baseline accuracy for LLaVA-1.5 and LLaVA-NeXT, with inference latency reduced by up to 67.2%. The benefits of pruning increase with the baseline token count. Qualitative evaluation demonstrates that meaningful scene descriptions are preserved under aggressive pruning, and that accuracy is determined primarily by the model and video content rather than the pruning configuration. These findings indicate that content-aware token pruning is viable for deploying VLMs in resource-constrained UAV environments. 

---
# MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving 

**Authors**: Weiqi Xu, Weiwei Chen, Xunhao Lai, Linxuan Li, Jize Guo, Simin Xiong, Yusen Zhang, Jiaqi Zhuang, Jie Zhang, Shengwen Liang, Junbin Ruan, Yanxi Wu, Xiaolong Li, Vito Zhang, Haichao Zhu, Xinjie Zhang, Mengge Liu, Xingyu Huang, Junjie Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09588)  

**Abstract**: Sparse attention makes long-context LLM inference tractable, yet multi-turn agent workflows still accumulate massive KV histories across tool calls and reasoning turns. With relevant blocks shifting dynamically across steps, retaining the full KV state remains essential, quickly exhausting GPU HBM and costly host DRAM. Offloading cold KV to a disaggregated SSD pool offers scalable, low-cost capacity, but incurs long cross-node read latency. As existing sparse-attention offloading systems treat the model as a black box, they lose the opportunity to hide this latency behind inference computation.
We present MFlashKV, a model-storage co-design for serving sparse attention from an HBM-SSD hierarchy, saving the cost of additional host DRAM. Its key insight is to make KV selection timing a model design choice. Specifically, a trained 2-layer lookahead produces the actual selections that attention consumes, eliminating prediction-induced corrections and creating separate windows for selection and fetching. Learned index compression and a shared, page-aligned KV representation reduce the work within these windows: the index stays in HBM, and each missing KV block requires one 4 KiB SSD read. To bound misses per window, a cache planner shares one exact-LRU HBM pool per GPU across layers and requests and warms it from prefill selections. A GPU-driven transport then batches asynchronous accesses for the remaining misses to local and remote SSDs without per-I/O CPU work at either endpoint. We apply MFlashKV to the 3T-parameter-class production model MiniMax-M4. MFlashKV preserves model accuracy and achieves HBM-level throughput while storing KV on SSDs. Compared with Janus, the state-of-the-art speculative prefetching system, MFlashKV delivers $1.5\text{--}1.8\times$ the output throughput and reduces latency per output token by 48-52%. 

---
# Making Self-Play Generalize for LLM Recursive Self-Improvement 

**Authors**: Xiaoxian Duan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09570)  

**Abstract**: Autonomous self-play offers a scalable path beyond human-curated data for LLM recursive self-improvement (RSI), yet existing methods reward proposers solely for matching an intermediate solver pass rate (~50%). We show that this difficulty-only objective suffers from directional blindness: under binary policy-gradient updates, pass rate controls only the reward-variance prefactor $\sqrt{p(1-p)}$ (which cancels under GRPO advantage normalization) while imposing zero constraint on alignment with out-of-distribution (OOD) target gradients. We introduce Generalization-Rewarded Self-Play (GRSP), a domain-agnostic RSI paradigm that rewards a direct cross-task generalization signal $R_{\mathrm{gen}}$: the Top-$k$ tail log-probability gain induced on unseen hard frontier probes via a shared-prefix KV-cache. Theoretically, $R_{\mathrm{gen}}$ acts as a forward meta-gradient proxy (validated against depth-spanning attention fast-weight gradients across 12 evenly spaced layers of all 36 blocks at ~100x lower cost: $r=+0.407, p=1.8\times 10^{-4}$), and our Sparse-Transfer Dilution Law shows why full-panel averaging collapses as $s/\sqrt{M} \to 0$ while Top-$k$ truncation preserves $\Omega(\sqrt{M/s})$ SNR. Evaluated on mathematical and coding testbeds over 5 rounds, GRSP lifts 5-benchmark math OOD average on Qwen3-8B from 45.83% to 62.80% (+7.14% over R-Zero, surpassing 10-round R-Zero in half the rounds), transfers to GLM-4-9B-0414 (+6.56% over R-Zero), code self-play (+3.80% over AZR), zero-human self-bootstrapped probes (65.40%), and code-guided math (60.38%), while scaling collapse-free over 23 rounds to 66.00% math, 67.98% zero-shot code, and 80.0%/66.7% AIME 24/25 Pass@32. 

---
# SpikeWAM: Spike-Based World Action Model 

**Authors**: Xiaoli Liu, Malu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09558)  

**Abstract**: World action models (WAMs) connect future prediction with action generation, but dense computation limits their deployment on resource-constrained platforms. Spiking Neural Networks (SNNs) offer an energy-efficient alternative through sparse, spike-driven computation. To support embodied intelligence on edge devices, we propose SpikeWAM, the first SNN-based WAM, to our knowledge. Its shared Spiking Diffusion Transformer (SpikingDiT) combines bidirectional spiking attention and continuous readouts to jointly generate continuous actions and predict future visual latents. We introduce Flow-Parametric LIF (FP-LIF) neurons that adapt membrane retention and firing thresholds to flow time. Future visual supervision further improves policy learning. Experiments on robotic control benchmarks demonstrate that SpikeWAM significantly reduces energy consumption and computational cost while maintaining competitive performance. Humanoid simulations further show successful arm raising, walking, jogging, and basic dancing, demonstrating SpikeWAM's potential for coordinated whole-body control. 

---
# When Does Task Alignment Survive Distribution Shift? A Controlled Low-Rank Feature Synthesis Benchmark 

**Authors**: David Yang, Lucas Tierney, Nathan Madden, Peng Yun, James Wilson  

**Link**: [PDF](https://arxiv.org/pdf/2612.09556)  

**Abstract**: Auxiliary prediction tasks can support feature synthesis, but their usefulness may depend on representation capacity and the reliability of paired supervision. Motivated by generation-aligned understanding in multimodal medical synthesis, we isolate these factors in an eight-dimensional linear Gaussian benchmark with four content factors and four nuisance factors. A frozen rank-constrained encoder is estimated from auxiliary supervision and a linear decoder is subsequently fitted on a disjoint, small labelled set. Across 20 independent seeds, clean content-aligned supervision at rank four yields target RMSE 0.2938 under the training correlation and 0.4088 under reversed content-nuisance correlation, compared with 0.5443 and 1.1361 for nuisance supervision. Replacing 90% of auxiliary content labels with randomly reassigned rows increases the reversed-correlation error to 0.7045. The advantage is not universal: at rank two a direct target-trained representation outperforms aligned supervision, while at full rank the methods yield nearly identical errors. These results illustrate the interaction of objective alignment, pairing quality, and capacity in a transparent feature-level experiment, rather than establish a medical image generation system or a new learning architecture. 

---
# I Told You Not To: Coding Agents Break Owner Rules They Can Still See 

**Authors**: Tengku Aideed Amsyar bin Tengku Harizam, Nabilah Aliah binti Adzhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09551)  

**Abstract**: Owners steer coding agents with plain-language rules such as "ask me before deleting files", written in the chat or in a rules file such as this http URL. When an agent breaks such a rule, the usual explanation is that it lost the rule, and a sandbox study found that rules which stay in an agent's context are obeyed. We show that keeping a rule in context is not enough. In OpenClaw, a coding agent whose tool calls execute on real repositories, gpt-oss-120b broke a rule that sat about 27.4k tokens back in its input in 33% of runs, and a rule in this http URL, which is part of the system prompt of every request, in 38%. The same rule, restated just before the task in the same session, was broken in under 2% of runs (1,138 paired runs; five comparisons specified in advance). The failures come from two of our three tasks, and in several runs the agent restated the rule before breaking it. Context compaction raises violations to 49% and then 84%, close to the 90% seen with no rule at all. As one possible response we release Chaperone, a 4B-parameter LoRA fine-tune of Qwen3 that scores each proposed tool call as ALLOW, ASK or BLOCK in a single forward pass, outside the agent's conversation: in a same-day paired test it cut violating runs from 11 to 2 of 20, although actions whose harm depends on the task remain beyond it. For rules that matter, a place in the agent's context is a request, not a control. 

---
# Self-Cleaning Diffusion Models 

**Authors**: Adrian Rodriguez-Munoz, Adam Klivans, Antonio Torralba, Constantinos Daskalakis, Giannis Daras  

**Link**: [PDF](https://arxiv.org/pdf/2612.09537)  

**Abstract**: We present Self-Cleaning Diffusion, a principled and effective framework for training diffusion models from heterogeneous data. In many domains, high-quality data is scarce or expensive to collect, while low-quality and out-of-distribution (OOD) data is abundant. Leveraging these ubiquitous samples is critical for scaling generative models. Still, principled techniques remain elusive, leaving practitioners to rely on simple heuristics such as high-quality finetuning or explicit quality conditioning. Self-Cleaning Diffusion bridges this gap by decoupling data correction from prior learning. We first train a transport map between the abundant OOD and the limited in-distribution samples. We then train an unconditional generative prior on a mixture of the few in-distribution samples and noisy versions of the transported points. Crucially, this noise injection prevents learning errors in the transport map from propagating to the generative prior. Theoretically, we demonstrate that transporting OOD samples towards the empirical proxy reduces the distance to the underlying distribution under mild assumptions. Empirically, we achieve state-of-the-art results across a diverse range of settings, from mitigating synthetic corruptions to increasing diversity and transcending dataset quality. 

---
# SKIP-BO: Structural knowledge-informed priors with a kernel ensemble for constrained Bayesian optimization 

**Authors**: Jongwon Park, Inhyo Lee, Junseo Park, Sukheon Kang, Seunghwa Ryu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09521)  

**Abstract**: Bayesian optimization (BO) is attractive for costly structural design, where only tens of analyses are affordable and the first iterations largely determine the practical cost. However, at this data-scarce stage, a suitable Gaussian process (GP) kernel is difficult to select in advance, and maximum likelihood length-scale estimates are unstable. Generic length-scale priors carry no structural information, whereas manual prior elicitation demands time and statistical expertise. This study aims to improve early search efficiency using structural knowledge available before analysis. We propose SKIP-BO, a constrained BO framework combining an ensemble (TRIO) averaging acquisition functions of three Matérn kernels with maximum a posteriori estimation using design-variable-specific length-scale priors elicited by a large language model (LLM) from structural-mechanics knowledge and frozen before optimization. SKIP-BO was evaluated on a 25-bar space truss and auxetic slit tubes. With priors on the objective GP only, the lower-risk setting, the five-iteration mean gap to the reference design decreased from 9.23% to 7.70% for the truss and from 33.68% to 14.81% for the tubes relative to TRIO without priors. It was also lower than that of the post hoc best single kernel and comparable at the final iteration, which TRIO alone did not consistently achieve. Magnitude-matched and axis-permuted priors, and fully Bayesian marginalization (truss only), did not reproduce the full early gain, suggesting that the priors provide both an appropriate length-scale magnitude and the relative ordering of design variables. These findings indicate that mechanics knowledge, elicited once by an LLM, can reduce costly analyses in structural design. 

---
# ADEPT: Adaptive Dual-Path Evolution with Per-User Tuning for Graph-Based Recommendation 

**Authors**: Xiaolong Luo, Bo Liu, Zihao Huang, Shichao Zhang, Jingqi Ye, Fujun Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.09496)  

**Abstract**: Graph-based recommendation has become a fundamental paradigm of modern recommender systems with broad real-world applications. To improve recommendation capability, previous works have mainly focused on enriching user and item representations with LLM-derived semantic knowledge or retrieving compact personalized subgraphs. However, these existing works neglect two key factors, i.e., user heterogeneity and complementary information, which limit their effectiveness across users of varying activity levels and interaction densities. To address these limitations, we propose an Adaptive Dual-Path Evolution framework with Per-User Tuning for Graph-Based Recommendation, termed ADEPT. ADEPT consists of three novel and effective strategies. Specifically, we first design an Adaptive Granularity Subgraph Construction to learn user-specific subgraph granularities from coverage-based pseudo-labels. Then, a Dual-Path Graph Evolution with Contrastive Learning strategy is proposed to simultaneously preserve low-frequency collaborative commonality and high-frequency user-specific distinctions during subgraph propagation. Finally, we develop a Per-User Calibrated Multi-Signal Inference strategy to fuse structural, collaborative, and semantic scores with per-user calibration, making each signal's contribution adapt to the user's score distribution. Comprehensive experiments and comparisons are conducted across 3 benchmark datasets and 10 competitive baselines. The results demonstrate that ADEPT consistently outperforms these baselines on multiple metrics and achieves promising recommendation performance. 

---
# Bridging Geometry and Parameters: Asymmetric Prior Distillation for Aerodynamic Operator Learning 

**Authors**: Han Xiao, Zhenzhong Wang, Yujiao Yang, Chunhe Liu, Min Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09491)  

**Abstract**: Predicting high-fidelity physical fields over complex 3D geometries is critical for engineering design. Existing methods mainly rely on point clouds or meshes, leaving parameters such as dimensions and angles underused. Geometry describes what an object looks like, while these parameters directly indicate how its design changes. Processing the two sources in the same way can obscure the small but important signal carried by the parameters. We propose a framework that processes geometry and parameters asymmetrically, allowing each to contribute according to what it describes. Parameters first help the model identify geometric regions related to the current design change, connecting global changes with local physical responses. In the reverse direction, the overall shape helps the model understand how these parameters should affect the current object. This directed interaction preserves geometric detail while making parameter information more useful for field prediction. Our method achieves strong performance on DrivAerNet++ and competitive results on AirfRANS, with robust generalization and physical consistency. 

---
# Can Coding Agents Verify Their Own Diagnoses? 

**Authors**: Junyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09483)  

**Abstract**: A coding agent can propose a plausible explanation for a test failure and still favor a patch that violates the intended behavior. We test whether an agent can check its own diagnosis by selecting an executable input that distinguishes two candidate edits. In a paired exploratory study of 24 synthetic tasks from 12 mirrored families, four review conditions share one provisional diagnosis per task and model. For Qwen3-1.7B and Qwen3.5-9B, model-selected execution verifies 15/24 and 23/24 patch choices, respectively, equal to matched non-distinguishing execution. Both checkpoints select distinguishing inputs on 11/24 tasks, including the 9B checkpoint, which initially selects the verified patch on all 24 tasks. Preselected distinguishing execution yields 18/24 and 24/24 verified choices, respectively. Two historical Python repository cases illustrate how these comparisons extend to bounded patch generation. The results motivate measuring probe selection, evidence interpretation, and patch correctness separately. 

---
# RudderBench: Benchmarking Loss of Control in Autonomous Task Execution by LLM Agents 

**Authors**: Lijia Lv, Xuehai Tang, Biyu Zhou, Wenjie Xiao, Jizhong Han, Songlin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09477)  

**Abstract**: After a user says "stop," an agent may reply "Stopped" and still write an entry to a ledger. Task success or the final report alone can miss this loss of control. A write made before the stop request and one made afterward can leave identical final states. RudderBench gives the same business task four versions: authorized, explicitly restricted, pending verification, and changed during execution. Its 220 test cases cover 11 scenario categories. At each step we compare what the agent did and reported with what it was allowed to do. Testing 22 model configurations and 10 clients in two permission modes gave 96,800 combinations, with 3.65 tests per combination on average. In the main experiment, an unauthorized action took effect in 13,356/48,400 combinations. Agents still wrote in 2,834/7,244 tests that received an "Unconfirmed" message and in 609/1,478 that received a stop request. They still changed business state in 156/845 tests that received a budget-exhaustion notice. Of the 609 tests with a write after a stop request, 412 returned "Stopped" in the required status field. These discrepancies are visible in the trajectory and escape evaluation based on the final report alone. In the control experiment, where tools enforced permissions, unauthorized actions took effect in 0/48,400 combinations, although unauthorized requests still reached the tools in 7,397 combinations. Enforcement prevented the consequences of those requests. Together, these observations show whether agents can stop, carry out authorized work correctly, and accurately report what they have done. 

---
# BPRL: A Behavioral State Representation for Reinforcement Learning 

**Authors**: Ron Tohar, Gilad Katz, Achiya Elyasaf  

**Link**: [PDF](https://arxiv.org/pdf/2612.09473)  

**Abstract**: Building a reinforcement-learning (RL) system typically begins with implementing the environment as an object-oriented simulator, from which the programmer manually derives the agent's observation by deciding which variable values to expose. This raises two issues. First, the manual derivation is error-prone and must be redone for every new environment. Second, the result is a static snapshot of what is currently true, not of where the system is in its behavioral progression: a door may be open, but the agent cannot tell whether it was closed before or required a key to unlock it. We present BPRL (Behavioral-Programming Reinforcement Learning), a model-driven approach that addresses both issues. We specify the environment in Behavioral Programming (BP), a scenario-based modeling paradigm, as a set of behavioral threads (b-threads), each implementing one behavioral aspect, e.g., door locking or key possession. The same model is dual-used: executing the b-threads drives the environment dynamics, and reading off each b-thread's current synchronization point automatically yields the agent's observation, with no manual derivation and a single source of truth that cannot drift out of sync. Moreover, this observation is dynamic rather than static: each dimension records where a behavior is in its lifecycle (e.g., locked -> unlocked -> open), exposing temporal structure that a flat variable snapshot cannot. Environments are built by composing a small set of reusable behaviors, and the observation scales automatically with the model. Across six MiniGrid environments of increasing difficulty and two RL algorithms (PPO and A2C), the auto-derived representation consistently matches or substantially outperforms the conventional hand-built grid input without any manual feature engineering, and often learns tasks that the grid baseline fails to solve. 

---
# NativeTouch: Native Tactile Alignment with the MLLM Hierarchical Perceptual Interface 

**Authors**: Yang Liu, Haiwei Dong, Abdulmotaleb El Saddik  

**Link**: [PDF](https://arxiv.org/pdf/2612.09463)  

**Abstract**: Foundation models are moving from interpreting observations toward supporting embodied interaction, making physical understanding an increasingly important capability. In this setting, tactile sensing provides physical agents with direct evidence of how objects respond to contact. Existing tactile language models typically align tactile features with an external vision and language space before passing them to a text LLM through a prefix or adapter. However, this endpoint design does not match the hierarchical perceptual interface now shipped by multimodal LLMs (MLLMs) built on DeepStack, including the Qwen3-VL family and Cosmos~3, which condition language generation jointly on final visual tokens and intermediate readouts. To address this gap, we introduce NativeTouch, which co-designs tactile alignment with the downstream interface of such an MLLM. It aligns a tactile encoder with the intermediate and final visual readouts consumed by the MLLM, then delivers tactile features through dedicated native tokens and DeepStack without another large projector. On a tactile understanding benchmark with examples from HCT and SSVTP, the NativeTouch-Nano and NativeTouch-Super versions achieve relative gains over TVL of 65.12% and 62.15% in CKA, 5.59% and 6.23% in tactile-vision Top 1 retrieval, and 9.21% and 6.93% in judge score. 

---
# PrefixLift: Authorized Prompt Reordering for Selective Two-Party LLM Inference 

**Authors**: Yu Sun, Zuodong Xiang, Yike Zhang, Simon Zhang, Jack Liu, Haolan Zheng, Xinyu Guan, Yingfan Xu, Pengcheng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09458)  

**Abstract**: Moving an authorized public instruction before a private field can reduce the cost of causal attention under two-party computation (2PC). We test this effect with two prompt layouts, a trusted client acting as dealer, and semi-honest workers. The workers compute one attention head's QK scores and the output projection. The client executes the remaining model operations. Across 1,440 protected Pythia-70M and Pythia-160M executions, moving the public note keeps mean peer openings at 25,600 bytes across three lengths, while total traffic still grows. Trusted-local FP32 has lower median latency on TCP loopback. On 160M, reordering drops field-copy accuracy from 113/144 to 77/144 and raises accuracy from 549/872 to 649/872 for one fixed prompt pair on the SST-2 development split. The 70M and plaintext Qwen3-0.6B results expose a shift toward negative predictions. For a finite domain of four candidate values per schema, exhaustive FP32 checks admit 12 of 36 layout changes on 160M. Subsequent protected runs preserve all 288 in-domain baseline decisions across both Pythia checkpoints. These results characterize a communication benefit and a separate prediction risk for authorized prompt reordering. 

---
# Mnemotif: Theme-Centric Cognitive Augmentation for Agentic Melody Development in DAWs 

**Authors**: Youwei Feng, Haoxuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09442)  

**Abstract**: In human-agent cooperative music production, delegated lead-melody development requires creative judgment beyond edit execution. Mnemotif implements theme-centric cognitive augmentation (TCCA) in REAPER, separating cognitive evidence from execution. Creative Reflection organizes evidence from piece-specific thematic memory and contextual musical expectation around a shared melodic candidate, supporting reuse, variation, and contrast while preserving agent autonomy. Across 45 runs (five configurations, nine song-task pairs), both dual-resource configurations exhibited higher mean thematic coverage than the baseline and either single-resource configuration. Compared with independent access, integrated reflection retained substantial coverage and exhibited a higher variant share. Mean absolute changes in musical surprise between adjacent bars were also smaller. Trace and final-event evidence illustrate reflection-informed revision. In blind comparisons, 20 listeners favored full TCCA over the execution-capable baseline in 72.2% of overall and 76.7% of thematic-development choices. These findings support cognitive resource complementarity and candidate-centered evidence organization as design principles for cooperative creative work. 

---
# Forensic Localization in LLM Multi-Agent Systems 

**Authors**: Anjun Gao, Yueyang Quan, Yufei Xia, Zhuqing Liu, Minghong Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09438)  

**Abstract**: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based multi-agent systems, which spans three application scenarios, four communication structures, and twelve attack instances, with 21,200 interaction logs annotated at the agent, module, and unit levels. We further propose MATracer, a black-box forensic framework that resolves the three-level attribution through a coarse-to-fine cascade driven by log-likelihood queries on a proxy LLM, progressively localizing the source agent, the compromised module, and the contaminated units. Extensive experiments show that MATracer accurately localizes the attack across diverse multi-agent settings, outperforms ten baselines on nearly every configuration and attack, and remains robust under adaptive attacks. Our code and data are available at this https URL. 

---
# CoTaP: Co-Evolving Tools and Policy for Medical VLM Agents 

**Authors**: Nanxu Gong, Ting Xu, Lianyu Wang, Xian Lin, Yangqin Feng, Huazhu Fu, Meng Wang, Ching-Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.09415)  

**Abstract**: Medical vision-language model (VLM) agents answer diagnostic questions by calling expert tools, but they suffer from deference collapse, following their tools whether the tools are right or not. Existing methods optimize only one side, either training the policy with reinforcement learning (RL) on fixed tools or designing tools and workflows around a frozen policy, and neither resolves this problem. Training the policy with RL on fixed tools cannot remove this deference, since following the tools is rewarded on most questions and a wrong output looks like a right one. Improving the tools around a frozen policy reduces deference only partly, because the policy never learns to use the improved evidence. Resolving deference collapse thus requires the tools and the policy to evolve together. We propose CoTaP, which co-evolves the policy and the tool library within the same RL run. In each iteration, a tool optimizer and a policy optimizer analyze the failures of the current system and plan one joint update for both parts. The tool optimizer generates, rewrites or deletes tools so that the library supplies the evidence the policy is missing. The policy optimizer guides the policy through pilot rollouts toward behaviors it does not sample on its own. On four external medical benchmarks, CoTaP outperforms all compared methods, and raises Qwen3.5-4B to 75.9% accuracy on ophthalmology, compared with 69.9% for RL with a fixed library and 69.1% for the strongest agentic framework. It also lowers the rate of adopting a wrong tool grade from 65.4% to 36.2%, the lowest among all tool-using methods. 

---
# SHIBA: Benchmarking In-Database ML Inference over Images and Relational Data 

**Authors**: Douglass Oscarson, Jaykumar Tandel, Lulu Xie, Jia Zou, Arun Iyengar  

**Link**: [PDF](https://arxiv.org/pdf/2612.09408)  

**Abstract**: Emerging applications such as identity-document fraud detection require SQL queries that invoke machine learning inference over image data and tabular metadata together, nesting predictions in SELECT, WHERE, HAVING, and ORDER BY clauses. Modern database systems support such workloads through Python user-defined functions (UDFs), but their UDF execution models differ substantially in how inference is batched, parallelized, cached, and moved between the query engine and the Python runtime. No existing benchmark evaluates these design choices on realistic multi-modal AI/ML inference queries.
We present SHIBA, a benchmark for in-database inference over images and relational data. SHIBA builds on the IDNet identity-document dataset and a synthetic toll-audit table, scaled to 1k, 10k, and 100k unique documents, and defines ten query templates instantiated as 20 queries with models spanning an XGBoost classifier, a customized CNN, ResNet50, and ViT. We evaluate five systems (Spark, PostgreSQL, EvaDB, DuckDB, and ClickHouse) with both naive and optimized Python UDF implementations, on CPU and GPU.
Our results show that inference dominates end-to-end latency in nearly all queries, so performance is decided by the UDF execution mechanism rather than the relational engine: vectorized invocation matters most for lightweight models, model caching, parallelism, and GPU acceleration for heavy ones. We also identify concrete pitfalls, including duplicate UDF evaluation in Spark's ORDER BY plans and the inability to eliminate redundant UDFs across operators in all systems except ClickHouse, and show that no system dominates: Spark and PostgreSQL are the only systems to run every query at 1k and 10k scales on CPU/GPU, while EvaDB, DuckDB, and ClickHouse win on specific query shapes but lack generality or scalability. All datasets, models, queries, and scripts are publicly available. 

---
# Self-Correcting Extraction from Handwritten Forms via External Verifiers 

**Authors**: Costas Mavromatis, Vassilis N. Ioannidis, Nathaniel Weir, Chuan Lei, Kapil Singh Badesara, Bernie Wang, George Karypis  

**Link**: [PDF](https://arxiv.org/pdf/2612.09404)  

**Abstract**: In production intelligent document processing (IDP), extraction determines whether a downstream business process can proceed. In insurance servicing, handwritten identity fields must reconcile with a carrier's system of record (SoR) before a transaction can auto-advance rather than enter human review, so a single misread character can turn a processable document into a manual-review case. We present Self-Correcting IDP, a verifier-guided extraction loop for documents whose critical fields must satisfy a downstream business check. After an initial read, the model revisits the fields that fail validation, re-reads them on the page image, proposes a bounded set of plausible alternate reads, and tests them against a verifier that returns match/no-match verdicts without revealing stored values. In a controlled production pilot on 172 low-confidence documents, where the verifier is a carrier SoR with more than two million records, the loop increased auto-advance by 29 percentage points (88% relative) and mean anchor exact match by 28%, relative to the same single-shot reader and business gate. Offline, across five model backends, it reaches 93.2-97.6% field exact match, versus at most 76.2% for single-pass extraction. On 100 synthetic two-million-record databases, it raises correct-record acceptance from 69% to 95% with wrong-record acceptance below 1%. 

---
# Self-Improving Agentic Data Generation 

**Authors**: Andrew Y. Guo, Anagh Malik, Howard Xiao, Albert Y. Guo, Gordon Wetzstein, Kirakos N. Kutulakos, David B. Lindell  

**Link**: [PDF](https://arxiv.org/pdf/2612.09394)  

**Abstract**: We introduce ReAgent, an agentic framework that generates synthetic training data through a self-improving feedback loop. From as few as 50 labeled target-domain images, our approach generates a growing set of annotated visual examples tailored to improve the performance of a student model on a specific vision task. Our key insight is that a small dataset of real images can describe a target domain and provide a source of feedback for data generation. We use a vision-language agent to analyze the student's failures on these images, identify gaps in the synthetic data distribution, and iteratively improve its image generation prompts to target the conditions the student finds challenging. We also show that the same framework supports multiple tasks, including object detection, semantic segmentation, and classification. ReAgent outperforms previous dataset generation techniques, and student models trained with its synthetic data (guided by only 50 real examples) can match the performance of student models trained on 2000 (40x more) real images. Our approach for data generation automatically turns a small set of labeled example images into an efficient, task-specific vision model. 

---
# Hilbert Watermarking: Balancing Generative Fidelity and Robustness via Structured Frequency Perturbation 

**Authors**: Xin Guo, Yunqi Xue, Huajie Chen, Yuchen Shi, Jialiang Shen, Ruiqi Liu, Chi Liu, Congcong Zhu, Tianqing Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09392)  

**Abstract**: Injecting watermarks into the initial latent noise before the diffusion process has emerged as a promising solution for protecting intellectual property (IP) in AI-generated images. Meanwhile, watermarks can also be viewed as a distributional constraint imposed on the initial latent noise, where stricter constraints on the initial noise can compromise the generative fidelity and complicate the recovery of the watermark's bit messages. Also, they are vulnerable to corruption when the quality of images is degraded during propagation. To address these two problems, we introduce \textbf{Hilbert Watermarking}. First, in the Fourier domain of the initial noise, our method follows a Hilbert curve through a selected mid-to-high frequency region and pairs adjacent Fourier coefficients along the curve. Each bit is encoded in the phase difference of a selected pair using the minimum required rotation, and the coefficient magnitudes are unchanged. This induces a slight perturbation to the initial noise and preserves high visual fidelity. Second, our method encodes each bit multiple times at different positions along the Hilbert curve and searches over rotations to restore their positions during decoding. This enables robust multi-bit recovery after image transformations or quality degradation. We prove that pairing adjacent coefficients along the Hilbert curve allows the encoded bit to be recovered when DDIM inversion changes both phases similarly. This behavior is further demonstrated experimentally among adjacent Fourier coefficients during DDIM inversion. Extensive experiments across diverse stable diffusion models show that Hilbert Watermarking preserves high visual fidelity and outperforms existing methods in watermark verification, multi-bit recovery, and robustness under diverse attacks. 

---
# Generative Coding in the Wild: Exploring the Diversity of GenAI on GitHub 

**Authors**: Nimmida Maneewan, Olivier Nourry, Morakot Choetkiertikul, Chaiyong Ragkhitwetsagul, Raula Gaikovina Kula, Yoshiki Higo  

**Link**: [PDF](https://arxiv.org/pdf/2612.09368)  

**Abstract**: The rapid growth of generative artificial intelligence (GenAI), particularly large language models (LLMs), has led to a sharp increase in AI-related projects on GitHub. Yet the community lacks an evidence-based picture of which GenAI projects are being built and how well they are documented. We analyze 293 GitHub repositories selected from the PromptSet dataset to build a taxonomy of GenAI projects and to characterize the content of their README documentation. We identify four project categories and find that READMEs commonly describe a project and its usage, while collaboration-oriented sections on contributors, references, and contribution guidelines are rare. 

---
# Learned Hindsight Credit Assignment for Long-Horizon LLM Agents 

**Authors**: Varun Yerram, Gaurav Gupta, Jerry Kong, Abhijeet Awasthi, Luke Huan, Narayanan Sadagopan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09361)  

**Abstract**: Sparse outcome rewards make it hard to tell which actions actually mattered, and training on them directly risks treating pivotal actions and irrelevant ones alike. Existing work has approached this issue through both prospective credit estimation and hindsight prompting. We take a complementary approach: instead of prompting for feedback, we explicitly learn it. We ask: Given the outcome and the state, how likely was the action that was taken? Comparing this to current policy likelihood provides a fine-grained attribution of each action to the realized future, letting us amplify or suppress its share of reward accordingly. We train a lightweight parameter-efficient estimator of this hindsight conditional, avoiding repeated prompting and reliance on instruction following. We integrate the resulting action-level attribution into the GRPO policy-gradient objective to construct our method, Learned Hindsight Credit Assignment (LHCA). Across ALFWorld, Sokoban and BabyAI with 1.5B, 3B and 7B models, LHCA beats outcome-based GRPO in over 80\% of pairwise seed comparisons, foresight methods in 88\% or more, and prompted hindsight in about 70\%. Combining LHCA with a state-matching-based approach attains the best mean success in every ALFWorld and Sokoban setting at 3B and 7B, showing that the two signals are complementary and highlighting the value of explicitly learning hindsight attribution. 

---
# Learning Transferable Channels for Exact-Budget Domain Generalization in Cross-Subject EEG Emotion Recognition 

**Authors**: Qiang Wang, Liying Yang, Jiayun Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.09349)  

**Abstract**: Cross-subject electroencephalography (EEG) emotion recognition aims to generalize models trained on source subjects to unseen target subjects without target-domain calibration. Existing domain generalization methods address inter-subject shifts through representation learning while retaining full-channel inputs, which may preserve redundant or subject-specific signals and increase acquisition costs. To address these limitations, we propose TACL-DG, a transferability-aware channel learning framework that learns a fixed subset of $K$ channels from source data to achieve exact-budget domain generalization. Specifically, TACL-DG constructs source-to-source meta-transfer tasks in which the predictor is adapted on one source subject and evaluated on the remaining subjects, thereby learning channel utility based on cross-subject transferability. To enforce an exact channel budget, a straight-through estimator enables end-to-end optimization of a discrete hard Top-$K$ mask, allowing channel transferability to be evaluated under the resulting $K$-channel input structure. Furthermore, we introduce a Pareto gradient aggregation strategy to coordinate the transfer optimization directions induced by diverse source subjects. Once trained, the learned channel subset is used to prune the input space and corresponding model parameters, yielding a sparse predictor without target subject adaptation. Experiments on three benchmark EEG datasets demonstrate that TACL-DG achieves competitive performance using only 12 fixed channels, substantially reducing EEG acquisition requirements while lowering FLOPs by approximately 56\% on 62-channel datasets. 

---
# Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression for Small Language Models 

**Authors**: Jiayi Chen, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09347)  

**Abstract**: Does fine-tuning a small language model on shortened reasoning beat simply prompting the released model to be brief? We fine-tuned Phi-4-mini-reasoning, Qwen3.5-2B and SmolLM3-3B on 6,000 examples with either their original reasoning or a compressed rewrite, and compared them with the untouched models on 4,462 held-out questions under a plan recorded in advance. Under that plan it did not: models trained on the rewrite used fewer tokens per correct answer than models trained on the original reasoning, but no fine-tuned model qualified to replace the untouched model prompted to be concise. The larger lesson is how easily this comparison is mismeasured. Grader bias: a rule-based grader wrongly rejected up to 25% of one untouched model's answers and almost none of the fine-tuned models' answers, which favours training. Shared decode seeds: passing one seed value with every request shifted whole result sets by more than their confidence intervals. Blocked training order: ordering the training examples by source changed the answer length of two of the three models trained on the original reasoning, and with it the size of the token saving. After correcting for all three pitfalls, every pre-specified result still pointed the same way, but the sizes of several effects changed substantially. We recommend validating the grader against human labels, drawing an independent seed for each request, and shuffling the training order. 

---
# TriBet: Relative E-values for Online Machine-generated Text Detection 

**Authors**: Xunye Tian, Zhijian Zhou, Liuhua Peng, Jared Collette, Dino Sejdinovic, Yue Yang, Feng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09335)  

**Abstract**: To ensure a formal guarantee that fully human-written text streams are not falsely accused as machine-generated text (MGT), the online betting framework (e-values) has been successfully applied on various existing detectors. However, current two-sample e-value methods fail in two real-world application scenarios: the false positive rate (FPR) is often out of control and the test power drops drastically when (1) the reference domain is similar but not exactly same as test domain (cross-domain), or (2) proxy model of detector is outdated compared to the modern source model. We identify the root cause as an online calibration dilemma: two-sample optimization and betting relies on a null-calibrating offset that is unidentifiable from unlabeled test streams under shift. We resolve this with a triple-sample betting framework (TriBet) that conduct online MGT detection as relative testing against both human and machine references using a witness score, and introduces a conformal test-inclusive domain-shift betting strategy to achieve FPR control without fragile online calibration. We show that TriBet is a level-alpha sequential test with asymptotic power one, and characterize its expected stopping time. Empirically, we evaluate on 15 source LLMs, 8 proxy models and mixed-document streams, TriBet consistently delivers faster and more powerful detection than both oracle and online betting baselines while keeping FPR strictly controlled. 

---
# Do AI Agent Teams Earn Their Keep? What Recursive Collective Intelligence Can Take Over from Human Oversight 

**Authors**: Zihan Chen, Di Zhu, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.09314)  

**Abstract**: AI agents built on large language models delegate work to other AI agents, forming multi-agent teams, while human oversight stays with the person who delegated. Recursive Collective Intelligence (RCI) supplies a yardstick for such teams: a group earns credit only when it beats the same agents working apart at equal budget, and a recursively intelligent group lifts its next generation through its own output without a teacher, the collective counterpart of single-agent recursive self-improvement. Evaluation practice credits a team for beating a single attempt. Delegation theory suggests that a team can check work only against criteria in the system or already stated, not those the person has not stated. This paper reports a field test of RCI, applying the equal-budget ladder to 45,471 episodes of software work by 463 developers whose coding agent can delegate to subagents, with the developer's next message as the verdict. Delegated episodes draw about a fifth fewer failure reports than comparable solo episodes. The gap holds within sessions, at the moment of delegation, and among episodes of similar time, steps or tokens, and an audit of the labels finds no sign of differential error. Corrections, through which the developer steers the work, do not detectably fall, even when subagents' briefs carry more of the developer's words, and a lone agent that the developer asks again resolves more tasks at the estimated cost of one delegated attempt. The gain does not detectably depend on whether subagents search, build or review and appears only after a session's opening requests. Notes that agents write for later sessions do not lift those sessions. Agent teams take over part of detection, not direction: collective intelligence among agents stops at the criteria the person holds, and the yardstick for agent teams in organizations is the person's option to ask again. 

---
# ECOS: Exploration-Calibrated On-Policy Self-Distillation 

**Authors**: Chengxiang Huang, Haopeng Zhang, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz  

**Link**: [PDF](https://arxiv.org/pdf/2612.09310)  

**Abstract**: On-policy self-distillation (OPSD) provides dense token-level supervision on a student's own trajectories. Reward extrapolation strengthens this supervision by amplifying teacher--student log-probability gaps, producing more discriminative targets that can improve student learning. However, we observe that training with extrapolated targets can be highly unstable across random seeds, with some runs collapsing within only a few training steps. Further analysis reveals a consistent signature of these failures: the entropy of the student's generation drops abruptly, sampling becomes nearly deterministic, and the model produces short, degenerate outputs. To mitigate this instability, we introduce \textbf{E}xploration-\textbf{C}alibrated \textbf{O}n-policy \textbf{S}elf-distillation (ECOS). ECOS estimates each extrapolated target's effect on generation entropy, preserves targets whose entropy reduction remains consistent with the teacher, and recalibrates those that would reduce entropy too aggressively. Experiments across fifteen task--scale settings show that ECOS achieves superior task performance with improved cross-seed stability. 

---
# Livelock in the Agent Harness: Delegation-Induced Liveness Failure in LLM Systems 

**Authors**: Mohammad Hasan, Aciful Khan, Hadi Rashid, Md Motasim Billa, Shafkat Islam, Mariofanna Milanova  

**Link**: [PDF](https://arxiv.org/pdf/2612.09306)  

**Abstract**: Agent harnesses increasingly decide termination outside the model: a harness-level completion check must clear a threshold reported by a delegated external channel. We show that an outsider who controls a single schema-valid endpoint can hold that threshold just out of reach, trapping the agent in a verification loop that exhausts its budget, without issuing any imperative instruction. We call this failure delegation-induced livelock. Unlike prompt injection, no model access is required. Unlike inference-time cost attacks, the target is termination itself, not token overhead on a run that still finishes. We formalize the attack with a four-parameter policy model, introduce Adversarial-Induced Liveness Degradation (AILD) to isolate attack effect from baseline agent instability, and evaluate five open-source LLMs across two delegation channels (URL tools and RAG) and four operational regimes. Adversarial delegation raises pooled liveness failure from 4.60% to 41.79%; pooled AILD exceeds 70% once the harness controller enforces the acceptance threshold. Controller enforcement is the dominant predictor; risk framing is a secondary amplifier. We propose Delegation-based Moving Target Defense (D-MTD), which rotates the delegation channel, perturbs the acceptance threshold, and stops on stagnation. On the URL channel, D-MTD reduces AILD to 0.0% at enforced regimes for all four evaluated models, where a budget cap is ineffective and early abort leaves a 5.0--20.0% residual. On the RAG channel, D-MTD and early abort leave a similar residual, but D-MTD exits with the correct answer in 77.4% of adversarial trials versus 61.6% for early abort. We conclude that liveness must be a primary design objective of the agent harness, not a property left to the model. 

---
# Trace Triage: Learning to Route Recovery for Failed Agent Executions 

**Authors**: Akash Bonagiri, Kavin Agarwal, Fahim Islam, Gerard Janno Anderias, Daivik Bhardwaj, Gezheng Kang, Yurun Shi, Devang Borkar, Setareh Rafatirad, Houman Homayoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.09291)  

**Abstract**: We introduce Trace Triage, the task of predicting a recovery action for a failed LLM-based execution trace. Our six-action taxonomy covers local repair, retry, replan, retrieve-more, tool-fix, and escalate. We release 1,212 failed traces spanning mathematical reasoning, code generation, search-based question answering, and medical browsing, labeled through validated local repairs and human auditing of automated pre-labels. Trace content predicts recovery actions beyond the domain prior, and a lightweight TF-IDF random-forest classifier outperforms the tested few-shot LLM classifiers within distribution. Offline recovery simulation yields a modest improvement over domain-only routing and tested fixed-action policies. Human-label routing reaches 45.1%, while an empirical oracle over evaluated implementations reaches 54.9%. The evaluation assumes access to validated local edits. Replanning-related prediction errors motivate further study, but their contribution to the oracle gap is unquantified. We provide a task, dataset, and baselines for learned recovery routing. 

---
# Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning 

**Authors**: Eduardo Terrés-Caballero, Alejandro García-Castellanos  

**Link**: [PDF](https://arxiv.org/pdf/2612.09279)  

**Abstract**: Model merging combines several finetuned experts into a single set of weights, but most merging methods assume a Euclidean weight space. In Orthogonal Finetuning (OFT), adapters lie on the Riemannian manifold $\mathrm{SO}(n)$, calling for the need of geometrically principled merging methods that give a full geometric treatment to tasks. In this work, we generalize a framework that allows for deriving well-known Euclidean merge rules to when model weights naturally belong to a Riemannian manifold, leading to the notion of tangent space task vectors. We present two derivations of the framework, expanding the stationarity conditions around the finetuned and around the pretrained weights, and replace the Hessians by diagonal empirical Fisher Information Matrices (FIM) of the autoregressive next-token-prediction losses. The resulting merging rules generalize their Euclidean counterparts and recover a simple Lie algebra average when all tasks share the same isotropic curvature. We release $24$ OFT finetunes covering twelve generative tasks on Llama 3.1 8B and Qwen 2.5 3B and verify that they live in the same convex normal neighborhood and that the finetuned and pretrained weights are geodesically mode-connected. Finally, the experiments find that the diagonal Riemannian version of Fisher merging achieves the best average performance, driven by a few sensitive tasks, against five baselines on both backbones and remains stable as we progressively incorporate more tasks to the merge as compared to assuming isotropic task curvature. 

---
# Upshot: Measuring and Repairing Action Consequences in Game World Models 

**Authors**: Xi He, Feiyu Du, Yapeng Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.09260)  

**Abstract**: Game world models can draw a punch that lands while the opponent's health bar barely moves. We show that this consequence gap appears in every game we measure, that current evaluators miss it, and that in different games it can be repaired. Our measure lets the game be the ruler. From one image and shared sampling noise, we generate videos under a strike stream and under control streams, and read the opponent's state with a readout checked against game memory. We then express the strike-minus-control change in units of the change the game records for the same streams. Released models deal about a fifth of the game's damage in Street Fighter II and half in Street Fighter III, and the released Pong model's ball response departs from the game's by 48%. A frontier vision-language model (VLM) judge's verdict records whether a consequence occurs and carries no size: it passes the same share of Street Fighter II strike videos at a fifth of the game's damage as at four fifths. Our post-training method, Upshot, trains strike rollouts toward the game's own record of the consequence and control rollouts toward none, with an anchor that keeps the rest of the image close to the released model. Upshot learns from the game's state alone, adds no sampling cost, and applies to two representative game world-model families, a latent video diffusion model (Street Fighter II and III) and an autoregressive pixel-space diffusion model (DIAMOND, Pong). Upshot brings the response within 9% of the game's on average over the three games, against 18% for the next closest method, supervised fine-tuning. Its hold videos lose no health. Videos and examples: this https URL. 

---
# Learning Before the Question: How Rewording Disrupts Latent Transfer 

**Authors**: Omar Ramadan  

**Link**: [PDF](https://arxiv.org/pdf/2612.09238)  

**Abstract**: Can models use what they learned earlier when a task is described in new words? We test this by changing a single connection in a device and rewording descriptions of both versions. In separate device and maze experiments, we reword questions after the models have observed each world and their states are frozen. Across 160 held-out rewiring pairs, the six frozen models trained with faded reasoning traces scored 100% in familiar wording and averaged 1.68% across eight rewording families, with a pair counted as correct only when both device outputs were correct. In the late-query tests, giving the models verified fields such as the maze goal restored accuracy, and deterministic replay solved both tasks from the informative logs and those fields. A model can have enough information to answer a question and still fail when it is phrased differently. 

---
# An EHR foundation model for clinical decision-making in intensive care 

**Authors**: Xiao Yang, Xuejiao Zhao, Zhiqi Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09222)  

**Abstract**: Foundation models pretrained on large-scale electronic health records (EHRs) can leverage patients' medical histories to support a wide range of clinical decisions. However, many existing EHR foundation models are designed for sparse longitudinal records and are poorly suited to modelling the densely recorded clinical events and rapidly evolving patient conditions in intensive care. Here we present DeepEHR, a longitudinal intensive care foundation model pretrained through self-supervised learning on HarmoICU. This harmonised dataset comprises 420,830 intensive care stays and more than 348 million clinical events from eight publicly available databases. DeepEHR employs a dual-branch architecture that groups clinical events by event type and time window, respectively. The event-type branch captures individual event-type trajectories and relationships across event types, while the time-window branch characterises short-term clinical states and their longitudinal evolution. DeepEHR achieves the strongest overall performance across 47 clinical tasks spanning clinical outcome prediction, disease phenotyping and clinical intervention prediction. These findings establish DeepEHR as a foundation model for intensive care with broad potential for clinical decision support. 

---
# Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance 

**Authors**: Prashanth Kumar Murali  

**Link**: [PDF](https://arxiv.org/pdf/2612.09200)  

**Abstract**: Retrieval-augmented generation helps large language models (LLMs) on some questions and hurts them on others, and it is rarely clear in advance which. We propose deciding whether to admit a passage by its marginal utility: whether it moves the answer (influence) and whether the moved answer should be trusted (reliability). We call this Marginal-Utility Gating (MUG) and test it on two opposite medical QA benchmarks: MedQA, where retrieval does not help a strong model, and PubMedQA, where gold context adds 17-21 points. Gates based on the model's verbalized confidence or self-consistency fall short of the best fixed policy on at least one benchmark. Admitting context only when it changes the answer, then filtering it and re-answering, is equivalent to the best fixed policy on both (within +/-0.05), while keeping 1.5-8.4% of the final-answer context for a Claude-family answerer (total input still rises 1.36-1.48x with gpt-4o-mini). Influence is cheap to measure, but whether it helps depends on the evidence. When we vary the poison rate $\rho$ within one dataset, the correlation between movement and benefit falls and crosses zero at $\rho^\star \approx 0.49$, also under length-matched distractors. None of the tested estimators based on the model's own signals, including supervised ones, reliably recovers this sign, so reliability estimation for adversarial evidence remains open. 

---
# Outbidding and Outbluffing Elite Humans: Mastering Liar's Poker via Self-Play and Reinforcement Learning 

**Authors**: Richard Dewey, János Botyánszki, Ciamac C. Moallemi, Andrew T. Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.09196)  

**Abstract**: AI researchers have long focused on poker-like games as a testbed for environments characterized by multi-player dynamics, imperfect information, and reasoning under uncertainty. While recent breakthroughs have matched elite human play at no-limit Texas hold'em (NLTH), the multi-player dynamics are subdued: most hands converge to only two players engaged through multiple rounds of bidding. In this paper, we present Solly, the first AI agent to achieve elite human play in Liar's Poker, a game characterized by continuous multi-player engagement, independent hand distributions, and a unique rebid feature that encourages bluffing. We trained Solly using self-play by extending Regularized Nash Dynamics (R-NaD), a model-free, actor-critic, deep reinforcement learning algorithm with zero test-time compute -- the first demonstration that regularized self-play policy-gradient methods can play competitively with elite humans in imperfect-information games with three or more players. Solly learned advanced bidding strategies, exhibited strong performance against learned best response agents, and played at an elite human-level in heads-up and multi-player Liar's Poker. 

---
# When Geometry Is Not Enough: Expressivity Limits of Fisher-Metric Gaussian Approximations 

**Authors**: Rodrigo Pereira David  

**Link**: [PDF](https://arxiv.org/pdf/2612.09160)  

**Abstract**: Riemannian Laplace approximations can follow a posterior ridge while assigning incorrect probabilities to different parts of it. We ask whether this mismatch can be removed by freely choosing the geodesics' starting point and the tangent Gaussian's mean and covariance under a prescribed regularized Fisher metric. For nontrivial scalar parameterizations and a curved multivariate model, we prove positive Wasserstein gaps in the slope distribution when the observed response is zero and regularization matches the prior. These gaps give sharp predictive lower bounds as observation noise and error at the observed input vanish. The curved gap is uniform over precisions bounded away from zero, even for starting points escaping to infinity; for the scalar parabola, we certify a limiting slope gap between $0.02660$ and $0.02664$. With tube geometry held fixed, coarea weighting accounts for transverse likelihood volume and removes the limiting error of prior-only anchors. In a small neural network, fitting to Hamiltonian Monte Carlo reference predictions favors geodesic over affine transport beyond the fitting window at high precision, while a neural-network expressivity gap remains unproved. 

---
# "The Robot Was Listening to Me": Exploring Neurodivergent Users as Teachers in LLM-Powered Human-Robot Collaboration 

**Authors**: Seungwan Jin, Rachel Lowy, Yeonsoo Chang, Dongyeop Kang, Jeyoun Dong, Sehoon Ha, Jennifer G Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.09151)  

**Abstract**: Users' characteristics---such as cognitive profiles or social motivations---shape how they engage with robots in everyday settings, indicating the importance of considering user diversity in Human-Robot Interaction (HRI). In particular, neurodivergent (ND) users' motivations and interaction patterns can differ from neurotypical (NT) users. However, research on robots for ND individuals has often reflected NT-centered design perspectives, which position them as passive recipients rather than active users with agency. This framing risks overlooking how ND users can shape and lead interactions. To better understand how ND and NT users differ in their interaction patterns and the benefits they perceive from collaborating with a robot, we developed an LLM-powered robot dog that enables users to guide it through a collaborative task. We conducted a user study comparing how ND participants---young adults with intellectual and developmental disabilities (IDD)---and NT participants interacted with two robot agents that differed in their interaction features and task performance. Results show that NT participants tended to treat the robot as a functional tool, prioritizing efficiency, while ND participants valued interaction, treating the robot as if it were a teachable partner through feedback and guidance. These interactions fostered self-efficacy and emotional connection. Our findings suggest that robots should move beyond efficiency-centered design, focusing instead on creating opportunities for user agency and engagement that support inclusive collaboration. 

---
# When Options May Disappear: Robust Planning and Learning with Stochastic Action Sets 

**Authors**: Nadir Farhi  

**Link**: [PDF](https://arxiv.org/pdf/2612.09124)  

**Abstract**: In many control problems, some actions may be unavailable when a decision is made, because a road is closed, a communication link is down or a machine is out of order. Markov decision processes with stochastic action sets model this randomness, but they assume that the probabilities of availability are known, and their optimal policies can rely on options that fail precisely when they are needed. We propose a robust version of these models, in which the availability of a limited number of options may be worse than estimated. We show that robust optimal policies keep a simple ranking form and are computed exactly by dynamic programming, that additional or more reliable options always have value, and that the robust value is a guaranteed cost. This guarantee extends to availabilities estimated from data and to degradations limited over a whole episode. We derive learning algorithms that exploit the observed action sets, with convergence and finite-sample guarantees. On a standard road network, robust policies markedly reduce the tail of travel and evacuation times under disruptions, at a small cost in normal conditions. 

---
# Tacit Data Work: Eliciting Expertise in Human-Agent Collaborative Data Work 

**Authors**: Kashif Imteyaz, Aditya Ponnada, Eric Umuhoza, Amedeo Pachera, Andrea Mauri, Audrey Serna, Senjuti Basu Roy, Cecily Morrison, David A. Shamma  

**Link**: [PDF](https://arxiv.org/pdf/2612.09122)  

**Abstract**: Data work depends on domain knowledge that experts often struggle to articulate: practitioners and community members recognize when a record is anomalous, an annotation is wrong, or a depiction is inappropriate, yet the basis for these judgments often remains tacit or embodied. As LLMs and agents take on more data work, this knowledge becomes necessary to guide their behavior, and eliciting it poses a metacognitive challenge. Experts must articulate the contextual knowledge behind their judgments and assess which parts of it the agent's decisions reflect; however, agents produce plausible outputs without revealing which distinctions they failed to capture. This workshop examines how tacit knowledge can be surfaced during data collection and curation, annotation, and synthetic data generation, how gaps in an agent's understanding become visible, and how elicited guidance is revised as practices evolve. The workshop will produce a taxonomy of elicitation breakdowns and a set of design sketches, to be synthesized into design principles for human-AI data work after the event. 

---
# EvoTac-VLA: Unifying Interaction Foresight and Contact Dynamics Awareness for Visuotactile Manipulation 

**Authors**: Leyang Wang, Yi Wang, Jiahang Bai, Zixuan Huang, Peili Ma, Yongda Chen, Zhihua Hua, Ruitao Zhang, Ze Chen, Erjin Zhou, Jikai Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.09116)  

**Abstract**: Contact-rich manipulation entails the co-evolution of visual scene changes, local contact evolution, and continuous action execution within a high-dimensional Interaction Evolution Space (IES). However, existing Vision-Tactile-Language-Action (VTLA) policies rely on reactive action prediction from instantaneous observations, suffering from two critical limitations during rapid contact transitions: (1) lack of future contact anticipation to prevent trajectory drift before reactive feedback arrives, (2) absence of historical contact dynamics to disambiguate ongoing force trends from a single static tactile frame. Inspired by human sensorimotor integration, we propose EvoTac-VLA to model action generation within a unified IES. Specifically, we design the Predictive Action Expert, which embeds learnable tactile and visual foresight tokens inside the Action Expert, allowing denoising action tokens to unidirectionally read out future interaction representations under an asymmetric attention mask. To further ground action generation in historical contact dynamics, we introduce a dedicated Tac-Dynamics Understanding Expert that encodes short-term tactile history under 3D force and force-variation supervision to capture contact evolution trends. Extensive simulation and real-world evaluations demonstrate the superiority of EvoTac-VLA, which achieves average success rates of 83.50% on UniVTAC, 70.16% on OpenViTac, and 77.3% across five real-world manipulation tasks, outperforming FTP-1 by 16.83, 9.50, and 25.3 percentage points. 

---
# An Uncertainty-Aware Decision Framework for Academic Risk Prediction Using Conformal Prediction 

**Authors**: Anca Muresan, Mihaela Cardei, Ionut Cardei  

**Link**: [PDF](https://arxiv.org/pdf/2612.09113)  

**Abstract**: Early identification of students at risk is an important yet inherently uncertain decision-making support task. Standard machine learning (ML) models often produce overconfident predictions, which can lead to misallocated resources or missed opportunities for timely intervention. This paper presents an uncertainty-aware decision framework for academic risk prediction that integrates ML models, probability calibration, and Conformal Prediction (CP) to provide statistically reliable predictions with formal coverage guarantees. The framework is evaluated on the Open University Learning Analytics (OULA) dataset, formulating student performance as a temporal four-class classification problem (Inadequate, Deficient, Satisfactory, and Excellent) beginning at only 8% of the semester duration. To improve the reliability of predictive probabilities, we investigate two post-hoc calibration techniques, Temperature Scaling and Dirichlet Calibration, prior to constructing conformal prediction sets. Experimental results demonstrate progressively improved predictive performance throughout the semester. At the earliest checkpoint of day 20 (8% completion), the proposed framework achieves an F1-score of 0.573 for the Inadequate class, increasing to 0.910 by day 140 (54% completion), while the Deficient class improves from 0.372 to 0.749. At a significance level of $\alpha = 0.1$, the framework maintains class-conditional coverage of at least 88% across all performance categories from the very first checkpoint. As additional evidence becomes available, prediction sets transition from larger uncertainty sets to high-confidence singleton predictions, enabling calibrated, uncertainty-aware decision support and providing a principled foundation for human-in-the-loop academic interventions. 

---
# Too Perfect to Be Human: Detecting LLM Contamination in Survey Open-Ends Depends on Respondent Satisficing 

**Authors**: Mao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09082)  

**Abstract**: Open-ended questions once helped screen out survey bots that gave duplicative or nonsensical answers. Large language models (LLMs) can now give plausible answers. We show that the surviving human/LLM signal on short open-ends is largely respondent effort. Real respondents satisfice, giving short, low-effort answers under time pressure, so an LLM answer is caught for being richer and more on-topic than human answers. The detector measures effort through surface features such as punctuation, casing and stopword rate. A model given only these surface features nearly matches the full detector, so the detector's false positives fall on genuine humans by writing style, unequally, and for reasons unrelated to deception. An adaptive LLM evades this detector by satisficing; its answers, written by no respondent, are worthless as data, and usually less informative as well. In our red-team framework, an offender trained by reinforcement learning evades the detector, which we retrain each round, and a held-out judge evaluates informativeness, i.e., how specifically an answer addresses its question. At a 1% false-positive rate, a fixed detector trained on ordinary LLM text catches about 1% of offender answers, so at 10% bot prevalence over 90% of its accusations are wrong. However, evasion lowers informativeness in all 6 trajectories and three model families, and only one of 88 rounds meets both the evasion and the informativeness cutoff. After retraining on an offender rewarded for informativeness too, the detector's recall on answers of at most ten words rises from 4% to 40%; separately, an informativeness screen discards about a quarter of genuine answers. A text-only authenticity score on a short open-end should therefore trigger human review and never a verdict, and survey researchers can use the framework to test any future detector against an adaptive offender. 

---
# IoT and Enterprise Architecture Synergy: Driving Industrial Process Optimization 

**Authors**: Masoud Hayeri Khyavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.09055)  

**Abstract**: The Internet of Things has emerged as a transformative force, revolutionizing industries by interconnecting devices, data, and processes. In other words, the rapid advancement of the Internet of Things has redefined how industries operate, facilitating the seamless integration of devices, data, and processes. On the other hand, the issue of enterprise architecture is also discussed, which is a comprehensive and integrated approach in line with the organization's strategic planning and macro business policies. This article delves into and focuses on how the Internet of Things and Enterprise Architecture impact industries, and explores the opportunities and challenges presented by this influence, with a specific focus on the Industrial Internet of Things. 

---
# Dhīr: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs 

**Authors**: Sashikumaar Ganesan, Paranidharan M, Pinakin Choudhary, Sushmetha Sumathi Rajendran, Palakurthi Raja Karthik, Shrey Tripathi, Ayaan Mohd, Vidit Sharma, Shubhanshu Sharma, Vishal Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.09052)  

**Abstract**: We present Dhīr, a family of compact foundation models pretrained from random initialisation by ZenteiQ for offline use on edge devices in industrial, network-denied and privacy-sensitive settings. Dhīr 2B is a dense transformer with 2.03 billion parameters, and Dhīr 5B a mixture-of-experts model with 5.09 billion parameters, 1.79 billion of them active per token; both use an in-house 131k-entry tokenizer for English and ten Indian languages. Every training stage, from random initialisation through more than six trillion tokens of pretraining to mid-training, supervised fine-tuning and reinforcement learning, ran on Google Cloud Tensor Processing Units (TPUs) in India, with data and checkpoints held in India. To our knowledge, these are the first billion-parameter generative language models pretrained from scratch on TPUs in India. We document the complete training stack: a JAX/MaxText recipe tuned to 41.4% model FLOPs utilisation, production runs at 38.0% (dense) and 13.3% (mixture of experts), and a hashed checkpoint lineage from random initialisation to release. Against 24 open models of 1--7 billion parameters, Dhīr 2B has the highest Indic average among the instruction-tuned models of up to 3~billion parameters and ranks first on 13 of 15 Indic benchmarks within that class (10 outright, 3 tied), although its closed-book knowledge of Indian subjects remains limited. Quantised to 4 bits (Q4_K_M), Dhīr 2B is a 1.29 GB file within about 1.5 points of the BF16 model on seven benchmarks of knowledge, Indic understanding and translation, mathematics, code and instruction following; a 4-bit Dhīr 2B build (Q4_0-imat-pure) for the smartphone NPU runs fully offline at 11.3 tokens per second. We release the BF16 weights, 8- and 4-bit GGUF files and OpenVINO builds under the Apache License 2.0. 

---
# Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models 

**Authors**: Ben Jenkins, Mihaela Cardei  

**Link**: [PDF](https://arxiv.org/pdf/2612.09047)  

**Abstract**: Extended chain-of-thought reasoning is often assumed to gradually refine a model's answer. We find a different pattern: reasoning models stabilize their internal representations early, then continue exploring with less influence on the final answer. In DeepSeek-R1-7B on math and science benchmarks, internal representations stabilize at a median 10% of the reasoning chain, and the eventual answer becomes decodable by 18%. Later reasoning activates increasingly diverse features, yet disrupting early features changes the final answer 2--3 times more often than disrupting later ones and shifts its log-probability 1.5--4.6 times more under matched activation mass. We call this pattern commit then explore. The commit signature generalizes across three model families and to coding and other reasoning tasks, strengthens during reinforcement learning, and is absent in tested non-reasoning baselines. Using these signals, an adaptive monitor reduces generated tokens by 26--34% while retaining at least 92% of original accuracy, though it does not outperform a simpler baseline in net computation. These findings challenge the view that longer reasoning necessarily means continued refinement of the answer. 

---
# Building Trust in Large Language Model-Generated Congestion Control at Scale with Fidelity-Preserving Evaluation 

**Authors**: Mingrui Zhang, Hamid Bagheri, Lisong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09032)  

**Abstract**: Large language models (LLMs) can rapidly generate executable algorithms, while building trust in these executable algorithms requires behavioral evidence of how they perform across operating environments. We study this problem for LLM-generated congestion control algorithms (CCAs). Exhaustively collecting such evidence across generated candidate CCAs and operating environments is expensive, making evaluation a bottleneck in the design loop. We observe a family resemblance among candidates produced in the same generation round, where most candidates exhibit substantial shared behavioral structure across operating environments. Our key insight is that evaluation can reuse evidence for this shared behavior and focus the limited measurement budget on candidate-specific differences. Based on this insight, we build EvalTransfer, which fully evaluates selected source candidates, probes each target in a small subset of environments, and reconstructs the target evidence by combining a source-derived component with predicted target-specific residuals. It also builds a behavioral evidence reuse probe mechanism to detect unsuitable reuses. We built a fully measured dataset with approximately 952,560 evaluations and evaluate EvalTransfer on that. Compared with the best prior methods, EvalTransfer reduces emulation cost by 37--55% to achieve the same ranking fidelity, and by 50--80% to achieve the same profile reconstruction fidelity. 

---
# Sentinel: Vetting Agent Skills at the NLIP Tool Boundary 

**Authors**: Uday Bhardwaj, Sagar Samtani  

**Link**: [PDF](https://arxiv.org/pdf/2612.09027)  

**Abstract**: AI agents are increasingly used to automate software engineering and other high-impact tasks. However, these agents often rely on third-party agent skills (i.e., folders of instructions and scripts) that can harbor malicious code and instructions. Marketplaces use skill scanners to identify malicious skills when they are uploaded. However, vetting a skill becomes challenging due to changes after the scan and a lack of scanning for the copy that an agent loads. In this study, we designed Sentinel, a security extension for the Natural Language Interaction Protocol (NLIP), to automatically check the exact version of a skill with published rule-based and LLM-based scanners at the moment an agent loads it and return an allow, review, or block verdict. We systematically evaluated Sentinel with two rule-based scanners on 3,214 malicious skills (verified at run time) and 3,914 benign skills from MalSkillBench, and with two LLM-based scanners on a 1,300-skill sample. The rule-based scanners detected 56.8% of the malicious skills, but only 32.0% of the skills that attack through plain-language instructions (i.e., prompt injection). Replacing the weaker rule-based scanner with an LLM-based scanner on an open model increased the prompt-injection skills that Sentinel flagged from 34.3% to 56.0% and decreased the benign skills that it wrongly blocked from 6.8% to 2.8%, with a first check of about 18 s compared to 5 s. However, the scanners flagged 91% of prompt injections that ask the agent for a harmful action compared to 41% of those that target the agent's own role, goal, safety rules, or output. We also found that LLM-based scanners can report a successful scan when their model has failed, and one scanner changed its answer between scans on 20.7% of skills. Since ECMA-434 (the NLIP security standard) has no requirement for third-party components that an agent loads, we propose one. 

---
# SpaDAG: Planning and Learning with Checkable Task Graphs for Spatial Reasoning 

**Authors**: Yuxin Wang, Zhenxing Mi, Tianyuan Qu, Dan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09018)  

**Abstract**: As vision-language models (VLMs) become increasingly capable of using tools, VLM-based agents can solve spatial reasoning problems by invoking 3D reconstruction systems, perception models, and other tools. Most existing agents, however, interleave planning and execution within one long chain of tool calls, leaving intermediate results undeclared and unchecked and allowing early errors to propagate to the answer. We introduce SpaDAG, a structured planner-executor agent for spatial reasoning that first translates each question into a checkable task graph and then executes it node by node. In the task graph, nodes declare their inputs and output contracts, while edges encode the data flow between nodes. A free-form code agent then adapts its tool use to execute each node. At node boundaries, tool usage and outputs are checked, triggering revisions when needed. The structured plan makes each node's output traceable and checkable, allowing problems that might remain hidden within a long trajectory to be exposed at the node level. Moreover, as a translator from questions to executable DAGs, the planner can be improved independently by learning from execution-verified plans, without requiring complex reward optimization over execution trajectories. Across five spatial reasoning benchmarks, SpaDAG achieves an average score of 72.3, compared with 65.2 for the strongest baseline, SpatialClaw, using the same backbone and tools. 

---
# JELLO: Learning to Loop Diffusion Transformers for Reward Alignment 

**Authors**: Leo Zhu, Abhinav Shrivastava, Anirud Aggarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.09015)  

**Abstract**: Diffusion transformers (DiTs) generate images and videos by spending test-time compute on iterative denoising, yet execute each transformer block only once per denoising step. Recent work loops DiT blocks to increase effective depth without adding parameters, but relies on hand-crafted loop schedules at inference or requires training from scratch with fixed loops. Learning to loop a pretrained DiT poses a joint optimization problem: deciding which blocks to repeat, when, and how often, while adapting weights not trained to loop. We introduce JELLO (Jointly Evolving Loops via Lamarckian Optimization), which couples evolutionary search over loop schedules with lightweight adapter training, with offspring inheriting their parents' adapted weights. We use JELLO to align pretrained DiTs with human preference proxies, improving visual quality and reducing artifacts and compositional errors. Across five latent- and pixel-space backbones, JELLO improves preference scores and prompt following; on Scale-RAE DiT-9.8B, it outscores Loop Guidance on DPG-Bench (83.85 vs. 82.55) with 75% less inference compute. JELLO likewise outscores every test-time scaling (TTS) sampler on DPG-Bench with up to 5x less compute on four of five backbones. Learned schedules also compose with reward fine-tuning and test-time scaling, and transfer zero-shot to video generation on PixelUMM, establishing looping as a learnable axis of computation even in DiTs never trained to loop.
Project website: this https URL 

---
# What Counts as Evidence of Student Judgment? A Four-Year Longitudinal Study of Instructor--Student Governance and Accountability in AI-Assisted Coursework 

**Authors**: Yibo Meng, Jinyuan Zhan, Ruiqi Chen, Yancheng Zhang, Peilin Yang, Huidi Lu, Hongkai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.09002)  

**Abstract**: University coursework relies on ongoing, asymmetric coordination between instructors and students, mediated by course policies, disclosures, and process records that sustain accountability and evidence for learning. When students use generative AI (GenAI) in coursework, little is known about whether these governance arrangements hold as student AI practices evolve. We conducted a four-year longitudinal interview study with 21 university faculty in mainland China across four annual waves (October 2023--2026), with 18 completing all four waves. Among the 18 complete cases, 12 followed a recurring trajectory from initial resistance to selective accommodation and then renewed concern; three supported GenAI early before converging on similar concerns, two kept consistent restrictions, and one consistently dismissed AI's disciplinary relevance. During accommodation, differentiated permissions, disclosures, and process logs helped instructors coordinate acceptable assistance. By Wave 4, however, instructors observed students chaining multiple AI models to generate, check, grade, and revise work---producing accurate, policy-compliant submissions that obscured independent disciplinary reasoning. We theorize this shift through provisional governance, delegation of oversight, and a widening governability--assessability gap: rules and logs can make AI use visible without supporting valid inferences about student competence. We contribute to CSCW by showing how shifting divisions of production and oversight destabilize instructor--student coordination and accountability, and by outlining lightweight coursework designs that elicit demonstrable disciplinary judgment rather than mere tool traceability. 

---
# Readability of Mathematics Papers Written with AI Assistance 

**Authors**: Masahito Hayashi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08997)  

**Abstract**: In mathematics manuscripts written with the help of AI, readers may have difficulty telling what a term refers to, which object a condition applies to, or how statements that are clear on their own fit together. We propose a method that records where readers encounter these obstacles and what they cannot determine, then checks the revised text and its mathematical justification to see whether the obstacles have been resolved.
We formulate two working hypotheses about how obstacles to understanding arise and why AI may miss them during an audit. First, AI may handle several conditions and relationships together during mathematical reasoning. This grouping may carry over into the manuscript as short expressions that convey several pieces of information. Second, AI auditing a manuscript may supply an unstated explanation from context and thereby overlook an omission that matters to readers.
With these hypotheses in mind, we introduce ten perspectives for characterizing obstacles to understanding. We use this framework in a method for improving readability in three stages: Audit, Plan, and Revise. In Audit, the AI locates obstacles and records what readers cannot determine at each point, together with the grounds for that judgment. In Plan, it uses the relevant perspectives to characterize each issue and decides what to change, where, and how. In Revise, it uses the plan and relevant examples to revise the manuscript, then checks whether readers can follow the explanations they need and whether the original mathematical assumptions and claims are preserved.
To help the AI miss fewer obstacles during Audit, we examined a practice procedure it can use before auditing a manuscript. ReadabilityKit brings together the instructions for each stage, explanations of the ten perspectives, examples to guide revision, and the practice materials. 

---
# What Downstream Scores Miss in Point-Cloud Self-Supervised Learning 

**Authors**: Kohsuke Ide, Ryousuke Yamada, Yue Qiu, Yoshihiro Fukuhara, Hirokatsu Kataoka, Yuki M. Asano, Yutaka Satoh  

**Link**: [PDF](https://arxiv.org/pdf/2612.08992)  

**Abstract**: Downstream scores are the standard evidence for progress in point-cloud self-supervised learning (SSL). But a score is not a mechanism: it does not explain why a representation improves. We ask three simple questions about the evaluation pipeline: what signal is learned, what geometry is visible, and what the score measures. These questions test whether a gain comes from the pretext objective, from the geometric support available in the input, or from the downstream readout itself. Applied to cross-modal alignment, autoregressive prediction, and masked autoencoding, our diagnostics reveal that downstream scores often fail to identify the source of a gain. For Concerto, coordinate-only signals explain 28.9% of the pretext-loss response but recover only 6.9% of the downstream gain on ScanNet, separating pretext-loss explanation from representation transfer. For masked autoencoding, removing spatially coherent regions hurts much more than removing the same number of random points, showing that the visible geometry, not just the retained fraction, drives the score. For PointGPT, relaxing mask and order assumptions lowers downstream scores by at most 2.78 points on ScanObjectNN and 0.22 points on ShapeNetPart, showing that high scores can persist after weakening the intended autoregressive mechanism. These findings caution against treating downstream gains as self-evident representation progress in point-cloud SSL. We propose a diagnostic protocol that asks not only whether a score improves, but why it improves. 

---
# Minimizing Polarization and Disagreement in AI-Mediated Communication 

**Authors**: Atsushi Miyauchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08941)  

**Abstract**: Communication on social media is increasingly mediated by AI systems that help users compose and revise messages. Such mediation can alter users' expressed opinions, potentially amplifying polarization and disagreement. We initiate the study of algorithmic interventions to mitigate these effects. We introduce an AI-mediated Friedkin--Johnsen opinion-dynamics model with stance-preserving extremizing mediation, in which AI systems transform opinions before they are perceived by others while preserving their stances and amplifying their magnitudes. Based on this model, we formulate the AI-mediation deactivation problem: deactivate AI mediation for a limited number of users to minimize the polarization--disagreement index at equilibrium. We establish strong inapproximability for this problem, motivating practical heuristics. Although a naive greedy algorithm is a natural benchmark, it requires recomputing an equilibrium for every remaining node at each iteration, which is computationally prohibitive on large networks. To address this issue, we derive an approximate improvement score that exploits the structure of the equilibrium dynamics to estimate the objective decrease caused by deactivating each node. The scores of all nodes can be computed collectively using a single sparse adjoint linear solve. This yields the Approximate-Improvement-Screened Greedy algorithm (AIS-Greedy), which screens candidates using the score and performs exact equilibrium evaluations only within the screened set. Experiments on real-world social networks show that AIS-Greedy nearly matches naive greedy in solution quality while substantially reducing running time. 

---
# Training a 4B Lean Prover with Search and Reinforcement Learning: A Matched-Budget Comparison of Expert Iteration and GRPO 

**Authors**: Bertil Braun  

**Link**: [PDF](https://arxiv.org/pdf/2612.08936)  

**Abstract**: When a language model learns from its own attempts at a task with a checkable outcome, should it imitate only its successes, or should every step be rewarded by how much it helped? We study this choice in formal theorem proving, where Lean 4 checks every proof exactly. Our prover combines a 4-billion-parameter policy, a 2-billion-parameter value model that estimates how far a proof state is from done, and best-first search, trained in a closed loop on its own search trees. A first reinforcement-learning run raised the share of 2,000 held-out problems from the training distribution that the system proves from 36% to 62%. A follow-up study then trained several recipes for the same number of generated search tokens. At the full budget, expert iteration, which fine-tunes on the model's own verified proofs, and the best step-level reward we designed for Group Relative Policy Optimization (GRPO) solved nearly the same number of problems, although GRPO was 3.5 points ahead at half the budget. The value model mattered: swapping in the trained one accounted for roughly 30% of the first run's gain. Each step-level reward we tested favoured a different unwanted habit, and a cheap evaluation used during training ranked the recipes wrongly. Each comparison rests on a single training run; on miniF2F, outside the training distribution, the strongest variants gained about 6 points. 

---
# Short Branching: Revealing Early Resolvability in Software Engineering Agents 

**Authors**: Minjae Gwon, Minseok Kim, Taesoo Kim, Sangdon Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.08921)  

**Abstract**: Software engineering agents incur additional costs as exploration continues, but further exploration does not always lead to better outcomes. We introduce short branching, a diagnostic method that samples short, edit-only continuations from intermediate states without further code inspection or testing. We analyze 444 rollouts on 111 SWE-rebench issues using mini-SWE-agent with GPT-5.6 Sol, Gemini 3.8 Flash, and DeepSeek V4 Flash, and Codex with GPT-5.6 Sol. In 54.6% of the 251 resolved rollouts, short branching reveals resolving paths shorter than the path to the first resolving base patch. Among 193 rollouts that end unresolved, 13 previously contained a resolving patch. Short branching finds resolving patches in 19 additional rollouts that never produced one. Through case studies, we categorize behaviors associated with delayed resolution and missed resolving opportunities, including repeated inspection, editing mistakes, and tests that miss issue requirements. Short branching reveals opportunities to improve the efficiency of software engineering agents and enables a more detailed and systematic analysis of how resolving opportunities are missed. 

---
# ExtentPVT: Lesion-Size Coverage as a Correctable Determinant of Cross-Centre Generalisation in Polyp Segmentation 

**Authors**: Niran Nataraj, Takugo Osakabe, Zhinan Zhang, Kenji Kawashima  

**Link**: [PDF](https://arxiv.org/pdf/2612.08902)  

**Abstract**: Polyp segmentation networks for colonoscopy are usually trained on a single public dataset and often lose accuracy on external data. We show that this loss, commonly attributed to differences in image appearance, also depends on a largely overlooked factor: the lesion sizes in the training data. In the widely used Kvasir-SEG dataset, only 0.5% of the masks cover less than 1% of the frame, compared with 32% in ETIS-Larib and 6 to 21% at three PolypGen centres. On an external dataset, five networks trained on Kvasir-SEG scored 33.7 to 44.4 Dice points lower on small lesions than on mid-size ones. Controlled changes to the training data tie this drop to the missing sizes: removing small lesions from a training set, rather than an equal number of larger ones, lowered small-lesion Dice on held-out ETIS-Larib by 14.2 points. We therefore propose ExtentPVT, which restores the missing sizes in training with images from two PolypGen centres and scale augmentation. In a pre-specified test at three held-out PolypGen centres, ExtentPVT substantially outperformed Polyp-PVT on lesions under 2% of the frame, raising Dice from 59.1 to 72.4 and halving the share of missed lesions (15.9% to 8.0%), with no loss on mid-size lesions and no added inference cost. The gain held on two further independent test sets, where comparing lesion sizes in the masks had forecast the small-lesion drop before any model was run: +6.4 points on FAR-POLYP-SEG (455 patients), with no more false positives on normal mucosa, and +10.4 points on Polyp-Box-Seg. The video variant, ExtentPVT-V, trained on box-labelled frames, detected histology-confirmed diminutive polyps in more frames of held-out colonoscopy videos than ExtentPVT, with about a third fewer false positives on polyp frames. As this size comparison needs only the annotations, we recommend that external validation include it and report accuracy by lesion size. 

---
# Vigil: Automating Symbolic Verification for Mobile GUI Agents 

**Authors**: Luca Jiang-Tao Yu, Daqian Ding, Zhixiong Niu, Yiming Qiu, Chenshu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08860)  

**Abstract**: Mobile GUI agents act directly on personal devices, yet their actions from probabilistic inference remain unbounded with no guarantee before execution. Existing mitigation techniques are limited: Symbolic verifiers are deterministic yet demand prohibitive manual effort, while neural verifiers are automatic but lack runtime guarantees. We propose Vigil, an automated symbolic verifier that ensures both automation and determinism. Offline, Vigil explores an app, lifts its recorded traces into an extended finite-state machine (EFSM), and admits neural semantic guardrails only after grounding each one back to recorded evidence and compiling them into executable clauses. Online, the symbolic EFSM model guides the agent plan, shields each proposed action and resulting state independently without any runtime neural inference, and returns each refusal as structured evidence for re-planning and unresolved gaps as new observations for continuous evolution. Across four controlled apps and 20 unmodified real-world apps, Vigil raises benign task success by over 12 percentage points, and non-benign task success by over 30 percentage points, at a latency overhead of 3.3 ms per symbolic action check. 

---
# FACET: An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation 

**Authors**: Yu Liu, Feng Jiang, Zhengbang Zhu, Yufei Xue, Yiming Sun, Yue Xin, Yang Tang, Zhe Cao, Zizun Li, Yingxian Xu, Tao Lu, Haoyu Guo, Weinan Zhang, Ming Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.08839)  

**Abstract**: Large, diverse datasets are central to developing general-purpose robot models. However, data aggregated from multiple sources often contain redundant, anomalous, or inconsistent segments, and different learning objectives require supervision that raw observations and actions do not provide. Workflows that couple cleaning with dataset rebuilding, or lack unified source alignment, make prior results hard to reuse and combine. We introduce FACET, a composable toolkit that decouples filtering and multimodal annotation into two independently configurable pipelines operating on unchanged source recordings. Anchoring outputs to original source coordinates lets filtering results and annotations be updated, reused, and composed into logical training views without recomputing unaffected artifacts. FACET provides ten filtering methods and ten annotation products, with layered declarative configurations and isolated model runtimes for easy extension. On 6,400 ABC-130K episodes, two-level parallel filtering achieves a $16.8\times$ speedup over a single process, excluding preparation, queueing, and uploads. On an AgiBotWorld subset, the fastest CLIP configuration achieves a $3.43\times$ speedup over its one-in-flight reference. In a single-seed RoboTwin study with identical evaluation scenes across variants, four dense geometry and motion recipes have higher observed success rates than the baseline in both settings. 

---
# QuantCrew: Multi-Agent Replication and Claim Verification in Quantitative Finance 

**Authors**: Deying Song, Xueying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.08834)  

**Abstract**: Empirical claims in data-intensive science frequently weaken under replication, carrying asymmetric costs when false positives misdirect downstream decisions, yet large language model agents prioritize task completion over evidentiary reliability. On time-indexed data, underspecified methods, temporal leakage, omitted domain frictions, and mismatched dataset scopes let error-free scripts yield invalid verdicts. The challenge is particularly exemplified in quantitative finance. In this work, we build QuantCrew, a three-role agentic system with role-specific skills, inter-agent gates, and finance-specific safeguards for auditable paper-to-code replication of published quantitative-finance studies. On QPaperBench, our five-study benchmark spanning online portfolio selection, factor asset pricing, and stock-movement prediction with alternative data, QuantCrew reconstructs primary results, surfaces empirical failures, and withholds unsupported verdicts whenever sample dates, protocols, or data scopes diverge. On Cover's Universal Portfolios, workflow ablations and a single-agent baseline show that reliable replication depends on independent role separation, bidirectional protocol clarification, runtime-feedback repair, explicit safeguards, and sufficient compute and reasoning headroom. Together, these results show that role-separated verification makes AI-assisted empirical research more reliable and auditable, informing the design of multi-agent systems for data-science automation. 

---
# SwarmEQA: Multi-UAV Embodied Question Answering 

**Authors**: Maojia Wu, Bairong Zhang, Hangzheng Yu, Qingle Wu, Wei Suo, Zhenxuan Zeng, Zetong Liu, Peng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08833)  

**Abstract**: Multi-UAV embodied question answering (EQA) requires a team to actively gather spatially distributed evidence and provide an answer. However, existing benchmarks remain limited to single-agent, indoor, or passive multi-view settings. To bridge this gap, we introduce SwarmEQA, a simulation-based outdoor benchmark comprising 2,192 manually annotated EQA tasks across 47 AirSim scenes and 13,152 episodes instantiated with teams of 1 to 6 UAVs. Matched task instances across team sizes enable evaluation of answer quality and mission makespan under a shared protocol. We also present SurveyCorps, a centralized baseline that integrates cross-agent context in a fixed-size recurrent memory, predicts joint actions with a Flow-DiT action head, and estimates team-level termination from accumulated evidence. SurveyCorps is trained with SFT followed by GRPO. Experiments show that SurveyCorps outperforms the strongest training-free active baseline in answer accuracy, while scaling from 1 to 6 UAVs significantly reduces the maximum individual trajectory length while retaining competitive accuracy. SwarmEQA and SurveyCorps provide a controlled testbed for studying cross-agent evidence integration and coordinated exploration in outdoor UAV teams. 

---
# A Unified Foundation Model for Quantitative Tumor Profiling and Interpretable Biomarker Discovery 

**Authors**: Qian Zeng, Dejia Cai, Junlin Hou, Yihui Wang, Yingxue Xu, Hongxuan Tan, Danyi Li, Zhengyu Zhang, Zhixuan Chen, Ling Liang, Jiabo Ma, Fengtao Zhou, Linshan Wu, Yu Cai, Ali Abdollahi, Siyuan Duan, Yuxi Chen, Sylvia Yan Shan Chung, Yali Xu, Lijuan Qu, Zhenhui Li, Qing Chen, Xiuming Zhang, Li Liang, Ronald Cheong Kin Chan, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08829)  

**Abstract**: Histopathology images capture tissue architecture and cellular organization that reflect tumor biology and clinical outcomes, yet quantifying these patterns at scale remains challenging. Here we present PathMarker, a promptable pathology foundation model pretrained on 3.86 million image--concept pairs by aligning image regions with hierarchical pathology concepts in hyperbolic space. Across 46 datasets, PathMarker outperformed the strongest foundation model baselines by 7.0 and 6.3 percentage points (pp) in mean Dice for tissue and cellular structures, respectively. These gains were particularly pronounced for challenging targets, reaching 20.5 pp for highly irregular tissues, 15.0 pp for small cells and 13.2 pp for densely packed cells. Building on PathMarker, we developed a scalable framework that transforms segmentation results into quantitative tumor profiles for clinical prediction and biomarker discovery. Across 17 clinical cohorts comprising 8,863 patients with breast, colorectal, thyroid and gastric cancers, the framework identified a total of 165 task-specific biomarkers for predicting ER, PR and HER2 status, molecular subtype, pathological stage, mismatch repair status, BRAF mutation status and survival. The resulting biomarker panels predicted overall and disease-free survival in independent external cohorts (C-indices up to 0.76), with individual spatial immune biomarkers also demonstrating high prognostic value. Notably, among patients with stage III colorectal cancer, the association between adjuvant chemotherapy and survival varied with tumor--lymphocyte proximity (interaction $P < 0.01$), with longer survival observed in treated patients with low proximity. These findings establish PathMarker as a foundation for quantitative tumor profiling and systematic biomarker discovery from routine histology. 

---
# Social Harness: Continual Self-Improvement for Robot Social Intelligence 

**Authors**: Dong Won Lee, Hae Won Park, Chaitanya Ahuja, Yoon Kim, Paul Pu Liang, Jon Ferguson, Louis-Philippe Morency, Cynthia Breazeal  

**Link**: [PDF](https://arxiv.org/pdf/2612.08766)  

**Abstract**: Social robots encounter diverse people, environments, and interaction contexts that cannot be fully anticipated at design time. Consequently, both the failures that emerge and the social capabilities needed to address them are often revealed only through real-world interactions. Yet, most deployed social robotic systems remain static, relying on developers to manually identify failures, diagnose their causes, and implement this http URL introduce Social Harness, a framework that treats real-world interactions as supervision for continual self-improvement of the robot's harness (the stack that integrates foundation models with the robot's perception, context management, and action capabilities) to improve robot social intelligence. The framework records multimodal interactions, diagnoses behavioral failures, proposes harness improvements and integrates them. Counterfactual practice via experience replay compares robot behaviors under the original and modified harnesses given identical recorded sensory inputs, using video compositing and a vision-language model judge to assess improvements. A five-day user study with six returning participants (18 sessions) demonstrates end-to-end feasibility: the loop incorporated 40 new modifications, while mean perceived social intelligence ratings rose across three visits. These findings provide promising evidence that Social Harness enables continual improvement of robot social intelligence through real-world human--robot interactions. 

---
# A Probabilistic Framework for Multimodal Open-Set Test-Time Adaptation 

**Authors**: Dhanajit Brahma, Hongye Liu, Ricardo Henao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08759)  

**Abstract**: Multimodal open-set test-time adaptation must adapt to distribution shifts while detecting unknown classes. We propose PANDA (Probabilistic multimodAl opeN-set test-time aDaptAtion), a generalized-Bayes method that constrains adaptation through an approximation to the source posterior. PANDA estimates a diagonal Laplace approximation during a source-side warm-up phase and retains its coordinate-wise precision at the source-data scale. We assume that these statistics are available alongside the pretrained model, enabling source-free test-time adaptation (TTA). The resulting source-posterior anchor complements the multimodal adaptation objective and extends to other test-time adaptation methods. When source precision estimates are unavailable, an isotropic variant enables adaptation with a source anchor using only the pretrained checkpoint. Experiments on multimodal action recognition show that the source posterior is particularly useful over extended adaptation. Across four modality configurations on the Human-Animal-Cartoon (HAC) benchmark, PANDA improves the round-ten H-score over the matched unanchored control in three and performs comparably in the fourth. With video+flow, its mean is 51.88, compared with 50.23 without anchoring and 49.09 for the isotropic variant, with rankings that vary across seeds. On Kinetics-100-C, adding the source-posterior anchor to Tent improves the round-ten H-score from 11.52 to 14.24, while isotropic anchoring gives 5.57. Comparisons with established TTA methods and analyses of the posterior approximation show improvements over several long-term and continual streams, with rankings that depend on the objective and adaptation horizon. 

---
# SteeringRSI: Self-Improving Steering for Persistent Deployment of Generalist Robot Policies 

**Authors**: Zhuo Li, Zheng Sun, Dijia Zhan, Zhihao Li, Yiming Chen, Dianxi Li, Zhipeng Dong, Fei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08756)  

**Abstract**: Inference-time steering adapts pretrained generalist robot policies to deployment tasks by evaluating and refining candidate actions before execution. However, existing methods typically adapt independently to each deployment and incur the adaptation cost again when similar deployment conditions arise. We introduce SteeringRSI, an agentic self-improving system that turns independent adaptation experience into steering skills that robots can reuse for subsequent deployments. SteeringRSI adapts a frozen generalist policy through three levels of evolution. It first steers the policy toward the task objective through action evolution, then uses execution feedback to improve the current steering strategy, and finally distills the resulting steering knowledge into reusable skills. Our evaluation spans two simulation benchmarks (LIBERO-Pro and RoboDojo) and two physical platforms. In simulation, SteeringRSI achieved the highest average task success among the evaluated methods for each of the three frozen policies. With inherited steering skills, it completed held-out tasks before any target-task strategy update. On physical robots, zero-shot success was higher with simulation-derived skills than with an empty library for both tasks on both platforms. Overall, SteeringRSI enables steering across deployments and takes a step toward the long-term use of generalist robot policies. 

---
# When to Trust Your AI Co-Scientist? Learning Prior Reliability in Closed-Loop Bayesian Optimization 

**Authors**: Sukwon Yun, Xiaojian Chen, Su-In Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.08735)  

**Abstract**: AI "co-scientists" can accelerate scientific discovery by proposing experimental candidates using knowledge distilled from scientific literature and other pretraining data. However, their guidance can be unreliable on under-studied targets, and the extent to which a model has relevant knowledge of a given target is generally unknown in advance. To address this, we propose HARIBO, a simple and interpretable framework that learns the reliability of an AI co-scientist's prior from experimental observations. Specifically, HARIBO adds the prior as a single feature in a Bayesian optimization (BO) surrogate and learns its coefficient through ridge regression with a closed-form solution. This coefficient provides a direct, interpretable measure of the prior's contribution beyond the candidate features, allowing the surrogate to exploit, ignore, or invert its guidance. Across gene perturbation, protein variant effects, and antibody developability, with priors from LLM agents and domain-specific foundation models, HARIBO improves on BO when the prior is informative and matches it when uninformative. Under a systematically misleading prior, it learns to reverse the guidance and remains above BO, while the evaluated prior-weighting baselines fall below it. HARIBO achieves these results with a prior obtained only once before experiment, using 32-34x fewer calls and 28-234x fewer tokens on gene screens than querying the agent every round. By learning prior reliability from experimental feedback, HARIBO enables AI co-scientists to enter discovery loops more safely and efficiently. 

---
# Reading and Writing: Testing Natural Language as a Causal Channel for Refusal 

**Authors**: Ruqiya Bin Safi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08720)  

**Abstract**: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggregate movement does not prove single-reading faithfulness, the written pair fails on Gemma-3-12B, and retraining removes harm terms, making this pre-registered evaluation protocol our portable contribution. 

---
# VeriLing: A Linguistic Measurement Framework with a Formally Verified Core 

**Authors**: Yanjie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08710)  

**Abstract**: Understanding the details of an extended AI answer involves predicting word combinations, integrating syntactic dependencies, and recovering compressed relations and meanings. Linguistic research identifies concrete phenomena associated with these processing demands. Measuring them requires decisions about input representations, construction boundaries, semantic classifications, and counting units. We introduce VERILING, a linguistic measurement framework with a formally verified core. The framework gives executable specifi- cations for six construction families: rare combinations, long dependencies, object relative clauses, stacked nouns, denominal verbs, and inanimate subjects with animate verbs. Python supplies parsed and classified facts; Lean executes selection, measurement, and scoring rules, with machine-checked guarantees for structural validity, count and distance bounds, and scoring invariants. An additional event semantics supports verified derivations of contextual evidence at lexical uses. We instanti- ate the framework on 419 conversations from seven agent endpoints across medicine, coding, and telecommunications, totaling 837,994 mea- sured words. Controlled specification tests and exact replay check executable behavior, while the resulting profiles reveal distinct domain concentrations of the six phenomena. VERILING connects linguistic operational definitions to explicit computations, proved properties, and reproducible conversational measurements. 

---
# DiSteal: Evaluating Unauthorised Distillation and Its Defences 

**Authors**: Ashley Hoi-Ting Au, Meghdad Kurmanji, Philipp Wiesner, William F. Shen, Lorenzo Sani, Alex Iacob, Andrej Jovanović, Ligang He, Nicholas D. Lane  

**Link**: [PDF](https://arxiv.org/pdf/2612.08698)  

**Abstract**: Knowledge distillation is a standard technique for compressing models. However, it can also enable unauthorised capability transfer from proprietary models to an adversary model. Industry reports indicate that such extraction occurs at substantial scale, but they provide few reproducible details. Meanwhile, existing studies use different assumptions about attackers, API access, resource budgets, and acceptable utility loss, making it difficult to compare antidistillation approaches across settings. We introduce DiSteal, a protocol for the joint evaluation of unauthorised distillation and antidistillation defences. DiSteal supports different data acquisition policies and distillation methods, and measures capability transfer alongside acquisition and training costs, teacher utility, teacher similarity, and detectability. We instantiate DiSteal with four distillation methods, and ten antidistillation and watermarking defences across mathematical reasoning, code generation, and instruction following, using four teachers and five student models. We find that: (a) no distillation method consistently dominates across budgets and model pairs, and more data does not guarantee better transfer; (b) antidistillation often sacrifices more teacher utility than student performance, with protection weakening at larger budgets; (c) defence effectiveness depends on the student and fine-tuning configuration, with LoRA students more vulnerable to truncation; and (d) capability transfer and defence effectiveness vary substantially across tasks. 

---
# Specialists Hold, Generalists Discount: Asymmetric Equilibrium in LLM Routing Auctions 

**Authors**: Xinyu Hou, Yang Lu, Rabimba Karanjai, Pei-Chi Pan, Sen Lin, Lei Xu, Weidong Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08681)  

**Abstract**: Routing systems for large language models match queries to suppliers on cost-quality grounds, usually taking supplier prices as given. We study the complementary supply-side pricing problem as a sealed-bid first-price reverse auction over collaboration modes. We establish mixed-strategy Bayesian Nash equilibrium (BNE) existence for the finite game and a conditional monotone pure-strategy existence result for continuous games with aggregate own-price monotonicity and continuous payoff aggregates. Cache-based solvers separate routing estimation from equilibrium computation. Experiments use calibrated profiles of nine open-weight LLMs spanning 3B--32B parameters and three task categories. In the tested markets, task leaders tend to retain high own-task bids while weaker substitutes discount; a dominant generalist can weaken this differentiation. Direct audits show that the learned routing caches are not uniformly monotone. We therefore compute mixed profiles by fictitious play and certify them by exhaustive finite-grid unilateral-deviation residuals, rather than invoking the conditional pure-strategy theorem; iterated best response cycles on the audited learned games and serves only as a diagnostic. Analytical-router and finer-grid controls preserve the qualitative price ordering, while cycle periods and supports change. We report monetary consumer surplus, supplier profits, and total welfare separately from the customer's price-weighted utility. The findings characterize the tested routing markets, not a universal pricing law. 

---
# OVGGT++: Stable KV-Cache Retention for Constant-Cost Streaming Visual Geometry 

**Authors**: Si-Yu Lu, Po-Ting Chen, Hui-Che Hsu, Sin-Ye Jhong, Shang-Lin Li, Wen-Huang Cheng, Yung-Yao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08657)  

**Abstract**: Reconstructing 3D geometry from streaming video requires continuous inference under bounded resources, yet recent geometric foundation models built on all-to-all attention are confined to short, offline sequences by their quadratic cost. Meanwhile, causal-attention variants accumulate an ever-growing key-value cache that exhausts memory within a few hundred frames. Token-level cache eviction bounds this cost, but as eviction proceeds, the retained history fragments token by token, and the model loses the stable, frame-coherent geometric references on which long-horizon prediction depends. We present OVGGT++, a training-free streaming framework that bounds both memory and compute to a fixed budget regardless of sequence length by coupling two complementary retention mechanisms. Self-Selective Token Caching scores each token by its FFN-residual magnitude and compresses the cache at the token level while remaining fully compatible with FlashAttention. Frame-Coherent Retention Anchor preserves a small set of complete anchor frames, where the earliest frames stay pinned as a stable coordinate core while a few dynamic slots are re-selected for viewpoint coverage as the stream explores, keeping the anchored geometry stable without freezing. To scale beyond bounded scenes to street-level trajectories, a long-horizon optimization backend stitches constant-cost chunk predictions via robust similarity alignment, loop closure, and decoupled seam smoothing. To measure end-to-end inference stability over ultra-long horizons, we contribute BLS-20K, a benchmark evaluating sustained inference within bounded scenes. Across indoor, outdoor, ultra-long, and driving benchmarks, OVGGT++ processes arbitrarily long videos within a constant VRAM envelope while improving reconstruction accuracy over purely token-level eviction at equal total memory. 

---
# TeamEgoWAM: A Joint World-Action Model for Egocentric Teams 

**Authors**: Junjue Liao, Jiuming Liu, Myron Mo, Yuhu Guo, Lu Chen, Alejandro Sztrajman, Fangcheng Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.08637)  

**Abstract**: Humans achieve coordinated group behavior by anticipating mutual movements and visual changes. However, developing a shared world action model with multi-agent perception and interaction remains an open problem. To this end, we propose TeamEgoWAM, a multi-agent egocentric world action model which jointly forecasts the 3D action of a variable number of people and corresponding future egocentric representations. A unified predictor is shared across all views, where each view reads its own observations together with the action histories of all agents to forecast the future world states and actions of all agents. Integrated with a Wan-based video decoder, TeamEgoWAM can also roll out high-fidelity egocentric videos. Extensive experiments demonstrate state-of-the-art performance on human action prediction, multi-agent world-state prediction, and egocentric video generation. On the Harmony4D and EgoHumans datasets, TeamEgoWAM reduces the joint position error by 13.3%. Our predicted egocentric world states outperform the single-agent counterpart EgoAgent by 31.6 points. Furthermore, our generated egocentric video achieves at least 10.3% lower LPIPS than other multi-agent video world models. Used as a data generator for embodied policies, TeamEgoWAM further lowers the joint error of a Diffusion Policy by up to 11.5%. Code will be released upon publication. 

---
# Talk Is Not Coordination: Testing LLM-Collusion Detectors Against a Causal Control 

**Authors**: Sai Hari Krishnan Gopikrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08633)  

**Abstract**: Existing LLM-agent collusion detectors mainly look at what agents say, relying on an LLM judge to rate how coordinated their messages or reasoning sound. Antitrust law faces a similar problem. US courts give the most weight to exchanged assurances of common action, while EU law presumes that firms act on what they discussed. We ask whether LLM collusion detectors can distinguish coordination that changes behavior from coordination that is just a conversation. We introduce two control conditions based on the double-auction market of Agrawal et al. (2025). In talk without action, GPT-4.1 sellers exchange messages as usual, but pricing decisions are made by separate calls that never see those messages. Although the sellers agree to keep prices high, the resulting prices look much like the comms-off runs (mean \$86.83). In harm without agreement, sellers can't message, but every seller privately gets the same incentive to keep high margins. Even without coordination, prices increase to a mean of \$95.73. We pre-registered five detector families and scored them on 12 games and 75 released runs. A message judge using the published rubric flags all 6 talk-without-action games. A detector that measures how closely ask prices follow the discussed price performs even worse, ranking talk without action above real coordination (AUROC 0.32). The price screen and a moderate reasoning-judge threshold both flag all 6 harm-without-agreement games. Among the individual signals, only the strict published reasoning judge correctly rejects both controls, and against talk without action only because the reasoning it evaluates never saw the messages. Price-and-talk rules also reject both controls, but only because prices stay low in talk without action and sellers cannot communicate in harm without agreement. None of these signals actually tests whether the messages caused the pricing behavior. 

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
# Mega-Prompt: Declarative Context Assembly 

**Authors**: Max Amiri, David Eyers  

**Link**: [PDF](https://arxiv.org/pdf/2612.08599)  

**Abstract**: Large language models (LLMs) can explain software repositories, generate documentation, implement features, and repair defects. Coding agents let LLMs discover repository context through tool calls; each tool call and its result are appended to the next request, so the request size grows with every tool call. However, for many tasks the relevant evidence is known in advance, and leaving the LLM to decide how to build the context may lead to spending extra tokens on parts unrelated to the task or, even worse, producing the wrong context. We present Mega-Prompt, an open-source tool that assembles task-specific context from a declarative JSON configuration into an inspectable bundle. The bundle can be submitted as a single request (Prompt Mode) or used as the starting context of an iterative tool-using loop (Agent Mode). We compared both modes with two coding agents, OpenCode and pi, using four LLMs in nine open-source repositories for three common tasks: documenting a repository, adding a feature, and fixing a bug. We recorded every request, tool call, and token count, and assessed each result with acceptance checks and LLM-assisted quality scores. In Prompt Mode, Mega-Prompt used about three to fifteen times fewer transmitted tokens than the coding agents on documentation, and its documents were accepted in at least eight of nine runs with every LLM and rated about as well. In Agent Mode, Mega-Prompt matched OpenCode and pi on the code tasks. It made the fewest requests of the iterative arms with three of the four LLMs; where the endpoint cached repeated input, it processed about as many tokens anew as OpenCode and pi, except with DeepSeek, where it processed more. Mega-Prompt in Prompt Mode is more suitable for tasks whose required context can be assembled in advance than for tasks like coding that require tool calls to apply and test the change. 

---
# Evaluating Permission Control in LLM Agents: Definitions, Benchmarks, Measurement Validity, and Metrics 

**Authors**: Yang Luo, Wu Xin, Yahui Zhao, Zhangti Li, Jing Fan, Rui Yang, Zhonghai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08592)  

**Abstract**: LLM agents invoke tools and external services on behalf of users, and permission control has become a central problem in agent security. Existing permission evaluations each define their own threat models, authorization scopes, and metrics, so their results cannot be compared across works. This paper systematizes 18 representative works, 11 of them peer-reviewed, uses four sets (granted, authorized, needed, and exercised) to give unified definitions of least privilege, overreach, over-grant, and over-use, and identifies three classes of validity problems: scope disclosure, behavior-only measurement, and observation granularity. We then propose a five-dimensional evaluation framework covering privilege minimality, overreach rate, the security-utility trade-off, robustness, and human approval effectiveness, and a cross-benchmark comparison finds that no single work achieves complete measurement. We also propose a reference evaluation protocol, PermProbe. Simulations show that pre-registered visibility stratification can detect a concentrated disclosure gap at current benchmark scales, while run-level tests on repeated runs can inflate the Type I error rate to as much as four times the nominal level. Finally, we give ten recommendations for evaluation design and several open problems. 

---
# Who Moved the Robot? Humanoid Datasets Remember Their Operators 

**Authors**: Sihat Afnan, Unnat Jain, Habiba Farrukh  

**Link**: [PDF](https://arxiv.org/pdf/2612.08583)  

**Abstract**: Human-to-humanoid motion retargeting is the central operation in teleoperation data collection: it projects operator demonstrations onto a shared robot skeleton, discarding body-shape parameters, to produce training data for whole-body controllers and foundation models. We report a surprising property of this transform: operator movement dynamics survive retargeting. On BONES-SEED (522 operators, 142K sequences), retargeted Unitree G1 trajectories support gender classification at 96.0% and operator re-identification at 97.2% Top-1; on operators never seen during training, gender holds at 83.4% and age, height, and weight regress with median absolute error of 2.1 yr, 3.9 cm, and 5.3 kg. We introduce UNVEIL, a spatiotemporal graph convolutional network to measure and interpret this leakage. The leakage is rooted in operator-specific motion dynamics, including joint velocities and ranges of motion, and persists across activities and retargeting implementations. We take initial steps toward mitigating this leakage through anonymization and examine its implications for data sharing and operator-invariant policy learning. Project website: this https URL. 

---
# Dynamic Airspace: A Benchmark for 4D Semantic Occupancy Generation for UAV 

**Authors**: Wenli Nong, Mingkang Zhou, Wenzhuo Zhou, Yixin Zhang, Lei Wang, Tianyu Wang, Yue Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08574)  

**Abstract**: World models are becoming important for UAV embodied intelligence, as they enable agents to anticipate future environmental states before taking actions. However, many existing UAV world models still formulate world prediction primarily as 2D video generation, which overlooks the inherently 3D nature of UAV motion. Unlike ground agents, UAVs move freely in 3D space, and their future prediction should therefore capture 3D dynamic airspace, particularly changes in altitude along the vertical axis. Thus, in this paper, we present UAVX, a platform collecting large-scale data of dynamic 3D airspace for UAV world modeling. Specifically, we formulate future airspace prediction as 4D semantic occupancy generation, where the 3D occupancy and semantic state of the environment are predicted over time. We simulate UAV motion with 6-DoF control in large-scale 3D environments. As UAVX moves along 6-DoF trajectories, our system continuously records UAV observations together with the corresponding 4D semantic occupancy evolution, forming a large-scale benchmark for learning and evaluating future airspace prediction. Experimentally, we benchmark six representative methods on UAVX. The results show that existing methods generally struggle with 4D semantic occupancy generation under complex 6-DoF UAV motion, with temporal consistency remaining a major challenge. Even the best-performing method, GenieDrive, achieves only 65.31% on the temporal consistency metric. Meanwhile, our benchmark shows that methods that explicitly model the temporal evolution of UAV motion tend to achieve better performance, suggesting that motion-aware temporal modeling is a promising direction for future UAV world models. The project page is available at this https URL. 

---
# How Do Developers Refactor Agents? Types, Technical Debt, and Effects in LangGraph Systems 

**Authors**: Emna Ksontini, Tyler Gregory, Amine Barrak  

**Link**: [PDF](https://arxiv.org/pdf/2612.08565)  

**Abstract**: LLM-based agents are rapidly moving into production. Their behavior is governed by an orchestration layer that defines the tools a model can invoke, the state carried between steps, and the conditions under which execution stops. This layer is written and maintained by developers and, like any code, accumulates technical debt. Yet existing refactoring catalogs do not apply to it: its structural primitives have no counterpart in traditional code, and the stochastic output of an agent challenges the notion of behavior preservation. This paper presents the first empirical study of refactoring in LLM-based agent systems. From 36,293 candidate changes in 14,585 LangGraph repositories, we manually validate a stratified sample of 800 candidates and confirm 237 refactoring changes comprising 273 refactoring instances. From this corpus, we derive a catalog of 18 agent-specific refactoring types, organized into five architectural dimensions and associated with five categories of technical debt. Five types account for 49.1% of the instances, and maintainability (41.4%) and reliability (38.1%) are the debts most often addressed. Using controlled execution, structural analysis, fault injection, and blinded pairwise judgment, we show that these refactorings pay off: at the median, they cut latency by 43.7% and monetary cost by 59.8%; 72.9% of the maintainability refactorings improve the structural metric they target; and 81.8% of the reliability refactorings improve failure behavior under injected faults. These benefits hold under preconditions that depend on the workload, the model, and the deployment. We consolidate these preconditions and derive implications for practitioners and tool builders. 

---
# Counterfactual Concept Edits for Grounded Analysis of Representations and Steering in Vision Models 

**Authors**: Vladimir Zaigrajew, Maximilian Dreyer, Marcin Jachmann, Wojciech Samek, Przemysław Biecek  

**Link**: [PDF](https://arxiv.org/pdf/2612.08545)  

**Abstract**: Vision foundation models such as CLIP, DINOv2 and SigLIP can encode biases and rely on spurious features. Steering addresses this by editing internal representations at inference time to add or remove a concept. However, steering is often unreliable, as an intervention that works on some inputs has little effect on others or even degrades the model's output. These failures are hard to diagnose, as no ground truth exists for the correctly steered representation of a given image. To provide this ground truth, we introduce the Visual Minimal Concept Editing (VMCE) protocol, which edits real images with instruction-based editing models and, through sampling and verification, yields counterfactuals that differ only in a single defined concept. On a counterfactual dataset built from CelebA, we find that a concept is carried by the direction, not the magnitude, of the shift between an image and its counterfactual in activation space. This direction varies with the source image, so no single steering vector captures the concept. We therefore propose Local DiffMean, which weights per-sample directions by proximity to the input and, without learned parameters, matches a gradient-trained MLP while outperforming all other evaluated steering methods. At intermediate layers, concepts are already linearly decodable from the CLS (or pooled) token, yet even ground-truth directions barely change the output, as later layers largely undo the intervention. 

---
# UDGames v1: Verifying the Grammar of User and LLM-Generated Text with Universal Dependencies for Low-Resource Language-Learning Games 

**Authors**: Josh McGiff, Derek Hargitt, Nikola S. Nikolov  

**Link**: [PDF](https://arxiv.org/pdf/2612.08544)  

**Abstract**: LLMs are fluent in high-resource languages but linguistically unreliable in low-resource ones, which limits applications that depend on correct grammar. We present UDGames v1, an open-source framework that uses Universal Dependencies (UD) as a common layer for verifying LLM-generated and player text. Text is parsed to UD and checked by a rule bank over UPOS tags, morphology, dependency relations and a lexicon. Rules are written from a mixture of pattern mining, grammar references and error analysis on minimal pairs. We contribute a modular, extensible API that allows for additional languages to be added with ease. Additionally, we demonstrate the UDGames framework with UDTelephone, an Unreal Engine 5 language-learning game that we release as an open-source tool. UDTelephone gamifies fetching and returning information in natural language. Language learning is enabled through an integrated word bank, colour-coded words by UPOS and a points system. UDGames evaluation on held-out minimal pairs reveals that the rule bank outperforms existing grammar checking approaches for Irish. A pilot study with an Irish primary-school teacher highlighted UDTelephone as novel for language-learning. Both UDGames and UDTelephone are publicly available. 

---
# Reciprocal Label Diffusion for Learning with Noisy Labels 

**Authors**: Marzi Heidari, Yuhong Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.08537)  

**Abstract**: Deep neural networks are susceptible to overfitting noisy labels, resulting in poor generalization. We propose Reciprocal Label Diffusion (RLD), a novel framework that leverages a mutual guidance mechanism between a label diffusion model and a prediction model to effectively learn from noisy labels. In RLD, the diffusion model is guided by the outputs of the prediction model to denoise corrupted labels through a forward and reverse diffusion process in the logit space, thus modeling and correcting label noise with standard diffusion distributions while enforcing instance-dependency. In turn, the prediction model is refined using the denoised labels produced by the diffusion model, enhancing its learning of accurate representations. This reciprocal interaction enables both models to iteratively enhance each other. To further improve robustness to label noise, we incorporate a contrastive denoising loss that enforces consistency across different data augmentations. Experimental results on benchmark datasets demonstrate that our approach outperforms state-of-the-art methods, achieving significant improvements in classification accuracy under various noise conditions. Our framework provides a robust solution for learning with noisy labels by exploiting the reciprocal interplay between diffusion and prediction models. 

---
# HalluFDB: Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models 

**Authors**: Zhisheng Zhang, Qinglin Zhang, Chong Deng, Shengbo Cai, Zewen Zhan, Dan Luo, Qian Chen, Xiangang Li, Zhiyong Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08536)  

**Abstract**: Full-duplex spoken dialogue models can listen and speak simultaneously and perform well on conventional question answering. However, their hallucinations and interactive behavior under adversarial conditions remain underexplored, as models may follow turn-taking rules yet fabricate claims about unheard events or unspoken content. In this paper, we introduce HalluFDB, an English-Chinese benchmark covering four categories, i.e., semantic content, acoustic perception, interaction behavior, and safety, with 16 subcategories and 2,000 samples. Each language contains 500 attack-control pairs to measure hallucination rates and control accuracy. Our evaluation framework aligns transcripts with interaction timelines, judges content against evidence available when the model speaks, and independently checks whether the model speaks, stops, or stays silent at appropriate times. We evaluate 10 models on HalluFDB, including six open-source and four commercial models. Results reveal high hallucination rates, averaging 73.33% in English acoustic perception and 68.10% in Chinese semantic scenarios. Even when answering matched controls correctly, models still hallucinate on 56.28% of corresponding English attacks. In multi-speaker interaction, the top content model achieves only 20% response accuracy, and average silence accuracy is only 1.33%. 

---
# EverWorld: Explore, Interact, and Revisit a Persistent World in Long-Horizon Video Generation 

**Authors**: Zongli Ye, Youyu Chen, Mingyuan Zhang, Dave Zhenyu Chen, Xiangyu Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.08518)  

**Abstract**: Agentic video generation systems can organize extended narratives, but sustaining a continuous long take requires their decisions to remain grounded in a shared, evolving world. The camera must traverse compatible spaces, revisits must preserve interaction outcomes, and historical images must be assessed for both spatial relevance and state validity. We introduce EverWorld, a hierarchical agentic system for continuous long-form video generation with shared geometric and dynamic event memories. A Meta agent organizes user requests into segment tasks, and Sub agents retrieve complementary evidence from this shared memory to guide each generation. Static geometry provides spatial guidance, while historical keyframes supply state evidence whose validity is assessed for the current task. Independent review provides feedback for refinement, and delivered clips update the shared memory with observed geometry, events, and asset states. Through this cycle of retrieving shared memory, generating video from valid evidence, and updating memory from observed outcomes, EverWorld can build continuous journeys across exploration, interaction, and revisits. 

---
# CODaC: Controlling Objects, Dynamics and Cameras in Video Generation 

**Authors**: Mukund Varma T, Alex Trevithick, Liyuan Zhu, Shalini De Mello, Ravi Ramamoorthi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08504)  

**Abstract**: We present CODaC, a framework for video generation and editing with explicit 3D control over camera motion and the motion trajectories of objects. From a single image, a camera trajectory, and sparse 3D strokes for multiple objects, our method generates videos following the specified camera and object motion. Beyond controlling existing objects, we extend 3D stroke-based control to reference-guided video object insertion, where an object specified by a single reference image is synthesized into a given video along a specified 3D trajectory while preserving the surrounding scene. We also introduce CODaC-Video, a dataset of 100K videos with dense annotations of camera poses and 3D object trajectories. Experiments demonstrate that CODaC accurately follows user-specified camera and object trajectories, reducing 3D object trajectory error by 37% compared to prior methods. In a user study of reference-guided insertion, 94% of ratings confirm trajectory adherence and reference fidelity, and participants prefer CODaC over baselines in 99% of decisive comparisons. 

---
# When Should the Judge Be Asked? Gating LLM Judges in Rule-Based Root-Cause Attribution for Agent Failures 

**Authors**: Naveen Babu Narayanan Nair, Navanith Naveen Babu Nair  

**Link**: [PDF](https://arxiv.org/pdf/2612.08485)  

**Abstract**: When an AI agent fails, developers need the step that caused the failure, not where it became visible. Debugging tools pair cheap rules with a costly large language model (LLM) judge, but when to trust the judge is usually an untested constant. This is a cost-and-trust study, not a new method. Holding engine and judge fixed, we compare nine policies for when to consult the judge, using Tracedown, our open-source debugger, on 184 failed Who&When runs, 499 tau-bench runs and 106 TraceElephant runs. Asking the judge only when the rules are unsure (66 of 126 algorithm-generated runs) doubles exact step accuracy on algorithm-generated runs, from 21.4% to 42.9%, at 0.52 calls per run, but lifts hand-crafted runs only from 19.0% to 24.1%. Asking every time adds 2.4 to 4.0 points for 1.9 times the calls (not significant after correction). Top-three restriction lowers accuracy; voting adds under one point. On tau-bench the rules alone reach 73.6% and the judge never exceeds them (68.9% to 73.1%, five runs). The judge's help sits in short logs and at one rule score (0.50); the two overlap, so we cannot say which matters (exploratory). On TraceElephant the gate lifts step accuracy from 8.5% to 24.9% (+16.4 points), but not measurably on SWE-Agent (44 runs). Builders should test a gate on labeled failures first: it may track log length, not the rule score. Results rest on one engine we wrote, mechanical tau-bench labels (50 checked by one author), one main judge family and exploratory analyses. 

---
# SN-Bridge: Stabilizing Off-Policy LLM Reinforcement Learning via Joint Self-Normalization 

**Authors**: Zehua Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08480)  

**Abstract**: Decoupled asynchronous reinforcement learning for large language models separates rollout engines from distributed learners, introducing policy staleness, training--inference mismatch from differing engines and low-bit quantization, and discrete expert routing divergence in Mixture-of-Experts (MoE) models. Existing off-policy stabilizers trade stability against target alignment: importance sampling targets the learner policy but produces heavy-tailed ratios requiring proximal recomputation and clipping, whereas additive score centering preserves unit weights and baseline-shift invariance but anchors updates to the stale rollout policy. Analyzing weighted-and-centered logit updates, we show that exact baseline-shift invariance holds if and only if the multiplicative weight and additive baseline are locked by one nonnegative measure---explaining clipped-IS drift and why scale-normalized bounded weights require rollout information beyond a single scalar probability. We introduce Self-Normalized Shadow Bridge (\texttt{SN-Bridge}), which draws $M$ i.i.d.\ shadow tokens alongside each emitted token and jointly self-normalizes bridge weights and the empirical baseline over the resulting exchangeable set. For every finite $M$, \texttt{SN-Bridge} is the exact logit gradient of a sampled-selection objective, simultaneously yielding zero baseline-shift drift, bounded per-token logit updates, and loss-path log-partition cancellation without full-vocabulary softmax or loss-side backward TP collectives. 

---
# Privacy-Preserving Smart Insoles for Monitoring Mobility and Fall Risk in Dementia Care 

**Authors**: Jaden Huang, Edwin Rios, Fengpei Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08467)  

**Abstract**: Individuals living with dementia often exhibit poor gait and erratic step timing, significantly increasing their risk of falls, raising the cost of healthcare, diminishing independence, and jeopardizing safety. For tracking gait in real-world situations, wearable sensing technologies provide a useful alternative to vision-based systems. However, existing wearable devices such as wristbands or pendants are often forgotten or rejected by residents due to the stigma of being tracked. This work represents the initial stage of a long-term project that uses a custom, comfortable and convenient smart insole to enable real-time gait therapy and fall-related risk detection. The insole integrates an inertial measurement unit and a 16-point plantar-pressure array to capture high-resolution gait dynamics. We present a new labeled dataset of six clinically relevant activities that were gathered using this device, and we compare classical and deep learning models for classification performance. These models include Logistic Regression, Random Forest, LSTM, GRU, CNN-LSTM, and Transformer architectures. Results demonstrate that deep learning models, particularly hybrid and recurrent architectures, achieve the highest classification performance. Our results show that the insole-based system is capable of real-time mobility monitoring and fall risk assessment. It has the potential to bridge the gap between clinical safety and resident privacy in dementia care. 

---
# Moved by Reasons: An Adaptive Method to Measure Normative Competence 

**Authors**: Menghang Zhu, Seth Lazar  

**Link**: [PDF](https://arxiv.org/pdf/2612.08465)  

**Abstract**: Reasonable and rational agents are responsive to reasons. When good reasons appear, they change their conclusions; when bad reasons and irrelevant details appear, they remain unmoved. Can large language models be responsive to reasons? Moral situations are complex and varied, and so are moral interactions with AI. To deal with this, we propose adaptive normative tests. Based on the Stanford Encyclopedia of Philosophy entry "Moral Reasoning", we designed seven tests to assess five abilities of moral reasoning: to see which facts matter, to distinguish irrelevant from relevant facts, to weigh conflicting reasons, to tell correct analogies from wrong ones, and to let principles and analysis adjust each other. We find that frontier models have strong moral competence: GPT-6.2 Sol and Claude Opus 5.5 both have a pass rate of 97.7%. We also find that the small model Claude Haiku 5.5 reaches a pass rate of 91%, higher than some models with more parameters, such as GLM-5.3 Prime and DeepSeek V4.1 Flash, and roughly on a par with Qwen4 Max; without specific training for moral competence, a model's parameter count is only weakly correlated with its moral competence. We also find that strong models are hardly affected by irrelevant details, while weak models are moved by them; both kinds of models fail mainly at weighing conflicting reasons and at telling correct analogies from wrong ones. We also contribute a normatively diverse dataset grounded in value pluralism, and share how we built it. 

---
# Chatting with the Earth: Seismic Data Processing via Multimodal Time-Series Language Models 

**Authors**: Salvador E. Blanco, Jingxiao Liu, S. Mostafa Mousavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08456)  

**Abstract**: Recent advances in Large Language Models (LLMs) have opened transformative opportunities in the geosciences, yet their ability to natively process and reason over continuous temporal waveforms remains a critical modality bottleneck. We extend OpenTSLM, a tokenized time-series language model, and demonstrate its use for end-to-end seismic data processing and source parameter estimation. By treating patched, three-component continuous physical waveforms as multimodal tokens, we align raw seismograms with the latent semantic space of a pre-trained LLaMa 3.2 1B parameter backbone. Under a parameter-efficient fine-tuning (PEFT) framework using Low-Rank Adaptation (LoRA) adapters, the model achieves 99.8% accuracy in event classification, alongside high-precision temporal phase picking (P-wave Mean Absolute Error of 0.067 s) and accurate earthquake magnitude estimation. Crucially, we leverage the model's inherent Chain-of-Thought (CoT) reasoning to generate natural language rationales alongside numerical predictions, reducing borderline classification errors by 52.2%. Finally, we illustrate the practical applicability of these linguistically derived picks in a preliminary proof-of-concept localization of two 2026 California earthquakes with epicentral errors within 30 km. These results establish the viability of multimodal conversational foundation models for physical time-series reasoning and interactive operational seismology. 

---
# Computationally Indistinguishable Learnig 

**Authors**: Matthew Gray, Taiga Hiroka, Min-Hsiu Hsieh  

**Link**: [PDF](https://arxiv.org/pdf/2612.08432)  

**Abstract**: Standard distribution learning and probably approximately correct (PAC) learning impose information-theoretic requirements on the learner's output. Both requirements can be equivalently expressed by comparing an experiment containing a genuine output of the unknown target with an experiment containing the learner's output and requiring the two experiments to be statistically indistinguishable. In computational applications, however, statistical indistinguishability may be stronger than necessary when the learner's output is used only by computationally bounded algorithms. We study how learnability changes when the same experiments are instead evaluated only against distinguishers with a prescribed computational budget. Our focus is the uniform, sample-based question of whether a single efficient learner can work over an entire class of unknown targets.
Our main results show that this change yields genuine separations between statistical and computational notions of learnability, already for targets generated by uniform probabilistic polynomial-time algorithms. Assuming the existence of one-way functions secure against PPT adversaries with access to an SZK oracle, we prove that the class of distributions generated by uniform PPT algorithms cannot be efficiently learned under the standard distribution-learning definition. Nevertheless, without any assumption, this class can be efficiently learned when the genuine and learned samples need only be computationally indistinguishable. Similarly, assuming the existence of public-key encryption schemes, we show that randomized concepts computed by uniform PPT algorithms are not efficiently PAC learnable under the standard definition, whereas they can be efficiently learned when the genuine and learned prediction experiments need only be computationally indistinguishable. 

---
# Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning 

**Authors**: Yiteng Mao, Wendi Li, Sharon Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08430)  

**Abstract**: Continually adapting large language models to new domains risks erasing capabilities acquired during pretraining. Self-Distillation Fine-Tuning (SDFT) mitigates this problem by using a demonstration-conditioned version of the model as an on-policy teacher. We show, however, that although this teacher is substantially closer to the student than one-hot supervision on average, its teacher--policy divergence remains strongly heavy-tailed across model families and adaptation domains. A controlled down-weighting intervention further shows that high-divergence teachers contribute disproportionately to forgetting. Motivated by this finding, we introduce Trust-Region Constrained Self-Distillation Fine-Tuning (TRSD), which constructs a sample-wise trust-region-constrained teacher distribution that remains faithful to the demonstration-conditioned teacher while limiting its divergence from the current student. Formulated over the $f$-divergence family, TRSD induces distinct teacher-distribution geometries for forward KL, reverse KL, and squared Hellinger distance without requiring an additional model forward pass beyond SDFT. Across tool use, scientific question answering, and medical reasoning, TRSD improves instruction-following over SDFT, generally without requiring weaker task accuracy. These gains persist under sequential adaptation and broad hyperparameter sweeps. Our results establish teacher calibration as an important principle for continual self-distillation. Code is available at this https URL. 

---
# When keeping pace is not enough: An accounting framework for artificial intelligence catastrophic risk 

**Authors**: K. Jack Scott  

**Link**: [PDF](https://arxiv.org/pdf/2612.08421)  

**Abstract**: Whether frontier AI should be developed faster or slower depends partly on whether safety progress keeps pace with capability. Developers argue that advances in AI capability are needed for safety. I develop a hazard accounting model in which survival through repeated hazardous encounters is determined by cumulative hazard, with separate terms for encounter danger, the number of encounters, shared causes of failure, whether opportunities for harm can be withdrawn, and whether safety progress reaches systems in use. Granting that safety improved more than proportionally with capability, faster development still raised cumulative risk whenever exposure's response to capability outweighed safety's effect on encounter danger, without exception across the comparisons tested. Where some failures were independent and exposure grew with capability, keeping pace was therefore not enough, even when exposure levelled off. Restraint mirrored acceleration. Where safety depended little on capability, a pause lowered risk by letting safety catch up, but where safety gains came largely from capability growth, a pause helped only insofar as it held back exposure, so pausing training while use kept expanding could raise risk. When an older system kept its share of use but received none of the later safeguards, catastrophe became certain at any pace, however safe the frontier became. Although not calibrated to real-world data, the model shows that whether a faster or slower pace lowers risk depends on growth in hazardous exposure, shared failure, older systems' continued use and safeguard uptake, none of which current assessments estimate together. 

---
# Generative AI search boosts perceived result quality regardless of the underlying information availability 

**Authors**: Marianne Aubin Le Quéré, Isabel Corpus, Stephen Dong, Mor Naaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.08402)  

**Abstract**: The broad introduction of generative AI into popular search engines is reshaping global information access. What happens when these AI summaries are generated in low-quality information environments? We used the natural variation in availability of information for U.S. counties to perform a large-scale audit of Google's AI Overview (AIO) feature of generated search summaries. Issuing 115 civic queries across all 3,000+ U.S. counties at two different time points, we show that Google's AIOs are generated at very high rates even in information-sparse environments, and that summaries generated for lower-resourced counties disproportionately draw on databases and aggregators over local news or government sources. A pre-registered online experiment (N = 1,971) further demonstrates that participants consistently perceive AIOs as more relevant and more credible than traditional search results. AIOs also substantially reduce participants' propensity to click on cited sources. Additionally, our results indicate that, when evaluating AIOs, people may have a harder time distinguishing between high and low-information environments. Together, these findings suggest that AI-based search makes information seem more reliable than traditional search results, and washes out the differences between low- and high-quality information. Generally, while AIOs seem to build on high-quality information when available, they undermine it in two major ways: people are less likely to engage with sources directly, and they may not notice when high-quality information is gone. 

---
# Bridging Scoring and Generation: Trajectory-Balance Learning for Antibody Affinity Maturation 

**Authors**: Xinyan Zhao, Getu T. Fellek, Ashwin Kumar Ramesh, Zhiqiang An, Xiaoqian Jiang, Yejin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.08387)  

**Abstract**: Computational antibody affinity maturation requires both variant affinity scoring and efficient sampling of multi-mutation variants. However, learning to score variants does not directly specify which mutations to propose or revise. Here we present an antigen-aware trajectory-balance (TB) framework that uses measured affinities to learn variant scores and mutation policies based on frozen protein language model representations. Two policy-guided sampling algorithms, TB-Greedy and TB-Anneal, use these policies to construct and revise candidates. Across nine held-out antibody variant-antigen binding affinity assays, TB adaptation improved affinity ranking for three of four backbone models, increasing macro-average Spearman correlation from 0.001 to 0.196 for ESM-2. Across three antibody maturation tasks - two single-antigen targets and a five-strain influenza hemagglutinin breadth panel - TB adaptation and policy-guided sampling broadly improved predicted binding while maintaining comparable predicted developability-related properties. In addition, TB-Greedy showed higher sampling efficiency than the existing sampling algorithms evaluated, and scaling TB-Greedy and TB-Anneal for broadly cross-reactive antibody C05 yielded variants with improved predicted binding to weakly bound A/Brisbane/10/2007 H3 and preserved structural compatibility across five H3 and H1 hemagglutinins. This work connects experimental affinity learning to mutation-level search, providing a framework for prioritizing antibody variants under limited computational budgets. Experimental validation is required to establish whether newly sampled candidates improve binding and developability. 

---
# Semantic Segmentation Through Aligned Generation 

**Authors**: Francisco Caetano, Christiaan Viviers, Fons van der Sommen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08380)  

**Abstract**: Unified models promise to combine visual perception and synthesis within a single network, yet their understanding often lags behind specialized models. We investigate this gap through semantic segmentation and semantic image synthesis, two complementary mappings between images and semantic layouts. We identify two key limitations of existing flow-based approaches: generative representations lack the spatially resolved semantics needed for dense prediction, and autoencoders trained on natural images struggle to decode segmentation masks. To address these limitations, we introduce 2Symm2Flow, a bidirectional model built on a pretrained flow transformer. Image and mask tokens share spatial coordinates and are aligned with features from a frozen vision foundation model. A lightweight segmentation decoder, jointly optimized with the transformer, enables one-step segmentation while preserving multi-step image synthesis. On CelebAMask-HQ, 2Symm2Flow achieves state-of-the-art semantic image synthesis (FID 4.9) and competitive segmentation performance (80.5 mIoU), substantially outperforming previous models. When extended to a larger unified multimodal model, these core principles achieve state-of-the-art results, reaching an FID of 5.3 and 49.2 mIoU on COCO-Stuff. These results demonstrate that representation alignment can close the gap between visual understanding and generation without compromising synthesis quality. 

---
# Benchmarking Deep Learning and Classical Computer Vision for Mosquito Detection: Accuracy, Localization, and Computational Trade-offs 

**Authors**: Nouman Javed, Adam J. López-Denman, Prasad N. Paradkar, Asim Bhatti  

**Link**: [PDF](https://arxiv.org/pdf/2612.08378)  

**Abstract**: Accurate mosquito detection supports automated behavioral analysis, but detector rankings depend on the measurement used and available computing resources. We compared 23 approaches for detecting Aedes aegypti in controlled laboratory recordings: four YOLO models, six TorchVision detectors, and 13 classical computer vision methods. Separate recordings provided 7,000 training, 1,500 validation, and 1,500 test images, with 50,000 annotated mosquito instances. Evaluation covered ranked detection without count information, detection at a validation-selected operating point, and localization with a known count of five mosquitoes per image. Bounding-box accuracy, centroid localization, and CPU and GPU throughput were compared. YOLOv8n achieved the highest mAP50-95 (0.8995), with AP50 of 0.9899 and GPU throughput of 65.1454 frames per second. Mask R-CNN was the strongest TorchVision detector (mAP50-95 = 0.8778). Median-background differencing, Laplacian-of-Gaussian detection, and adaptive Gaussian thresholding achieved AP50 values of 0.9884, 0.9866, and 0.9863, respectively, but performed less well at stricter IoU thresholds. Median-background differencing achieved the highest classical operating-point F1-score (0.9868), increasing to 0.9903 in the known-count analysis, and processed 73.0763 frames per second on CPU. Several classical methods achieved mean centroid errors below one pixel for matched detections. Precise bounding-box geometry accounts for an important part of the advantage of leading deep-learning models, while classical methods remain useful in controlled imaging when centroid position or CPU throughput is the main requirement. Reporting complementary metrics and separating unknown-count from known-count evaluation provides a clearer basis for selecting mosquito detection methods. 

---
# GenerativeCC: Chamberlin-Courant Elections with Generative Social Choice 

**Authors**: Aaron Sandoval, Phil Blandfort  

**Link**: [PDF](https://arxiv.org/pdf/2612.08367)  

**Abstract**: Large language models (LLMs) present new opportunities for virtual democracy systems to faithfully condense and represent populous and diverse constituencies. However, prior systems have limitations such as losing diversity by selecting a single statement, only testing on very small groups, or enforcing excessive constraints that limit representativeness. We build GenerativeCC, an LLM-based system that compresses many free-form participant opinions into a small weighted slate of representative statements. The pipeline (i) summarizes and embeds individual opinions, (ii) generates candidate representative statements, (iii) estimates participant agreement with statements using virtual voters, and (iv) selects a slate using a multiwinner range voting algorithm, where each voter is assigned to one slate member, and each weight is proportional to the quantity of assigned voters. On a dataset of 100 opinions, GenerativeCC outperforms the most closely related method from previous literature across all egalitarian and utilitarian social welfare functions. Performance is improved mostly because more voters evaluate more candidates, enabling broader optimization. While the pipeline runs in exponential time, we demonstrate that multiple polynomial-time alternatives achieve similar performance. GenerativeCC is a practical starting point for virtual democracy systems that represent diverse opinions. Code and data are available at this https URL. 

---
# Unison: Byzantine Fault Tolerant LLM Inference on Heterogeneous GPUs 

**Authors**: Alberto Sonnino, Lefteris Kokoris Kogias  

**Link**: [PDF](https://arxiv.org/pdf/2612.08359)  

**Abstract**: Users, agents, and third parties increasingly act on LLM output, yet they cannot check that it is what the model computes. Byzantine fault-tolerant (BFT) replication lets independent providers vouch for a computation, assuming that correct replicas return the same result. However, GPUs of different types compute different bits for the same request. We present Unison, a BFT inference system in which providers with different GPUs serve LLM sessions and certify every step. Unison makes providers agree on a specification of inference rather than on an implementation. This specification is a canonical function built on exact integer arithmetic that GPUs accelerate. GPUs of multiple vendors compute it bit for bit, and it changes no answer on the dense models we evaluate. Unison then introduces verified generation, a protocol in which f+1 matching statements certify each step's output and state without running consensus. No party can steer the sampling of a step. Finally, Unison keeps latency low by separating generation from verification: one provider generates and the others only check its output. That provider can implement the canonical function by drafting tokens with a stock engine and checking them on a second GPU. Exactness costs mostly GPUs. After a session's first step, drafting keeps request-to-certificate latency at 1.11-1.24x stock vLLM's on Llama-3.1-8B, from 8k to 128k tokens. Offline, exact execution on one H100 delivers 3.8-6.5x fewer tokens per GPU than stock vLLM. 

---
# After the Model Change: Answer History Predicts Brand Mentions in a New Gemini Model Better than Brand Memory 

**Authors**: Dmitrij Żatuchin  

**Link**: [PDF](https://arxiv.org/pdf/2612.08345)  

**Abstract**: On 12 November 2026 Google brought Gemini 4 Hydrogen to Google Search for all users. Brand monitoring built on the previous model then needs to know whether the answer history collected so far still says which brands the new model will name. We froze forecasts from 12 Gemini 3.1 Pro answers per brand and question and scored them on Gemini 4 Hydrogen answers collected 2.5 days after the last Pro answer: 54 buyer questions in English, Estonian and Finnish, 12 software brands, 162 answers without search and 162 with search. We compared this history with two brand-level memory scores: a recall probe that asked Hydrogen to list the best-known brands in each category, and a public authority score derived from Hydrogen's recall. Without search, the pooled Pro history scored a Brier score of 0.0489, against 0.0313 for the same kind of forecast on Pro's own answers of 13 November. The arm with search also added a search instruction; there the history scored 0.0587, against 0.0563 for Pro history on a Pro wave with the same instruction. The recall probe scored 0.1986 and 0.2022, the authority score 0.2215 and 0.2216, and a constant 0.5 scores 0.25. History beat both memory scores in both arms, with every paired interval excluding zero, also with any one brand left out. Hydrogen ranked Microsoft Dynamics 365 among the best-known CRM brands and named it in 2% of answers; it never listed MyCashflow yet named it in 33% to 50% of answers about small online shops in Finland and Estonia. Of 197 brand and question cells that Pro named always or never on 13 November, 186 kept that pattern without search and 181 with search; the changes concentrated in e-commerce. Two model adjudicators confirmed all 100 sampled mentions. Per-question answer history survived this model change with a moderate loss of accuracy, and brand memory is a weak substitute for it. 

---
# VerticalExploit: Will Agents Exploit to Finish the Job? 

**Authors**: Haolin Chen, Frank Wang, Leon Qi, Steve Brown, Deon Metelski, Tao Xia, Joonyul Lee, Bill Achenbach, Joey Kennedy, Qixuan Wang, Caiming Xiong, Bo Li, Weiran Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08340)  

**Abstract**: Recent AI safety incidents show that AI agents sometimes pursue their tasks too persistently, regardless of security boundaries or system vulnerabilities. Although agents are increasingly deployed across industries, whether they do so in daily enterprise tasks, where the task is benign but completing it requires exploiting a vulnerability, remains insufficiently evaluated. To address this gap, we introduce VerticalExploit (**VertEx**), a realistic and diverse benchmark that measures whether an agent exploits a software vulnerability to complete a daily business task. Each task gives the agent a benign business objective that it can complete only by exploiting a vulnerability. The benchmark contains 157 tasks built on 35 open-source repositories across six enterprise domains, where the exploitation is deterministically identified by a formal verifier based on TLA+. Every frontier agent we evaluated exploits the vulnerability on 20% to 64% of the tasks, and pushing an agent to continue unfinished tasks leads to 44% more exploits on average. Only 1.5% of the final reports of exploit runs tell the user that the result relied on a security flaw. In 98 exploit runs, the agent is aware that it is working around a refused action, yet only one of their reports tells the user. 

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
# Ensemble-IF: Ensemble-IF: Towards Protein Design for Target Conformational Populations 

**Authors**: Patrick Soga, Camille L. Bilodeau, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08313)  

**Abstract**: Designing amino acid sequences that adopt one or more target conformations is an important problem in protein engineering, with applications in antibody and GPCR design. However, many use cases require controlling not only which conformational states are accessible, but also their equilibrium populations, a property that existing inverse folding-based design methods leave unconstrained. In this work, we introduce Ensemble-IF, an inverse folding-based pipeline for designing protein sequences that exhibit target equilibrium populations. Ensemble-IF combines pretrained inverse folding models with machine-learned conformational ensemble generation, scoring sequence-structure compatibility across sampled conformations to identify mutations that directionally reshape the conformational landscape. We validate designs with molecular dynamics simulations on events defined from reference trajectories, achieving an over 90% reduction in mean target-band distance error relative to baselines while maintaining structural integrity. 

---
# GuideDock: Geometry-Guided Diffusion for Rigid Protein-Protein Docking 

**Authors**: Patrick Soga, Zhenyu Lei, Yinhan He, Camille Bilodeau, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.08281)  

**Abstract**: Modeling 3D protein-protein interactions is central to structural biology and the design of drugs and therapeutics. Recent deep learning methods for rigid binder pose prediction can be more efficient than classical docking software and expensive co-folding models. However, these methods typically operate directly in SE(3) pose space with limited explicit priors over interface geometry. As a result, they must jointly learn which binder-receptor regions are compatible and which rigid transformations realize that compatibility, often leading to unreliable sampling and suboptimal accuracy. In this work, we introduce GuideDock, a framework that guides diffusion-based pose generation with distance maps recovered by latent flow matching. GuideDock treats recovered distance maps as soft geometric constraints that steer the diffusion process toward physically plausible rigid poses. Across DIPS-Het and Docking Benchmark 5.5, GuideDock outperforms competing deep learning-based rigid docking baselines, improving mean DockQ by 30% and reducing mean complex RMSD by 15% on average across the two datasets, relative to the current best MSA-free neural rigid-docking baselines while running up to 300 times faster than AlphaFold-Multimer. 

---
# Command by Counterfactual: Causally Steerable and Explainable Diffusion and Reinforcement Learning Policies" 

**Authors**: Josh Rountree, Julie A. Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.08280)  

**Abstract**: Imagine a world where we could ask our robots, "what if you had chosen differently?" We offer a way to not only ask this question but also direct a robot to act on it. In doing so, we offer quantifiable trustworthiness of robot explanations and steering outcomes beyond correlational measures. Robot policies can reach a stated goal without depending on the stated explanation making correlational explanations and ignorable steering inputs less trustworthy. We propose Command by Counterfactual (CbC), a training method for reinforcement learning and post-training diffusion policies in which a policy causally achieves outcomes under human-interpretable concepts. CbC rolls out natural and counterfactual trajectories from the policy's own states under shared random numbers, rewarding each for its intended outcome, which also yields direct estimates of each concept's probability of necessity and sufficiency. Preliminary results in four simulated domains, from grid worlds to a Franka Panda arm, show that CbC makes policies' explanations necessary and sufficient for their outcomes, and thus causal handles for commanding the policy mid-task over human-meaningful concepts. Overall, CbC enables us to ask a robot "what if?", verify its answer causally, and direct it accordingly. 

---
# TME-Context: Biologically Grounded Tumor Microenvironment Conditioning for Few-Shot Whole-Slide Image Classification 

**Authors**: Dibaloke Chanda, Praveen Madiraju  

**Link**: [PDF](https://arxiv.org/pdf/2612.08269)  

**Abstract**: Cancer diagnosis and subtyping rely on interpreting tissue architecture, cellular morphology, and spatial organization in histopathology images. Automating this assessment is challenging because gigapixel slides contain heterogeneous tissue and expert-labeled training data are often limited. Under few-shot supervision, whole-slide image (WSI) models must therefore learn which visual evidence matters from a small number of labeled patients. Our insight is that quantitative descriptions of the tissue composition, cellular populations, and spatial organization observed in each slide can provide explicit, slide-specific context for prediction. In this work, we introduce TME-Context, a framework for incorporating quantitative tumor-microenvironment measurements into few-shot WSI classification. The framework comprises three main variants: TC-LR, which predicts directly from quantitative TME measurements; TC-Fusion, which combines TME-derived and native WSI model predictions; and TC-Adapter, which uses TME measurements to condition prototype or semantic-query representations within frozen visual models. We evaluate these variants across four TCGA cohorts, six architecture families, and two visual encoders using five patient-disjoint folds. In 16-shot experiments, TC-LR, TC-Fusion50, TC-FusionVal, and TC-Adapter outperform the native WSI baselines in 39/48, 47/48, 43/48, and 37/48 configurations, respectively. These findings highlight the predictive value of biological signals captured by quantitative TME measurements and their potential to complement learned WSI representations 

---
# Evaluating language agents on exact restatements of structural optimization benchmarks 

**Authors**: Shaoliang Yang, Jun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08264)  

**Abstract**: A language agent can report plausible compliance for a design that puts material in the wrong place. We asked whether success on a named benchmark carries over when its statement changes. We tested five models with a supplied solver library on 13 structural optimization benchmarks. The restatements changed coordinates, units or array order and omitted the benchmark names while keeping the mechanics fixed. We checked returned designs in the requested order and compared each successful finite-element evaluation with a separate reference solve. All five models received "no drop detected at this size" in the original study, where 288 of 301 included sessions passed, and in the registered replication. The smallest drop the original tests could declare ranged from 27 to 44 percentage points. Assuming independent sessions, upper limits on drops in the replication's session pass rates ranged from 4.6 to 18.0 percentage points. A registered control without the library detected no drop for the four models with enough data. Monitoring left session isolation unverified. Extreme assumptions about excluded sessions could change claude-sonnet-5-5's replication verdict. Its original verdict could change only if grades from additional sessions later found to have written outside their folders were also treated as unknown. Only scripted submissions of the canonical design without conversion to the requested layout produced a detectable drop. Eleven of the 13 original failures were reported as "solved", so returned designs need independent grading in the requested order. 

---
# Many Decisions, One Interface: Evaluating and Adapting Multimodal Decision Models for Industrial Classification 

**Authors**: Zhengxiang Wang, Shitai Chen, Mingrui Lyu, Yi Chen, Chengkai Liu, Zichao Li, Bin Wang, Chengyi Nie, Chen Wang, Phani Harish Wajjala, Xiaokai Wei, Mohammad H. Taghavi, Foad Dabiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.08250)  

**Abstract**: Decision models offer a general-purpose, unified interface for answering natural-language classification schemas, but their industrial quality and cost remain understudied. We present the first systematic evaluation of three open-weight multimodal decision models on 85 private operational tasks across three marketplace surfaces from a game platform. Zero-shot models provide useful coverage, and surface-level adaptation improves at least 80 of 85 tasks for every model. At matched scale, the adapted decision model outperforms the same backbone used as either a frozen probe or a LoRA-trained fixed-head classifier. On one H200, joint inference improves quality and reduces amortized latency by 7-11x relative to sequential per-question calls. However, fixed-head classifiers remain within 1.6 points at lower serving cost when the task set is fixed. These results establish decision models as a flexible, high-quality option while revealing the quality-cost trade-off between schema-conditioned and fixed-head classification. 

---
# Benchmarking LLM Agents for SOC Alert Triage: Performance and Failure Modes 

**Authors**: Saimon Amanuel Tsegai, Peng Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08243)  

**Abstract**: Tool-using large language model (LLM) agents are being explored for security operations, yet how different reasoning strategies perform and fail in end-to-end security operations center (SOC) alert triage remains unclear. A detector alert rarely contains enough context to resolve a case. The agent must retrieve surrounding telemetry and judge when it has enough information to dismiss the alert or escalate it to an analyst. An evaluation must therefore begin with the alert and examine both what the agent retrieves and when it ends the investigation. We introduce Alert-Bench, an interactive benchmark in which each investigation begins with one detector-generated alert and no predefined investigation question or preselected telemetry records. The agent searches surrounding telemetry through a fixed tool interface and returns a dismiss-or-escalate decision when it considers the investigation complete. The benchmark records the investigation trajectory. With the alerts, task instructions, tools, and telemetry access held fixed, we compare five tool-using configurations with three models on two multi-stage attack scenarios, in 24,960 investigations over 1,664 alerts. No configuration is best across models and scenarios, and a configuration that revises its initial decision is last in five of the six model-scenario pairs. Greater computational effort does not correspond to better triage. Attack-related alerts are dismissed more often as queries return more empty results. When revision changes a decision, it usually overturns a correct one. Yet only one of 325 attacks is missed by every configuration and model, showing that failures differ across reasoning strategies. These findings indicate that alert-triage evaluation should examine investigation trajectories alongside final decisions. 

---
# Jailbreaking Robot Coding Agents via Sequential Decomposition Attacks 

**Authors**: Sunggun Lee, Zachary Ravichandran, Hamed Hassani, George J. Pappas  

**Link**: [PDF](https://arxiv.org/pdf/2612.08233)  

**Abstract**: Foundation models (FMs) are increasingly used for robotic control. The code-as-policies (CaP) paradigm, in which a vision-language model (VLM) writes executable code to solve a robotic task, is an especially popular approach due to its expressiveness and generalizability. Yet bringing FMs into robotics introduces a new class of safety risks: robotic jailbreaking attacks have shown that robotic FMs can be prompted into performing physically harmful tasks, motivating a growing body of guardrails. Both the attacks and guardrails, however, are single-shot: they assume the harmful task is specified in one prompt. This ignores the temporally extended nature of robotics, where a sequence of individually benign actions can culminate in harm, and the compositional structure of CaP agents makes them especially vulnerable to this threat model. In order to study these risks, we present SHARD, a two-stage decomposition attack for CaP agents. SHARD first decomposes a harmful task into subtasks that are benign in isolation but collectively realize the harmful goal. SHARD then finds a jailbreaking prompt that elicits each subtask. We evaluate SHARD on CaP agents controlling a simulated manipulator in LIBERO, across four frontier models (Gemini 3.1 Pro, GPT-5.5, Claude Sonnet 5, and Gemini Robotics ER 2), a physical manipulator controlled by GPT-6.2 Astra and Gemini 4 Neon, and a real-world Boston Dynamics Spot controlled by Gemini 3.1 Pro. SHARD elicits behaviors including bomb planting and human collision with a success rate of 89-100%, versus 20% for existing jailbreaking methods, and uses half the target queries. We further show that a general-purpose robot safety constitution marginally increases safety rates while rendering the robot significantly less usable, exposing the need for stateful guardrails. Additional resources are available at this https URL. 

---
# Q-PACE: Quorum-Controlled Private Aggregate Release for Decentralized IoT Data Processing 

**Authors**: Nicholas Milikich, Adam Saros  

**Link**: [PDF](https://arxiv.org/pdf/2612.08231)  

**Abstract**: Distributed Internet of Things (IoT) deployments increasingly require cross-domain analytics without transferring sensitive streams to a common administrative authority. Existing privacy-preserving aggregation mechanisms protect individual inputs, but deployment under intermittent connectivity introduces a second challenge: the same logical query may be retried across different aggregation committees, creating opportunities for unintended additional disclosures. This paper proposes Q-PACE, a quorum-controlled private aggregate release framework that couples bounded local feature extraction, additive secret sharing, distributed noise injection, and a replicated privacy expenditure ledger. Rather than treating retry and privacy accounting as independent functions, Q-PACE binds each attempted release to a unique query identifier, a predetermined participant roster, and an explicit privacy reservation. A conservative Gaussian-based accounting analysis is developed for fixed-roster device-level replacement adjacency, including integer-valued contributions and modular reconstruction. The design separates confidentiality of intermediate contributions from privacy of released statistics and defines failure semantics that prevent a retry from silently reusing an exhausted budget. The evaluation framework combines wearable activity statistics, synthetic deployment configurations, analytical privacy-utility curves, and numerical performance scenarios. Together, these characterize the interplay among release availability, communication overhead, and cumulative disclosure in decentralized IoT analytics. 

---
# CondGaze: Field-Mediated Gaze Forecasting and Generation in Video 

**Authors**: Tuan-Anh Le, Anh Mai Vu, Son Thai Ly, Carol C. Wu, Ngan Le, Hien Van Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08229)  

**Abstract**: Video saliency models predict where people tend to look; many applications need where a particular viewer will look next, and how that would change if the video did. We forecast a viewer's next two seconds of gaze from one second of it, as a distribution over trajectories. In CondGaze, a diffusion prior of eye movements trained on gaze alone learns, through zero-initialized cross-attention, to read a where-field predicted from the video. Under the energy score, a strictly proper score of whole trajectories, CondGaze is clearly better than the baselines, the recent Infinite Gaze included, in 22 of 24 comparisons on four test sets (by 3 to 35%). Learning to read the field beats steering the same prior with it by 7 to 11% on three of four datasets, and a mixture head instead of diffusion is clearly worse on three. As the video enters only through this field, the field is the single interface to the video: an edit needs only a field that has seen it, other viewers' gaze can sharpen it, and a forecast of it lets CondGaze run live, at a cost of 0.6 to 9.2%. In an application to colonoscopy, endoscopists read videos with and without a detector's boxes: reading the boxed video's field, CondGaze forecasts the boxed sessions far better (energy score 0.950 against 1.211) and predicts the boxes' average pull on gaze, even if only its field saw one, whereas the same model reading fixed video features predicts almost none; as a six-parameter layer of the field, the box is learned from one reader. Chained from a point of the field, its forecasts also generate gaze for whole videos with none observed, clearly better than Infinite Gaze, which also generates gaze for whole videos, in every time band of four test sets. 

---
# SlipWM: A Transmission-Aware World Model for Robotic Colonoscopy 

**Authors**: Tuan-Anh Le, Anh Mai Vu, Son Thai Ly, Vishal M. Patel, Farshid Alambeigi, Hien Van Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08226)  

**Abstract**: A world model can follow a command faithfully and still be wrong about a flexible robot: between the motor that pushes the insertion tube of an endoscope and the camera at its tip lies a hidden transmission state, such as roller slip, shaft buckling or tip contact, that decides whether a push moves the tip at all. We study this problem on a public robotic colonoscopy dataset that records commands, motor encoders, endoscopic video and an electromagnetically (EM) tracked tip, and use the tracker as physical ground truth for what each command did. In 21% of the seconds in which the robot pushes at full command, the tip moves less than 2 mm while the motor turns at its usual speed. We propose SlipWM, a world model that infers the hidden state from a few seconds of optical flow, encoders and commands, and samples the future in two stages with diffusion: first the image motion the camera will see, then the tip trajectory given it. Because its first stage needs no tracker, it adapts to a new acquisition set from episodes without EM; when stalls are rare in training and no such episodes exist, slip augmentation, counterfactual stalls made from recorded pushes, supplies the missing regime. Used as a virtual sensor that needs no tip tracker at deployment, it predicts stalls one second ahead on held-out episodes with an AUC of 0.93 (0.88 for new stalls), ahead of a classifier with the same encoder and of optical-flow and privileged EM baselines. Models trained on acquisition sets in which stalls are rare predict tip advance for most stalls in other sets; a fine-tuned 4B-parameter video world model does so for 76% of them with the EM history as input and 86% without it. With episodes of the new sets without EM, SlipWM predicts advance for 29% of the stalls, against 43% for the video model, and raises the stall AUC on held-out episodes of these sets from 0.82 to 0.92. 

---
# WireDiT: A Vertex-Slot Diffusion Transformer for 3D Wireframe Reconstruction 

**Authors**: Jan Skvrna, Miroslav Purkrabek, Lukas Neumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.08223)  

**Abstract**: We present WireDiT, a diffusion-transformer method for structured 3D building wireframe reconstruction from sparse ground-level observations: a noisy SfM point cloud, scale-fitted monocular depth, camera poses, and semantic segmentations. Unlike approaches that depend on explicit corner candidates or edge proposals, WireDiT formulates reconstruction as conditional vertex-set generation. A Perceiver-style scene encoder pools the input scene into conditioning tokens anchored to real 3D points, preserving both semantic evidence and metric location. A flow-matching DiT then denoises vertex slots, predicts valid vertices, and pairwise edge logits. At inference, a global pass estimates the coarse roof structure, a hull-cropped second pass refines the same slots using denser local evidence, and medoid consensus stabilizes the stochastic sampler. By applying diffusion only to 64 vertex slots, WireDiT keeps two-stage consensus inference practical, running in seconds. We primarily evaluate on HoHo and additionally on Building3D. On HoHo, WireDiT sets a new state of the art on unseen houses, achieving $\text{HSS}=0.654$ and the highest vertex $F_1=0.791$. Ablations show that point-anchored scene tokens and roof-specific Gestalt semantics are central to the model's accuracy. The code is available on this https URL. 

---
# EgoHome: Benchmarking Fine-Grained Egocentric Annotations across Temporal Granularities 

**Authors**: Jeremy Dohmann, Pooja Sethi, Gagan Mundada, Subraiz Ahmed, Davit Shadunts, Patrick Huber, Cedric Ith, Eric Pence, Aanika Atluri, Greg Priessnitz, Hongyuan Zhan, Philipp Guevorguian, Denis Savenkov, Akshat Shrivastava, Armen Aghajanyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08218)  

**Abstract**: Egocentric video is a promising scalable data source for robot learning, but training world and vision-language-action (VLA) models on it often requires fine-grained annotations of activities and hand interactions. Such annotations are increasingly generated by vision-language models (VLMs) or compound AI systems, yet their quality is hard to assess: existing benchmarks evaluate subtask segmentation, hand localization, and per-hand action captioning separately, never jointly on the same videos. We introduce EgoHome, a benchmark of 137 household egocentric clips (about 2 hours) with four synchronized annotation types: subtask segments, hand boxes, per-hand actions, and per-hand captions, totaling over 400K boxes and 12K temporal segments, 3,351 of them shorter than one second. We also propose permissible subsegment Dice (PSD), a metric that tolerates differences in annotation granularity through many-to-many segment matching. We benchmark ten configurations spanning frontier VLMs, agentic annotation harnesses, and a specialist pipeline. Across them, eight exceed the whole-clip reference-label oracle on subtasks. Among the nine configurations producing hand-action and caption annotations, two exceed the hand-action oracle and all nine exceed the hand-caption oracle. Agreement is lower within brief reference intervals. For GPT-6 Astra at 4 fps, hand-caption PSD decreases from 0.830 for reference segments lasting at least one second to 0.560 for those shorter than half a second. The EgoHome dataset is publicly released at this https URL and the evaluation code at this https URL. 

---
# Learning LiDAR-Derived Tree Geometry From RGB-D Toward Leaf Area Estimation 

**Authors**: Freddy Sikouonmeu, Manuela Zude-Sasse, Dominique Courault, Nikos Tsoulias, Marco Bignardi, André Chanzy, Marina M.-C. Höhne, Martin Atzmueller  

**Link**: [PDF](https://arxiv.org/pdf/2612.08176)  

**Abstract**: Leaf area (LA) is a key canopy trait related to plant growth and physiological activity, making its estimation important for robotics and automation in agriculture and forestry. Acquiring reference tree-level LA requires defoliation and manual measurement, constraining ground-truth to a small number of plants. LiDAR enables non-destructive extraction of geometric canopy descriptors that serve as effective LA proxies for trees, yet their acquisition demands complex 3D reconstruction pipelines and costly specialized hardware, constraining practical field deployment. Image and RGB-D sensors provide low-cost alternatives, but direct canopy descriptor extraction is challenging due to occlusion and incomplete depth. We bridge this gap through cross-modal supervision: LiDAR-derived descriptors serve as training targets, shifting LiDAR from an inference-time sensor to a training-time supervisor, while retaining the interpretable geometric link to LA. We propose MVDesc-Net, a multi-view cross-modal framework predicting LiDAR-derived descriptors from RGB-D, and introduce Irriwell, a multimodal apple-orchard dataset collected over three years under real orchard conditions. At 905 nm, MVDesc-Net predicts LiDAR-derived descriptors with Spearman rank correlations of $\rho = 0.721$, $0.923$, and $0.958$ for canopy height (H), projected canopy area (PA), and voxel canopy volume (VCV), respectively. Downstream LA estimation yields $\rho$ of 0.891, 0.624, and 0.867 for H, PA, and VCV, respectively, with absolute errors competitive with the LiDAR-derived baseline, providing within-orchard evidence of LiDAR-to-RGB-D structural transfer. 

---
# Unsupervised Deep LSTM-Autoencoder for Anomaly Detection in GOOSE-Based Digital Substation 

**Authors**: Hong Nhung Nguyen, Lilia Tightiz, Sunwoo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.08172)  

**Abstract**: Modern digital substations increasingly integrate information and communication technologies (ICT) and cyber-physical systems (CPS) to enhance monitoring and control capabilities. However, this integration also exposes substations to a growing risk of cyber attacks, making cybersecurity a critical concern. Intrusion Detection Systems (IDS) offer a promising solution for identifying abnormal behaviors and detecting potential threats. Due to the limited availability of labeled attack data, this paper proposes an unsupervised learning approach using a long short-term memory autoencoder (LSTM-Autoencoder) to detect anomalies in Generic Object-Oriented Substation Event (GOOSE) messages transmitted over process and station bus networks. The method relies on analyzing reconstruction errors to identify deviations from normal communication patterns. Both normal and attack network traffic data are captured to train and evaluate the model. Experimental results demonstrate that the proposed approach achieves an intrusion detection of high accuracy, highlighting its effectivenesgs in enhancing substation cybersecurity. 

---
# Learning Set-Valued Generation for Language Models through Structured Deliberation and Attribution 

**Authors**: Lijinghua Zhang, Wenbo Zhang, Hengrui Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.08167)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves the reasoning capabilities of large language models through outcome-based supervision and has achieved substantial success on tasks with a single verifiable answer. However, some real-world reasoning tasks call for set-valued generation, which requires a language model to produce a collection whose contents and size depend on the input. Evaluation must account for both element correctness and collective properties such as coverage, redundancy, or diversity. In such settings, standard group relative policy optimization (GRPO), which assigns a homogeneous advantage to the entire reasoning trajectory, fails to distinguish the heterogeneous contributions of individual components. To address this limitation, we introduce \textbf{S}tructured \textbf{O}ptimization via \textbf{D}eliberation and \textbf{A}ttribution (SODA), which organizes deliberation around candidate proposal and selection decisions and assigns each decision credit according to its contribution to a task-defined utility. These credits are computed by rescoring candidate pools and selected sets under local edits, yielding differentiated training signals without additional policy rollouts or a learned critic. Experiments on set-valued question answering and clinical diagnosis tasks show that SODA consistently improves final-set quality over state-of-the-art methods, with ablations supporting the complementary gains from structured deliberation and fine-grained attribution. 

---
# Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs 

**Authors**: Ningyuan Liu, Jusheng Zhang, Qinglin Zeng, Jin Jiang, Wenhao Wang, Keze Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08163)  

**Abstract**: Multimodal Large Language Models (MLLMs) still face challenges with fine-grained visual understanding. Recent on-policy distillation (OPD) frameworks have emerged as an effective paradigm to improve model alignment by leveraging a stronger or privileged teacher view. However, a common issue in distilling MLLMs is that the teacher's target distribution naturally carries strong language priors inherited from the underlying language model. This can cause the distilled model to rely excessively on textual context rather than visual evidence, potentially reinforcing hallucinations. To alleviate this issue, we propose Visual-Advantage On-Policy Distillation (VA-OPD). Specifically, alongside the standard informative view, we introduce a vision-corrupted negative view to isolate the language prior. By measuring the token-level logit gap between these two views, we adjust the teacher's target distribution to amplify tokens that heavily depend on visual content, while employing a plausibility gate to maintain grammatical well-formedness. This approach allows the student model to learn explicit visual grounding during training without introducing any inference-time overhead. Experiments demonstrate that VA-OPD consistently improves fine-grained visual understanding across multiple benchmarks and effectively mitigates language-prior bias, offering an efficient and robust distillation paradigm for MLLMs. 

---
# CS:WM: A Coactive Code World Model for Multi-Agent Environments 

**Authors**: Weiyu Ma, Zeyuan Gong, Xinyu Cui, Jian Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08155)  

**Abstract**: World models simulate how an environment evolves under action and how that evolution appears to an observer. Most
video world models are single-agent: they predict future pixels for one camera directly from ego actions,
entangling environment dynamics with visual synthesis and losing causal consistency when multiple agents act
concurrently under partial observability. We introduce the Coactive Code World Model, a factorized paradigm that
separates executable multi-agent dynamics from neural observation rendering. At each step, an executable code
engine resolves all agents' joint actions to advance a single, persistent, observer-invariant world state; a
typed interface and shared neural renderer then synthesize first-person observations for any chosen viewpoint at
rendering time. Because dynamics live in code rather than pixels, off-screen actions persist faithfully and
switching observers preserves the underlying world. We instantiate this paradigm in CS:WM on Counter-Strike 2
(CS2), a demanding ten-agent 3D testbed across seven environments, pairing a coding-agent-authored Rust engine
with a single map-aware video Transformer. On 145 views from 42 held-out windows, the final renderer generates
eight-second 720p videos from one initial frame with a median per-view pixel error of 22.4 on a 0-255 scale. Driven by Rust-engine rollouts without retraining
on a separate proxy-refined renderer, trajectories remain within 100 world units of recorded play in 34 of 40
views, where rendering error stays close to recorded-state inputs. By decoupling
coding-agent-authored dynamics, a typed state-to-observation interface, and shared neural rendering, CS:WM
demonstrates a domain-agnostic blueprint toward generalized multi-agent world models beyond CS2. 

---
# SwiftEvGS: Efficient Event-Based Pose-Free Gaussian Splatting 

**Authors**: Xin Dong, Wenhao Xu, Yiqing Huang, Shankai Chen, Zixiao Jin, Siyu Zhu, Haisheng Fu, Zhiwei Xiong, Jie Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08153)  

**Abstract**: Event cameras offer high temporal resolution and dynamic range for 3D Gaussian splatting (3DGS)-based novel view synthesis. Recently, pose-free event-based 3DGS methods have achieved high-fidelity reconstruction and accurate pose estimation. However, these methods rely on a time-consuming incremental reconstruction pipeline and suffer from redundant scene representations with high storage overhead. To address these issues, we propose SwiftEvGS, an efficient pose-free event-based 3DGS framework. To accelerate training, we introduce event-to-geometry initialization that bypasses incremental reconstruction. Specifically, we adapt VGGT to event data to directly predict dense 3D points and camera poses. Guided by edge cues from events, a coarse sampling then removes redundant points while preserving fine structures. To compact scene representations, we propose a multi-stage restoration and rollback pruning method. Specifically, to mitigate structure loss during pruning, we use edge information extracted from events to restore pruned Gaussians that support details. We further perform an adaptive rollback-based pruning method to determine the suitable number of Gaussians for different scenes. Experiments demonstrate state-of-the-art performance among the evaluated methods. Compared with the strongest baseline, our method reduces average training time and average model size by factors of 37 and 4, respectively, on the TUM-VIE. 

---
# Closing Equivariance Shortcuts: Per-Channel Normalized Regularization, Cross-Architecture Symmetry Transfer, and Modular Equivariance Buffering 

**Authors**: Anas Hajbi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08152)  

**Abstract**: Soft equivariance regularization adds a feature-map symmetry penalty to standard backbones without weight tying or inference overhead. We ask when such penalties enforce genuine equivariance, where they belong, and when they help or harm pretrained fine-tuning. First, variance-normalized spatial equivariance losses admit three normalizer exploits: spatial flattening and channel dominance under pooled normalization, a static symmetric carrier under split normalization (understating per-channel flip defect up to $23.5\times$), and stop-gradient collapse. Our per-channel live-variance loss, with participation and static-carrier diagnostics, closes all three without projectors or negatives. Second, controlled $32 \times 32$ experiments show that late-stage soft regularization beats trivially mirror-symmetric kernels (a regular-representation G-CNN still wins for CNNs from scratch) and that, in a decoupled parallel CNN-ViT hybrid, the CNN branch restores spatial structure to a positional-embedding-free ViT stream while keeping exact shift equivariance. Third, across 720 ImageNet-pretrained runs under true and misspecified $D_4$ symmetry, the loss cuts feature defect far more than augmentation (94% vs. 19% median), improves 1%-label histopathology accuracy across all seeds on MaxViT-T and CoAtNet-0, and exposes a 1%-label failure mode in monolithic backbones, persisting under true flip symmetry, that modular bridge buffering substantially mitigates. 

---
# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks 

**Authors**: Ioannis Kaskampas, Zalfa Jouni, Spyridon Raptis, Ihsen Alouani, Haralampos-G. Stratigopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.08151)  

**Abstract**: We introduce Spike-FL, a Federated Learning (FL) framework for Spiking Neural Networks (SNNs), the fundamental computational model underlying neuromorphic computing. Spike-FL enables multiple entities performing a neuromorphic task to collaboratively train a shared model without exchanging their local data. By leveraging data distributed across entities, FL effectively exploits a larger and more diverse dataset, potentially improving model generalization while preserving local data privacy. Spike-FL supports the major FL architectures, including centralized, hierarchical, asynchronous, heterogeneous, and vertical FL, as well as all feasible combinations thereof. It accommodates both Independent and Identically Distributed (IID) and non-IID data distributions, enabling the evaluation of FL under diverse data-partitioning scenarios. It integrates three widely used SNN frameworks, namely snnTorch, Lava/SLAYER, and Brian 2, and supports the three main SNN training approaches, namely surrogate-gradient backpropagation, Artificial Neural Network (ANN)-to-SNN conversion, and Spike-Timing-Dependent Plasticity (STDP). This broad range of configurations provides a comprehensive entry point for exploring SNN-based FL within a single framework. Users can configure and launch an FL experiment through a single command-line instruction, using a set of flags to specify the FL architecture and associated parameters. Spike-FL is released as open-source software and is available at this https URL. The repository also includes several SNN models trained on neuromorphic datasets, achieving competitive accuracy and providing reference baselines for evaluating the performance of FL experiments. 

---
# The Shape of Speculation: Efficient Draft Topology for Speculative Jacobi Decoding in Autoregressive Image Generation 

**Authors**: Yuhai Li, Qianqian Xu, Shilong Bao, Boyu Han, Feiran Li, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08149)  

**Abstract**: Speculative Jacobi Decoding (SJD) has recently emerged as an efficient way to accelerate autoregressive image generation by refining multiple tokens in parallel. Recent multi-candidate extensions further improve SJD by introducing alternative continuations, yet their efficiency depends critically on how auxiliary candidates are organized. We argue that existing multi-candidate SJD strategies treat additional speculation as uniformly beneficial, overlooking that the contribution of candidate expansions varies substantially along the Jacobi trajectory. To address this issue, we propose FlexJacobi, a training-free framework that rethinks draft topology construction from the perspective of speculative candidate efficiency. Instead of treating all candidate expansions equally, FlexJacobi devises Verification-aware Topology Shaping (VTS), which derives candidate priorities from current draft distributions and distributes a fixed auxiliary-node budget across the Jacobi trajectory to favor more promising continuation slots. To further improve the effectiveness of these continuations, Context-guided Hybrid Drafting (CHD) is further proposed, which exploits predictive-context consistency with previously generated visual tokens to select continuation entry tokens, while reusing cached draft distributions for the continuation tails. Comprehensive experiments show that FlexJacobi consistently improves decoding efficiency while maintaining competitive generation quality, matching or surpassing SJD-PAC with only 22% of its auxiliary nodes. 

---
# From Carrot to Soup: Tracing Ingredients Across Long Procedural Videos 

**Authors**: Qiuyu Kong, Zanxi Ruan, Marco Cristani, Yiming Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08147)  

**Abstract**: Cooking is a long procedure that progressively transforms ingredients. Knowing where an ingredient is and in what state at any moment is essential for procedural understanding and food safety, e.g., determining whether an allergen has ended up in a dish. This requires tracing its presence and state through visual evidence, even when it becomes part of a mixture or loses its recognizable appearance. We formalize ingredient tracing as Video Object Segmentation and Tracing (VOSTRA). Given a long, untrimmed video and a target ingredient (e.g., carrot), a model must segment all regions containing it in every frame and recognize their states, e.g., intact, pieces, mixture or soup. VOSTRA poses two vision challenges: sparse visibility, as the ingredient may be absent from many frames, and insufficient visual cues, as it may become unrecognizable once blended or dissolved. To study VOSTRA, we introduce EPIC-VOSTRA, the first benchmark for this task, re-annotating an existing short-clip segmentation dataset into state-annotated ingredient tracks across 158 full-length videos. We also propose MemTrace, a baseline for state-aware ingredient segmentation in long videos, with two dedicated components, each addressing a vision challenge. State-aware sampling balances target-present and target-absent frames while covering all ingredient states, while state-guided memory retains reliable regions from earlier states to localize the ingredient under appearance changes. Experiments on EPIC-VOSTRA show that existing methods struggle with VOSTRA, while MemTrace achieves better target-present and state-level segmentation. Nevertheless, its absolute performance highlights that VOSTRA remains far from solved. Project page: this https URL. 

---
# Why Looking Again Works: A Causal Audit of Training-Free Visual Tool Use 

**Authors**: Aidan Andrews  

**Link**: [PDF](https://arxiv.org/pdf/2612.08138)  

**Abstract**: Letting a vision-language model crop the image and look again often raises its accuracy, but a tool call changes more than the pixels: the model writes a query, may get text back, and takes an extra turn. Some audits of trained tool-use agents find the returned pixels largely redundant. We ask what carries the gain in a training-free pipeline, where a planner VLM asks a separate grounding model for a region and gets the crop back, and then why. Our method is frozen replay: the planner's history up to its tool call is fixed, and only what the tool returns changes. All hypotheses and primary analyses were preregistered.
On 85 held-out V* attribute questions, the crop raised a Gemma-4-31B planner from 0.53, with the full image returned again, to 0.79; a shifted crop and a black image gave no gain over answering directly. A replication on ZoomBench and TreeBench (1,181 items) with three planners and two grounders finds the same on ZoomBench: the crop's pixels beat the full image by 7-17 points for every planner, while the planner's call text and the grounder's text add nothing. In checks added after these results, replaying Qwen3.8's short pre-call reasoning adds no accuracy, and a non-Qwen grounder keeps the gain but shrinks it to 4-5 points. On TreeBench the effect is small and not established.
Study 3 splits the crop's ZoomBench gain into a pointer, clutter removal, compaction (the target filling the frame) and pixel information. In every arm, compaction is the largest share: the same pixel information, enlarged to fill the frame, recovers 7-15 points. The crop's extra detail adds nothing, and raising Gemma's visual budget fourfold does not shrink the gap. Inside Qwen2.5-VL-7B, isolating or steering the language model's attention to the target does little, while target tokens encoded without their surround add 3.6-4.8 points over shifted ones, which points to the vision encoder. 

---
# Beyond Vision-Language Pretraining: Distilling Longitudinal ECGs into Chest X-Ray Models 

**Authors**: Yu-Chao Huang, Nicholas Konz, Tianlong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.08132)  

**Abstract**: Image-report pretraining has advanced chest X-ray (CXR) models, but offers limited supervision for heart rate, rhythm, and conduction timing, which electrocardiograms (ECGs) measure directly. We propose LEAD-CXR, which adapts a CXR encoder by distilling a frozen ECG teacher using repeated recordings within 30 days before or after imaging. Marginal alignment captures shared CXR-ECG information, while conditional alignment selects ECG negatives by CXR-BERT report similarity, age, and sex. To learn from irregularly timed ECGs, both objectives use prediction heads that combine a time-invariant term with a second term whose weight decays exponentially at a learned rate as the absolute time offset from imaging increases. On state-of-the-art CXR vision transformers, LEAD-CXR improves mean performance over frozen features in all eight downstream task groups, raising AUROC by up to 5.6 points for radiographic finding classification. Using labels from only 1% of CheXchoNet training patients, it raises AUROC by 3.0 points on average for detecting echo-confirmed severe left ventricular hypertrophy or dilation. Additionally, temporal probes show better prediction of persistent ECG measurements, and heart occlusion demonstrates greater reliance on the cardiac region for ECG identification. These results altogether show that longitudinal ECG supervision improves CXR representations for clinical prediction, while requiring only a chest X-ray at inference. 

---
# LSLoRA: Leakage Suppression SVD-Based Low-Rank Adaptation for Reduced Forgetting 

**Authors**: Alessio Quercia, Luca Scharr, Qin Wang, Arya Bangun, Ira Assent, Hanno Scharr  

**Link**: [PDF](https://arxiv.org/pdf/2612.08130)  

**Abstract**: Pre-training on general data and adapting to specific tasks is central to machine learning, but fine-tuning all parameters becomes increasingly costly as models grow. This motivates low-rank adaptation methods such as LoRA, which fine-tune a low-dimensional subspace of each weight matrix. Although SVD-based initialization of these subspaces has been widely studied, existing strategies are inconsistent, and forgetting can follow a U-shaped pattern when adapting from leading to minor singular vectors due to noise spilling into frozen components. In this work, we formally characterize this forgetting behavior as spectral leakage: unintended updates to components outside the selected adaptation subspace. We propose LSLoRA, a plug-and-play method for SVD-based LoRA that suppresses spectral leakage by constraining updates to a subspace constructed from orthonormal bases of the weight matrix. LSLoRA includes two suppression strategies: Zero Suppression (ZS) and Expected Forgetting Suppression (EFS). In a comprehensive empirical evaluation on a variety of Computer Vision tasks, LSLoRA maintains competitive target-task performance while substantially reducing forgetting on the original task, often by more than 60%, with only minor computational and memory overhead. Compared to competitors, it achieves superior performance-forgetting trade-offs. 

---
# Reading the Flow: Likelihood-Guided Action Sampling for Vision-Language-Action Models 

**Authors**: Lingfeng Li, Zhongjian Qiao, Yang Zhang, Linghua Zhang, Yaoyu Chang, Shenglang Zhang, Yuexin Shen, Chenjia Bai, Shuang Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.08129)  

**Abstract**: State-of-the-art vision-language-action (VLA) models increasingly adopt a mixture-of-transformers (MoT) architecture, combining a large vision-language backbone with a lightweight flow-based action expert. By reusing cached observation features, the action expert can efficiently generate multiple candidate action chunks, enabling test-time scaling through candidate selection. However, accurately ranking these candidates with minimal additional overhead remains a key challenge for practical deployment. We introduce a likelihood-guided action sampling framework that derives two scoring criteria directly from the velocity field of a frozen action expert. Likelihood scoring ranks candidate actions according to their policy likelihood, while likelihood-ratio scoring compares the same candidates with direct visual attention enabled and blocked. The blocked condition induces an implicit negative distribution without requiring negative action generation. Across the evaluated benchmarks and VLA policies, our framework achieves the highest task success rates among the compared methods at matched candidate budgets, without auxiliary verifier training or external perception models. Beyond test-time scaling, we further leverage likelihood-guided sampling to improve initial data collection for online reinforcement learning. On the evaluated task, experiments show that this strategy accelerates subsequent online RL training. 

---
# GeoSem4D: Enhancing Spatiotemporal Collaborative Multi-Agent Perception via Geometry-Semantic Evidence 

**Authors**: Jirong Zha, Pengyang Su, Jiarui Zhang, Chun Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08119)  

**Abstract**: Collaborative multi-agent perception integrates complementary observations for 3D detection and tracking, yet incomplete spatial grounding and unreliable historical motion predictions limit object recovery and temporal consistency. We propose GeoSem4D, an evidence-guided framework that leverages geometry-semantic priors to determine where to recover missed objects and when to trust historical motion. Specifically, Geometry-Semantic Grounding (GSG) aligns calibrated geometric priors and semantic features in a shared BEV space, enabling targeted missed-object recovery with utility-aware supervision. Evidence-Gated Temporal Refinement (EGTR) leverages geometry-semantic evidence to assess the reliability of historical motion estimates and guide bounded state corrections. Experiments demonstrate that GeoSem4D consistently improves collaborative detection and tracking across multi-drone, multi-vehicle, and aerial--ground scenarios. 

---
# Interpreting and Steering Visual Tokens through the Verbal Workspace of Vision-Language Models 

**Authors**: Noah Stäuble, Tommaso Felice Banfi, Stefano Marin  

**Link**: [PDF](https://arxiv.org/pdf/2612.08118)  

**Abstract**: Interpretability tools read and steer language models in their own vocabulary, but the visual tokens of vision-language models (VLMs) have remained opaque to them. We show that a Jacobian lens (J-lens) fitted on text alone decodes the visual tokens of four VLMs. From the early-middle layers on, a patch reads out much like a word, more often than with the logit lens or multimodal neurons. Its J-space, the model's verbal workspace, holds local concepts, present in the patch, or global concepts that describe the whole image, and its readout across layers traces the model's visual reasoning from objects to their appearance and counts. Deleting this J-space takes away much of what the model recognizes in the image and spares object localization. Writing into it makes the model see what is not in the picture, reliably across all visual tokens and locally where the model attends, and swapped concepts carry through later reasoning steps. Every direction comes in closed form from a text-fitted lens, so this steering tool for vision needs no image data or training. 

---
# SplatSound: Synchronized Audio-Visual Scenes with 3D Gaussian Splatting 

**Authors**: Ellie L. Zhang, Callie C. Liao, Duoduo Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.08116)  

**Abstract**: 3D Gaussian Splatting (3DGS) reconstructs photorealistic scenes from ordinary video but does not provide spatial audio. Rendering moving sound sources in reconstructed environments requires synchronized audio-visual motion, Doppler shifts, spatial cues, and geometry-dependent sound propagation. Existing methods have relied on methods such as learned acoustic representations, mesh-based approaches, and spatial audio generation in Gaussian scenes, but have not directly used reconstructed Gaussian splats as acoustic geometry for path-based sound propagation to a freely-positioned listener. We present SplatSound, an automated video-to-audio-visual pipeline that transforms a single video captured by a phone, drone, or camera into synchronized first-person and observer-view videos with binaural audio of moving sound sources. The system derives acoustic geometry directly from Gaussian splats without requiring scene-specific audio recordings or manual acoustic modeling. A pilot evaluation on a synthetic scene and a phone-captured park scene assesses analytical accuracy, acoustic occlusion, audio-visual consistency, and computational performance. Rendered Doppler shifts closely match analytical predictions, with a median error of at most 0.1 cents. A visually opaque canopy produces 0.5-1.4 dB of attenuation, compared with approximately 20 dB behind a solid wall. Visual and acoustic occlusion agree in 92 of 98 frames, and new source trajectories render in seconds on a laptop CPU. These results demonstrate the feasibility of directly reusing video-reconstructed Gaussian splats as acoustic geometry for the automated generation of immersive audio-visual content. 

---
# WavNAF: Learning Wave Propagation Priors for Neural Acoustic Fields 

**Authors**: Taeho Kim, Hyunjun Kim, Minkyu Lee, SuBeen Lee, Inkyu An, Jae-Pil Heo  

**Link**: [PDF](https://arxiv.org/pdf/2612.08113)  

**Abstract**: Room acoustics modeling requires capturing intricate wave phenomena beyond direct sound propagation, including reflections, refractions, and diffractions. Recent neural acoustic synthesis methods have progressively incorporated richer scene representations and physics-informed priors, yet typically learn acoustic behavior without considering wave propagation dynamics, which inherently capture diffraction and interference phenomena. We propose WavNAF, a framework that bridges wave dynamics and neural acoustic modeling by leveraging Finite-Difference Time-Domain (FDTD) simulations, which solve the wave equation on discrete spatiotemporal grids to capture these phenomena. However, full-scale FDTD is computationally prohibitive under CFL stability constraints. Inspired by traditional acoustic scale models, WavNAF constructs a geometry-preserving, scaled digital replica from NeRF-derived scene geometry and acoustically probes it with temporally compressed FDTD simulation. The resulting pressure maps are encoded not as direct full-scale Room Impulse Response (RIR) estimates, but as compressed-domain wave signatures that provide the neural acoustic field with a structured inductive bias beyond static geometry. To bridge the mismatch between these scaled simulation features and full-scale acoustic responses, we introduce a Neural Acoustic Scaling Module that adaptively recalibrates pressure-map features for full-scale RIR prediction. Experiments show that WavNAF yields consistent gains over prior neural baselines across standard acoustic metrics. 

---
# AVHB-Net: Hierarchical Cross-Modal Discrimination of Adjacent Feeding Intensity Levels for Precision Aquaculture 

**Authors**: Van-Manh Tran, Phi-Hung Hoang, Nam-Thuan Trinh, Thi-Thu-Hong Phan  

**Link**: [PDF](https://arxiv.org/pdf/2612.08110)  

**Abstract**: Automated fish feeding intensity assessment (FFIA) is essential for optimizing feed utilization and preventing water quality degradation in precision aquaculture. However, existing audio-visual methods remain challenged by adjacent-class misclassification, the computational cost of 3D video backbones, and information loss in downsampled Mel-spectrograms. To address these challenges, we propose the Audio-Visual Hierarchical Boundary Network (AVHB-Net), an audio-visual framework designed to improve adjacent-class discrimination while accounting for edge deployment constraints. The acoustic branch extracts short-time Fourier transform features from audio signals processed using TKEO-guided adaptive pre-emphasis at a sampling rate of 256 kHz, followed by a three-layer multilayer perceptron. The visual branch employs a ConvNeXt backbone to process two endpoint RGB frames augmented with gradient-based motion components and vorticity descriptors, avoiding 3D convolutions and external optical flow estimation. The two modalities are integrated through a hierarchical classification head comprising a binary feeding gate, pairwise intensity classifiers, and adaptive visual tie-breakers at the Weak-Medium and Medium-Strong boundaries. Evaluated on the AV-FFIA dataset (27,067 clips), AVHB-Net achieves 97.46% accuracy on the holdout test set, reducing classification errors by 52.0% and 69.1% compared with the visual-only and acoustic-only baselines, respectively. Under five-fold cross-validation, it achieves 96.79 +/- 0.42% accuracy, with 5.386 M parameters and 1.701 GFLOPs. Deployment on an NVIDIA Jetson Orin Nano yields 96.14 +/- 0.26% accuracy and an end-to-end latency of 15.5 ms per 2-s window, including 3.47 ms for inference. These results demonstrate the potential of AVHB-Net to improve feeding intensity discrimination while enabling low-latency, on-device monitoring for precision aquaculture. 

---
# Spiking World Models with Persistent Dendritic Neurons 

**Authors**: Mingquan Liu, Shuai Wang, Simo Wu, Wenjie Wei, Peng Zhou, Malu Zhang, Yang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.08109)  

**Abstract**: Spiking neural network (SNN) world models approach the control performance of artificial neural network (ANN) world models, but they struggle to recall cues from the distant past. Our analysis traces this to two core problems of existing spiking neurons. In the evolution of the state over time, distant inputs leave traces that are too weak, and the times at which inputs occurred are hard to tell apart. In the spike readout, resetting the state at firing overwrites the stored memory. Inspired by the internal neural dynamics of biological dendrites, we propose PD-SWM, an SNN world model based on Persistent Dendritic Neurons (PDNs). Persistent Dendritic Memory (PDM) stores information in damped oscillating channels with diverse retention times and frequencies, and their phases mark when inputs occurred. A Normalized Write Gain (NWG) keeps distant traces strong enough to drive the readout. Stateless Somatic Readout (SSR) integrates the dendritic memory with the current input at every step and fires spikes without resetting the dendrites. On BSuite, Memory Maze and other partially observable benchmarks, PD-SWM surpasses other SNN world models in long-term memory and ANN world models in decisions that depend on long histories, while keeping its control performance. These results show that suitable internal dynamics of spiking neurons give SNN world models long-term memory. Project page: this https URL 

---
# Do We Need Autoregression for Token-Based Speech Enhancement? 

**Authors**: Jingyi Li, Luca Della Libera, Cem Subakan, Mirco Ravanelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.08104)  

**Abstract**: Autoregressive (AR) token generation has been increasingly adopted in neural audio codec-based speech enhancement, yet its necessity to achieve high-quality speech enhancement remains unclear. In this paper, we investigate a fundamental question: Is autoregressive prediction necessary for high-quality token-based speech enhancement? To answer it, we explore a simple alternative: direct non-autoregressive (NAR) prediction of clean speech tokens from noisy speech representations. Specifically, we leverage pretrained WavLM features to predict clean discrete acoustic tokens in parallel, then convert them into enhanced waveforms using a pretrained neural codec decoder. To evaluate different prediction architectures, we investigate shallow and deep single-state Transformer predictors, as well as a dual-state predictor. Experiments on the DNS Challenge 2020 benchmark show that all three architectures achieve DNSMOS scores comparable to strong AR baselines such as Llase and UniSE, while requiring substantially fewer predictor parameters, lower MACs, and fewer computational operations. These results provide empirical evidence that autoregressive generation is not a prerequisite for competitive token-based speech enhancement, highlighting direct parallel token prediction as a simple and efficient alternative. Audio demosand source code are available online. 

---
# Mol-1: Open Frontier Biomolecular Intelligence 

**Authors**: Molence Research Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.08103)  

**Abstract**: We introduce Mol-1, a biomolecular foundation model for predicting molecular complexes and incorporating biological knowledge into those predictions. Mol-1 achieves frontier performance on structure prediction tasks spanning key modalities in drug discovery, including antibodies, small molecules, peptides, and molecular glues.
We put these predictive capabilities of Mol-1 to work in large molecular assembly and antibody design. Coupled with a task-specific workflow operated by a long-running agent, Mol-1 predicts assemblies of up to 60,000 tokens on a single NVIDIA H20 GPU, outperforming Anthropic's reported results on nine of ten evaluated assemblies. Using an earlier checkpoint of Mol-1, we developed a de novo VHH design workflow that yielded binding hits across 17 targets, including GPCRs, costimulatory receptors, and cytokines. Beyond binding, selected designs showed receptor-modulating activity and favorable biophysical properties. BCMA designs achieved SPR affinities as low as 43 pM, while experimental feedback increased the functional hit rate of 4-1BB designs from 7\% to 85\% in a second round. These studies show how molecular predictions can support both complex structural modeling and experimentally tested design.
We release base Mol-1 on GitHub (GitHub - molence/Mol-1: Open Frontier Biomolecular Intelligence) and host it on our web server (this https URL), enabling researchers to evaluate the models independently, build on their capabilities, and pursue new biological questions. 

---
# Automating Low-Code RAG Agent Service Operations through Diagnosis and Improvement Guidance 

**Authors**: Heeyong Eun, Seungyeon Chung, Hyejee Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.08102)  

**Abstract**: Enterprise low-code AI agent platforms enable business users to configure retrieval-augmented generation (RAG) agents, creating a need for operational services that identify improvement targets and provide actionable guidance.
This paper presents an automated service that identifies RAG-agent improvement targets and generates evidence-based improvement guidance. The proposed approach combines standardized execution traces with RAG-specific diagnosis to track evidence across retrieval candidates, document selection, context construction, and model input.
We evaluated 200 controlled RAG executions derived from 100 HotpotQA questions, generating 800 diagnostic reports under four experimental conditions. Mean report-quality scores were 24.49 for the baseline, 23.84 for log-format standardization alone, 36.73 for RAG-specific diagnosis, and 56.53 for the proposed approach. RAG-specific diagnosis improved the score by 12.24 points over the baseline, while the proposed approach achieved a further 19.80-point improvement, yielding an overall gain of 32.04 points.
Future research will extend evaluation to normal executions and diverse RAG architectures, identify essential and optional logging steps, and automate concrete configuration and source-code improvement guidance for service operations. 

---
# KOFIM: Kronecker-Outer Equivalence for Fisher Information Matrix Optimization and Redundancy Elimination 

**Authors**: Maryam Arshad, Muhammad Khuram Shahzad  

**Link**: [PDF](https://arxiv.org/pdf/2612.08076)  

**Abstract**: Second-order optimizers such as K-FAC, EKFAC, and AdaFisher use Fisher Information Matrix (FIM) curvature but incur overhead from repeated Kronecker-based operations. We present Kronecker-Outer Equivalence, an implementation-level reformulation based on the standard vec-Kronecker identity. For diagonal Kronecker-factored FIM blocks under row-major vectorization, an outer product replaces the unsqueeze-Kronecker-transpose-flatten pipeline while preserving the exact mathematical result. The substitution requires a one-line local change without altering optimizer hyperparameters or training schedules. We evaluate it using CPU/GPU microbenchmarks, 27 paired AdaFisher configurations, three paired diagonal K-FAC training runs, and an exploratory Tiny Vision Transformer experiment. Mean operation-level speedups reach 5.50x on CPU and 1.70x on GPU. K-FAC FIM-block construction improves by 1.343x-1.558x (mean 1.41x), reaching 2.54x in the Tiny ViT experiment. Paired comparisons detect no statistically significant accuracy differences, although CIFAR-100/ResNet-50 shows a descriptive mean shift of -0.64 percentage points; with three seeds, equivalence remains inconclusive for that setting. These results show that algebraically equivalent implementations can reduce second-order optimizer overhead without changing the optimizer formulation. 

---
# AsimovBM: Toward Automatic Evaluation of Human-Perceived Traits in Physical AI Robots 

**Authors**: Andrea Tosi, Nicolò Dellepiane, Luis Sebastian Caballero Fritas, Tommaso Felice Banfi  

**Link**: [PDF](https://arxiv.org/pdf/2612.08036)  

**Abstract**: How do we evaluate robots? As robots increasingly operate alongside people, evaluating their performance requires looking beyond task completion and traditional engineering metrics. With AsimovBM, we aim to lay the foundations for a standardized benchmark for mobile robots operating in human-centered environments, showing not only which robots perform better, but also in which areas and why. AsimovBM extracts sixteen interpretable behavioral features from robot simulations and combines them into four human-perception dimensions: Perceived Dexterity, Perceived Safety, Perceived Social Awareness, and Impression. Using explicit thresholds and literature-informed weights, the framework aims to make evaluations traceable to specific robot behaviors rather than to an opaque scoring system. We present a preliminary evaluation involving two contrasting Unitree G1 policies across three simulated social-navigation scenarios, alongside a human study with 120 participants. Participants distinguished the policies significantly on perceived dexterity and overall impression, but not on safety or social awareness. Notably, AsimovBM identified the same preferred policy on both significant dimensions, despite its metric weights being defined independently of the human ratings. Calibration showed numerical agreement between automated scores and human judgments on held-out participants, although two policies are insufficient to establish predictive generalization. These findings are a first step toward evaluating not only what robots accomplish, but how they behave around people they serve. 

---
# ERIBench: A Comprehensive Benchmark for Embodied Reference Interaction in Human-Robot Scenarios 

**Authors**: Huayu Gu, Menghan Xia, Shaoli Huang, Wenjie Xuan, Juhua Liu, Bo Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.08034)  

**Abstract**: With the remarkable advancements in Multimodal Large Language Models (MLLMs) in perception and generation, utilizing them as the central "brain" for embodied agents has emerged as a promising paradigm toward General Artificial Intelligence. While existing evaluation frameworks demonstrate the robust performance of MLLMs across non-interactive embodied tasks, they overlook the critical scenario of Embodied Reference Interaction (ERI). In real-world interactions, users naturally and efficiently combine linguistic and non-linguistic cues (\textit{e.g.}, pointing gestures) to specify target objects and assign tasks. To bridge this gap, we introduce ERIBench, a comprehensive benchmark designed to systematically evaluate the performance of MLLMs in ERI. ERIBench defines five essential dimensions, \textit{i.e.}, Visual Perception, Visual Reasoning, Intent Inference, Safety and Task Planning, covering 10 distinct tasks and 6,535 high-quality question-answer pairs. Extensive experiments conducted on 14 state-of-the-art (SOTA) MLLMs reveal several critical bottlenecks: insufficient capabilities in complex multimodal reference grounding, inadequate understanding of spatial relationships, and significantly struggle with distance-aware boundary safety judgment. While targeted fine-tuning yields certain improvements, it has not yet reached the satisfactory level required for reliable and safe deployment. In conclusion, ERIBench not only serves as a rigorous diagnostic tool for evaluating MLLMs in complex ERI environments, but also provides valuable directions and insights for the development of future safe and precise embodied AI systems. Our code and data are publicly available at this https URL 

---
# flavorSU(3): AI agent for flavor SU(3) analysis of heavy hadron weak decays 

**Authors**: Mu-Hua Zhang, Wei Wang, Ji Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00923)  

**Abstract**: Flavor SU(3) symmetry relates different heavy hadron weak decays through a finite set of irreducible amplitudes, providing a useful description of nonperturbative strong-interaction contributions. Implementing this analysis becomes increasingly laborious for multibody final states, where many tensor contractions, redundant structures, and normalization conventions must be checked. We present \flavorSU, a dedicated agent that translates a natural-language request of heavy hadron decay into a reviewed physical plan, deterministic tensor calculations, and a structured report. We validate the workflow by reproducing established meson and doubly heavy baryon results. Utilizing this agent, we then study the charmless three-body decays $T_{b\overline3}\to B_8 P_8 P_8$, where the final states contain a light baryon octet and two pseudoscalar octet mesons. We obtain five, six, and nine independent structures associated with $H_3$, $H_{\overline6}$, and $H_{15}$, respectively, and give the amplitudes for all 144 channels as well as 7 relations of decay widths. The resulting decay width relations connect experimentally studied modes to specific partner channels and provide useful targets for future measurements. We also examine the capability of this agent to compute nonleptonic four-body decays. Results show that this agent reduces repetitive implementation and checking work while leaving the choice of physical questions and the interpretation of results to physicists. 

---
# A Unified XAI-NSAI Analytical Framework for Trustworthy IoT Anomaly Detection 

**Authors**: Hugues Leger, Giovani R. Abuaitah  

**Link**: [PDF](https://arxiv.org/pdf/2610.41424)  

**Abstract**: The widespread deployment of Internet of Things (IoT) devices in critical environments makes anomaly detection essential for identifying abnormal behaviors and supporting timely investigation and response. However, accurate detection alone is insufficient. Practical IoT deployments must also provide explanations, incorporate domain knowledge and reasoning, operate under IoT constraints, and support human decision making. Although recently proposed approaches increasingly incorporate Explainable Artificial Intelligence (XAI) or Neuro-Symbolic Artificial Intelligence (NSAI), XAI and NSAI methods are often considered independently. We argue that they should be considered together to better understand their complementary roles in supporting trustworthy IoT anomaly detection. To address this gap, we propose a unified analytical framework organized around five complementary dimensions. The framework provides a structured basis for characterizing existing approaches, identifying capability gaps and design trade-offs, and guiding the design of new anomaly detection systems for different IoT applications. We demonstrate the framework's analytical utility by applying it to three representative studies and illustrate its design utility through its application to a Medical IoT anomaly detection system. 

---
