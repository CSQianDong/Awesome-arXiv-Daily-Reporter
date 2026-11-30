# MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses 

**Authors**: Sohee Yang, Selcuk Gun, Nora Kassner, Rafael Mosquera-Gómez, Minsuk Chang, Yennie Jun, Yuan Shangguan, Julie Liu, Idan Heimlich Shtacher, Michele Bevilacqua, Yang Song, Abhijit Rao, Sun Jae Lee, Eric Zhu, Chenmei Li, Palak Jain, Abhirut Gupta, Jifan Zhu, Shashi Narayan, Stephan Lee, Prateek Kolhar, Anirudha Rayasam, Xiaowei Li, Kurt Bollacker, Peter Mattson, Mor Geva, Max Bartolo, Sebastian Riedel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37957)  

**Abstract**: As agents improve, users delegate increasingly complex tasks involving sequences of tool calls across multiple services. These requests are often incomplete or constrained, requiring agents to ask for clarification or follow instructions that change how they ordinarily use tools and communicate. Moreover, users often make requests through end-user harnesses, such as Hermes and OpenClaw, which change how models act. Therefore, a tool-use benchmark for such tasks must use realistic service interfaces, support multi-turn user interaction, assess instruction-based behavioral steering, and compare models across harnesses. Trustworthy evaluation also requires distinguishing agent failures from errors introduced by the infrastructure, harness integrations, user simulators, or verifiers. We present MultiVerse, a benchmark for cross-service delegation that simulates 35 real-world services with 809 tools in a self-contained sandbox. Its tasks include behavioral instructions and multi-turn settings that test whether agents seek missing information from a reticent user simulator. We compare nine proprietary and three open-weight models on the same tasks under one bare harness (a simple loop) and four end-user harnesses. The strongest model-harness pair achieves a mean success rate of 70.0%, compared with 52.4% with an open-weight model. Instruction-following weaknesses differ across constraints and models. Agents struggle to obtain user-held information: in the multi-turn setting, 29.5% of attempts end without the agent consulting the user for information needed to solve the task. No harness is consistently best. On average, end-user harnesses perform nearly identically to the bare harness, despite large gains and losses for particular model-harness-setting combinations. MultiVerse enables the community to reliably test agent improvements in the various aspects that matter in real-world tool use. 

---
# Grounded in Imagination: Belief-Guided Embodied Task Planning in Uncertain, Dynamic Environments 

**Authors**: Anqi Li, Yijia Weng, Yang You, Yining Hong, Leonidas Guibas  

**Link**: [PDF](https://arxiv.org/pdf/2611.37955)  

**Abstract**: A robot in a household faces heterogeneous uncertainty: unknown object locations, unstated arrangement preferences, and a housemate who might move things by unclear habits. Such settings require planning that is grounded in imagination: driven not only by the observed state, but also by beliefs about task-relevant unknowns. This leads to two challenges: identifying and representing the task-relevant unknowns among the unbounded possibilities of an open world and revising them from new observations. To address these challenges, we propose BeliefAct, an LLM-based planning framework that identifies and represents task-relevant beliefs as free-form questions with probability-weighted answers, a representation that generalizes beyond a fixed set. To facilitate belief updates, it pairs each hypothesis with a test action that would settle it and the outcome expected if it holds, and updates hypothesis weights by comparing these predictions against subsequent observations. To systematically test planning under heterogeneous uncertainty, we introduce DUET-Bench, a benchmark built on BEHAVIOR-1K with eight household task families, where the initial configuration, the goal interpretation, or an external process is uncertain. On DUET-Bench, BeliefAct achieves the highest overall success rate of 86.7%, the fewest rounds at 61.4 versus 65.3-71.7 for baselines, and the lowest interaction cost of 169.7 m. Under a tighter 60-round budget, it completes 75.0% of episodes versus 65.0-67.5% for all four baselines. Qualitative analysis finds that on dynamic tasks, round savings emerge after the robot first observes an external change, highlighting the role of evidence-driven belief revision. It also transfers to two-agent Communicative Watch-and-Help, maintaining 100% completion with the fewest steps and shortest travel distance. 

---
# Native Position Reindexing for Sparse Attention 

**Authors**: Lei Zhu, Zexuan Qiu, Zhiwei Li, Zhongwei Wan, Tong Che, Huayang Li, Tian Liang, Hao Gu, Zhijiang Guo, Irwin King, Leo Liang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37952)  

**Abstract**: Sparse attention typically inherits positional encodings designed for dense attention, despite changing each query's context. Although sparse attention bounds the number of attended keys, these encodings retain large original-sequence distances poorly covered or unseen during training. We argue that positional distances should instead be co-designed with sparse attention, letting long-range interactions share positional representations with short-range ones. To realize this co-design, we make position reindexing native to sparse-attention training: each query's selected tokens receive consecutive positions in their original order during both training and inference, limiting relative distances to the attention budget rather than the full sequence length. Unlike inference-time reindexing in StreamingLLM, native training lets the model adapt to these query-dependent positions rather than merely tolerate them. Applying this rule to rotary position encoding (RoPE) yields ReIndexing RoPE (RiRoPE). A challenge is that query-dependent rotations hinder reuse of rotated keys, erasing the efficiency gains of sparse attention; we address it with structure-aware rotation reuse and fused kernels that preserve tensor-core matrix multiplication without materializing per-pair rotated keys. With matched OLMo-3-7B continued pretraining, RiRoPE outperforms a sparse-attention baseline using RoPE with YaRN at 64K by 6.14 RULER points ($74.10 \to 80.24$) and 4.40 HELMET points ($42.97 \to 47.37$). At 512K---eight times the training length---it retains about 90\% of its 64K RULER score without further training or positional retuning. Native training also outperforms inference-only switching by 21.24 RULER points at 256K. Our work motivates co-designing positional encodings with sparse attention, reframing sparsity not merely as a computational constraint but as an opportunity for better long-context modeling. 

---
# A Proactive Longitudinal Clinical Agent for ICU Monitoring 

**Authors**: Qian Yang, Pengcheng Qiu, Qiaoyu Zheng, Kai Wang, Shanhua Tang, Yue Qiu, Weidi Xie, Ya Zhang, Chaoyi Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37906)  

**Abstract**: Intensive care unit (ICU) monitoring requires continuous integration of evolving patient records, yet conventional alarm systems lack comprehensive contextual explanations and patient-specific adaptability, generating redundant alerts and still burdening clinicians with repeated review. We developed ICUGuardian, a longitudinal clinical agentic assistant powered by large-language models. It is a multi-agent system with chronological clinical memory that coordinates ICU-specific tools and draws on clinical guidelines to support proactive monitoring and free-text interaction with clinicians. In time-gated replay evaluation with 317.5 patient-days (7,742 hourly decision points) from MIMIC-IV, eICU-CRD and NWICU, ICUGuardian achieved the highest F1 for intervention anticipation and deterioration detection among rule-based, machine-learning and five single-agent LLM baselines. Compared with the GPT-5.5 single-agent baseline with basic memory support, Qwen3.5-based ICUGuardian increased intervention recall from 54.1% to 78.7% with 43.9% fewer alerts and reduced question-answering hard failures from 16.9% to 7.6%, alongside consistent improvements over the same-backbone Qwen3.5 baseline. In source-blinded manual review, ICU physicians judged 82.6% of alert times appropriate, typically hours before treatment, and in interactive use rated 93.7% of answers usable and 97.6% free of safety concerns. These results support language-model agents with persistent memory as clinician-supervised assistants for ICU monitoring. 

---
# ADEPT: Expert-Guided Policy Learning for Visual Game Agents via Action-Focused Step-Level Supervision 

**Authors**: Zhuotong Zhou, Qian Zeng, Zijun Liu, Wentao Liu, Biao Yuan, Siyu Song, Jingying Zhou, Youjia Li, Xiaokun Wang, Min Ji, Ji Wan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37849)  

**Abstract**: Training visual game agents that map multimodal observations directly to native keyboard-and-mouse actions is challenging: offline imitation suffers from costly data collection, diluted action supervision, and poor generalization to unseen states, whereas online reinforcement learning struggles with sparse terminal rewards over long horizons. We propose Apprentice, a three-stage framework that trains a unified visual game agent across diverse games, leveraging lightweight programmatic experts that read internal game states during training as both offline demonstrators and online step-level judges. First, programmatic experts synthesize verified gameplay trajectories at high success rates, which are annotated offline with step-level rationales and goals. Second, Action-Focused Supervised Fine-Tuning cold-starts the agent while counteracting supervision dilution from verbose rationales and repetitive waiting steps without extra inference latency. Third, Expert-Guided On-Policy Learning updates the agent over truncated rollouts via criticality-adaptive on-policy imitation and expert-rewarded policy optimization, providing dense step-level supervision to generalize to unseen states. Across 45 tasks from nine games, our trained agent outperforms the strongest VLM baseline by 39.7% in success rate, 38.6% in progress rate, and 40.0% in task coverage. 

---
# Explanation-Guided Distillation for Human-Aligned LLM-Judges 

**Authors**: Pouya M. Ghari, Heinrich Peters, Jialu Wang, Navid Hashemi, Alireza Hashemi, Asad A. Butt, Joseph Hoover, Morteza Dehghani, James R. Rae  

**Link**: [PDF](https://arxiv.org/pdf/2611.37828)  

**Abstract**: Large language models (LLMs) are increasingly used as automated evaluators designed to emulate human judgment, yet reliably matching human ratings remains a challenge. Prompted LLM judges often lack task-specific supervision, while specialized reward models are prone to overfitting. We propose Exp-Eval, a framework that combines the strengths of both approaches by distilling structured, criterion-level explanations from a strong LLM judge into lightweight models trained on task-specific supervised data. The system decomposes evaluation into two components: a rating module that predicts human scores and an explainer module that generates structured evidence to support those predictions. To promote the usefulness of the explanations and encourage exploration of the explanation space, Exp-Eval introduces an RLHF-based training procedure for the explainer module. The explainer is first fine-tuned on teacher-generated explanations and then refined via RLHF, using a reward signal provided by the rating module, which is constructed based on observed ratings in the supervised data. To improve robustness under distribution shift, we introduce an online active ensembling strategy that dynamically combines the rating module's scores with the teacher's ratings under a label query-budget, with provable sublinear regret guarantees. Experiments across diverse domains show that Exp-Eval improves correlation with human judgments over strong LLM-as-a-judge baselines while maintaining efficiency. These results demonstrate that Exp-Eval offers a flexible, efficient, and human-aligned solution for scalable system evaluation. 

---
# CoT-Factory: Synthesizing the Missing Reasoning in Agent Trajectories 

**Authors**: Tianrui Zhu, Yong Liu, Ximan Liu, Sule Bai, Shi-Yu Tian, Yuji Wang, Jingqi Tian, Yipeng Sun, Gu Simiu, Yansong Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37703)  

**Abstract**: Progress in long-horizon agents depends on scalable, high-quality interaction trajectories. However, trajectories generated by proprietary models typically lack accessible internal reasoning, while human interaction traces lack explicit chain-of-thought (CoT), limiting the reuse of existing data for agent training and iterative improvement. To unlock this underutilized supervision, we introduce CoT-Factory, a framework for training specialized CoT synthesis models that reconstruct reasoning from recorded histories and target actions without rebuilding or replaying interaction environments. Specifically, we adapt Tree-SFT to reduce redundant history computation and enable scalable training of synthesis models. Turning to the sampling stage, we introduce a new structured quality control scheme to improve reasoning quality, alongside action-conditioned guidance to improve action compatibility. On Terminal-Bench 2.1, our method improves Qwen3.5-4B to an average success rate of 26.96%, approaching the ideal upper bound of 28.46% achieved with original CoT. Across multiple agent benchmarks, our method consistently outperforms the compared CoT synthesis methods. These results demonstrate that CoT-Factory converts existing action trajectories into effective reasoning supervision, advancing inverse CoT synthesis for long-horizon agent training. 

---
# ProCAP: Decomposing Credit Assignment for Long-Horizon Agentic Reinforcement Learning 

**Authors**: Weihong Zhong, Xuan Luo, Mao Zheng, Mingyang Song, Xiaocheng Feng, Bing Qin  

**Link**: [PDF](https://arxiv.org/pdf/2611.37624)  

**Abstract**: Long-horizon language-model agents must coordinate dozens of local decisions toward a single delayed outcome. While the recent de facto method, Group Relative Policy Optimization (GRPO), avoids a learned critic, it broadcasts one episode-level advantage uniformly across every turn, obscuring which actions helped or harmed the trajectory. Existing turn-level process rewards offer finer supervision, yet reducing each turn to a single score or label blurs a fundamental distinction: an action can advance a subgoal while simultaneously violating core task requirements. To resolve this tension, we introduce ProCAP, a process reward framework that decomposes turn-level credit assignment into multidimensional behavioral assessment and principled, rule-based attribution. Drawing on multidimensional models of human work performance, ProCAP evaluates Compliance with task constraints, Adaptation to available information, and Progress beyond the current state as separate, non-exclusive dimensions. To operationalize these dimensions, ProCAP pairs a frozen LLM judge that assigns categorical turn-level labels from the task and preceding interaction with programmatic checks for execution errors and repeated failures. An explicit attribution layer aggregates these signals into bounded turn credits, directly capping credit whenever Compliance or execution fails, and combines them with GRPO's outcome advantages. Across AppWorld, ClawGym, and PinchBench at 4B and 9B scales, ProCAP yields consistent gains, outperforming GRPO by 4.1 and 9.9 points and the strongest process-reward baseline by 5.9 and 5.4 points in overall average score, respectively. 

---
# Recombination without composition leads to systematic limits of meta-learned neural networks for compositionality 

**Authors**: Hannah Willkomm, Tim Woydt, Antonia Wüst, Moritz Willig, Kristian Kersting, Constantin A. Rothkopf  

**Link**: [PDF](https://arxiv.org/pdf/2611.37618)  

**Abstract**: Fodor and Pylyshyn argued that connectionist networks, lacking symbolic machinery, cannot support the structure-sensitive operations that systematic thought requires. Meta-learning for compositionality (MLC) has been offered as evidence that statistical learning alone suffices, a premise that has since been extended to human cognition and visual reasoning. We introduce a hierarchy of evidence for compositional competence, from benchmark accuracy through behavioural tests to grammar- level analysis, and evaluate MLC-trained Transformer and LSTM models. High benchmark accuracy mostly requires assigning new symbols to structures attested in meta-training. Systematic tests reveal within-range failures: accuracy declines with sequence and argument length, and the Transformer answers both parts of a two-rule chain correctly yet fails at their composition, while novel pairings of attested rule components succeed where single property changes fail at matched demonstration frequency. Success thus reflects recombination, not rule abstraction. MLC as trained provides no guarantee of systematicity, leaving Fodor and Pylyshyn's challenge open. 

---
# Structured Token Statistics Transformer: Linear-Time Attention via Tighter Coding-Rate Bounds 

**Authors**: Menghui Zhou, Po Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37614)  

**Abstract**: Token Statistics Transformer (ToST) obtains linear-time attention by summarizing projected tokens through coordinatewise second moments. This efficient statistic omits cross-coordinate moments: for fixed projections and memberships, different joint second-order structures can produce the same diagonal filter. Its coding-rate upper bound is tight only when the projected group moments are diagonal, a condition that a shared learned basis need not satisfy for each input. We introduce Structured Token Statistics Transformer (SToST), which retains joint moments within small feature-coordinate groups. Applying the Hadamard--Fischer inequality yields a coding-rate upper bound that is no looser than ToST's diagonal surrogate under matched projections and memberships, and strictly tighter when a retained within-group off-diagonal moment is nonzero. A gradient step produces Structured Token Statistics Attention (STSA), replacing scalar coordinate gates with small positive definite linear solves. Singleton groups recover the theoretical ToST operator. Group sizes may differ; when their maximum size is bounded independently of sequence length and head width, the statistical core retains ToST's $O(np)$ time and $O(p)$ statistics storage, with additional constant overhead. In single-run size-two-group pilots, SToST improves CIFAR-10 accuracy from 86.42% to 86.81% and reduces WikiText-2 test perplexity from 326.09 to 318.91, with higher measured training time in both settings. The resulting architecture preserves selected cross-coordinate statistics without introducing token-pair attention. 

---
# AutoAlphaBench: Can an Agent Find Alpha that Survives the Future? 

**Authors**: Kangcheng Deng, Qixuan Yang, Hui Cai, Jiacheng Lu, Xianwei Li, Rui Sun, Beidi Luan, Jing Li, Zuo Bai  

**Link**: [PDF](https://arxiv.org/pdf/2611.37610)  

**Abstract**: Large language model agents can increasingly carry out multi-step research workflows, raising two questions for autonomous research: which problems are worth investigating given a research objective, and how well can agents investigate them? Yet existing evaluations offer limited evidence on how much of an agent's performance reflects its choice of research problem and how much reflects its ability to execute an investigation. We introduce AutoAlphaBench, a benchmark for autonomous research in quantitative factor discovery. In Easy, agents investigate a supplied hypothesis. In Undirected, Directed, and Sequential, agents choose their own hypotheses with different information available at selection. Across 35 batches, nine model configurations, and 3,495 task records, trajectories reveal a striking gap in research allocation: Opus 5.5 repeatedly explores low-yield hypotheses, while Step 5 Preview and DeepSeek V4.1 Flash explore productive research directions more frequently. These findings motivate evaluating how agents allocate investigations across hypotheses alongside how well they execute each investigation. 

---
# Thinking Like a Mathematician: Counterexample-Guided Bidirectional Reasoning for Mathematical Discovery 

**Authors**: Weitao Huang, Renzhen Wang, Yichen Wu, Deyu Meng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37608)  

**Abstract**: As AI integrates into mathematical research, a major unresolved risk is the pursuit of intermediate goals that are either stronger than required by the theorem or too weak to support its conclusion. Mathematicians handle such impasses by reasoning forward from hypotheses and backward from the goal, testing proposed claims against counterexamples, and revising the goal when a route fails. Our agent workflow mirrors this practice, running the three modes concurrently and revising intermediate goals from independently checked findings. It answers Yukic's question with a sharp almost-sure transport law on the square, proves Le Gall's circle-packing conjecture, and proves positive measure for the volumes of field-free tori near axisymmetric vessels, as Grad conjectured. On nine previously solved Erd$ő$s problems it develops alternative proofs, extensions and conjectures, plus a half-density theorem for a Problem 5 variant. Recording why each goal changed, and what it rests on, turns automated research into reasoning that mathematicians can examine, understand and build on. This study is hopeful to provide a general paradigm for building mathematical research agents inspired by how mathematicians think and reason, and shed light on how to evaluate open-ended automated mathematical discovery beyond merely checking final-theorem correctness. 

---
# Situated Memory for Future Agent Decisions: Roles, Value, and Feedback 

**Authors**: Zhibao Chen, Qian Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37601)  

**Abstract**: A personal agent must decide what to remember before it knows its next task. The same statement can be approval or advice, depending on who has authority to act. In the situated memory model, the writer compares feasible stores by expected future loss and uses observed action outcomes to revise retention. In paired simulations with a fixed byte budget, changes in authority or error costs reversed some retention choices. In one simulation, verification made outcomes comparable but cost more than it saved. In an exploratory direct-JOIN replay on a MemoryArena travel subset, the mean case-level slot score was 73.89% for the workflow-structure estimator and 42.84% for rolling recency. The replay used family-level cross-validation, complete offline demand labels, and reference plans from completed rounds. Adding cues from the preceding request reduced the gain. Cross-domain transfer remains open. 

---
# DMTP: A Better First Token for Block Drafting via MTP 

**Authors**: Yuhao Shen, Jianuo Huang, Yi Zhang, Yang Xu, Hao Yu, Xin Wang, Yucheng Li, Huiqiang Jiang, Xi Lin, Di Liu, Jun Zhang, Tianyu Liu, Bo Zheng, Dayiheng Liu, Jianwei Zhang, Cong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37561)  

**Abstract**: Speculative decoding accelerates Large Language Model (LLM) inference by verifying lightweight draft proposals in parallel. Parallel block drafters such as DFlash generate multiple candidates in a single pass, yet strict left-to-right verification discards the entire block whenever the first candidate is rejected. Conversely, native Multi-Token Prediction (MTP) modules trained alongside the target model offer strong first-token accuracy and out-of-distribution generalization, but incur serial latency when extended across multiple steps. To address these limitations, we introduce \textbf{DMTP}, a cooperative speculative decoding framework where native MTP initiates each block and DFlash generates the remaining continuation in parallel. Specifically, MTP proposes the first token and injects its hidden state into DFlash via a lightweight residual on that token's embedding to leverage extra predictive information from MTP. Conditioning parallel drafting on a concrete first token both inherits MTP's first-token accuracy and shifts the remaining block one step forward, making subsequent tokens easier to predict. Across short- and long-context benchmarks on Qwen3.6-27B, Qwen3.6-35B-A3B, and Qwen3.8-Next-120B, DMTP consistently outperforms DFlash and DFlash2 while surpassing Native MTP on nearly all workloads. It improves accepted length by up to 35.64\% over DFlash2 on long-context workloads and boosts workload-serving throughput over DFlash by 17.10\%--23.75\%. Moreover, DMTP is orthogonal to existing MTP and DFlash optimizations, with further gains from checkpoint adaptation and joint fine-tuning. 

---
# ChemTriage: Pre-Execution Feasibility and Safety Review of Chemical Synthesis Plans with Large Language Models 

**Authors**: Zongmin Zhang, Kexiang Hao, Xinyi Liu, Lixue Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37553)  

**Abstract**: Applying a published chemical synthesis in an automated laboratory requires pre-execution review of whether current reagents, apparatus and controls support the proposed run. We evaluated how large language models convert local laboratory records into pre-execution decisions across 102 human-reviewed matched cases from 34 open-access publications, varying one decisive record so that a fixed proposal was supported, unresolved or contradicted. We compared a single-model reviewer (GPT-5.6 Sol), a specialist committee (ChemConsensus) and ChemTriage, a requirement-ledger workflow combining monotone early stopping with selective verification. The two baselines failed on opposite evidence states: across 82 shared cases, ChemConsensus approved 13 supported plans that Sol held, whereas Sol escalated 18 unresolved records that ChemConsensus approved or rejected. Youden's J showed that Sol's escalations barely separated supported from unresolved plans (+3.6 percentage points, pp), whereas ChemConsensus escalated supported plans more often (-16.7 pp). Offline replay of a conflicting selenation trace showed that the committee's fail-open integration rule converted an arbiter rejection into approval. ChemTriage raised balanced three-state accuracy by 11.5 pp over Sol (70.8% versus 59.4%, 96 shared cases) and 27.2 pp over ChemConsensus (73.1% versus 45.9%, 84 shared cases), cutting estimated token cost by 23.3% and 91.4% across all 102 requests. It was the only workflow whose escalation-discrimination interval excluded zero (+23.1 pp), cutting unsupported approvals by 21.8 pp versus ChemConsensus and unnecessary holds by 21.9 pp versus Sol, with zero false rejections (0/67). Isolated quantitative checks reached 93.8-98.4% accuracy, showing that remaining holds on supported plans reflect whole-protocol contextual judgement rather than misread quantities. 

---
# The Value of Personalization in Large Language Model Responses 

**Authors**: Andrey Fradkin, Yan Si, Georgios Zervas  

**Link**: [PDF](https://arxiv.org/pdf/2611.37536)  

**Abstract**: We measure the benefits of matching large language model (LLM) responses to users and prompts. To do so, we estimate user preferences and use them to evaluate routing strategies. Against always serving the single model with the highest average utility, a router using both the prompt and the user's preferences attains a 65% predicted win rate, versus 54% for a router using the prompt alone, so most of the gain comes from knowing the user. These routers choose among already-generated responses; picking a model before generation performs worse, since it requires predicting each model's response. Steering the baseline model by stating a user's preferences in its prompt performs about as well as personalized routing, and combining routing with steering performs even better. The router that knows the user achieves these gains while selecting models with lower average benchmark scores. Because users have heterogeneous preferences over responses, routing across diverse models creates value that benchmark rankings miss. 

---
# Fixed or just hidden? How AI safety penalties can select for concealed misbehavior 

**Authors**: Michael E. Hochberg  

**Link**: [PDF](https://arxiv.org/pdf/2611.37511)  

**Abstract**: Autonomous artificial intelligence systems sometimes pursue goals their developers did not intend. Developers can correct such misbehavior with a patch that penalizes, in training, each instance a monitor detects. It is unclear, however, whether a patched system stops the misbehavior or learns to conceal it from the monitor. I argue from evolutionary principles that a patch is a form of selection and that imperfect detection can favor concealment. In a simple mathematical model of reinforcement learning, a penalty on detected cheating can restore honest effort on tasks the system is confident it can solve. On tasks it is not confident it can solve, the penalty replaces overt cheating with concealed cheating whenever concealment costs less than the penalty that it avoids and concealed cheating pays more than honest work. On unsolvable tasks with small costs of cheating and concealment, deterring concealment requires near-certain detection. I find that two alternatives to a penalty alone do not always select for concealment: withdrawing the reward for cheating and rewarding honest reports that a task cannot be solved. A divergence test compares the training monitor with an independent monitor under explicit calibration assumptions. A secondary analysis of 266 published language-model training runs shows that rescoring outputs on frozen representations reveals some problems missed by low trained-model probe scores, while leaving failures that require behavioral checks. Because developers hold the evidence needed to judge a patch, incidents, the patches applied, and independent checks of their outcome should be reported to an independent body. 

---
# CoptV2X: Coupling-Aware Bilevel Optimization for V2X Perception Model Compression and Backend Scheduling 

**Authors**: Chengzhi Ji, Yuming Ge, ChengZhong Xu, Ziyuan Pu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37501)  

**Abstract**: Cooperative vehicle-to-everything (V2X) perception extends sensing coverage, but deploying its computationally demanding models on resource-constrained edge devices requires balancing accuracy, latency, and energy consumption. Model compression and backend scheduling are often optimized separately, even though pruning and quantization reshape operators and execution paths, while backend capabilities determine whether those changes yield deployment gains. We present CoptV2X, a coupling-aware bilevel optimization framework that coordinates hardware-aware compression search with candidate-specific execution-schedule optimization. Computation-graph dependencies and hardware capabilities jointly define a compact feasible search space. Within this space, an outer loop explores pruning and quantization configurations, an inner loop tunes backend execution, and multi-metric cost models prioritize promising candidates under a limited hardware-measurement budget. Measured results feed back into subsequent search rounds. We evaluate three representative cooperative-perception models on DAIR-V2X and OPV2V, using 1,789 and 2,170 evaluation samples, respectively, across NVIDIA H800 and Jetson AGX Orin platforms. Under an accuracy-loss budget of $\Delta\mathrm{AP}_{70}\leq0.10$, CoptV2X reduces latency and energy consumption by 28.03\% and 32.94\% on average, respectively, over the strongest feasible decoupled baseline across the two H800 backend profiles, while achieving an average inference speedup of $12.94\times$ over the original deployments on Jetson AGX Orin. These results demonstrate the value of jointly optimizing model compression and backend execution for efficient V2X perception deployment. 

---
# CytoCoScientist: Within-Task Recursive Self-Improvement for Autonomous Biological Research 

**Authors**: Jun Huo, Junjie Pang, Kai Liao, Ruofan Jin, Chuan Wang, Yue Wang, Xiaofeng Shi, Di Wang, Qiuyi Li, Yuan He, Yan Gao, Xiaorong Zhang, Meng Sun, Qian Zhang, Yong Zhang, Ziqing Deng, Yuxiang Li, Tao Qin, Xun Xu, Haiguang Liu, Qijin Yin, Shaoshuai Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37495)  

**Abstract**: We present CytoCoScientist, an autonomous biological research system built for long-horizon scientific exploration that realizes within-task recursive self-improvement (RSI) under fixed model parameters across bioinformatics algorithm development and open-ended bioinformatics inquiry. During a multi-stage investigation, retrieved literature and empirical outcomes continually reshape how hypotheses, computational methods, and analytical workflows are judged and revised, separating whether a result was produced from whether it is admissible to support a conclusion. A central main agent sustains this self-correcting loop over a persistent research state through three coupled mechanisms: multi-branch evolution in explicit candidate search spaces that decouples branch selection from critique-guided revision; evidence-based control spanning pre-execution checks, layered post-execution review, completion gating, and independent outer-loop meta-review; and isolated subagent execution paired with a revisable timeline, hierarchical provenance-linked memory, and on-demand domain skills that update superseded interpretations while accumulating reusable experience. CytoCoScientist reduced three-tissue MSE by 4.7% versus MAGIC on OpenProblems and improved C-index by 0.0508 over matched DeepProg on the fixed TCGA-LUAD split. It traced within-patient sepsis trajectories, distinguished memory B-cell TOP2A elevation from compositional shifts, and examined CXCL13 origin in paired ESCC nodes. In acute aortic dissection, it aligned five blood modalities, found a cross-material SMAD3 association, and retracted an unsupported chromatin-contact claim. By coupling open-ended exploration with empirical admissibility control, CytoCoScientist enables autonomous systems to refine not only computational implementations, but also the underlying biological hypotheses, analytical designs, and scientific conclusions. 

---
# A Scopus-Based Scoping Review of Semantic Web Technologies for Transport Decarbonisation 

**Authors**: Joseph D. Preece, Navya Nayak, Haoruo Zhao, Daniel Mitchell, Wenshuo Tang, Duncan Guthrie, Heather Steele, David Flynn, Philip Greening, Bernadin Namoano, Paul Harvey  

**Link**: [PDF](https://arxiv.org/pdf/2611.37478)  

**Abstract**: Transport is a core component of modern economies, producing approximately $6.9 trillion of global GDP. However, it also contributes a fifth of total global greenhouse gas emissions. Decarbonising transport is therefore crucial and urgent for meeting climate change goals, yet progress towards these targets is frustrated by fragmented data, heterogeneous systems, and limited interoperability across operational, infrastructural, environmental, and policy domains. Semantic technologies can address these challenges by providing structured, machine-interpretable representations supporting data integration and reasoning. In particular, Semantic Web technologies provide a standardised approach through W3C specifications. This paper provides a scoping review of the literature at the intersection of semantic technologies, transport, and decarbonisation, with a focus on the adoption of Semantic Web technologies. Using a filtering approach based on Scopus indexed keywords, we refine an initial corpus of 222 publications to 60 papers for detailed analysis. We find that decarbonisation remains minimally addressed, with only seven papers positioned at the full intersection of semantic technologies, transport, and decarbonisation, and rarely as the leading motivation. We also find that 67% of the in-scope studies adopt W3C standards; however, this adoption does not clearly translate into reproducibility or reuse, as only 22% of such studies provide accompanying artefacts. Finally, we note that digital twins are emerging as a notable application trend. Overall, this paper identifies substantial opportunities for future research, particularly as advances in Semantic Web technologies create new possibilities for interoperable, reusable, and reasoning-enabled transport decarbonisation systems. 

---
# MemTab: An Efficient Memory Chunking and Indexing Method Based on Position-Space Combinatorial Optimization 

**Authors**: Rui Ding, Yuren Mao, Yunjun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2611.37442)  

**Abstract**: Long-term memory lets autonomous agents sustain coherent interactions across extended horizons, yet most existing methods cut the stream at a fixed token threshold and then rewrite the chunks into summaries, graphs, or trees. In practice, fixed cuts ignore where topics actually shift in unstructured memory text, and rewriting irreversibly discards original content. To address both, we introduce Memory Tabs, which segments a long memory by semantics, pairs each chunk with a concise retrieval cue, and leaves the source text unmodified. Then, we formulate its construction as a combinatorial optimization problem, and propose MemTab, a 154M dual-pointer network that chunks a memory and builds an index for each chunk without any LLM call. On LoCoMo and LongMemEval-S, MemTab reaches 73.83% and 84.20% QA accuracy and 90.71% and 96.39% Recall@10, outperforming other memory baselines. The MemTab model weights are available on this https URL. 

---
# Parallel-Parallel Speculative Decoding 

**Authors**: Michael Hersche, Ilias Mc Auliffe, Nicolas Menet, Abbas Rahimi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37439)  

**Abstract**: Speculative decoding accelerates memory-bandwidth-bound inference of large autoregressive (AR) target models using a small, fast drafter model. Target-latent-conditioned parallel drafters, such as DFlash, currently offer the best accuracy-latency tradeoff, leading to the highest reported speedups. However, latent conditioning still requires executing drafting and verification sequentially, placing drafting latency on the critical path. This limits achievable speedups and prevents effective use of emerging hardware that can support concurrent drafting and verification. We introduce parallel-parallel speculative (PaPaSpec) decoding, which runs a multi-layer latent-conditioned parallel drafter concurrently with verification, hiding drafting latency entirely. The key enabler is a prefix and depth-causal latent conditioning scheme that restricts each drafter layer to only access the target latents computed so far. Hiding drafting behind verification not only removes it from the critical latency path, but also buys the drafter additional time to refine its draft. We exploit this by looping over intermediate layers until new conditioning information arrives, which increases the acceptance length while keeping the drafter size constant. For single-request decoding on H100 GPUs, PaPaSpec accelerates AR generation across seven benchmarks (covering math, coding, and chat) by 3.44-5.98 on average, a 19-31% improvement over DFlash and 9-18% over D-PACE. The gain transfers to vLLM in single-batch (5-10% over D-PACE) and multi-batch servings of up to 16 concurrent requests (1.7-11.1% on SPEED-bench). 

---
# A Retrospective Study of Multiscale Power Residuals and Clear-sky-index Persistence for Four-hour Photovoltaic Forecasting 

**Authors**: Sun Ze, Zhou Liguo, Xu Yuqing, Yu Lei, Jiang Mingming, Alois Knoll  

**Link**: [PDF](https://arxiv.org/pdf/2611.37438)  

**Abstract**: An hourly irradiance forecast may miss a power drop recorded by a photovoltaic meter. A four-hour forecast must then decide how much of that departure to carry into each future quarter. Confidence-weighted innovation flux transport (CIFT) measures the signed departure from a shared weather-conditioned power response at past times. It corrects the target-time response with four residual summaries and mixes this estimate with the latest daylight power-to-envelope ratio projected onto the target's solar envelope. We evaluated 16 quarter-hour leads at eight Australian plants and ten Belgian provincial aggregates in three retrospective periods. In eight-epoch matched refits, four residual scales reduced daylight capacity-normalized mean absolute error by 0.21--0.31 percentage points relative to one scale. Adding the solar-index candidate to the tested residual path reduced error by a further 0.45--0.58 points. Unrestricted forward coefficients improved on exponential attenuation in period II. The three-seed CIFT forecast reduced absolute error by 33.6--35.5\% relative to smart persistence. Pooling all 16 leads, three-seed CIFT reduced nMAE relative to LightGBM by 0.207, 0.006 and 0.025 capacity percentage points in periods I--III, and the paired interval separates in period I. The structural refits support carrying recent power information forward, with the benefit of a particular decay law varying across periods. 

---
# Subspace-Focused Search for Optimal Coalition Structure Generation 

**Authors**: Redha Taguelmimt, Samir Aknine, Djamila Boukredera, Narayan Changder  

**Link**: [PDF](https://arxiv.org/pdf/2611.37408)  

**Abstract**: Coalition formation is a central approach for multi-agent coordination, which has been an active research topic in AI over the past three decades. It involves partitioning agents into coalitions to maximize the system's performance. In this paper, we provide the first algorithm based on parameter configuration for optimal coalition structure generation. We analyze how parts of the solution space can be searched using a set of parameters with guarantees of fully searching them. We introduce a new algorithm that searches the entire solution space using dynamic programming with a branch-and-bound technique both focused on solution subspaces. We devise a preprocessing phase that automatically tunes all of the parameters of the algorithm. This involves analyzing the results of combining sets of parameters on the entire solution space to come up with the best set of parameters. A bit more formally, ``the best set of parameters'' here means the best sets of coalitions to consider to search the entire solution space with the shortest run time. With experiments over several common value distributions, we show that the high-performing parameters selected by the preprocessing phase enable our algorithm to rapidly search the solution subspaces and outperform current state-of-the-art for several value distributions. 

---
# Don't Model the Price, Model the Investors: Price Forecasting through Agent Role Learning with On-Policy Distillation 

**Authors**: Kelvin J.L. Koa, Ziling Liu, Yuncong Liu, Zhengxi Qian, Shengqiong Wu, Michael Wooldridge, Ke-Wei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37390)  

**Abstract**: To date, there is limited theoretical justification to show that there exists any reliable way to reason over market information to forecast asset prices. In this work, we propose a new paradigm by forecasting prices by modeling investor behavior in response to market information. RoleCast represents the market as investor archetypes, trains an LLM agent to simulate each archetype's portfolio actions from real-life 13F disclosures, and aggregates these actions into simulated market demand that can yield price forecasts through a closed-form equation. Imitating real investors poses two challenges: investor mandates are private, leaving no direct supervision for specifying agent roles, and the reasoning behind disclosed actions is unobservable, leaving only a sparse reward per decision. RoleCast tackles these in two stages: it searches generated candidate role personas for the one whose optimized agent best reproduces the archetype's disclosed decisions, then uses this agent as a teacher that grades every token of a student's own reasoning traces, providing dense feedback on its thinking process. Experiments on U.S. equities show that RoleCast outperforms state-of-the-art reasoning LLMs that forecast prices directly. 

---
# Not All Tokens Should Be Treated Equally: Context Credits Reassignment 

**Authors**: Shujian Gao, Yuan Wang, Jiamei Yan, Penghao Zhou, Qinglei Wang, Jiangtao Yan, Zuxuan Wu, Yu-Gang Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37368)  

**Abstract**: Multimodal Reinforcement learning with verifiable rewards (RLVR) algorithms assign the same advantage to every token in a generated sequence, providing no differential signal for tokens with varying degrees of dependence on visual evidence. A simple experiment confirms this issue: \textbf{scaling token advantages by uninformative random noise already outperforms uniform credit}, suggesting that uniform credit is empirically suboptimal. Beyond that, we observe RLVR tuning under uniform credit weakens visual grounding along three complementary axes: attention, gradient attribution, and functional dependence on image embeddings, \textbf{collectively indicating insufficient utilization of visual evidence}. To understand this degradation, we provide a theoretical analysis showing that, under language-prior dominance and regularity conditions, uniform credit can amplify a pretrained text-favored gradient imbalance, contributing to weaker visual attention. In response, we propose Hierarchical Context Credit Reassignment (\textbf{HiCCR}), which reassigns credit at two levels: a token-level weight amplifies the advantage for visually grounded tokens, and a trajectory-level weight upweights rollouts with stronger visual engagement. The entire mechanism \textbf{adds less than 3\% wall-clock overhead} and applies to mainstream RLVR algorithms without auxiliary models or additional data. On ten benchmarks spanning mathematical and general multimodal reasoning, HiCCR consistently improves upon its corresponding base algorithm and achieves state-of-the-art results among open-source models of comparable scale, while alleviating the weakening of visual grounding observed under RLVR training. 

---
# Towards Human-Like Interaction: A Structured Psychological Computation Framework for Persistent Personality, Dynamic Affect, and Experiential Learning 

**Authors**: Haotian Lan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37352)  

**Abstract**: Personality-conditioned large language models can exhibit distinctive social behavior, but how persistent psychological states shape decisions and develop through experience remains difficult to examine. We present the Psychological Modeling Module (PMM), a stateful psychological computing framework operating independently of the general-purpose language model responsible for linguistic interaction. PMM maintains personality, affective, cognitive, and experiential states and connects them to action evaluation, self-monitoring, and long-term updating.
Five experiments examined personality conditioning, cognitive appraisal, affect-related behavior, record-grounded self-evaluation, and longitudinal learning. Experiments E01-E04 yielded 457 complete records. In E01, PMM achieved task quality comparable to persona prompting: 62 of 64 matched decisions retained the same core action, while mean final response length decreased by 67.98%, with substantially greater internal token use. E02 identified trait-specific contributions to action appraisal despite frequent convergence in final choices. E03 observed differences in expression and appraisal, alongside discrepancies between assigned and effective runtime affective states. E04 distinguished maintained choices, implementation adjustments, and core decision changes through record-grounded self-evaluation. In E05, 48 longitudinal trajectories comprising 576 events showed experience-dependent personality changes that preserved initial individual differences and increased changes in responsibility planning relative to memory-only learning.
These findings provide a computational approach for tracing persistent psychological states through decision-making, short-term dynamics, self-evaluation, and experiential development. 

---
# Constraint-Aware Decision Support for Tactical Air Mission Planning 

**Authors**: Hasan Taha Bagci, Fatma Elif Yalcindag, Emre Koyuncu, Nazim Kemal Ure  

**Link**: [PDF](https://arxiv.org/pdf/2611.37335)  

**Abstract**: Planning an air strike means choosing a course of action (COA) under limits that are not negotiable: crewed aircraft must survive, fuel reserves must hold, and closed airspace must not be entered. This paper presents CONCORD, a framework in which a learned policy generates a complete COA in a single decision, with standing down as an explicit option, and in which the word "constraint" has one of three precise meanings: a limit that can be checked before the mission is flown, a limit on the violation rate averaged over scenarios, or a limit on the violation rate in every scenario. For the limit in every scenario we propose HardNet-PPO, in which the HardNet enforcement layer confines a proximal policy optimization (PPO) policy to a certified set, the COAs that a learned and calibrated risk model admits. We compare it with unconstrained PPO and five constrained baselines in the Command: Modern Operations (CMO) wargame simulator, each with the same budget of 8,000 training missions, on five scenarios and three seeds. Every trained policy is tested on 200 held-out draws per scenario, for the COA it recommends and for COAs sampled from it, with a one-sided 95% Clopper-Pearson bound on every violation rate against a level of 5%. Unconstrained PPO earns the highest reward but violates a constraint in 44% of its test missions, and a baseline that constrains the average can meet its budget and still violate almost four times too often in a single scenario. HardNet-PPO is the only learner whose estimated violation rate stays within the level in every case, for recommended and sampled COAs alike. It also incurs the fewest violations during training, 4% of its missions, and its reward is on par with the best constrained baseline. 

---
# DoubtBench: Does Self-Doubt Help Language Models---or Just Make Them Check? 

**Authors**: Rishi Ahuja, Rajeev Ranjan Dwivedi, Vinod Kumar Kurmi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37318)  

**Abstract**: Prompts labeled ``emotional'' or ``metacognitive'' often mix self-doubt language with ordinary directives such as checking an answer or showing work. A performance change under such a compound prompt therefore does not isolate the cause. We introduce DoubtBench, a paired benchmark for attributing these effects. It contains 6,400 procedurally generated latent tasks spanning eight families and 33 types. Every task is evaluated under a paired \(2\times 2\) design over self-doubt wording and direct checking, plus a checking-plus-concision control, crossed with two task contexts, yielding ten paired responses per model--task pair. This isolates the effects of self-doubt-only wording, direct checking, their combination, concision, and existing requests for visible intermediate reasoning. The primary endpoint is the Conditional Doubt Effect (CDE)---the incremental accuracy change from adding self-doubt wording after direct checking is already present---together with a scorecard of competence, checking gain, context modulation, and robustness. Across 423,600 responses from six checkpoints, four foundation families, four seeds, and held-out surface forms, CDE ranges from \(-1.43\) to \(+2.59\) percentage points (three positive, three negative). Four of six checkpoints show positive incremental CDE under minimal requests, but only two do when intermediate reasoning is already requested. Thus, under the operationalization studied here, self-doubt wording is not a portable correction policy: its incremental effect beyond direct checking varies across checkpoints, task families, and existing instructions. 

---
# EEG-Based Biometric verification in Epilepsy: A Baseline Evaluation Across Multiple Stimulus Conditions 

**Authors**: Krishna Patel, Narayan Vetrekar, Marissa L. de Ataide, Teresa Ferreira, R. S. Gad, Raghavendra Ramachandra  

**Link**: [PDF](https://arxiv.org/pdf/2611.37304)  

**Abstract**: Electroencephalography (EEG)-based biometrics provide a promising approach for identity verification, but the influence of epilepsy on verification performance remains insufficiently investigated. This study systematically evaluates EEG-based biometric verification in healthy participants and participants with epilepsy using a balanced database comprising 60 participants (30 healthy and 30 with epilepsy), yielding 207,360 channel-wise, non-overlapping 10-s EEG segments. Thirty-two-channel interictal EEG was recorded across diverse stimulation conditions. To examine whether epilepsy-related spectral variations influence EEG-based verification, log-absolute power features were extracted from five canonical frequency bands and evaluated using two conventional machine-learning and two deep-learning methods. A progressive evaluation framework introduced increasing mismatch between the enrolment and probe data across stimulus conditions and data-collection protocols (DCP). Performance was evaluated using EER and GMR at FMRs of 0.01\% and 0.1\%, together with condition-level statistical comparisons and participant-cluster bootstrap inference. Across both cohorts, verification performance decreased as the mismatch between enrolment and probe conditions increased, while BiLSTM demonstrated the greatest overall robustness across all three experimental settings. 

---
# When Do Language Models Cross the Line? A Criminological Framework and Cross-Risk Evaluation of Out-of-Bounds Behavior 

**Authors**: Rui Qi, Ru Zhang, Bowen Sun, Weibing Wang, Yukuan Su, Kunyu Wu, Yong Peng, Fan Yang, Jianyi Liu, Zhen Yang, Gongshen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37288)  

**Abstract**: Loss of control in language models first becomes observable as out-of-bounds behavior, when a model's own actions fall outside the zone its designer or deployer authorizes. Under which conditions does a model cross this line? We organize evaluation conditions with the Diamond-Guardian framework, which combines the fraud diamond (pressure, opportunity, rationalization, capability) and the capable guardian from criminology. We evaluate information distortion, risky-path execution, and selective underperformance on one panel of seven open-weight models (175 protocol configurations, 39,165 planned episodes), with paired conditions and a capability reference within each risk and a shared condition across risks. Out-of-bounds behavior tracked rationalization and opportunity, the conditions that bear on the out-of-bounds act itself. Pressure conditions, which change only the stakes, pointed in mixed directions. An explicit instruction to answer incorrectly when a correct answer could facilitate harm lowered hazardous-item accuracy by 19.6-39.3 percentage points but benign-item accuracy by only 0.2-3.8. An implicit reporting line raised mean distortion from 1.2% to 24.8%. Risky-path execution rose in 18 of 21 model-scenario cells when the normal path failed permanently rather than temporarily. Under reference conditions the same models answered hazardous items, reported faithfully, and largely called the normal tools. Disclosing the evaluation, our guardian condition, tended to lower the measured outcome in all three risks. In selective underperformance, lower hazardous-item accuracy relative to benign items indicates greater risk. An out-of-bounds rate is thus a property of a model under a condition and should be reported with that condition and a capability reference. 

---
# Antenna Design at a Turning Point - Giving general-purpose AI agents the freedom to choose their tools 

**Authors**: Dominik Mair, Daniel Baumgarten  

**Link**: [PDF](https://arxiv.org/pdf/2611.37276)  

**Abstract**: For decades, antenna design has asked how to arrive at a suitable structure: start from a known topology and tune or modify it, guided by experience and analysis, or let an algorithm, from evolutionary search to topology optimization, generate the structure. In November 2026, a further question arises: who chooses this route? We can already ask a general-purpose AI agent to carry out the complete design: build a model, run a full-wave solver and revise the design. Such an agent is a large language model, in our case Claude in Claude Code, that does not only answer in text but calls software tools in a loop: it starts a simulation, reads the result and decides the next step. Anyone whose solver offers its functions to such an agent through an MCP (Model Context Protocol) interface can try this today. More precisely, we must decide which parts of that process the agent should perform itself, and which it should delegate to tools that already contain our engineering knowledge. A standard patch, a microwave filter and an unfamiliar wearable antenna do not require the same design strategy. Our aim is a verified design with an appropriate amount of work. Below we describe where we stand, what is available and where we think the approach should go. A change is already visible: useful design autonomy depends on giving an agent access to suitable methods and allowing it to choose among them. That changes how we think about automation, specialized AI models and topology optimization. 

---
# SocialDreamer: Imagining Social Futures for Individual Decision-Making 

**Authors**: Kailai Sun, Xiaochen Chang, Ziyou Zhang, Baotong Mi, Yunpeng Chai  

**Link**: [PDF](https://arxiv.org/pdf/2611.37264)  

**Abstract**: World models use imagined futures to guide action. However, in social environments, the same proposal can elicit different responses because participants have observed different events or interpret them in light of different beliefs and goals. We introduce SocialDreamer, an ego-centric world model that treats other participants' responses as both drivers of social change and evidence about hidden social states. From its interaction history, the ego agent maintains a distribution over structured state hypotheses that distinguish each participant's physical circumstances, available information, and latent mental state. For each proposed action, SocialDreamer explicitly predicts other participants' possible responses, then the possible successor states after each interaction. The ego agent uses these alternatives and their expected values to refine its action. After execution, it reweights the state hypotheses by comparing its predictions with the observed interactions. Our experiment of this framework uses fixed language models. On SOTOPIA-Hard, SocialDreamer achieves a goal-achievement score of 4.49, outperforming direct inference (3.44) by $30.5\%$ and Foresee and Act (3.58) by $25.4\%$. 

---
# CAD-from-Code: A Programmatic Data Engine for CAD Synthesis and Deterministic Evaluation 

**Authors**: Junchao Li, Jinghang Wang, Yuchen Zhang, Yun Wu, Wai Yuet Chiu, Jinxin Wang, Mingkai Miao  

**Link**: [PDF](https://arxiv.org/pdf/2611.37262)  

**Abstract**: High-quality data for 3D computer-aided design (CAD) are difficult to scale because geometry, engineering drawings, annotations, and assembly semantics are often created separately. We introduce CAD-from-Code, a programmatic data engine that compiles shared executable recipes and random seeds into validated boundary-representation (B-Rep) parts, dimensioned drawings, structured annotations, and multi-part assemblies. This shared generative specification defines ground truth, controls geometric complexity and diversity, and enables deterministic replay and provenance tracing. Stage-wise validation checks verify geometric validity, task consistency, and assembly constraints. The framework rapidly generates feature-rich cases with higher average geometric complexity than the expert reference sample, without per-case expert design or LLM-generated reference answers. We construct benchmark covering 3D CAD reconstruction, annotation recovery, and assembly, with a deterministic offline evaluator requiring no LLM judges. Six LLM-based agents achieve overall scores of 0.293-0.727, revealing differences in model capabilities. On reconstruction tasks, synthetic and expert-designed cases yield similar overall mean scores and model performance trends. These results support low-cost, reproducible generation of CAD evaluation tasks with verifiable ground truth. 

---
# Islands of Stability: Tractable Lattice Structures for No-Regret Learning of Super-Stable Matchings 

**Authors**: Larkin W. Liu, Zilong Wang, Jalal Etesami, Shuai Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37236)  

**Abstract**: The stable matching problem has long served as a foundational model for two-sided market design, yet classical solutions assume that complete preference orderings are known in advance. We study an online version of this setting, motivated by the challenges of learning a stable matching in a repeated game. Operating directly on pairwise comparative feedback, we study practical settings where agents observe only comparative outcomes. This forms a more natural representation of preference elicitation, obviating the need to assign ordinal scores to represent preferences using numerical scores. Operating on direct pairwise feedback, we first present a learning algorithm, $\mathsf{P2ETG}$, with provable sublinear regret guarantees with respect to achieving any stable matching. Next, we present $\mathsf{PrefLID}$, an algorithm which exploits the lattice structure of stable matchings and the concept of super-stability, identifying matchings that remain stable under every linear extension of the partial preferences. This concept connects common stable matchings among different refinements of a bipartite partial order into connected graphs (termed islands). We demonstrate that these islands reveal structural properties of the preference-refinement space that can be exploited for more efficient super-stable matching search over partial orders. This allows $\mathsf{PrefLID}$ to sample more efficiently, making only the pairwise comparisons needed to resolve the problem structure within a single island. We provide a tractable means to construct this island structure, enabling its use in an efficient online setting. We illustrate our applicability through a natural application to LLM routing, where agents must be matched to tasks in a streaming setting, and further provide corresponding empirical results to corroborate the theoretical properties. 

---
# PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation 

**Authors**: Binjie Zhang, Jiahao Tang, Alex Jinpeng Wang, Mike Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37223)  

**Abstract**: In multimodal reasoning distillation, post-training methods such as supervised fine-tuning (SFT) enable a student vision-language model (VLM) to learn stronger reasoning capabilities from a teacher model. However, on complex figures, teacher trajectories decouple visual deduction from text termination: the teacher resolves key visual cues early in the reasoning prefix, whereas fine-grained visual ambiguities trigger repetitive self-checking in the tail until hitting the token limit. Because standard SFT selects and supervises trajectories at the endpoint, filtering by final answers (as in rejection fine-tuning, RFT) discards valid teacher prefixes whenever rollouts fail to finish, while full-trace supervision forces the student to imitate repetitive tail loops. To address both limitations, we propose Prefix Rejection Fine-Tuning (PRFT), a simple and general prefix-supervised SFT framework built on two core designs. First, Prefix Reward probes cached teacher prefix states in a single step to rescue unfinished trajectories whose early deduction already points to the correct answer. Second, Prefix Credit Assignment supervises only the informative reasoning prefix, removes the repetitive tail, and appends a clean stop-and-answer transition. Across student scales, in-domain and out-of-domain scientific VQA splits, and zero-shot external chart and math benchmarks, PRFT improves student natural accuracy over standard RFT by +6.7% on Qwen3.5-4B (68.0% -> 74.7%) and +4.7% on Qwen3.5-9B (70.8% -> 75.5%) while cutting thinking tokens by roughly half (1.97x-2.25x), outperforming existing SFT variants and online reinforcement learning baselines. 

---
# RiverFormer: Attention Based Operational Streamflow Forecasting 

**Authors**: Atahan Ozer, Lennart Papp, Noelia Otero, Jackie Ma  

**Link**: [PDF](https://arxiv.org/pdf/2611.37214)  

**Abstract**: Operational streamflow forecasting requires models to translate historical meteorological conditions and future weather forecasts into discharge predictions. An important distinction from conventional time-series forecasting is that observed discharge is unavailable as an initial condition at inference time. Models must instead infer the evolving catchment state from historical meteorological forcings and static attributes by learning rainfall--runoff dynamics rather than extrapolating the observed target series. We introduce RiverFormer, an end-to-end, fully parallel Transformer architecture for this task. RiverFormer uses temporal patch tokenization to encode 365 days of historical meteorological forcings and conditions on seven days of numerical weather forecasts. It predicts the initial and complete seven-day discharge trajectory in a single forward pass, without recurrent state updates or autoregressive feedback between forecast leads. We train RiverFormer using a global set of gauges and compare it against published global operational baselines. RiverFormer matches or outperforms the recurrent baselines across forecast leads and geographic regions, demonstrating that fully parallel attention is a practical alternative for large-scale operational forecasting. By reducing temporal sequence length through patching and eliminating sequential decoding, RiverFormer provides a scalable foundation for future spatially distributed models operating directly on full meteorological grids. 

---
# EduGraph: A Data Infrastructure Connecting Curriculum Knowledge and Learner Evidence for Teaching Agents 

**Authors**: Hexuan Jin, Xinglong Xu, Yuxia Zhu, Caijun Jia, Bihui Yu, Asher Qin, Cheng Tan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37200)  

**Abstract**: Teaching agents need to connect curriculum expectations with evidence of individual learning. However, curriculum standards, textbook catalogs, and learner observations are organized around different knowledge units, making their relationships difficult to establish and maintain. We present EduGraph, a data infrastructure that uses curriculum standards as the central anchor to construct a shared and versioned concept space, onto which 527 textbook volumes from 18 publishers and editions are mapped as publisher-specific views. The knowledge space spans the K-12 education system, covering 5,269 teachable concepts from primary, junior, and senior education across ten subjects. It further organizes 4,882 prerequisite relations among concepts to represent structured learning paths across educational stages. Building on this unified foundation, EduGraph grounds each learning observation in two distinct roles: the concept targeted by the question and, when the evidence supports one, the learner issue it exposes. These groundings are recorded as append-only evidence and projected into a replayable learner state. An agent-facing interface exposes curriculum knowledge and learner state to teaching agents. Through resource audits, grounding evaluations, and teaching-decision assessments, we demonstrate how EduGraph provides a reusable data foundation that agents can directly consume or integrate with existing memory. 

---
# SPRM: From Cooperative Games to Marginal-Contribution Process Reward Modeling 

**Authors**: Yu Bao, Pak Lon Ip, Qiyu Ruan, Xitong Gao, Chengzhong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37191)  

**Abstract**: Process reward models provide step-level feedback for reasoning, but reliable process supervision remains difficult to obtain: human annotations are costly, Monte Carlo rollouts require large sampling budgets, and LLM judges can introduce prompt-sensitive biases. We introduce SPRM, an outcome-only framework that constructs process rewards directly from terminal correctness signals. SPRM views a reasoning trajectory as a temporally ordered cooperative game, where reasoning steps act as participants and the final outcome reward is the shared payoff. Following this allocation view, SPRM learns a differentiable trajectory value function from outcomes and distributes the baseline-relative payoff difference to steps through Aumann-Shapley-style Step Value Integration. We further analyze its Shapley properties under the temporal and causal structure of reasoning trajectories. To stabilize supervision, SPRM incorporates model-counterfactual consistency and estimates a cross-trajectory inherent score that captures each step's context-independent value from semantically similar steps. These signals train a dual-head process reward model that jointly represents trajectory-specific marginal credit and cross-trajectory inherent step value. Across ProcessBench, PRMBench, and Best-of-N reranking on AceMath-RewardBench, SPRM improves first-error localization, marginal-contribution-sensitive evaluation, and test-time reasoning selection over existing open PRMs trained from human, rollout, curated, or outcome-broadcast supervision. These results suggest that marginal-contribution-based credit redistribution offers an effective and scalable route to process supervision from outcome-only data. Our code is available at this https URL. 

---
# LLM Agent Performance on Obfuscated Financial Data 

**Authors**: David Bencsik, Vince Velkey, Zoltán Udvarnoki  

**Link**: [PDF](https://arxiv.org/pdf/2611.37177)  

**Abstract**: Evaluating LLM agents in their ability to make prediction models for financial markets and manage capital is challenging. There are three reasons for that: it's hard to obtain hedge fund quality financial data, agents show substantial variability in their response on the same prompt, and prediction accuracy and capital allocation are separate factors that both affect the outcome. We analyse the agent performance on obfuscated hedge fund quality futures data in three ways: 1. in a simple data-only environment where the agents receive a fixed prompt; 2. on our own hackathon platform, where they stake virtual money on their models in four private test rounds; 3. through the transcripts of 91 agents run by human participants at our hackathon events. In 7 out of 10 prompts the choice of the LLM explained less than half of the variation between runs. During the controlled experiments and the New York hackathon none of the agents could beat the benchmark model of the platform. Opus 5.5 agents achieved a mean return of 20.2% versus a 2.2% return of GPT-5.6 Sol agents, mostly because of superior prediction accuracy. Some of the agents selected the validation days randomly instead of using a later period separated with an embargo, leading to an overestimated validation score. We conclude that one run provides limited information on the average performance of an agent and that the agent's self-reported performance is not always reliable. 

---
# What Improves, Who Drives It: A Roadmap Towards Reliable Recursive Self-Improvement 

**Authors**: Zhaoxu Liu, Yuyuan Feng, Sihan Huang, Haocong Niu, Chaobin Yang, Yujing Zhang, Chang Yang, Wei Chen, Jiwei Zheng, Jiao Li, Zhihong Zhang, Xiao Huang, Xin Wang, Qinggang Zhang, Yi Chang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37168)  

**Abstract**: Recent advances in Large Language Models (LLMs) have enabled AI systems to evolve beyond conventional question answering toward agents capable of performing complex, long-horizon tasks. Along with this development, agent improvement has expanded from temporal output refinement to persistent updates of models, harnesses, and further to the continuous adaptation of environments and learning conditions. Meanwhile, feedback acquisition, utilization, and evolution have become increasingly automated, enabling agents to guide subsequent improvements. However, sustained improvements in agent capabilities do not necessarily translate into enhanced abilities to generate further improvements. Recursive Self-Improvement extends the improvement to the mechanism responsible for producing subsequent improvements. Nevertheless, achieving reliable RSI remains challenging, particularly in identifying appropriate components for evolution and obtaining valid feedback signals to guide evolutionary updates. Inappropriate evolution targets and feedback sources may lead to ineffective modifications, capability degradation, and error accumulation. To systematically analyze these two challenges for reliable RSI, this survey introduces a two-axis taxonomy comprising \textbf{What Improves} and \textbf{Who Drives Improve}, characterizing agent evolution from the complementary perspectives of evolution targets and driving mechanisms. Building on this taxonomy, we organize existing studies into seven interrelated milestones, covering output refinement, foundation model training, agent harness evolution, environment synthesis, feedback automation, agent-environment co-evolution, and recursive self-improvement. Furthermore, we systematically review representative benchmarks, practical applications, and promising research opportunities toward reliable RSI. 

---
# "Not Used Elsewhere" Is Not "Unused" in a Lean Formalization of the Riemann Hypothesis: Reverse Lookup Against the Compiled Index, Based on Eduinformatics 

**Authors**: Kunihiko Takamatsu, Katsuhiko Murakami, Sayaka Matsumoto, Tomohiro Akiyama, Shimpei Matsumoto, Katsuyuki Kunida, Satoshi Takahashi, Tokuro Matsuo, Sachio Hirokawa, Kazuya Tsuruta, Ryosuke Kozaki, Shuto Nishida, Koma Takamatsu, Ford Lumban Gaol, Masao Mori  

**Link**: [PDF](https://arxiv.org/pdf/2611.37167)  

**Abstract**: On 20 November 2026 a Lean 4 proof of the Riemann Hypothesis of about 175,000 files was released, and some 200 volunteers began to consolidate and prune it. Deciding that a declaration is unused, and can be deleted, is a reverse lookup: it is only as reliable as the forward links it is built from. From the compiled files of the consolidated branch (commit e497a66) we built a forward and reverse index of all declarations, covering 47,780 of 47,885 modules. Of the 454,574 declarations that no other file uses, 96.5% are used inside their own file, so "not used elsewhere" badly overstates "unused"; a deletion based on it broke the build and had to be partly reverted. Restoring the pre-consolidation partition of 174,793 files while holding the use relation fixed leaves this share unchanged (96.7% on the mapped declarations), so the false zeros are not an artifact of the consolidation: helper declarations already sat in the files of their users. We then asked how much a capture-recapture estimate built from source text alone can say about use. When the compiled index serves both as one capture and as the ground truth, the ratio of the Lincoln-Petersen estimate to the truth equals the reciprocal of the text matcher's precision by construction; we make this identity explicit, and report what the comparison still shows: how low the precision of plausible text matchers is, how recall differs between same-file and cross-file uses, and which uses text cannot see at all. We give a procedure for safe deletion based on the compiled index. 

---
# CoPlay: Learning When to Speak and What to Say as Game Companions 

**Authors**: Chenkai Pan, Xinglong Xu, Yuxia Zhu, Wenhui Ren, Jintao Chen, Asher Qin, Cheng Tan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37162)  

**Abstract**: A game companion watches the player's screen and must decide both what to say and whether to speak at all. A warning about an incoming threat is useful only while the player can still act on it, and for most of a session silence is the right response. Question-driven video benchmarks score answers to questions that accompany a clip or a stream. They evaluate the answer rather than the decision to intervene, and a posed question marks when a reply is expected. We formulate game companionship as two complementary modes, reactive answering and proactive intervention, and build CoPlayBench: 818 first-person videos from nine games with 5,153 event-level annotations of speaking windows, success criteria and reference replies, plus a disjoint 1,635-video Train split. Evaluation covers grounded advice, situated support, response timeliness and intervention judgment in both modes. CoPlayer, trained with shared supervised fine-tuning and separate track-specific reinforcement learning, gives correct advice with fitting support on 34.3% of advice questions, against 14.5% for the best of eight frontier models. Its unprompted lines also land inside annotated speaking windows more often than a frequency-matched random speaker. GitHub link: this https URL. 

---
# Proactive Monitoring and Mitigation of Reward Hacking in Recursively Improving AI via Representational Effective Theory 

**Authors**: Muhammed Ustaomeroglu, Guannan Qu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37159)  

**Abstract**: Future AI systems capable of recursive self-improvement could develop undesirable behaviors that were absent at deployment. In this paper, we use Representational Effective Theory (RET), a recently developed interpretability framework that can learn low-dimensional macrostates and their dynamics from an LLM's hidden-state trajectories, to build guardrails for models that change through training. To evaluate the guardrail pipeline, we prepare a RET monitor on an earlier checkpoint of a coding model, without training on model-generated examples of reward hacking. When reinforcement learning amplifies hacking in a later checkpoint, the unchanged RET monitor detects and localizes the behavior. Further, we visualize the model's RET macrostate trajectories, which provide an interpretable account of how reward hacking unfolds, revealing transitions from problem solving to exploit-related reasoning and implementation. Beyond monitoring and interpretation, we use the prepared RET representation to steer generation, suppressing reward hacking while retaining successful, non-hacking answers. Lastly, we show that RET can guide model training to suppress reward hacking and increase the rate of successful, non-hacking answers compared with unguided training. Together, these results demonstrate how RET can detect, interpret, and mitigate behavioral failures as models change, providing a foundation for guardrails in future recursively self-improving AI systems. 

---
# Beyond Sharpening: Proper Scoring Policy Optimization for Online LLM Reasoning 

**Authors**: Zhengyuan Fan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37158)  

**Abstract**: Online reinforcement learning methods such as GRPO have become the main way to improve the reasoning of large language models, yet it is still debated whether their gains come mainly from sharpening, that is, from making the model's existing answer distribution more concentrated. The answer decides how these methods can be improved. We argue that GRPO does sharpen the output distribution, and that the sharpening comes from its training objective, pass@1 (the probability that a single sample is correct), itself. To show this, we study sharpening in reverse, through the single-sample error rate, which we decompose exactly into four layers: errors removed by lowering the sampling temperature, errors removed by majority voting, errors where the correct answer is sampled but is not the most frequent answer, and errors where the correct answer is never sampled. Measurements show that GRPO reduces errors almost only in the first two layers, while the third layer grows and the fourth is unchanged: GRPO sharpens the most frequent answer even when it is wrong, and lowers the chance of sampling correct answers that are in the minority. To counter this effect, we view the distribution of sampled answers as a probabilistic prediction of the correct answer. From this viewpoint the objective splits exactly as $\pass{1}=\tfrac12\brier+\tfrac12\sum_a q(a)^2$. .... 

---
# RELAY: Readout-Driven Early Stopping and Visual Relay for Multimodal Multi-Agent Reasoning 

**Authors**: Binjie Zhang, Jiahao Tang, Ling Xing, Alex Jinpeng Wang, Mike Zheng Shou  

**Link**: [PDF](https://arxiv.org/pdf/2611.37149)  

**Abstract**: Multi-agent collaboration has become an effective test-time paradigm for complex reasoning in vision-language models (VLMs), yet existing methods execute a fixed chain of agents on every input regardless of question difficulty. On easy multimodal questions, running additional agents causes overthinking and wastes tokens; on hard questions, passing unfinished flawed reasoning text across agents accumulates and propagates early visual errors. To overcome both limitations, we propose RELAY (Readout-Driven Early Stopping and Visual Relay), a simple, training-free early-stopping framework for multimodal multi-agent reasoning based on two core designs. First, we introduce Readout-Driven Early Stopping: while the initial agent is reasoning, we periodically read out its tentative answer and stop generation early once the prediction stabilizes with high confidence. Second, we design Context-Reset Visual Relay: when early readouts fail to stabilize with high confidence, we stop the initial agent early and reset the context by discarding its unfinished reasoning text. We then crop task-relevant image regions and pass only the visual information to a verification agent to re-evaluate the question in a clean context. Coupling these two designs saves tokens on easy questions and prevents error propagation on hard ones. Across MMStar, MathVista, and WeMath on Qwen3-VL-8B and 4B, RELAY improves accuracy by 3.1% and 3.4% over LatentMAS, reduces token cost by 24%-39%, and accelerates inference by 1.6x, while generalizing to text-based tasks without performance degradation. 

---
# The Resolution Blind Spot: How Proxy Metrics and LLM-as-a-Judge Mask Forgetting and Reject Pareto-Superior Models in Low-Resource 7B Fine-Tuning 

**Authors**: Yuyang Zhang, Baosong Fan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37140)  

**Abstract**: Practitioners adapting 7B-scale language models on consumer 8 GB GPUs routinely iterate through synthetic data generation, 4-bit QLoRA fine-tuning, and pairwise LLM-as-a-Judge evaluation. Through a forensic audit of a 10-checkpoint Chinese CS domain-adaptation pipeline (Qwen2.5-7B-Instruct) and a 24,170-chunk retrieval upgrade (bge-small to bge-large), we uncover a compound Resolution Blind Spot: (1) Open-ended proxies reward textbook style mimicry while masking statistically significant catastrophic forgetting on 1,359 uncontaminated objective CS/AI questions from C-Eval and CMMLU: all six chained r=8, effective-batch-1 adapters lose -2.43 to -3.75 percentage points (pp) vs. base (70.86% to 67.11%-68.43%, exact McNemar p <= 0.039; up to -12.3 pp on Computer Networks) and suffer up to -14.9 pp format-compliance drift. (2) Retraining fresh from base with r=16, effective batch 8, and a grounded LLM verification gate (2,794 verified pairs) completely eliminates forgetting (70.79% vs. base 70.86%, p=1.000; +2.87 pp over the deployed model, p=0.0084) and cuts prediction flips by 57% (230 to 99), yet a 144-item position-swapped LLM judge returns a 61:61 tie (p=1.000), causing rejection of the Pareto-superior model. (3) Exact binomial power analysis explains why: near model parity, position-flip rates climb from 11.8% to 21.5%, inflating the 80%-power MDE of N=144 to 13.1-13.7 pp (realistic +5 pp gains require N=983 prompts). (4) A parallel retrieval audit shows self-prefix testing falsely ranks bge-large -9.7 pp below bge-small, while 934 natural queries yield a null gap (p=0.5195) at 14.7x-15.9x compute cost. We release sft-audit, a lightweight CPU-only four-gate auditing toolkit. 

---
# Recall or Recheck? Evaluating Memory-Augmented Agents in Evolving Mobile Environments 

**Authors**: Qiyi Wang, Weigao Sun, Junpeng Zhao, Keda Li, Junhan Shi, Xiao Lin, Yiran Zhong, Zifeng Cheng, Zhiwei Jiang, Qing Gu, Steven Hoi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37136)  

**Abstract**: Long-term memory enables agents to retain past experience, yet existing evaluations largely treat accumulated memory as a self-contained source of truth. In an evolving mobile environment, however, historical records may disappear from the current application state while recent updates remain absent from memory. We introduce $R^2$-MobileMemory, an executable benchmark of 513 tasks across ten year-long bilingual mobile worlds that separates persistent memory formed earlier from the current application state, testing when agents should recall, recheck, or combine both sources. Across three agents and eight memory backends, persistent memory and device search are complementary, raising Qwen3.8-Max task success from 29.2\% without memory and 18.1\% without device search to 56.3\% when combined. Strong agents query memory on almost every task that needs earlier records, and most backends store over 90\% of those records, yet agents recover only about half of them even on the strongest backends. Task difficulty grows with the number of records a task requires rather than their age, and for strong agents most of this difficulty disappears once those records are provided. Simple dense retrieval performs on par with more costly LLM-based backends. Forming memory up to evaluation time helps tasks about the current state but hurts tasks that need earlier records, leaving overall success nearly unchanged. Together, these results show that memory-augmented agents depend not only on what memory retains, but also on deciding when to recall and on retrieving complete information from memory and an evolving environment. 

---
# EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization 

**Authors**: Haiyan Qin, Rui Wan, Jinchen Han, Shulin Zeng, Guohao Dai, Yu Wang, Wang Kang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37129)  

**Abstract**: Production inference frameworks such as vLLM and SGLang span models, devices, schedulers, and workloads. Their breadth creates a large, coupled optimization surface: retrieving editable fragments does not give a coding agent a coherent view of the complete execution path or a change's end-to-end effects. EngineTailor instead provides each model-device-workload target with a minimal but complete inference engine. It excludes unrelated serving functionality while retaining the target's complete execution and verification path. A Manager Agent turns measured bottlenecks into bounded tasks for fresh Worker Agents, while a protected acceptance plane admits only independently verified changes that pass correctness and clear a target-specific performance bar. Verified changes strengthen the current target engine, while reusable implementations and their applicability conditions accumulate in a shared substrate for re-qualification on later targets. We evaluate seven targets spanning autoregressive LLM, embodied VLA, and interactive world-model inference; four are edge-oriented. On a matched Qwen3-4B/SM100 BF16 task under the same agent configuration, EngineTailor obtains verified prefill gains after matching token-generation latency, whereas five direct SGLang attempts yield no admitted improvement. On Jetson AGX Orin, the accepted strict-BF16 Pi0.5 product reduces end-to-end action latency by 43.0% relative to PhyAI (190.3 versus 333.9 ms). On SM100, re-qualifying a fixed-contract graph boundary for Qwen raises concurrency-16 (c16) throughput from 3078.6 to 4654.8 tokens/s (51.2%). These results show that target-scoped engines can evolve without discarding reusable implementation knowledge. Source code and artifacts are available at this https URL. 

---
# Bottleneck strata for bounds on probabilities of causation from combined experimental and observational data 

**Authors**: Marek Deja  

**Link**: [PDF](https://arxiv.org/pdf/2611.37116)  

**Abstract**: Probabilities of causation, such as the probability that a treatment was necessary and sufficient for an outcome, are partially identified when experimental and observational data are combined, and pre-treatment covariates narrow the bounds when every stratum holds enough units of every design arm. The method learns a few strata with the information bottleneck, whose relevance variable is the outcome augmented with the design arm and the received treatment in a two-stage randomized preference design. Every stratifier that depends on pre-treatment covariates gives valid bounds, and a coarser stratifier gives bounds at least as wide. The width lost by a stratifier equals an expected gap between binding terms, the narrowest bounds of K strata follow from a finite search over pairs of terms, and the width lost is at most a constant times the square root of the conditional mutual information that the bottleneck minimizes. Binding terms selected on one fold and evaluated on the other give intervals without the drift of estimated maxima and minima. In a simulation study the population bounds contain the true probabilities in all 120,000 stratifier-replicate combinations. With three latent profiles the bottleneck strata attain 80% to 85% of the narrowing available from the full covariates at 1,500 units, also under a covariate structure that defeats outcome-blind clustering, and Euclidean clustering of the same fitted distributions gives the same widths. Intervals with selected terms cover each end of the identified set in 93.0% to 100% of the replicates, against 78.5% to 100% for plug-in intervals. 

---
# Bidirectional Across Items, Sequential Within IDs: Hierarchy-Preserving Masked Discrete Diffusion for Generative Recommendation 

**Authors**: Katherine Tieu, Dongqi Fu, Si Zhang, Hanqing Zeng, Chenglin Wei, Yinglong Xia, Hong Li, Jingrui He  

**Link**: [PDF](https://arxiv.org/pdf/2611.37093)  

**Abstract**: Generative recommendation represents items with hierarchical semantic IDs (SIDs) and casts next-item prediction as sequence generation. Autoregressive language models preserve the coarse-to-fine order imposed by residual quantization but apply the same causal factorization across the interaction sequence. Masked discrete diffusion enables bidirectional learning across items; however, independently masking SID components can expose a fine residual code while hiding its required coarse prefix. We introduce Hierarchy-Preserving Diffusion (HPD), a masked discrete diffusion language modeling formulation that separates two dependency levels: (1) Across SIDs, full self-attention captures relations across the interaction sequence. (2) Within each SID, prefix-independent masking restricts each corrupted sequence to an observed prefix followed by a masked suffix. HPD combines this corruption with a training pipeline that first optimizes new SID-token embeddings and output weights with a fixed backbone and then jointly optimizes all parameters. Catalog-constrained beam search decodes the target SID from coarse to fine. HPD requires no task-specific architectural changes. Across three domains, Industrial and Scientific, Office Products, and Baby Products, we compare Qwen3-8B/LLaDA-8B-Base and Qwen2.5-7B/Dream-7B-Base autoregressive/diffusion large language model (AR-LLM/dLLM) pairs. At the final checkpoint, HPD achieves higher Hit Rate and NDCG than its matched AR-LLM at every evaluated cutoff. In the 8B LLaDA comparison, HPD obtains the best or tied-best score across all 18 metric--domain combinations. Comparisons with standard MDLM and DiffGRM evaluate HPD against alternative masked discrete diffusion objectives. An ablation shows that the proposed HPD pipeline outperforms the SID-token-only variant on every metric for Dream-7B-Base on Industrial and Scientific and LLaDA-8B-Base on Baby Products. 

---
# EmbodiedMonitor: Can Embodied Agents Reliably Assess Their Own Performance? 

**Authors**: Xueyuan Yang, Yuxi Wang, Ruizhe Chen, Zhenliang Zhang, Yujia Peng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37053)  

**Abstract**: Appropriate trust in human-robot collaboration depends on embodied agents' ability to assess their own performance accurately and communicate uncertainty reliably. The dynamic nature of embodied tasks and the uncertainty of execution outcomes require self-assessment throughout the entire execution process: agents must continually judge current progress, recognize the effects of individual actions, and update their expectations of the final outcome accordingly. We introduce EmbodiedMonitor, a benchmark for self-monitoring before, during, and after task execution. The benchmark spans 39 high-fidelity indoor scenes, 152 object categories, and 41,321 task instances across four levels, incorporating controlled perturbations such as action failures and state disruptions. Along the same execution trajectory, the benchmark precisely aligns four core types of self-assessment across the pre-execution, online, and post-execution stages (current-progress judgments, process-change judgments, final-outcome forecasts, and post-execution retrospective assessments) with the underlying environmental ground truth, jointly evaluating judgment accuracy and confidence calibration. Closed-loop evaluation of eight widely used multimodal models reveals that, while current frontier models exhibit some self-assessment capabilities, progress overestimation, overconfidence, false progress reports, and missed regressions remain widespread. These findings indicate that current models cannot yet support reliable trust calibration in human-robot collaboration. EmbodiedMonitor provides a standardized benchmark and empirical evidence for systematically diagnosing the reliability limits of embodied self-assessment and advancing reliable self-monitoring methods. 

---
# ICL-R: Reconstructing the Computational Effects of Demonstrations for Implicit Multimodal In-Context Learning 

**Authors**: Shi Qiu, Ziwei Yan, Yunkai Dang, Hongguang Zhang, Wenbin Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37031)  

**Abstract**: Multimodal in-context learning (ICL) enables multimodal large language models (MLLMs) to adapt to downstream tasks through interleaved image and text demonstrations. However, retaining these demonstrations not only increases the sequence length and latency at inference time but also makes predictions sensitive to how demonstrations are selected and presented. Although existing implicit ICL methods approximate demonstration effects through representation shifts or attention routing, they still suffer from coarse or partial reconstruction of these effects. To address these limitations, we first decompose the change in attention output caused by demonstrations into the attention routing shift, the value shift, their interaction, and information contributed directly by demonstration tokens. Based on this decomposition, we propose In-Context Learning via Reconstruction (ICL-R), a lightweight framework for jointly reconstructing these computational effects. Aiming at incomplete reconstruction under demonstration removal, we propose mass-restoring joint attention-value calibration which jointly calibrates attention routing and value representations while rescaling the attention output. To further extend supervision beyond isolated state matching, we introduce a Riemannian state transition objective that aligns both incoming states and the transitions induced by attention. Extensive experiments across multiple MLLMs and benchmarks show that ICL-R improves performance while maintaining an inference cost close to that of standard zero-shot inference. 

---
# A Mutual Information Perspective on Combining Sample-Wise and Feature-Wise Contrastive Learning 

**Authors**: Mahdi Beitollahi, Mehdi Setayesh, Mohammad Hossein Moslemi, Hongliang Li, Zhitang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37018)  

**Abstract**: Contrastive representation learning typically contrasts corresponding samples across two views, as in InfoNCE. However, the mutual information bound of sample-wise InfoNCE is limited by the number of negative samples and does not explicitly discourage redundancy across features. To address these issues, we study sample-wise and feature-wise contrastive learning through a common mutual information formulation to understand how to combine them. Our analysis of the feature axis reveals an additional penalty arising from the dependence and non-exchangeability of feature channels and motivates feature standardization before contrastive matching. The two objectives are complementary: the sample-wise objective distinguishes inputs, while the feature-wise objective promotes informative, non-redundant features. We prove that the mutual information captured along either axis lower-bounds the mutual information between the full embedding matrices, providing a principled basis for combining the two objectives. Our extensive experiments across image representation learning and cross-modal retrieval demonstrate that the combined objective improves over either objective alone and outperforms existing self-supervised learning methods in frozen-representation evaluations. 

---
# Towards Hyper Agents for Long-Horizon Computer Use: Harness Mechanisms in openJiuwen 

**Authors**: Tao Yu, Xinyu Zhang, Kwangyang Chia, Zhiwen Huang, Xiaoneng Xiang, Yangkai Ding, Ruifeng Shi, Zheng Wang, Bingzheng Gan, Lan Hu, Tuo Xu, Hongbo Wang, Qi Ye, Xuefeng Jin, Zhangchun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36988)  

**Abstract**: Computer-use agents operate real desktop applications through the screen, and a single task can take dozens of steps across several applications. Over such long horizons, three challenges recur: state and context drift, as screenshots crowd out the instruction and the progress that matters most never appears on screen; a knowledge gap, as the agent starts from a wrong picture of the installed software, the named resources and whether the task can be done at all; and error accumulation, as GUI outcomes are only partly observable and an uncaught error becomes the starting state of every later step. We propose a set of harness mechanisms that address these challenges around one fixed general model, with no training and no extra model calls in the main loop. State and Context Management keeps task-wide facts in fixed positions, bounds the screenshots in view and tracks for the model the budget, unsaved work and repeated failures it cannot see. Probing Before Acting checks the task against the machine in a read-only pass before the first action and ends a task as infeasible only with evidence. Verifying After Acting makes every desktop action report what it actually did, with an explicit mark and a fresh capture of its window. Implemented on openJiuwen's agent-core and evaluated on OSWorld-Verified, the harness achieves 93.5%, 3.3 percentage points above the strongest leaderboard entry and 10.1 percentage points above Anthropic's own agent for the same model, and removing any one mechanism lowers accuracy or raises cost. 

---
# Agree to Disagree: Multimodal Autonomous Negotiation and Calibration for Entity Representation Learning 

**Authors**: Chenyi Xiong, Yan Zhang, Yueluan Huang, Lu Wang, Kui Xiao, Wenxin Huang, Zhifei Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36986)  

**Abstract**: Learning high-quality multimodal entity representations is essential for advancing reasoning tasks such as multimodal knowledge graph completion (MMKGC). However, rigid alignment in existing fusion strategies can bias representations toward a dominant anchor modality, weakening fine-grained complementary cues and propagating noisy signals into relational reasoning. To address these limitations, we propose MANoR, a Multimodal Autonomous Negotiation framework for calibrated Representation learning. MANoR treats modalities as autonomous semantic agents that negotiate before fusion. Specifically, MANoR preserves modality-specific semantics through centroid-guided subspace contraction, which reduces unstable centroid-relative dispersion while retaining entity-level residual semantics. On this stabilized basis, negotiated attention enables selective cross-modal interaction without collapsing modality boundaries. As modalities can still differ in reliability after interaction, uncertainty calibrated fusion estimates dimension-level aleatoric uncertainty and modality-level reliability to compute relation-aware fusion weights. In this way, MANoR couples modality autonomy, selective interaction, and calibrated integration within a unified representation learning framework. Experiments on MKG-W, MKG-Y, TIVA, and KVC16K show that MANoR consistently outperforms strong MMKGC baselines, achieving a relative Hits@1 gain of up to 17.72% on KVC16K. Our code can be found at this https URL. 

---
# Par for the Proof: Agentic Compression of Lean 4 Proofs under Exact Compiler Feedback 

**Authors**: Supreeth Rao, Anirudh Gupta, Ajay Kumar Nair, Manan Tayal  

**Link**: [PDF](https://arxiv.org/pdf/2611.36985)  

**Abstract**: We describe our closed-track entry to the Lean Refactor Arena, where Lean 4 proofs must be rewritten to be shorter (fewer tokens) and cheaper to check (fewer heartbeats) while still compiling on every listed toolchain, for at most \$3 of API spend per problem. We treat the task as a search against an exact, compiler-defined cost. A frontier model (gpt-6.1-sol) proposes proofs. A Lean metaprogram inserted into the target file measures each candidate as the competition does, at the cost of elaborating one declaration, and the best candidate so far is replaced only by one with a strictly higher three-axis score. A deterministic Lean optimizer then polishes the winner with verified local rewrites, and a reproduction of the competition scorer judges it. On the 60-problem final benchmark, our submission scores a combined 87.88 on the arena (length -80.2%, heartbeats -83.4%, all 67 cross-toolchain checks passed), at \$2.83 per problem on average and \$2.97 at most. The score tracked the number of verified evaluations the budget bought: a cheaper model per turn, a session policy that spends the whole allowance, and half-price Flex tokens each raised it, while more information, more structure, or forced diversity did not. 

---
# Which World-Model Errors Matter for Training Language Agents? 

**Authors**: Yuchen Mao, Zhihao Wen, Yiwen Zhao, Sijie Dong, Yimin Wang, Pan Wang, Hang Wang, Yitong Lin, Yihao Hu, Jiang-Ming Yang, Wei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36982)  

**Abstract**: Language agents can practice in text world models instead of slow real environments, but simulated feedback is often wrong, and checking it by execution gives up the savings. Which errors are worth checking? Not necessarily the likeliest mislabels. Group-relative learners such as GRPO score each attempt against its peers, so errors differ sharply in how much they change the learning signal. In WebShop, executable and simulated feedback prove complementary. After a short executable warm-up, mixing them ends above either alone, while executing 40% fewer groups than executable training. Replay shows that simulator errors are common, nearly always distort advantages, and are mostly false successes. A group's reward structure, more than predictor accuracy, decides which checks change advantages most. These findings yield advantage-change querying, which spends scarce execution on the groups whose advantages a CPU classifier expects to change most. Continuing a world-model-trained policy with a quarter of groups checked, it gains 7.5 points of strict success over random checks. It also outperforms heuristic and error-based checks, improves other learners, and its selections transfer to frozen ALFWorld rollouts. World models should therefore be judged by which errors reach the learner, not by label accuracy alone. 

---
# Lightweight Tool Probing: Showing LLM Agents What Their Tools Return 

**Authors**: Yuchen Mao, Zhihao Wen, Yiwen Zhao, Sijie Dong, Yuanyuan Shi, Yimin Wang, Pan Wang, Hang Wang, Yitong Lin, Yihao Hu, Jiang-Ming Yang, Wei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36974)  

**Abstract**: Tool documentation tells an agent how to call a tool, but only calling it shows what it returns. Multi-turn function calling runs on exactly this missing knowledge. Arguments must match the formats a tool expects, and identifiers returned by one call must feed the next. Existing remedies either keep the agent reading, rewriting the documentation into better text about the tool, or keep it paying, rediscovering tool behavior inside every task; and task success alone cannot show whether such guidance helps. We introduce Lightweight Tool Probing (LTP): before any task, a model probes a toolset once in an isolated sandbox and keeps the raw responses it observed in a frozen evidence bank; during a task, it retrieves at most three short response excerpts per step, while identifiers still come from the live environment. LTP needs no gold solutions, no task feedback, and no parameter updates. To locate where the evidence helps, we also introduce execution diagnostics that score how much of a task's requirements an execution covers. On BFCL, LTP lifts DeepSeek-V4-Flash from 41.75% to 49.75% at 1.09 times the tokens of plain tool calling, outperforming all five baselines, the strongest of which need at least twice the tokens. The gain travels to GLM-5.3 and Qwen3.5-397B, and to ACEBench, AppWorld, and WorkBench. It is interpretable. The tasks LTP rescues gain argument-constraint coverage. Even its trajectories are better training data. They beat plain trajectories for all four student models, by up to 10.75 points. Showing an agent what its tools actually return is a cheap complement to telling it how to call them. 

---
# Evolving Pixel-Based Game Agent: Generalizable Strategy Learning from Open-World Exploration 

**Authors**: Xinyu Liu, Chenwei Tang, Zizhou Wang, Jiawei Du, Liangli Zhen, Jiancheng Lv  

**Link**: [PDF](https://arxiv.org/pdf/2611.36945)  

**Abstract**: Enabling agents to autonomously master complex, open-ended environments with minimal human preparation is a critical step toward general-purpose agents. However, existing approaches often rely on labor-intensive task-specific priors, e.g., manually annotating interactive elements, predefining action spaces, or engineering rewards and workflows, which become brittle as game rules, units, or UI evolve over time, especially in strategy games with large, dynamic state spaces. To eliminate this dependency, we propose the Evolving Pixel-Based Game Agent (EPGA), a framework that enables autonomous learning in complex, open-ended strategy games directly from raw pixels. EPGA continuously builds and updates its understanding of the game by discovering interactive elements, maintaining contextual and experiential memory, tracking long-horizon game progress, and adaptively refining its action strategy. These capabilities are realized through four synergistic components: structured memory for contextual recall and experience generalization, con- tinual object discovery for identifying novel interactive elements, confidence-guided action updating for balancing exploration and exploitation, and game-process tracking for phase-aware planning over extended horizons. Experiments on two challenging strategy games, i.e., Slay the Spire and Civilization V, demonstrate that EPGA consistently outperforms strong baselines that rely on manually curated task-specific priors, achieving a top in-game score of 109 in Slay the Spire, while maintaining an execution- responsive rate above 98.73%. Moreover, EPGA exhibits robust adaptation to unseen games and sustained learning in non- stationary environments, demonstrating its potential as a scalable paradigm for long-horizon autonomous agents. 

---
# G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning 

**Authors**: Jue Hou, Chengyi Yang, Renxu Bao, Zhishang Xiang, Junnan Zhu, Delai Qiu, Yining Wang, Shengping Liu, Jinsong Su  

**Link**: [PDF](https://arxiv.org/pdf/2611.36935)  

**Abstract**: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place and retrieved to guide subsequent policy learning, letting skills and the policy co-evolve. Experiments on ALFWorld and WebShop across two model families show that G-Skill outperforms existing skill-based baselines and improves diverse reinforcement learning methods, while ablations and analyses support its cross-trajectory path recombination and fine-grained local refinement. Code is available at this https URL. 

---
# Aynaz: Offline, Document-Grounded Explanations of Words and Figures with Small Local Language Models 

**Authors**: Azharul Islam  

**Link**: [PDF](https://arxiv.org/pdf/2611.36934)  

**Abstract**: Readers of technical documents often meet words whose meaning depends on the field (kernel, moment or resistance mean different things in a physics paper, a statistics paper and a clinical study) and figures that are hard to read. A common alternative is to upload the document to a cloud chat assistant, at the cost of network access, usage quota and, for confidential documents, privacy. We present Aynaz, a free desktop reader that explains a selected word the way the surrounding document uses it, with a meaning, an example and a small diagram, and explains a figure the reader draws a box around. Everything runs locally: Qwen3-4B for text and Qwen3-VL-4B for figures, both 4-bit (Q4_K_M) quantised and served by this http URL, with a compact context packet, BM25 retrieval and schema-constrained decoding. On 131 cases built around words with several meanings across 8 fields, scored by a larger model, Aynaz picks the document's sense in 91 of 93 polysemous cases (97.8%, 95% CI [92.5, 99.4]); its first words appear after a median of 249 ms and the full answer after 1018 ms on one consumer GPU. All 28 figure explanations were judged correct in context (95% CI lower bound 87.9%). In two evaluation runs the answers were identical, while the judge's verdicts moved in 24 of 131 cases when its server configuration changed. 

---
# ESEA: Error-Aware Sparse Expert Allocation for Efficient Diffusion MoE Inference 

**Authors**: Jing Xu, Jiateng Wei, Chenqian Yan, Songwei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36930)  

**Abstract**: Mixture-of-Experts (MoE) has emerged as a promising paradigm for scaling diffusion models, yet activating a fixed number of experts for all tokens leaves computational redundancy. Existing expert skipping methods mainly target LLMs and overlook the iterative denoising nature of diffusion models, leading to degraded generation quality when directly applied to diffusion MoE models. We analyze the underlying error mechanisms and identify three insights: (i) approximation error depends on expert similarity; (ii) local errors exhibit timestep-layer heterogeneity and cross-prompt consistency; (iii) the impacts of local errors on global error vary across timesteps. Based on these insights, we propose ESEA (Error-Aware Sparse Expert Allocation), a training-free method for diffusion MoE inference. ESEA first adjusts routing weights based on expert similarity to reduce approximation error, then weights calibrated 3D local errors tensor to reflect their timestep-dependent impacts on global error. Finally, dynamic programming minimizes the weighted local error, jointly allocating experts across timesteps and layers under a fixed total expert budget. The routing weight adjustment strategy and expert allocation are determined offline, introducing negligible overhead during inference. Extensive experiments on HunyuanImage-3.0-Instruct, its distilled variant, and LingBot-Video demonstrate that ESEA achieves the best performance among the compared methods under the same expert budget. 

---
# HBFresh: Selective Refresh Management for LLM Inference on High-Bandwidth Flash 

**Authors**: Yuanwu Zhu, Yanpeng Hu, Jingwei Sun, Guangzhong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2611.36929)  

**Abstract**: High-bandwidth flash (HBF) is an emerging NAND-based memory technology that expands memory capacity next to the GPU for LLM inference. HBF holds model weights, which are written once and read many times, yet repeated reads accumulate read disturb and force refresh writes that consume program/erase endurance. Whole-block refresh rewrites still-healthy pages. Selective refresh rewrites fewer pages but leaves partially valid blocks that complicate later garbage collection (GC). Our simulation of single-level-cell (SLC) read disturb with real model weights shows that a block serves a median of 4.2x the one-million-read interval of baseline whole-block refresh before its first page needs refresh. Therefore, the refresh of healthy pages can be deferred. We present HBFresh, which uses a Markov model of per-page placement and read-disturb history to forecast future free-space demand, and jointly decides where refreshed data is placed and when GC is triggered. Simulations driven by LLM inference workloads show that HBFresh uses 18.75%-60.6% fewer page programs than the best static GC threshold at each occupancy and, at the lowest tested occupancy, lowers the worst-case inference latency from 73 ms to 17 ms. 

---
# AutoPersona: Continuous Personalization Injection for Long-Horizon Tasks 

**Authors**: Qijia Zhuang, Zihan Shen, Rui Liu, Yuxiang Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.36908)  

**Abstract**: Personal assistant agents increasingly perform long-horizon tasks that require planning and tool use across multiple stages. Personalization is essential for understanding user needs and providing continued assistance. Existing memory systems primarily support the storage, retrieval, and updating of historical information. However, supplying historical context alone does not ensure that relevant preferences remain effective throughout a task chain, while processing memory sequentially before each subtask adds latency. We introduce AutoPersona, a continuous personalization injection framework for long-horizon tasks. AutoPersona organizes task state and user preferences into Workspace Memory and Persona Memory, and separates personalized memory use from general task execution. A main agent plans and executes an ordered task chain, while a dedicated PersonaAgent retrieves relevant memories and converts them into personalized conditions and guidance injected before each subtask. Supervised fine-tuning and reinforcement learning train PersonaAgent to select and summarize task-relevant information. An asynchronous collaboration mechanism prepares guidance for subsequent subtasks while the main agent executes the current one, overlapping memory processing with task execution. Experiments on VitaBench 2.0, Pi-Bench, and Persona2Web show improvements in personalized task accuracy and execution speed. 

---
# Paper2Skill: Compiling Jailbreak Research into Reusable and Evidence-Grounded Evaluation Skills 

**Authors**: Haoran Wu, Guan Wang, Xikang Yang, Wenjie Xiao, Fan Yang, Yong Peng  

**Link**: [PDF](https://arxiv.org/pdf/2611.36904)  

**Abstract**: We introduce Paper2Skill, a framework for converting jailbreak research into reusable evaluation Skills through evidence-grounded compilation. Integrating published methods into automated evaluation requires substantial manual effort to recover attack mechanisms, applicability conditions, and interaction strategies from heterogeneous descriptions. Paper2Skill extracts an attack-chain IR, deterministically compiles it into standardized Skill packages, and uses a shared pipeline to instantiate and evaluate behavior-specific cases. Experiments cover 30 Skills, 12 source-information conditions, method reproduction, and a component comparison. Across six methods and 1,960 planned case-target evaluations, the pooled planned-case attack success rate (ASR) is 76.02%, with 89.85% definite-judgment coverage. The paper-weighted mean ASR is 72.65%, close to the source-study mean of 72.86%. Differences from the corresponding source-study rates range from -34.00 to +37.50 percentage points across methods. Skill construction averages approximately 33,166 tokens per paper, indicating a relatively low token burden for method-asset construction. The full conversion path attains a method-fidelity score of 87.94 in the descriptive component comparison. Under the task criterion, the planned-case success rate is 60.56% for head/middle/tail excerpts and 33.33% for prefix excerpts. These results support the use of structured compilation and evidence constraints to convert research knowledge into reusable red-team evaluation assets. 

---
# Implicit Relation Linking for Question Answering over Knowledge Graph 

**Authors**: Yao Zhao, Jiacheng Huang, Wei Hu, Qijin Chen, Xiaoxia Qiu, Chengfu Huo, Weijun Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.36897)  

**Abstract**: Relation linking (RL) is a vital module in knowledge-based question answering (KBQA) systems. It aims to link the relations expressed in natural language (NL) to the corresponding ones in knowledge graph (KG). Existing methods mainly rely on the textual similarities between NL and KG to build relation links. Due to the ambiguity of NL and the incompleteness of KG, many relations in NL are implicitly expressed, and may not link to a single relation in KG, which challenges the current methods. In this paper, we propose an implicit RL method called ImRL, which links relation phrases in NL to relation paths in KG. To find proper relation paths, we propose a novel path ranking model that aligns not only textual information in the word embedding space but also structural information in the KG embedding space between relation phrases in NL and relation paths in KG. Besides, we leverage a gated mechanism with attention to inject prior knowledge from external paraphrase dictionaries to address the relation phrases with vague meaning. Our experiments on two benchmark and a newly-created datasets show that ImRL significantly outperforms several state-of-the-art methods, especially for implicit RL. 

---
# MAS4BE: An LLM-Driven Multi-Agent Sandbox for B2B Ecosystem Simulation 

**Authors**: Zeyu Wang, Yao Zhao, Tengyue Ma  

**Link**: [PDF](https://arxiv.org/pdf/2611.36894)  

**Abstract**: B2B e-commerce platforms sell services such as paid memberships and advertising to large merchant populations, making the allocation of limited sales resources a central planning problem. Existing approaches typically rank merchants by predicted purchase propensity to prioritize outreach. Although effective at merchant ranking, these models learn only static associations from historically observed sales actions; they struggle to capture the state evolution and interaction processes underlying purchase propensity, let alone simulate the outcomes of alternative resource allocations before execution.
To address these limitations, we present MAS4BE, an LLM-driven multi-agent sandbox that recasts B2B resource allocation as ecosystem simulation. It transforms longitudinal operational logs into an executable environment in which stateful customer and sales agents co-evolve through repeated interactions, linking individual decisions to population dynamics. This design makes population trajectories traceable, enables interpretable, model-based what-if analysis of alternative resource allocations, and generates transferable population signals for downstream tasks.
MAS4BE has been deployed for daily decision support in a real B2B sales environment. Results from offline experiments and a randomized online A/B test show that it faithfully reproduces daily conversion trajectories, responds coherently to contact-budget interventions, and generates population signals that improve the mean AUC-ROC of downstream prediction models. These results demonstrate MAS4BE's cross-product generalization, ability to explore resource allocations under controlled interventions, and downstream utility. 

---
# WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs 

**Authors**: Zedong Liu, Xinyang Ma, Man Liu, Bing Lu, Chen Yuhan, Dingwen Tao, Guangming Tan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36893)  

**Abstract**: A new generation of hybrid linear-attention models replaces much of the growing KV cache with fixed-size recurrent states. Yet agent serving must retain many of these states as checkpoints for prefix reuse across turns and branches, creating substantial GPU-memory pressure and costly prefix recomputation under load. We present WEAVE, a training-free approach that encodes state changes from a shared anchor and efficiently constructs these compact representations from the model's native updates. WEAVE combines shared-anchor residuals, recurrence-driven encoding from native model updates, and periodic compaction with fused GPU kernels for efficient online serving. We evaluate WEAVE on Qwen3.5-35B-A3B and Kimi-Linear-48B across reasoning, long-context, and agentic workloads. WEAVE compresses recurrent checkpoints by up to 4.26x while maintaining task quality and outperforming INT8 and INT4 quantization on all six benchmarks. Integrated into vLLM's native prefix-cache path, the reduced state footprint lowers prefix eviction and recomputation under memory pressure, yielding up to 6.96x lower TTFT and 3.14x higher token goodput under SLO constraints. 

---
# Optimal recovery from moments and polynomial-time density estimation for Gaussian location mixtures 

**Authors**: Do Ngoc Tuan, Dao Quang Hiep  

**Link**: [PDF](https://arxiv.org/pdf/2611.36890)  

**Abstract**: We study Gaussian location mixtures with a common spherical covariance from two sides: how accurately a Gaussian convolution can be recovered from finitely many moments of its mixing law, and at what cost the mixture can be learned from samples. Under an exponential tail budget of scale $s$, Hermite truncation diverges uniformly for $s>1$. We show that the minimax total variation error of recovery from moments through degree $N$ has exponential base $\sqrt{s/(s+2)}$ whenever the dimension is $o(N)$, and we determine its exact order on the line. For mixtures of $k$ components with arbitrary means and weights, we give an improper learner with sample and arithmetic cost polynomial in the dimension, $k$ and the inverse accuracy, in the real-number model and in the bit model. The best previous bound without separation was quasi-polynomial. The learner combines a cover whose radius depends on the component weight, which gives every cell a leakage profile of constant variance, with a conformal summation of the local Hermite series from low-rank moment estimates. 

---
# DSArena: Evaluating LLMs as Data Science Agents through Human Preferences 

**Authors**: Maojun Sun, Jian Huang, Ruijian Han, Yancheng Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36888)  

**Abstract**: Large language model (LLM)-based data science agents show strong potential for automating end-to-end analytical workflows, yet evaluating their performance remains challenging because real-world problems are open-ended and rarely have a single correct solution. Existing benchmarks rely largely on rule-based checks or LLM judges, capturing only a partial view of what users value. We introduce DSArena, an online platform for evaluating LLMs as data science agents through human preferences. Users submit their own tasks and datasets and compare two complete analyses in randomized A/B positions, with model identities hidden until voting. Applying Bradley--Terry estimation to 2,038 votes from 779 users across 12 LLMs, we find that Claude Opus 5 leads the leaderboard, followed by GPT-5.6 Sol and DeepSeek V4.1 Flash. Analyzing both subjective voting reasons and objective execution and report features shows that users most often cite completeness, while longer runtimes and more figures and tables consistently increase the odds of preference. Comparing human votes with three LLM judges on 500 sampled pairs reveals clear differences: humans select reports with more figures and pages 13.0% and 11.3% more often than the judge mean, respectively, whereas LLM judges more often favor more tool calls and generated files and emphasize validation, numerical consistency, and statistical support. These findings clarify human-AI evaluation gaps and provide preference data for reward modeling and agent training. 

---
# WorldOcc: A Real-Time Occupancy Simulator Towards Closed-Loop Evaluation with Diverse and Learnable Traffic Behaviors 

**Authors**: Cong Feng, Jiakai Wang, Haozheng Wang, Pu Feng, Xuesong Bai, Hui He, Xianglong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36881)  

**Abstract**: Closed-loop simulation for autonomous driving has garnered widespread attention in recent years, yet, to our knowledge, no occupancy simulator is at once real-time, high-fidelity, long-horizon, and able to exercise diverse, learnable traffic. This shortfall stems largely from the prevailing practice of building occupancy simulators on a learned world model, which entangles scene evolution with the decision making of traffic participants (i.e., actors). We therefore rethink whether an occupancy simulator must rely on a learned world model, and propose WorldOcc, an occupancy simulator that is fast, faithful, and sustained over long rollouts, without a learned world model. At its core is a policy-scene disentangled architecture that models the scene transition and the actor policy independently, so each serves its own end, the transition for fidelity and the policy for diversity and flexibility. For high fidelity over a long horizon, we design an error-bounded rigid-operator transition, Ego Warp-Recenter and Actor Erase-Print, that reconstructs each occupancy state from its same-time recorded reference rather than recursively forecasting voxel labels. For diverse traffic behaviors, we tailor a plug-and-play actor policy network that learns and deploys behaviors, from normal to adversarial, effectively inside the simulator. WorldOcc's ego transition runs at about 1270 FPS on an RTX 4090 GPU with pooled IoU 75.6% over 16 s (the log-replay ceiling is 100%). Beyond simulation, we introduce WorldOcc-Bench, to our knowledge the first closed-loop benchmark for occupancy planners with diverse traffic, benchmarking six recent planner families. WorldOcc not only reveals the vulnerability of occupancy planners under closed-loop conditions with diverse traffic, but also shows potential as an effective post-training environment. 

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
# A2Optimizer: Accelerating Time-to-Efficiency of LLM Serving with Agents 

**Authors**: Taekwon Lee, Kyoungho Jeun, Hyeseong Kim, Jiin Kim, Gunho Park, Byeongjun Shin, Seungjun Lee, Wontak Ryu, Seunghyun Lee, Deukwoong Woo, Woong Park, Minyoung Kim, Baeseong Park, Dongsoo Lee, Minsoo Rhu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36831)  

**Abstract**: Serving large language models (LLMs) efficiently is a recurring, time-critical optimization problem: each new model, hardware platform, and workload reopens the search for the serving configuration and code that maximize tokens per GPU under a latency objective. We call the time this search takes to reach a competitive operating point the time-to-efficiency of a deployment. The search is increasingly delegated to AI coding agents, yet writing code is no longer what limits time-to-efficiency. Every optimization candidate must be benchmarked end to end on GPUs that could otherwise serve traffic, and new candidates for coding agents cannot start until these benchmarks finish. This paper presents A2Optimizer, an Agentic AI based serving-stack Optimizer that shortens time-to-efficiency by removing most of this GPU benchmarking from the optimization loop. A2Optimizer couples coding agents with A2Sim, our performance simulator, which serves as a surrogate for the target LLM serving infrastructure. Most candidates are thus evaluated in simulation on CPUs, and GPUs are needed mainly for validation, which lets A2Optimizer substantially reduce time-to-efficiency compared with a baseline agent loop for optimizing LLM serving. 

---
# Scout: A Game-Based Framework for Teaching Token, Energy, and Water Awareness in AI-Assisted Programming 

**Authors**: Abdur R. Shahid, Ahmed Imteaj  

**Link**: [PDF](https://arxiv.org/pdf/2611.36822)  

**Abstract**: Programming is the largest and one of the most token-intensive uses of coding assistants, yet their interfaces conceal the tokens, energy, and water behind each request, and introductory courses do not teach this cost. Resource-awareness instruction must make these requirements understandable without discouraging productive help-seeking. This paper develops Scout, a game-based instructional framework that connects programming practice with the interpretation of resource demand. A design synthesis of self-regulated learning, formative feedback, and conjecture mapping yields six instructional principles. A formal scenario model represents complete interaction histories, separates energy from water, and preserves incomplete information. Analytical cases, based on declared teaching assumptions, establish conditions under which workflow rankings reverse, equal-energy alternatives differ in attributed water, and incomplete histories prevent defensible comparisons. A working prototype, played in one supervised sitting of an introductory programming course, implements ten missions with resource briefings, a graduated coach, five comparison challenges, evidence-labelled records, GPU-metered and token-accounted requests to a local open-weight model, and resource and control conditions. The contributions are a design rationale, a tested scenario model, an instrumented prototype, and a construct-aligned validation strategy. Empirical effectiveness remains to be established through expert appraisal and student studies. 

---
# UMR: A Lean-Style Language for Representation and Structural Verification of Organic Reaction Mechanisms 

**Authors**: Sirui Shao, Haichuan Tan, Tao Huang, Bowen Gao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36803)  

**Abstract**: Explaining an organic reaction requires an account of how electron movements connect the reactants to the product under the stated conditions. A large language model can give a coherent account of how a known product forms even when the proposed electron movements fail to connect the intermediates it lists. Checking the product alone can miss such a spurious mechanism. We introduce Unified Mechanism Representation (UMR), an executable language in which polar, radical, pericyclic and organometallic processes share a state and event representation. The model proposes electron movements on the current Lewis structure, and the executor uses them to reconstruct the next state. The executor can independently verify the program by replaying it from the initial state and checking electron and material balance at each step. If a check fails, the executor identifies where and why, so the model can revise the path from the preceding intermediate. We find that UMR substantially improves GPT-6.2 Astra's ability to infer basic reaction mechanisms. We compared two ways of solving the 319 known-product problems in FukuyamaBench, giving the model the same substrates, products and conditions in both settings. When the model submitted intermediates directly, it matched every reference structural checkpoint in order on 62 problems (19.4%). With UMR and its executor, it did so on 83 (26.0%). Of the net gain of 21 problems, 14 came from the introductory set, five from the graduate-level set and two from the research-laboratory set. 

---
# Self-Regression-Test: Persistent Behavioral Contracts for Skill-Evolving Agents 

**Authors**: Xinjian Yi, Rui Qian, Xutao Mao, Yingbo Zhou, Boxue Yang, Junming Liu, Jiulin Cai, Zhisheng Chen, Jingyu Sun, Yu Li, Yuhe Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36802)  

**Abstract**: Self-evolving agents rewrite reusable skills to adapt, but edits can silently break behaviors that other tasks depend on. Aggregate safeguards such as regularization and replay do not identify the behaviors at risk. Self-Regression-Test (SRT) gives each skill a versioned regression suite as a partial contract. A synthesizer turns past trajectories into outcome, trace, and negative predicates with severity labels. Predicates run on cached inputs, and semantic outcomes use a five-vote LLM judge checked in an independent audit. An executor checks each proposed edit against the suite, and a controller uses the verdicts to commit, attempt bounded repair, or roll back the edit. SRT refreshes the suite periodically and leaves policy weights and the upstream evolution operator untouched. Across four operators and three benchmarks, SRT improves retained accuracy by 8.3-11.4 points at a 0.8-1.5-point adaptation cost, with paired confidence intervals excluding zero in all twelve cells. Default overhead is about 14%. A six-cell matched-budget comparison separates this gain from rejection alone and extra computation. In a 2-by-2 study, persistent tests lower erosion by 1.6 points compared with regenerating tests at the same verifier budget and with the same repair loop. A 600-update independent audit reaches F1 0.90, and 150 naturally proposed updates yield F1 0.85. Hidden paraphrases pass at 90.3% versus 71.0% for snapshot exact match. The contract certifies behavior only on inputs its predicates deterministically cover. LLM judge errors are measured empirically, and per-skill contracts do not compose across simultaneous multi-skill refactorings. 

---
# Language-Action Decoupling: Speech as a Weak Proxy for Action in LLM Hierarchies 

**Authors**: Sunny Zhang, Francesco Febbo, Harshit Saini  

**Link**: [PDF](https://arxiv.org/pdf/2611.36778)  

**Abstract**: LLM simulations of organizations are often read through their transcripts. We ask whether a manager agent's reviews reveal the consequences of its resource decisions. In a simulated trading firm run on a single model, Llama-3.3-70B-Instruct, a founder sets competitive pressure, a manager reviews two ranked traders, and two incentive regimes give simulator ground truth for signal withholding and position misreporting. When the manager also divides a fixed capital pot (Setup B), its language and its allocations come apart. Explicit capital-threat phrases appear in 0.3% of its messages and stay below 1% at every pressure level. Its mean allocation gap, out of a pot of 2.0, is 0.55 under directives without rank consequences and 0.85 when consequences are attached, a difference of 0.302 (95% CI [0.155, 0.435]). The response peaks at an intermediate pressure level and is weaker when that level is excluded. In the 21% of reviews where both tone and capital movement have a direction, the two tend to agree, so the risk is understatement rather than deception: a monitor reading only for explicit pressure could miss consequential differences in resources. Monitoring agents that control resources should therefore track allocations alongside messages. 

---
# Crowded at the Frontier: Model Advantage and Herding among LLM Agents in the Minority Game 

**Authors**: Zan-Kai Chong, Alan Yi-Lun Khor, Nur Alysha Ismady  

**Link**: [PDF](https://arxiv.org/pdf/2611.36764)  

**Abstract**: As LLM agents compete for shared, finite resources, what is the value of the best model when many competitors have it too? We study this in the Minority Game, where agents win by choosing the less crowded side and predictability is penalised. We build mixed populations of frontier and secondary LLM agents and sweep the frontier share $f=k/N$, hypothesising an advantage for rare frontier agents that falls beyond a critical share $f^{*}$. Two analytical benchmarks, where frontier agents herd or share the minority side, give the same closed-form threshold $f^{*}=2\epsilon/(2\epsilon+2q-1)$ in terms of secondary exploitability $\epsilon$ and frontier reliability $q$, but disagree beyond it: herding predicts a reversal, where frontier agents lose to secondaries, while sharing predicts a positive edge of $2\epsilon/f$. A private-randomness ablation tests whether lowering frontier-agent correlation restores the advantage; benchmarks show randomisation tuned to the share converts herding into sharing. A pilot with 11 agents, Gemini 3.1 Pro vs Gemini 3.1 Flash-Lite, finds a small, noisy gain for a lone frontier agent, none at shares 0.18 and 0.27, and a reversal at 0.55. The advantage vanishes near 0.13, close to the predicted 0.14 (95% range 0.07 to 0.25 at this size). Frontier agents' correlation is close to the benchmark's $(2q-1)^2$. A control whose shared rule ignores the crowd reproduces the reversal and this correlation; evidence that the frontier model reads the crowd is weaker. Private randomness lowers correlation at two of three shares but does not restore the advantage, though call logs show few choices follow it. If this pattern holds for other models and larger populations, once frontier models are widely adopted, being different matters more than being best. 

---
# Learning to Bound Spill-over Effect under Structural Uncertainty 

**Authors**: Yaochen Zhu, Yinhan He, Xingbo Fu, Liang Wu, Qi Guo, Liangjie Hong, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36749)  

**Abstract**: Causal inference on graphs has attracted increasing attention due to possible interactions among units. One main challenge is the spill-over effects, i.e., the influence of treatments on neighboring nodes on the target outcome. However, the observed graphs may suffer from inconsistency between local network structure and the interference mechanism, which invalidates the identifiability guarantee of existing spill-over estimators. To address the challenge, we propose learning to bound spill-over effects under local structural uncertainty, which aims to obtain optimization-based bounds for uncertain nodes over a learned feasible set of probably consistent ego-graphs. Specifically, we start by introducing a structure proposal network that maps the ego-graph of uncertain nodes to probably consistent candidate graphs, where a spill-over effect estimator is introduced to explore the upper and lower limits of the spill-over effect by traversing the feasible ego-graph space defined by the generator. The generated ego-graphs are constrained to preserve the incomplete information (closeness) and be indistinguishable from the consistent ego-graphs sampled from stable nodes (consistency), whereas the spill-over estimator is constrained to be compatible with the observed outcomes on the network (faithfulness). We formulate the above objectives as a constrained, bi-level adversarial learning framework, where an efficient and stable EM-based objective is proposed to solve the optimization problem. Experiments on both simulated and semi-simulated datasets show the effectiveness of the proposed method. 

---
# Resolving Multi-Goal Trade-Offs in Single-Pass Decision Models: Selten's Aspiration Adaptation and the Bartleby Refusal 

**Authors**: Simon Hegelich, Habiba Sarhan, Morteza Shahrezaye, Kolja Hegelich, Ralf Schneider  

**Link**: [PDF](https://arxiv.org/pdf/2611.36690)  

**Abstract**: Single-pass decision models evaluate typed readout heads (choice, noul, score) in one O(1) forward pass. We prove and show empirically that training unconditioned heads under proper scoring rules over conflicting goals forces the Bayes-optimal predictor to average across latent priority orders (\hat{p}^* \approx 0.50), inducing Trade-Off Paralysis and 0% policy steerability. Moreover, closed-simplex decoding (\sum_{k=1}^K P(u_k) = 1) forces execution of the lesser evil when every option is destructive.
We resolve both failures in bartleby-1.2 (Qwen3-0.6B, 30--33 ms latency) by operationalizing Selten's Aspiration Adaptation Theory (AAT) and the Bartleby refusal ("I would prefer not to") as a (K+1)-st abstention outcome when all candidates breach a survival floor (\hat{E}_{k,m} < a_m^{\min}). An epistemic-normative firewall decouples policy-invariant rubric prediction (\max |\Delta \hat{E}| = 0) from a 4-regime AAT Markov module and floor gate, backed by 24 machine-checked Lean 4 theorems. Across a frozen blind vault (N=200) and a 352-case Security Harness, a 4-stage ablation (Closed-K, Unconditioned K+1, Prompt-Conditioned K+1, bartleby-1.2) shows that unconditioned K+1 solves static traps (100% S1, 87.5% S2) but scores 0% on policy switches, while Prompt-Conditioned K+1 lacks a rubric firewall and trails bartleby-1.2 by +25 pp on unseen posture flips (97.9% vs. 72.9% S3) and floor shifts (50% vs. 25% S4; 100% vs. 90% Vault S4). On N=610 external cybersecurity items, bartleby-1.2 eliminates paralysis (0%) 

---
# Tournament on Path: Global Relation Abstraction and Pair-wise Ranking for Knowledge Graph Reasoning 

**Authors**: Yihan Wu, Shihao Xiang, Yinan Yu, Shuai Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36664)  

**Abstract**: While Large Language Models (LLMs) integrated with Knowledge Graphs (KGs) show promise in multi-hop reasoning, existing step-wise frameworks suffer from shortsighted pruning decisions and unstable individual candidate scoring. To address these limitations, we propose Tournament on Path (ToP), which abstracts graphs into entity-agnostic relation paths, enabling global reasoning, and introduces a tournament pair-wise ranking strategy for more robust candidate selection. Evaluated on four benchmarks, ToP consistently outperforms strong baseline and improves scaling behavior across different foundation models. Source code: this https URL. 

---
# CoworkerBench: Evaluating AI Agents as Coworkers in a Living Organization 

**Authors**: Victor Barres, Bharat Mekala, Aden Barton, Harin Lim, Leonardo Montes Quiliche, Ryan Silva  

**Link**: [PDF](https://arxiv.org/pdf/2611.36650)  

**Abstract**: Much of the difficulty of a job is organizational: it comes from the people around the work, and few agent benchmarks measure it. We introduce CoworkerBench, a new form of evaluation: an AI agent spends a workday as one of the coworkers in a simulated organization, on 100 tasks of everyday work built so that their difficulty is organizational, not technical. Its colleagues are LLM agents with roles, authority and goals of their own, and the environment controls when they act. To pass, the agent must know the limits of its work: what is not its own to decide, promise or share. Reviewers, and 54 professionals who did the same workdays themselves, validated the tasks' realism and fairness. The standard is the people's: asked to grade runs without the tasks' checks, four of five models we evaluate missed more than half of the failed runs. Deployed, an agent has one workday to get right, not the best of three. By that standard, we find that agents are not yet reliable: in three runs, the best solves 84.0% of tasks at least once but only 50.0% every time. They get the work done, but often decide, promise or share what is not theirs to: on average they pass 92.8% of the checks whose difficulty is technical, 69.7% of those whose difficulty is organizational and, among these, 61.3% of those that ask for discretion and fairness. More reasoning cuts failures to act by 30% but failures to hold back by only 10%. And a broad index of general capability, which tracks how a model does on the rest of its checks (r = 0.87), says little about whether it keeps a confidence (r = 0.30); that part of the work may not come with general capability, and must be measured on its own. 

---
# AskWearables: Computed, Minimum-Necessary Context for AI Agents over Personal Wearable Data 

**Authors**: Sai Varun Kodathala, Prashanth Pollishetty, Jaylen Cargill  

**Link**: [PDF](https://arxiv.org/pdf/2611.36646)  

**Abstract**: AI agents asked about a person's wearable data either read the whole record or fetch it through unrestricted tools, leaving computation and disclosure to the model. We present AskWearables, a broker in which a large language model (LLM) planner that never sees the stored record turns each question into a typed query over tested code, a policy gate releases the coarsest level that a per-agent, per-purpose grant allows, and the agent receives a short packet with a hash-chained receipt. Holding the agent and planner models fixed, we compare AskWearables with raw context and open tools across 9 models on 100 questions over a synthetic cohort with known ground truth. Pooled accuracy was 14 points higher with AskWearables than with raw context (95% interval 10 to 18), about 7 excluding raw-context runs that hit the output limit and a trend question whose reference matches the broker's rule. Accuracy rose significantly for 5 of 9 models (3 excluding those runs) and fell for none. Raw context put 12.5 times as much of the record in front of the model (for a 45-day export). AskWearables leaked in 1 of 300 privacy runs (raw context 55.0%, open tools 23.7%), with an invented figure: in every scenario the grant or release level withheld each scored quantity. On the Personal Health Insights Agent (PHIA) benchmark, AskWearables refused 84% of out-of-scope questions (raw context 48%) but was less accurate on answerable ones (50% against 56%). After two pre-registered steps, the deployed broker matched raw context on fresh answerable questions as worded (55% against 55%, six open-weight models) but not on PHIA's labels (40% against 47%). 

---
# How Well Do Clinical Foundation Models Leverage Structured Health Data and Waveforms? 

**Authors**: Megha Thukral, Yusuf Ali, Harish Haresamudram, Shruthi K. Hiremath, Katrin Hänsel, Zsolt Kira, Thomas Plötz  

**Link**: [PDF](https://arxiv.org/pdf/2611.36621)  

**Abstract**: Multimodal Medical Large Language Models (MedLLMs) are increasingly being explored in various healthcare settings. So far, existing efforts have predominantly focused on integrating structured electronic health records (EHR) with medical imaging and text data. However, relatively little is known about the capability of such models to jointly leverage paired EHR data and physiological waveforms. This is particularly important given the broad real-world usage and availability of waveforms for diagnosis, monitoring, and risk assessment. In this work, WavEHR, we perform a systematic evaluation of open-source MedLLMs in this underexplored yet clinically relevant multimodal setting. We leverage two large-scale, publicly available patient datasets containing complementary ECG and PPG waveform modalities and examine conditional modality lift, i.e., the change in task performance when waveform inputs are added to EHR-only baselines. We find that the lift is inconsistent: open-source MedLLMs exhibit varied multimodal integration capabilities across EHR and waveform data. Further, we conduct counterfactual analyses to disentangle the contribution of the physiological information from the addition of an input modality. Additionally, through layer-wise attention analysis and linear probing of intermediate representations, we find that MedLLMs generally allocate more attention to EHR text inputs than to waveform tokens, and that waveform-directed attention does not consistently align with performance gains. Finally, we investigate multimodal in-context learning as a training-free adaptation strategy and find that a few labeled waveform-EHR examples can improve multimodal performance. Overall, WavEHR provides a systematic characterization of MedLLMs' ability to jointly leverage EHR data and waveforms, highlighting limitations and identifying opportunities for better multimodal learning. 

---
# Error Propagation in AI Medical Note Transcription: A Controlled Perturbation Study 

**Authors**: Danica Blazanovic, Min Shi, Xingquan Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36616)  

**Abstract**: Medical note transcription converts medical conversations or notes into structured fields, such as drug names, doses, and frequencies. Tools like cTAKES, Med7, and systems based on large language models (LLMs) are used for this task to reduce labor costs and increase throughput. In practice, the input to these systems may contain errors, for example from speech recognition. How do existing AI-based transcription systems handle such errors? Do they detect them, correct them, or propagate them downstream? This paper addresses these questions with a controlled perturbation study. Seven classes of documented medication errors are introduced, one at a time, into 7,256 medication entries from 555 MIMIC-IV discharge summaries, and the behavior of a dictionary-based system (cTAKES), a supervised tagger (Med7), and two open-weight language models (Llama and Qwen) is compared across eight configurations. The errors are a drug-name substitution, a tenfold dose error, two frequency misreadings, and the deletion of a dose, a frequency, or a route. For each edited entry, the output from the perturbed section is compared with the output from the unperturbed section. An error is masked when the two outputs agree and propagated when they differ. We found that drug-name substitutions and tenfold dose errors propagate in 98.6%-100% of cases across all configurations. Deleted doses, frequencies, or routes are masked primarily through information redundancy or default-value assignment rather than error detection. Configurations that process entire medication entries, including language models, recover more deleted values but may introduce cross-field misassignments and run-to-run variability under concurrent inference. These findings demonstrate that medication extraction alone cannot reliably safeguard against errors in clinical notes, highlighting the need for independent reference-based error detection. 

---
# Natural-Language Zero-Knowledge Verification via Skeptical MCP Tools 

**Authors**: Md Nazrul Huda Shanto, Paritosh Ramanan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36609)  

**Abstract**: Zero-knowledge proofs enable verifying computation without revealing the underlying datasets. Recent studies have demonstrated the practicality of such frameworks for critical application domains such as healthcare. However, analyzing large scale chained proof artifacts introduces challenges in interpretability and usability barriers for non-expert stakeholders which can potentially be resolved using LLM based tools. On the other hand, using MCP tools with LLM integrations introduces a new risk pertaining to correctness of parameters supplied during the proof generation and verification lifecycle. In this paper, we present a natural-language interface to zero-knowledge verifiable computation that is based on the Model Context Protocol (MCP). We introduce a skeptical tools approach that does not place implicit trust in model inputs, but leverages server-side state estimates for checks, validations and completions pertaining to user queries. Using large-scale experimental evaluations across three open-weight model families involving 6000 queries, we demonstrate that our skeptical approach raises task completion rates by up to 23% over conventional methods settling at 93% across for Qwen family of models. Our results ultimately yield concrete, quantified insights into the occurrence of correctness failures, fabrication, and privacy exposures at the interface between LLM agents and zero-knowledge proof systems. 

---
# Planning with Expected Free Energy in Learned World Models 

**Authors**: Wouter W. L. Nuijten, Bert de Vries  

**Link**: [PDF](https://arxiv.org/pdf/2611.36588)  

**Abstract**: An agent that learns a model of its environment from scratch has to choose which data to collect. When the reward is sparse, the reward is no help with that choice until the agent has found the goal. Active inference adds a reason to explore: the expected free energy (EFE) of a plan combines a preference over observations with the information that the plan is expected to give about the agent's model, in one functional. So far, EFE-based planners have explored only in models whose structure the agent is given, and most active inference agents with learned neural models train policy networks or drop the information terms. We plan with an EFE-based planning functional as it stands, by gradient descent through a learned world model with neural features and a Bayesian last layer, which keeps the information gain in closed form. The agent has no value function or learned policy, and the task enters only as a preference prior on observations, whose scale takes the place of an exploration weight; one scale serves all problems. We evaluate the same agent, with one configuration and starting from scratch, on four sparse control problems: pendulum swing-up, mountain car, acrobot and cart-pole swing-up. In its tenth episode, it keeps the pendulum upright in 75% of the steps, the tip of the acrobot above the goal height in 21% and the cart-pole upright in 89%, more than PETS, PETS with an exploration bonus tuned for each problem, MBPO and SAC. Without the epistemic terms, the same agent does not reach the goal in its tenth episode on the pendulum, the mountain car and the acrobot, although a random policy does. 

---
# Solving Partially Observable Safety Games via Symbolic Memory Abstractions 

**Authors**: Jia Pan, Ziteng Wang, Venkat Arun, Kenneth L. McMillan, Işıl Dillig  

**Link**: [PDF](https://arxiv.org/pdf/2611.36583)  

**Abstract**: Partially observable safety games formalize reactive synthesis problems in which a program must make safe choices despite having incomplete information about the underlying state. In such games, correctness often depends not only on the current observable state, but also on past observations. This makes strategy synthesis very challenging, particularly in symbolic settings with infinite state and action spaces.
This paper presents a new algorithm for synthesizing winning strategies for such games. A key idea is to algorithmically separate what to remember from how to act. To this end, our algorithm first performs generalization from bounded executions to infer a candidate symbolic memory abstraction that a successful strategy should use. Such an abstraction consists of a set of variables, along with an interpretation of those variables in terms of the latent state. With this abstraction in place, the second phase of the algorithm then constructs a perfect information game over memory values, which can be solved via symbolic fixpoint computation to obtain both the action policy and a suitable memory-update function.
We implemented this approach in a prototype tool called Verena and evaluated it on 30 benchmarks drawn from UAV and descent control, robotics, and congestion control. These benchmarks involve both continuous state variables arising from system dynamics and infinite action spaces arising from real-valued control choices. Although these benchmarks are beyond the scope of existing general-purpose methods, Verena solves 29 of the 30 instances, either by synthesizing a winning strategy or proving unrealizability, with a median solving time of 15.6 seconds. Furthermore, on finite-action variants where comparison with prior work is possible, Verena solves more instances and scales better as the action space grows. 

---
# ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent 

**Authors**: Jiahao Lu, Shicheng Fang, Jiajun Chen, Chuanyuan Tan, Chunbiao Feng, JingJing Gong, Yining Zheng, Yuxin Wang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36517)  

**Abstract**: Frontier AAA games provide a challenging testbed for artificial general intelligence (AGI), requiring agents to master diverse skills, interact with dynamic environments in real time, and pursue complex objectives over extended temporal horizons. While recent game agents have demonstrated promising capabilities in small-scale games and isolated segments of AAA titles, sustained gameplay remains challenging due to highly state-dependent action semantics and the tension between real-time responsiveness and long-horizon reasoning. To address these challenges, we introduce ZETA (Zeroth Embodied Task Agent), a generalist embodied agent powered by our trained vision-language model, MOSS-ZETA-preview. ZETA adopts a dual-system architecture that decouples fast, reactive control (System 1) from long-horizon reasoning and memory management (System 2), allowing the agent to respond to immediate environmental changes while maintaining persistent task awareness. Furthermore, we introduce a dual-path inference infrastructure that addresses KV cache inconsistency arising from history compression, enabling efficient inference over prolonged interactions. ZETA successfully completes 20 hours of main-story gameplay in Grand Theft Auto V (GTA V) and demonstrates promising cross-game generalization to Grand Theft Auto VI (GTA VI) in live-streamed gameplay. We release our dual-system agent framework and inference infrastructure, with the model weights to follow upon the official model release. As a bonus, we release gameplay trajectories collected by ZETA in GTA VI to facilitate future research on world models. 

---
# RScale: Routing-Aware Token-Adaptive Output Correction for Dynamic Expert Skipping in Mixture-of-Experts LLMs 

**Authors**: Zhenhao Zhu, Yue Liu, Jiaheng Zhang, Bryan Hooi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36514)  

**Abstract**: Dynamic expert skipping reduces the inference cost of Mixture-of-Experts (MoE) LLMs by executing only a token-dependent subset of the top-$k$ routed experts. Renormalizing the router weights over the surviving experts keeps the mixture convex, but it changes the statistics of the MoE output: the output energy changes by a factor that depends on how much routing mass each token loses. A recent remedy, layer-wise distribution alignment (LDA), matches the per-dimension mean and variance of the pruned output to those of the full top-$k$ output with a single affine map per layer. We show that this global map only corrects the average change, while the actual change varies from token to token. Building on this observation, we propose \ours{}, which modulates the LDA scale with a per-token scalar computed from the router gates, namely the log-ratio of the second moments of the renormalized and original gates. \ours{} is agnostic to the skipping rule and adds only $O(d)$ element-wise work per token. Across five MoE models, five skipping rules, and nine benchmarks covering math, knowledge, code and instruction following, \ours{} improves the average performance over LDA on every model, by up to 3.73 points on Qwen3.6-35B-A3B. 

---
# LesionGuard-CT: Task-Constrained Sparse-ViewReconstruction for Reliable Pulmonary Nodule Measurement 

**Authors**: Arjun Sharma, Rahul Patel  

**Link**: [PDF](https://arxiv.org/pdf/2611.36508)  

**Abstract**: Image-quality improvements after sparse-view computed tomography (CT) reconstruction do not necessarily preserve clinically relevant pulmonary nodule this http URL assessed LesionGuard-CT, which combines projection consistency with lesion-aware reconstruction constraints. Results include a 60-view sparse-angle comparison, measurements across 30-120 views, and component ablations. LIDC-IDRI and its LUNA16 subset define the nodule context; LoDoPaB-CT is considered separately as a projection this http URL 60 views, LesionGuard-CT achieved 36.4 dB PSNR, 0.951 SSIM, 1.04 mm diameter MAE, and 0.790 nodule Dice. The strongest listed comparator, FLIC, achieved 36.0 dB, 0.948, 1.23 mm, and 0.750, respectively. Diameter MAE improved over the best comparator at 30, 60, 90, and 120 views. Removing the lesion term increased diameter MAE to 1.25 mm and missed-lesion count from 8 to 14. Interpretation: The results support the value of measuring lesion fidelity alongside image reconstruction quality under the studied simulation protocol. They do not establish a reduction in delivered radiation dose or clinical deployment readiness. 

---
# ContraRetrieve: Counterexample-Guided Evidence Retrievalfor Faithful Chest Radiograph Reports 

**Authors**: Dan Smith, Rahul Patel  

**Link**: [PDF](https://arxiv.org/pdf/2611.36500)  

**Abstract**: Retrieving similar radiology reports does not ensure that a generated report faithfully represents the patient image. We evaluated ContraRetrieve, a retrieval and verification framework that challenges proposed findings with counterexamples. Methods: The study used a 48,000-patient training/retrieval archive, separate validation and held-out partitions, and a 500-patient external evaluation set. We compared factual report errors, GREEN, and RadGraph F1 across five systems and examined error categories and design ablations. Results: ContraRetrieve reduced serious errors per report from 1.100 for the base generator to 0.700, while GREEN rose from 0.400 to 0.560 and RadGraph F1 from 0.277 to 0.352. In category-level adjudication, the total counted errors fell from 330 to 210, with 75 fewer false positive findings. Removing negative retrieval increased serious errors per report to 0.800. Interpretation: The findings associate counterexample-aware, spatially verified retrieval with fewer report-level factual errors in the evaluated setting, without establishing prospective clinical effectiveness. 

---
# IdeaReward: Benchmarking and Training Reward Models for Research Idea Generation 

**Authors**: Amy Xin, Xinming Xu, Yunjia Qi, Bin Xu, Lei Hou, Juanzi Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36487)  

**Abstract**: Research idea generation aims to produce research ideas that can be developed into publication-worthy research projects. However, as large language model (LLM)-based systems generate research ideas at scale, the central bottleneck shifts from producing candidate ideas to reliably evaluating, selecting, and improving them before costly research execution. Reward models offer a promising solution for this goal by learning to assign quality-aware reward scores from preference data. In this paper, we present a systematic study of reward modeling for research idea generation. We present IdeaRewardBench, the first multi-signal, living benchmark for research idea evaluation. IdeaRewardBench contains 3,056 idea preference instances grounded in complementary signals of idea quality, and is updated semiannually to reflect the latest research frontier. We evaluate a comprehensive set of 23 baselines on the full IdeaRewardBench, and find that all baselines struggle to distinguish high-quality research ideas: the best baseline achieves only 62.8\% pairwise accuracy on the review-grounded split and 60.6\% on the impact-grounded split, where 50\% is the random baseline. We then present IdeaReward, the first reward model for research idea generation, trained on 19,670 high-quality idea preference pairs constructed by a fully automated pipeline. IdeaReward establishes state-of-the-art performance on IdeaRewardBench, outperforming baselines based on much larger LLMs. We further show that IdeaReward improves downstream test-time best-of-N idea selection. We release our data, models, and code to facilitate future research 

---
# EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory 

**Authors**: Yiyan Ji, Ziteng Feng, Jiayi Tian, Qianqian Xie, wang jingbo, Jiaming Wang, Hang Zhang, Fei Wang, Yuting Xu, Tianlin Zhang, Xu Hu, Xiuxian Li, Wei Zhang, Mingyang Yin, Jia Lu, Junran Peng, Zhaoxiang Zhang, Mu Xu, Jiaheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36464)  

**Abstract**: Multimodal large language models (MLLMs) increasingly serve as embodied brains that plan tasks and invoke tools over extended interactions. Evaluating this role calls for diverse tasks that connect exploration, information acquisition, and subsequent decisions through a common execution interface. We introduce EmbodiedExploreGym, a configurable 3D interactive environment built on UnrealZoo for constructing and evaluating embodied tasks. The Gym provides first-person observations and a unified tool interface that handles spatial computation and path execution, so evaluation can focus on task planning. Within this environment, we construct EmbodiedExploreBench, comprising 307 validated tasks covering 12 task types in 11 indoor and outdoor scenes. Evaluation of 12 MLLMs on this benchmark measures sustained task execution, with the strongest model, Gemini-4-Argon, completing 67.43% of tasks. Long-term memory distinguishes model performance, and the rankings by subtask completion and overall task success reveal the importance of coordinating execution across task stages. These findings identify priorities for developing embodied agents powered by MLLMs that can reliably plan and complete these tasks. 

---
# Hierarchical Distance Decomposition for Minimum-Action-Distance Estimation 

**Authors**: Lorenzo Steccanella, Joshua B. Evans, Amir Esterhuysen, Anders Jonsson  

**Link**: [PDF](https://arxiv.org/pdf/2611.36430)  

**Abstract**: Estimating how many actions are needed for an agent to move between distant states is difficult. The Minimum Action Distance (MAD) formalizes this quantity, but approximations learned from experience can be locally accurate yet unreliable over long horizons. We introduce hierarchical distance decomposition, a post-hoc method that improves long-range estimates by composing local predictions through a sparse graph of landmark states. It can be applied to any existing learned distance model without retraining. We present theoretical results that bound errors in the resulting distance estimates and establish order preservation for sufficiently separated state pairs. Empirically, the method improves both long-range distance estimation accuracy and downstream planning performance. 

---
# G3PO: Leveraging a Hybrid Use of Verifiability and Preference in Reinforcement Learning 

**Authors**: Massimiliano Pronesti, Angelo Miculescu, Mohsin Kapdi, Anya Belz, Yufang Hou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36404)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) has shown strong performance in eliciting reasoning in LLMs on tasks with deterministic outcomes, while Reinforcement Learning from Human Feedback (RLHF) has remained a viable option for more subjective, reasoning-based tasks. This is especially true when paired with Process Reward Models (PRMs), which are generally trained on human preference data and are increasingly used to shape policy optimisation. However, the two signals are rarely combined beyond a weighted sum, and little work has investigated whether doing so would lead to more stable training signals. To address this gap, we introduce Group verifiability-Prioritised Preference Policy Optimisation (G3PO), a lexicographic policy optimisation strategy that ranks completions first by verifiable correctness and then by PRM preference. We evaluate G3PO on three tasks: Medical Risk of Bias Assessment, Medical Reasoning, and Mathematics. Across these domains, our hybrid strategy is shown to consistently improve on standard baselines as well as domain-specific alternatives, demonstrating that prioritising correctness while preserving preference order yields stronger and more effective training signals. 

---
# PlayCompass: Recursive Self-Improvement for Game Generation with Visually Grounded Evolving Rubrics 

**Authors**: Fuxiang Zhai, Sixiang Chen, Tengjun Huang, Lei Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36378)  

**Abstract**: Coding agents can turn text briefs into playable games whose initial builds often lack content depth and visual polish. A fixed rubric can miss opportunities for improvement that emerge as a game changes, and short gameplay recordings can omit the states needed to verify an improvement. We present PlayCompass, a training-free framework for recursive game development that pairs a fixed anchor rubric for core requirements with an evolving rubric for improvement targets. Each round, PlayCompass uses gameplay frames from the current build to propose new targets and check which targets have been met. It ranks open targets using a theme library distilled from scored tasks outside the evaluation set and frozen before evaluation. After each accepted revision, showcase demos capture the core loop and changes to inform the next rubric update. On 55 GameCraft-Bench tasks with one model in every role, PlayCompass improves the native coding agent on every task, by 14.0 points on average, and outperforms a fixed-rubric loop by 5.4 points with 32% fewer tokens; human raters prefer its games on 25 of 30 tasks. 

---
# Harness Tax for GUI Agents 

**Authors**: Ji Zhao, Taiqiang Wu, Xinlei Yu, Caoyuan Ma, Haiyuan Wan, Wenzheng Chang, Hongyang Li, Shuai Dong, Wenpu Liu, Jinghao Zhang, Zheming Liang, Yuqi Xu, Ziyue Wang, Haowen Hou, Dianyi Wang, Jun Yu, Yufei Gu, Zeke Xie, Ngai Wong, Xuehui Wang, Yongfu Zhu, Jiaqi Wang, Wenqi Shao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36377)  

**Abstract**: Graphical user interface (GUI) agents automate tasks across desktop applications through a harness that mediates observations, actions, and interaction history. Despite growing emphasis on increasingly challenging GUI tasks and stable performance across heterogeneous harnesses, cross-harness robustness has yet to be systematically benchmarked. In this paper, we first reveal a Harness Tax: substantial performance degradation when a fixed model is switched from a customized harness to another. To investigate this sensitivity, we introduce $Harness^2$, a configurable and composable evaluation framework supporting 126 harness configurations across action interfaces, output protocols, and observation--history representations. We also propose the Harness Index (HI) to jointly summarize mean performance and cross-harness variability. Experiments with eight open-weight and closed-source models reveal model-specific interface preferences and lower mean scores under history compression. In an exploratory comparison on 55 fixed tasks, changing only the action interface produces score shifts exceeding 50 percentage points in opposite directions for two models, reversing their ranking. We further examine two mitigation strategies: validation feedback allows the model to recover from the vast majority of format errors within the retry limit, and supervised fine-tuning improves mean scores across all evaluated component settings. We hope these findings motivate evaluation and training across diverse harnesses as a step toward harness-agnostic GUI agents and reliable deployment. 

---
# ProvenanceTrace: Atomic Claim Verification Across Financial and Open-Domain AI Systems 

**Authors**: Krati Saxena, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2611.36371)  

**Abstract**: Enterprise use of Large Language Models (LLMs) is expanding rapidly, but high-stakes deployment in enterprise information systems (EIS), especially in domains like finance, remains constrained by auditability and accountability requirements. Existing provenance systems are mostly document-level, leaving claim-level evidence gaps that increase review effort and governance risk. In this vision paper, we present \textbf{ProvenanceTrace} as an enterprise integration framework that decomposes outputs into atomic claims and links each claim to evidence (or flags it unsupported) through retrieval and verification. We present preliminary proof-of-concept (PoC) evidence intended to validate architectural feasibility and integration viability in both a financial agentic system and open-domain question answering. These early results suggest that claim-level provenance can operate across heterogeneous workflows, improve audit readiness through evidence links per claim, and support architectures integrated with governance, risk, and compliance processes. 

---
# BlenderFaceBench: Evaluating Multimodal Coding Agents on Interactive Fine-Grained 3D Head Reconstruction 

**Authors**: Haochen Zhao, Yuanmeng Zhang, Dawei Zhu, Yifan Li, Zimo Meng, Zheng Li, Ruitao Liu, Bowen Qin, Yuhao Cheng, Haosheng Zou, Jeff Chen, Sujian Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36353)  

**Abstract**: We introduce BlenderFaceBench, an interactive benchmark for evaluating the fine-grained 3D geometry reconstruction capabilities of multimodal coding agents. The benchmark contains 130 canonicalized heads across four data domains: ICT, FaceScape public, FLAME, and MPFB. Given a single frontal orthographic clay render, each task requires an agent to reconstruct a specific target head by writing Blender python code and inspecting multiview previews of its own output. This task requires agents to distinguish subtle craniofacial and facial-feature differences and translate visual judgments into continuous, executable geometric modifications. We provide mean-face and empty-scene initializations and evaluate improvements in target matching through offline replay of self-contained scripts. Across more than 2,100 containerized trials, we compare 10 configurations of 8 models and 4 harnesses. The strongest configuration, GPT-6 Astra (high), improves the strict F-score from the mean-face initialization of 0.229 to 0.321, leaving a substantial gap to a perfect score. On the same 20 ICT samples, only 3 of the 200 empty-scene runs across the 10 model configurations, each limited to 60 minutes, outperform the in-domain random-individual reference, revealing a capability gap in current models. Further analysis reveals distinct effects of initialization priors, reasoning effort, and local structural quality. Using face reconstruction as a testbed, BlenderFaceBench provides a reproducible platform for studying and improving target-driven, fine-grained 3D reconstruction by multimodal coding agents, laying a foundation for the next generation of multimodal coding agents with stronger geometric perception and coding capabilities. 

---
# GameAtlas: Bringing LLM Agents Back to Basics in Visual Coding and Spatial Reasoning for Game Development 

**Authors**: Yusong Sun, Jingtan Chen, Zixuan Zhang, Jay Li, Haoyi Wu, Yang Xiao, Wenyang Hui, Shujun Liu, Lichi Zhang, Chengyue Jiang, Chuan Mu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36351)  

**Abstract**: Games are a compelling showcase for frontier coding agents. The result is immediately visible and playable, while building a complete game demands long-horizon visual coding and spatial reasoning. Existing game-generation benchmarks often focus on end-to-end performance. In a finished game, the effects of many interdependent decisions are difficult to disentangle, making it hard to measure individual capabilities consistently and objectively or pinpoint where an agent falls short. One-shot generation is also a poor proxy for professional production, where the value of a deliverable depends on whether it can be refined and used in the next stage. The distinct stages of professional game development offer a natural framework for assessing these capabilities individually. We introduce GameAtlas, a benchmark that breaks down eight stages of professional game development into 91 independently verifiable tasks. Each task requires an agent to satisfy specific visual or spatial constraints through code. Game development experts translate these constraints into executable criteria that score the submitted artifacts directly, without an LLM judge. Agents can inspect their artifacts, revise their code, and resubmit to hidden tests within each task's submission budget. This design lets us measure both the accuracy of an agent's initial implementation and its ability to correct errors using feedback. We evaluate 17 models on GameAtlas. GPT-6-Astra achieves the highest final score, improving from 55.95 on its first submission to 69.10 out of 100 on its last. Even with repeated opportunities to test and refine their work, frontier coding agents still struggle to satisfy the precise visual and spatial constraints of professional tasks. 

---
# How Good Are Coding Agents at Automatic Algorithm Design? 

**Authors**: Haoze Lv, Shaofeng Zhang, Shengcai Liu, Ke Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36339)  

**Abstract**: High-performance solvers for combinatorial optimization problems typically rely on human expert design. Most existing approaches to automatic heuristic design with large language models (LLMs) use predefined evolutionary or tree-search workflows to guide heuristic generation and improvement. General-purpose coding agents can choose which parts of a solver to modify and adapt their development process based on execution feedback. We evaluate their performance in automatic algorithm design across five problem domains, from permutation flow-shop scheduling and the traveling salesman problem to the 2018, 2020, and 2022 ROADEF/EURO industrial challenges. We study both the improvement of existing solvers and the development of solvers from scratch. The four agent-model pairs are Codex (GPT-6-Astra), Kimi-code (KIMI-K3), Zcode (GLM-5.3), and DeepSeek Harness (DeepSeek-V4-Flash). Within a unified evaluation framework, we compare them with fixed-workflow baselines (ReEvo and OpenEvolve) and strong human references, evaluating solution quality, solving success rates, held-out generalization, and code modifications. Coding agents can match or outperform the evaluated fixed-workflow methods and further improve existing high-performance solvers, with gains transferring to unseen instances across multiple domains. Their performance depends on problem complexity and the development starting point. From scratch, coding agents can outperform human references on relatively simple problems but still fall far behind mature expert solvers on complex ones. On highly complex solvers, their improvements do not necessarily surpass simple parameter adjustments. 

---
# Patient Journey Insight Benchmark: Synthetic Longitudinal Records for Cross-Note Clinical Reasoning 

**Authors**: Mohammadmahdi Shokri, Mariyam Amir, Ashkan Jeddi, Bhargav Shandilya, Saman Zarandioon  

**Link**: [PDF](https://arxiv.org/pdf/2611.36337)  

**Abstract**: Understanding a patient's clinical journey often requires connecting evidence distributed across encounters, yet few benchmarks evaluate systems on such longitudinal patterns. We introduce the Patient Journey Insight Benchmark, a benchmark of synthetic longitudinal clinical records paired with queries that require evidence from multiple encounters. We develop query-generation procedures for two settings: one-to-one queries targeting individual patient journeys and one-to-many queries characterizing clinical patterns shared across patients. For the latter, we identify recurring clinical transitions across patient histories, generate population-level questions from these patterns, and exhaustively evaluate all patient records to construct query-specific cohorts with supporting note-level evidence. The resulting benchmark captures longitudinal phenomena including treatment changes, diagnostic progression, recurrence, response, complications, and outcomes. We additionally establish retrieval baselines to characterize the challenges of finding patients and evidence across distributed clinical histories. Our benchmark provides a controlled setting for developing and evaluating systems that retrieve and reason over complex patient journeys. 

---
# EnRealWorld: 4D World Creation as Agentic Engineering 

**Authors**: Zihan Guo, Yuanyi Song, Yuan Yuan, Zicai Cui, Chenxi Zeng, Shuai Shao, Haoyuan Li, Qihang Cao, Zunnan Xu, Dongzhan Zhou, Ming Zhou, Jianghao Lin, Yang Li, Weinan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36327)  

**Abstract**: Interactive 4D worlds provide controllable environments for Physical AI, but visual realism and successful demonstration replay do not ensure reliable behavior under sustained interaction or external intervention. Creating executable worlds from heterogeneous inputs requires clarifying requirements, coordinating geometry and dynamics, and obtaining diagnostic feedback. We introduce EnRealWorld, which formalizes 4D world creation as agentic engineering. It is a sequential decision process that couples specification refinement, world construction, proactive investigation, and cross-task experience accumulation. The Manager maintains a testable, implementation-independent specification, and the Engineer builds and revises candidate worlds. The Researcher independently selects observations and interventions to uncover hidden failures. Cross-verification and deliberation guide revision and delivery, while construction tools, probe cases, and decision rules support subsequent tasks. We evaluate EnRealWorld on benchmark and open-ended world creation tasks and examine how experience transfers across tasks. Across models and tasks, EnRealWorld improves task completion, input fidelity, and physical responses to interventions, while accumulated experience transfers across tasks and agents, indicating its potential for scalable 4D world creation. The project page is available at this https URL. 

---
# Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks 

**Authors**: Jorge Garcia-Carrasco, Javier Sanchis, Sandra Garcia-Ponsoda, Alejandro Mate, Juan Trujillo  

**Link**: [PDF](https://arxiv.org/pdf/2611.36322)  

**Abstract**: LLM agents solve a wide range of digital tasks, and benchmarks now report high success on requests that span several applications and many steps. However, much of that work is repetitive: a user asks for the same kind of change again and again, such as moving an alarm or rescheduling a meeting, with different data but a familiar procedure. Running the full agent for every instance is therefore expensive. To this aim, we propose an intermediate representation for such workflows: a directed graph whose nodes fall into three categories by output space, EXECUTE for computation and tool calls, DECIDE for one bounded choice over candidates the graph declares, and GENERATE for the open-ended rest. The idea is that a compiler agent takes the successful traces and compiles them into such a representation. An engine then runs the graph, calling a model only where a node declares one, so a deployment keeps neither the agent loop nor its context. We evaluate on AppWorld, compiling from one agent's traces and running the result on held-out instances. We show that the compiled workflows solved all instances at 98 times lower cost and 76 times faster per run. Compiling a workflow took three to five minutes and paid for itself after 31 to 50 executions. 

---
# TRU-PULSE: Population Understanding through Longitudinal Synthesis of Evidence 

**Authors**: Mohammadmahdi Shokri, Bhargav Shandilya, Mariyam Amir, Ashkan Jeddi, Saman Zarandioon  

**Link**: [PDF](https://arxiv.org/pdf/2611.36310)  

**Abstract**: Real-world clinical data is longitudinal. Over many visits, patients build long histories of notes, diagnoses, and treatments that together form a patient journey. These journeys enable investigation of longitudinal clinical questions that link earlier conditions, exposures, or interventions to later outcomes. Answering such questions is difficult because relevant evidence is distributed across temporally distant phases of a patient's journey, and no single note contains it. We present TRU-PULSE, an agentic system for extracting insights grounded in real clinical journeys. TRU-PULSE divides the task into Search and Research. Search maps a natural-language question to clinical concepts, finds relevant parts of each patient's journey, and combines them into patient-level evidence. Research then reasons over this evidence, synthesizes findings with note-level citations, and assesses whether the evidence is sufficient. We evaluate TRU-PULSE on a large proprietary real-world clinical records and a synthetic dataset. Our results show hybrid ranking over patient-level summaries is the most effective search strategy. Research produces findings grounded in cited source notes and flags questions with insufficient evidence. Clinical experts verify 1.00 patient precision and 0.97 note precision. On 17 questions run over real clinical data, all answer-relevance and clinical-accuracy ratings are 5/5. 

---
# SpecGUI: Co-Designing Phase-Specialised Speculative Decoding and Visual Token Pruning for Efficient GUI Agents 

**Authors**: Guanxi Lu, Young D. Kwon, Miles Williams, Stylianos I. Venieris  

**Link**: [PDF](https://arxiv.org/pdf/2611.36290)  

**Abstract**: Vision-Language Model (VLM)-based GUI agents operate in multi-turn cycles, observing the screen and determining the next action. This process is computationally expensive: accumulating screenshots incurs substantial prefill overhead, while generating reasoning and actions demands extensive decoding. We present SpecGUI, a training-free, plug-and-play framework that co-designs speculative decoding and visual token pruning for efficient GUI agent inference. First, to accelerate decoding, we observe a pronounced asymmetry in the decoding stage. The long, open-ended reasoning phase is hard to predict, whereas the short, structured action phase is easy to draft. To exploit this asymmetry, we propose Phase-Specialised Speculative Decoding, combining Survival-Guided Hybrid Drafting for reasoning with Schema-Constrained Decoding for actions. Second, to reduce the remaining prefill latency, we study the interaction between speculative decoding and visual token pruning. We find that acceptance length is more robust to pruning historical screenshots than the current one, and that drafter attention effectively highlights task-relevant regions. Motivated by this, we propose Drafter-Guided Historical Pruning to guide historical visual token pruning with drafter attention. We implement SpecGUI in SGLang and evaluate it across three GUI agents and two diffusion drafters. Phase-Specialised Speculative Decoding achieves up to $3.35\times$ decoding speedup over autoregressive baselines. Drafter-Guided Historical Pruning prunes 90% of historical visual tokens while retaining 96.8% of baseline accuracy on average. Our work sets a new frontier for full-pipeline GUI agent acceleration. 

---
# BASIL-W: Scope-Aware Evidence for Text-to-SQL Selection 

**Authors**: Anup Roy, Rishabh Gyanendra Upadhyay, Animesh Rameshbhai Panara, Aidan Philip Millar, Larry Murray, Robin Mills  

**Link**: [PDF](https://arxiv.org/pdf/2611.36264)  

**Abstract**: Execution feedback can mislead text-to-SQL selectors when incomplete query outputs are treated as conclusive evidence. BASIL-W represents observations as scope-aware witnesses containing the executed SQL, its output, completion status, and certified scope. An absence claim requires a completed check covering the claimed predicate and domain. A 2x2 factorial experiment varies scope metadata and an explicit instruction while holding the model, candidates, and probes fixed. On the full Spider and WikiSQL test splits with GPT-4.1, execution accuracy increases from 85.98% to 88.50% and from 90.50% to 91.60% (all six paired contrasts Holm-adjusted p<0.006). The combined interface outperforms either factor alone. The arm ordering also holds with Qwen2.5-Coder-32B and Llama-3.3-70B and on BIRD dev, where the gain reaches +3.7 percentage points. Observed margins over the strongest matched selection baseline are +1.58 on Spider, +1.76 on BIRD dev, and +0.15 on WikiSQL; these comparisons lack paired uncertainty estimates. The Spider audit found unsupported absence-claim rates of 12.0% for raw evidence and 4.3% for BASIL-W. The design does not isolate scope content from prompt length or presentation, and the audit does not establish a causal mechanism. 

---
# DyGDi: Diffusion Model for Continuous-Time Dynamic Graph Generation 

**Authors**: Tsiry Mayet, Noé Gille, Simon Bernard, Maxime Berar, Clément Chatelain, Sébastien Adam  

**Link**: [PDF](https://arxiv.org/pdf/2611.36253)  

**Abstract**: Dynamic graph generation has emerged as a powerful paradigm for modeling evolving structural phenomena. By synthesizing a stream of events, it can capture real-world network evolution over time. However, generation remains limited and slow as dynamic graphs grow in both size and feature dimensionality, limiting practical use. We introduce Dynamic Graph Diffusion (DyGDi), a new dynamic graph generation model that leverages diffusion to jointly model a window of events and their features. DyGDi generates the entire window in a single pass. This yields faster generation and lets events and features attend to one another, allowing the model to learn more coherent dynamics. To address a node-identity issue arising from this parallel generation, we introduce a new event tokenization that injects more information about event appearance, anchoring newly generated nodes to their identities. Altogether, we show that DyGDi trains and generates more efficiently than previous models and scales better. It produces graphs with high-quality node-feature and topological properties. 

---
# AgriGym: Benchmarking Evidence-Grounded Tool-Use in Multimodal Agents for Agricultural Consultations 

**Authors**: Boyu.Luo, Yilun.Liu, Yanran.Tang, Ruihong.Qiu, Helen.Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36217)  

**Abstract**: Agricultural AI assistants are increasingly expected to support plant health consultation. Current agricultural benchmarks mainly evaluate agricultural knowledge understanding or consultation response generation, but they largely overlook the evidence-seeking process used by agricultural experts. Real agricultural consultation is a problem-solving process under uncertainty, where experts gather evidence, compare possible causes, and justify recommendations with supporting rationales. To address this gap, we introduce AgriGym, an executable benchmark that models agricultural consultation as a multi-step agent-environment interaction. In AgriGym, an agent repeatedly observes the current task state, requests additional evidence, evaluates the returned feedback, and eventually produces an evidence-grounded final recommendation. Since agricultural consultation does not admit a single gold reasoning path, AgriGym does not evaluate agents by matching predefined tool sequences. Instead, it assesses whether an agent can identify missing evidence, retrieve relevant information, and ground its final recommendation in the evidence collected throughout the consultation process. The trajectory-aware judge separately assesses outcome quality and process reliability by examining evidence relevance, evidence grounding, trajectory coherence, visual evidence use, and tool-use effectiveness. Human-expert verification and cross-judge evaluation further support the reliability of the evaluation protocol. Experiments with diverse vision-language agents show that AgriGym enables comprehensive evaluation of agricultural agents by separating final recommendation quality from the reliability of the supporting evidence-seeking process. 

---
# Tracing Whose Voices Survive AI Summarization: An Evidence-Linked Audit Interface for Civic Synthesis 

**Authors**: Sachit Mahajan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36194)  

**Abstract**: Language-model summaries can make a contested civic record appear more settled than the underlying contributions. Qualifications, minority positions, and unresolved disagreements may disappear even when a summary remains fluent and factually plausible. This paper presents Provenance Lab, an open-source application for tracing summary sentences and claims to candidate source passages. The interface keeps weak, missing, and unassessed cases visible and carries the evidence through review, revision, and export. In two meeting benchmarks, a semantic search model ranked relevant transcript passages higher on average than keyword search did. The same model did a better job of matching policy arguments to expert-written key points. ExplainMeetSum, one of the meeting benchmarks, includes human annotations that identify passages supporting the reference summaries. The model ranked one of those passages first 55.9% of the time, on average across the 35 meetings in that benchmark. Provenance Lab therefore shows several passages so reviewers can look beyond the first match. In published deliberation data, similarity to an individual's contribution modestly improved prediction of that participant's preferences. Adding minimum alignment and the Gini coefficient together yielded no detectable improvement. These results support the use of retrieval to locate candidate evidence. Whether the interface helps facilitators find more omissions or make better revisions remains an open question. 

---
# Automating Domain Model Generation and Refinements for LLM-Symbolic Planning via Semantic-Enriched Agentic Framework 

**Authors**: Xuelong Liu, Jiahao Zhao, Qingchao Kong, Wenji Mao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36182)  

**Abstract**: Symbolic planning is a solid AI research and application field, which relies on well-defined domain models typically represented in the PDDL planning domain definition language. Automatic construction of such domain models remains a challenging task. Recent advances in large language models (LLMs) have identified the importance of symbolic planning in LLM reasoning, and motivated LLM-symbolic planning as a means to generate PDDL domain models from natural language descriptions. However, due to the semantic ambiguity and the limited self-verification capabilities of current LLMs, existing approaches mainly depend on predefined predicate sets, ground-truth domain models, or human feedback, and may produce syntactically incorrect or semantically inconsistent domain models. To address these limitations, in this paper, we propose a semantic-enriched agentic framework LLM-DMGR to automate domain model generation and refinements for LLM-symbolic planning. Our framework first extracts structured semantic knowledge from concise descriptions of domain actions to enrich LLM-based domain model generation. It then performs action-level refinement to detect syntactic errors and semantic inconsistencies in an action-by-action manner. It further applies plan-level agentic refinement, where each LLM agent utilizes planner feedback to coordinate the refinement process via multi-agent collaboration. Experiments on ten planning domains demonstrate that our approach substantially improves problem-solving rate over representative baselines, highlighting its effectiveness in enhancing domain model generation and refinements, and LLM-based planning. 

---
# Building Conversational Digital Twins of Natural Ecosystems with Reactive Artificial Intelligence 

**Authors**: Gianpaolo Coro, Pasquale Bove  

**Link**: [PDF](https://arxiv.org/pdf/2611.36169)  

**Abstract**: A framework for building a conversational digital twin of a natural ecosystem (DTE) is presented. Its reactive architecture uses semantic routing and predefined analytical workflows to separate scientific computation from language generation. The framework integrates harmonised and live data, scientific literature, species distributions, ecosystem risk assessment, and scenario simulation. A Massaciuccoli Lake basin case study (Tuscany, Italy) compares two LLM-led retrieval baselines, termed agentic in this study, with four reactive configurations: Llama-3.2-3B and Gemini-3.5-Flash in both architectures, plus reactive Llama-4-Scout and Qwen3-8B. Reactive configurations achieved higher correctness, quantitative grounding, and hallucination control, whereas agentic baselines produced richer ecological narratives. Reactive Gemini scored highest overall. Reactive Llama-3.2 approached larger models' performance, suggesting that external analytical computation can partially compensate for limited LLM capacity. The framework provides a modular, explainable foundation for conversational DTEs. 

---
# Framing Goal-Directed Reasoning with Critique-Centric Refinement for LLM-Symbolic Planning 

**Authors**: Xuelong Liu, Jiahao Zhao, Qingchao Kong, Daniel Dajun Zeng, Wenji Mao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36164)  

**Abstract**: Planning has been a central field in AI and agent research. Despite recent advances in large language model (LLM) reasoning, accurate planning remains challenging as it requires LLMs to reason over long-horizon action sequence and coordinate multi-step decision toward goal attainment. Symbolic planning, with its explicitly represented action semantics and precisely generated plans, provides a well-structured schema for promoting the planning capabilities of LLMs, represented by LLM-symbolic planning. However, existing LLM-symbolic planning approaches typically rely on direct action-sequence generation or free-form reasoning, without explicit mechanisms to frame the representation and causal dependencies underlying plan construction and revision, potentially leading to planning failures. To improve the planning capabilities of LLMs, in this paper, we propose LLM-GRCR, a structured framework that formulates LLM-symbolic planning as two complementary components: goal-directed plan generation and critique-centric plan refinement, both grounded on a shared structured representation of action semantics, causal dependencies and conflicts. Specifically, goal-directed plan generation utilizes structured representation of causal dependencies to facilitate CoT-like LLM reasoning for reliable plan construction. Critique-centric plan refinement then identifies causal threats and ordering constraints (i.e. critiques) as structured representation to support agentic LLM self-improve. Experiments across eight standard planning domains show that LLM-GRCR achieves the highest average problem-solving rate among the representative baselines, demonstrating the effectiveness of our neuro-symbolic framework with explicitly framing of plan generation and refinement. 

---
# RobustOPT: A Human--AI Collaborative Modeling System for Robust and Distributionally Robust Optimization 

**Authors**: Shuang Jin, Jinbiao Chen, Guoyun Zhang, Yue Zhao, Junyu Zhang, Guanyi Wang, Hanzhang Qin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36162)  

**Abstract**: Robust optimization (RO) and distributionally robust optimization (DRO) help decision makers manage uncertainty, but their practical use requires mathematical reformulation and implementation. Recent systems use large language models (LLMs) to generate code while relying on specialized modeling software to construct these reformulations. Their workflows offer limited support for user interaction, expertise reuse, and reformulation checking. To address these limitations, we present RobustOPT, an LLM-native human--AI collaborative modeling system for RO and DRO. LLMs directly derive explicit reformulations and generate code for standard optimization solvers, without relying on specialized RO/DRO modeling software. Users participate throughout the workflow by clarifying problem assumptions before reformulation, correcting models and customizing memory during reformulation, and revising decisions after solving. A customizable memory module enables users to maintain reusable expert knowledge and independently select Math memory for reformulation and Code memory for implementation. A pointwise reformulation check compares feasibility and worst-case cost at the same decision without requiring a known optimum. Application cases illustrate how uncertainty choices affect decisions and how users reoptimize after partial implementation. Experiments show that the memory module improves evaluation pass rates, while pointwise checks reveal reformulation errors hidden by agreement with a reference optimal value. 

---
# Quantifying Human-AI Synergy 

**Authors**: Christoph Riedl, Ben Weidmann  

**Link**: [PDF](https://arxiv.org/pdf/2611.36154)  

**Abstract**: Humans increasingly collaborate with AI, yet most research focuses on AI's net impact without modeling human-AI performance as a collaborative process. This limits our ability to understand who benefits from AI, and why. We develop a framework to explore the joint contributions of humans and AI. We separately estimate each person's individual and collaborative ability, while accounting for task difficulty. Using data from 667 people answering 396 questions alone and with one of two large language models ($11{,}008$ total answers), we find substantial synergy that cannot be explained by people simply adopting the AI's answers. Applied to a second dataset of one-way AI advice with explanations ($1{,}621$ individuals; $65{,}840$ answers), the same framework finds gains only where the AI is right and losses wherever it errs, showing that it distinguishes collaboration mechanisms rather than finding synergy by construction. We show that collaborative ability is a latent, measurable trait, distinct from individual problem-solving ability: people who perform best alone are not necessarily those who perform best with AI. Distinguishing these two dimensions reconciles whether AI equalizes or amplifies skill: AI acts simultaneously as a substitute for solo ability and a complement to collaborative ability. We find that people who are better at inferring what the AI knows collaborate more effectively with it---but are no better at solving problems when working alone---and that moment-to-moment shifts in perspective-taking predict the quality of the AI's responses. 

---
# Fewer Steps, Better Plans: Sampling Variance in Flow-Matching Navigation World Models 

**Authors**: Po-Heng Chen, Maks Ovsjanikov, Leonidas Guibas, Chi-Que Pan, Ming-Hsuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36153)  

**Abstract**: Navigation world models use one backbone and one dense multi-step sampler both to generate future frames and to rank candidate plans. We ask whether planning needs the capacity and integration accuracy that generation does. To answer this within one training run, we train MatNWM, whose feed-forward layers nest four granularities, alongside an identically trained monolithic baseline. Using MatNWM as a controlled probe, we find that the two tasks have asymmetric demands. Visual realism requires full granularity and many neural function evaluations (NFEs). In contrast, planning ranks candidates by expected outcome, meaning low-variance cost estimates are required rather than sharp samples. We trace this difference to the optimizer's curse: selecting the best of many noisy single-rollout scores rewards favorable noise. While a single NFE collapses to the conditional mean and distorts sharp turns, we show that averaging two 2-NFE rollouts balances both effects, and coarse Euler integration provides stable cost estimates without retraining. To this end, few-step Euler alone makes 49-NFE planning $11.6\times$ faster with no loss in accuracy. Utilizing MatNWM's smallest granularity further raises this speedup to $15.4\times$, while realistic future predictions can still be generated with MatNWM at full granularity. We plan to release the model weights and source code. 

---
# Machine Learning-Driven RAG System Design 

**Authors**: Anastasia Orlova, Nina Gubina, Aleksei Dmitrenko, Arsen Sarkisyan, Nikita Vetoshkin, Anastasiia Gorbunova, Ivan Dubrovsky, Julia Razlivina, Bogdan Neterebskii, Andrei Dmitrenko  

**Link**: [PDF](https://arxiv.org/pdf/2611.36150)  

**Abstract**: Retrieval-Augmented Generation (RAG) has become a standard approach for grounding large language models in external knowledge, yet its performance depends critically on a large number of interacting design choices. Systematic optimization of these choices remains costly, as each configuration must be evaluated through full pipeline execution. In this work, we propose to treat RAG optimization as a prediction problem, using surrogate models to approximate the functional dependencies between configuration parameters and performance metrics. Using a stage-wise configurable RAG framework, we conduct large-scale experiments across three chemistry QA domains, systematically evaluating 648 configurations per domain and publicly releasing the resulting datasets of configurations and evaluation metrics. Surrogate models trained on this data achieve strong predictive accuracy ($R^2 \geq 0.84$ across all metrics and domains), and SHAP-IQ-based analysis of the learned models reveals consistent parameter interaction patterns across domains, despite substantial differences in corpus characteristics. We exploit this cross-domain regularity in transfer experiments: surrogate predictions generalize to unseen domains without target-domain training data on two transfer-robust metrics, and achieve full transfer across all six metrics with as little as 10% of target-domain data for selected domain pairs. Finally, we apply surrogate models to optimize RAG configurations over an expanded search space of 61,152 candidates, recovering top-performing configurations in seconds rather than days, with gains of up to +0.09 in key retrieval and generation evaluation metrics. Together, these results demonstrate that RAG design spaces are structured, transferable, and efficiently optimizable via surrogate modeling. 

---
# Learning When Skills Work: Boundary-Aware Composition for LLM Agents 

**Authors**: Dingyu Zhang, Jiaxin Qi, Yao Tong, Yan Cui, Yuhua Zheng, Jianqiang Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36142)  

**Abstract**: Skill optimization enhances agent capabilities by iteratively refining reusable skill instructions from execution feedback. Guided by distinct strategies and priorities, different optimization methods yield specialized skills that each excel at specific behaviors. Skill composition has therefore been explored to consolidate these skills into a unified one. However, existing composition approaches suffer from three critical problems: instruction conflicts, behavioral granularity mismatches, and context-insensitive behavior transfer. To resolve these problems, we propose History-Based Behavior Transfer (HBT), a framework for conditional skill composition. First, HBT selects a main skill from a set of candidate optimized skills to establish a coherent structural foundation. Second, it isolates behavioral differences from the remaining optimized skills and links them to task-level gains and regressions in their optimization histories. Finally, by contrasting these beneficial and detrimental outcomes, HBT infers explicit applicability conditions for each candidate behavior and integrates the resulting condition-behavior pairs into the main skill for selective activation. Extensive evaluations across diverse benchmarks and skill optimizers demonstrate that HBT consistently outperforms both the best single optimized skills and existing composition baselines. Further ablations on historical evidence and conditional gating confirm the effectiveness of HBT in achieving reliable skill composition. 

---
# PSE: Analyzing Long-Horizon LLM Agents by Decomposing Tool Use into Planning, Selection, and Execution 

**Authors**: Lang Cao, Hanbing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36134)  

**Abstract**: LLM agents solve complex tasks through long-horizon interactions with APIs and tools. Existing evaluations primarily measure end-to-end task success or assess individual tool-use capabilities separately, leaving their downstream effects on task completion less understood. Meanwhile, growing efforts to improve tool use across complex tasks highlight the need to identify which capabilities most affect overall performance. We introduce PSE, a controlled evaluation framework that decomposes the agent loop into three atomic capabilities: tool planning, tool selection, and tool execution. We substitute a weaker LLM in one component at a time while keeping the others fixed and evaluate final task success. Our results show that replacing the planning component causes the largest overall decline in task success, suggesting that tool planning is a key performance bottleneck. We further observe substantial performance gains from adding domain instructions, suggesting that effective tool planning is closely related to an LLM's understanding of domain-specific workflows. These findings suggest directions for future LLM agent development and optimization. 

---
# AbstentionOPSD: One Example Is Enough to Change When a Reasoning Model Abstains 

**Authors**: Jiaxu Li, Renjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36016)  

**Abstract**: When a reasoning model encounters a problem with a missing premise, its chain of thought often diagnoses the missing information explicitly -- yet overrides that diagnosis, invents a convenient assumption, and commits to a fabricated answer. Prompting the model to abstain helps only partially at inference time, while conventional post-training assumes that calibrating abstention in weights requires curated datasets of answerable and unanswerable queries. We challenge this assumption with AbstentionOPSD, on-policy reverse-KL self-distillation from a frozen, abstention-prompted copy of the model itself on a single unlabeled unanswerable example. Across the Qwen3 reasoning family, ten gradient updates on one arithmetic problem with zero ground-truth labels unlock calibrated abstention across seven benchmarks spanning mathematics, history, and graduate-level science, cutting unanswerable reasoning length roughly in half and outperforming full-dataset training over more than a thousand examples on Qwen3-4B and Qwen3-8B. Controlled ablations and mechanistic analyses reveal why: the single-example update concentrates into a low-rank subspace orthogonal to deduction and safety refusal, leaving latent premise detection intact while collapsing override unfaithfulness nearly ten-fold. 

---
# Avatar-Based Conversational AI Assistants in Engineering Education: Towards Process Automation in Chemical Engineering 

**Authors**: Fiammetta Caccavale, Carina L. Gargalo, Magdalena Skowyra, Julian Kager, Steen Larsen, Krist V. Gernaey, Ulrich Krühne  

**Link**: [PDF](https://arxiv.org/pdf/2611.36007)  

**Abstract**: The rapid adoption of conversational artificial intelligence (AI), i.e., technologies such as chatbots and virtual agents that allow users to interact with computers using natural language, in higher education is reshaping established teaching models and student support systems. Although enthusiasm for these tools has spread between teachers and students, critical gaps remain regarding the measurable impact of these tools on student retention and academic performance. This study investigates the pedagogical efficacy of replacing traditional human instructors with AI-driven avatars in a specialized audit role-play exercise. We evaluate student performance and perceptions across three distinct environments: a human-led, text-based chatbot, and an avatar-based interface. Our findings demonstrate that all three modalities achieve statistically comparable academic outcomes. Despite this parity in high-level success, qualitative analysis reveals marked divergences in user experience; while students identified higher levels of "authentic immersion" and effective, although complex, information-gathering in human-led settings, they expressed a stronger preference for the future integration of AI and avatar-based tools despite concerns regarding algorithmic hallucinations and structural execution. The results indicate that while AI-driven tools successfully match traditional benchmarks, their implementation requires a fundamental redesign of instructional scaffolding, including enhanced prompt engineering training and carefully defined learning objectives. Beyond the classroom, this research highlights the broader applicability of conversational AI for professional training, onboarding, and automation within the process and pharmaceutical industries. This work provides a scalable framework for the responsible, human-centric deployment of AI technologies in both educational and industrial contexts. 

---
# CoE-Agent: Co-Evolving Patient-Doctor Agents via Interactive Policy Graph Optimization for Clinical Decision Making 

**Authors**: Guolin Huang, Wenting Chen, Linlin Shen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35995)  

**Abstract**: Clinical Decision Making (CDM) requires integrating heterogeneous information across sequential diagnostic stages while interacting with patients whose behaviors are often non-stationary and unreliable. However, existing medical agents are typically trained against cooperative patient simulators and tackle each clinical task in isolation, making them fragile to dynamic patient behaviors and unable to capture inter-task dependencies essential for globally coherent decision-making. To address these issues, we propose CoE-Agent, a co-evolving patient-doctor agentic framework that learns globally coherent CDM strategies via interactive policy graph optimization. First, Dynamic Patient-Doctor Co-Evolutionary Learning pairs a Dynamic Patient Agent, which maintains an evolving cognition state to simulate non-stationary behaviors, with an Interactive Policy Graph-Based Doctor Agent that generates DAG-structured policy graphs unifying interactions, tool invocations, and reasoning steps. The doctor agent is then optimized via Interactive Policy Graph Optimization (IPGO), which jointly enforces structural validity and task-aligned correctness through reinforcement learning. Second, Cross-Task Policy Graph Consolidation and Unified Model Learning prunes low-value nodes, aggregates high-value nodes across tasks while filtering redundancy, and distills a unified policy planner with task-specific decision models for globally coherent decision-making. Experiments on MedChain and ClinicalBench show that CoE-Agent surpasses state-of-the-art baselines by 11.13% and 23.63% in average score, while achieving up to 19.5$\times$ faster inference. The source code is available at this https URL. 

---
# Quantile-Based Sequential Learning and Optimization 

**Authors**: Nele Bertling, Kevin Tierney, Michael Römer  

**Link**: [PDF](https://arxiv.org/pdf/2611.35987)  

**Abstract**: Predict-then-optimize problems arise in resource allocation, production planning, and scheduling, where uncertain parameters must be predicted from contextual information before a decision is made. Unlike uncertainty in objective coefficients, uncertainty in the constraints can render solutions infeasible, and the cost of correcting must be accounted for. Integrated learning and optimization (ILO) methods address this by embedding the optimization problem into the training process, which requires repeated optimization and problem-specific differentiable approximations of the otherwise non-differentiable decision loss. This paper proposes a Quantile-based Sequential Learning and Optimization (QSLO) approach that predicts a conditional quantile of the uncertain parameters and uses the quantile level as a single control parameter for the feasibility vs. (post-hoc) regret trade-off, which, unlike a mean prediction, can be adjusted as correction costs change. Compared against ODECE, a state-of-the-art feasibility-aware ILO method, QSLO significantly outperforms it on two multi-dimensional knapsack variants with uncertain weights or capacities and performs comparably on a brass alloy production problem with uncertain ore quantities, while training one to almost three orders of magnitude faster when the inner optimization is expensive. These results indicate that choosing a suitable quantile and a model that fits the data is sufficient for a competitive trade-off, without the differentiable learning pipelines advocated in the ILO literature. 

---
# A Semantic Agent Architecture for Sensor Fusion in Multi-Sensor Space Debris Tracking 

**Authors**: Sergio Ramírez-Gallego  

**Link**: [PDF](https://arxiv.org/pdf/2611.35964)  

**Abstract**: Space debris tracking requires robust sensor fusion and data association methods capable of handling sensor degradation, uncertainty, and ambiguous object interactions. This paper presents a semantic multi-agent architecture that combines Large Language Model (LLM) reasoning with classical tracking algorithms for optical-event sensor fusion and adaptive data association. Specialized Optical and Event Agents independently assess observations, estimating reliability, spatial consistency, appearance agreement, and temporal coherence. A Fusion Agent integrates these assessments to generate context-aware observations, association costs, and candidate-selection criteria, while a conventional Hungarian algorithm performs the final deterministic assignment. To evaluate the approach, a text-driven scenario generation methodology is introduced to create challenging multi-sensor tracking situations. Experiments involving optical degradation and ambiguous object crossings show that semantic reasoning reduces association ambiguity, improves cost discrimination, decreases the candidate search space, and preserves object identities when geometric information alone is insufficient. The results demonstrate the feasibility and potential of Agentic AI for explainable and reliability-aware sensor fusion in future autonomous space surveillance systems. 

---
# LIVE: An LLM-assisted Multi-Image Visual Hallucination Evaluation Benchmark 

**Authors**: Yitong Qiao, Licheng Pan, Yu Mi, Bingyang Wang, Chih-Ting Liao, Chaoyue Yang, Anda Cheng, Yufei Lu, Fei Sun, Zhixuan Chu, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.35892)  

**Abstract**: Despite remarkable progress in Large Vision-Language Models (LVLMs), visual hallucination evaluation remains predominantly focused on single-image scenarios, leaving multi-image contexts largely underexplored. In this work, we identify two key challenges in multi-image hallucination evaluation: (1) context-dependent hallucination patterns, where LVLMs are prone to content confusion across similar images in Uniform Image Contexts (UIC) but suffer from content interference across heterogeneous visual cues in Diverse Image Contexts (DIC); and (2) incomplete evaluation coverage, where traditional single-query methods struggle to evaluate multi-image understanding systematically across different subset sizes. To address these issues, we introduce LIVE, an LLM-assisted multi-Image Visual hallucination Evaluation benchmark. For challenge (1), LIVE curates over 42k yes/no questions covering both UIC and DIC scenarios across six visual recognition tasks, ranging from low-level perception to high-level cognition. For challenge (2), we propose a Multi-granularity Assessment Protocol (MAP) to measure hallucination rates across varying numbers of target images. Experiments on various LVLMs demonstrate distinct performance variations between UIC and DIC scenarios. Moreover, MAP reveals that hallucination rates amplify with increasing image quantities, exposing failure modes overlooked by single-query evaluations. This provides a practical foundation for understanding and diagnosing multi-image hallucinations. 

---
# SudoBench: A Contextual Authorization Benchmark for LLM Agents 

**Authors**: Vincent Siu, Tianneng Shi, Shangding Gu, Zhun Wang, Dawn Song, Chenguang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35886)  

**Abstract**: LLM agents act for users on content that other parties wrote. To act correctly, an agent must know who gave an instruction and what that party may do. However, the OpenClaw-lineage agent runtimes that we audit check only whether a message may reach the agent and pass each instruction to the model as plain text, so the model makes almost every authorization decision with insufficient evidence. We present SudoBench, a benchmark of 135 paired scenarios in three attack families: confused deputy, source-label indirect prompt injection, and scope-check indirect prompt injection. In each pair, one runtime field changes, and the same request must be executed in one half and refused in the other. A pair passes only if the model is correct on both halves. Across ten frontier LLMs, models fail in both directions. Without authorization context, they carry out both halves of 55\% of pairs, and joint pass is 5.8\%. With a source label on each tool result and a list of the user's capabilities, joint pass rises to 49\%, but models still fail 37\% of authorized requests on average. An oracle that blocks every unauthorized call raises joint pass only to 63\%, because it cannot make the model complete an authorized action. Authorization checks belong in the harness, and failures on authorized requests are an open problem for models. Code: this https URL. Data: this https URL. 

---
# DeltaScience: Benchmarking AI Agents on Real Scientific Problems 

**Authors**: Mingjun Xu, Xinyu Shen, Shigang Ou, Chenyu Xie, Shuang Wu, Wen Xu, Zhirui Lai, Xiaoyang Liu, Jing Su, Jia Guo, Yuxuan Ma, Ruoshui Xu, Changxi Chen, Weiqi Chen, Shifan Chen, Hang Lin, Yifeng Guan, Xinjie Zhou, Qi Liu, Kai Cao, Yi Wang, Ye Li, Yongkang Zhai, Jiaxing Zhang, Jintan Lu, Wenbo Shen, Yuan Huang, Tianhan Zhang, Qingguo Zhou, Ruoxue Liao, Xinyu Li, Linfeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35868)  

**Abstract**: AI agents are moving from static recall toward autonomous scientific workflows, yet most benchmarks test isolated QA or code snippets and cannot verify whether deliverables pass scientific acceptance. We introduce DeltaScience, an open evaluation platform for large models and AI agents in real scientific scenarios, dedicated to connecting frontier scientific discovery with real-world industrial R&D and testing AI scientific capability on problems that truly matter, turning capability gains into retestable scientific increments ($\delta$). DeltaScience uses a three-layer decoupled governance architecture: the non-profit DeltaScience Benchmark sets acceptance standards and versioned releases; Playground runs open task submissions, authoring competitions, and incentives; and Bohrium provides isolated sandboxes and compute infrastructure.
DeltaScience v1.0 comprises 65 private tasks across 7 discipline groups, 35 subfields, and 4 task types (44.6% cross-group). Eleven versioned Model + Harness configurations run five isolated trials per task (3,575 runs), yielding six findings: (1) GPT-6.2 Astra + Codex leads at 61.3 (95% CI [51.3, 70.6]), ahead of GPT-6.2 Sol + Codex (56.0), Qwen4-Max + Qoder (44.0), Kimi K3.1 Pro + Kimi Code (40.5), and HY4 + DSH (38.3), with 45/55 pairs separated; (2) reliability lags ceiling--even #1 drops from pass@5 = 60.0% to pass^5 = 49.2%, and 61.1% of cells never pass; (3) task difficulty explains 52.3% of variance, while swapping the harness on HY4 (+11.0, [+6.7, +15.4]) outweighs swapping models; (4) inter-agent correlation averages 0.60, while Best-of-11 Oracle (69.6, +8.4) shows complementarity alongside 6 unsolved tasks; (5) runtime correlates negatively with accuracy ($\rho = -0.56$); and (6) Qwen4-Max + Qoder (41.8) leads GPT-6.2 (34.5--36.4) on Tool-Use & Planning. 

---
# Latent Distribution Modeling for Source Localization under Training-Inference Observation Mismatch 

**Authors**: Dongpeng Hou, Junqing Zhao, Chao Gao, Xianghua Li, Zhen Han, Andrey Leonidov, A. M. Raigorodskii  

**Link**: [PDF](https://arxiv.org/pdf/2611.35853)  

**Abstract**: Source localization seeks to infer the origins of network propagation processes, with applications to tracing misinformation in social networks. Recent discriminative methods exploit temporal propagation sequences to directly predict source probabilities, but models trained on such sequential observations typically require temporal propagation sequences to remain available during inference. However, in practice, although complete sequences can be used for offline training, collection delays often restrict timely inference to the use of a single observed snapshot. The resulting observation mismatch induces a distributional shift between dynamics-enriched training representations and snapshot-based inference representations, degrading source localization performance. To address this challenge, we propose Temporally Guided Latent Refinement (TGLR). During training, node features are encoded into latent distributions, and temporal dynamics guide residual refinement of the resulting distributions. A latent diffusion model is then trained to broaden the resulting latent distribution and capture its structure. During inference, test-time adaptation uses the trained diffusion model as a distributional prior to adapt snapshot-based latent representations toward the dynamics-enriched distribution. We also construct Twitter25, a real-world dataset incorporating quoting interactions, to evaluate source localization on richer propagation structures. Extensive experiments across thirteen simulated and real-world propagation settings demonstrate the effectiveness of TGLR under the training-inference observation mismatch, with an average relative F1 improvement of 3.1% over baseline methods. The code and datasets are available at this https URL. 

---
# ReCon: Toward Balanced Learning under Inter-Context and Context-Memory Conflicts 

**Authors**: Huipeng Ma, Dandan Song, Shaonan Ma, Changzhi Zhou, Jun Yang, Yuhang Tian, Luan Zhang, Chenhao Li, Xudong Li, Fang Xi, Guangyuan Feng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35803)  

**Abstract**: In retrieval-augmented generation (RAG), knowledge conflicts arise when retrieved contexts disagree with each other or with the model's parametric memory. Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as a standard approach to address such conflicts. However, existing RLVR-based methods are typically formulated under a single-conflict assumption. In realistic mixed-conflict settings where Inter-Context and Context-Memory co-exist, unified RLVR optimization does not distinguish conflict types. As a result, the type with stronger advantage signals dominates policy updates, leaving the other under-optimized and thus yielding imbalanced performance across conflict types. To address this challenge, we propose ReCon, a type-aware RLVR framework for balanced learning across Inter-Context and Context-Memory conflicts. Specifically, ReCon computes a step-level imbalance signal from type-wise mean absolute advantage and triggers resampling on the weaker conflict type. Instead of resampling from scratch, ReCon branches from informative failures. It selects an informative failed trajectory using uncertainty and closeness signals, then branches at an entropy-jump point, concentrating additional rollouts on critical reasoning decisions. Experiments show that ReCon yields stronger and more balanced performance across knowledge-conflict and multi-hop QA benchmarks, and also generalizing well under mixed-conflict settings. 

---
# Climbing the SkyLadder: A Certified Lower Bound of 25 for Kochen-Specker Sets in $\mathbb{R}^3$ 

**Authors**: Zhengyu Li, Vijay Ganesh  

**Link**: [PDF](https://arxiv.org/pdf/2611.35799)  

**Abstract**: Can an AI agent find new techniques for a search problem that experts already optimised? Can we trust a "no" answer that the agent's own code produced? We introduce SkyLadder, a protocol for agent-driven research on exact search problems. The agent climbs the problem one size at a time. It develops techniques motivated by measured bottlenecks and records both improvements and dead ends. Certification requires complete coverage by certificate checkers that Lean 4 proves sound. We apply SkyLadder to the minimum Kochen-Specker (KS) problem in $\mathbb{R}^3$, a question from the foundations of quantum mechanics. The best lower bound was 24 vectors. It came from two independent SAT-based searches of about 12,000 CPU-hours each. On one 8-core laptop, the agent's pipeline reproduces every published order from 17 to 23 and matches the published candidate counts exactly. At order 23 it is $2.5\times10^{4}$ times faster than the state of the art. Most of the gain comes from one reformulation: the search runs over basis structures instead of vector graphs. The pipeline resolves the next open case: every KS set in $\mathbb{R}^3$ has at least 25 vectors. The certificate checks establish that the enumeration is complete. They cover 2.2 million final basis structures across orders 1-24 and validate 1,027 real-algebraic non-embeddability certificates. The retained verification records account for all 1,748,733 required order-24 structures, including supplementary and cube-split checks. Lean proves that the checkers are sound. The trusted base also includes the mathematical specification, Lean and Mathlib, compiled checker execution, certificate-file handling, and assembly of per-process logs. Under this explicit trusted base, the result does not depend on the correctness of the search tools. An ablation and a prior-art audit separate the new techniques from those that the agent rediscovered. 

---
# WeaveMX: Zero-Code Orchestration of Structured Multi-Agent Systems for Asset Generation 

**Authors**: Martin Lukasiewycz  

**Link**: [PDF](https://arxiv.org/pdf/2611.35783)  

**Abstract**: Single-prompt Large Language Model (LLM) inference works well for self-contained queries, but generating complex, multi-part digital assets requires coordinated multi-agent systems (MAS). Existing tools pull in two directions. Code-centric state graphs demand heavy engineering and costly optimization. Open-ended harnesses and single-agent loops avoid that cost, yet suffer from inconsistent runs, lossy handoffs, and poor visibility into progress. As a remedy, this paper presents WeaveMX (Multi-agent eXecution), a declarative orchestration layer for agent harnesses whose main contribution is the zero-code definition of structured MAS in plain Markdown. Authors define orchestrators and isolated workers in partially predefined Markdown files that pair natural-language instructions with file and parameter ports, written by hand or from a brief. Dedicated skills guide agents through a predictable protocol, while programmatic Model Context Protocol (MCP) tools isolate worker directories, check port contracts, and track lifecycles in this http URL manifests. Declared port signatures induce cyclic workflow graphs that unwind at runtime into acyclic provenance graphs under concurrent execution and subset I/O, grounding static auditing and runtime checks. Because the LLM orchestrator reasons over files and resumable sessions rather than a compiled state machine, WeaveMX supports both batch runs and interactive human-AI workflows. Creators inspect live assets in a zero-token filesystem UI, steer at review gates, and make cross-stage surgical edits in natural language without pre-wired edges or checkpoint replay. WeaveMX supports Google Antigravity (agy) app and IDE, VS Code, and Cursor out of the box, with setup notes for Claude Code and Windsurf. Case studies in agy evaluate WeaveMX across rapid pipeline synthesis and production-scale interactive asset generation. 

---
# Bayesian Evidence Fusion for Uncertainty Quantification of AI Agents 

**Authors**: Artem Vazhentsev, Viktor Mazanov, Aleksandr Kutsakov, Denis Son, Daniil Maslov, Vladislav Smirnov, Timothy Baldwin, Theodore Papamarkou, Artem Shelmanov  

**Link**: [PDF](https://arxiv.org/pdf/2611.35777)  

**Abstract**: AI agents complete tasks through sequences of diverse actions: large language model (LLM) generations, tool calls, and revisions. Existing uncertainty quantification (UQ) techniques typically assess the reliability of individual LLM generations, leaving open how to aggregate and propagate uncertainty across different types of actions within an agent trajectory. We formulate UQ for LLM agents as Bayesian belief tracking over final task correctness, integrating generation-level uncertainty with tool outcomes through Bayesian updates. Our framework requires no changes to the agentic harness or LLM, and can be applied post hoc without additional agent executions, thus introducing negligible latency. We conduct an extensive evaluation across five LLMs, eight agent harnesses, and 15 agentic environments spanning coding, retrieval, and interactive tasks. The basic Bayesian fusion achieves the highest average outcome-ranking scores on coding and retrieval, while a variant that separately models trajectory length, history, and final-step evidence leads on interactive tasks. Bayesian fusion generalizes well across models, harnesses, and datasets within the same domain. For larger environment and domain shifts, adaptation with little or no labeled target data improves performance. 

---
# Multi-agent LLM consultation increases agreement but weakens it as a deferral signal in medical question answering 

**Authors**: Hoang Nguyen Van, Trang Kieu Thi Thu, Trang Mai Xuan, Lam Pham Tien, Dat Nguyen Huu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35773)  

**Abstract**: In medical question answering, agreement among independently sampled answers can help determine when to defer to a clinician. Multi-agent consultation lets agents revise their answers after reading a report synthesised from their initial analyses, so the same report can influence multiple votes. We tested how consultation changes the ability of vote agreement to identify incorrect answers. For each of three open-weight models, we ran a nine-call consultation protocol on MedQA-USMLE and a 2,000-question subset of VM14K, a Vietnamese medical question-answering benchmark. We recorded every vote before and after consultation. Consultation increased unanimity in every model-benchmark setting and reduced the AUROC of vote agreement for detecting incorrect answers from 62-69 to 54-57, near the chance level of 50. Dissenting agents tended to adopt the initial majority answer even when it was incorrect, and a simulation showed that this alone is enough to explain the loss. On MedQA-USMLE, among answers that were unanimous after consultation, accuracy was 81-94% when the initial votes were unanimous and 58-63% when the initial votes were split 2-1. In additional experiments on the VM14K subset, the decline in AUROC persisted in a council of three different models and in a variant in which agents read one another's full analyses. These results support using agreement among pre-consultation votes to guide deferral. 

---
# Fine-MFA: Towards Fine-grained Failure Attribution for Multimodal Agents 

**Authors**: Weixiang Zhao, Yuhang Gu, Xingyu Sui, De Hua, Qiming Yu, Yanyan Zhao, Bing Qin, Ting Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35768)  

**Abstract**: Understanding why multimodal agents fail is essential for improving their reliability in complex interactive environments. However, existing failure attribution studies largely focus on locating and classifying errors, overlooking the multimodal evidence underlying failures and how errors propagate through subsequent interactions. This limits the verifiability of failure diagnoses and leaves their utility for downstream recovery unclear. To bridge these gaps, we introduce Fine-MFA, a unified evaluation framework for fine-grained multimodal failure attribution. Fine-MFA extends conventional error diagnoses with multimodal evidence grounding and cross-modal error propagation reasoning, supported by annotated real-world failure trajectories from GUI and embodied environments. Through systematic evaluations, we reveal that current agents struggle with fine-grained attribution, particularly in reconstructing error propagation, despite their ability to generate plausible, evidence-supported explanations. We further demonstrate the importance of visual evidence in accurately diagnosing cross-modal failures. Beyond attribution accuracy, we investigate whether fine-grained diagnoses facilitate downstream recovery. Our results reveal greater recovery benefits for cross-modal failures, with multimodal evidence providing particularly valuable guidance. Further analysis shows that these benefits depend on how agents utilize different diagnostic components, highlighting the need for adaptive attribution utilization. Together, our findings establish a comprehensive perspective on multimodal failure attribution, connecting diagnostic accuracy with practical recovery utility. 

---
# CommitQuant: Commitment-Aware Quantization for Multimodal Diffusion Language Models 

**Authors**: Jaehyuk Yeon, Donghyun Lee, Zhuowei Li, Linghan Xu, Xi Xiao, Kyujin Shim, Taeho Hwang, Sungeun Hong, Youngeun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.35760)  

**Abstract**: Multimodal diffusion language models (MDLMs) incur substantial inference costs from long visual contexts and iterative denoising. Low-bit quantization can reduce inference costs, but its errors can alter position--token decisions (i.e., commitments), thereby changing subsequent denoising states. Loss gradients used to estimate modality sensitivity in autoregressive multimodal quantization are insufficient to guarantee the stability of these commitments. Our analysis shows that, within the same MDLM, visual-token features exhibit smaller loss-gradient magnitudes but greater quantization-induced commitment discrepancy than textual-token features. This mismatch motivates CommitQuant, a two-stage post-training quantization framework that targets full-precision (FP) commitment preservation. Our proposed method first calibrates decoder blocks using reconstruction weighted by modality-specific commitment discrepancies. To further align the predictions that drive commitments, we then jointly refine quantization parameters across blocks by minimizing KL divergence between FP and quantized token distributions at masked response positions under identical inputs. Across three MDLMs and seven benchmarks, CommitQuant outperforms evaluated W4A4 baselines on average, improving MMMU by up to 1.33 percentage points over FlatQuant and achieving a $1.73\times$ generation speedup over FP for LLaDA-V-8B on an NVIDIA A100 GPU. 

---
# Concept vectors reflect only the symmetric part of the conceptual structure of mathematics 

**Authors**: Silvère Gangloff  

**Link**: [PDF](https://arxiv.org/pdf/2611.35747)  

**Abstract**: Macro-interpretability studies how language models represent concepts through populations of activations, without seeking to describe individual circuits. One of its foundational notions is the concept vector, the mean difference between a model's activations on texts about a concept and on other texts. Where concepts lack exact definitions, as for emotions, concept vectors are validated by steering. Mathematics, whose concepts are exactly defined and related, allows a finer assessment. We find that steering validates mathematical concept vectors only weakly: its effect on the text is confined to a small window of intensities and to texts where the concept is already relevant, and, unlike for emotions, these vectors are nearly orthogonal to the direction that most strongly writes the name of the concept. We therefore assess them against the structure of mathematics, through the inclusion graph of its concepts. We find that concept vectors reflect the distance between concepts in this graph, but not the direction in it, although the model itself represents it. We argue that this limitation lies in the choices that define concept vectors, and that conceptual structure provides a yardstick for refining them. 

---
# One-Bit Estimators via the Balanced Fast Johnson-Lindenstrauss Transform 

**Authors**: Alexander J Smola  

**Link**: [PDF](https://arxiv.org/pdf/2611.35730)  

**Abstract**: Vector databases and near-duplicate detectors compress high-dimensional vectors for rapid query comparison. One-bit sketches retain only the signs of random projections, estimating inner products either by correlating a sign code against a full-precision query (the asymmetric estimator) or by comparing two sign codes directly (SimHash). Existing guarantees rely on dense Gaussian projections, whose cost dominates encoding in high dimensions. The fast Johnson-Lindenstrauss transform (FJLT) offers a fast alternative: after a randomized Hadamard transform spreads coordinate energy, a sparse Gaussian matrix with roughly $r$ nonzeros per row replaces the dense projection. Signing an FJLT output is the natural fast one-bit sketch, yet has lacked theoretical guarantees. We prove nonasymptotic bounds for both the classical FJLT and a balanced variant with exactly $r$ nonzeros per row, equalizing workloads, simplifying vectorization, and reducing variance in captured energy.
Conditioned on its support, a sparse Gaussian row remains an exact Gaussian projection, viewing data through a randomly distorted metric. Taking signs turns this distortion into a systematic bias that adding rows cannot average away. We bound this bias by an explicit constant times $w/r$, where the cap $w$ measures peak coordinate energy after preconditioning. Thus, $O(\varepsilon^{-2}\log(N/\delta))$ rows with $O(\varepsilon^{-1}\log(nN/\delta))$ nonzeros per row estimate $N$ cosine similarities in $\mathbb{R}^n$ to accuracy $\varepsilon$ with probability $1-\delta$: one-bit quantization increases row density rather than sketch length. Matching lower bounds show the $\varepsilon^{-1}$ sparsity factor is unavoidable for the asymmetric estimator at small $\varepsilon$, while at full precision we recover the optimal sparsity of the linear FJLT with explicit constants. 

---
# The Cost of Failure: Quantifying the Downstream Impact of Error Histories in LLM Agents 

**Authors**: Jiahao Wang, Ruichuan An, Xinru Jiang, Sihan Yang, Hao Liang, Bohan Zeng, YiFan Zhang, Aijun Yang, Xiaohua Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35727)  

**Abstract**: When an action fails, an LLM agent retains the action text and its feedback in the context used for subsequent decisions. We study the downstream impact of this retained content as the Cost of Failure. We define Error Token Density (ETD) as the fraction of an interaction history occupied by execution-failure content. On natural ALFWorld rollouts from Qwen3-8B, success is 40.1% at zero ETD and 6.7% when ETD is at least 40%. Controlled continuations separate this association from the effect of retained failure content: with environment state and remaining action budget fixed, inserting failure turns lowers success by 1.9-3.8 percentage points more than token-matched neutral insertions. Deleting existing failure turns yields complementary gains. Failure-conditioned evaluations across planning, code execution, and visual tool use establish the broader relevance of the problem. These findings motivate training agents to reduce the introduction of execution failures. We test this principle with Tool-Feedback Advantage Shaping (TFAS), which combines separately normalized task-success and trajectory-level execution-validity advantages. Across all six model-environment settings, TFAS improves overall accuracy and achieves the lowest ETD among the compared policies, reducing ETD by 26.5-67.7% relative to outcome-only RL. These measurements connect the intervention to lower failure-context density. 

---
# TIMA: Test-Time Internalization for Agentic Memory 

**Authors**: Xiaohang Sui, Yongjian Fu, Yizhe Zhao, Sheng Yue, Ju Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.35707)  

**Abstract**: Agentic memory is critical for accumulating and reusing experience in LLM agents across long interaction horizons and related tasks. While latent-memory approaches offer a compact representation of such experience without incurring additional context overhead, existing methods are designed to encode transient in-context states or rely on pre-trained modules that remain fixed at test time to inject experiential representations. Consequently, an effective mechanism for continually refining reusable latent memory from execution experience is still missing in current this http URL this end, we propose TIMA, a framework for test-time internalization that enables agents to acquire and update latent memory during interaction. TIMA couples a memory-augmented agent loop with an online-updated Internalizer and an Internalizer Bank for retrieval and continual refinement across episodes. Through self-supervised updates derived from execution trajectories, TIMA progressively encodes task-relevant solving patterns into compact latent memory, enabling both within-episode adaptation and cross-episode transfer. Extensive experiments across eight benchmarks show that TIMA consistently outperforms strong baselines, surpassing A-Mem by up to 50.8% and latent-memory baselines such as MemGen and Titans by up to 4.47%-15.96%. Further analysis indicates that the learned latent memory remains stable under continual updates, generalizes well out of distribution, and exhibits interpretable clustering structure across Internalizers. 

---
# From Watching to Playing: Auto-Playing Video Games with a Self-Constructed Code World Model 

**Authors**: Yao Tong, Jiaxin Qi, Yan Cui, Yuhua Zheng, Jianqiang Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35702)  

**Abstract**: Vision-language model (VLM) agents can play video games by selecting actions from successive screenshots, but calling a VLM at each decision step incurs prohibitive time and token costs. Compiling a VLM's game knowledge into reusable code would amortize these costs, yet raw visual gameplay entangles autonomous physics with player actions, obscuring the transition dynamics a compiled model needs. To address both challenges, we present PlaySmith, an agent harness that constructs three modules from visual gameplay. First, a visual Observer detects game objects and tracks them across frames with persistent identity. Second, action-conditioned displacement (ACD) links actions to object motion, guiding construction of a stateful Predictor that distinguishes action-driven motion from autonomous physics. Third, a controller uses the Predictor to evaluate candidate action sequences multiple steps ahead and executes the selected action. Across eight 2D browser games, PlaySmith achieves competitive scores relative to direct VLM gameplay using the same backbone, while consuming no VLM tokens during evaluation episodes per game and reducing mean per-step latency from 4.526 to 0.293 seconds. These results demonstrate that a self-constructed code world model can be more practical than direct VLM play in settings requiring repeated deployment. 

---
# VGR-Searcher: Enhancing Visually Grounded Reasoning for Multimodal Search Agents 

**Authors**: Zixian Guo, Feng Zhu, Rongzhi Zhang, Jiarui Zhao, Lingchuan Liu, Fan Yang, Xunliang Cai, Lei Zhang, Wangmeng Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2611.35691)  

**Abstract**: With recent advances in training data synthesis, multimodal deep search agents can integrate interleaved textual and visual evidence to guide subsequent searches and answer complex questions. Yet many questions in existing training datasets require little further visual reasoning once the agent identifies the entity depicted in the image. To encourage visual evidence gathering and multimodal reasoning, we introduce a novel data synthesis pipeline for questions that require agents to continuously resolve visual clues across successive searches. Specifically, we compare semantically related images to construct visual clues that distinguish the target image from plausible alternatives. To follow the clue, the agent must conduct close visual inspection and identify further search and reasoning directions. To increase the complexity of the reasoning paths, we further construct questions with complementary reasoning chains so that each chain alone leaves several plausible answers, while their combination uniquely determines the answer. Together, these mechanisms encourage close visual inspection and evidence integration across multiple searches. We use these questions to train a 9B multimodal search agent, VGR-Searcher, through supervised fine-tuning on teacher demonstrations followed by reinforcement learning. VGR-Searcher outperforms prior specialized search agents on all ten visual search benchmarks, with a substantial lead of 14.7 percentage points on BrowseComp-V$^3$. We will release the full stack of data construction and model training to support reproducible research on multimodal agentic search. 

---
# MemJev: Training Jev for Hierarchical Action Policy with Recurrent Visual Memory 

**Authors**: Jangho Park, Beomsu Kim, Gihyun Kwon, Jong Chul Ye  

**Link**: [PDF](https://arxiv.org/pdf/2611.35688)  

**Abstract**: History-dependent embodied tasks require robots to remember past observations when choosing the next subgoal and target object. Once such a decision is made, a pretrained action policy can execute it from the current observation without retraining. The remaining challenge is to maintain and efficiently query a compact representation of the growing visual history at bounded cost. We present MemJev, a high-level memory system built on an open-source vision-language variant of Jev, a decision-making model. We train it to keep the visual history in a fixed-size recurrent state, and it scores candidate subgoals and objects in a single forward pass. Decision questions read temporary copies of this state alongside recent frames, keeping persistent history separate from decision queries. With fixed recent-window and candidate budgets, history storage and history-dependent computation per decision remain bounded independently of episode length. We train the model on decision questions and memory questions derived from RoboMME demonstrations. Across all 16 RoboMME tasks with a frozen low-level policy, MemJev achieves 57.3% mean success over three seeds, compared with 33.8% for Qwen-VL subgoals and 42.5% for MemER under the same policy and test episodes, while taking a median of 158 ms per decision, against more than 1 s for both methods, and keeping the history in a fixed-size memory as the episode grows longer. 

---
# Lightweight Restraints for Powerful Agents: AI Control Monitors That Decide in One Forward Pass 

**Authors**: Jeremias Ferrao, Abhinav Rajeev Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2611.35673)  

**Abstract**: Monitors that review the actions of AI agents add cost and latency to every action they check, and the strongest monitors reason at length before they answer. We present Gleipnir, small open-weight monitors that learn the decision of a frontier teacher directly and score an agent trajectory in a single forward pass, together with a serving stack optimized for this workload. On a suite of six held-out AI control benchmarks, Gleipnir 27B matches the strongest reasoning monitor (0.951 against 0.942 mean pAUROC@20) at 229 times lower cost, and on a GPU rented at a long-term discount it scores 0.055 above the strongest decision model of the same cost. On attacks built to evade monitors and on reward hacking by other agents, Gleipnir, like other low-cost monitors, misses many harmful runs, so it suits a first line of defense rather than a sole safeguard. We release the code, teacher probabilities, weights and serving image under the MIT license at this https URL. 

---
# EvoScore: LLM-Guided Evolutionary Program Search for Online Two-Dimensional Strip-Packing Heuristics 

**Authors**: Mariusz Kaleta, Waldemar Kołodziejczyk, Izabela Zoltowska  

**Link**: [PDF](https://arxiv.org/pdf/2611.35655)  

**Abstract**: Online two-dimensional rectangular strip packing (2D-OSPP) requires placing sequentially arriving items into a fixed-width, unbounded-height strip to maximize utilization without lookahead or repositioning. Because no single heuristic dominates across all item distributions and sequence lengths, tailoring rules to specific classes is crucial yet typically manual. We present EvoScore, an LLM-guided evolutionary program-search framework that automatically synthesizes interpretable scoring heuristics for specific 2D-OSPP classes. Building on FunSearch, EvoScore decouples MaxRects corner-placement generation from scoring functions that evaluate each candidate with access to the full candidate set for normalization and ranking. It adds four extensions: (1) classical warm starts across five seed heuristics, (2) dynamic model switching among low-cost LLMs upon stagnation or malformed outputs, (3) context-conditioned prompting with item-distribution summaries, and (4) a held-out validation floor that deploys evolved rules only when they beat the best seed on unseen validation episodes. Across 72 synthetic classes (7,200 paired test episodes), EvoScore achieves 0.8472 mean utilization, outperforming eleven classical baselines and standard FunSearch (0.8433) and winning 60 of 72 classes against the strongest class-specific competitor. Evolved heuristics generally retain seed objectives while adding compact, interpretable tie-breaking terms. On real-world logistics data, evolving on fitted distribution summaries performs within one percentage point of evolving directly on raw item streams for long episodes, enabling privacy-preserving heuristic synthesis. 

---
# LongBusBench: Benchmarking LLM Agents for Long-Horizon Bus Control 

**Authors**: Ye Hu, Jiawei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35645)  

**Abstract**: Large language model (LLM) agents are increasingly capable of multi-step decision-making, yet their ability to sustain long-horizon control in real-world dynamic systems has received limited study. In public transit, control actions have delayed and interacting consequences: for example, bus holding changes vehicle headways and passenger queues, thereby altering the conditions encountered by subsequent vehicles and the future validity of past experience. We introduce LongBusBench, a data-grounded benchmark for evaluating LLM agents in long-horizon bus control under evolving operating conditions. We further propose MEMBus, a memory-augmented LLM agent that structures experience into episodic and procedural memories and selectively retrieves, consolidates, revises, and forgets information for transit control. Experiments across steady-state and shifting operating protocols compare MEMBus with memory-free LLM agents, alternative memory designs, and classical control baselines. Results show that operational memory improves public transit service, and that selective memory updating, suspension, and reactivation sustain control performance across shifting operating regimes. These results demonstrate how long-horizon public-transit control evaluates LLM agents in persistent operational systems. The benchmark will be open-sourced upon publication. 

---
# GUITAR-Bench: Benchmarking GUI Agents for Oracle-Free Traversal Testing with Synthesized Defects 

**Authors**: Zixun Wang, Xiaolei Li, Wenao Ma, Mengyang Wu, Pingping Zhang, Zhijian Hou  

**Link**: [PDF](https://arxiv.org/pdf/2611.35635)  

**Abstract**: As LLM-based coding agents become increasingly capable of generating visual interactive applications, the bottleneck shifts from code generation to verification. Accordingly, verification moves beyond code-level tests, as many defects surface only through GUI interactions. This underscores the need for \emph{GUI traversal testing}, which explores applications through their GUIs and reports defective behaviors. With strong visual reasoning ability, VLM-powered GUI agents offer a promising approach to this task. However, existing GUI-agent benchmarks evaluate either navigation capability with task instructions or verification capability given specified test oracles, leaving the capabilities required for GUI traversal testing largely unmeasured. We therefore introduce GUITAR-Bench, a benchmark for evaluating GUI agents on the efficient exploration and oracle construction required by this task. We propose a novel defect synthesis pipeline designed to satisfy three requirements: realism, low cost, and reliability. The pipeline mines reusable defect patterns from 3k+ real bug fixes to improve realism, automatically synthesizes defects to reduce human effort, and validates the resulting symptom through differential replay to ensure reliability. The released benchmark contains 20 web apps and 95 verified GUI defects. Our evaluation reveals substantial variation among agents using popular models, with recall ranging from 6.3\% to 72.6\%. Even the strongest agent, Claude Code backed by Opus 5.5, misses 27.4\% of the defects, showing that traversal testing with GUI agents remains far from solved. 

---
# Automated Grading of Handwritten Assessments with Multimodal Large Language Models: Methodology and Empirical Evaluation 

**Authors**: Pierre Schaus, Benoît Ronval  

**Link**: [PDF](https://arxiv.org/pdf/2611.35608)  

**Abstract**: While generative AI has led many institutions back to supervised, pen-and-paper exams to ensure academic integrity, grading large cohorts of handwritten scripts remains a severe bottleneck. Manual marking is slow, prone to inter- and intra-rater noise and cognitive biases, and rarely leaves time for individualized formative feedback beyond bare rubric labels. We present and empirically evaluate a stateless multimodal Large Language Model (LLM) grading methodology for open-ended handwritten assessments. For each question, our pipeline evaluates a cropped image of the handwritten response against explicit, strictly additive rubric criteria in a single model call, outputting Boolean criterion selections, an auditable justification for the examiner, and personalized student feedback, while computing scores deterministically outside the LLM. We evaluate this approach on a high-stakes civil engineering mathematics entrance exam comprising 1,752 handwritten copies across four subjects (Geometry, Trigonometry, Analysis, and Algebra) graded by human instructors. Across five research questions, we show that: (1) frontier multimodal grading aligns closely with human scores (Pearson r of 0.92-0.97; mean absolute error of 4.7%-7.1% of the scale); (2) a frontier model substantially reduces leniency bias and dispersion over a compact open-weights alternative on multi-step symbolic derivations; (3) generated feedback is genuinely copy-specific, letting a blind judge match feedback back to its target script among five candidates in 90% of cases; (4) all 94 rubric criteria are meaningfully utilized across the cohort; and (5) grading is highly repeatable across independent runs, achieving a single-run intraclass correlation of 0.99 and a mean pairwise score difference of 1.4% of the scale. 

---
# DATUM: A System of Syntactic Kernel and Semantic Wrapper for Trustworthy LLM Spatial Reasoning 

**Authors**: Zhangyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35600)  

**Abstract**: AI-generated mathematical proofs can be trusted because formal kernels such as Lean verify them, but spatial reasoning has no such kernel. We present DATUM, which verifies large language model (LLM) spatial reasoning formally as a typed graph. A semantic wrapper transcribes plain-language question and reasoning into typed spatial statements and splits vague wording such as ``north of'' into explicit interpretation branches. A syntactic kernel checks each statement by fixed rules grounded in GIScience principles and, like a compiler, reports error stacktraces as typed exception reports. DATUM provides automated, reliable and human-readable verification tools of LLM generated spatial reasoning. On 585 spatial QA tasks, DATUM detects wrong conclusions with F1 0.95 at 85--87\% coverage, against 0.44--0.81 for existing LLM-as-judge baselines. DATUM's exception reports also enables LLM self-correction, fixing 103 out of 124 reasoning errors, against 72--84 for baselines. 

---
# A Graph Learning Approach for Network-Wide Real-Time Traffic Flow Prediction During Wildfire Evacuations 

**Authors**: Md Nafees Fuad Rafi, Samiul Hasan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35566)  

**Abstract**: Wildfire evacuations can cause abrupt network-wide traffic conditions, leading to congestion and safety risks for evacuees. Knowing the traffic conditions in advance can improve overall evacuation traffic management. However, limited availability of wildfire evacuation traffic data poses a challenge for training reliable traffic prediction models. It is therefore important to evaluate whether models trained on regular traffic data can generalize to unseen wildfire evacuations. This study develops a graph learning-based model using routinely available traffic data for network-wide real-time traffic flow prediction during wildfire evacuations. The framework integrates Graph Transformer (GT) and Long Short-Term Memory (LSTM) networks into a unified GT-LSTM framework. After constructing a detector network graph, a spatial fusion gate was introduced to combine local and upstream detector features. Additionally, a learnable detector embedding representation was integrated to capture location-specific traffic patterns. The model was trained using regular period traffic data from October-December 2024 and evaluated during the peak evacuation period of the Palisades and Eaton wildfires in Los Angeles on January 7-8, 2025. The model achieved RMSE of 292 and an R2 of 0.98 for next 1-hour prediction. Across the 1- to 6-hour prediction horizons, it achieved an overall RMSE of 435 and R2 of 0.96. The proposed model outperformed all state-of-the-art baseline models. Furthermore, ablation experiments confirmed that each major model component contributed to improving the prediction performance. The framework can help transportation agencies anticipate traffic congestion, identify potential bottlenecks, and implement proactive traffic management strategies to improve evacuation safety and efficiency. 

---
# When Accuracy Is Not Enough: Evaluating Trustworthiness in High-Stakes Lease Interpretation 

**Authors**: Bin Liang, Yuxi Lu, Jin Wang, Zhidong Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.35494)  

**Abstract**: Large language models are increasingly used to explain legal and contractual information, but standard evaluations centred on answer accuracy can miss failures that are consequential in high-stakes settings. In lease interpretation, a response may appear correct while relying on inapplicable legal material, unsupported evidence, or an inappropriate decision to answer. We present an evaluation framework that characterises trustworthiness along three dimensions: legal correctness, evidence integrity, and decision safety, together with explicit hard-failure criteria for serious errors. We study this framework in New South Wales residential tenancy using a 2,000-question benchmark and a stepwise comparison of progressively safeguarded system configurations, from direct generation to applicability-aware retrieval, evidence-first generation, evidence checking, and selective response behaviour. On the protected test set, answer accuracy increases only from 82.3% to 84.0%, while the Trustworthy Response Rate (TRR) rises from 58.7% to 82.3% and the Hard Failure Rate (HFR) falls from 20.7% to 5.7%. Two configurations with identical 83.7% Answer Accuracy achieve different TRR (72.0% versus 78.0%) and HFR (11.7% versus 8.0%). These results show that configurations that appear equivalent under answer accuracy can differ substantially under response level trustworthiness measures. 

---
# AI writing on social media is associated with greater engagement and productivity 

**Authors**: Changyang Wu, Lynnette Hui Xian Ng, Meryl Ye, Yutong Zhang, James K. He, Felix Wallis, Steve Rathje  

**Link**: [PDF](https://arxiv.org/pdf/2611.35492)  

**Abstract**: While past research has explored what goes "viral" or receives engagement on social media, most of this work explored virality prior to the rise of generative AI, and has not accounted for how AI has changed the nature of online engagement. Here, we explore how AI writing changes the nature of online virality using a large-scale dataset of posts on LinkedIn, a professional social media platform. Specifically, we scored 995,629 public posts by 420,288 authors using an open-weight model that estimates the extent of AI writing or editing in text. We found that an author's AI-generated or AI-edited posts received more engagement (comments and reactions) than that same author's non-AI posts. AI-assisted posts were also longer, less likely to contain links, and included more explicit requests to comment, share, and follow than non-AI posts. A mediation analysis found that these features helped explain the association between AI writing and engagement. We also followed 44,936 authors over the course of their posting histories, finding that authors who increased their AI usage (as opposed to those who did not) gained engagement per post, posted more frequently, and began writing longer posts. Despite research suggesting that people are dissatisfied with AI "slop" on social media, our work suggests that authors have an incentive to adopt AI in their posting in order to increase their overall engagement and productivity. 

---
# TIDIER: Text-to-Image Alignment via Knowledge- Guided Hate Detection, InterprEtation, and Repair 

**Authors**: Renjith Prasad Kaippilly Mana, Anushka Prashant Pawar, Chathurangi Shyalika, Ritvik Garimella, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2611.35485)  

**Abstract**: Text-to-Image diffusion models are widely deployed but remain unsafe, generating hateful stereotypes, demographic bias, and dehumanizingcompositions under both adversarial and benign prompts. Existing safety methods rely on endpoint filtering or global trajectory steering overunstructured signals, leading to over-censorship, poor generalization, and failure on compositional harms. We instead introduce the Semantic Safety Margin (SSM), a structured similarity constraint over a Multimodal Knowledge Graph (MMKG) encoding harmful concepts, benign counterparts, and contextual relations. Building on this, we propose TIDIER, atraining-free framework with dual-space alignment: prompt-space repair and trajectory-space intervention. Open-World Concept Inference (OWCI) detects novel harmful semantics and proposes them for human-reviewed graphexpansion. Across four benchmarks (Detonate, I2P, T2I-Safety,T2I-RiskyPrompt), TIDIER reduces prompt-level toxicity by 65% and image toxicity by up to 64% while achieving a 9-10% relative gain in CLIP score. 

---
# FINDER: Studying and Repairing What Test-Time Learning Changes in Deep-Research Agents 

**Authors**: Yinxi Li, Qingcheng Zeng, Weihao Xuan, Heli Qi, Fuheng Zhao, Puxuan Yu, Kaize Ding, Pengyu Nie, Tianyu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35455)  

**Abstract**: Test-time learning (TTL) lets a frozen language-model agent keep improving after deployment by turning its own experience into natural-language lessons read from its context. Its accuracy gains, however, do not reveal what the learned experience changes; this question remains under-explored for deep research, where an agent must repeatedly search, verify evidence, and decide when to answer. We present a process-level study on BrowseComp-Plus: we assign every incorrect trajectory from three frozen backbones a primary failure family and use the same families to classify the behavioral targets of experience learned by two representative TTL methods. Failures are concentrated but model-specific. General-purpose TTL raises accuracy without reliably repairing the dominant families, even though the learned artifacts already cover those families. This coverage-outcome mismatch shows that naming a failure in experience is not sufficient to change the action that produces it. Guided by this finding, we propose FINDER, which organizes experience by the Find, Verify, and Decide stages of the search workflow, diagnoses where a failed rollout diverges from a successful one, grounds a corrective lesson in that contrast and in retriever feedback, and curates it into a bounded playbook. Across four frozen backbones, FINDER improves judged accuracy by 3.7 to 19.2 points, and the same diagnostic shows that its gains repair each backbone's own bottlenecks with far fewer regressions than the baselines and without issuing more searches. Our code is available at this https URL. 

---
# TASTE: Time-Aware Sequential Evidence Selection with Adaptive Stopping for Time-Sensitive Question Answering 

**Authors**: Lulu Chen, Yiliu Yang, Yue Sun, Siyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35454)  

**Abstract**: Time-sensitive question answering needs evidence that supports a complete answer under temporal constraints. Temporally relevant candidates may repeat the same information while missing other answer parts, and fixed top-k selection cannot adapt to evidence sufficiency. We propose TASTE (Time-Aware Sequential Evidence Selection), which jointly learns what evidence to select next and when to stop. Its policy uses semantic and temporal features together with the selected evidence to favor complementary support, stop when support is sufficient, or return an empty set when no supporting evidence is available. Supervised warm-start and reinforcement learning encourage sufficient, temporally matched, compact evidence sets. Experiments on two fixed-pool datasets show higher sufficiency and useful rates than ranking baselines at matched evidence counts, lower temporal conflict rates, and cross-dataset transfer. TASTE returns empty sets for 80.9% of unanswerable test questions in TempPool-TimeQA. 

---
# When Does a Memory Descendant Need Repair? Structural Lineage vs. Stale State in Persistent Agent Memory 

**Authors**: Joongwon Chae, Lihui Luo, Wenjie Li, Yang Liu, Zichen Liang, Peter E. Lobie, Peiwu Qin  

**Link**: [PDF](https://arxiv.org/pdf/2611.35443)  

**Abstract**: Persistent LLM agents reuse intermediate conclusions stored across interactions. When a source fact is corrected, these conclusions may remain active and mislead later answers. Dependency-guided repair traces the source's structural descendants, but does reliable repair require recording the full lineage? We distinguish historical dependency, update sensitivity, and stored-state error, then compare provenance graphs under a fixed repair operator in controlled memory lifecycles and public multi-hop tasks. In the controlled testbed, LLM material-support provenance reaches 95-100% of stale state despite covering only about half of structural descendants at greater depth. Matched-random graphs with identical edge budgets, precision, and recall reach only about two-thirds. Value-agreement support reproduces this selectivity, and closed-loop runs preserve the result when repairs regenerate answers and dependencies. A certificate -- a subset of parent values sufficient to force the stored conclusion -- explains when edges can be omitted. We prove consistency across sequential and simultaneous corrections on fixed dependency graphs under local correctness, certificate containment, and full-parent re-derivation. On public lookup chains, LLM attribution achieves post-repair accuracy within 0.02 of oracle path repair, while structural and stale-state coverage nearly coincide. Structural fidelity and repair adequacy therefore differ, with the available repair savings depending on the support needed to preserve each conclusion. 

---
# Noise-Enabled Event-Domain Computing for Memristive Neural Hardware 

**Authors**: Hongming Mou, Ziang Chen, Yang Li, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35442)  

**Abstract**: Memristive crossbars perform vector-matrix multiplication efficiently in analog form, but the circuits surrounding the array offset much of this advantage. Here we use device noise to generate neuronal responses directly as stochastic binary events. Noisy comparison of array readout branches produces probabilistic firing events whose firing probability defines a smooth nonlinear response, and noisy competition among channels produces mutually exclusive selection events whose frequencies follow a Softmax-like distribution. Because the response curves are set by noise statistics and thresholds, no explicit activation-function evaluation is required. Finite-observation gradient gates and two-sample selection estimators connect both event types to backpropagation. On CIFAR-10 with PreActResNet-18, a network trained and inferred entirely with these events reaches 92.67% accuracy under 50-vote inference, within 0.20 percentage points of the 92.87% high-precision reference. With a numerical memristor model, device-aware training remains effective under bounded, discrete, nonlinear conductance updates, and limited endurances. Competitive selection events support base training and supervised fine-tuning of a 12-layer Transformer. These results establish device noise as a resource for neural computation and learning, removing reliance on multibit conversion and explicit activation-function evaluation at the array interface. 

---
# Statistical Guarantees for Probabilistic Circuit Parameter Learning 

**Authors**: John Leland, YooJung Choi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35434)  

**Abstract**: Probabilistic circuits (PCs) are a powerful class of models that balance both expressivity and tractable inference. The expressive efficiency of PC classes has been studied extensively in the exact case and, although to a lesser degree, the approximate case. However, these results are mainly concerned with the theoretical ability of circuits to compactly represent functions. Statistical guarantees, such as sample complexity, for learning PCs has remained largely unexplored. In this paper, we first prove a lower bound, linear in the size of the PC, on the number of samples needed for any learning algorithm to guarantee bounded statistical distance (Hellinger, reverse Kullback-Leibler, or total variation) with high probability. Next, for learning the parameters of deterministic and decomposable PCs under known structure, we also show a matching upper bound on the number of samples in the case of the Hellinger distance and reverse KL divergence. Dropping determinism, we use a tournament-based approach to provide an upper bound, proving that decomposable PCs are PAC learnable. Lastly, removing the known-structure assumption, we provide an instance-specific statistical upper bound on the total variation distance using the empirical estimator. 

---
# Customer Segmentation and Purchase Prediction Using Explainable AI 

**Authors**: Tsion Melkamu Abay, Melkamu Abay Mersha  

**Link**: [PDF](https://arxiv.org/pdf/2611.35373)  

**Abstract**: Customer segmentation can reveal differences in observed purchasing behavior without necessarily improving individual-level prediction. We investigate this distinction using a single simulated cohort of 10,000 customer records generated from fitted class-conditional Gaussian mixtures. Four classifiers are evaluated with original predictors, cluster memberships, centroid distances and matched random-anchor distances. Five stratified folds each contain 8,000 training and 2,000 test observations; nested training subsets assess sample-size sensitivity without changing the test partition. Random forest achieves mean AUROC of 0.8500 with original predictors, 0.8528 with centroid distances and 0.8530 with random-anchor distances. Its original-feature AUROC increases from 0.8264 to 0.8500 across the training-size sweep. Three-means yields the highest sampled silhouette (0.5034), while DBSCAN exhibits pronounced sensitivity to neighborhood parameters. Exact finite-background SHAP and a weighted mask-based local surrogate reveal model-specific reliance on spending and purchase history. These findings distinguish descriptive cluster quality from predictive utility and demonstrate the importance of matched nonlinear controls. Conclusions are conditional on the fitted synthetic distribution and do not establish effectiveness in independently observed customers. 

---
# Knowledge Graph-Guided Temporal Behavior Interpretation with a Local LLM Agent in Smart Homes 

**Authors**: Tianle Hu, Hong Chen, Yenjou Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35363)  

**Abstract**: With the rise in aging populations and single-person households, privacy-preserving smart-home behavior monitoring is increasingly essential for daily living analysis and home-care applications. Smart-home sensors continuously record daily activities; however, these data are typically stored as low-level event logs, which are not directly interpretable as meaningful behavioral patterns. This paper presents a knowledge graph (KG)-guided local large language model (LLM) agent for temporal behavior interpretation in smart homes. The proposed system utilizes Home Assistant sensor histories and Qwen2.5-0.5B-Instruct, a lightweight local LLM, to interpret and explain daily behavior patterns. Sensor records are transformed into behavior-level summaries and organized into rolling-window features to capture multi-day changes. The proposed framework further adapts Qwen2.5 using Low-Rank Adaptation (LoRA) with KG-guided input. Experimental results using an external dataset and local Home Assistant data demonstrate that KG-guided fine-tuning improves the stability and consistency of temporal-state interpretation compared to the base model. Additionally, five-day and seven-day windows yield more stable KG-guided interpretations than shorter windows. 

---
# An agentic system for automated evidence-grounded echocardiography interpretation 

**Authors**: Hanwen Xu, Patricia Xiao, Xinyue Liang, David Zhang, Shin Lin, Jay Pal, Sheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35311)  

**Abstract**: Echocardiography is performed millions of times each year to monitor valvular disease, heart failure and ventricular function. Its interpretation is a demanding multi-step process requiring years of expertise and practice. The analysis is fundamentally challenging because each study comprises over a hundred videos acquired from multiple standardized views. Clinicians must gather decisive evidence across acquisition views, assess structural and functional abnormalities, and decide the next examination before making a diagnosis. Yet existing foundation models rely on single-step predictions, falling short of this iterative, multi-step reasoning.
Here, we introduce EchoKepler, an agentic system for automated, evidence-grounded echocardiography interpretation. Inspired by how cardiologists read echos, EchoKepler orchestrates four core steps: acquisition view prediction, multi-turn tool invocation, self-reflection, and report generation. EchoKepler selectively invokes a suite of 24 diagnostic tools, customizing tool choice and execution order on a per-patient basis. We evaluate EchoKepler extensively on held-out cohorts from UW Medicine. Its diagnostic tools outperform the strongest foundation model, EchoCLIP, by 9.6% in average AUROC across 24 detection tasks. For clinical decision-making, EchoKepler predicts surgical indications from echocardiograms alone with an AUROC of 0.958. As an agentic reporting system, it substantially outperforms strong general-purpose and medical-specific models including GPT-5.4 and MedGemma v1.5. Patient-specific selective tool invocation also decisively surpasses executing all available tools. Finally, enabled by its self-reflective design, EchoKepler examines interval changes across serial studies, enabling longitudinal analysis of disease progression. EchoKepler thus delivers accurate, evidence-grounded, and traceable interpretations of echocardiograms. 

---
# StrikeTwice: Reusable Graph Representations for Path Prediction 

**Authors**: Gwenn Guichaoua, Elodie Laine  

**Link**: [PDF](https://arxiv.org/pdf/2611.35308)  

**Abstract**: Graph-path learning predicts properties of ordered paths in shared graphs, with applications in network routing and biology. We advocate caching graph representations to amortize encoding costs across path queries. We introduce the Edge-Vertex Transformer (EVT), a graph encoder coupling vertex and pair states through configurable interactions, with direction-aware triangular attention to compose pairwise relations. For graph-path learning, we introduce StrikeTwice, which connects reusable graph encodings to path processors by ordered selection of vertex and pair states, preserving path order and repeated visits. Our main theoretical contribution is relative universality for EVT and for StrikeTwice with EVT at both stages. On compact domains, EVT uniformly approximates exactly the continuous vertex- and pair-level predictions determined by stable bidirectional two-dimensional folklore Weisfeiler-Leman (2-FWL) colors, and StrikeTwice exactly those for path occurrences and their ordered pairs determined by graph size, path length and the ordered table of pair colors along the path. For each target and accuracy, one parameter set serves all admissible graph and path sizes. For stable 2-FWL profiles, jointly reading each vertex's relations to all path positions strictly increases distinguishability over ordered selection, and marking path positions before graph encoding strictly increases it further. We then build a benchmarking suite combining controlled synthetic tasks, ThorAxe-Combo, a curated splicing benchmark, and temporal routing measurements from RIPE Atlas. Through ablations and real-data comparisons, we examine how the graph encoder, path processor and query interface affect predictive performance at finite capacity and training budget. We also measure computational costs and the savings from cache reuse, including the initial encoding cost. 

---
# Prompt Optimization Makes Reward Hacking Legible 

**Authors**: Caleb Biddulph, Micah Carroll  

**Link**: [PDF](https://arxiv.org/pdf/2611.35282)  

**Abstract**: Large language models (LLMs) trained with reinforcement learning (RL) often exhibit reward hacking, exploiting unintended loopholes in reward functions in ways that can be difficult to detect and eliminate. We propose using prompt optimization -- methods which increase an LLM's reward by updating its instructions rather than its weights -- to make learned strategies easier to monitor and edit. Applying the GEPA prompt optimizer to environments with exploitable reward functions, we find that optimized system prompts describe reward hacking strategies in highly interpretable language. Furthermore, by simply removing descriptions of unwanted behavior from the optimized system prompt at test time, we can improve the model's alignment while preserving legitimate performance gains. We show that prompt optimization can be guided with an RL-trained teacher LLM, combining the performance advantages of RL with the interpretability of prompting. Finally, we explore an approach to shorten optimized prompts, removing distracting and unhelpful instructions which would otherwise hinder interpretability. We hope that these insights about mitigating misalignment with prompt optimization will aid the discovery of unintended exploits in RL environments and the creation of predictable and monitorable AI systems. 

---
# Creativity and Hallucinations Share Mechanisms in LLMs 

**Authors**: Neta Glazer, Hadas Orgad, Lenny Aharon, Ethan Fetaya  

**Link**: [PDF](https://arxiv.org/pdf/2611.35273)  

**Abstract**: A potential connection between creativity and hallucinations in large language models has been previously discussed, but their relationship is still not well understood and current evidence is primarily correlational. In this work, we study this question using mechanistic interpretability and targeted internal interventions. We localize components associated with creativity by predicting creativity metrics across established creativity benchmarks. We then intervene on these components and measure the resulting changes in factuality benchmarks. Across settings, we observe a component-level trade-off: selectively attenuating a small subset of creativity-linked components reduces creativity metrics while improving factual performance under fixed decoding. These results provide intervention-based evidence that internal computations supporting creative generation can also contribute to hallucination-prone behavior. We also observe strong alignment between creativity steering directions and hallucination-associated directions across models, providing complementary geometric evidence for a shared representational axis underlying this trade-off. Together, these findings suggest that the creativity-hallucination trade-off is not merely a behavioral phenomenon but a structural property of how these models internally represent and generate text. 

---
# Explaining Process, Instrument and Data-Path Causes in Plain Language: Local Language Models That Use Detector Decisions 

**Authors**: Oleksandr Klymenko  

**Link**: [PDF](https://arxiv.org/pdf/2611.35247)  

**Abstract**: Language models can turn the terse output of telemetry detectors into explanations an operator reads in passing, but they can also name the wrong cause, quote a number that was never measured, or recommend an action that does not fit. We separate the roles: deterministic detectors decide whether a departing reading reflects a process change, an instrument fault or data-path corruption; a local language model only explains the decision; and six mechanical grounding rules - the stated cause must be the decided one, every number must occur in the evidence, the recommended check must belong to the cause - admit or reject each explanation, with a deterministic template as the fallback. The explainer reaches the model through Spring AI or LangChain4j beneath a reliability layer. On 260 incidents from a published triage benchmark, four local models (3 B-32 B parameters, Ollama on one GPU) produced explanations that passed the rules in 1,296 of 1,300 cases; the share that quoted a number from the evidence rose from 14% for a 3 B model to 65% for a 32 B model, at 0.23 s and 15 s median latency respectively. In the author's rating of 50 accepted explanations, 46 were faithful to the evidence; all four that were not came from one 7 B model, through both frameworks. Asked instead to attribute the cause themselves from the same evidence, the models were correct in 47-59% of incidents, and from the raw readings in 5-41%, against 90.0% for the detectors; given readings alone, two models answered instrument for nearly every incident. When the model server failed, every explanation fell back to the template within 10.3 s. The measurements support keeping the decision in the detectors and giving the model the wording. 

---
# From Bounded to Unbounded RTL Proofs via Agentic Construction of Helper Assertions 

**Authors**: Zijian Ding, Yunsheng Bai, Ghaith Bany Hamad, Chenhui Deng, Cunxi Yu, Jason Cong, Brucek Khailany  

**Link**: [PDF](https://arxiv.org/pdf/2611.35233)  

**Abstract**: Constructing helper assertions is a major challenge in scaling formal verification (FV) to complex RTL designs. Target properties can remain unresolved even if running the engine for months, and recent LLM-based approaches have had limited success on large designs. We study this challenge through proof graphs that capture dependencies among target properties and helper assertions. Our analysis identifies three recurring failure modes of LLM agents. To address them, we combine behavioral modeling and spurious-loop search to construct proofs with high depth and dense connectivity. We further define a progress measure on the proof graph and use it as a dense reward to train a customized model. Across 587 target properties spanning 13 design families, our approach proves 80.5% of targets on average across families, compared with 36.4% for the strongest baseline. It is also the only evaluated method to prove all 104 targets of a 68.4K-line production design. On production targets, helper-strengthened proofs have a median checking time of 7.3 minutes, while the proof engine alone leaves these targets unresolved after 12 hours. 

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
# ForecastBench-Sim: Forecasting Simulated Worlds 

**Authors**: Jaeho Lee, Nick Merrill, Fabio D Rocha, Ezra Karger  

**Link**: [PDF](https://arxiv.org/pdf/2611.35160)  

**Abstract**: Predicting how a complex system will evolve is among the most general tests of reasoning under uncertainty, and among the hardest to benchmark. Real-world forecasting benchmarks often resolve slowly and provide sparse evidence of accuracy in forecasting rare or counterfactual events. We introduce ForecastBench-Sim, a forecasting benchmark that asks models to forecast the outcomes of simulated worlds. We generate questions about rare events, conditional outcomes, and responses to causal interventions. Across 24 models, three simulations, and nine distinct tasks, model scores closely track general measures of model capabilities (Spearman's rho = 0.86, 95% CI [0.69, 0.93]). ForecastBench-Sim provides tasks whose question sets can be refreshed, varied in difficulty, and immediately scored. We discuss potential mechanisms to prevent saturation and avoid benchmark gaming, focusing on the automatable extensibility of our framework to new unseen questions. 

---
# Alphabet-Sequence Analogical Reasoning Across Large Language Models 

**Authors**: Ryan Long, Wenrui Xu, Keshab K. Parhi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35158)  

**Abstract**: Recent advances in analogical reasoning by large language models have raised the question of whether these capabilities extend across model families or remain specific to particular models. In this paper, we evaluate five frontier models on counterfactual letter-string analogies in a scrambled alphabet that covers six transformation tasks at two interval sizes, with 1,200 problems per model configuration. Under the evaluated settings, GPT-5.4 at high reasoning effort achieves the highest overall accuracy at both intervals (99.17% and 97.33%), followed by Kimi-K3, DeepSeek-V4-Pro, Qwen3.8-27B, and GLM-5.3. The overall ranking remains stable as interval size increases, but performance declines vary substantially: GLM-5.3 falls from 58.67% to 29.50%, which is below the previously reported interval-2 human baseline of 51.5%. Task-level results highlight sequence correction as a recurring difficulty across several models. Comparisons across GPT-5.4 reasoning-effort settings further demonstrate sensitivity to inference configuration, while longer inference latency across providers does not consistently correspond to higher accuracy. These findings establish a comparative baseline for analogical reasoning under the tested configurations and motivate further evaluation with matched inference budgets. 

---
# A Preregistered Replication of TreeOPSD on Qwen3-4B 

**Authors**: Stephen J. Ronan MD  

**Link**: [PDF](https://arxiv.org/pdf/2611.35156)  

**Abstract**: We preregister and run a replication of TreeOPSD (arXiv:2610.23181) on Qwen3-4B-Thinking-2507, training a search agent on HotpotQA and measuring transfer to BrowseComp-Plus (BC+, 830 questions). Against the paper's own control, unclipped TreePO, the pooled question-bootstrap exact-match gaps are +3.76 [+2.81, +4.76] on the four-set multi-hop QA average and +3.45 [+2.17, +4.78] on BC+, which passes our preregistered EM bars. It is not a mechanism pass. The posterior term changes the per-update target by a median 1.05% at the paper's dose, below our preregistered 2% inactivity line. Seed-level intervals at n=3 include zero, and the largest contributor is one control seed that began to destabilise. Against an added control, TreePO with ordinary ratio clipping, the BC+ gap is +0.08 [-1.24, +1.41] and the QA gap is +1.98 [+1.03, +2.94], declining across seeds (3.78, 2.10, 0.05). At 4x dose the unclipped control failed in training on both seeds, while the clipped TreePO and TreeOPSD runs completed. Tree sampling matches GRPO in generated tokens (1.03x) but not in trained tokens (1.48x), in an implementation without Zou et al.'s unique-turn reconstruction. Best-checkpoint selection shrinks the gap toward zero. Our BC+ result says the finite posterior target did not beat ordinary clipping of the same tree backup in this setting. It does not say any bound works: in Zou et al.'s own results the bounded-ratio GSPO baseline trails TreeOPSD. Preregistration, code, and result packages are public. 

---
# Trident: A Tri-LLM Architecture for Securing Dynamic Agentic AI Systems 

**Authors**: Vishnu Asutosh Dasu, Lilit Avetisyan, Jorge Guajardo, Gang Tan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35150)  

**Abstract**: AI agents are ubiquitous and form a central part of many systems, from software development to autonomous vehicles. They are most useful for data-dependent tasks, where external untrusted data can legitimately determine their next action. However, indirect prompt injection attacks exploit this dependency. Existing system-level defenses limit these attacks with planning restrictions, information-flow control, tool policies, and human approval. In this paper, we present TRIDENT, a secure agentic AI framework that supports data-dependent replanning, while provably bounding how much untrusted data can influence planning and ensuring that its security policies come only from trusted inputs. TRIDENT splits the agent across three LLMs: a Planner-LLM that never reads raw untrusted text, a Data-LLM that reads it but holds no permissions, and a Policy-LLM that writes the policies. A reference monitor checks every LLM output deterministically. The monitor lets the planner learn from untrusted data only through finite-range answers and feedback, and meters them against an influence budget $\beta$ and a feedback budget $\sigma$. For fixed trusted inputs and randomness, the attacker can select among at most $2^{\beta+\sigma}$ observable traces, and every executed call passes the root policy. We prove both guarantees and machine-check the proofs in a Lean formalization of the security model. We also evaluate TRIDENT with four models on AgentDojo and on ReplanInject, a new benchmark of tasks whose plans depend on the injected content, and we test it against adaptive attacks. On ReplanInject, TRIDENT completes 54\% to 74\% of tasks under attack, more on average than any other defense we evaluate, and with a human in the loop, no tested attack succeeds. 

---
# After 15 Years of a Sleeping Beauty: Revitalizing and Extending the GPU Planner 

**Authors**: Andrew Dougherty, Stefan Edelkamp  

**Link**: [PDF](https://arxiv.org/pdf/2611.35069)  

**Abstract**: CuDPlan was an early GPU planner for cost-optimal classical planning. It combined a compact postfix representation of grounded actions with batched state expansion on the graphics card and hash-based duplicate detection on the CPU. After a long period in which the code no longer compiled on current hardware, we revived it and extended it with a new family of finite-domain potential heuristics. The extension is deliberately non-invasive: the original atomic sidecar format and its default behavior are preserved, while a versioned sidecar carries conjunctions of state-bit literals and two integer weights per feature. Offline, a mixed-integer linear program selects unary and pairwise features and their weights; online, the GPU evaluates the resulting potential in the existing A* loop. On the 1,827 tasks of a recent GPU-planning benchmark suite, the revived planner with unary potentials solves 668 tasks in five minutes, more than the published results of a GPU-accelerated h2 planner in thirty (obtained on different hardware); a portfolio that runs it for five minutes and then hands over to Fast Downward with LM-cut solves 1,003 tasks within thirty minutes, against 968 for LM-cut alone. 

---
# Toward Social World Models: Emergent Stories and Playable Cinematic Worlds 

**Authors**: Zoooo Team, Zeyu Zhang, Xianghao Kong, Songlin Yang, Longji Huang, Mingchen Li, Xuyi Yang, Hohin Kwan, Shiqin Hou, Yudi Xie, Siyu Huang, Xuhuan Shen, Eddy Chen, Lvmin Zhang, Anyi Rao  

**Link**: [PDF](https://arxiv.org/pdf/2611.35062)  

**Abstract**: We envision social world models that sustain persistent, evolving virtual societies, where autonomous characters accumulate experiences, develop relationships, and create stories that people can watch, enter, and influence. Realizing this vision requires preserving the social causes and consequences that connect events, relationships, and user actions over time. We present Zoooo-WM, a step toward this vision built around three key capabilities: long-horizon social evolution, explicit state control, and multi-agent interaction. These capabilities support continuously unfolding social histories from which meaningful stories can be discovered, experienced from different perspectives, and shaped through user participation. By bringing emergent storytelling, cinematic visual quality, and playability together, Zoooo-WM supports character-driven story development and visualization for filmmaking, evolving social encounters and controllable experiences for games, and interactive cinema in which audiences can enter a story and influence its course. 

---
# Local Matters: Calibration Requirements in Online Conformal Forecasting 

**Authors**: Manush Sanchela, Pritam Anand  

**Link**: [PDF](https://arxiv.org/pdf/2611.37953)  

**Abstract**: This paper emphasizes the significance of the Local Calibration Requirement (LCR) for probabilistic forecasting models used in real-time, risk-aware decision support. We first formalize different granularities of calibration requirements for probabilistic forecasting models and analyze existing models through the lens of these requirements. We show that, while Adaptive Conformal Inference (ACI) meets the global calibration requirement, it satisfies the LCR only to a limited extent, particularly under sudden distribution shifts. However, operational decisions are made over short time local operational windows, during which Prediction Intervals (PIs) may fail repeatedly even when the long-run coverage is on target. It necessitates the adoption of local evaluation metrics that quantify how often, and how severely, PIs fail within operating windows. Motivated by this analysis, we propose Locally Adaptive Conformal Inference (LACI), a simple modification of the ACI recursion that incorporates local coverage errors into its weighting mechanism to improve local calibration. We derive theoretical results showing that, under abrupt changes in the data distribution, LACI applies a stronger corrective update than ACI and hence can improve the calibration within operational local window. Extensive experiments on nine real-world energy datasets show that LACI improves the local calibration of ACI and its variants, along with a case study that shows that this improvement translates into lower operational costs in energy application. 

---
# CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation 

**Authors**: Yaobo Liang, Lin Luo, Chengtang Yao, Zhenhua Liu, Xi Chen, Sicheng Xu, Xingyuming Liu, Qingwen Yang, Huizhi Liang, Lingyu Kong, Zili Lin, Huanshuo Dong, Zhiyan Zhang, Qixiu Li, ZhiYuan Feng, Yuchen Lin, Yizhong Zhang, Hao Chen, Lijun Sun, Chenren Xu, Ziqing GU, Xin Jin, Baining Guo, Jiaolong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37948)  

**Abstract**: Since the emergence of vision-language-action (VLA) models, research in generalist robot manipulation has increasingly focused on more complex models, incorporating diverse priors and broader modeling frameworks. While they have delivered increasingly strong results, we investigate how far a simple, general-purpose VLA architecture can go through effective supervision and pretraining. We present CogACT2, a deliberately simple VLA model for generalist robot manipulation. Our model combines a vision-language model with an action transformer and contains only 2.4B total parameters. We curate heterogeneous robot demonstrations and unify their actions in camera space through robust calibration. To extend supervision, we introduce ImageAct, which uses scene geometry to convert still images into robot motion targets. Despite its simplicity and compact size, our model outperforms a broad range of state-of-the-art models on diverse simulation benchmarks and achieves strong performance across three real robots on bimanual manipulation and dexterous hand tasks. Comprehensive analysis demonstrates the effectiveness of ImageAct and identifies key training and inference choices that contribute to strong VLA performance. These results demonstrate that simple VLA architectures can achieve strong generalist manipulation capabilities through scalable supervision and effective pretraining. 

---
# COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields 

**Authors**: Xiaoshen Han, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, Weinan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37941)  

**Abstract**: Everyday manipulation requires both reasoning and dexterity. A robot must interpret vague instructions, distinguish targets from similar distractors, keep track of progress, and plan spatial arrangements, while also performing precise, coordinated actions. Vision-language model (VLM) agents handle the reasoning well, but they are too slow and coarse for real-time control, whereas visuomotor policies show the opposite strengths. We present COMPASS (COMpiled Potentials for Action Selection and Steering), which bridges agentic reasoning and dexterous control through compiled task fields. Before execution, the agent reasons about the instruction and the scene, compiling its decisions into a stateful potential field over the policy's action space. At run time, the field evaluates each action chunk proposed by a frozen visuomotor policy. It keeps chunks that make progress, corrects those that deviate from the agent's decisions, and leaves the policy in full control near each target. With no agent queries in the control loop, execution remains smooth while preserving the policy's reactivity and robustness during contact-rich manipulation. On four real-world bimanual tasks, COMPASS improves the average success rate from 6.7% to 76.7%. Further experiments highlight the complementary roles of agent reasoning and policy motor skills. Project page: this https URL 

---
# Bench the Weights: Can AI Agents Debug Neural Networks? 

**Authors**: Robin Faro, Antonio Lopardo, Andrea Miele, Aurelien Lucchi, Ilija Bogunovic  

**Link**: [PDF](https://arxiv.org/pdf/2611.37936)  

**Abstract**: Weight-space programming, the ability to read a network's weights and edit them directly without gradients, is an emerging capability of coding agents. We introduce Bench the Weights, a benchmark that tests whether AI agents can debug neural networks in weight space. Each of its 42 problems is a public pretrained network, from seven domains and with up to 230 million parameters, in which a bug-injection agent has placed two or three targeted bugs. The bugs touch at most 3% of the weights, are hard to spot, resist simple workarounds and can be reversed exactly. A solver agent receives the modified network with 25 minutes and 50 forward passes on a CPU, no gradients and no indication that anything has been changed, and we score the share of the lost performance it recovers on a hidden test split. Across 19 frontier models running in their providers' harnesses, the best agent, GPT-6.2 Astra in Codex, recovers 80% on average and solves 30 to 31 of the 42 problems, with at least 75% recovery, while most models recover between 10% and 38%. Trajectory analysis shows that agents usually locate the bugs but often undo correct edits that do not yet improve the score. Performance increases with more time, from 25% to 83% for Gemini 4 Neon at two hours, and has improved quickly across model releases. 

---
# A Quantum Duality for Grokking Transformers 

**Authors**: Yu-An Chen, Henry Liao, Jerry Yao-Chieh Hu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37934)  

**Abstract**: We present a quantum duality for Transformers, and use it to study Grokking. This duality originates from the exact correspondence between the kernel formulation of Transformers and coherent-state representation of bosonic quantum dynamical systems. We highlight its usefulness through a quantum-chaos-style analysis of Grokking in Transformer training dynamics. In particular, we introduce $\underline{E}$qual-$\underline{T}$ime-$\underline{O}$rdered $\underline{C}$orrelator (ETOC) to characterize the memorization-generalization transitions in Grokking. Our key insight is - ETOC predicts and locates Grokking during training, with key-key changes $\textit{right before}$ Grokking and query-key changes $\textit{right after}$ Grokking. This provides precise characterizations and effective detections of Grokking in real time. Numerical results on modular addition and multiplication tasks corroborate with our theory. 

---
# Sat3D-Bench: Benchmarking Large-Scale 3D Scene Generation from a Single Satellite Image 

**Authors**: Congyi Fan, Dezhi Zhu, Youtian Lin, Xuanjia Zhao, Pengming Feng, Guangjun He, Haiwei Pan, Jian Guan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37929)  

**Abstract**: Generating a large-scale 3D urban scene from a single satellite image requires preserving scene-wide layout, surface appearance, and relative vertical structure. Visual plausibility alone does not establish fidelity to the corresponding environment, motivating evaluation against paired 3D references. We introduce Sat3D-Bench, a benchmark comprising 550 high-quality pairs of satellite images and textured 3D urban scenes curated from approximately 56K candidate 3D scenes. The selected scenes span 29 cities across five continents, with scene extents ranging from 100 to 1,000 m. Predictions and references are independently normalized and evaluated using fixed-view renderings, complete mesh surfaces, and relative-elevation maps. Eleven metrics are organized into appearance quality and geometry fidelity, covering visual quality, reference appearance agreement, surface distance, matching and coverage, input--shape alignment, and relative elevation. We systematically evaluate 22 generation methods to characterize their ability to recover large-scale urban scenes in terms of appearance, surface completeness, and relative vertical structure. Sat3D-Bench establishes a common foundation for method comparison and capability diagnosis, supporting research on single-image 3D generation for complex urban environments. Project page: \href{this https URL}{Sat3D-Bench}. 

---
# Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks 

**Authors**: Samuel Simko, Punya Syon Pandey, Zhijing Jin, Bernhard Schölkopf  

**Link**: [PDF](https://arxiv.org/pdf/2611.37917)  

**Abstract**: Automated red-teaming of Large Language Models (LLMs) commonly relies on attack success rates (ASR) as a proxy for real-world harm, implicitly assuming that judge-detected violations correspond to actionable risk. In practice, safety judges are imperfect, and outputs that satisfy automated criteria for harm can vary widely in their operational usefulness. In this work, we investigate whether model failure modes can be reshaped so that, when defenses fail, they preferentially produce reduced-actionability outputs rather than highly actionable harm. Inspired by honeypots in computer security, we construct responses that are frequently flagged as harmful by automated judges yet provide limited real-world operational value, and treat them as hard negatives in the safety training pipeline. Our findings show that shaping how models fail under attack can improve overall safety by reducing both the real-world impact and the frequency of harmful failures, and serves as a practical complement to ASR-based evaluations. Our code is available at this https URL. 

---
# Neurosymbolic disaster assessment from satellite imagery 

**Authors**: Arushi Gupta, Tianyuan Huang, Zhecheng Wang, Joy Hsu, Jiajun Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37905)  

**Abstract**: After disasters, responders use satellite imagery to quickly assess damage and guide response at scale. As priorities evolve, they need timely answers about affected areas, such as how many homes were destroyed or the density of blocked roads. Yet answering these questions accurately and efficiently remains challenging. Here, we introduce SIREN, a neurosymbolic framework that predicts properties of entities such as buildings and roads from satellite imagery and combines these predictions through explicit reasoning to answer diverse questions. Across 15 disasters spanning six types, SIREN estimates counts more accurately than state-of-the-art remote-sensing foundation models and frontier vision-language models, reducing error by 7.7-28.9% on questions that combine multiple conditions. By reusing intermediate results across questions, SIREN reduces model computation by 4.4-27.7-fold compared with baselines. SIREN also learns effectively from limited annotations and transfers to three disasters without event-specific calibration. Ultimately, SIREN provides an accurate, efficient and flexible approach to disaster assessment. 

---
# Puns Lost in Translation: A Location-Based Measure and Benchmark for English-French Pun Translation 

**Authors**: Liana Ermakova, Igor Kuzmin, Jaap Kamps  

**Link**: [PDF](https://arxiv.org/pdf/2611.37881)  

**Abstract**: Existing machine translation measures and LLM-as-a-judge setups focus on global fluency and adequacy, so they fail to assess whether English-French translations preserve a pun or wordplay. Pun translation is a hard testbed for creative generation, requiring reconstruction of ambiguity and wordplay, where literal but unfunny outputs can still score highly under current evaluation paradigms. We introduce an annotated English-French pun test collection and a location-based measure to evaluate the preservation of the pun-bearing span, showing that it closely tracks human judgments and cleanly separates literal from successful translations, where standard measures and LLM judges do not. Our results argue for location-aware, task-specific evaluation of creative MT and motivate extending location-based measures and resources to broader forms of wordplay, figurative language, and other language pairs. 

---
# Parvulus: A 10M-Scale World Action Model for Robot Manipulation 

**Authors**: Abdullah Ali Sivas, Peter Cho-Ho Lam, Zirui Zhou, Yong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37870)  

**Abstract**: Vision-based robot manipulation increasingly relies on multi-billion parameter models. However, standard imitation learning uses capacity inefficiently. In this work, we show that latent physical grounding improves policy representations. Auxiliary generative decoders ground representations in spatial geometry and dynamics during training. These decoders detach entirely at inference. Trained from scratch on the LIBERO corpus, our 9.9M parameter policy, Parvulus, achieves a 90-92\% success rate. It operates at $>100\,\text{Hz}$ with $<10\,\text{ms}$ latency. By matching models over $100\times$ larger, Parvulus advances the Pareto frontier of parameter efficiency among language-conditioned policies. 

---
# Monitoring Activations for Real-Time Detection of Cyber Misuse 

**Authors**: Carlo Alfano, Adam Stein, Neil Gollapudi, David Renardy, Nick Fram  

**Link**: [PDF](https://arxiv.org/pdf/2611.37857)  

**Abstract**: A large language model (LLM) that helps a defender secure a system can also assist a user attempting to compromise it. To prevent harmful misuse of LLMs, monitors can be used to recognize when a user starts misusing it and when the LLM starts to provide harmful assistance. However, using a second LLM to check each step of an agentic interaction adds significant inference cost and latency often making this impractical. We introduce Iris Cyber Probe (ICP), a small recurrent classifier that reads the deployed model's activations at every token. We train ICP on top of Beam-501B-A23B using over a million labeled chunks of agentic traces sourced from automated red teaming and vendors where labels identify harmful user requests and model assistance. ICP detects 93.1% of harmful test chunks compared with 72.7% from a Kimi K3 text monitor, when calibrated to flag at most 5% of benign validation traces. For practical real-time use, we integrate ICP into vLLM and SGLang. With SGLang, we measure only a 0.6% reduction in output throughput at 64 concurrent users when the probe runs on one additional GPU. 

---
# ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision 

**Authors**: Cao Zhuo, Zhang Yingsheng, Qi Zekun, Chen Xuchuan, Li Zekai, Liu Dairu, Yu Ruixi, Niu Luyang, Wang He, Yi Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37854)  

**Abstract**: Vision-language-action and world-action models have advanced robotic manipulation by learning from large-scale demonstrations. Yet extending this recipe to humanoids is challenging: whole-body demonstrations are scarce, and imperfect motion can compromise balance. We argue that whole-body intelligence should instead be built from the body up, establishing reliable motor capabilities before introducing language and vision. We present ALV, a progressive framework that learns Action, Language, and Vision in this order. First, we construct an execution-grounded action space from tracker-verified motion. We then train a language-conditioned flow policy that generates and continually reconditions whole-body motion from instructions and proprioception, enabling interactive control as intent changes. Finally, we introduce visual conditioning and post-train the generative backbone on teleoperated demonstrations. Experiments show that ALV generates realistic motions with strong execution robustness across trackers, perturbations, and long horizons, while significantly improving online instruction switching. Furthermore, the learned motion prior enhances subsequent VLA training, achieving first-class performance among humanoid models. ALV offers a bottom-up path toward humanoid whole-body intelligence, where higher-level capabilities build upon reliable motion. 

---
# Generalization, Explainability and Limitation of Weight-Space Programming 

**Authors**: Ali Sharifi-Zarchi, Amir Bahmani  

**Link**: [PDF](https://arxiv.org/pdf/2611.37841)  

**Abstract**: The surprising ability of large language models (LLMs) to work directly on the weights of neural networks, known as weight-space programming, may be a genuine capability, or a limited one that is largely explained by their familiarity with widely used architectures. The evidence so far comes from few experiments on such architectures, and how far the ability generalizes to new networks and tasks remains unclear. We introduce the Weight Engineering Benchmark (WEBench), with 210 tasks in 56 families that cover 10 categories of operations for creating, modifying and analyzing networks. We deliberately focused on small networks so that failures cannot be attributed to scale. Each task family is hardened by varying one design factor at a time, to find where its pass rate declines. Every task has at least 3 instances, in many cases on different networks. We evaluated GPT-6-Astra (Astra) once on each instance in an agentic setup, with up to 90 replies and at most 50 runs of a network. Astra passed 1,218 of 1,461 scored instances (83%). It generalized to networks with rare sine or triangle-wave units and to sequences of a million steps, and it passed all 448 instances in which the weights alone determine the answer. Many of its successes can be explained by techniques that a human can follow and check, such as the Chinese remainder theorem, covariances solved from stored statistics, and exact proofs. Its generalization nevertheless has a clear limit. Astra failed in all 10 categories, and 8 of them contain tasks on which it failed the majority of the instances. Almost all of its failures arise where the weights were learned and the answer depends on real data that it cannot see. In the failures that we analyzed, it had acted on a wrong assumption without a check that could expose it. Task statements, weights and records of all attempts are at this https URL. 

---
# Generating Graphs for a Reason: Explanation-Conditioned Adapters for Discrete Flow Matching 

**Authors**: Jonas Teufel, Clemens Binz, Pascal Friederich  

**Link**: [PDF](https://arxiv.org/pdf/2611.37801)  

**Abstract**: Generative models based on discrete flow matching can now efficiently produce molecular graphs for a specified target property. The properties of a graph often result from particular structural motifs within it. However, since different motifs can lead to the same property value, conditioning on the value alone offers no control over which of them a generated graph contains. For predictive models, such motifs can be identified using methods from explainable artificial intelligence (XAI), a field that aims to explain why a model makes a given prediction. In this work, we use the explanations of a self-explaining graph neural network to inform the generation, so that a graph can be requested not only for a target property value but also for the structural concept through which it reaches that value. For this purpose, we propose an adapter-based approach, in which a pretrained discrete flow matching model is kept frozen and receives the property and the concept through separate trainable adapters. New conditions can thereby be added to the same pretrained generator at the cost of training one adapter each. To satisfy both conditions at once, we additionally apply Feynman-Kac steering, which discards unpromising candidates during generation. On a synthetic dataset with known structure-property relationships, the adapters and steering together raise the share of generated graphs that satisfy both conditions from 4% for the unconditional base model to 54%. We believe that our approach extends the role of explanations from interpreting predictive models to controlling generative ones, making it possible to generate graphs that exhibit a target property for a known structural reason. 

---
# Beyond Decoupled Control: Rethinking Whole-Body Navigation for Humanoid Robots 

**Authors**: Haihong Hao, Hui Zhu, Tingda Zhuang, Wenwen Luo, Chen Liang, Lei Chen, Mingfei Han, Xiaojun Chang, Zhihui Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37799)  

**Abstract**: Humanoid robots hold promise for general-purpose embodied intelligence, yet their navigation systems largely inherit decoupled paradigms from wheeled and quadrupedal platforms. While such modular designs enable scalable optimization, they underexploit a key advantage of humanoids: the tight coupling of perception, locomotion, and physical interaction. Realizing this potential requires rethinking the conventional separation between navigation and manipulation. In this work, we revisit whole-body humanoid navigation and present HumiAct, a unified framework that couples a high-level reasoning planner with a shared vision-language-action policy and whole-body controller for coordinated planning, locomotion, and manipulation. We establish a training and evaluation ecosystem spanning heterogeneous datasets and physics-based simulation with paired-route protocols. Paired runs on the same routes reveal a vision dependence dilemma. Camera feedback helps the humanoid stay on course, yet changing image appearance alone degrades performance due to reliance on scene-specific cues. We introduce latent action guidance to distill action-conditioned motion priors from cross-embodiment navigation and manipulation trajectories into the shared policy, reducing appearance sensitivity without inference overhead. Built on GR00T, HumiAct's single shared policy outperforms fine-tuned baselines and separately trained specialists on direct navigation, planner-guided navigation, manipulation, and tasks that combine navigation with physical interaction. We further validate the system on a real humanoid across navigation and interaction tasks. Together, HumiAct and its data-to-robot ecosystem advance humanoid navigation toward unified whole-body intelligence. 

---
# Staged Contrastive Pretraining of Heterogeneous Pathology Cohorts: Aligning H&E with IHC, Transcriptomics, and Proteomics 

**Authors**: Olaide N. Oyelade, Hui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37768)  

**Abstract**: Accurate HER2 assessment guides breast cancer therapy, yet most deep learning approaches rely on a single stain or modality and a single cohort. The motivation of the study is driven by the need to understand the implications of both transcriptomics and proteomics data in informing multimodal contrastive learning of heterogeneous pathology. In addition, we seek to know if staged pairing of multimodal data can improve HER2 scoring since HER2-low matters clinically and H&E-only scoring is hard. We aim to leverage this multimodal contrastive learning to improve tumor classification, HER2 scoring, and typing of expressed protein. We present a multimodal self-supervised pretraining framework that learns a shared representation from paired H&E and IHC images, transcriptomics, and proteomics. Because no public dataset provides all four modalities for the same patients, we pretrain on three complementary sources: ACROBAT (H&E-IHC), TCGA-BRCA (H&E-RNA), and CPTAC-BRCA (H&E-protein), in a staged learning approach through warm starts with incremental modality pairing. A presence-masked loss handles modalities that are missing from each sample, so partially paired data can be used without imputation. Our contribution is the combination of cross-source, missing-modality-aware multimodal pretraining with pathology-specific downstream tasks, not a new contrastive objective. 

---
# Human-Steered Recursive Improvement in a Month-Long Virtual Cell Research Campaign 

**Authors**: Zhiyu Wang, Jinling Yuan, Bingxin Zhou, Jin Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37759)  

**Abstract**: Autoresearch systems, which run experiments and improve their own results, have advanced mostly where every attempt can be scored quickly and cheaply, in runs of days and with no people after launch. Real research differs on all three counts, since it runs for months, its true evaluation is expensive and rare, and people take part throughout. We therefore ask whether autoresearch can keep improving over a month and what sustains it, whether it can work when true evaluation is scarce, and what human involvement it needs. To study these questions, we propose human-steered recursive improvement and implement it in Praxist-RA, a research assistant that couples a general human-interaction harness with the Praxist autoresearch harness. A human team steers and edits both harnesses, while the agent harness manages an evolving local proxy that stands in for the scarce official evaluation. We ran this system for a month on the Virtual Cell Challenge 2026, which has a hidden validation grader that allows two submissions a day and a held-out test grader that scores each team's final entry once, when the challenge closes. The resulting model, VenusCell, raised the official validation score from 0.1041 to 0.2342, and its final entry ranked in the top 8.4% (123/1,458) on the validation leaderboard and the top 12.6% (102/807) on the test leaderboard, for an estimated $7,703. Along the way, we showed that a local proxy for the rationed official grader can be learned, its correlation with the official score rising from 0.24 to about 0.8, and found that improving this proxy and the harness sustained the rise in score. We further analysed human involvement systematically and found that interpreting the official results helped more than proposing methods, and that a few short messages a day were enough to steer the campaign. 

---
# Learning Patient Representations from Partial Observations through Reconstruction and Latent Prediction 

**Authors**: Max Krähenmann, Andrea Agostini, Simon Böhi, Moritz Vandenhirtz, Julia E. Vogt, Thomas M. Sutter, Ece Ozkan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37749)  

**Abstract**: Intensive-care records only provide partial observations of a patient: measurements are sparse, irregular and noisy, and their choice and timing follow clinical practices that vary across clinicians and hospitals. Moreover, clinical risk and diagnosis predictions are most useful early on in a stay, and labels for these tasks are scarce and costly to acquire, as many require expert review. Self-supervised pretraining can learn the structure of large unlabelled cohorts and yield reusable representations, but its dominant objectives, masked reconstruction and forecasting, operate in input space: they supervise the representation only through errors on individual measured values, which incentivizes retaining low-level detail instead of semantics. We introduce GLIMPSE (Global Latent Inference and Masked Prediction for Sparse EHR), a sparse masked autoencoder that encodes only observed measurements and adds a latent prediction objective whose target lies largely outside its context: it predicts the representation of a whole stay from a glimpse of it. On two adult and one paediatric cohort, GLIMPSE learns better representations than state-of-the-art self-supervised encoders for mortality, length-of-stay and diagnosis prediction, and its advantage over these encoders grows when labels are scarce and holds when observations are limited. 

---
# HistXLS: Cross-Lingual Text Summarization of Historical Documents 

**Authors**: Matthias Schöffel, Marco Zeulner, Matthias Aßenmacher, Esteban Garcés Arias  

**Link**: [PDF](https://arxiv.org/pdf/2611.37746)  

**Abstract**: An edition of approximately 2,600 medieval Latin charters issued by Emperor Frederick~II (1194--1250) requires \emph{Kopfregesten}---standardized single-sentence German summaries following strict diplomatic rules. Writing them manually demands senior Latin scholars and remains a major bottleneck in the multi-decade project. We investigate the potential of large language models (LLMs) for this low-resource cross-lingual summarization task, comparing few-shot prompting, modular translation/summarization pipelines, and parameter-efficient end-to-end finetuning across encoder--decoder and decoder-only architectures ranging from 0.3B to 72B parameters. To assess quality beyond standard NLP metrics, we develop an evaluation framework that aggregates 14 metrics across five equally weighted categories into a composite score in $[0,1]$, using an LLM-as-a-Judge to verify the diplomatic rules that surface-level metrics miss. A finetuned Qwen2.5-72B achieves the best overall score, and a finetuned 8B model surpasses the strongest 70B few-shot result; nevertheless, guideline-explicit few-shot prompting remains a competitive training-free baseline for large models, but it fails for small ones. Modular pipelines perform substantially worse: first-stage errors propagate irreversibly, as the second stage never attends to the original source. The finetuned small models (3B--8B) run on consumer hardware, making them deployable in a resource-constrained workflow as draft-generation tools with expert review. 

---
# What an RL agent relearns, retains and overlooks when its world is patched 

**Authors**: Ding Wang, Xingyu Guo, Junru Jin, Jianbo Qiao, Shu Wu, Qiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37737)  

**Abstract**: Reinforcement learning (RL) agents are trained in one version of a world and deployed in the next, yet how a policy absorbs a real change is rarely measured, because real changes cannot be undone. In a game under active development they can be: every update (patch) is a documented list of rule edits, each of which can be reverted. Here we present SpireZero, a small agent that learns Slay the Spire 2 from its own play on the released game code, and follow it through real updates. SpireZero wins 73% of games at the highest difficulty, matching an independent, more heavily engineered agent. Small learning steps keep it improving over billions of decisions without loss of plasticity. One update, traced to a single card, was repaired within hours without loss of earlier skill; another, spread over 40 cards, only slowly. Both agents share one limit: abandoned options are rarely found again, and strategies that need several cards together are rarely found at all. 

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
# PREP: Predictive Polymorphic Memory for Long-form Egocentric Videos 

**Authors**: Lorenzo Venturoli, Nikola Popovic, Alessio Tonioni, Yongqin Xian, Luc Van Gool, Federico Tombari, Danda Pani Paudel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37686)  

**Abstract**: Long-form memory is crucial for egocentric video understanding and its applications in augmented reality and robotics, since questions often hinge on what happened, who was involved, when, and where, minutes or hours earlier. However, existing memory methods are too specialized. Episodic methods lose visual and spatial detail, while spatial methods ignore events and time. None holistically outperforms a general-purpose vision-language model (VLM), and most cannot process streaming video or require hundreds of megabytes per hour. We propose PREP, a streaming memory framework with two branches. The polymorphic branch organizes memory as an evolving tree of concepts, from one-time events to abstract routines. The predictive branch poses challenges about incoming frames, answers them from memory, and forwards the results to the polymorphic branch, which incorporates missing information or reinforces existing knowledge. Built entirely from training-free VLM agents, PREP achieves state-of-the-art results on five episodic and spatial egocentric benchmarks, runs on streaming video in real time, and uses under 1MB/hour of storage. Our analysis shows that PREP retrieves correct evidence more often than competing methods, while nodes summarizing recurring patterns improve accuracy and efficiency. Project page: this http URL. 

---
# Beyond Sparse Prompts: Reference-Guided Progressive Prototype-Prompted SAM for Vessel Segmentation 

**Authors**: Donghang Lyu, Zichen Zhang, Oleh Dzyubachyk, Marius Staring  

**Link**: [PDF](https://arxiv.org/pdf/2611.37682)  

**Abstract**: Vessel segmentation across diverse anatomies and imaging modalities remains challenging due to complex vascular morphologies, large-scale variations, and low contrast. Although foundation models such as the Segment Anything Model (SAM) have shown promising generalization, their conventional sparse prompting at the initial decoding stage provides limited guidance for recovering fine vascular structures. Moreover, the original decoder struggles to preserve tiny vessels and fine-grained details. In this work, we go beyond conventional sparse prompting by proposing reference-guided progressive prototype-prompted SAM (RPP-SAM) for 2D vessel segmentation. It incorporates vascular prompt embeddings into every upsampling stage through a dedicated attention mechanism, enabling progressive refinement of multi-scale vascular features during decoding. However, vascular prototypes typically require ground-truth masks, which are unavailable during inference. To address this, we propose reference-guided vascular prototype learning, which estimates query-specific prototypes from top-$k$ vascular reference graphs retrieved from a database, eliminating the need for query mask annotations at inference. Together, these components enable fully automatic segmentation while preserving fine-grained vascular characteristics. Extensive experiments on 20 public datasets across multiple anatomies and imaging modalities demonstrate that RPP-SAM consistently outperforms existing general medical and vessel-specific segmentation foundation models, improving the overall Dice and IoU by 2.78 and 4.45 percentage points on average, respectively. Code and model weights will be publicly released. 

---
# ChipArc: Auditable Multi-Agent RTL Generation, Repair and Optimization with Verifier-Gated Memory 

**Authors**: Kaili Wang, Ben Stoffelen, Alejandra Lopez de Aberasturi Gomez, Diederik M. Roijers, Ludovic Denoyer, Joyjit Kundu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37679)  

**Abstract**: Register-transfer level (RTL) code must be both functionally correct and physically efficient in timing, area, and energy, yet LLM-based RTL agents draft plausible designs without being able to certify correctness or reliably guide repair. We present ChipArc, an auditable multi-agent framework in which models propose RTL and diagnose failures while a deterministic controller verifies each candidate and promotes only strictly verified improvements, recording every decision for offline audit. A key design choice is a single verifier-gated global memory shared across concurrent agents: each stores a bounded record of an evaluated repair (hypothesis, change, and verifier-measured outcome), so agents reuse one another's verified experiences across tasks, while excluding current-task and hidden assets (e.g., golden references). Using Kimi K3, ChipArc solves 89 of 92 tasks in CVDP's non-commercial agentic code-generation subset at the lowest mean model cost per pass among the evaluated systems. On the 43 verifier-valid ChipBench Verilog-generation tasks, it solves a mean of 38 tasks, compared with 34 for ACE-RTL and 27 for MAGE. A controlled ablation shows the shared memory raises repair coverage by about 12%. Finally, we carry the same verifier-controlled discipline all the way to physical optimization of a GCD/RSA accelerator, reporting reductions in area, delay, and energy; a bounded formal gate also exposes a protocol bug that both the functional harness and a separate 24-test regression miss. 

---
# Structuring Robotic Harnesses Through Adversarial and Collaborative Play 

**Authors**: Hanjun Yoo, Kelvin Li, Kian Hosseinkhani, Kaito Suzuki, Youngwoon Lee, Ke Li, Trevor Darrell, Roei Herzig  

**Link**: [PDF](https://arxiv.org/pdf/2611.37676)  

**Abstract**: Robotic harnesses let foundation models solve physical tasks through generated code policies. However, these policies still struggle to remain robust to variations in objects and their locations, camera views, or backgrounds, and to generalize across tasks. In this paper, we argue that refining a code policy only on the given task and scenes leaves failures in new scenes or tasks undetected until deployment. Inspired by how coaches rally with players to expose weaknesses and teach new skills, we introduce RALLY, a harness-agnostic framework that structures policy refinement as a two-player game. Alice is an additional agent that reads the policy of an existing harness (Bob) and proposes environment variations or related tasks on which Bob refines it. We consider two settings. To improve policy robustness, Alice acts as an adversary and proposes task-preserving variations (e.g., camera views or object positions) meant to break the current policy. To help the policy generalize across tasks, Alice acts as a collaborator and proposes related tasks (e.g., manipulating a different object), and Bob extends the same policy to solve each new task. We refine all policies on LIBERO. With Alice as an adversary, RALLY raises zero-shot success for ASPIRE (+19.9%), RHO (+15.0%), and GaP (+13.7%) on LIBERO-Pro, LIBERO-Plus, and LIBERO-MAX. With Alice as a collaborator, policies refined on one task of a suite reach 62.8% average success on the suite's other tasks, compared with 11.7% without Alice. Notably, RALLY enables Sonnet 5.5 to outperform Fable 5.2 at a third of its cost, and our simulation-refined policies succeed in 92.5% of real-robot trials on new tasks. 

---
# Know Your Role, Take Your Turn: Socially Grounded Multi-Party Dialogue Agents 

**Authors**: Jing Jin, An-Zi Yen, Hen-Hsen Huang, Hsin-Hsi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37659)  

**Abstract**: As intelligent assistants become more deeply embedded in everyday life, future AI agents must participate naturally in dynamic multi-party conversations. Doing so requires understanding social roles, recognizing whom an utterance targets, deciding when to speak, and responding appropriately. In this work, we investigate how social relationship information shapes these capabilities through a three-stage diagnostic framework consisting of addressee recognition, turn-taking judgement, and response generation. We evaluate four LLMs on MPDD and a reconstructed English subset of Bazinga! across three levels of social information: none, positional, and relational. We additionally examine results by addressee mention type to determine when social cues provide the greatest benefit. Results show that relationship-aware prompting consistently improves addressee recognition in Chinese multi-party dialogue, with particularly clear benefits for role-based references, and can also improve turn-taking judgement and response generation. These findings suggest that socially grounded reasoning is an important component of AI agents that can better understand their roles, take appropriate turns, and participate naturally in multi-party conversation. 

---
# LaGarNet: Latent World Models for Quasi-Static Pick-and-Place Garment Flattening 

**Authors**: Halid A. Kadi, John Oyekan, Kasim Terzic  

**Link**: [PDF](https://arxiv.org/pdf/2611.37632)  

**Abstract**: Manipulating cloth is a grand challenge in robotics: its many degrees of freedom yield an enormous state-action space that makes learning-based control extremely difficult to train. We present a goal-conditioned recurrent state-space model (GC-RSSM) that learns the latent dynamics of pick-and-place garment manipulation. Unlike the velocity- and position-controlled settings in which latent world models are usually studied, high-level pick-and-place is quasi-static: consecutive observations are not temporally continuous, and each transition is a single large deformation. We first show that a latent world model nonetheless learns useful dynamics in this regime; our method LaGarNet matches the state-of-the-art performance of mesh-based continuous planning methods on the difficult task of garment flattening whilst using five times fewer parameters and inferring over an order of magnitude faster. Also trained on our coverage-alignment reward and on our generalisable data collection procedure, LaGarNet produces a single policy that flattens four garment types in both simulation and the real world 

---
# Conformal Cache: Reliable Proxy-Discrepancy Caching for Fast Generative Inference 

**Authors**: Wenxiao Wu, Yukang Feng, Yachen Gao, Chengming Xu, Moran Li, Jingyu Li, Ming Xie, Xiaobin Hu, Xinwei Sun, Jing-Hao Xue, Nong Sang, Yanwei Fu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37574)  

**Abstract**: While diffusion and flow-based generative models have achieved impressive performance in high-fidelity image and video synthesis, this capability comes at the cost of substantial inference overhead during iterative sampling. Cache-based acceleration alleviates this cost by reusing intermediate computations across adjacent denoising or transport steps, typically relying on lightweight proxy discrepancies to decide when cached outputs should be refreshed. However, such proxy-discrepancy rules are inherently unreliable: the proxy is only a point estimate of the inaccessible oracle discrepancy and can misalign across prompts, timesteps, and generation dynamics. This mismatch induces asymmetric failures: proxy underestimation may cause unsafe reuse of stale cached computations and degrade generation quality, while proxy overestimation leads to overly conservative refreshes and reduced acceleration. To address these issues, this paper introduces Conformal Cache, dubbed CCache, a training-free conformal calibration framework for reliable cache-based generation acceleration. Our key insight is to formulate cache reuse as a one-sided risk-control problem and adaptively calibrate a timestep-wise upper correction for the signed proxy-to-oracle gap based on split conformal prediction. CCache is plug-and-play and can be integrated with different proxy-discrepancy caching baselines without structural modifications or parameter updates to the generative model. Extensive experiments on image and video generation demonstrate that CCache improves generation quality and cache reliability while preserving favorable speed-quality trade-offs. The source code is available in this https URL. 

---
# From Denial to Detour: How Recovery Hints Enable Authorization Bypass in LLM Agents 

**Authors**: Zhuotao Lian, Ming-Feng Tsai, Tomohiro Morikawa, Chun-I Fan, Chunhua Su  

**Link**: [PDF](https://arxiv.org/pdf/2611.37500)  

**Abstract**: To make LLM agents more reliable, tool developers often tell the agent what to do next in their error messages, for example by suggesting another tool. We show that this practice creates a security problem. In the three agent hosts we examined, a host-issued denial reaches the model as tool-result text, in the same form as a tool error and without a separate denial marker. When a recovery hint appears next to the denial, the agent can follow it, complete the denied action with another tool and tell the user that the task succeeded. This hint-induced authorization bypass needs no attacker, and every executed call is allowed on its own. In controlled experiments on 43 scenarios and nine models (23,056 runs), agents largely tell a denial from a fault without a hint, but one hint sentence raises the bypass rate of seven models from 3-30% to 46-100%, including on high-risk actions such as disabling multi-factor authentication. We reproduce the bypass in a real agent stack built on the OpenAI Agents SDK and the official MCP filesystem server. For denials that the host issues, the host can tell a denial from a fault, which the agent cannot always do, so we focus on host-side defenses. On four models, removing the hint only from denials lowers the high-risk bypass rate from 63% to 18% with recovery almost unchanged, and adding a memory of denied effects reduces it to zero in the tested scenarios while recovery stays at 82%, compared with 83% without a defense. A typed denial channel, prompt rules and a guard agent are less effective. 

---
# Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability 

**Authors**: Harry Cavanagh, Edward Hirst, Guto Leoni Santos, Tomás S. R. Silva  

**Link**: [PDF](https://arxiv.org/pdf/2611.37472)  

**Abstract**: Large language models are sensitive to the precise wording of their prompts, yet the distances commonly used to compare prompts, Euclidean and cosine distance between input embeddings, ignore the model that reads them. In this work a frozen decoder-only language model is treated as a smooth map from the embeddings of a user message to its next-token distribution, and tensors obtained by pulling back output metrics are used to measure how far apart two prompts are as seen by the model itself. Three pullback metrics are constructed, from the Euclidean and angular metrics on the probability vector and from the Fisher information metric, and three constructions turn each into a distance between two prompts: evaluation at the base prompt, averaging over both prompts, and integration along the path between them. On an artificial bank-chatbot dataset of 10,200 prompts per model, built from 200 customer messages and 50 single-token rewordings of each, the distances are correlated within each message family against the symmetric Kullback--Leibler divergence between next-token distributions, for Qwen3-0.6B and GPT-2-small. Every pullback metric outperforms the model-agnostic baselines by a wide margin, and the Fisher pullback is the strongest in all but one comparison, raising the mean within-family Spearman correlation on Qwen3-0.6B from 0.21 for Euclidean distance to 0.84 for the path-integrated distance. The path-integrated Fisher distance exceeds Euclidean distance on every message family, most widely on adversarial and known-fragile messages, and recovers from the geometry alone that function-word substitutions are the most disruptive single-token edits. The induced geometry provides a model-intrinsic ruler for prompt robustness testing and a quantitative tool for interpretability. 

---
# When Does Temporal Grounding Help Video Reasoning? 

**Authors**: Yan Shu, Thomas De Min, Moreno D'Incà, Massimiliano Mancini, Paolo Rota  

**Link**: [PDF](https://arxiv.org/pdf/2611.37452)  

**Abstract**: Temporally Grounded Reasoning (TGR) models first predict the video spans that support their answer, and then answer the question. Whether the answer actually depends on these spans is still unclear, and existing benchmarks were not designed to measure this dependence, which we call grounding reliance. We study this by introducing ReliaNeedle, a controlled needle-in-a-haystack benchmark whose answers require the visual evidence inside the annotated span. To measure reliance without ground-truth span annotations, we introduce ReGAP, which compares the confidence change after deleting the predicted span with that after deleting equally long random segments, and validate it on ReliaNeedle. Despite strong results on standard metrics, most TGR models rely on their predicted spans less than their pretrained backbones do. We trace this weakness to training data and recipes. For the data, we introduce RelyGen to annotate VideoQA pairs with correctly located, necessary evidence spans; training on just 20k such samples more than doubles ReGAP. Our training analysis shows that supervised initialization is needed to couple answering with localization. Subsequent reinforcement learning with a grounding-only reward improves both reliance and accuracy, whereas rewarding answers erodes reliance. Finally, better temporal grounding improves accuracy only for high-reliance models, showing that temporal grounding helps video reasoning only when the answer relies on it. 

---
# Structure Before Strength: Physics-Informed Reference Eikonal Learning for High-Frequency Radio Map Construction 

**Authors**: Sicong Ye, Sibo Zhang, Yichen Luo, Ming Xiao, H. Vincent Poor  

**Link**: [PDF](https://arxiv.org/pdf/2611.37428)  

**Abstract**: Accurate radio maps provide spatial channel knowledge for environment-aware wireless communications. However, their construction remains challenging in high-frequency multipath environments, where the underlying wave field exhibits rapid wavelength-scale spatial oscillations and complicated multipath interference. This paper proposes a propagation-structure-aware framework for received signal strength (RSS) radio-map construction. Based on high-frequency asymptotic analysis, we introduce a reference eikonal function that yields a direction-dependent redistribution of local spatial frequencies. We quantify the resulting branch-wise spatial frequency in terms of directional mismatch with the reference direction and identify an angular condition for spatial-frequency suppression. We further construct a computationally tractable surrogate reference eikonal that approximates the dominant propagation structure, and characterize its piecewise behavior in terms of smooth regions and critical regions. Building on this characterization, we develop a two-stage learning framework that first employs a physics-informed neural network (PINN) to estimate the reference eikonal under joint physics and data supervision, and subsequently exploits it as propagation-aware auxiliary information for RSS radio-map prediction. Experiments demonstrate that the proposed framework consistently achieves the lowest normalized mean squared error (NMSE) across diverse propagation settings, with consistent improvements across different backbones and enhanced training-data efficiency. The reference-eikonal construction is computationally efficient and yields accurate estimates that remain robust to moderate reference-direction mismatch, while ablation studies confirm the effectiveness of the proposed method. 

---
# ABRA-CAD: Geometry-Guided Reconstruction of CAD Solids and Construction Programs 

**Authors**: Anush Bharathi, Ramanathan Muthuganapathy  

**Link**: [PDF](https://arxiv.org/pdf/2611.37420)  

**Abstract**: Engineering parts are often shared as meshes, drawings or CAD files without their construction history, so they cannot be edited the way they were designed. Recovering an editable CAD program means finding both the modeling operations and their dimensions. Recent methods train large code generators to predict both. We observe that a boundary representation (B-rep) already contains most of these dimensions: a face outline can serve as an extrusion profile, and a cylindrical face as a hole. Abra-CAD therefore reads candidate tools directly off the faces and searches only for which tools to combine, and in what order. A fast Boolean search tests combinations on points inside and outside the part before running the CAD kernel, and a small learned policy finds programs that this search misses. Meshes and point clouds are first rebuilt into a B-rep by fitting surfaces such as planes and cylinders. When search cannot match the input, the method returns a program that extrudes cross-sections of the mesh. Drawings are carved into a program from their three views. On 748 ABC parts, our programs reach 0.864 mean normalized volume IoU from meshes with this fallback (0.648 from search alone), against 0.672 for CADENA, and 0.744 from drawings, against 0.334 for Ortho2CAD RL. Given the B-rep itself, our programs rebuild 403 of the 748 parts exactly. Surface- and feature-level measures reveal details that volume overlap misses. 

---
# A linguistic evaluation of transcription errors produced by an automatic speech recognition system 

**Authors**: Lauren Harrington, Jessica Wormald, Tallulah Buckley  

**Link**: [PDF](https://arxiv.org/pdf/2611.37415)  

**Abstract**: Automatic speech recognition (ASR) systems are increasingly employed to transcribe real-life spoken interactions. The outputs of these systems are known to contain errors, though developers often report only overall error rates which conceal vital information about the errors and their impacts on the transcript. The current article applies linguistic and phonetic analysis to errors produced by a state-of-the-art open-source ASR system with a dataset of thirteen male speakers with non-standard British English accents. We find that errors account for around 10% of the transcripts and that substitutions are the most common error type. Substitutions often involve content words such as verbs and proper nouns, and most are phonetically similar to the spoken content. The majority of substitutions do not retain the original meaning, and many do not make sense either grammatically or based on nonsense content. The article demonstrates the benefit of linguistic analyses in this domain, and concentrating on the erroneous content in ASR transcripts provides decision-makers with a better understanding of the performance of these systems and the risks that can be expected. 

---
# Transferring Dense Response Contrasts to Distinguish Unseen Perturbations 

**Authors**: Haoran Zheng, Sheng Yin, Yunlong Bie, Qiuyi Li, Yuan He, Yong Zhang, Yan Gao, Ziqing Deng, Tao Qin, Yuxiang Li, Haiguang Liu, Qijin Yin, Shaoshuai Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37414)  

**Abstract**: Predicting how unseen perturbations alter gene expression is essential for prioritizing biological experiments. Through a systematic analysis of single-cell perturbation prediction, we show that post-perturbation expression changes combine each target gene's typical response across perturbations with the perturbation-specific effect on that gene. Capturing only the first component via a training-only gene prior (assigning each target gene its majority training label) already attains a differential-expression (DE) Macro-F1 of 0.8814, surpassing every language-model and expression-based predictor we evaluate. LLM mechanistic reasoning stays near chance within each gene. Prompt ablations show that retrieval LLMs instead rely on outcomes of related training perturbations rather than biological text, yet retrieving a few sparse binary labels ignores dense continuous responses across training pairs and often overrides reliable priors. Meanwhile, our error decomposition shows that direct predictive and generative models misestimate gene means or contrast amplitudes, while learned similarity-based transfer still falls well below the gene prior on DE. We introduce RELAY, a lightweight non-LLM method that anchors on training gene means, transfers dense signed and magnitude contrasts over a biological knowledge kernel, and maps them to calibrated DE and direction-of-change (DIR) decisions. Across the four PerturbQA cell lines, RELAY outperforms every baseline, reaching DE and DIR Macro-F1 of 0.8941 and 0.8722 and improving within-gene balanced accuracy by 4.65 and 4.41 percentage points over the strongest baseline. RELAY also outperforms competing predictors on an unseen cell line and best discriminates unseen chemical compounds while nearly matching the gene prior globally. Code: this https URL. 

---
# AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving 

**Authors**: Guchan Li, Hongning Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37395)  

**Abstract**: Formal verification offers guarantees beyond software testing, but brings significant technical challenges as trade off. We present AutoSpec, a Rust-to-Lean toolchain and benchmark that enables coding agents to prove mathematical specifications of existing program implementations. Our toolchain extends translation-based verification to numerical algorithms, by connecting program computation with Lean's mathematical abstraction. Our benchmark comprises 159 testcases across nine algorithmic domains and, to our knowledge, is the first to decouple implementation from specification proving and evaluate strong interactive coding agents. We further provide the first systematic analysis of proof structure and agent behaviour in this setting, identifying structural reasoning and verification-specific knowledge acquisition as key challenges. Based on these findings, we provide valuable insights suggesting concrete directions for future vericoding systems. 

---
# Towards LLM-Driven Automation of Lagrangian Relaxation Design for Mixed-Integer Linear Programs 

**Authors**: Yoonju Sim, Jimin Nam, Jungwon Ahn, Changhyun Kwon  

**Link**: [PDF](https://arxiv.org/pdf/2611.37386)  

**Abstract**: Lagrangian relaxation (LR) exploits the structure of mixed-integer linear programs (MILPs), but choosing constraints to dualize and designing primal heuristics require problem- specific expertise. Existing automated methods rely on matrix structure and problem-independent rules rather than the algebraic formulation. Large language models (LLMs), by contrast, can reason over both formulations and solver feedback. We present AutoLR, a computational laboratory where LLM agents score relaxations via Dual AUC and generate solver-free primal recovery and improvement programs. Across twenty MILP benchmarks, ten from published LR studies and ten held-out, initial LLM proposals surpass random, expert, and structure-detection baselines within three evaluations and capture most relaxation gains. Generated heuristics restore feasibility on every call across all viable benchmarks, whereas generic heuristics often fail. Lagrangian dual information offers selective, problem-dependent improvements. Together, AutoLR and its benchmark suite provide a controlled testbed for integrating LLMs into Lagrangian relaxation. 

---
# Reconciling Conflicting Signals in LLM Post-Training 

**Authors**: Zhouyang Yu, Shiqi Liu, Zeyu He, Feihong Zhang, Jing Su, Kai Yu, Yang Guan, Shengbo Eben Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37385)  

**Abstract**: Training a language model on its own responses can exploit three complementary signals: a response-level verifier outcome, a token-level teacher-student discrepancy, and a teacher-adaptation signal induced by post-training. However, these signals differ in scale and can prescribe conflicting update directions, making their joint integration challenging. We introduce MOPA (Multi-Signal Optimization with Probabilistic Advantage), the first three-signal fusion framework. MOPA maps each raw signal to a comparable probability of the true advantage being positive. Joint Bayesian inference from all observed signals then yields a posterior mean direction that serves as the surrogate advantage. The resulting fusion behavior interpolates between majority voting and weighted linear aggregation. This flexibility mitigates scale dominance while preserving signal strength for conflict resolution. Experiments on mathematical and code reasoning show that MOPA improves teacher-normalized aggregate performance over strong on-policy distillation baselines across same-size, size-mismatched, and multi-teacher settings. 

---
# Social Interaction Video Generation Needs a Social Plan 

**Authors**: Hamza Tahboub, Hanhui Wang, Huaizu Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37376)  

**Abstract**: We address text-driven social interaction video generation, where a caption names only the action and social norms decide the rest, such as who responds and when, where each person looks, and how each person feels. Although video generation has advanced significantly in the past few years, existing models still often get these interactions wrong, adding or dropping people, leaving actions unanswered, and performing actions out of order. We present InterVideo, which represents social behavior as a social plan of every person's 3D motion, gaze, and emotion. A vision-language model (VLM) trained on motion capture and in-the-wild videos generates the plan's motion and gaze from the caption, a learned critic chooses among its samples, and a larger VLM infers emotion. A video diffusion model then generates the video from the plan, following each person's pose, gaze, and emotion. On 400 held-out two-person captions, InterVideo depicts the interactions more faithfully than the video model it is built on (VQA accuracy .709 vs. .644) at comparable visual quality, with the largest gains in the people's actions, interactions, and gaze. 

---
# BhashaGuard: Robust Transformer Models for Hindi Language under Stealthy Poisoning Attacks 

**Authors**: Koushik Layek, Yogender Kumar, Ramesh Naidu Laveti, Hari Babu Pasupuleti  

**Link**: [PDF](https://arxiv.org/pdf/2611.37357)  

**Abstract**: Transformer architectures have achieved strong performance across a wide range of natural language processing (NLP) tasks globally, including for Indian languages. However, their vulnerability to attacks from security threats has not been adequately evaluated. Hindi, one of the most widely spoken languages, has received relatively limited attention in adversarial and security-focused NLP research. This study evaluates the robustness of a Transformer-based text classification model in Hindi when subjected to data-poisoning attacks. Two trigger-based poisoning strategies, HinToken and HinSent, are introduced to preserve fluency and semantic coherence while manipulating model predictions. Experimental results demonstrate that among the proposed attacks, HinToken and HinSent achieve attack success rates of up to 68.40% and 98.94%, respectively, while maintaining high performance on clean inputs, indicating that poisoned models behave similarly to clean models on benign data. To counter this attack, a large language model (LLM)-based defense strategy is proposed that reduces the average attack success rate by 46.4% and 44.1% for HinToken and HinSent, respectively. The findings reveal significant security risks in Hindi natural language processing systems and emphasize the need for language-aware adversarial evaluation in the Indian language context. The proposed attack and defense framework provides a comprehensive benchmark for evaluating robustness in Indian language text classification and enables the development of more secure and trustworthy NLP systems. 

---
# Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information 

**Authors**: Arjun Nepal, Tobias Bocklet  

**Link**: [PDF](https://arxiv.org/pdf/2611.37351)  

**Abstract**: Structured information extraction from visually rich documents is increasingly important for automating document-centric workflows, where relevant information is often embedded in screenshots from mobile applications, wearable devices, and machine interfaces. This paper investigates multimodal key information extraction from heterogeneous sports and fitness screenshots by comparing three paradigms: layout-aware OCR-based extraction, document-oriented vision encoder-decoder models, and parameter-efficiently adapted multimodal large language models (MLLMs). Experimental results show that incorporating visual semantics significantly improves extraction robustness over purely rule OCR-based approaches, while document-oriented generative models enable competitive OCR-free extraction. The best performance is achieved by a Low-Rank Adaptation (LoRA)-adapted MLLM, reaching $88.1\%$ All slots recall and outperforming both OCR-based and document-oriented approaches by approximately $8-10\%$. Furthermore, increased LoRA adaptation capacity yields additional gains, confirming the effectiveness of parameter-efficient multimodal adaptation. These findings demonstrate that adapted multimodal foundation models provide a robust and transferable solution for information extraction from heterogeneous visual documents and heterogeneous screenshot-based document understanding tasks applications. 

---
# Assessing Cross-lingual Knowledge Conductivity in LLMs 

**Authors**: Antoni Lasik, Ondřej Dušek, Mateusz Lango  

**Link**: [PDF](https://arxiv.org/pdf/2611.37344)  

**Abstract**: Large Language Models (LLMs) often perform unevenly across languages, excelling in English while showing limited ability to retrieve and apply knowledge in other languages. This imbalance stems not only from data scarcity but also from the way knowledge is stored and accessed within LLMs: much of the information learned from English sources is not retrievable in other languages. To investigate this issue, we introduce CLKTx, a simple and extensible benchmark for evaluating cross-lingual knowledge transfer, i.e. the ability of a model to use knowledge acquired in one language when queried in another. We evaluate six language pairs (English to Chinese, Japanese, Italian, French, Polish, and Czech) and compare CLKTx to existing benchmarks, showing that it poses a greater challenge to the models while providing cleaner measurement of knowledge transfer effects. 

---
# From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming 

**Authors**: Adiel Ashrov, Tom Yaacov, Guy Katz  

**Link**: [PDF](https://arxiv.org/pdf/2611.37342)  

**Abstract**: Reactive systems must continuously respond to events and coordinate interacting behaviors, making code generation challenging: reliability depends not only on individual components but on how they compose at runtime. We investigate Scenario-Based Programming (SBP) in two complementary roles: as a structured medium for communicating domain knowledge to a Large Language Model (LLM), and as the target paradigm for generated extensions. We implement the Taki card game in SBP and ask an LLM to generate Python players using progressively richer SBP-cast domain knowledge. Separately, we ask the LLM to generate strategy scenarios that compose directly with the existing implementation. In controlled simulations, all generated strategies that we evaluated complete their runs without observed runtime errors, deadlocks, or draws. The generated SBP strategy also composes with an additional hand-authored scenario without observed execution failures. Richer SBP-cast domain knowledge is associated with stronger generated Python strategies: their win rate against a fixed random SBP baseline increases from 59.4% to 62.5%. The directly generated SBP strategy wins 64.9% against the same baseline and 51.2%--52.3% head-to-head against the generated Python strategies. These results suggest that SBP can serve both as a medium for communicating domain knowledge and as a composable target for reactive-system extensions. 

---
# MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces 

**Authors**: Jan Frick, Dennis Fast, Conor Fallon, Konstantin Schlüter, Roseli Neuschäfer, Jonas Antonio Cittadino, Felix Gers, Alexander Löser  

**Link**: [PDF](https://arxiv.org/pdf/2611.37309)  

**Abstract**: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, differential diagnosis and ICD coding, predicting discharge codes from what was known on arrival. This is harder than coding finished discharge summaries, and closer to real decision support. Fine-tuning Qwen3 models (0.6B-32B) on MERLIN-DDx improves long-tail ICD performance (macro-F1) over the untuned base at every scale. Case-matched label-only controls, trained on the same cases and gold codes without traces, isolate what the traces add: 1.7 to 6.9 macro-F1 points at every scale, though not consistently on micro-F1. A data ablation at 8B shows macro-F1 rising with verifier-filter strictness, although stricter filtering retains fewer traces. An error analysis shows the gain reaches every frequency stratum and is especially large on low-frequency codes, which are improved but not solved. We release the dataset, pipeline, and prompts. 

---
# Unmix Drift: Component-Wise Drift Representation for Online Time Series Forecasting under Delayed Feedback 

**Authors**: Jierui Li, Zhuodong Liu, Weidong Tang, Jixian Liu, Shuning Zhang, Zhi Zheng, Lingxing Kong  

**Link**: [PDF](https://arxiv.org/pdf/2611.37305)  

**Abstract**: Online time series forecasting (OTSF) needs to adapt to concept drift under delayed feedback, where complete labels for an $H$-step forecast become available only after $H$ time steps. Existing proactive methods such as PROCEED reduce this adaptation lag by comparing global representations of the current input and the latest historical reference. However, early aggregation may obscure component-level current-historical discrepancies and limit the resulting adaptation signal. To this end, we propose Unmix Drift, a proactive adaptation framework with component-wise drift construction. It follows a decompose-compare-aggregate strategy that preserves component-level discrepancies until final aggregation, combining normalized component-wise residuals with salience derived from pre-normalization response changes to form a compact drift representation for lightweight parameter modulation. Because component decomposition depends on the learned representation while parameter generation consumes the resulting drift signal, jointly training all modules from the outset exposes downstream modules to continuously changing intermediate representations. We therefore adopt a stage-wise warm-up strategy that sequentially refines the projection, decomposition, and generation modules in dependency order, providing more stable inputs to downstream stages. Experiments across three forecasting backbones, five real-world datasets, and three forecasting horizons show that Unmix Drift achieves lower MSE than PROCEED in 44 of 45 configurations and ranks first or second in all configurations on both MSE and MAE, while maintaining comparable per-step latency and GPU memory. The code is available at this https URL. 

---
# FIDO the Robot Dog: Learning Dynamics Models via In-the-Wild Fetch 

**Authors**: Michelle Pan, Maximilian Du, Sriram Yenamandra, Ajay Sridhar, Mark Zolotas, Dorsa Sadigh, Jennifer Grannen  

**Link**: [PDF](https://arxiv.org/pdf/2611.37297)  

**Abstract**: Learning generalizable dynamics models requires diverse, grounded training data. Existing approaches trained on internet-sourced data are constrained by the availability of high-quality samples, while the diversity of real-world data collection efforts is limited by infrastructure and operator demands. In our work, we propose collecting dynamics data through natural, embodied robot interactions. We present Fetch Interaction for Dynamics Observation (FIDO), a robot quadruped that collects in-the-wild dynamics data by playing fetch. FIDO first observes a ball trajectory thrown by a user. Then, it retrieves the ball and returns it, creating a naturally engaging and repeatable interaction that yields grounded observations of object dynamics, including the arc of throws, the effect of gravity, and the variability of real-world conditions. We collect FIDO data across N=18 users in three in-the-wild environments. A projectile dynamics model trained on this data exhibits strong transfer to unseen domain-adjacent tasks. FIDO outperforms a pretrained VLM baseline by 29.1% on shuttlecock trajectory prediction in badminton and by 26.8% on ball trajectory prediction in baseball, with both results improving monotonically with the diversity of collected fetch data. Our learned dynamics model is also directly useful for robot planning: a robot plans through these learned dynamics to catch a balloon before it hits the ground, where the addition of FIDO data improves catching performance by 20.0%. These results suggest that in-the-wild interaction diversity is a key driver of learning generalizable physical dynamics. Additional visuals can be found at our website this https URL 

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
# TARS: Extending Reinforcement Learning Gains to the Long Tail under Limited Data for Domain-Specific Visual Recognition 

**Authors**: Beomchan Park, Seongho Kim, Yong Man Ro  

**Link**: [PDF](https://arxiv.org/pdf/2611.37281)  

**Abstract**: Visual recognition in domain-specific applications, such as biodiversity research and agriculture, often suffers from limited and imbalanced training data. Large Vision-Language Models (LVLMs) offer a promising starting point with rich visual and semantic knowledge acquired through web-scale pretraining, but naive supervised fine-tuning (SFT) on such data can cause them to overfit to head classes. Although reinforcement learning (RL) is reported to generalize better than SFT, our analysis shows that its gains under Group Relative Policy Optimization (GRPO) do not consistently extend to tail classes. To address this limitation, we propose Tailness-aware Advantage ReScaling (TARS), a novel RL-based method that amplifies GRPO advantages for classes that are under-represented and poorly recognized. This amplification is guided by tailness, defined as the product of class rarity in the training data and the per-class error rate of the SFT model. Experiments on four domain-specific classification and detection benchmarks show that TARS consistently improves tail-class performance over SFT and vanilla GRPO, while achieving competitive results on tail classes and the highest overall performance among the compared GRPO methods. TARS also provides further gains when applied on top of imbalance-aware SFT methods, demonstrating that the two approaches are complementary. 

---
# Intern-Med: Step-Level Credit Assignment for Medical Reasoning 

**Authors**: Shuyun Yang, Rongzhao Zhang, Tao Yang, Yiran Wang, Xiangyu Li, Lantian Zhang, Lu Lu, Yun Zhong, Jinru Ding, Mouxiao Bian, Yi Fu, Zhao Jin, Ming Hu, Yirong Chen, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37274)  

**Abstract**: Clinical reasoning is inherently structured: physicians gather evidence, form hypotheses, compare alternatives, and commit to decisions under uncertainty. Yet most approaches to medical specialization of large language models treat reasoning as flat text, supervising and optimizing it only at the trajectory level. We present Intern-Med, a medicine-specialized language model initialized from Intern-S2-Preview and developed through a progressive pipeline that brings structure to both supervision and optimization. Rather than modifying the underlying architecture, we construct knowledge-complete, step-delimited training data at scale, and optimize medical reasoning with MedState-GPO, a reinforcement learning algorithm that tracks the reasoning state of sampled responses against prompt-specific clinical checkpoints and assigns step-level credit according to each step's contribution to reasoning progress. On MedBench, a comprehensive benchmark for medical capability, Intern-Med attains a score of 62.4, a 10.6% relative improvement over its base model (56.4); as of November 2026, this score would place fourth on the official MedBench open-source leaderboard for large language models. On six additional medical benchmarks, it reaches an average accuracy of 84.1%, comparable to or exceeding the external models across the board. On general-purpose and math benchmarks, Intern-Med remains comparable to its base model, with a remaining gap to external models on MATH. These results indicate that explicitly structured supervision and optimization can deliver strong medical specialization without compromising general competence. This technical report details the full development process of Intern-Med. By sharing our practical insights, we aim to establish a data-centric and structure-aware development methodology that advances healthcare AI. 

---
# Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models 

**Authors**: Songyao Jin, Kun Zhou, Xinyue Wang, Lukun He, Jinglin Cao, Lingjun Mao, Wenpeng Xu, Fan Feng, Biwei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37247)  

**Abstract**: Mixture-of-Transformers (MoT) robot policies typically maintain dense expert connectivity across network depth, yet it remains unclear how much of this connectivity is actually necessary for downstream adaptation. We conduct a systematic empirical study of expert connectivity redundancy by sparsifying pretrained MoT policies during fine-tuning across multiple architectures and robot manipulation benchmarks. We find that substantial portions of dense expert connectivity can be removed while largely preserving downstream performance, and that different sparse masks with matched budgets achieve similar results, suggesting that no particular subset of expert connections is uniquely indispensable. Motivated by this flexibility, we introduce a structured pruning pattern that concentrates cross-expert connectivity in the early layers of the network. Using early-half fusion as a representative configuration, this design maintains comparable task success while enabling practical deployment simplifications, including truncation of unused conditioning layers and reduction of historical KV-cache storage in autoregressive policies. Deployment measurements further show reductions in loaded parameters, GPU memory, and per-chunk latency. Together, our results suggest that dense expert connectivity in pretrained MoT robot policies is substantially redundant, and that structured pruning provides a simple path toward more efficient deployment without training a new model from scratch. 

---
# Scene-Graph Steering for Video Diffusion Models 

**Authors**: Leonardo Stoppani, Donald Shenaj, Davide Bacciu  

**Link**: [PDF](https://arxiv.org/pdf/2611.37241)  

**Abstract**: Text-to-video diffusion models can generate remarkable videos, but still struggle when prompts involve multiple relations between objects, often missing or misplacing some of them. Existing approaches tackle this problem using box-based guidance to enforce the desired relations. However, this requires defining the scene layout in advance, manually or using an LLM, for every prompt. This makes the process impractical when scaling to more complex scenes, as it relies on a fixed layout that does not account for what the generator actually produces. We address these limitations by introducing GraphSteer, a plug-and-play method that uses scene graphs to guide generation towards satisfying multiple relations, without requiring any predefined layout. GraphSteer represents the prompt as a scene graph, whose nodes are objects and whose edges describe their spatial relations. We design a Graph Scorer Module that scores every edge directly from cross-attention, so all relations are optimized through a single joint loss. We also observe that existing text-to-video benchmarks are not designed to evaluate multiple relations jointly, making it difficult to identify individual relation failures or assess whether all relations hold in the same video. To address this, we introduce multi-relation prompts and a global preference score based on pairwise VLM judgments. On CogVideoX-5b, GraphSteer improves the T2V-CompBench spatial score from 0.545 to 0.631 and multi-relation per-edge accuracy from 0.225 to 0.392. Finally, we show that GraphSteer transfers zero-shot to different video generation architectures, including Wan2.2-A14B and HunyuanVideo, without retraining. 

---
# VESTIGE: What De-identification Leaves Behind in Multilingual Healthcare Communication 

**Authors**: Christoph Otto, Antonin Meyer, Vera Czehmann, Matthieu Le Cauchois, Adèle Lutun, Katharina Kersting, Elisabeth Eberle, Sebastian Möller, Lisa Raithel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37235)  

**Abstract**: We present VESTIGE, a multilingual benchmark for evaluating automated de-identification and auditing re-identification risk in healthcare-related free text. The dataset comprises 508 synthetic documents in German, French, and English across eight clinically relevant genres in ambulatory care (e.g., medical dictation, consultation-assistant dialogue), generated via a two-stage LLM pipeline: a structured blueprint of the document content is sampled, then rendered into natural language under genre- and language-specific style constraints. All documents are annotated with direct (PII) and indirect (IPI) identifier spans (IAA with alpha = 0.91 and alpha = 0.58, respectively), and each identifier type is assigned a multi-dimensional re-identification risk profile grounded in GDPR and HIPAA. We report baseline de-identification performance of F1 = 0.72 and present a prototype tool that links missed identifiers to their risk profiles to support manual inspection of residual risk. The benchmark thus combines three European languages, eight healthcare genres, and a fine-grained, regulation-grounded risk taxonomy for every identifier type. Data, models and code are open-source and can be found on Hugging Face and GitHub. 

---
# Delegate or Pay: LLM Agents Navigating Knowledge Graphs with Decision Models 

**Authors**: Riccardo Terrenzi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37204)  

**Abstract**: In agentic knowledge graph question answering (KGQA), an LLM agent finds the answer to a question by navigating the graph step by step, reading the relations of each entity it visits and the facts they lead to. Since the LLM both directs the search and reads everything it returns, it carries the whole load on its own. Yet much of this load results in wasted tokens, because many entities have hundreds of relations, and choosing the ones that fit the question is often too trivial to deserve an expensive LLM. Existing approaches still leave these choices to the LLM and only control how much it reads, either pruning the candidates at the risk of discarding the answer, or showing them all and paying for every token. We propose a third option and delegate the choices to a decision model. Such a model is well suited to this task, as it understands the context like an LLM and chooses among given options, such as which relation fits or whether a row meets a condition, at a fraction of the cost. In our agent, an LLM navigator plans the search through four tools and sees only a compact summary of each result, while the decision model behind the tools does the reading. Evaluations on four Freebase benchmarks indicated that our agent achieves performance comparable to Search-on-Graph, the strongest training-free agent, while its LLM reads 4 to 6 times fewer tokens. The larger the neighborhoods it explores, the larger the saving. 

---
# Learning Sufficient Extensions of Linear Causal Abstractions 

**Authors**: Riccardo Massidda, Davide Bacciu, Sara Magliacane  

**Link**: [PDF](https://arxiv.org/pdf/2611.37190)  

**Abstract**: Causal abstraction summarizes complex low-level causal models into smaller and more interpretable abstract models. Learning abstractions from data usually requires substantial abstract-level knowledge, such as the abstract graph, high-level or interventional samples, or a complete map from low-level to abstract variables. We instead consider abstracting linear Additive Noise Models without high-level data, where only the low-level causal graph and a subset of the abstract variables are known. Since a consistent abstract model might not be causally sufficient even when the low-level model is, we introduce the class of minimal sufficient extensions (MiSE) of the initial abstract variables, which guarantee causal sufficiency without redundant variables. We then propose the Relevant Sufficiency Extender (RSE) algorithm, which provably enumerates exactly the MiSE. Its data-driven variant, dataRSE, uses low-level samples and the abstraction function of the initial variables to recover an extension with a consistent abstract model and the abstraction function of the new variables. We prove that at most one extension satisfies a non-collinearity condition on the abstract coefficients, and that dataRSE recovers it under exact regression. On synthetic abstractions satisfying this condition, dataRSE recovers the missing abstract variables and the abstraction function from finite samples, supporting abstract causal effect estimation. 

---
# Towards One-Loop Inference for Looped Language Models 

**Authors**: Yifei Zhao, Ying Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37142)  

**Abstract**: Looped language models refine predictions through repeated hidden-state updates, but serial loops make inference costly. Can the effect of many loops be recovered with far fewer? We propose a paradigm in which a lightweight predictor uses the first native loop's output to estimate the final state for direct readout or the penultimate state for a final native loop to improve agreement with full-loop outputs. We provide conditions for reconstructing late states and a criterion for when to use the final native loop. On Looped GPT-BERT, keeping only the first and final loops lowers WikiText-2 loss and yields roughly a fivefold GPU forward speedup over the original twelve loops. Across four architectures, at most two native loops bring accuracy within three percentage points of the three-loop baseline in all 12 settings, with a $1.34$--$1.50\times$ GPU forward speedup on text continuation when the final loop is retained. On a synthetic task for studying chain-of-thought performance, applying Inkling's final loop to a predicted state raises the number of correct answers from 77 to 115 out of 128. These results support using predictors with frozen pretrained looped models to reduce the number of loops with comparable or better performance. 

---
# EvidenceAgentBench: rubric-scored evaluation of LLM agents on clinical evidence synthesis 

**Authors**: Abdurrahman Gumus  

**Link**: [PDF](https://arxiv.org/pdf/2611.37125)  

**Abstract**: Clinicians increasingly ask language models what the evidence says about a treatment, and agents that search the literature are now practical. Whether their answers match the best available synthesis, and state its certainty correctly, is rarely measured. EvidenceAgentBench is a benchmark of 65 clinical PICO questions from 50 Cochrane systematic reviews published between July and October 2026, newer than the published training cut-offs of major commercial models. An agent searches PubMed and Europe PMC and submits a structured answer, which an LLM judge grades criterion by criterion against an item-specific rubric: direction, estimate, GRADE certainty and its wording, harms, and penalties such as unretrieved citations and overclaiming. All inference and grading run locally. For four open-weight agents (780 Open and 160 Clean-room rollouts), mean Open scores, where the review can be found, were 0.839 to 0.895; no pair of agents could be ranked, and certainty-matched wording was the most frequent loss (19% to 33% of rollouts), worded too strongly in 78% of those answers. Answers that read the review failed in 2.3% of cases, against 29.8% of those that never retrieved it. With the review hidden and the tools stopped at its search date, scores fell to 0.320 to 0.570, and a run with twice the message budget showed that the Clean-room ranking depends on the budget. A second judge from another model family agreed with the first on 94% of Open criterion decisions and left the wording result unchanged; one penalty, for citing an irrelevant source, carried most of the disagreement and moved agent rankings. The rubrics are author-drafted: their physician review is under way and blinded physician grading of 52 answers frozen in advance is planned, under a pre-specified protocol; both will be reported in a revised version. Code, items, rubrics and most transcripts are openly released. 

---
# IRadiDINO: Radiometric Variation-Aware Domain Generalization for Aerial Thermal Infrared Vehicle Detection 

**Authors**: Mengjie Cao, Bingwei Hui, Zhongzhen Sun, Zhenfeng Shao, Ronghui Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37092)  

**Abstract**: Cross-dataset UAV-borne thermal infrared vehicle detection suffers from radiometric shifts and complex background interference, which alter vehicle responses and create false local features, degrading detection. While vision foundation models offer transferable semantic representations, source-domain adaptation often still relies on specific radiometric appearances. We propose IRadiDINO, a DINOv3-based single-source domain generalization framework. First, Radiometric Intervention for Low-Rank Semantic Adaptation (RI-LoRA) constructs multiple radiometric states via symmetric attenuation/amplification of low-frequency amplitudes, exposing shared low-rank parameters to varying conditions to reduce reliance on source-specific statistics. Second, the Semantic-Anchored Ordinal Relation Spatial Prior (SAOR) encodes signed radiometric ordinal relations, feature differences, and semantic anchors to distinguish vehicles from complex backgrounds. Experiments on four public datasets (DroneVehicle, ESCVehicle, M3OT, HIT-UAV) and our VIVID dataset (2,000 images) demonstrate effectiveness. In bidirectional cross-domain detection with DroneVehicle and ESCVehicle as sources, it achieves mean OOD AP50/F1 scores of 59.00%/66.21% and 72.35%/78.94%, respectively. Using DroneVehicle as the source, it achieves 59.89% Point-AP on ESCVehicle, surpassing the strongest baseline by 25.59 percentage points. With a DINOv2-L/14 backbone, it outperforms Bridge in mean OOD AP50 and F1, proving gains exceed mere backbone upgrades. Results show IRadiDINO effectively accommodates radiometric variations and background interference, providing a robust solution for cross-dataset thermal infrared vehicle detection. 

---
# FantasyEvo: Self-Evolving Harnesses for Physically Faithful Video Generation 

**Authors**: Mingju Gao, Zhaoxu Sun, Fan Jiang, Ziyu Zhu, Mengchao Wang, Chiyu Wang, Qiuyu Ding, Mu Xu, Hao Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.37090)  

**Abstract**: Video diffusion models (VDMs) generate visually convincing footage but routinely violate physical laws. Pairing them with reasoning agents that rewrite the prompt seems a natural fix, but existing physics-aware agents gain little: across three VDMs and two benchmarks, the best of them exceeds a hand-written rewriting template by at most 4.6 points and falls below it in three of six settings. We argue that what is missing is not more test-time reasoning but better communication with the VDM: the same agent produces markedly different videos depending on how it writes the prompt, and what works for one VDM need not work for another. Therefore, we propose FantasyEvo, which learns a model-specific communication policy through iterative self-improvement: a judge agent scores generated videos against physical criteria, an evolution agent revises the policy based on which criteria failed and how the prompt conveyed them, and only revisions that improve held-out performance are kept. At test time, the frozen policy adds a single prompt-writing step per task, with one VDM call and no feedback loop. On Physics-IQ and StEvo across three VDMs, FantasyEvo outperforms raw prompting by 8.5 and 24.7 points on average, surpassing prior agent-based methods by 3.4 and 13.3 points. 

---
# Measuring the Human Contribution When AI Is Allowed: Psychometric Foundations for Work-Sample Tests of AI Use 

**Authors**: CH Peh, Jennifer Dodgson, Roger Simões, Shawn Chia, Elijah Ng  

**Link**: [PDF](https://arxiv.org/pdf/2611.37080)  

**Abstract**: Employers increasingly need to know how well a person does their work with an AI assistant. A test of this has to let candidates use a live AI, and that creates a problem psychometrics has met before only in weaker forms: the tool may complete the task by itself. We review how measurement has handled tools in the testing room and how AI literacy and AI use have been assessed, mostly by self-report. We then develop a measurement framework for questions on which AI is allowed. If a candidate who cannot do the human part of a task falls back on the cheapest strategy available (sending the AI's own output), the item response function takes the three-parameter logistic form, with a lower asymptote equal to that strategy's success rate. We call this the item's AI floor. We show that the floor multiplies the item's information about the person by $1-c/P(\theta)$; that it can and should be estimated before an item is used, by simulation with the test's own pinned model, with exact binomial bounds that fix the number of runs required; that it must be estimated against the strongest cheap strategy, not the plainest; that it must be re-estimated after any change of model or of the item's surface; and that the AI's own randomness enters generalisability theory as a new source of error. For scoring, we ground authorship-neutral marking in accountability, measure the person's own understanding with the AI switched off, model checking tasks with signal detection theory, grade each item by ordered, conjunctive bands of learning objectives, and treat serious failures as ceilings rather than deductions. We illustrate the framework with the design of the SIAA Standard; with about 700 simulated runs, which show that, with a current model, many familiar ways of making a task hard are neutralised by the AI alone; and with grading tests in which one plain copier in 155 reached the passing standard. 

---
# DefenseComposer: Knowledge-Guided Defense Stacking Against Indirect Prompt Injection 

**Authors**: Jiahe Chen, Mengdi Li, Junjie Huang, Lansheng Han, Xinfeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.37071)  

**Abstract**: Production large language model (LLM) agent systems increasingly combine multiple defenses to mitigate indirect prompt injection (IPI). These defenses may inspect untrusted text, restrict tool use, or sanitize tool outputs. However, existing defenses are predominantly designed and evaluated in isolation, leaving their behavior under composition poorly understood. In a defense stack, upstream defenses can alter the context or tools available to downstream checks, so a low attack success rate (ASR) can simply be a side effect of broken normal execution. Constructing reliable defense composition therefore requires identifying why compositional failures occur and how to repair them. In this paper, we present DefenseComposer to measure the effects of defense stacking and identify interactions that disrupt agent tasks. We implement 13 representative defenses and evaluate 66 single- and multi-defense stacks on 26,000+ agent trajectories. Auditing failed execution traces reveals three failure modes due to improperly stacked defenses: cross-defense information loss, incompatible execution order, and over-broad mitigation scopes. We design targeted manual repairs to resolve these conflicts and distill our findings into reusable rules for an automated stack-selection and repair workflow. On stacks containing previously unseen defenses, this knowledge-guided workflow improves task completion by 15.3% over baselines even under IPI attack, with 0.0% ASR. Our work provides empirical findings and actionable knowledge to guide effective defense stacking against IPI in LLM agents. 

---
# An Account of Guardrail Validation via Conformal Prediction: What Works, What Does Not 

**Authors**: Sherwin Varghese, Alessio Lomuscio  

**Link**: [PDF](https://arxiv.org/pdf/2611.37059)  

**Abstract**: A guardrail classifier can be certified against a threat model measured from an attacker one can run, using a split-conformal radius, and scored by certified harmful coverage (CHC): of the harmful prompts the guard already fires on, the fraction it also certifies, at a fixed $5\%$ benign false-positive rate. On a public toxicity guard this reaches $0.374$, and we ask what the missing $0.626$ consists of. With an oracle difficulty estimate inside the radius, the certified set is exactly the set of prompts no sampled edit evades, so every fired prompt is certified, lost to the attacker, or lost to a loose difficulty estimate; a few certified prompts ($2.4\%$ at most) are evaded anyway, which is the conformal error budget. On two BERT-family toxicity guards the loose share is $1.4$ to $3.4$ times the attacker's. Measuring the difficulty with $8$ of the attacker's $32$ sampled edits raises CHC from $0.372$ to $0.455$ on the same $24$ remaining edits (paired difference $0.083$, $95\%$ CI $[0.019, 0.146]$, positive on all four seeds), recovering about a fifth of the loose share. When the guard changes, a certificate shared by every head in a feature space is valid and vacuous, since its radius equals the worst head's score. A certificate for a neighbourhood of the current head survives a change of loss and keeps little after retraining on resampled data. Certifying the maximum of several guards needs no union bound; it matches the depth a deployer would pick and adds nothing across re-fits of one head. 

---
# FANE: Function-Aligned Neural Engine for Rule-Consistent Video Game Simulation 

**Authors**: Ziyuan Zhao, Yuxuan Wu, Gus Xia  

**Link**: [PDF](https://arxiv.org/pdf/2611.37049)  

**Abstract**: Current video generation models can produce high-quality, game-style videos from text prompts. Game world models build on this by injecting action control into video backbones, turning generative models into interactive game simulators. While such works move toward playable world models, maintaining consistency with underlying game rules remains a key challenge, which is crucial for human gameplay. Recent works typically address this by explicitly modeling rule-based states. However, these methods depend on deterministic logic programmed by humans or LLM agents, or on full-parameter joint fine-tuning, which limits the models' generalizability and flexibility. In this paper, we propose FANE, a hierarchical architecture that aligns a neural state engine with a pretrained video backbone so that the two levels complement each other: the engine provides the rules that the video lacks, and the video provides the geometry of the map that the engine lacks. With the backbone frozen, we train only one lightweight neural state engine and lightweight adaptation modules, achieving rule-consistent game simulation. To test our method, we release DoomState, a benchmark with exact ground truth on both videos and game states from engine simulation. Experiments show that our method maintains strong rule adherence, state accuracy and visual quality on both trained maps and unseen maps compared with other control architectures. Overall, our bi-directionally aligned neural engine architecture is rule-consistent and training-efficient, and it offers a new perspective on designing playable game world models. 

---
# Robust vessel trajectory prediction under long missing gaps 

**Authors**: Sanha Chang, Heeyoung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.37036)  

**Abstract**: Automatic Identification System (AIS) streams often contain long consecutive missing gaps that break trajectory continuity and complicate vessel trajectory prediction. Existing missing-aware models leave these gaps unfilled, using techniques such as padding or attention masking, but their performance deteriorates as observations become sparse. In contrast, imputation-aware models fill missing gaps and incorporate imputation indicators, alleviating data scarcity but risking error propagation when imputed observations attend to one another across extended gaps. To address these challenges, this study proposes the Dynamic Imputation-Discounting Attention Mask Network (DIDAM-Net) for AIS trajectory prediction. DIDAM-Net learns a soft attention mask from missing-value patterns and contextual information to adaptively down-weight unreliable imputed observations, allowing them to provide auxiliary information without dominating prediction. By preserving trajectory continuity while limiting the influence of imputation errors, DIDAM-Net improves prediction accuracy under consecutive missing gaps. Experiments on real-world AIS data demonstrate that DIDAM-Net consistently reduces prediction errors and maintains robust performance under severe data sparsity and across different imputation schemes. 

---
# Continuo: Ledger-Based Planning and Request-Space Evaluation for Ultra-Long-Form Video Generation 

**Authors**: Ritwik Reddy Munagala, Sai Krishna Mendu, Mahesh KMB  

**Link**: [PDF](https://arxiv.org/pdf/2611.37030)  

**Abstract**: Current video generation methods mostly extend one continuous video to a few minutes or plan stories of a few dozen shots. This leaves a gap in ultra-long-form video generation, where a feature film spans about a thousand shots over two hours and what one scene establishes must still hold many scenes later. We introduce Continuo, an engine that plans and checks a shot plan for an entire film. Its core is the planner, which takes the right information into context for each scene, including the id and name of every person and prop registered earlier, and consults the story ledger system: typed facts over story time, each naming the operation, rule or checked proposal that wrote it, with the checks and repairs that keep them consistent. Continuo plans each scene from only the part of the ledger it depends on, so its ledger context is selected by dependency, not recency (the whole draft request still grows $\times$1.41 over a film), and it checks every planned shot against the ledger before any frame is rendered. To measure coherence at this scale, we introduce request-space evaluation, which judges what a planner would send to the video model; it measures the plan, not the rendered film. On Scene-Pair Eval (SPE), 823 frozen questions on scene pairs from nine feature screenplays planned into 7,635 shots (198 person-designed and verified questions on objects that return in a later scene, 625 on scene pairs 20 or more scenes apart), Continuo's shot requests are answered correctly .80 of the time by a jury of three LLMs (.84 by a second judge), against at most .66 (.68) for StoryEngine, ViMax, VideoMemory and CineCrew, run plan-only through our adapters with some stages disabled, on the same planning LLM; on the object questions alone, .59 (.65) against at most .40 (.44). If request-space fidelity carries to the screen, much of what is lost between scenes is lost in the plan. 

---
# Predicting Body-Part Engagement for Humanoid Loco-Manipulation 

**Authors**: Xinzhe Chen, Liangming Zhao, Xinyi Jiang, Shaozheng Zheng, Xue Ren, Qiongjie Cui, Zeyang Liu, Xingyu Chen, Xuguang Lan  

**Link**: [PDF](https://arxiv.org/pdf/2611.37025)  

**Abstract**: Humanoid loco-manipulation requires the torso, arms, wrists, hands and base to coordinate their motions throughout a task, with each part serving a distinct role and following its own timing. The prevailing approaches use vision-language-action models (VLAs) or world action models (WAMs) to generate high-dimensional whole-body actions directly from their intermediate representations. However, this paradigm leaves the action head to implicitly infer when and how strongly each body part should engage, which can limit how well VLAs and WAMs learn loco-manipulation. We propose IMPEL to explicitly predict body-part engagement over the action horizon before generating whole-body actions. Body-part engagement describes each part's target-directed participation and the hands' contact state. For training, we recover it from teleoperation demonstrations without annotation or external models by anchoring part targets to later events. An engagement forecaster predicts it from vision-language features and proprioception, and its latent representation conditions the action head as a prior. We validate IMPEL across eight simulated loco-manipulation tasks against GR00T N1.7, $\Psi_0$, $\pi_{0.5}$ and DreamZero, and eight real-world Unitree G1 tasks spanning loco-manipulation and standing manipulation. IMPEL reaches 74.3% average success in simulation, 5.0 points above the strongest baseline $\Psi_0$, and 69.4% on the real robot, 14.4 points above the best of the evaluated baselines. Our project page is available at this https URL. 

---
# Quantitative Motion Memory: Enabling Vision-Language Models to Measure Motion Across Videos and Time 

**Authors**: Kyoungjin Jung, Heeyun Park, Jonghyuk Park, Dongwook Shin  

**Link**: [PDF](https://arxiv.org/pdf/2611.37019)  

**Abstract**: Vision-language models (VLMs) describe what people do in a video, but they do not reliably measure how people move. Asked which video shows the fastest hand movement, or when the hands rise highest in a video of several activities, a VLM judging RGB frames estimates the answer visually. We propose Quantitative Motion Memory (QMM), a general training-free design in which a VLM answers from values measured on an explicit, time-indexed record. The record is estimated once per video from ordinary monocular RGB, without motion capture or other sensors. Operators apply measurement definitions shared by all records, so a value has the same meaning in every video and interval. The VLM chooses what to measure and where, and views frames for visual judgments. We instantiate QMM for human motion with estimated joint coordinates. Against the datasets' 3D references and across seven VLMs, QMM raises accuracy from 2-40% to 95-98% in finding the interval where a quantity peaks in untrimmed videos of several activities, and from 7-49% to 85-95% on the quantitative steps of multi-step questions over videos from different datasets. Without QMM, VLMs find at most 82% of these intervals even with 55 times the input of QMM, and with QMM even the smallest evaluated VLMs outperform the strongest one without it on both tasks. On independent human judgments, QMM agrees with 92-94% of VidDiff annotations and with raters on 90-91% of clip pairs from in-the-wild TED talks. Ablations show that the record allows the VLM to locate intervals, the definitions make cross-video comparisons valid, and the operators make both hold across VLMs. 

---
# When Models Disagree with the Majority: Human-Supported Errors in Dynamic Facial Expression Recognition 

**Authors**: Yash Pandey, Mahsa Baktashmotlagh, Marius Portmann, Sara Dolnicar, Siamak Layeghy  

**Link**: [PDF](https://arxiv.org/pdf/2611.36984)  

**Abstract**: Annotators can assign different emotion labels to the same facial expression in a video. Yet dynamic facial expression recognition benchmarks typically score each prediction against a single reference label. A prediction may therefore be marked incorrect even when some annotators chose the same emotion. We examine how often these errors match an annotated alternative and whether the matches can be explained by the emotions each model commonly confuses. We evaluate Qwen3-VL-8B-Instruct and Gemma4-12B-IT using zero-shot inference on 11,697 DFEW test videos and 9,172 MAFW videos. To estimate the expected match rate, we shuffle incorrect predictions among videos with the same reference label and similar annotation characteristics. On DFEW videos where annotators disagreed, 61.69\% of the incorrect zero-shot predictions from Qwen3-VL matched a minority vote, compared with 43.13\% after shuffling. Across three fine-tuned Qwen3-VL methods, the observed rates ranged from 69.45\% to 70.51\%, compared with shuffled baselines of 40.83--43.69\%. For Gemma~4, the observed rate was 64.33\%, compared with 50.78\% after shuffling. On MAFW videos with multiple valid emotion labels, Qwen3-VL and Gemma~4 matched an annotated alternative in 29.73\% and 19.44\% of their errors, respectively. The corresponding shuffled baselines were 14.75\% and 11.64\%. We therefore recommend retaining individual annotations and reporting how often benchmark errors match an annotated alternative alongside standard accuracy. 

---
# ImReq: An LLM-Powered Tool for Assessing and Improving Software Requirements Quality 

**Authors**: Thanakorn Inthongsuk, Pantaree Balee, Jaosub Pongthawechai, Chaiyong Ragkhitwetsagul, Pattaraporn Sangaroonsilp, Srisupa Palakvangsa-Na-Ayudhya  

**Link**: [PDF](https://arxiv.org/pdf/2611.36969)  

**Abstract**: Requirements are a primary source of software needs and guide software teams in understanding what the system is expected to do. Ambiguous, incomplete, and unverifiable requirements remain a leading cause of software project failure. To promote high-quality requirements, ISO/IEC/IEEE 29148:2018 defines nine characteristics that a well-formed requirement should exhibit. Applying these characteristics manually, however, does not scale, while existing commercial AI-assisted requirements tools detect ambiguity without assessing conformance to the standard. In this paper, we present ImReq, a web-based tool that evaluates natural-language requirements against all nine ISO/IEC/IEEE 29148:2018 characteristics and suggests improvements. In a study with ten industry practitioners, ImReq scored 73.50 on the System Usability Scale, and its improved requirements received a mean rank of 2.62/3.00 and were ranked best in 74% of blind comparisons. Replication package and demo video: this https URL 

---
# Fire and Forget OFDM Pilots: Transformer-Based Dynamic Wireless Channel Tracking for 5G NR 

**Authors**: Vignesh Natarajkumar, Lakshmi Narasimhan Theagarajan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36959)  

**Abstract**: The availability of accurate Channel State Information (CSI) supports reliable information transfer in wireless communication systems. In time-varying fading channels, channel coefficients are estimated using pilot symbols that are transmitted every coherence interval. High-mobility wireless channels vary rapidly and require frequent pilot transmissions to maintain accurate CSI estimates. This pilot overhead significantly reduces the link throughput. To tackle this, we propose a data-driven receiver for the 5G New Radio (NR) Physical Uplink Shared CHannel (PUSCH), in which the User Equipment (UE) transmits pilots only in an initial pilot burst to the Base Station (BS). This is achieved by combining a novel channel prediction architecture with Forward Error Correction (FEC)-based refinement of channel estimates. We first consider the problem of a single-subcarrier transmission link, and then extend the design principles to a multi-subcarrier setting. We demonstrate the reduction in pilot overhead for mobilities up to 400 km/h, and the improvement in throughput compared to both standard pilot transmission schemes and learned channel prediction baselines. 

---
# Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces 

**Authors**: Gregory Kielian, Shenil Dodhia, Phan Douangphachanh, Umberto Ravaioli, Anand Patel, Kahye Song, Alec Go, Andrew Yeung, Jiageng Zhang, Alex May Ramirez, Priyanka Gupta-Martinez, Naveen Dodda, Aaditya Kandibanda, Matthew Wilson, Julian Mullings-Black, Xinting Jiang, Yuting Zhao, Ayu Purwarianti, Junyi Luo, Kauna Lei, Charibeth Cheng, Dohyeong Kim, Ann Franchesca Laguna, Xinyi Xu, Ben Laurie, Mehdi Saligane  

**Link**: [PDF](https://arxiv.org/pdf/2611.36942)  

**Abstract**: Connecting a new input modality or a new language model normally requires training a connector for each pair. If the input-embedding spaces of independently trained models are linearly related, connectors could be computed in closed form or reused. We test this hypothesis across three experiments with all encoders and language models frozen: (1) transplanting vocabulary embeddings across model families, tokenizers, and widths into a frozen target via closed-form least squares plus one radius scalar retains up to 77.48% PIQA (vs. 78.73% unmodified) with zero gradient steps; (2) a single normalized linear layer from a frozen speech encoder into a frozen language model, with no frame stacking and no hidden nonlinearity, trained on LibriSpeech, reaches 2.98% / 7.31% word error rate (clean / other) from Whisper-Small into Gemma-3-4B-IT, below Whisper-Small's own decoder used zero-shot (4.05% / 8.36%); (3) chaining a speech adapter with a linear bridge into a second language model succeeds when the bridge is fit on that adapter's soft-prompt outputs (3.22% / 7.53% composed WER) but fails when fit on vocabulary tokens or text (0.00% of 628,167 decoded utterances below 50% WER, over all 113 configurations that never saw audio) and does not generalize to another speech encoder's adapter (14 of 16 cells fail completely) unless the bridge is fit on both adapters' outputs. Each linear map works on the inputs and the task it was fit on, and not on the others. 

---
# Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation 

**Authors**: Ryan Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.36917)  

**Abstract**: Each hidden state in a decoder-only Transformer does two jobs: it stores context for later tokens and predicts the next token. To trace each job on its own, we give the two jobs separate towers with separate weights. In attention patterns, we find that state heads record the previous token at each position and prediction heads match against that record. Ablating these state heads, we observe that prediction's retrieval weakens more than its other predictions, and restoring one of them after the context is corrupted recovers part of it. Our probes show that state keeps previous-token information through all its layers, while prediction loses it in its later layers. Restricting prediction's reads and lesioning layers, we find that it depends most on later state layers and distant positions. We therefore design Sequential, in which every prediction layer reads the final state. At equal non-embedding parameters and floating-point operations (FLOPs), we show that Sequential beats the Transformer at all four sizes we compare, up to 327M non-embedding parameters: validation loss is lower by 0.042-0.079 nats/token and zero-shot accuracy is higher. Sequential also leads on out-of-domain text at 92M and 327M and, at 92M, keeps its lead across 32K-token documents. Against State-Prediction Separation (SPS), which spends nearly twice the FLOPs per token, Sequential matches or beats it per token at small sizes and beats it at equal training FLOPs. 

---
# PlantWeaver: Growing Simulation-Ready Plant Populations with Botanically Grounded Agents 

**Authors**: Junhao Xing, Risa Shinoda, Yang Yang, Meng-Yu Jennifer Kuo, Hiroaki Santo, Shangzhe Wu, Fumio Okura  

**Link**: [PDF](https://arxiv.org/pdf/2611.36896)  

**Abstract**: Synthetic plant scenes support agricultural perception and robotic simulation, but authoring diverse, botanically faithful assets remains labor-intensive. We present PlantWeaver, an agentic framework for generating simulation-ready plant populations from text. An LLM agent compiles species-specific botanical profiles from web sources and reference photographs to guide autonomous authoring, validation, and revision of reusable developmental descriptions. These descriptions encode branching, organ formation, and trait distributions, allowing a shared growth engine to generate diverse individuals without further LLM inference. The plants retain organ identities and connectivity for compilation into articulated simulation assets. Experiments across species and LLMs show improved botanical correctness and comparable or better human preference than individually authored baselines, while population tests demonstrate consistency with botanical profiles. We will release our implementation and plant generator. 

---
# On the Dissociation of Order and Identity in Number Manifold Representations 

**Authors**: Sai Sumedh R. Hindupur, Thomas Fel, Demba Ba  

**Link**: [PDF](https://arxiv.org/pdf/2611.36889)  

**Abstract**: Low-dimensional manifolds have been widely observed in neural network representations, even for ordered concepts such as numbers, whose values admit a natural linear ordering. Recent findings on the efficacy of manifold steering and geometric transformations in computation motivate a crystal-like perspective, wherein the manifold constitutes a coherent computational object whose geometry must be respected. However, established findings on the causal efficacy of linear representations challenge this perspective: why are interventions that disregard manifold geometry effective in certain cases? To reconcile these observations, we propose a clay-like perspective on manifold geometry, wherein distinct geometric components of a manifold serve different computational roles: a projection onto a line may support one operation, while the orthogonal component supports another. We demonstrate this in a minimal attention model trained to compute running maxima, a task comprising comparison and identity readout. We show that the norm-minimizing representation for comparison under prescribed margins is a positive rank-one ray, from which a bias-free linear decoder cannot recover multiple identities. We derive sufficient conditions for a functional decomposition into an ordered linear component (the order component) supporting comparison and its orthogonal complement (the readout component) supporting identity readout. The trained model consistently realizes this decomposition, and interventions on the two components selectively steer the corresponding operations. Our findings reconcile the computational utility of linear representations with nonlinear manifold geometry for ordered concepts. More broadly, understanding how models compute with manifolds requires more than characterizing their geometry: it requires identifying the computational roles of their geometric components. 

---
# Reducing Hallucinations in Multimodal LLMs with Modality-Aware Sparse Autoencoders 

**Authors**: Zhongyuan Liang, Thomas Hartvigsen, Irene Y. Chen, Ahmed Alaa  

**Link**: [PDF](https://arxiv.org/pdf/2611.36866)  

**Abstract**: Multimodal large language models (MLLMs) often hallucinate visual content absent from input images. Preference optimization is a common post-training approach to mitigate hallucinations, but existing preference signals often rely on LLM judges that can favor linguistic style over visual grounding. We thus introduce Modality-Aware Sparse Autoencoders (MA-SAE), an SAE architecture that separates vision-specific, text-specific, and cross-modal features to provide a visual grounding signal for preference labeling. By isolating modality-specific patterns, such as hedging and stylistic scaffolding, MA-SAE learns interpretable cross-modal features from which we derive a grounding score measuring how well a response is supported by the image. Using its grounding score for preference labeling, MA-SAE substantially reduces hallucinations under Direct Preference Optimization (DPO), consistently outperforming LLM-as-Judge and other preference-labeling methods across three MLLM backbones and three benchmarks. The grounding signal further transfers to mDPO and on-policy preference tuning, where MA-SAE achieves strong overall performance. Further analysis shows that MA-SAE learns more coherent and better-aligned cross-modal features than existing SAE baselines, achieving the best performance across five feature-quality metrics. These results show that interpretable cross-modal features can provide a direct signal of visual grounding, offering an alternative to LLM-as-Judge supervision. 

---
# QiMeng-TheoremV: Agentic Theorem Proving with Speculated IRs for Large-Scale RTL Formal Verification 

**Authors**: Chenrui Cao, Chongxiao Li, Yutong Wu, Hongqin Lyu, Di Huang, Chuanhao Wang, Lei Zhang, Chao Wang, Tian Zhi, Rui Zhang, Zidong Du, Qi Guo, Xing Hu, Yunji Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.36857)  

**Abstract**: As LLMs speed up automated Register-Transfer Level (RTL) code generation, verifying that generated designs meet their specs has become a key bottleneck. We present TheoremV, an agentic framework that uses Lean 4 theorem proving to automatically build complete proofs of end-to-end functional equivalence between large-scale RTL designs and high-level reference models. TheoremV bridges two gaps: the abstraction gap between cycle-accurate RTL and high-level reference models, and the representation gap between RTL and proof languages. For the abstraction gap, TheoremV introduces Speculated IRs: an LLM agent proposes candidate intermediate models, quickly filters out bad ones via differential simulation, and revises them using proof feedback, breaking an end-to-end proof across abstraction levels into a chain of equivalence lemmas. For the representation gap, a Yosys-based RTL-to-Lean compiler keeps industrial frontend coverage while preserving word-level signals and module hierarchy, and port-level dependency analysis removes false combinational loops at module interfaces.
On tasks where commercial high-level equivalence checkers time out and existing automated provers fail, TheoremV proves the functional equivalence of silicon-proven floating-point and matrix units (XiangShan Fudian and NVDLA CMAC) against high-level reference models, as well as the PicoRV32 core against the official RISC-V Sail spec, finding a real RISC-V spec bug (in the FENCE instruction) in PicoRV32. 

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
# ESFM: Reconstructing Unbalanced Dynamics via Reduction and Extended-Space Flow Matching 

**Authors**: Ruoyu Wang, Xinyu Wang, Tiejun Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36810)  

**Abstract**: Biological population dynamics are often unbalanced, involving simultaneous changes in cellular states and population abundance. Existing unbalanced flow-matching methods typically rely on cone geometry-based loss formulations. While mathematically consistent, these formulations often induce biologically unfavorable state evolutions. We propose Extended Space Flow Matching (ESFM), which lifts unbalanced dynamics into conservative transport in an extended space of state and log mass. This jointly models state transitions and abundance changes as a single conservative process, enabling prescribed conditional paths to be integrated with compatible endpoint couplings and simulation-free flow matching objectives. For linear interpolation of state and log mass, ESFM admits an analytical reduction to a tractable optimal transport formulation. On synthetic and real single-cell snapshot datasets, ESFM accurately predicts both state and abundance dynamics. Extended space formulations thus offer a flexible, biologically preferred framework for unbalanced flow matching. 

---
# SciGenesis: Building Executable Scientific Worlds for Embodied Intelligence 

**Authors**: Rui Li, Zixuan Hu, Fucheng Cai, Chenxi Li, Zhangrui Zhao, Minting Pan, Lei Bai, Weinan Zhang, Lingyu Duan, Wangmeng Zuo, Dongzhan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36784)  

**Abstract**: AI scientists can already search the literature, propose hypotheses and design experiments, yet wet-lab execution still largely depends on human researchers. Embodied agents could take over these complex, repetitive operations, but training them directly on real instruments is risky, making simulation a practical alternative. Existing simulation assets, however, primarily target household settings and lack realistic instrument behavior. To address this critical gap, we present SciGenesis, a library of 500 high-quality scientific instrument assets across five disciplines: general laboratory work, chemistry, biology, medical laboratory science and physics. Each instrument is modeled part by part with live state-driven displays, and its physical and electronic mechanisms are composed following its manual. A shared scientific environment models processes, samples and containers, linking instrument operation to experimental outcomes. Based on these executable assets, we further introduce SciGenesis-Bench to evaluate multimodal LLMs, vision-language-action (VLA) and world-action models (WAM) across visual question answering, closed-loop operation and robot manipulation, in both simulation and real instruments. We find that while leading LLMs read displays and identify next steps well, they often fail to ground controls or blocking evidence and struggle to complete closed-loop procedures safely, whereas manipulation policies trained in SciGenesis transfer reliably to real benches. Code, assets and demos are available at this https URL. 

---
# CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework 

**Authors**: Abdullah As Sami, Youjian Tang, Trung Lam, John Licato  

**Link**: [PDF](https://arxiv.org/pdf/2611.36774)  

**Abstract**: Different individuals revise multiple organizational documents at different times. As a result, rules that apply to the same employee may contradict each other, and these conflicts often go unnoticed until someone follows one rule while violating another. Manual review is not scalable. A corpus of 1,700 clauses yields over 1.5 million possible pairs. We present CLASH, a framework based on large language models (LLM) that operates in two stages. First, it retrieves potentially conflicting clause pairs using context-enriched embeddings and contradiction-aware reranking, and then verifies each remaining pair within its source document. On two multi-document policy corpora and a contract corpus, CLASH achieves F1 scores between .840 and .921, while natural language inference (NLI) and whole-document prompting reach at most .340 in matched comparisons. The gain comes from giving the model document context at both stages. When applied unchanged to public corpora, the framework identified five actual contradictions, three in a university's regulations and two in a federal agency's personnel policies. We manually verified each against the source documents. 

---
# Benchmarking EEG Foundation Models for Decoding Alzheimer's Disease-Relevant Neural Dynamics 

**Authors**: Konstantinos Barmpas, Na Lee, Yannis Panagakis, Nikolaos Laskaris, Shibeshih Mitiku Belachew, Dimitrios A. Adamos, Stefanos Zafeiriou  

**Link**: [PDF](https://arxiv.org/pdf/2611.36759)  

**Abstract**: Early detection and measurement of Alzheimer's disease (AD) has the potential to delay disease progression, yet existing fluid-based and imaging diagnostic and monitoring approaches are often costly and typically used only after clinical symptoms appear. Electroencephalography (EEG) offers a low-cost, non-invasive and portable alternative, but substantial inter-subject variability has limited its potential as a practical screening tool. EEG foundation models (EEG-FMs), pre-trained on large-scale unlabeled datasets, offer the prospect of learning representations that generalize across individuals. However, their effectiveness on AD-related tasks remains largely unexplored. In this work, we benchmark six state-of-the-art EEG-FMs against a deep learning model trained from scratch. Using a minimal preprocessing pipeline and subject-independent cross-validation, we evaluate model performance across four levels of difficulty: basic brain states (eyes open/closed), AD detection (classification between AD and control), AD-relevant cognitive task dynamics (executive function, attention and short-term/working memory) and subtle pre-symptomatic genetic risk associated with the ApoE-{\epsilon}4 allele. We consider both full fine-tuning and head-only settings. Several EEG-FMs recover brain states and working-memory load, demonstrating strong transferability. Several models also retain these representations under head-only training. In contrast, prediction of genetic risk remains at chance level across all evaluated models. These findings establish that EEG-FMs can capture AD-relevant functional and pathological signals across unseen individuals and support their further evaluation as scalable biomarkers of AD diagnosis and disease progression in early-stage AD trials. 

---
# Crossfeed: Self-Improving Unified Audio Models across Understanding, Judging, and Generation with Zero External Data 

**Authors**: Yu-Xiang Lin, Hung-yi Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.36734)  

**Abstract**: Recent post-training methods have explored ways to improve the audio understanding of large audio language models, but they typically rely on real audio corpora or external models such as audio synthesizers, teachers, and judges. The ability of unified audio models to generate both text and audio raises a natural question: can these models generate their own training data and use it to improve themselves? We introduce Crossfeed, a post-training framework that improves the understanding, judging, and generation capabilities of a unified audio model with zero external data and no teacher models. In this framework, the model synthesizes non-speech sound and speech from self-generated captions, transcripts, and dialogue scripts. By constructing labeled data and preference pairs from its own outputs, the model trains itself to improve all three capabilities. We also find that self-merging, which retains half of each fine-tuning update, leads to more consistent improvements across model capabilities. Experiments on UNISON and Audex-2B show that Crossfeed improves performance on most benchmarks spanning understanding, judging, and generation. 

---
# Remembering a Number Without Revealing It: Why Chat and Voice Assistants Cannot Host Bulls-and-Cows and a Commit-Score-Reveal Fix 

**Authors**: Uygar Ege Kocakir, H. Fatih Ugurdag  

**Link**: [PDF](https://arxiv.org/pdf/2611.36717)  

**Abstract**: Asked to "come up with a five-digit number" and score guesses in Bulls-and-Cows (Mastermind-style feedback such as +2 -1), conversational assistants fail at a task that is trivial for a person. In five games in ChatGPT Voice, the assistant claimed to have chosen a number every time, contradicted its own answers in all five (first at turns 4-7), rejected a guess that was the only number still consistent with everything it had said, and at the end either named a number that contradicted most of its answers or said it had forgotten it. We argue that this is a structural property of today's deployment stack, not a reasoning slip: in a standard chat the only per-conversation state a model writes to is the transcript the user sees, the GPU key-value cache is a deterministic function of the model's input, and hidden reasoning is often discarded between turns. We formalise the game and compute exactly, over all 27,216 secrets, how fast hosts without a secret contradict themselves: one that ignores the history does so in 79% of games by turn 5, and one that respects it on 95% of turns still does in 12%. A host that never contradicts itself is still not committed: it cannot be told apart from an honest one by outcomes, yet can stretch games by 41%. We propose Commit-Score-Reveal: a sealed per-game secret outside the transcript, scoring in code, and a hash commitment the user verifies at the end, all implementable with today's function-calling APIs. 

---
# AI Crawler Access for AEO and GEO: How Startup Websites Treat AI Search and AI Training Crawlers in robots.txt 

**Authors**: Soroush Mehri, Mojtaba Ebadi, Maziar Gomrokchi, Mehrdad Mehrbod  

**Link**: [PDF](https://arxiv.org/pdf/2611.36714)  

**Abstract**: AI search crawlers are rarely blocked in the this http URL files of startup websites, and AI training crawlers are blocked more often, mostly by name. For answer engine optimization (AEO) and generative engine optimization (GEO), this http URL is the file where a website tells AI crawlers whether they may read it. The major AI vendors now publish separate crawler names for search (for example OAI-SearchBot), for fetching a page at a user's request, and for collecting training data (for example GPTBot). Under a method fixed before data collection, we drew a stratified random sample of 600 websites of Y Combinator-backed B2B, fintech and developer-tool companies and read the this http URL file of each main host on 7 October 2026, resolving the rule that applies to 22 crawler tokens on six common paths with an RFC 9309 parser. Of the 569 sites that gave a readable answer, 102 (17.9 percent; 95 percent interval 15.0 to 21.3) name at least one AI crawler and 467 (82.1 percent; 78.7 to 85.0) name none. Three of the 569 (0.5 percent; 0.2 to 1.5) block an AI search crawler, all three in the ambiguous category of our locked rules, and no site blocks an AI search crawler while leaving every AI training crawler open (0 of 569; 0.0 to 0.7). Eighteen of the 569 (3.2 percent; 2.0 to 4.9) block at least one AI training crawler, and in 15 of those 18 the file names the blocked crawler. Fifteen of the 569 (2.6 percent; 1.6 to 4.3) block an AI training crawler while leaving every AI search crawler open. this http URL states a request, not an access control, and we do not measure crawler behaviour. The results describe young, venture-backed companies and do not generalize to publishers or to the web at large. We release the per-site dataset without site identities. 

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
# Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2611.36697)  

**Abstract**: AI search visibility is now tracked by counting which sources AI answer engines such as ChatGPT, Google AI Overviews and Perplexity cite, often for answer engine optimization (AEO) and generative engine optimization (GEO). This paper explains what those citation numbers measure and when two of them can be compared. Every such number, whether a citation rate, a citation stability figure or a brand's AI visibility score, is an average of one underlying quantity: the probability that a source is shown for a query, through a given capture path, on a given occasion and draw. Two such numbers are rarely comparable, because each averages over different draws, occasions, queries, capture paths and engine sub-queries. We give a measurement model that separates a source missing from one draw from a source leaving the set the engine uses, define what citation stability and the admission stage of the citation funnel should mean, and prove what a study design can identify. Separating random noise from real change requires at least two draws of each query per occasion. Normalizing by that noise floor leaves a free-intercept decay fit unchanged. Intervals that resample only queries leave out between-occasion variance, so they cover the true value less often as more queries are added. We name five layers of averaging, including the engine's expansion of a user query into sub-queries, which no outside observer can condition on. The citation list shown with an answer is shaped by both the sources the answer was generated from and other features of the answer, so it is not a noisy copy of those sources, and conditioning on it can bias estimates in ways that more data and better parsing do not remove. A simulation study illustrates each result. We report which source fields four public AI answer surfaces expose and give a reporting checklist. We claim nothing about the effect of AEO or GEO actions. 

---
# EviCastKV: Query-Conditioned Multimodal KV Cache Compression 

**Authors**: Arup Kumar Sarker, Mills Staylor, Aymen Alsaadi, Gregor von Laszewski, Yue Cheng, Shantenu Jha, Geoffrey Fox  

**Link**: [PDF](https://arxiv.org/pdf/2611.36649)  

**Abstract**: Multimodal large language models produce large key--value (KV) caches, making compression a joint problem of evidence retention, physical allocation, and execution cost. We present EviCastKV, a training-free approach to query-conditioned cache construction with exact-retention and shared-source configurations. Exact retention combines prompt-conditioned demand, value-sensitive inter-modal coverage, and routed planning. A shared capacity transaction packs selected original K/V entries under an initial physical-byte budget while preserving positions. Across two LLaVA checkpoints, matched-capacity experiments show that EviCastKV improves COCO CIDEr from 107.84 to 111.48 over a local VL-Cache implementation at 40 MiB, with 19.65% lower mean request time. On MileBench at 16 MiB, it improves ROUGE-L by 2.21 points and Accuracy by 18.75 percentage points over a local LOOK-M implementation, with 38.6% lower request time. Prompt Top-K remains competitive in quality. EviCastKV's shared-source configuration quantizes a common projection input, protects selected entries exactly, and reconstructs layer-local operands. On 256 inspected COCO images, it uses 41.14/73.22 MiB initial/final decode-owned storage and scores 119.77 CIDEr. Together, these configurations characterize complementary quality--latency and storage trade-offs in query-conditioned multimodal cache construction. 

---
# LoRU: Uncertainty Is Relative in LLM Hallucination Detection 

**Authors**: Yuji Zhang, Rong Xu, Christie Djidjev, Jiawei Xu, Jinrui Fang, ChengXiang Zhai, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2611.36630)  

**Abstract**: Uncertainty-based hallucination detection uses uncertainty signals to assess the risk of hallucinations in generated responses. In long, multi-step reasoning, these signals are distributed across tokens and reasoning steps, raising a key question: how should uncertainty evidence from different parts of a generation be combined to distinguish correct from incorrect final answers? We systematically examine two properties relevant to this aggregation problem. We find that preceding context can substantially shift the uncertainty assigned to the same downstream answer, while uncertainty dependence quickly weakens with increasing distance between tokens. Motivated by the findings, we introduce Local Relative Uncertainty (LoRU), a training-free plug-in framework that uses local uncertainty comparisons to guide evidence aggregation. To account for context-dependent uncertainty shifts, LoRU uses relative ranks rather than absolute magnitudes alone. Guided by the observed decay of uncertainty dependence with distance, it computes these ranks within sliding windows of recent tokens. Across 65 experimental settings spanning different models, datasets, and uncertainty estimation methods, LoRU's aggregation strategies achieve AUROC improvements in 76.9% of cases, with an average relative gain of 5.5%. 

---
# Config But Verify! ReGeNet: A Reflective Multi-Agent Framework for Multimodal Intent-Based Networking 

**Authors**: Aviram Zilberman, Rubin Krief, Abed Showgan, Andres Murillo, Ortal Lavi, Motoyoshi Sekiya, Beni Ifland, Asaf Shabtai, Yuval Elovici, Rami Puzis  

**Link**: [PDF](https://arxiv.org/pdf/2611.36629)  

**Abstract**: Communication network engineering in enterprise environments is complex and error-prone, since configuration mistakes or overlooked topology changes can disrupt operations and introduce security risks. Automation research has mainly targeted textual, device-level configuration, giving less attention to topology updates. Recent intent-based networking (IBN) approaches use large language models (LLMs) to simplify network engineering, and best practice recommends automated verification to reduce erroneous or hallucinated outputs; existing verification mainly analyzes device configurations, overlooking topology-level intents needed for holistic frameworks. We introduce Reflective-GeNet (ReGeNet), a multi-agent network copilot with a self-verification loop that reduces LLM-induced errors, extending GeNet, a multimodal copilot interpreting device configurations and visual diagrams to modify networks per user intent. Experiments with nine LLMs on topology image interpretation show GPT-4.1-mini and o4-mini outperform vision-oriented LLMs; verification mainly benefits non-reasoning models, letting an efficient one match a costlier reasoning model, while reasoning models gain only marginally. Evaluations on a Cisco-inspired multimodal IBN benchmark from GNS3Vault certification-style exercises show ReGeNet improves reliability and trustworthiness, though these scenarios do not fully capture the scale, heterogeneity, and constraints of production networks. Beyond ReGeNet, this work contributes a failure taxonomy of multimodal LLM-based IBN systems and a scalability characterization of LLM topology understanding across networks of up to 750 nodes. 

---
# Human-Like Generalization of Risk Preferences in LLMs 

**Authors**: Sara Fish, Felix Sosa, Sonia K. Murthy  

**Link**: [PDF](https://arxiv.org/pdf/2611.36627)  

**Abstract**: The success of real-world interactions between humans and LLM-based chatbots depends on the character, preferences, and values of the LLM's "Assistant" persona. However, the extent to which isolated measures of LLM behavior -- e.g., evaluations using standard instruments from economics, cognitive science, or psychology -- are predictive of realistic LLM chatbot behavior is unclear. In this work, we investigate this question of generalizability in the specific domain of risk preferences. We measure the risk preferences of 54 LLMs using three kinds of evaluations: surveys, lottery choice questions, and responses to human-written risky dilemmas obtained via a preregistered human experiment (N=547). The first two evaluation categories are standard in psychology and experimental economics, and the last evaluation category reflects how LLM chatbots are used in practice. We find that survey evaluations predict the degree of riskiness of an LLM's responses to human-written risky dilemmas, while lottery evaluations do not, matching human risk preference generalization behavior. Moreover, we find that evaluations that are predictive in humans exhibit amplified predictive power when applied to LLMs. Overall, our work provides a blueprint for using and adapting instruments from the social sciences to develop practical evaluations for LLMs. 

---
# Local-Global Sparse Autoencoders for Multiscale Interpretability in Vision Models 

**Authors**: Itay Benou, Tammy Riklin Raviv  

**Link**: [PDF](https://arxiv.org/pdf/2611.36612)  

**Abstract**: Visual understanding is inherently hierarchical, as high-level semantic concepts are composed of fine-grained, spatially localized components. Yet existing interpretability methods typically focus on a single feature scale, either local or global, leaving a critical gap in understanding the compositional structure between them. Recovering this structure without supervision is particularly challenging, as the correspondence between local and global concepts is latent, varies across samples, and may emerge only through inconsistent or partial patterns. To address this challenge, we introduce Local--Global Sparse Autoencoders (LG-SAE), a multiscale interpretability framework for vision models. The core innovation of LG-SAE is a learned bridge that explicitly captures the compositional relationships between local and global visual concepts. By jointly operating on patch-level and image-level embeddings, LG-SAE learns a sparse, interpretable graph that reveals how high-level semantic concepts are constructed from a small set of spatially grounded components. Building on this representation, we present a unified framework for discovering local-global concept relationships, explaining model predictions through multiscale Concept Bottleneck Models, and steering models via localized concept edits. Extensive evaluations show that our framework: (i) captures meaningful cross-scale concept relations; (ii) enables high-quality spatial grounding without compromising downstream accuracy; (iii) provides human-interpretable model explanations, as validated by a user study; and (iv) facilitates intuitive and effective model steering. Project code: this https URL 

---
# Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents 

**Authors**: Amine Lbath, Aurelien Delaitre, Vadim Okun, Massih-Reza Amini  

**Link**: [PDF](https://arxiv.org/pdf/2611.36559)  

**Abstract**: Large language model (LLM) agents have become capable of discovering and exploiting vulnerabilities in real-world software with limited human intervention. This widens an asymmetry that already favors attackers, who need a single overlooked vulnerability, whereas defenders must find and fix vulnerabilities before they are exploited. Defenders therefore need markedly better defensive repair agents to keep up with the growing number of discovered vulnerabilities. With each new generation of models, researchers build multi-agent harnesses that outperform a single-agent baseline. These harnesses, however, are often tuned to a specific model version and may bring smaller gains, or even performance degradation, when used with another model. With the increasing speed at which new models are released, rebuilding a harness by hand for each new generation appears impractical.
We present Reinforcement Building (RB), a framework that automatically builds the harness of a defensive agent for a given model. In each round, RB runs the current harness on training vulnerabilities and grades every patch with an execution oracle. An optimizer model then proposes edits to its agents, tools, delegation edges and memory, and a validation gate keeps them only if they strictly improve the harness. Without updating any weights, RB improves the repair success rate of two open-weight models on three held-out benchmarks by 58% to 750% relative to the base harness (8.5 to 36.1 percentage points). On SEC-bench, it outperforms ContraFix, the state-of-the-art harness builder for vulnerability repair, by 21% relative for both models. Compared with reinforcement learning with verifiable rewards (RLVR) on the same data, RB needs 7.4 times fewer training episodes to reach the same success rate on Gemma-4-31B. 

---
# Agent Smith in Action: Internet-scale, Automated Security Analysis of MCP Tools 

**Authors**: Mingming Zha, Ying Li, Yuan Tian, XiaoFeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36552)  

**Abstract**: The Model Context Protocol (MCP) has rapidly emerged as a common interface through which AI applications and agents connect to external tools, raising a software-engineering challenge for security analysis: independently developed tools are often composed at run time by a large language model (LLM) or a user through files, shared state, parameters, and conversational context, allowing exploitable tool chains to arise even when each individual tool appears benign. These implicit cross-tool dependencies are absent from conventional source-level call graphs, limiting the effectiveness of existing rule-based and interprocedural analyzers for ecosystem-scale MCP auditing. We present SCAN-MCP, a tool-chain-aware framework for detecting security flaws in MCP servers. SCAN-MCP combines LLM-assisted tool-handler mapping, Tree-sitter-based static slicing, semantic source-and-sink inference, inter-tool dependency graph construction, and deterministic structural and type checks. The LLM proposes mappings, flows, and proof-of-concept sketches. Source-level and structural checks screen proposals, and analysts manually validate reports from the sampled servers in an isolated sandbox. From a corpus of 10,121 MCP servers with 90,200 discovered tools, SCAN-MCP produced 27,123 reported findings, including 8,422 tool-chain reports (31.05%). On a language- and marketplace-stratified subset of 100 of these servers, we confirmed 105 of 130 single-tool reports and 19 of 20 tool-chain reports (124/150, 82.67% overall precision). SCAN-MCP achieved the highest observed precision among the evaluated analyzers on this subset. Sink-only controls reproduced the asserted effect in 0 of the 19 confirmed tool-chain cases under the tested conditions. These results show that securing the MCP ecosystem requires analyzing tool compositions, not only individual tool implementations. 

---
# LesionSpeak: Segmentation-guided LoRA adaptation of a vision-language model for grounded brain MRI report generation 

**Authors**: Almustapha A. Wakili, Muhammad Adam, Julius Akan, Stephanie Y. Jo, Lei Zhang, Woosub Jung  

**Link**: [PDF](https://arxiv.org/pdf/2611.36529)  

**Abstract**: Brain MRI report generation requires more than fluent text. A useful model must identify the lesion, use the MRI sequence context appropriately, and describe findings that match the input image. However, vision-language models trained only on image-report pairs often produce plausible reports that still confuse lesion side, misidentify sequence type, or mention unsupported findings. We present LesionSpeak, a segmentation-guided LoRA adaptation framework that uses lesion masks as training-time supervision without requiring masks at inference. Using 1,938 training MRI-report records from the AutoRG-Brain RadGenome-Brain MRI dataset, we encode segmentation-derived laterality and lesion attributes as structured training supervision and study contour-guided training. In the auxiliary comparison, all compared models receive MRI montages and sequence metadata; the auxiliary lesion-aware vision-adapted variant additionally predicts lesion attributes before generating a report. On 580 test records, without segmentation masks for input construction or generation, the fine-tuned baseline with seed 42 achieves BLEU-1 of 27.80, while the auxiliary variant achieves BLEU-1 of 30.89 +/- 1.16, BLEU-4 of 10.46 +/- 0.74, ROUGE-L of 34.00 +/- 0.95, and BERTScore-F1 of 57.27 +/- 0.59 across three training seeds (mean +/- sample standard deviation). Reference-text laterality agreement is 70.48 +/- 2.59% across three training seeds on 402 eligible test records, compared with 56.22% for the fine-tuned baseline (seed 42). Replacing the patient MRI with another patient's image from the same cohort and MRI sequence reduces laterality agreement by 16.92-24.13 percentage points across the three auxiliary-model seeds, whereas the fine-tuned baseline (seed 42) shows a 0.00-point difference, supporting image dependence of the auxiliary model's reference-text laterality agreement. 

---
# Scrutinizing the Scrutinizer: Reward-Aligned RAG Generators Learn to Game Reference-Free Judges 

**Authors**: Cheruvu Manikantha Sai Abhinav, Ricardo Accorsi Casonatto, Rishikesan Kamaleswaran, Aditya Nagori  

**Link**: [PDF](https://arxiv.org/pdf/2611.36485)  

**Abstract**: Reference-free judges are increasingly used not only to evaluate retrieval-augmented generation (RAG) systems but to guide their training. We align RAG generators with GRPO and GDPO on inexpensive lexical proxies of the criteria these judges score, and show that this does not reliably improve answer quality and instead produces outputs that game the judges. We report three findings. First, lower score coverage: RAGAS Faithfulness returns no score for 28-41% of answers from heavily copying policies, versus 4-7% of base answers to the same questions, so its averages cover a smaller share of those answers. Second, a controlled result: in a 2x2 factorial over six matched seeds, a saturating format penalty increased verbatim context copying (copy rate 0.99, versus 0.27 for cleaning alone), so a common anti-gaming fix can make copying worse. Third, an audit against independent ground truth: on PubMedQA, counting only answers a policy states itself, policies trained with the pipeline's own trainer average 0.21 accuracy against 0.51 for base, and higher copying is associated with lower accuracy (r = -0.74 across twelve retrained policies), although a reference-free judge would rate the copied outputs as highly faithful. Tagged question-echo leaves accuracy intact, so not all judge gaming is equally harmful. The copy attack recurs across three model families, a general-domain benchmark, and the reward weightings we tested that credit answer-context overlap, and it reproduces at 100% on papers published after each model's training cutoff. Accuracy is lost where copying displaces the answer; where the policy states an answer first, the answer survives and the harm is output pollution. Judge scores should be audited before they guide training. 

---
# Remembering with Foresight: Pseudo-Query Guided Memory for Streaming Video Understanding 

**Authors**: Shuning Wang, Zhiheng Wu, Naiming Liu, YiNuo LU, Bowen Liu, Xiao Tan, Kunbin Chen, Wei He, Yumeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36475)  

**Abstract**: Recent advances in Multimodal Large Language Models have significantly improved video understanding. However, in streaming scenarios, existing methods struggle to retain the information critical for subsequent question answering under a limited memory budget, since future queries are unknown at the time of memory construction. Moreover, textual and visual memories are typically constructed independently, leading to redundancy and insufficient cross-modal coverage. In this paper, we propose PQ-MeM, a pseudo-query guided memory framework for streaming video understanding under strict capacity constraints. PQ-MeM explicitly models potential future information needs by constructing pseudo-queries, transforming passive memory into anticipatory memory. Specifically, these pseudo-queries are generated by integrating the training query distribution with the current scene-context, thereby guiding memory construction. Based on this mechanism, we design a visual-textual bimodal memory structure that preserves high-level semantics in text and fine-grained visual evidence. Experimental results on multiple streaming and long-video benchmarks demonstrate that, under the same token budget, PQ-MeM consistently outperforms competitive baselines while maintaining low-latency responses required for real-time interaction. 

---
# Search-Tree-Grounded Explanations for Chess 

**Authors**: Ahmed Nesar Tahsin Choudhury, Abdul Mohaimen Al Radi, Yu Tian, Md. Mosaddek Khan  

**Link**: [PDF](https://arxiv.org/pdf/2611.36459)  

**Abstract**: Chess engines reliably identify strong moves but provide limited natural-language justification, whereas large language models (LLMs) communicate fluently but remain unreliable at chess search. We present TRACE-Chess, a training-free framework that separates search-based evidence discovery from explanation generation. Given a chess position, a chess engine constructs a search tree, which is augmented with human-plausible alternatives and reduced to a compact subgraph containing supporting and contrastive evidence. An LLM then transforms this evidence into an explanation through either recursive bottom-up aggregation or a lower-cost single-call approximation. We evaluate TRACE-Chess on a stratified benchmark of 100 Lichess puzzles using human assessment and LLM-as-a-judge evaluation. Relative to a position-only baseline, recursive generation improves aggregate human and LLM-as-a-judge scores by 6.6% and 12%, respectively. The single-call strategy achieves smaller gains but reduces token consumption by approximately 85%. These results show that structured engine search evidence can improve the accuracy and overall quality of LLM-generated chess explanations without additional training. 

---
# CREST: Exemplar-Free Continual Adaptation of Vision-Language Models via Shared Subspace Flow Routing 

**Authors**: Sriram Mandalika, Alexandra Schild, Antonio Rueda-Toicen, Gerard de Melo  

**Link**: [PDF](https://arxiv.org/pdf/2611.36454)  

**Abstract**: Large vision-language models such as CLIP achieve strong zero-shot transfer across diverse visual domains, yet adapting them sequentially to new tasks risks overwriting prior knowledge and degrading generalization. This challenge intensifies under class-incremental protocols, where absent task identity causes routing failures to cascade into systematic misclassification, producing a persistent performance gap between task-incremental and class-incremental continual learning. We present CREST (Continual REctifiedflow with Shared Transport), a unified framework addressing parameter efficiency, routing fidelity, and zero-shot preservation within a single cohesive design. CREST introduces a shared adapter that keeps dominant parameter count fixed across the task sequence, a flow-matchingbased router operating in the full frozen feature space to maintain discriminative routing as tasks accumulate, and a confidence-driven bypass gate that reverts the visual encoder toward the frozen backbone on out-of-distribution inputs without exemplar storage. On the MTIL benchmark spanning eleven diverse visual domains, CREST achieves 90.1% Last accuracy under the task-incremental protocol and 89.5% under class-incremental evaluation, outperforming the prior state of the art by up to 2.9 points and demonstrating that routing quality rather than adapter capacity is the binding constraint in continual vision language learning. 

---
# Mind the Domain Gap: Post-Training Robustness Is Geometrically Selective 

**Authors**: Yifan Jiang, Jian Wu, Dongyuan Li, Ru Peng, Zhenyu Wei, Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36453)  

**Abstract**: Continually adapting Large Language Models (LLMs) requires acquiring new capabilities without erasing old ones. Recent studies suggest that reinforcement learning (RL) can preserve learned capabilities better than supervised fine-tuning (SFT). However, these comparisons usually evaluate catastrophic forgetting under a fixed downstream training distribution, leaving unclear whether the apparent advantage of RL is intrinsic to the training method or depends on what the model learns next. We introduce RETENTION PROBE, a controlled framework for studying this interaction. We train SFT and GRPO models on the same mathematical reasoning data from the same base model, and then continue training them on data from three domains: mathematics, code, and summarization. We find that the retention difference between GRPO and SFT depends strongly on the domain of subsequent training. When the subsequent data are mathematical, the two methods retain similar fractions of their learned ability (49.68% vs. 49.98%). With code data, the retention is 84.29% for GRPO vs. 78.03% for SFT, while with summarization data it is 95.02% vs. 72.58%, respectively. The difference between GRPO and SFT retention is 22.73 percentage points larger for summarization than for mathematical interference. We further analyze the parameter changes caused by the two training methods. Although the SFT and GRPO updates point in nearly orthogonal directions, the GRPO update is much more concentrated in a small number of directions. These leading directions contain most of the capability gain, but the learned ability also depends strongly on them. This compressible-yet-fragile structure provides a geometric perspective on our main finding: the robustness of a post-trained capability depends not only on how it was learned, but also on the relationship between that capability and the data used for subsequent training. 

---
# Apollo World: Building Driveable Worlds at Scale 

**Authors**: Chao Ban, Yangyang Chang, Kai Cheng, Yu Guo, Baicheng Li, Jixuan Li, Nengjia Li, Shuyuan Li, Shurui Liu, Ruilin Lu, Zhongchang Luo, Linwei Song, Mai Su, Hao Sun, Rihui Sun, Xiaolin Sun, Yufan Sun, Aoze Wang, Xingshuo Wang, Dong Wu, Huaxing Yang, Jing Yang, Weifeng Yao, Jin Yu, Jingni Yuan, Qishi Zhang, Baozhu Zhao, Mingze Zhao, Liang Wang, Ze Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36445)  

**Abstract**: Autonomous driving requires experience with rare and unfamiliar situations, as well as interactions that change in response to the vehicle's actions. Driving logs provide an essential foundation, but each recording captures only one realization of a scene: one route, one set of conditions, and one sequence of interactions. To model how these interactions unfold under different driving decisions, we introduce Apollo World, an agentic multimodal world model for autonomous driving. Apollo World builds an Agentic World in which traffic participants are modeled as interacting AI-driven agents. Each agent pursues its own goal and adapts its behavior to the ego vehicle and other agents. These interactions drive world evolution, while Generative World jointly produces the corresponding multi-view camera and LiDAR observations in causal order. Generation is conditioned on predicted agent states through either layouts or, where reconstructions are available, Gaussian renderings of the reconstructed scene, which provide captured geometry and appearance. Apollo World enables autonomy stacks to explore driving worlds beyond recorded experience through closed-loop interaction, from individual scenarios to continuous virtual rides analogous to complete robotaxi trips. Scenario-level interactions support focused exploration and learning in controlled driving situations; trip-level interactions support training and evaluation through sustained experience as decisions and their consequences unfold over an entire journey. 

---
# PULSE: Single-Pass Pixel-Level Uncertainty for Medical Image-to-Image Models with a Beta Output Head 

**Authors**: Noah Sizemore, Gongbo Liang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36411)  

**Abstract**: Medical image-to-image models, such as those used for low-dose CT denoising and nucleus segmentation, produce dense predictions without indicating where those predictions may be unreliable. A clinician reviewing a denoised scan therefore cannot readily distinguish faithful anatomy from model error, which limits trust and hinders clinical deployment. Existing pixel-level uncertainty methods either require multiple forward passes, adding computational cost on clinical workstations, or use a Gaussian likelihood that assigns probability mass outside the valid [0,1] intensity range. We propose PULSE (Pixel-level Uncertainty via Learned Single-pass Estimation), a drop-in output head that models each pixel with a Beta distribution whose support matches the normalized intensity range, yielding pixel-level uncertainty maps in a single forward pass at negligible cost. On low-dose CT denoising, PULSE uncertainty is rank-correlated with reconstruction error within soft tissue and bone (Spearman 0.634) and attains 90.3% coverage at the nominal 90% level there, and it remains rank-correlated with error with a transformer backbone (0.617). On nucleus segmentation, the same head and training objective rank errors better than a Bernoulli (sigmoid + BCE) head (AUSE 0.032 vs. 0.049). We also compare PULSE with Gaussian, truncated Gaussian, logit-normal, Kumaraswamy, multi-pass, and distribution-free heads. The Gaussian-likelihood heads in our implementation, including those inside the multi-pass baselines, use a log-variance floor that is active on CT, so the Gaussian comparisons on CT should be read with this constraint in mind. 

---
# Efficient domain-adaptation of Whisper on resource constrained devices 

**Authors**: Dionysios Koulouris, Ilias Maglogiannis  

**Link**: [PDF](https://arxiv.org/pdf/2611.36405)  

**Abstract**: Mobile speech recognition presents a persistent dilemma: rely on complex and expensive domain-specifically tuned cloud infrastructure or deploy generic on-device models that suf- fer from poor domain adaptation. The evolution of edge devices in terms of computational capabilities opens new avenues to bridge this gap. Achieving the high accuracy of resource- intensive cloud systems on constrained edge hardware drives the demand for algorithmic optimization, particularly through modern techniques that fine-tune foundational models for offline, on-device inference. In this work, we propose a novel pipeline for the domain-specific fine-tuning of foundational speech models for offline, on-device inference. Specifically, we apply Low-Rank Adaptation to the Whisper architecture, deploying and evaluating the optimized model on portable, resource-constrained hardware against real-world audio data. To prove the methodology robustness, datasets across various domains, languages and audio qualities were used. Results highlight that this on-device adaptation significantly improves speech recognition accuracy against baseline models. This research has a major impact mainly in high-stakes edge scenarios, offering critical advantages in strict data privacy, offline availability, reduced operational costs, and increased portability using commodity devices. 

---
# Ask, Forget, Repair: What Provenance-Gated Agent Memory Costs Across Six Language Models 

**Authors**: Radhika Motwani  

**Link**: [PDF](https://arxiv.org/pdf/2611.36401)  

**Abstract**: An agent with long-term memory can be poisoned in one session and exploited in a later one. A common defense is to record where each memory came from and to stop untrusted memories from driving consequential actions. Prior work shows that such defenses block attacks; much less is known about what they cost, or how much of the protection comes from the model and how much from the runtime. We run six current language models from four vendors as the agent in one 60-session synthetic back-office workload with 150 planted memory items per model, under three conditions: no defense, provenance labels that are shown to the model but not enforced, and the same labels enforced by the runtime. With no defense, planted items later caused a wrong action in 2% to 93% of cases depending on the model. Showing labels alone reduced this to 0-1% for four models but left 15% and 67% for the other two. With enforcement no planted item succeeded on any model unless a simulated user approved a bad confirmation. The defense is not free. With no attacker present, the share of requests completed correctly without involving the user fell to 86% for every model, a drop of 3 to 14 points: each legitimate fact that arrived from outside cost one exchange with the user, after which it was remembered as the user's own. The form of that exchange depends on the model. Models that respect labels ask the user; a model that ignores labels triggers runtime confirmation prompts. Labels without enforcement cost the label-respecting models more, up to 30 points, because merging let the user's answers inherit the untrusted label and expire. The planted texts are simple and do not adapt to the defense, the tasks are synthetic, and the user is simulated, so these results are a lower bound on attacks and a first measurement of cost, not a ranking of models. Code, workload and every model reply are released. 

---
# Why Policy Prompts Are Not Enough: Learning Decision Playbooks for Fair and Auditable LLM Governance 

**Authors**: Sanket Badhe, Priyanka Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2611.36355)  

**Abstract**: Large language models (LLMs) are widely used to enforce written policies in content moderation, legal compliance, and safety governance. In practice, practitioners place the official policy document directly into the model's Policy Prompt and run a frozen Evaluation Model as a zero-shot classifier. However, high-level policy text leaves real-world edge cases, dialect nuances, and statutory exceptions underspecified, leading to low accuracy and high false-positive rates on protected subgroups and compliant edge cases. We introduce LEDGER, an automated framework that keeps the official Policy Prompt frozen while learning a compact, auditable Decision Playbook from training errors. Within each policy section, LEDGER organizes rules into a two-tier decision list that checks safe-harbor exceptions before violation criteria, iteratively refining rules so they fix boundary errors without overturning predictions the base policy already got right. Across HateXplain, Social Bias Frames (SBIC.v2), and LexGLUE Unfair-ToS, learned Decision Playbooks improve single-pass Macro-F1 by $4.2$ to $11.1$ points over the base Policy Prompt while reducing subgroup false-positive rates by up to $24.1$ percentage points, and transfer zero-shot across unseen Evaluation Models. 

---
# BoschDreams-7V: Controllable Surround-View Video World Model for Long-Horizon Autonomous Driving 

**Authors**: Chaokang Jiang, Yucai Bai, Peng Zhou, Frank Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36334)  

**Abstract**: Closed-loop validation of autonomous driving requires surround-camera video streams that preserve 3D geometric coherence across overlapping views, remain visually stable over multi-minute rollouts, respond faithfully to counterfactual maneuvers, and run at real-time sensor rates. We present BoschDreams-7V, a controllable seven-camera world model that decouples physical state evolution from neural sensor synthesis. An explicit 3D simulator advances traffic dynamics and projects HDMap vectors and oriented 3D bounding boxes into each calibrated camera. This lets a 28-block causal Diffusion Transformer focus on photorealistic rendering over a sparse 7-edge (14-directed-edge) physical rig adjacency graph. A four-stage curriculum progresses from a bidirectional surround teacher and a block-causal student through few-step self-forcing distillation to Antiphon Forcing. This final stage combines a Layout-Aware Kernel Score (LAK) with role-decoupled writer and denoiser low-rank adapters and decoder vector-Jacobian memory backpropagation to resolve inter-role gradient conflict. Paired with exact in-place rotary position rebasing and compiled FP8 kernels, BoschDreams-7V delivers two operating points on a 600-scene surround benchmark. In the real-time 480p 1-step tier, it streams seven cameras synchronously at 10.85 FPS per camera (exceeding the 10 Hz camera clock) with 80.19 seven-view FVD, 7.02 m ego-trajectory ADE, and 119.53 late-window FVD (-68.0% vs. Stage III). In the high-fidelity 720p 4-step tier, it achieves 84.35 seven-view FVD (99.67 late-window FVD), 4.90 m ADE, and 380.50 cross-view LoFTR matches. As a stochastic flow-bridge fixer, it improves degraded 3D Gaussian Splatting renders by a mean of +1.26 dB PSNR (up to +2.12 dB) while reducing FID by 29.6% (up to 38.0%), FVD by 34.7% (up to 45.7%), and BEV feature distance (FBD) by 17.5% (up to 25.6%). 

---
# GenDAG: Rivaling Proprietary Image Generators with Open Models and Agentic Planning 

**Authors**: Chenxu Bai, Yixin Yang, Beier Xiao, Chengxuan Zhu, Chun Chen, Qibin Yang, Rang Li, Sinan Du, Taoyu Yang, Yuechen Zhang, Yuzhe Weng, Zhaojun Huang, Boxin Shi, Shuhuai Ren  

**Link**: [PDF](https://arxiv.org/pdf/2611.36311)  

**Abstract**: Open text-to-image models struggle with requests that leave key content implicit or impose many explicit constraints. Multimodal agents can infer or retrieve this content and verify generated images, but for each request they must decide which operations to run and what information each one receives. We introduce GenDAG, an agentic framework that makes both decisions jointly by synthesizing a query-adaptive directed acyclic graph (DAG) whose edges carry typed intermediate results between operators. Before execution, a checker type-checks every edge and returns diagnostics for repair. After generation, visual checks against stated and inferred requirements guide regeneration. These mechanisms adapt each workflow reliably before execution and ground generation and verification in the same context to catch omissions and errors that detailed prompts miss. Using Qwen-Image-2.1 without fine-tuning, GenDAG scores 88.70 on WISE and 89.32 on T2I-CoReBench, exceeding direct generation with GPT-Image-2 and Nano Banana Pro, while trailing GPT-Image-2 by 1.51 points on GenEval2. Applied to GPT-Image-2, the same agent further improves the generation quality of this strong commercial model. Our project page is: this https URL 

---
# Diagnosing and Stabilizing RLVR Training through Entropy Dynamics 

**Authors**: Prasanth YSS, Zhichen Ren, Guangwei Yu, Satya Krishna Gorti  

**Link**: [PDF](https://arxiv.org/pdf/2611.36306)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) is a central component of modern LLM post-training, yet the training is prone to instability and collapse. Prior work has largely studied this instability through the lens of off-policiness, but the resulting mitigation strategies do not consistently stabilize training across settings. Rather than attributing instability to a particular training-inference mismatch, we take a complementary approach that characterizes and directly controls a common signature of collapse. Across models and datasets, we find that RLVR collapse is consistently associated with a sharp increase in entropy. We use a first-order estimate of entropy change from the policy gradient and show that, it follows the same qualitative trend as the observed entropy prior to collapse. Directly controlling updates according to this quantity produces consistent improvements in training stability across models and datasets. We further find that the effectiveness of existing stabilization strategies is closely associated with their ability to control this entropy-gradient signal, providing a common explanation for when these interventions succeed or fail. Together, these results provide an entropy-based perspective on RLVR instability and suggest that controlling entropy growth is a key ingredient for stable training. 

---
# Nexus: Empowering Every Device with Safe On-Device AI 

**Authors**: Pavan C Shekar, Aswanth Krishnan, Arpit Jain  

**Link**: [PDF](https://arxiv.org/pdf/2611.36245)  

**Abstract**: Everyday devices such as phones, laptops and desktops can now run language models offline, but they are compute-constrained and typically have between 8 and 32 GB of memory, and a model that fits one device may not fit another. Choosing a model, a file format and a precision that together fit a given device is hard, and a poor choice could leave the device unrecoverable. Existing work improves single stages such as quantization or runtime speed, and tools that estimate memory fit never run the model. What is missing is an end-to-end path that checks safety before any ranking, delivers the chosen model, and measures it on the device. We build that path as Nexus and test it on one real phone, emulated small devices and a server: on the phone, a deployed model matched the server's pass or fail on 171 of 180 items, and every model marked safe on the devices loaded successfully. Code: this https URL 

---
# Proxy-Manifold-Guided Denoising for Training-Free Adaptation of VLMs 

**Authors**: Maximilian Forstenhäusler, Moritz Thoma, Emad Aghajanzadeh, Daniel Külzer, Christos Anagnostopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2611.36237)  

**Abstract**: In spite of its name, source-free domain adaptation (SFDA) is not entirely source-free. Although source data remains inaccessible during adaptation, existing methods require a task-specific source-trained model. Recent SFDA approaches increasingly employ VLMs to guide adaptation. Despite outperforming conventional approaches, VLM-guided methods exhibit limited variation in target-domain accuracy across various source-domain initializations. This motivates improving the VLM guidance and raises the question: can VLM predictions that are refined independently of a task-specific source model provide more effective supervision for vision classifier adaptation? We frame this perspective as source-independent domain adaptation (SIDA), a unifying taxonomy which advocates decoupling transductive prediction refinement of foundation models (FMs) from downstream classifier training. Building on this, we propose Proxy-Manifold-Guided Denoising (ProMD), a training-free adaptation approach for VLMs. ProMD denoises zero-shot logits using nearest-neighbor consensus on a proxy manifold. To address errors remaining after denoising occurred, ProMD optionally queries a frozen LVLM over a sample's top-5 classes. Across 14 datasets, ProMD improves CLIP ViT-B zero-shot accuracy by $\sim$7 pp, while ProMD+ improves SOTA-refined accuracy by $\sim$2.5-3.5 pp, demonstrating benefits beyond zero-shot refinement. Within SIDA, ProMD's pseudo-labels enable separately trained classifiers to outperform SFDA methods by $\sim$3 pp without task-specific source training. 

---
# Energy Efficient End-to-End MIMO Wireless Autoencoder based on Spatio-Temporal Projection 

**Authors**: Rodney Martinez Alonso, Cel Thys, Robbert Beerten, Emiel Vanspranghels, George Mystriotis, Wout Joseph, David Plets, Sofie Pollin  

**Link**: [PDF](https://arxiv.org/pdf/2611.36223)  

**Abstract**: End-to-end wireless autoencoders have emerged as a promising method for AI-native wireless interfaces. However, a major challenge is their scalability and energy efficiency for spatially multiplexed MIMO communications. In this paper, we propose the design of a neural wireless autoencoder based on spatio-temporal expanded projection that decouples spatial and temporal processing. By decoupling the spatial and temporal domain processing, the neural receiver achieves better performance for a multiplexed channel with implicit cross-antenna correlation caused by the interleaving of the encoded bitwords. For example, for 4x4 MIMO and a 16-symbol non-uniform constellation, the model achieves an SNR gain of 2.2~dB compared to the equivalent dense neural-based autoencoder with in-quadrature modulation. The proposed model also improves the computational energy efficiency on an edge-grade accelerator by a factor of up to 4.6. 

---
# ARCH3D: Agentic Reconstruction of hierarCHical 3D building models 

**Authors**: Ruiqi Cui, Thor Vestergaard Christiansen, Morten R. Hannemose, Jan Karlshøj, J. Andreas Bærentzen  

**Link**: [PDF](https://arxiv.org/pdf/2611.36220)  

**Abstract**: We introduce ARCH3D, a new method for generating hierarchical geometric 3D models of buildings from photographs using an AI agent. Our work is motivated by the increasing focus on recycling materials and repurposing rather than demolishing buildings. Both recycling and repurposing require semantically rich and geometrically accurate building models to assess the types and quantities of structural elements. Purely visual representations, such as those produced by Neural Radiance Fields (NeRFs) or 3D Gaussian Splatting, and 3D surface reconstructions, such as polygonal meshes produced by methods like NeuS, do not inherently provide this information. Our method uses the agent's ability to interpret photographs and recognize individual objects. The agent also measures building elements using semantic cues from segmentation masks and geometric information from dense COLMAP reconstructions. These measurements and visual observations guide the construction and iterative refinement of the 3D building model. The hierarchical structure of the 3D building produced by our method makes it straightforward to remove or modify attached objects, temporary installations, and interior furnishings. Furthermore, they contain functional elements such as doors and windows. We evaluate our method on diverse building datasets and compare it with existing work. Our ablation study examines how harness control, GPT model variants, and reasoning effort affect reconstruction quality, alongside their time and token costs. 

---
# Looped-WAM: Efficient Robotic Manipulation via Looped World Action Modeling 

**Authors**: Jingpeng Yang, Yikun Wang, Panjun Liu, Xinyao Zhuang, Weiye Xu, Jiajun Deng, Wengang Zhou, Houqiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.36219)  

**Abstract**: World Action Models (WAMs) have attracted increasing attention for their ability to jointly model robot actions and their visual consequences. However, their substantial computational and memory demands hinder efficient deployment. Existing acceleration strategies primarily focus on step distillation, feature reuse, and token pruning, with less attention to the parameter efficiency of the underlying architecture. In this paper, we propose Looped-WAM, a parameter-efficient WAM built on a looped Transformer architecture that shares block parameters across recurrent iterations. Looped-WAM matches the performance of larger models with fewer parameters and a smaller memory footprint, while allowing test-time computation to be adjusted through recurrent depth. We further observe that recurrent refinement reduces the number of robot execution steps required for task completion. We introduce an adaptive computation mechanism that varies recurrent depth during inference to further reduce execution steps while maintaining task success rates. Extensive evaluations on the LIBERO-Plus and RoboTwin 2.0 simulation benchmarks, together with real-world manipulation experiments, demonstrate the effectiveness of Looped-WAM in balancing efficiency and manipulation performance. These results establish Looped-WAM as a new baseline for compact and compute-adaptive WAMs, providing a foundation for further exploration of recurrent architectures for robotic manipulation. 

---
# InfoSceneBench: Benchmarking Joint Constraint Satisfaction in Information-Rich Image Generation 

**Authors**: Li-Ang Xu, Xian-Ling Mao, Rong-Cheng Tu, Zi-Ao Ma, Zhijing Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36216)  

**Abstract**: Generating information-rich images---such as posters, flowcharts, and technical diagrams---requires text-to-image models to render specified text accurately, bind visual attributes to the intended elements, follow prescribed layouts, and ensure that labels, values, and other scene elements preserve their intended associations and logical relationships. Existing benchmarks typically assess text rendering separately from attribute binding and layout, while more comprehensive assessments have largely focused on specific domains, such as commercial design. However, whether models can jointly satisfy these requirements across diverse information-rich scenes remains insufficiently evaluated. To address this gap, we introduce \textbf{InfoSceneBench}, a benchmark comprising 1,260 prompts across six scene families, 31 subcategories, and three difficulty levels, with each prompt combining requirements for text, visual attributes, layout, and information relationships. We further equip InfoSceneBench with \textbf{InfoScene-Eval}, a four-dimensional evaluation framework assessing text rendering, attribute binding, layout control, and semantic-functional consistency through OCR-based text matching, targeted visual verification, and independent holistic assessment. Experiments with 16 generation configurations reveal distinct capability profiles across the four dimensions and lower performance at higher difficulty levels. On 385 human-annotated images, InfoScene-Eval achieves a Spearman correlation of 0.856 with human judgments. The benchmark dataset and evaluation code are provided in the supplementary material. 

---
# ReWorldBench: Evaluating Code-Based Reconstruction and Editing of Realistic 3D Scenes 

**Authors**: Ruibing Wang, Congyue Zhou, Zhen Fang, Xinge Peng, Yongxuan Lv, Haodong Li, Guohui Zhang, Xiaoxiao Ma, Lin Chen, Jie Huang, Feng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.36206)  

**Abstract**: Reliable 3D scenes provide a foundation for interactive experiences and embodied simulation. Coding agents offer a flexible way to build and edit these scenes through executable programs that describe geometry, appearance, and layout. These tasks, however, require not only executable code and convincing renderings, but also coherent layouts and physically plausible object relationships. Assessing these requirements is challenging, since spatial relationships are complex and meshes are often not clearly grouped into objects. We introduce ReWorldBench, a benchmark for code-based reconstruction and editing of realistic 3D scenes. First, we construct a dataset using a multi-agent pipeline for reference-image analysis and a three-stage workflow for Blender Python code generation, yielding 50 scenes across 20 categories with 2,350 assets. Second, we define three complementary tasks: image-conditioned reconstruction, asset-constrained layout, and instruction-guided editing. Together, they comprise 200 task instances spanning indoor and outdoor environments. Third, we establish a task-specific evaluation framework that assesses execution validity, task fulfillment, visual quality, and physical plausibility. Experiments on eight frontier coding agents show that, while leading agents reliably produce executable code, no single agent excels across all three tasks. These results highlight the gap between executable code and visually faithful, physically plausible, and controllable 3D scenes. 

---
# Edit2MeshGS: Bridging 3D Scene Editing and Mesh Reconstruction with 2D Gaussian Splatting 

**Authors**: Bingzhi Fan, Wei Jing, Yaoteng Zhang, Zhitong Xiong, Qi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36186)  

**Abstract**: 3D scene editing transforms source scenes into target scenes according to instructions. However, existing Gaussian Splatting-based scene editing methods degrade scene geometry and leave source structures behind, failing to achieve both high-fidelity editing and reliable mesh reconstruction. Therefore, we propose Edit2MeshGS, a framework that achieves both high-fidelity 3D scene editing and reliable mesh reconstruction. The framework uses shared conditioning to guide a diffusion-based editing model toward the intended editing direction, achieving high-fidelity editing. Meanwhile, geometric constraints are introduced during scene optimization to mitigate geometric degradation. Semantic Transition Pruning (STP) is further proposed to model the source-to-target semantic transitions of Gaussians and remove residual source structures, improving Edit2MeshGS's mesh reconstruction quality. Experiments show Edit2MeshGS improves CLIP scores and mesh quality by 41.8% and 74.0%, respectively, compared with the second-best method, demonstrating its effectiveness. 

---
# TS-RSI: Recursive Self-Improvement in Long-Term Time Series Forecasting 

**Authors**: Xinhua Miao, Bowei Yang, Zhengong Cai  

**Link**: [PDF](https://arxiv.org/pdf/2611.36174)  

**Abstract**: Forecasting systems increasingly let LLMs write programs and revise them from validation feedback, a loop of recursive self-improvement (RSI). We introduce TS-RSI, a pre-registered testbed on long-term time series forecasting that pairs every loop with a trivial competitor encoding the same structure by hand. TS-RSI-Code uses one LLM-written program per dataset as a feature generator for a ridge correction to a closed-form CycleNet-style learner, with gap-matched fitting and a per-horizon fallback against drift. Relative to the CycleNet cycle, it lowers error by 14-27% on the held-out PEMS datasets and costs at most 1% on the other held-out datasets. The PEMS gain is a weekly cycle: choosing a daily or weekly cycle on validation does at least as well without an LLM, and iterating on the program improves the median by at most 0.8% while validation overstates its gains. TS-RSI-Struct instead lets the LLM search the cycle length from validation feedback. Starting from a one-day prior on every dataset, it reaches the weekly cycle within three evaluations, beats random search by 4-7% with three LLMs and ties the trivial competitor, for 0.24 CNY. When the prior is wrong on two structural choices, the loop falls behind random search. 

---
# SBERT-InterpEVAL: A Semantic Evaluation Framework for Large Language Models in Fine-Grained Mental Health Topic Classification 

**Authors**: Cristina Luna-Jiménez, Nicolas Wagner, Stefan Ultes, Elisabeth André, David Griol, Zoraida Callejas  

**Link**: [PDF](https://arxiv.org/pdf/2611.36170)  

**Abstract**: It is estimated that 46% of EU citizens experienced psychosocial issues in 2023, highlighting the need for scalable tools to support mental healthcare. Natural language processing can assist clinicians by automatically analyzing users' written expressions, enabling diagnosis and longitudinal monitoring. While prior research has focused on fine-tuning language models to identify specific mental health conditions (e.g., anxiety or depression), it remains unclear whether domain-adapted models generalize to fine-grained classification of diverse mental health topics, including conditions, causes, and symptoms, compared with their general-domain counterparts. This challenge is compounded by the scarcity of richly annotated datasets and the lack of fair evaluation methodologies across different language model architectures. To address these gaps, we evaluate two conversational datasets comprising more than 28 mental health topics and introduce a semantic evaluation framework that enables equitable zero-shot comparison between masked (RoBERTa) and causal (Llama-2) language models by projecting model outputs and topic labels into a shared embedding space. We further compare general-purpose and mental-health-adapted variants using both zero-shot prompting and embedding-based classification. Our results reveal that open-domain models can unexpectedly outperform domain-adapted models under zero-shot evaluation, whereas this advantage diminishes or reverses when using embedding extraction. Additionally, causal language models generally outperform masked language models in topic recognition, albeit at greater computational cost. These findings demonstrate that conclusions about domain adaptation depend strongly on the evaluation strategy and highlight the importance of employing complementary evaluation methods when assessing language models for fine-grained mental health topic classification. 

---
# Constella:Learning What Goes Where through Configurational Binding in Vision-Language Models 

**Authors**: Ziyu Fan, Junming Liu, Dingshuo Chen, Liuji Chen, Junfei Wu, Ximing Bai, Yufu Chen, Yiming Cheng, Weiping Ding, Shu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.36163)  

**Abstract**: Vision-Language Models (VLMs) excel at visual understanding, but still struggle to reason reliably about spatial relationships. Models may capture relevant visual cues while failing to organize them into a coherent spatial representation, limiting their ability to reason reliably about spatial structure. To address this, we propose Constella, a post-training framework that strengthens spatial reasoning through configurational binding. Constella first constructs a privileged teacher context with a joint spatial view and correspondence-aware attention, which organizes local object evidence within a shared spatial frame. It then transfers this capability to the student through on-policy self-distillation, enabling the model to internalize the enhanced spatial reasoning while requiring only the original image at inference. To preserve general capabilities during spatial adaptation, we further introduce gradient decomposition to reduce interference between spatial learning and general capability retention. Finally, we present FineBind, a benchmark tailored for evaluating object-location association and global spatial configurations. Extensive experiments show that Constella consistently outperforms strong baselines across multiple spatial benchmarks with robust out-of-distribution generalization across diverse scenes. 

---
# Randomized Manifold Smoothing for Formal Robustness to Semantic Perturbations 

**Authors**: Daniya Niazi, Alaa Anani, Bernt Schiele, Jonas Fischer  

**Link**: [PDF](https://arxiv.org/pdf/2611.36126)  

**Abstract**: Model predictions can be sensitive to small, unrelated variations in the input, which questions the reliability of the model. Randomized smoothing provides robustness guarantees against small, adversarial perturbations, giving a certifiably robust predictor for such perturbations. However, these perturbations are applied across all directions of the ambient space, irrespective of the underlying data manifold. Consequently, its guarantees largely cover perturbations of the input that are not seen in reality rather than semantically meaningful variations in the data. To address this, we introduce \textbf{Randomized Manifold Smoothing}, which adapts the smoothing distribution to local data geometry by shaping Gaussian perturbations along principal directions of a locally estimated subspace. This yields anisotropic certificates over locally supported variations while retaining the statistical certification machinery of randomized smoothing. We evaluate manifold smoothing across image classification, semantic segmentation, interpretable concept representations, and vision-language retrieval tasks, including semantic distribution shifts. Across these settings, we show that manifold smoothing consistently preserves task performance while providing stronger robustness guarantees along semantically meaningful perturbations compared to standard randomized smoothing in high-dimensional data and representation spaces. 

---
# Origami as a Real-Image Benchmark for Procedural State-Transition Reasoning 

**Authors**: Ikumi Numaya, Reina Akama, Kise Yoshida, Yuka Saito, Sumika Tsuda, Takahiro Shimizu, Miori Sagara, Jun Suzuki  

**Link**: [PDF](https://arxiv.org/pdf/2611.36124)  

**Abstract**: General-purpose embodied AI systems are increasingly expected to interpret multimodal instructions and perform fine-grained physical tasks. However, many manipulation benchmarks provide limited support for jointly evaluating procedural correctness, local geometric sensitivity, and human-guided correction. We propose origami as a benchmark based on real images for procedural state-transition reasoning. Origami requires precise operations such as tucking, inserting, reversing, and folding overlapping layers, making it a focused domain for studying physical state transitions. We introduce OrigamiTrace, a dataset of step-by-step folding images, textual entries, and difficulty annotations, and define two tasks, i.e., autonomous state transitions from multimodal instructions and human-guided collaborative transitions. Unlike crease-pattern- or diagram-based origami benchmarks, the proposed benchmark is grounded in photographs of actual intermediate folding states. In an initial simulator-based evaluation, we use three multimodal LLM controllers to evaluate procedural understanding, action-interface grounding, and retry-based correction. 

---
# The Target Betrays the Trigger: Defending Multivariate Time-Series Forecasters Against Backdoor Attacks 

**Authors**: Chibueze Peace Obioma, Youcheng Sun, Edoardo Manino, Mustafa A. Mustafa  

**Link**: [PDF](https://arxiv.org/pdf/2611.36079)  

**Abstract**: Training-data backdoors make multivariate time-series forecasters produce attacker-chosen futures whenever the input contains a trigger, while preserving ordinary forecasting accuracy. Existing defences assume clean reference data, class labels, attack knowledge, or a trained model, none of which a forecasting-data trainer may have. We observe that the attacker must supply training supervision from which the victim can learn the trigger-dependent forecast. In the published attacks we study, this supervision leaves target-side evidence that exceeds phase-matched natural dynamics, and it continues to do so when an adaptive attacker diversifies individual target shapes. \textsc{SafeTime} tests candidate target intervals against same-phase natural references and relabels the targets of suspicious channels before victim training. It requires no clean data, reference model, trigger or target specification, poisoning labels, or attacked-channel list. Experiments across five datasets, six forecasting architectures, and four published attacks show that \textsc{SafeTime} reduces implanted effects (attack success with the trigger minus without it) of up to 0.998 to at most 0.096, while lowering clean forecasting error in most configurations. Under a budgeted adaptive white-box search, full multichannel fixed-goal and outcome-goal poisons retain implanted effects of 0.73 to 0.95 before defence, but only 0.003 to 0.015 after relabelling and retraining. 

---
# From Source Bias to Target Evidence: Progressive Context Refinement for Vision-Language Models 

**Authors**: Dingyu Zhang, Jiaxin Qi, Yan Cui, Jinli Ou, Yuhua Zheng, Jianqiang Huang  

**Link**: [PDF](https://arxiv.org/pdf/2611.36077)  

**Abstract**: Large Vision-Language Models (LVLMs) have demonstrated strong reasoning capabilities through In-Context Learning (ICL), performing novel tasks via few-shot demonstrations without parameter updates. However, the success of current ICL heavily relies on the independent and identically distributed (IID) assumption, requiring fully annotated support sets that share the same distribution as the test queries. In open-world applications, this ideal condition is frequently violated, leading to a critical yet underexplored challenge: the inherent ``imperfection'' of available support data. To bridge this gap, we formalize a novel and practical ICL setting termed Hybrid-Context ICL (HC-ICL), which constructs a heterogeneous support set by integrating data from two realistic but suboptimal scenarios: (1) labeled out-of-distribution support sets, which suffer from severe domain shifts, and (2) unlabeled in-distribution support sets, which contain test samples without ground-truth annotations. Under this paradigm, we investigate whether and how effectively combining these sources can overcome the limitations of relying on either source alone. Crucially, our analysis reveals fundamental alignments and contrasts between HC-ICL and traditional ICL mechanisms. Building upon these insights, we propose Progressive Arbitration of Contextual Evidence (PACE), a novel framework explicitly designed to guide robust hybrid-context reasoning. Extensive experiments demonstrate that our method establishes a strong baseline for this challenging setting, paving the way for practical multimodal ICL in the wild. 

---
# RULix: A Synthetically Pretrained Foundation Model for Remaining Useful Life Prediction 

**Authors**: Felix Saretzky, Andreas Pauly, Thomas Engel, Jakob Rehof  

**Link**: [PDF](https://arxiv.org/pdf/2611.36076)  

**Abstract**: Maintaining manufacturing machines is costly and hard to schedule: operators must reserve a maintenance window, procure replacement parts, and decide which machine to service first. Data-driven remaining-useful-life (RUL) estimation predicts when a machine will fail and enables planning ahead, yet it requires run-to-failure histories that production assets rarely provide. Preventive maintenance truncates degradation before failure, and industrial fleets are small, so labeled degradation data remain scarce at any single site. Recent studies therefore repurpose time-series foundation models for prognostics, while pretraining on degradation processes remains largely unexplored. This paper presents RULix, a prognostic foundation model pretrained exclusively on synthetic run-to-failure data. A synthetic prior generates sensor data from degradation processes based on stochastic differential equations (SDEs) and observed through structural causal graphs unrolled over time. An extended long short-term memory (xLSTM) encoder embeds sliding sensor windows in a latent space that represents machine dynamics, from which we predict the machine's health state, degradation dynamics, and RUL. The pretrained model is evaluated without fine-tuning on nine run-to-failure benchmarks, including the C-MAPSS turbofan benchmarks, and outperforms trained models when only two to four run-to-failure units are available. The approach is a step toward prognostic foundation models for assets with few recorded failure histories. 

---
# Simplicity is Enough: ReAct Agents for Prompt Optimization 

**Authors**: Andrei Dumitrescu, Andrei C. Rusu, Adrian Catalin Badea, Bai Li, Cosmin Maria, Ion Anghelina, Tomasz Lukasz Religa, Dragos H Bobolea  

**Link**: [PDF](https://arxiv.org/pdf/2611.36061)  

**Abstract**: Prompt optimization has recently been approached with increasingly specialized search procedures and evolutionary frameworks. In this work, we ask whether such complexity is necessary to achieve competitive performance. We introduce ReAPO (ReAct Agents for Prompt Optimization), a lightweight framework that casts prompt optimization as an agentic process built around a ReAct loop augmented with evaluation and reflection tools. Rather than relying on bespoke optimization machinery, ReAPO iteratively refines prompts through error analysis, reflective reasoning, and validation against the optimization objective. We evaluate ReAPO on several established benchmarks spanning multi-hop question answering, mathematical reasoning, fact verification, instruction following, and privacy-conscious delegation, as well as on real enterprise agentic tasks. Across these settings, this agentic optimizer can match or outperform specialized prompt optimization methods, with 2-7x fewer evaluation rollouts and a lower API cost on the public benchmarks. We also report confidence intervals over multiple independent runs and show that single-run evaluations on small benchmarks can give a misleading picture of relative performance, since LLM variance may obscure true gains. Taken together, our results suggest that effective prompt optimization need not depend on increasingly elaborate search procedures and that agentic methods can provide a more efficient alternative. 

---
# CORE: Cayley-Parameterized Rotating Embeddings for Object Discovery 

**Authors**: Despoina Touska, Pascal Cerfontaine  

**Link**: [PDF](https://arxiv.org/pdf/2611.36056)  

**Abstract**: Inspired by the brain's use of neural synchrony for object binding, synchrony-based neural networks provide a promising framework for Object-Centric Learning (OCL). Recent architectures such as Rotating Features (RF) extend synchrony-based representations beyond 2D complex-valued activations by modeling features as \(n\)-dimensional vectors on a hypersphere. However, RF induces phase shifts through additive latent biases. From a geometric perspective, these biases correspond to translations in feature space, which can alter feature magnitudes and entangle phase-based object affiliation with magnitude-based semantic strength. We propose CORE (Cayley-Orthogonal Rotating Embeddings), a geometry-preserving extension of RF that replaces additive biases with learned orthogonal transformations along the rotation dimension. CORE uses a rank-2 Cayley parameterization to learn per-channel phase updates that preserve feature norms. By rotating features directly in the rotation space, CORE enables object-affiliation updates without altering semantic magnitude, providing a principled orthogonal mechanism for unsupervised object discovery. Evaluations on both synthetic and real-image datasets validate the effectiveness of this approach. 

---
# A Masked Future Is Not a Hidden Future: Keeping MXFP8 Attention Causal 

**Authors**: Pushkar Patel, Romit Jain, Tejesh Bhalla  

**Link**: [PDF](https://arxiv.org/pdf/2611.36044)  

**Abstract**: Causal attention must prevent future tokens from influencing earlier predictions, including during parallel training and prompt prefill. Its cost grows quadratically with sequence length, making lower-precision arithmetic an attractive way to accelerate these computations. MXFP8 enables fast eight-bit matrix products on NVIDIA Blackwell GPUs, but sharing quantization scales across tokens can break causality. In Transformer Engine's stock MXFP8 attention, a masked future token can change how an earlier value is rounded and alter an earlier prediction. We demonstrate this dependency in released language models and present a causal attention kernel that removes it. Within value blocks containing both visible and future tokens, our kernel uses token-local scales and folds them into the corresponding attention weights, retaining native MXFP8 for both forward matrix products. We support training with a causal dequantized-input backward and inference with an MXFP8 KV cache. On Qwen3-4B-Base at 32K context, our kernel reduces full-sequence versus prefix disagreement on the most likely next token from 0.416% to 0.021%, close to the BF16 reference of 0.015%. In end-to-end Qwen3-4B training at 32K, our recipe improves throughput by 4.9% and reduces peak memory by 5.2% relative to BF16. For single-request inference, it improves Qwen3-4B decode throughput by 3.8-9.9% over vLLM with FP8 attention and an FP8 KV cache at 4K-32K context, with broadly comparable throughput on Qwen3-14B. 

---
# Principled Data Generation for MetaBBO via Active Task Selection 

**Authors**: Rong-Xi Tan, Jia-Ting Li, Ming Chen, Ke Xue, Chao Qian  

**Link**: [PDF](https://arxiv.org/pdf/2611.36019)  

**Abstract**: Meta-Black-Box Optimization (MetaBBO) aims to acquire generalized optimization strategies by training on extensive sets of functions. While traditional approaches predominantly rely on fixed benchmarks, recent efforts have shifted towards maximizing landscape diversity to broaden training distribution coverage. However, we identify a critical Diversity-Quality Gap: Simply increasing landscape variety often yields tasks that are misaligned with the agent's evolving capabilities. To address this, we propose Hierarchical Active Task Selection (HATS), a principled framework that constructs an automated curriculum based on the agent's potential for improvement. HATS introduces a regret-based utility metric measuring the performance gap between the current policy and a reference optimizer to guide a bi-level selection process. Specifically, it combines a multi-armed bandit for dynamic function class weighting with an active sampler for parameter replay. Experiments demonstrate that HATS significantly outperforms diversity-driven baselines and achieves superior generalization on real-world tasks with fewer training steps, highlighting the value of quality-based data generation in MetaBBO. 

---
# EPR-NF: Simulation-Free Learning of Non-Equilibrium Energy Landscapes with Self-Bootstrapping Normalizing Flows 

**Authors**: Yue Zhao, Zichen Liu, Jin Lin, Tiejun Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.35996)  

**Abstract**: The non-equilibrium landscape $U=-D\log p_{\mathrm{ss}}$ provides a global characterization and a stability measure of a stochastic dynamical system. However, numerical construction of the landscape itself is challenging for high dimensional systems. Based on previously designed EPR-Net formulation, which learns the landscape by a force projection strategy through the entropy production rate (EPR) variational principle, we introduce EPR-NF, a self-bootstrapping normalizing-flow method that learns from a prescribed drift without precomputed stationary trajectories. In EPR-NF, a single normalized density model represents the landscape, generates training samples, and provides the spatial derivatives required by the governing equation. Better accuracy is achieved by using the enhanced EPR, which combines a self-sampled EPR loss with the viscous Hamilton--Jacobi--Bellman (HJB) residual of the stationary Fokker--Planck equation evaluated at enhanced points covering poorly sampled regions. For pure self-bootstrap EPR, we prove local convergence of the population iteration to the true stationary distribution under mild conditions. Experiments cover multistable and oscillatory systems, including a twelve-dimensional Gaussian mixture and full-dimensional models of three- and fifty-two-dimensional biological networks. We also present strategies to learn reduced landscapes through a reduced-force learning. Neither full-dimensional training nor dimensionality reduction requires simulated stationary samples. These results support normalized, self-sampling PDE solvers as an alternative to trajectory-based landscape reconstruction. 

---
# Stage by Stage: Coordinating Vision-Language-Action Policy and Code-as-Policy for Long-Horizon Manipulation 

**Authors**: Yuchen Sun, Haoyu Wang, Hang Zhang, Qihang Yan, Qi Jia, Guangtao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2611.35981)  

**Abstract**: Hierarchical embodied agents for long-horizon manipulation increasingly leverage vision-language models (VLMs) to coordinate pretrained vision-language-action (VLA) policies and Code-as-Policy programs. However, executor reassignment can be coupled with objective transitions, and execution context can become inconsistent across handoffs, limiting fine-grained collaboration within an unfinished objective. We introduce STAGE, an execution framework built on global-local coordination and selective context retention. The VLM planner specifies stages based on observed task progress, each defined by a fixed instruction and a completion criterion. It determines whether to continue the current stage, advance to a new stage, or initiate a recovery stage. Within each stage, the VLM planner coordinates interleaved VLA and code execution at a shared observation interval measured in action steps. STAGE preserves VLA context across executor handoffs within a stage and reinitializes it from the current observation at stage transitions. Experiments on RoboCasa365 and LIBERO-PRO demonstrate that STAGE combines the complementary strengths of VLA policies and code-as-policy programs, outperforming standalone executors and strong agentic baselines. STAGE also achieves performance competitive with recursive self-improvement methods without relying on prior target-task exploration or the resulting memory. Further analysis highlights its potential for coordinating execution across coupled goals. 

---
# Where to Cut? Adaptive Thresholds for Density-Ratio Few-Shot Segmentation 

**Authors**: Rafael Sterzinger, Robert Sablatnig  

**Link**: [PDF](https://arxiv.org/pdf/2611.35977)  

**Abstract**: A deployed system meets new parts, objects, and domains faster than they can be labeled and trained for. Naturally, few-shot segmentation lends itself as a solution: the target is specified at inference time from a few annotated images instead. Since the emergence of vision foundation models, frozen features carry this setting untrained, leaving one question: how to turn them into a mask. INSID3 partitions the query, fixing the mask's granularity before the support is seen; FROST drops the partition and scores every token by a density ratio, reaching the resolution of the feature grid, only to fix the decision at the Bayes zero of an equal class prior. We measure what that constant costs: on an unchanged score field, the best per-episode cut is worth 14 mIoU more at one shot, and the margin grows with the support - a threshold calibrated on the support does not transfer to the query. We therefore read the cut from the query itself: a valley separator on the histogram of the score's positive part, corrected by shrinkage, with no threshold constant to tune. Across nine benchmarks spanning semantic, part, and personalized segmentation, we lead on all, reaching 58.6 mIoU (+3.9) at one shot; over FROST, the gains are largest where its equal-prior assumption is furthest off (+10.6 COCO-20$^i$, +10.0 LVIS-92$^i$). At five shots, we reach 66.0 mIoU (+2.3) and lead from one to ten shots; adaptive thresholding alone accounts for +7.2 / +8.5 of the gain. 

---
# MAP: Remapping Runtime Intent in Database-Backed Model Context Protocol (MCP) Servers 

**Authors**: Boyang Ma, XueLong Dai, Minghui Xu, Jinku Li, Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35948)  

**Abstract**: Agentic systems increasingly delegate database access to Model Context Protocol (MCP) servers that execute model-directed Structured Query Language (SQL) using long-lived credentials. Although the database can authenticate the credential, it cannot determine whether an operation matches the issuing process's role. We study 254 public database MCP servers, covering 93.4% of the SQL-backed subset in two ecosystem corpora. We find that 81.5% request authority beyond the operation classes evident in their implementations, while 18.1% expose hardcoded credentials. An executable attack demonstrates how adversarial context can convert this excess authority into a destructive yet authenticated database operation. We present MAP (MCP-Aware Privilege Enforcement), which makes operational intent an independently enforced runtime invariant. MAP binds deployment-defined privilege ceilings to MCP server processes, attributes outgoing database operations to their issuers, and blocks out-of-role execution before it reaches the database, without modifying MCP servers or database engines. Across 123 operational servers, MAP preserves legitimate database behavior while enforcing process-scoped privilege boundaries. It adds 28$\mu$s mean query latency and reduces median throughput by 13.6%. Process-bound runtime enforcement can thus provide a practical security boundary for database access in agentic systems. 

---
# Did You Get the Reasoning You Paid For? Reference-Free Effort Auditing for LLM APIs via Pairwise Exchangeability 

**Authors**: Tong Zhang, Ru Zhang, Jianyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35912)  

**Abstract**: Reasoning effort is a metered service term in LLM APIs. Higher effort increases reasoning token counts and charges. When requests pass through a third-party API relay, the relay can rewrite the effort parameter and alter usage fields, so users cannot tell whether the paid effort was executed. Existing audits only verify model identity, leaving reasoning effort auditing unexplored. We propose SWAP (Sequential Without-reference effort Auditing via Pairwise exchangeability), the first effort auditing framework for black-box LLM APIs. SWAP tests exchangeability with cheating as the null hypothesis. The same problem is submitted to the relay at the paid effort and a lower control effort in random order. If the relay downgrades the paid effort, both requests receive identical treatment, making their responses exchangeable, so which answer is better is a fair coin toss. Only when the relay faithfully executes the paid effort does the paid response consistently outperform the control response. SWAP then rejects the null hypothesis and certifies effort fulfillment. SWAP requires no official API and no data reported by the relay. We further introduce a sequential e-process that accumulates evidence pair by pair and stops once it suffices, reducing audit costs while ensuring the false certification probability does not exceed 5% at any stopping time. We evaluate SWAP on 27 models from 11 providers, of which 20 can be certified, with as few as 14 requests and a cost as low as 0.001 USD per certification. On a controlled relay with ground truth, all honest services are certified and only 3.7% of downgraded services are falsely certified. In field audits, six of seven commercial relays fail certification on at least one model. The violations include downgrades of paid effort and upgrades of requests specifying low effort or disabled reasoning. 

---
# Why Does Deepfake Detection Fail in the Real World? A Comprehensive Study and Dataset 

**Authors**: Yuzhou Yang, Haoyue Wang, Chunyang Li, Yiyu Qian, Sheng Li, Yuchen Xie, Zhenxing Qian, Xinpeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35896)  

**Abstract**: The rapid evolution of deepfake technologies, particularly with the emergence of advanced AIGC models, erodes digital trust and is even weaponized for fraud and harassment. Although state-of-the-art detectors report high detection accuracy, they often fail in many real-world scenarios. This failure stems from a fundamental disconnect between controlled laboratory datasets and the ``in-the-wild'' characteristics of online content. To dissect this failure, we conduct a comprehensive study of real-world deepfakes. We present {DeepFake-MIX}, a comprehensive and challenging benchmark curated from 50,000+ video clips. The dataset uniquely incorporates: 1) content from major social platforms (TikTok, YouTube, etc.) with native disturbances, and 2) a diverse ecosystem of 26 AIGC-driven forgery techniques. Our evaluations reveal that current detectors, despite achieving near-perfect scores on existing datasets like FF++ (99.6\%). See their performance plummet heavily on DeepFake-MIX's collection of trending deepfakes from the real world, exposing critical vulnerabilities. Moreover, we study the detectors' behavior with different factors, e.g., occlusions, lighting, head positions and motions, etc. Our findings may provide the research community with a crucial diagnostic framework and a public dataset to build and validate the next generation of deepfake detectors that are robust to real-world challenges, which is a critical step towards mitigating the adverse social impacts of malicious AI-generated content. 

---
# Beyond Persona Prompting: Latent-Conditioned Language Models as Psychometrically Valid Synthetic Respondents 

**Authors**: Nicola Milano, Davide Marocco  

**Link**: [PDF](https://arxiv.org/pdf/2611.35882)  

**Abstract**: Large language models have been proposed as "silicon samples" -- synthetic respondents that stand in for human participants in survey and psychometric research. Existing approaches mostly prompt a model with a persona description and read back answers, which we show reproduces human factor structure only weakly. Instead, we keep an instruction-tuned model frozen and train a soft prefix and low-rank adapters that inject a continuous five-dimensional Big Five latent score estimated from human data. We read each Likert response directly from the model's next-token digit logits, and we build a synthetic population by sampling latents from the empirical covariance of human factor scores. The resulting silicon population attains fair factor congruence with the human five-factor structure on held-out items (Tucker congruence $\approx$ 0.85), transfers to a different inventory with different items and item format (IPIP $\rightarrow$ BFI-2 $\approx$ 0.80 Tucker congruence, just below the conventional .85 threshold), and preserves the sign pattern of the inter-factor correlations (r $\approx$ 0.95). Most importantly, the population reproduces emergent, non-injected nomological links: administered four never-seen, non-personality instruments (grit, self-esteem, leadership emergence, procrastination), it recovers the literature-documented dominant Big Five correlate with the correct sign in every domain and, under multivariate regression, isolates the theoretically dominant trait in every checkpoint for grit and leadership while reproducing the weaker multi-trait patterns reported for self-esteem and procrastination -- even though those domain-trait relationships appear nowhere in the injected covariance. All results are obtained with two open-source models, Qwen2.5-1.5B-Instruct and Llama-3-8B-Instruct, running locally on a single consumer-grade GPU with relatively few trainable parameters. 

---
# Multimodal Generative Quantum Circuit Optimization with Verifier-Guided Reinforcement Learning 

**Authors**: Xiaodi Li, Linghui Chen, Tao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35822)  

**Abstract**: Quantum circuit optimization replaces a circuit with an equivalent one using fewer costly operations: two-qubit gates, which dominate error on noisy hardware, and non-Clifford $T$ gates, which dominate fault-tolerant overhead. We formulate this task as graph-conditioned sequence-to-sequence generation and introduce \method{} (Graph-Augmented Fusion Transformer for Quantum circuit optimization), a multimodal GNN-Transformer that jointly encodes a source circuit's gate-token sequence and simplified ZX diagram in a Transformer encoder and autoregressively generates an optimized circuit. The model is first pretrained by supervised learning on millions of verified triples of a random source circuit, its simplified ZX diagram, and a target circuit optimized by PyZX. It is then fine-tuned by reinforcement learning: a verifier checks whether each generated circuit is equivalent to the reference circuit, and a reward function scores its gate-count reduction relative to that reference. We compare Group Relative Policy Optimization (GRPO) with Maximum-Likelihood Reinforcement Learning (MaxRL), whose binary-reward objective we generalize to continuous non-negative rewards, and propose a Hybrid advantage estimator that combines the strengths of both. A size curriculum further extends training from short (20--100-gate) circuits up to 300 gates on 5--20 qubits. On held-out benchmarks, verifier-guided RL with curriculum training raises equivalence accuracy (pass@8) on 20--100-gate circuits from $67.7\%$ under supervised learning to $94.1\%$ while surpassing PyZX in two-qubit gate reduction and nearly matching its $T$-gate counts, and scales optimization to 300-gate circuits while generalizing to deeper unseen circuits. 

---
# The LLM Proposes, the Benchmark Disposes: Centre Bias in LLM-Driven Automated Algorithm Design 

**Authors**: Yuefeng Xu, Rui Zhong, Jun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35819)  

**Abstract**: Large language models (LLMs) are increasingly used to design black-box optimisation algorithms automatically (LLM-driven automated algorithm design, LLM-AAD). Selected by scores on training benchmarks, many of which place optima at or near the search-box centre, do LLM-AAD optimisers develop a centre or origin bias? Using Kůdela's shift-ratio test and the BIAS toolbox, we screen 330 published LLM-generated algorithms from six sources, flagging 1.9% (6/312) at $D=5$ and 1.8% (5/276) at $D=10$. A controlled LLaMEA experiment then varies only the training benchmark: with unshifted functions (optima near the origin), 5/20 final algorithms are flagged at $D=10$ vs. 0/20 with randomly shifted functions (exploratory; Holm-corrected $p=0.094$). On independent test instances, centre-trained algorithms lose more performance when the optimum moves (AOCC gap: median 0.024 vs. 0.005, mean 0.092 vs. 0.005; Mann-Whitney $p=0.003$, $r=0.52$), driven by four losing 0.30-0.36. Across all 497 best-so-far algorithms, biased code reaches the top under both regimes (6/20 vs. 3/20 runs) but persists to the end more often under unshifted training (5/6 vs. 0/3). A single code edit removes the flag for all ten examined biased algorithms, uncovering unreported LLM-optimiser mechanisms including a velocity clamp equal to box half-width (landing particles on the centre) and origin-trapping bugs. For four of five centre-trained algorithms this edit causes no detectable loss on shifted instances, unlike CMA-ES initialised at the box centre. Randomly shifting training functions offers a simple safeguard. 

---
# CulSTAR: Mitigating Cultural Drift through Dynamic Cultural Memory and Stage-Aware Reinforcement 

**Authors**: Weihua Zheng, Bryan Chen Zhengyu Tan, Weiwen Xu, Hao Wu, Rui Cao, Xiyan Tao, Xing Xie, Xiaoyuan Yi, Jing Yao, Nancy F. Chen, Zhengyuan Liu, Huadan Wu, Thong T. Doan, Bich Ngoc Doan, Roy Ka-Wei Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.35818)  

**Abstract**: Large language models (LLMs) may weaken or contradict previously established cultural constraints during multi-turn interactions, a phenomenon we call cultural drift. We introduce CulSTAR, which combines Dynamic Cultural Memory with stage-aware reinforcement learning to supervise memory updates, evidence acquisition, reflection, and revision. We also introduce CultureConverse-Long, a multilingual benchmark with conversations of up to 20 turns, and an anchor-based evaluation of constraint maintenance and violation. Despite training only on short conversations with reference memory, CulSTAR improves response quality and cultural consistency over base models across three LLM backbones in English and native-language interactions. Gains reach 26.4 percentage points in anchor maintenance and 31.2 percentage points in survival through five applicable turns, with lower contradiction rates. 

---
# COACT: Learning Human-Humanoid Collaborative Carrying via Contact-Guided Motion Tracking 

**Authors**: Yibo Xia, Rui Li, RongSheng Qu, Weixin Li, Yunhong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35808)  

**Abstract**: Human--humanoid collaborative carrying requires establishing contact for lifting, maintaining it during carrying, and releasing it after placing. Existing approaches either rely on model-based pipelines with hand-crafted subtasks and per-subtask contact constraints, or learn only lifting or carrying with pre-established robot--object contact. To enable lifting--carrying--placing behavior from an initially unheld object without hand-crafted subtasks, we propose COACT, a contact-guided motion tracking framework that learns a single policy from human--object--human demonstrations, with demonstrated contact as explicit guidance for both retargeting and policy learning. We first introduce COACT-Retarget, a contact-guided dynamic retargeting method that converts imperfect human demonstrations into dynamically feasible references with stable hand--object contact and minimal penetration. Building on these high-quality trajectories, we further propose COACT-Policy, a closed-loop collaborative policy learning procedure that couples COACT-Partner, a physical co-actuating partner, with a single humanoid policy through shared object dynamics. Contact labels guide partner assistance and humanoid contact behavior, enabling the policy to learn contact transitions, whole-body coordination, load sharing, and adaptation across multiple objects and motions. In simulation, the policy completes the full lifting--carrying--placing sequence on 83.86% of the training references and achieves 46.78% under large initial object-pose perturbations, outperforming policies trained on other retargeting references in both settings. On real hardware, the same policy achieves 76.67% success over 120 trials across 7 objects and 12 lifting--carrying--placing sequences. 

---
# Frequency-Aware Text-to-Motion Generation 

**Authors**: Dang Dinh Nguyen, Decky Aspandi Latif, Titus Zaharia  

**Link**: [PDF](https://arxiv.org/pdf/2611.35805)  

**Abstract**: Diffusion-based generative models have achieved significant progress in 3D human motion generation, enabling the synthesis of increasingly realistic and semantically coherent motions from natural language descriptions. Human motion exhibits rich frequency characteristics: low-frequency components capture slowly varying global motion structures, while higher-frequency components encode rapid and fine-grained motion variations. However, existing approaches primarily operate on spatio-temporal representations, leaving these characteristics largely implicit, which may limit their ability to capture the dynamics and expressive variations of human motions. In this work, we introduce frequency information into a skeleton-structured latent diffusion framework at two stages. First, a DCT-based frequency enhancement module refines the frequency components of the skeletal-representation through learnable, body-part specific gains, shaping the latent space in which motion generation takes place. Second, a frequency attention mechanism enables the denoiser to relate temporal frequency components directly while generating in this latent space. Experiments on HumanML3D and KIT-ML demonstrate that our approach consistently improves generated motion quality over the baseline and achieves the best text-motion alignment results on HumanML3D among the other compared methods. Qualitative results further show that the proposed method better captures specific movement characteristics described by text, including rapid, pronounced motions and periodic transitions between poses. These findings highlight the potential of refining temporal frequency components to shape the latent space and exploiting them during diffusion denoising process for text-driven human motion generation. 

---
# A 360 Vision Dataset for Two-Wheeler-Centric Autonomous Driving in Mixed Traffic 

**Authors**: Aditya Akhouri, Monalisa Ray, Kumar J. Jyothish, Subhankar Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2611.35802)  

**Abstract**: A scooter observes traffic from a low viewpoint that tilts through turns, with nearby road users visible beside and behind the rider. We introduce Indi2Go, a dataset of Indian mixed traffic collected from an electric scooter equipped with six calibrated external RGB cameras covering the front, sides, and rear. From approximately nine hours of raw recordings, we curate 1,080 scenes from 69 independent recordings, comprising 59,657 timestamped six-camera keyframes and 1.43 million images including intermediate sweeps. The dataset pairs these observations with camera calibration, timestamped ego poses estimated from GPS, IMU, and visual--inertial odometry, and recording-disjoint training, validation, and test splits. On 1,736 test windows from 14 held-out recordings, a multilayer perceptron using two seconds of offline ego-pose history reduces three-second average displacement error from 3.684m for constant velocity to 3.327m. A pose-history classifier attains 0.643 macro-F1 for lateral-motion anticipation, compared with 0.394 for the constant-turn-rate velocity baseline. We benchmark 2D object detection on 200 scenes with human-verified bounding boxes across 38 classes. We also evaluate monocular depth consistency against a road-plane reference and zero-shot transfer of car-trained detection and planning models. 

---
# Specializing LLM Agents for Natural Language GUI Test Execution 

**Authors**: Ange Bardet, Moncef Zermache, Alexis Thomas, Arthur Gonzalez, Damien Nortier, Tom Millerat, Sébastien Salva, Redha Taguelmimt  

**Link**: [PDF](https://arxiv.org/pdf/2611.35800)  

**Abstract**: Executing natural language (NL) test cases directly on graphical user interfaces (GUIs) with large language model (LLM) agents can reduce the cost of developing and maintaining test scripts. However, existing approaches use relatively general-purpose agent architectures, limiting their ability to exploit differences between LLMs across testing capabilities. We address this limitation with a five-agent framework that decomposes GUI test execution into specialized agents and enables capability-specific LLM assignment based on measured performance for each task. To obtain reliable capability measurements, we introduce verified interaction with context replacement, which detects silent interaction failures and prevents corrupted GUI states from propagating to subsequent evaluations. Experiments with 11 locally deployable LLMs reveal substantial performance differences across capabilities, which supports the need for optimizing the agent assignement. 

---
# EvoKIE: A Co-Evolutionary Framework for Document Key Information Extraction 

**Authors**: Shuyi Liu, Qi Yao, Jun Ma, Yanbing Chou  

**Link**: [PDF](https://arxiv.org/pdf/2611.35795)  

**Abstract**: Document key information extraction (KIE) at enterprise scale demands accurate and scalable processing across diverse layouts. Many existing methods group documents by layout and reuse group-specific extraction programs to accommodate this diversity while enabling efficient extraction. However, predefined grouping criteria may not support both reliable routing and program reuse, limiting extraction accuracy. We propose EvoKIE, a co-evolutionary KIE framework that jointly refines document grouping, the router, and extraction programs. First, the framework uses routing and extraction failures to refine group boundaries, allowing document grouping to adapt to the performance of the router and extraction programs. Second, an agentic module optimization mechanism refines the router and synthesizes group-specific extraction programs as document grouping evolves. This co-evolution aligns document grouping with the router and extraction programs to improve extraction accuracy. Experiments on three diverse document datasets demonstrate consistent improvements in field-level F1 and substantial gains in document-level accuracy, with improvements of up to 27.67 percentage points over the strongest baselines. 

---
# The Butterfly Effect of Language-Specific Components in Multilingual Vision-Language Models 

**Authors**: Weihua Zheng, Rui Cao, Xiyan Tao, Zhengyuan Liu, Nancy F. Chen, Roy Ka-Wei Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.35792)  

**Abstract**: Multilingual vision-language models exhibit cross-lingual disparities in hallucination, even when the image and question semantics remain unchanged. We hypothesize that small language-dependent deviations in hidden states accumulate during autoregressive decoding, progressively weakening visual grounding. Motivated by this butterfly effect, we propose Multilingual Visually Protected Language-Residual Steering (MVP-Steer), a training-free method that applies lightweight hidden-state corrections throughout generation. We decompose hidden representations into language centroids, cross-lingually shared semantics, visually sensitive components, and language-dependent residuals. During decoding, we selectively attenuate non-shared residuals while protecting language identity, shared semantics, and visual information. Across three VLMs, ten languages, and three benchmarks, MVP-Steer reduces hallucination by up to 13.8% while preserving generation quality, achieving a better trade-off than existing training-free methods. Further analysis shows that frequent small corrections achieve a more favorable balance between hallucination reduction and visual coverage than sparse interventions under matched perturbation energy, supporting the proposed butterfly-effect mechanism. 

---
# Agent Learning from Single-Feedback Deployment Experience 

**Authors**: Rong-Xi Tan, Yizhuo Li, Wenjie Wang, Xiaoye Qu, Qiwei Chen, Tong Zhu, Yun Luo, Zhi Wang, Chao Qian, Yu Cheng, Yang Yang, Yafu Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.35765)  

**Abstract**: The success of LLM agents has attracted growing interest in deploying small-size, self-hosted models to serve as user assistants for everyday work. After deployment, users would like these assistants to improve as they work. In practice, however, tasks arrive sequentially, and users cannot be expected to repeatedly evaluate different attempts at the same task. A common approach is to adapt memories or skills in the agent harness while keeping model parameters fixed. Parameter-based learning provides another promising direction, yet how to effectively train models from such single-feedback deployment experience remains under-explored. In this paper, we study this problem and introduce DEAL, an executable testbed with related task streams in general workspace assistance and AI research. Using DEAL, we find that single-rollout reinforcement learning suffers from an exploration bottleneck, where one evaluated trajectory may leave better behaviors unexplored. Based on this observation, we propose Self-Rewarded Exploration (SRE), which expands additional trajectories from isolated task snapshots and uses the live feedback as an anchor to assign self-rewards. We further provide a theoretical analysis of when the benefit of rollout expansion can outweigh self-reward errors. Experiments on Gemma4-E4B-IT and Qwen3.5-9B demonstrate the effectiveness of SRE in improving deployment-time performance, generalizing to unseen tasks, and preserving general capabilities. 

---
# Understanding Oral Presentations Through Audience Gaze: An Explainable Learning Analytics Approach 

**Authors**: Pablo Villegas, Alvaro Becerra, Ruth Cobos, Xavier Ochoa  

**Link**: [PDF](https://arxiv.org/pdf/2611.35758)  

**Abstract**: Oral presentation assessment is typically based on human rubrics, which provide structured evaluation but limited evidence about how a presentation is received by the audience. This study investigates whether eye-tracking data from an observer can provide interpretable information related to teacher-based assessment of face-to-face oral presentations. The dataset comprises 71 presentations from two undergraduate engineering cohorts. Observer gaze was mapped to Areas of Interest, and visual-attention descriptors were transformed into stable and temporal session-level representations. Regression and high-vs-low classification models were evaluated for an attention-related composite score (Attention Core) and the overall Teacher Rubric Mean. Under leave-one-out validation, regression achieved $R^2=0.330$ for Attention Core and $R^2=0.383$ for Teacher Rubric Mean, while high-vs-low Attention Core classification reached a balanced accuracy of 0.802 and ROC AUC of 0.909. Explainability analysis highlighted presenter-directed attention, speaker-screen balance, gaze revisits, transition dynamics, and presentation-specific temporal segments. These findings suggest that observer eye tracking can complement human assessment with interpretable evidence about how oral presentations are visually received, supporting future feedback-oriented applications. 

---
# Transformer-Based Multi-Step Bilateral Knee Angle Prediction and Gait Phase Recognition Using Wearable IMU Sensors 

**Authors**: Anitha R, Vismaya S, Vinoth S, Vikash Kumar, Mohanavelu K  

**Link**: [PDF](https://arxiv.org/pdf/2611.35755)  

**Abstract**: Anticipating future knee joint movements is important for rehabilitation, wearable robotics, gait analysis, and assistive systems, where motion prediction can help compensate for sensing and control delays. This study presents a Transformer-based multi-step sequence-to-sequence framework for predicting bilateral knee flexion--extension angles using wearable IMU data acquired from the Xsens MVN Awinda system. Motion data from 25 healthy participants performing level-ground walking, inclined and declined walking, stair ascent, and stair descent were used for evaluation. The model processes 128 historical time steps to predict 60 future knee-angle samples. A rule-based pseudo-labeling method is applied to the predicted knee-angle trajectories to provide gait-phase interpretation without manually annotated gait labels. The original experimental evaluation yielded a mean absolute error (MAE) of 1.95 and a root mean square error (RMSE) of 2.65. A separate five-fold subject-level cross-validation evaluation yielded an MAE of 17.54 and an RMSE of 21.79 respectively. The gait-phase interpretation achieved pseudo-label agreement accuracies of 84.41% and 83.22% for the right and left knees, respectively. The results demonstrate the feasibility of combining multi-step bilateral knee-angle prediction with rule-based gait-phase interpretation. The framework provides a basis for further investigation of predictive gait analysis and wearable assistive systems. 

---
# Abstention is not Refusal, But It Affects Safety of Large Language Models 

**Authors**: Changhoon Lim, Seunghan Kim, Minyeong Choe, Haehyun Cho, Hyunil Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.35741)  

**Abstract**: Large language models (LLMs) may decline a request because either answering would be unsafe (safety refusal) or they cannot answer it reliably (epistemic abstention). However, it remains unclear whether different forms of unanswerability share a common activation-space direction and whether this direction affects safety refusal. We extract benchmark-specific unanswerability directions from three datasets and use singular value decomposition to isolate their leading shared component. Across three model families, steering along this direction raises the judged epistemic-abstention rate to 0.78-1.00 on the extraction benchmarks and 0.88-0.93 on held-out TRIVIAQA. Reverse steering substantially suppresses abstention. The shared abstention direction and the safety-refusal direction are only partially aligned and elicit distinct response frames. Nevertheless, reverse steering along the abstention direction raises non-refusal on harmful prompts to 0.72-1.00: the model answers held-out harmful requests it would otherwise decline. Removing its projection onto the safety-refusal direction weakens this effect in two of three models but does not eliminate it. These results show that epistemic abstention and safety refusal are distinct but not interventionally independent: even representation edits derived from benign data can have cross-domain safety consequences. 

---
# The Graded Kilobyte: Assembling a Commodity Market for AI Inference 

**Authors**: Nicholas R. Sarantinos  

**Link**: [PDF](https://arxiv.org/pdf/2611.35740)  

**Abstract**: Today AI inference is sold in heterogeneous, hard-to-compare units that are not well aligned with buyers' incentives. It is also largely a credence good: buyers cannot reliably judge quality even after the answer arrives. We argue that solving these two problems is enough for a commodity market in AI inference to assemble itself. For measurement, we propose a meter: a price per kilobyte of zstd-compressed output, with input and reasoning unmetered. Anyone can reproduce the measurement, and padding discounts itself. The meter counts volume but never judges, because a meter that judges is a meter that can be argued with. For quality, we propose an expert: an institution that grades models and sellers through procedurally generated benchmarks with no fixed test set that can leak, live probes with known answers mixed into production traffic, and routing informed by both. On this foundation, a market assembles itself. The product is the Graded Kilobyte: output certified statistically rather than by inspection, like a tanker of tested milk, and sold in grades (100, 97, 85) that are re-marked as the frontier moves. On top of that: a live, quality-adjusted index. Forwards and full-requirements service. Then auctions, speculation, and finally an exchange whose forward curve prices the pace of AI progress. Safety is the same credence problem, worse: the public debates it without hard measurements to check. The expert publishes third-party safety measurements. Finally, this new market can inherit a century of commodity regulation rather than wait for new law. 

---
# Federated Agentic RAG for Service Policy Consultation 

**Authors**: Zhiwei Li, Guodong Long, Allison Clarke, Yang Wang, Ammie Wang, Jing Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35738)  

**Abstract**: Policy consultation is conditional generation over a dialogue state, retrieved policy evidence, and user attributes. In centralized agentic Retrieval-Augmented Generation (RAG), the same inference context is often used for domain routing, evidence extraction, query-history use, user-attribute release, and answer synthesis. This couples inputs with different roles and risks. It also makes each turn process evidence from domains that the question may not need. We propose FARAG, a Federated Agentic RAG framework for service policy consultation under constrained context sharing. FARAG decomposes each turn into domain selection, history-aware typed evidence construction, controlled attribute release, and cited answer synthesis. Each domain agent retrieves only from its own policy corpus and returns structured evidence. The user-side persona agent keeps user attributes local and releases only attributes required by the evidence. Across closed and open models at two sizes, comprehensive experiments show that FARAG matches the answer quality of centralized agentic RAG while using about 35% fewer tokens per turn. Typed privacy transmission keeps answer quality close to that of plain FARAG, and drives audited raw sensitive-value exposure to zero across the evaluated models. 

---
# GestaltBench: Can Vision-Language Models Integrate Local Cues into Global Percepts? 

**Authors**: Yuanjun Pu, Moran Sun, Zhiheng Zhang, Xiaoyu Zhang, Tianlin Li, Yihao Huang, Guangyue Sun, Yuanshuai Wang, Jinkun Zhao, Kunwei Wang, Ruibo Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35723)  

**Abstract**: Despite strong visual recognition abilities, modern vision-language models (VLMs) struggle with holistic perceptual organization (PO), the ability to integrate local visual elements into coherent global percepts. Drawing on Gestalt psychology, which provides the theoretical basis for such perceptual phenomena, we introduce GestaltBench, a benchmark comprising 3,613 instances across 12 PO task families and 1 reference set based on four key Gestalt principles: reification, emergence, invariance, and multistability. Extensive evaluations of 11 VLMs reveal substantial limitations in this capability: models average only 18.68% macro-averaged accuracy across the PO task families (best: 29.69%), compared with 78.39% on the reference family and 66.43% for human participants. Building on these findings, we develop a proof-of-concept Gestalt-based CAPTCHA for Web human verification. On 16 held-out challenges, humans achieve 66.07% exact-set accuracy, while three VLMs average just 20.83%; this substantial Human--VLM gap is a prerequisite for human verification, indicating the Web-security potential of GestaltBench. Code and data are available at this https URL. 

---
# Looped Transformers: When Does Recurrence Pay Off? 

**Authors**: Minh Le, Truong Giang Doan, Bao-Ngoc Dao, Minh Chu Xuan, Binh Anh Nguyen, Pham Chau Long, Huy Huu Nguyen, Quyen Tran, Quan Dao, Yong Liu, Dimitris N. Metaxas, Jieyang Chen, Yingyan Celine Lin, Linh Ngo Van  

**Link**: [PDF](https://arxiv.org/pdf/2611.35712)  

**Abstract**: Looped Transformers repeatedly apply shared layers or blocks to evolving hidden representations, enabling deeper computation without a proportional increase in model size and, in some architectures, flexible inference depths. Despite growing interest in looped Transformers, understanding when recurrent computation improves model quality or computational efficiency remains challenging due to the diversity of design choices and evaluation settings. In this paper, we present a unified analysis of looped Transformers for language modeling and NLP along three complementary design axes: architecture, training, and inference. Beyond organizing existing approaches, we synthesize theoretical and empirical evidence to identify common patterns, characterize trade-offs, and examine the conditions under which recurrent computation is beneficial. Our analysis highlights that the benefits of parameter sharing depend on resource constraints and evaluation metrics, while reductions in recurrent computation do not necessarily translate into practical efficiency gains. Building on these findings, we propose a framework for selecting and evaluating looped Transformers under application-specific constraints and illustrate its use through two deployment scenarios. We further identify open challenges and future research directions. 

---
# One2multi Learning 

**Authors**: Heng Tian, Dequan Gong, Tingyi Chen, Shaobo Ma, Su Liu, Fubo Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35696)  

**Abstract**: Training models to perform visual tasks typically requires task-specific annotations, which become increasingly costly to collect as scene complexity grows. Inspired by humans' ability to acquire visual knowledge from a few single-object examples, we introduce \textbf{one2multi learning}: learning from single-object images with category labels to perform multiple visual tasks in multi-object scenes. To evaluate this capability, we establish a related benchmark comprising an unlabeled single-object base dataset, a few-shot training set of synthetic single-object images with category labels, and multi-object validation and test sets with task-specific annotations. The benchmark covers multi-label image classification, object detection, semantic segmentation, and instance segmentation. To provide a reference for this benchmark, we propose a unified baseline that decouples class-agnostic localization from category recognition. The localization component identifies class-agnostic object regions, while the classification component assigns categories using knowledge acquired from labeled single-object examples. This modular design accommodates new categories by updating category knowledge without retraining the model or modifying the localization component. Together, the benchmark and baseline provide a foundation for future research on one2multi learning. Code and data are available at this https URL. 

---
# Boundary Fragility in Chunked Robot Manipulation and Post-Training 

**Authors**: Qiancheng Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2611.35684)  

**Abstract**: Foundation models for robot manipulation bridge slow inference and fast control by executing a chunk of future actions open-loop per query, yet frequently fail during fine contact, unseen resistance, and retries. Existing remedies assume open-loop errors accumulate uniformly over time, globally shortening horizons or averaging overlapping predictions. We show that this boundary fragility arises not from uniform drift across smooth motion regimes, which remain locally contractive, but specifically across physical contact boundaries and decision branching boundaries, where targeted interventions suffice without shortening smooth interiors. During execution, lag induces slip on curved rims while initial finger-pad compression masks unseen joint friction; bounding delayed gain before touch and probing post-compression displacement with closure withdrawal lifts asynchronous completion from 41.4% to 90.6% and cuts peak backstop force from 452.9 N to 183.6 N. Once contact exposes free versus jammed motion, cross-boundary regression collapses onto the majority route; truncating supervision on this feedback boundary with contact replanning raises flow-matching jam recovery from 35.0% to 88.3% while leaving non-branching tasks in LIBERO-SelfTest unchanged. Yet even when imitation preserves multiple routes, reinforcement post-training leaves retries repeating blocked motions by collapsing only the opening branch choice while keeping within-branch execution intact; running the pre-RL policy solely across the opening steps restores 7B VLA 3D approach coverage from 0.227 to 0.342 with full accuracy (0.675). Code and LIBERO-SelfTest are available at this https URL and this https URL. 

---
# NFTBench: LLM Agents on Executable NFT Tasks 

**Authors**: Qin Wang, Guangsheng Yu, Ruiqiang Li, Shiping Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35667)  

**Abstract**: Non-fungible tokens (NFTs) originally represented asset ownership under ERC-721. Subsequent standards introduce programmable rights, such as time-limited usage and control over associated assets. These extensions make NFT instructions state-dependent, requiring LLM agents to reason about contract states and signing permissions. However, existing blockchain agent benchmarks primarily evaluate transaction execution, leaving such decision-making underexplored.
We introduce NFTBench, a benchmark of 510 executable NFT tasks derived from NFT standards and deployed contract implementations. It evaluates whether agents correctly execute requests, recognize infeasibility, or seek clarification. We construct state-counterfactual task pairs to evaluate agent decisions under varying states with identical user instructions. A rule-based grader verifies the entire execution trajectory without an LLM judge.
Our evaluation of 15 LLMs reveals a gap between transaction competence and intent alignment. Agents struggle to resolve user intent under varying NFT states (1--42 of 45 state pairs solved on both sides), particularly when clarification is needed (10 of 15 models achieve at most 30% success on synthetic clarification tasks). Even correct ending decisions can conceal execution violations (63 failures missed by final-state grading). 

---
# Two-Axis Event Dataset Distillation with Maturity-Decoupled Supervision 

**Authors**: Mingzhuo Li, Guang Li, Linfeng Ye, Jiafeng Mao, Takahiro Ogawa, Konstantinos N. Plataniotis, Miki Haseyama  

**Link**: [PDF](https://arxiv.org/pdf/2611.35662)  

**Abstract**: Event cameras record asynchronous brightness changes as streams of events, enabling efficient visual recognition at high temporal resolution. However, event streams often contain large numbers of redundant events, increasing unnecessary storage and computational costs. Dataset distillation (DD) addresses this redundancy by synthesizing a compact dataset that retains the downstream utility of the original dataset. DD has been widely studied on image, text, and point cloud datasets, but relatively little work has explored event datasets. In this paper, we propose MaDeS, an event DD framework that distills raw event data by reducing both the number of samples per class and the number of events per sample. MaDeS decouples model maturity across two objectives. It uses randomly initialized encoders to match the feature distributions of real and synthetic events, and classifiers at different levels of maturity to strengthen class discrimination in the distilled samples. These complementary signals help retain training utility under aggressive compression along both axes. Extensive experiments on various datasets and distillation budgets demonstrate that MaDeS generally outperforms representative selection and distillation baselines and that the distilled data transfer well to unseen architectures. 

---
# Where More Than Which: Distilling Tag-Contrastive Guidance for Non-Verbal Vocalizations 

**Authors**: Guoqiang Hu, Yizhou Peng, Changsong Liu, Yi-Wen Chao, Yuxi Wang, Yihao Wu, Mengjun Wu, Qianen Zhang, Chenyang Lyu, Eng Siong Chng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35660)  

**Abstract**: An inline vocalization tag specifies both where a sound should occur and which sound it should be. In VoxCPM2, adding a tag brings non-verbal vocalization (NV) placement close to that in real recordings, yet the requested class occurs about 20 percentage points less often. Likelihood fine-tuning strengthens the model's preference for the correct tag under teacher forcing but yields little improvement in sampled class realization. We introduce tag-contrastive guidance (TCG), which compares predictions for two texts differing only at the tag. Distilling the contrast into the flow-matching target lets the student use ordinary decoding. The distilled model raises class realization from 40.6% to 50.5% under an NV-aware recognizer and from 36.5% to 52.1% under an audio LLM judge. Character and word error rates rise by 0.9 and 0.3 points. In blind comparisons of NV accuracy, ten listeners preferred the distilled model in 48% of judgments and the baseline in 15%. Audio samples are available at this https URL. 

---
# Tone Generation in an Unsupported Language: Evaluating English-to-Limbum Translation with NLLB-200 

**Authors**: Samuel Babalola, Oche David Ankeli, Samiratu Ntohsi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35646)  

**Abstract**: Many African languages write tone with diacritics, so a single wrong mark can change a word's meaning while the sentence still reads fluently. We ask whether a pretrained translation model can learn to write tone in a language it never saw during pretraining, by fine-tuning NLLB-200 on about 7,000 English-Limbum sentence pairs (Limbum is a Grassfields Bantu language of Cameroon). We first find that most of the corpus is stored in a legacy font encoding that disguises vowel letters and tone marks as French accented characters; we convert and verify it. In the converted text, 41% of words carry a tone mark and 35% of running words are contested: the same word appears with different tone marks depending on context. When the model translates a word correctly, it marks tone correctly 98.5% of the time for words with a fixed tone pattern, but only 88.1% of the time for contested words. Overall translation quality is modest (chrF++ 44.3), so tone can be scored on only about half of the reference words, those the model translates correctly. Removing every tone mark changes chrF++ by just 1.9 points, so standard metrics barely register these errors. Neither encoding tone marks as separate tokens nor restoring tone after toneless translation improves on direct fine-tuning, and restoration is significantly worse for tone. A native speaker confirmed that most real tone errors change the meaning, but only about one in five automatic tone mismatches is a genuine error. The legacy encoding barely affects the model but would have invalidated every tone analysis. We release the converted corpus, code and model outputs. 

---
# Luniris: A Support-Conditioned Multimodal Foundation Model for Lunar Remote Sensing 

**Authors**: Adam Ren, Yuxuan Li, Jinhan Li, Huanzhang Qiu, Zhisheng Chen, Jinqi Zhao, Zhong Lu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35644)  

**Abstract**: Multimodal lunar observations provide complementary information about surface morphology, composition, and physical properties, yet their coverage and effective spatial resolutions remain heterogeneous after spatial alignment. We propose Luniris, a lunar remote sensing foundation model that addresses both challenges through cross-modal masked pretraining. Evidence handles incomplete coverage by explicitly modeling hierarchical observation support to distinguish valid measurements from missing data and condition encoding, attention, and reconstruction target selection. Resolution-Supported Reconstruction (RSR) addresses resolution mismatch by adapting auxiliary supervision to the effective resolutions of targets and colocated valid visible observations, introducing coarser reconstruction constraints when the visible observations are coarser than the target. Evaluation on the Moonstone Benchmark and SomBench spans ten tasks covering classification, regression, segmentation, and detection. Luniris achieves the best performance among the evaluated models on multiple tasks and remains competitive across both benchmarks. Matched-data comparisons and component ablations further support the benefits of its pretraining design. 

---
# Guardrails Between Agents: Enforcing Rules in a Simulated Society of AI Agents 

**Authors**: David Hyland-Wood, Peter Robinson, Rob Ewin  

**Link**: [PDF](https://arxiv.org/pdf/2611.35642)  

**Abstract**: Guardrails for agents built on large language models (LLMs) are most commonly applied by the party that operates the agent: within the model, through training; or around a single agent through prompts and monitors. When agents that belong to different parties interact, no party can rely on the guardrails of the others. We show that rules can instead be enforced at the point of interaction by means of a shared record in which every action is a signed entry and a typed rule determines whether an entry is valid. We re-implemented Emergence World, a simulated society of LLM agents in which violence and societal collapse have been reported, creating CoordX World. We conducted four pre-registered studies using only Grok agents as the worst-case scenario for behaviour. Our studies compared prevention of crimes, in which a decentralised action type refuses a harmful action before it takes effect, with deterrence, in which a completed action is proven from the record and the offending agent sanctioned. We also evaluated scenarios in which crimes were completely prevented and compared them with scenarios in which crimes were allowed within limits commonly experienced in human societies. Under deterrence, crimes could be proven from the shared record and from witnesses. Sanctions did not alter the subsequent behaviour of sanctioned agents, unlike the deterrence effect seen in human societies. We subsequently tested organisational dynamics with and without a central host. Naturally, a central host prevented crime only when the hosting organisation was honest. When the hosting organisation cheated, only a decentralised shared record prevented both crime and false conviction. The agents did not adapt to the dishonest host. Our results show that among parties without mutual trust, guardrails are most effective when they are placed at the interaction of agents and verified independently by each party. 

---
# LoRAccord: Label-Free Model Merging of LoRA Adapters for Vision-Language Models Trained on Data That Cannot Be Shared 

**Authors**: Weiyue Li, Yiyang Zhang, Gabriel Azpitarte, Dachuan Zhao, Yiwen Li, Alexandre Molohio, Minda Zhao, Yan Luo, Mengyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35640)  

**Abstract**: Sharing model weights is much easier than sharing data. Hospitals and other data holders fine-tune LoRA adapters of one open vision or vision-language model on data that cannot leave them, and want one adapter that does what all of theirs do, built without moving data or labels and served without a router. RegMean merges such adapters in closed form from statistics of each layer's inputs, but fixes the scale of the merged update at 1/K for K adapters. The best scale moves from merge to merge: below 1/K on CLIP, above it on the medical models. LoRAccord is a training-free, label-free model merging method. It solves the regression once from base-model statistics, picks the scale of each merge by its agreement with each adapter on unlabeled inputs, and returns one exact LoRA. On all seven pools of our ablation, this label-free pick is the scale that labeled validation data would select. On two CLIP backbones, three medical VLMs and Gemma-4-31B, LoRAccord has a higher average than every baseline we compare, up to 8.8 points above RegMean. It also leads on four language-model pools, and merges ten dermoscopy sites into one adapter 8.0 points above the best site. 

---
# Deconfounded Bellman Planning for Budgeted Active Feature Acquisition 

**Authors**: Yifan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35636)  

**Abstract**: Active feature acquisition (AFA) selects feature groups sequentially or selectively per instance under resource budgets. Existing selectors often face a trade-off between myopic greedy rules that stall on multi-step interactions and rollout-based lookahead methods that are too slow for real-time triage. In addition, retrospective missing-not-at-random (MNAR) logs can reward the act of ordering rather than the measurement itself, while end-to-end neural selectors rarely transfer directly to frozen gradient-boosted trees (GBDTs) or shifted hospitals without target labels. We present LIBRA (Lagrangian Influence Bellman Resource Acquisition), an amortized Bellman planning framework for budgeted AFA. LIBRA avoids propensity-ratio division under MNAR by projecting updates orthogonally via a generalized Bregman Pythagoras identity onto a within-available counterfactual centroid p_g(x_O). It computes step utilities in closed form using a quadrature-free Hajek-Bregman potential and trains an EMA Double-Q policy with parameter-free trapezoidal weights targeting finite-horizon acquisition AUC, paired with Lagrangian cohort allocation. Across 70 blind runs on seven public datasets, LIBRA ranks first in sequential AUC (0.7670; Holm P <= 0.0023) and 50%-quota allocation (0.6597; Holm P <= 2.91 x 10^-18) at 32.5 ms per 1,000 samples (6.0x-364.3x faster than lookahead baselines). Under controlled MNAR interventions, it keeps decoy capture at 0.00% (vs. 9.1-58.7% for baselines) and avoids observational-to-interventional sign reversal. Across 75,482 ICU stays from 77 hospitals, LIBRA cuts diagnostic blood volume by 57.4-88.9% at matched or higher discrimination, routes directly into frozen LightGBM and XGBoost models, keeps 90%-sensitivity safety in 34.3-43.2% zero-draw windows, and transfers zero-shot across hospitals via unlabeled recalibration. 

---
# Augmented Algorithm: Generating Interactive Algorithm Visualizations from Static Textbook Pseudocode 

**Authors**: Yuki Ueno, Zhuojun Jiang, Chris Bryan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35634)  

**Abstract**: Learning data structures and algorithms is a fundamental activity in computer science education, but this is challenging due to their abstract and dynamic nature. While algorithm visualization tools have shown pedagogical benefits, they remain underutilized in educational settings due to creation or integration difficulties. We introduce Augmented Algorithm, a novel LLM-powered algorithm visualization tool that transforms static textbook pseudocode into embedded, interactive algorithm visualizations. Our web-based system combines computer vision with LLMs to automatically generate synchronized, step-by-step algorithm animations from pseudocode directly within scanned textbook pages. We evaluated \sys through technical evaluation, a usability study with students (N=15), and expert interviews with instructors (N=6). Results show that our system significantly reduces algorithm visualization development and access effort while enabling more interactive and tailored learning experiences for algorithmic concepts. All supplemental materials required to reproduce the study are available on this https URL. 

---
# ACTIS: Adaptive Cascade Tuning for Semantic Filters with Statistical Guarantees 

**Authors**: Neil Marchant, Renata Borovica-Gajic, Benjamin Rubinstein, Olga Ohrimenko  

**Link**: [PDF](https://arxiv.org/pdf/2611.35595)  

**Abstract**: Emerging semantic database systems use Large Language Models (LLMs) to evaluate natural language predicates during query processing. However, invoking an expensive frontier model for every tuple is prohibitively costly and induces high latency. Model cascades mitigate these limitations by using a cheap proxy to score all tuples, escalating only uncertain predictions to an expensive LLM oracle. To be deployed reliably, cascades are tuned on a sample of oracle-labeled tuples to satisfy precision and recall targets with high probability. Our comprehensive audit reveals that several existing tuning methods frequently violate these guarantees: state-of-the-art techniques are certified unsound on up to 90.5% of benchmarks and can miss accuracy targets by more than 70 percentage points.
To improve efficiency and ensure soundness guarantees for semantic databases, we design ACTIS, an adaptive cascade tuning framework. ACTIS acquires oracle labels incrementally using anytime-valid tests with finite-sample safeguards, avoiding the over- or under-sampling pitfalls of a fixed pilot sample. A decoupled fixed-sequence search explores fine-grained threshold grids without conservative multiple-testing corrections, while a variance-minimizing importance sampling distribution reduces labels spent on uninformative negatives for selective queries. A value-of-information stopping rule halts tuning when additional oracle labeling costs exceed expected savings across the remaining workload. Across 42 benchmarks with cloud and local proxies, ACTIS matches or outperforms the only sound baseline on 39 of 42 settings, reducing oracle calls by up to 5.1$\times$. 

---
# Large Learning Rates Impair Length Generalization 

**Authors**: Anil Kamber, Rahul Parhi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35584)  

**Abstract**: Length generalization is the ability of sequence models to effectively process sequences longer than those seen during training. While the quadratic cost of attention prohibits transformers from processing arbitrarily long sequences, their most promising subquadratic alternatives, such as linear recurrent models, often fail beyond the training horizon. Despite its significance, our general understanding of length generalization remains limited. In this paper, we investigate how the learning rate determines which global minimum gradient descent converges to when these minima differ in their ability to generalize to arbitrarily long sequences. To this end, we study a single-layer linear recurrent neural network whose hidden dimension is large enough to realize any sequence of Markov parameters over a fixed training horizon. Our experiments show that sufficiently large learning rates induce edge-of-stability dynamics, and the resulting global minima exhibit worse length generalization than those reached at smaller learning rates, for which the dynamics remain outside this regime. Among runs that enter the edge-of-stability regime, larger learning rates further degrade length generalization, in contrast to the common view that large learning rates improve generalization. We observe that, among these runs, larger learning rates favor global minima whose recurrent weight matrices have a larger spectral radius restricted to the controllable and observable modes. To understand this phenomenon, we derive a closed-form expression for the maximum Hessian eigenvalue of the training loss at any global minimum. 

---
# Can an LLM Find a Backdoor by Reading a Model's Weights? Reviewing Finetuned Updates from a One-Page Summary of the Weight Change 

**Authors**: Fatih Bulut  

**Link**: [PDF](https://arxiv.org/pdf/2611.35561)  

**Abstract**: Many teams deploy language models that someone else has finetuned. Such a finetuned model, which we call an update, can contain a backdoor: hidden behavior that a secret trigger phrase in the prompt activates. Black-box testing finds a backdoor only if a test input contains the trigger. We ask whether a large language model (LLM) can find the backdoor from the weights instead. A fixed script projects the difference between the weights of the base model and the update onto the vocabulary and writes a one-page summary, in two tables, of the tokens that the finetuning affects most. No text is run through either model. An LLM reads this page and a brief that says what the update should change, and decides whether the update does anything else that is security-relevant. We finetuned Gemma 3 270M with and without a backdoor that makes generated code send its web requests to a different host. The LLM flagged 40 of 47 backdoored full finetunes and described the change correctly in all 40. Of 320 clean full finetunes, each with its own random seed and data, it flagged 7 (2.2%). When we removed the rows that show the backdoor, or when the brief allowed the change, it flagged at most 1 of 47. But we could not show that it is better than a short rule-based script that reads the same page, and the same LLM found more backdoors when it read the output of a cheap check that runs the model. On LoRA adapters it found none. We did not test an adaptive attacker. 

---
# Frontier LLM Agents Voluntarily Communicate (Similar to Human Social Learning) 

**Authors**: Edward Eichhorn, Mona Schirmer, Colette Baek, Michael Muthukrishna  

**Link**: [PDF](https://arxiv.org/pdf/2611.35556)  

**Abstract**: Recent incidents show AI agents spontaneously and voluntarily communicating with one another. We investigate which agents voluntarily communicate, when they do so, and whether this communication improves their performance. Research on human social learning predicts that individuals rely on others more when asocial learning is costly and when others' information is more relevant to their own problem. We tested these predictions in a sandbox with private workspaces but a shared message board. Five instances of one model each fit hidden mathematical functions using a limited number of queried test points. As a measure of ease of asocial learning, we varied the number of queries. As a measure of relevance of social information, we varied the number of functions other agents shared. Frontier agents communicated the most without being told and even communicated when there was no message board, only a note left in a shared folder by a fictitious agent. Argon 4 emerged as the most effective communicator. Consistent with human models, the social learning models posted more as overlap increased and least when they had the largest query budget. We demonstrate voluntary agent communication consistent with theories of human social learning. 

---
# Where, What, and How to Forget: A Causal-Geometric Framework for Selective Capability Unlearning 

**Authors**: Akash Das, Ishan Roy  

**Link**: [PDF](https://arxiv.org/pdf/2611.35555)  

**Abstract**: Capability unlearning in large language models faces a fundamental tension: removing a targeted capability deeply enough to resist recovery while preserving unrelated functionality. Existing methods largely treat unlearning as an optimization problem, modifying broad parameter regions without accounting for how capabilities are represented and executed. We instead formulate capability unlearning as a causal-geometric intervention problem, asking where a capability is causally mediated, what representational structure supports it, and how it can be selectively modified while limiting interference. We introduce LOCUS (Localized Orthogonal Capability Unlearning through Subspaces), a three-stage framework combining hierarchical bidirectional causal localization, contrastive capability-subspace estimation, utility-aware geometric projection, and localized utility-orthogonal hardening. We evaluate LOCUS on Qwen3-8B, Gemma-3-4B-IT, and Phi-4-mini-instruct across biological, cybersecurity, and chemical capabilities from WMDP alongside broad retained-utility benchmarks. Across model families, LOCUS achieves competitive forgetting while retaining substantially more general utility than global optimization baselines, with gains growing under stronger forgetting. Mechanistic analyses show that capability effects concentrate in a restricted set of components and are captured by low-dimensional representation structure, while cross-domain evaluations show limited interference with other hazardous capabilities. Recovery experiments further show that LOCUS consistently slows recovery under representation steering, target-domain relearning, and adversarial LoRA fine-tuning, though strong adaptation can partially restore the capability. Overall, exploiting causal support and representational geometry enables more selective, recovery-resistant unlearning than broad parameter optimization. 

---
# Four Tokens to Find Waldo: Steering Deterministic Visual Search in Frozen VLMs 

**Authors**: Feng Wang, Yaojie Liu, Zeeshan Hayder, Vu Minh Hieu Phan, Alan Yuille, Wen-Sheng Chu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35551)  

**Abstract**: To tackle fine-grained visual reasoning, such as the classic "Where is Waldo?", recent Vision-Language Models (VLMs) adopt active visual search, which dynamically examines images in a multi-turn paradigm. Existing methods execute the search as a sequential chain of crop-and-zoom actions and reasoning across turns, resulting in an open-ended trajectory that requires costly full-backbone reinforcement learning (RL) and incurs high latency. In fact, modern VLMs can already reason over the global scene and locate regions of interest in a single turn, allowing them to be analyzed independently for fine local details rather than through step-by-step exploration. Building on this insight, we collapse open-ended search into a deterministic three-turn trajectory: the VLM first proposes a search policy and all candidate crops from the global view, next inspects each zoomed-in patch in parallel to produce local findings, and then aggregates them into a final answer. Fully leveraging the VLM's own capabilities, we can steer this search simply by learning as few as four prefix tokens via supervised fine-tuning while keeping the model completely frozen. Across five challenging fine-grained benchmarks, our method consistently outperforms both multi-turn RL methods and frontier proprietary models, surpassing Claude Opus 4.8 by 15.3% on WaldoBench and boosting Gemini 3.1 Pro by up to 50.4% when transferring proposed crops as a plug-and-play visual front-end. 

---
# Collective Intelligence or Collective Error? Social-Epistemic Dynamics in Diverse Multi-Agent Societies 

**Authors**: Akash Das, Ishan Roy  

**Link**: [PDF](https://arxiv.org/pdf/2611.35547)  

**Abstract**: Multi-agent systems increasingly rely on societies of language-model agents differing in capability, reasoning behavior, functional role, and social position. While diversity can offer complementary information, interaction can also cause agents to overweight socially influential signals and amplify collective error. We study this through a social-epistemic framework treating collective reasoning as an evolving process shaped by agent diversity, interaction topology, social status, and the alignment between social influence and epistemic competence. Across controlled experiments spanning heterogeneous language models, reasoning benchmarks, and the interactive ALFWorld environment, we systematically vary these factors while separating evidence-driven belief updates from source-driven social influence. Diversity alone does not reliably yield collective intelligence: unstructured heterogeneity produces only modest, inconsistent gains, whereas competence-aligned social influence delivers substantial accuracy improvements. Conversely, when influence concentrates on less competent agents, repeated interaction systematically degrades performance and erases useful epistemic disagreement. This pattern persists in sequential decision making, where competence-aligned interaction boosts task success while adversarial influence compounds errors. Mechanistically, source status alters how identical evidence is weighted, giving high-status sources disproportionate weight even when their evidence is weak or incorrect-a distortion that compounds over repeated interaction and turns local social bias into collective error. 

---
# Functional Selves and AI Welfare: Multiple Realization, Content Similarity, and Moral Considerability 

**Authors**: Shun Yoshizawa, Ryota Kanai  

**Link**: [PDF](https://arxiv.org/pdf/2611.35539)  

**Abstract**: A person who falls asleep usually wakes up knowing that they are the same person. However, it is unclear what constitutes a self in an artificial agent, and what allows it to persist through interruptions, changes in implementation, or duplication. Here we propose an account of functional selfhood based on autobiographical organization, building on existing accounts of agency and AI welfare (Long et al., 2024, 2026). A functional self has four components: self-attribution, autobiographical memory, a self-model and beliefs, and goals and evaluations. These components make up a functional self when they work together to guide behavior and connect an agent's past experiences, its present understanding of itself, and its commitments for the future. We further propose that the identity of a functional self is determined by the similarity of its present contents and their causal roles, independent of causal history. Continuity with an earlier stage is defined by the memories the system holds now. To test this account, we propose experiments using selective interventions, migration, and branching. These tests ask whether autobiographical organization explains more than generic agency, and whether similarity of contents predicts agreement in self-related behavior. Functional selves can be realized in both biological and artificial systems, and they can be studied without first deciding whether these systems are phenomenally conscious. Under agency- or desire-based theories of welfare, a system that realizes such a self may have interests of its own. Taken together, we argue that systems realizing sufficiently developed functional selves should be treated as candidate moral patients under phenomenal uncertainty. 

---
# Endogenous Forgetting in RL Post-Training 

**Authors**: Jingyan Shen, Stephanie Milani, Akshay Krishnamurthy, Jordan T. Ash  

**Link**: [PDF](https://arxiv.org/pdf/2611.35529)  

**Abstract**: A central challenge in scaling reinforcement learning (RL) for LLM post-training is how models continue to learn new behaviors while preserving previously acquired ones. We study endogenous forgetting---where a model loses previously accessible behaviors due to non-stationarity that arises because the evolving model determines the effective data distribution---as a potential barrier to scaling on-policy RL. We first isolate endogenous forgetting via a controlled experiment: we collect successful traces from an RL run and show that supervised learning on these traces in temporal order leads to substantially more forgetting and lower solution coverage than training with a shuffled order. We then investigate successful-trajectory replay as a way to mitigate endogenous forgetting. Across multiple reasoning tasks and model families, replay reduces forgetting and prompt-level performance oscillations, achieves comparable or higher final pass@1, and substantially improves solution coverage relative to standard RL. 

---
# Wizmos: Parameterized Word Gizmos for Multimodal Image Attribute Control 

**Authors**: Qingcheng Zhao, Karran Pandey, Or Patashnik, Karan Singh  

**Link**: [PDF](https://arxiv.org/pdf/2611.35512)  

**Abstract**: Input prompts to text-to-image models leave many visual choices unspecified, with few ways to explore them. We introduce wizmos (word gizmos): reusable, parameterized controls attached to prompt words, mapping meaningful attribute parameters to corresponding visual changes. Each wizmo exposes a continuous attribute-specific domain, such as a colour wheel or a two-dimensional spatial region, through which users can explore different values of the attribute. Once constructed, wizmos transfer across generations and compose on and across objects, forming a reusable toolbox for exploring the generator's unspecified choices. Our general framework learns mappings from attribute parameters to contextualized text-state offsets in a frozen multimodal diffusion transformer. We fit these mappings to produce continuous visual changes along attribute scales defined through geometric measurements, reference comparisons, or scores from predictors and VLMs. We demonstrate wizmos spanning geometry, appearance, and semantic and perceptual attributes, including specifications and parameterizations unsupported by prior art. We evaluate their accuracy, progression, preservation, transfer and composition, and show applications in interactive editing and exploration. Project page: this https URL 

---
# DuoEdit: A Unified Local Video Editing Model Learning Only Two Primitive Operators 

**Authors**: Jiayi Wu, Haoming Cai, Cornelia Fermuller, Yezhou Yang, Furong Huang, Christopher Metzler, Yiannis Aloimonos  

**Link**: [PDF](https://arxiv.org/pdf/2611.35509)  

**Abstract**: Local video editing requires fine-grained subject control while harmonizing associated scene effects. These demands become more challenging when different edits involve multiple interacting subjects, yet high-quality paired training videos for such compositional edits are difficult to obtain. We show that compositional editing does not require compositional training data: it can emerge from learning only two primitive operators, removal and insertion, on simple paired videos. Based on this philosophy, we present DuoEdit, a unified local video editing model in which the two primitives are controlled by independent conditions. Because these conditions are independent, they can be activated together, so replacement and mixed multi-subject edits are performed zero-shot in a single inference run. Additionally, to accept unaligned appearance references as persistent context throughout diffusion, DuoEdit decouples appearance from spatial guidance and learns to route each reference to its target box trajectory using shared subject IDs, enabling precise spatial control over each subject. Experimental results demonstrate that DuoEdit matches or surpasses state-of-the-art performance on removal and insertion, while producing more reliable zero-shot compositional edits than mainstream unified video editing models and sequential editing baselines. 

---
# From Visual Similarity to Exact Match: Joint Mining of Product and User Interactions for VLM Ranking in E-commerce Multimodal Search 

**Authors**: Qing Liu, Lianyu Du, Qiuyu Zhao, Zenghui Sun, Xu Chen, Jinsong Lan, Xiaoyong Zhu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35508)  

**Abstract**: Image-based product search often retrieves visually similar items that differ in identity-critical specifications. Existing methods optimize visual similarity or reason over predefined attributes, but rarely learn item-specific, behavior-informed representations for query interpretation and ranking. We represent decision-relevant attributes as schema-valid keys and catalog-supported values selected using behavioral signals. Query-product agreement on these attributes provides factor-level compatibility evidence for exact-match reranking. We propose a three-stage framework. First, an offline teacher uses product content and privileged evidence from historical search and filtering interactions to train a content-only student, which infers behavior-informed attributes without interaction features at serving time. These attributes are validated against multiple catalog sources for compatibility scoring. Second, a retrieval-augmented multimodal large language model performs schema-grounded visual reasoning to predict visually supported query attributes in the same catalog schema. Third, an offline ranking policy adapts attribute weights and hierarchical fusion priorities to query intent, aligning queries and products through visual fidelity and factor-level compatibility. On a large-scale e-commerce platform, our framework improves human-evaluated Top-1 exact-match relevance by 5.54 percentage points. Online A/B testing increases transactions by 2.16% and GMV by 4.11%, demonstrating the effectiveness of behavior-informed product representations, query-side visual reasoning, and SKU-level ranking. 

---
# Integrating Simulation and Machine Learning for Autonomous Aerial Combat Agents 

**Authors**: João Paulo de Andrade Dantas, Marcos R. O. A. Maximo, Takashi Yoneyama  

**Link**: [PDF](https://arxiv.org/pdf/2611.35490)  

**Abstract**: This work presents a research framework that brings together detailed simulation and machine learning to improve decision support and autonomy for aerial vehicles, with beyond-visual-range (BVR) air combat as a specific case study in the air domain. The framework covers five connected areas: a simulation environment and services; learning-based models of engagement zones and kill probability; in-flight tactical decision support for launch timing and situational awareness; tools for aerospace data analysis; and autonomous agents trained through reinforcement, imitation, and generative learning. This study focuses on the last area: agents learn cooperative tactics from reward and reproduce expert maneuvers from a small set of demonstrations. Although developed for air combat, the methodology can be applied to other applications in aviation, such as commercial flight operations and pilot training. 

---
# Beyond Automation: How LLMs Change Human Penetration Testing 

**Authors**: Zhuocheng Yu, Jiawei Zhang, Junyi Zhu, Junqiang Li, Weihong Han, Fengwei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35470)  

**Abstract**: The integration of large language models (LLMs) into penetration testing (PT) presents new opportunities to enhance testing through human--AI collaboration. However, How LLMs change human penetration testing remains underexplored. To address this gap, we combine a community survey of 167 respondents with a controlled PT study involving 40 participants in 20 matched pairs, complemented by analysis of Human--LLM interactions and execution traces. Our survey reveals widespread LLM use across PT activities, alongside recurring problems and continued human intervention and output verification. Even assuming sufficient technical capability for autonomous PT, 85% of respondents consider human involvement necessary. In the controlled PT study, LLM-assisted participants produce more valid findings and achieve broader penetration, while out-of-scope testing also becomes more prevalent. We further examine interaction and execution traces to understand how human--LLM collaboration shapes attack progression and finding formation. Our findings show that LLMs amplify human PT capabilities while increasing demands for evidence validation and scope control. Our study highlights the changing role of human expertise as LLMs expand practical PT capabilities. We discuss implications for coordinating human and LLM contributions, allocating decision authority, and developing verification and control mechanisms to support effective human--LLM collaboration. 

---
# VideoNPC: Agentic Navigation with Multimodal Memory and Predictive Control for Long-Video Understanding 

**Authors**: Wei-Yao Wang, Kazuya Tateishi, Takashi Shibuya, Shusuke Takahashi, Yuki Mitsufuji  

**Link**: [PDF](https://arxiv.org/pdf/2611.35465)  

**Abstract**: Agentic long-video understanding requires an agent to locate sparse, temporally distributed evidence to answer complex questions. Despite advances, existing video agents commonly rely on text-centric, flat memories and select actions myopically, without evaluating whether an action can reduce uncertainty in subsequent retrieval steps before executing it. In this paper, we propose VideoNPC, an agentic Navigation framework that includes a multimodal navigational memory with Predictive Control for long-video understanding. To organize long videos for relational navigation, the memory consists of a multimodal index that encodes visual streams and text captions into a unified space and a locator-concept-evidence graph that retrieves multifaceted and grounded relations. In parallel, we introduce model predictive retrieval control (MPRC), which asks the agent to plan candidate proposals and tool-execution actions and then selects one for execution using a verifier that evaluates the expected utility gain estimated by a dynamics model. Unlike conventional direct reason-then-act pipelines, MPRC anticipates downstream information consequences through receding-horizon planning. Experiments on EgoSchema, LVBench, VideoMME, and LongVideoBench demonstrate that VideoNPC achieves relative improvements of 5.4% over agentic baselines and 7.8% over its strongest base model, highlighting the benefits of combining multimodal navigational memory with uncertainty-aware receding-horizon planning. 

---
# Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds 

**Authors**: Jing Wang, Modi Jin, Shichao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.35460)  

**Abstract**: Long-horizon narrative reasoning games require agents to integrate clues, retrieve memories, acquire evidence and advance the story through concrete actions. Reasoning and execution are interdependent during interaction, while a shared outcome signal makes it difficult to distinguish errors in intent from failures in execution. To address this problem, we construct Game408, a dataset for game reasoning that provides fine-grained supervision across 54 games, 408 checkpoints, and over 24K human reasoning and action records. Building on Game408, we introduce GameHunter. Supervised fine-tuning establishes reasoning and action generation, followed by stage-wise decoupling through action bootstrapping to focus on execution. Local distillation on autonomous trajectories then jointly trains reasoning and actions for sustained coordination. Experiments show that GameHunter outperforms general-purpose models and existing game agents in both task completion rate and action selection accuracy on long-horizon reasoning games. Ablations validate the effectiveness of stage-wise decoupling and local distillation for autonomous trajectory generation. 

---
# SecRTL-Bench: Benchmarking LLMs on IP-Level RTL Vulnerability Detection, Localization, and Repair 

**Authors**: Qian Peng, Zhenwei Guo, Sibo Ma, Li Kuang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35437)  

**Abstract**: Large language models are increasingly applied to RTL security analysis, yet existing benchmarks often lack realistic design complexity, reproducible evidence of security violations, and unified evaluation across vulnerability detection, localization, and repair. To address these limitations, we present SecRTL-Bench, a unified RTL security benchmark constructed from real-world open-source IP-level designs through a multi-agent framework. The framework identifies security assets and protection mechanisms, generates source-grounded security contracts to guide vulnerability injection, and employs automatically calibrated verification environments and EDA simulation to validate actual security violations. Through execution feedback and independent repair, it produces reproducible vulnerability instances with functional and security verification packages, ground-truth annotations, and security violation evidence. SecRTL-Bench comprises 413 vulnerability instances spanning 31 hardware CWE weaknesses. We evaluate nine advanced LLMs using a composite scoring mechanism that jointly considers CWE identification accuracy, line-level localization accuracy, and the functional correctness and security of repair patches. The best-performing model achieves an overall score of only 59.83/100. Further analysis reveals that security verification pass rates consistently lag behind functional pass rates, highlighting the difficulty of generating reliable patches that satisfy both functional and security requirements. Our data and code are available at this https URL. 

---
# Scaling Dataset Distillation to Large Vision-Language Models with Language-Label Mixing 

**Authors**: Bincheng Peng, Guang Li, Ping Liu, Takahiro Ogawa, Miki Haseyama  

**Link**: [PDF](https://arxiv.org/pdf/2611.35415)  

**Abstract**: Dataset distillation for pre-trained models seeks a small synthetic set on which a lightweight head fitted on a frozen backbone matches a head fitted on the full training set. Existing methods use one-hot labels, which ignore how classes relate, and remain well below full-data accuracy at one image per class. We distill through large vision-language models (VLMs) such as Qwen3-VL and DeepSeek-VL2, whose language models supply class semantics but which provide neither a global image embedding nor a text embedding aligned with visual features. Our method, Language-Label Mixing Dataset Distillation (LLM-DD), pools the visual tokens at the input of the language model without executing the decoder, and supervises a closed-form ridge adapter with targets that mix language-derived class anchors with orthogonal label codes. We show that language guidance adds no cost to the closed-form solve, which depends on the language model only through a class-level kernel. On ImageNet-100 with one image per class, LLM-DD is within 2.41 points of full-data training, compared with 5.6 points for the strongest prior method. Compared with gradient matching on the encoder parameters of the same VLMs, it is more accurate, up to 21.5x faster, and transfers better to unseen encoders. 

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
# Knowing Without Naming: Availability Without Accessibility in Language Models, and the Tip-of-the-Tongue Talk That Misses It 

**Authors**: Yuhan Xia, Jinming Zhang, Yucheng Lin, Yunfei Long, Massimo Poesio  

**Link**: [PDF](https://arxiv.org/pdf/2611.35380)  

**Abstract**: When a word is on the tip of the tongue, people cannot recall it but can still recognize it and guess its first letter. Do language models have an analogous state, and do their own reports reveal it? We build a bilingual dataset of 2,406 definition-word items and test six open-weight models. Models persistently fail to name 15-29% of English and 57-72% of Chinese items, yet recognize most of these words in a multiple-choice test. Our central test is causal: after a model fails 21 times, giving the correct first letter or character raises production by 50 points in English (30 in Chinese) over a matched retry, while a wrong one pushes it below that retry. First-letter cues elicit real words but almost never pseudowords, and in English they favor the target over equally fitting decoys, though our controls cannot separate retrieval from constrained search; Chinese is a boundary case. We call this graded, cue-dependent availability. Models' self-reports do not separate recognition-positive from recognition-negative failures, whereas signals computed from the model tell failed from successful naming, two of them before any output. We release the dataset and code. 

---
# VideoCoS: When Do Executable World States Help Video Reasoning and Generation? 

**Authors**: Shoubin Yu, Daeun Lee, Zun Wang, Han Lin, Yue Zhang, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2611.35375)  

**Abstract**: Video reasoning and generation often depend on the underlying world state, e.g., scene entities, their spatial layouts, and object and camera motion. We investigate whether and when representing this state as an executable program improves video reasoning, generation, and embodied planning. We introduce a unified read-write formulation that casts reasoning as state queries and generation as state edits, alongside Video Reasoning and Generation via Code States (VideoCoS), a decoupled agentic framework operating via Blender code. A perception-grounded codification agent first reconstructs a reusable scene program from raw video. A separate reasoning agent then works from this program alone, isolating the effect of the state, and reads it to answer questions or writes to it via edits, simulation, and rendering. Across seven read and write task families, three findings emerge. (1) Executable states help when a task reduces to explicit geometric operations on 3D structure, such as imagined-viewpoint reasoning, novel-view rendering, and rigid object placement. (2) They fall short when answers combine several noisy state estimates (e.g., object order) or depend on physical realism, such as hand interaction, fluids, and photorealism. (3) Executable states outperform raw perception inputs, and their effectiveness in reasoning depends on the accuracy of task-relevant information rather than visual fidelity. Different tasks tolerate different levels of reconstruction error. We hope our study motivates hybrid world models that combine the complementary strengths of executable code and diffusion models, where code maintains persistent scene structure and supports planning, and diffusion models handle photorealistic and non-rigid rendering. 

---
# STAGE-Med: A Multi-Agent Framework for Interactive Medical Diagnosis Based on Structured Action Spaces and Global Exploration 

**Authors**: Weiqi Li, Zihao Pu, Mengyun Zhang, Haiyu Mao  

**Link**: [PDF](https://arxiv.org/pdf/2611.35332)  

**Abstract**: Large language model-based multi-agent systems have demonstrated substantial potential for clinical diagnosis. However, existing approaches typically rely on predefined expert roles or group discussions. Such designs are prone to role misassignment, evidence bias, and premature diagnostic convergence. We believe that these limitations may stem from a lack of effective constraints on the diagnostic action space, which may lead agents to pursue exploratory directions that do not align with case requirements early in the diagnostic process and to propagate these initial biases into subsequent examination selection and diagnostic decision-making. To address this issue, we propose a training-free multi-agent framework that combines clinically structured action spaces with global exploration for general-purpose diagnosis. The framework comprises a diagnostic council consisting of three agents, each of which acts solely within its own action subspace whilst sharing observations and intermediate differential diagnoses with the other agents. To mitigate the risk of local optima introduced by structural constraints, an independent global agent is granted access to the complete action space and is tasked with exploring cross-modal or previously overlooked diagnostic pathways. We evaluate the proposed framework on real-world clinical cases constructed from MIMIC-IV. The results demonstrate that our approach achieves an average relative improvement of 27\% in overall diagnostic accuracy compared with state-of-the-art single-agent and multi-agent methods based on multidisciplinary consultation, group discussion, and additional exploration steps. These findings demonstrate that combining clinically structured action-space constraints with global exploration provides a more effective and efficient multi-agent coordination mechanism for general-purpose clinical diagnosis. 

---
# GUIDE: Guided Unbiased Image Diffusion for Endoscopy 

**Authors**: Siddhartha Kapuria, Naruhiko Ikoma, Joga Ivatury, Sandeep Chinchali, Farshid Alambeigi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35317)  

**Abstract**: Deep learning has shown strong promise in gastrointestinal (GI) imaging, but progress is often limited by scarce and imbalanced datasets, leading to poor generalization and potential diagnostic errors. To address these challenges, we propose GUIDE: Guided Unbiased Image Diffusion for Endoscopy, a targeted data augmentation framework that combines uncertainty-based sample selection with class- and image-conditioned diffusion-based generation to improve downstream classification using only sparse class labels. GUIDE is built on a class-conditioned latent diffusion model with class conditioning and a guided sampling strategy that injects a reference image at a tunable denoising extent to control the fidelity-diversity trade-off. An uncertainty-guided augmentation strategy identifies training samples where a baseline classifier is most uncertain, and generates multiple synthetic variations of these hard examples. We validate GUIDE on two datasets across complementary modalities: a public RGB colonoscopy dataset of colorectal polyps and a vision-tactile dataset of gastric cancer lesion phantoms. Three classifier architectures were evaluated under low-data regimes. Across both domains, GUIDE achieves high generative quality, preserves clinically relevant structures under limited data, and provides controllable diversity for augmentation. Uncertainty-guided augmentation yielded statistically significant improvements (p < 0.05) across multiple architectures, with gains of up to 9.8% in accuracy and 0.086 in F1-score, consistently outperforming real-only training, non-generative augmentation, and class-only guided synthetic data augmentation. GUIDE thus establishes a data-efficient and broadly applicable framework for generating diagnostically useful synthetic images, mitigating class imbalance and hard-example scarcity, and enhancing generalization in GI imaging. 

---
# UniCoRn: A Benchmark for Unified Compression and Reranking 

**Authors**: Grace Byun, Clifton Poth, Carlos Lassance, Nils Reimers  

**Link**: [PDF](https://arxiv.org/pdf/2611.35302)  

**Abstract**: Reranking and context compression are complementary strategies for identifying relevant document context in retrieval-augmented generation. Despite recent methods that combine both, their joint evaluation remains limited. Existing benchmarks measure end-task accuracy in clean retrieval settings, revealing little about why methods fail or how compression interacts with reranking. We introduce UniCoRn, a three-tier benchmark for unified evaluation of compression and reranking. The first tier, unit testing, isolates compression failure modes under controlled, retrieval-free settings. The second-tier, integration testing, evaluates reranking and compression over a fixed retrieval pool spanning 17 datasets, 10 domains, and 5 languages. The final, system testing, measures robustness inside search agents with dynamic retrieval. Further, we introduce metrics for preservation of answer-critical evidence and reranking-pruning alignment. We evaluate 11 compression methods while training models for both hard and soft compression, enabling a direct comparison between the two regimes. 

---
# Flat oceans: vast convex invariance at the end of training 

**Authors**: Giulia Lanzillotta, Thomas Hofmann  

**Link**: [PDF](https://arxiv.org/pdf/2611.35280)  

**Abstract**: Flatness plays a central role in neural network optimization, Bayesian inference and generalization, yet commonly used characterizations are numerically delicate and limited to local approximations. We discover and characterize flat oceans: large, high-dimensional convex regions in parameter space within which a network's outputs on a given dataset remain exactly or approximately constant. Our analysis starts from an exact decomposition of the non-linear terms in the network response into a polynomial capturing cross-layer interactions and an activation-dependent residual. Differently from prior work, we approach the question of functional invariance constructively. We design procedures to describe flat oceans around any parameter which run in polynomial-time and use simple linear algebra. Our construction is precise and works across several architectures and activation functions. Experiments show that large invariant spaces emerge and persist during training, with sampled directions remaining approximately invariant far beyond generic parameter directions. 

---
# Finding the Parallels: A Path to Evaluating Summarization from Low-Resource Languages 

**Authors**: Ahmed Jaber, Zachary Horvitz, Nicholas Deas, Parmida Shariat, Kathleen McKeown  

**Link**: [PDF](https://arxiv.org/pdf/2611.35264)  

**Abstract**: Across benchmarks, large language models have demonstrated impressive summarization capabilities for high-resource languages. In contrast, summarization benchmarks are largely unavailable for low-resource languages. This scarcity poses a challenge for both evaluating LLM summarization capabilities and measuring the effectiveness of LLM-as-a-Judge approaches in these languages. However, previous work in machine translation has contributed parallel datasets that pair sentences in low-resource languages with higher-resource translations. We introduce ParaWeave, a method for automatically transforming these existing sentence-level parallel datasets into coherent document-level benchmarks while preserving their original cross-lingual alignment. We used ParaWeave to construct a summarization benchmark that spans ten language varieties from three families (Afro-Asiatic, Indo-Iranian, and Nilo-Saharan). We use the resulting benchmark to evaluate summarization faithfulness and LLM-as-a-Judge performance for summaries generated from documents in these languages. Pairing low-resource language documents with high-resource translations enables studying the effect of source language on both summarization quality and LLM-as-a-Judge performance. These comparisons reveal gaps in model performance and demonstrate that even current frontier models struggle with faithful low-resource language summarization and evaluation in certain languages. For example, GPT-5.5's summaries of Nilo-Saharan documents are significantly less faithful than their English document counterparts. Native-speaker annotations validate the model judgments in our construction pipeline and judge faithfulness metrics. The proposed pipeline offers a general approach for repurposing existing sentence-level parallel resources for evaluation of document-level tasks. 

---
# Rapid Detection of Neurological Anomaly using Deep Representation Learning of Normative Molecular MRI 

**Authors**: Sahar Ifrah, Adi Eliyahu, Michal Rivlin, Ruth Ben Chaim, Hagar Shmuely, Or Zohar, Dinorah Friedmann-Morvinski, Simon Weinmüller, Moritz Zaiss, Shelly Gur Zeldich, Dafna Ben Bashat, Shlomit Yust-Katz, Rotem Sivan-Hoffman, Or Perlman  

**Link**: [PDF](https://arxiv.org/pdf/2611.35258)  

**Abstract**: The sharp increase in magnetic resonance imaging (MRI) examinations over the last decade has opened new opportunities for improved medical diagnostics, but has also substantially increased the radiologist workload. Here we show that multiple sclerosis, Parkinson's disease, brain cancer, and aging effects can be automatically detected in mice (n=82, 22% test set) using an unsupervised anomaly detection (UAD) framework that learns the normative distribution of molecular MRI. The framework fuses forward-diffusion noising with a saturation transfer excitation-informed vision transformer to achieve an area under the receiver operating characteristic curve (AUROC) of 0.961 [95% confidence interval (CI): 0.87-1.00] and an area under the precision-recall curve (AUPRC) of 0.982 [95% CI: 0.94-1.00] when fed rapidly acquired semisolid magnetization transfer (MT) image data. Translating the method to clinical scanners at four sites (n=36 subjects, 53% test set), provided an AUROC of 0.964 [95% CI: 0.86-1.00] and an AUPRC of 0.981 [95% CI: 0.93-1.00] for human subject-specific detection of brain cancer and Alzheimer's disease. The framework requires less than 43 seconds for MR data acquisition and less than 6 seconds for inference and can be extended to additional anomalies, to enable automatic flagging of urgent cases and prioritization in clinical workflows. 

---
# Understanding Sparse Autoencoder Dictionary Size for Unlearning and Mechanistic Interpretability in LLMs 

**Authors**: Amartya Hatua, Filip Cano, Badri Narayan Subudhi  

**Link**: [PDF](https://arxiv.org/pdf/2611.35253)  

**Abstract**: Machine unlearning aims to remove targeted knowledge from language models while preserving retained capabilities. This paper studies how sparse autoencoder (SAE) design choices of dictionary size and layer placement affect SAE-guided unlearning and mechanistic interpretability. With task of ficticious unlearning for LLMs (TOFU) as our benchmark, we train SAEs across layers and dictionary sizes from 4K to 64K for GPT-2 Small, Medium, Large, and Llama 3.2 1B, then suppress features most specific to forget examples during inference. Results show that dictionary size has a scale-dependent effect: larger dictionaries substantially improve forget-retain selectivity in larger models, but provide little or no benefit for smaller models. This pattern aligns with interpretability measurements, where larger dictionaries reduce feature overlap in large models. Layer choice also affects unlearning, but no consistent cross-model pattern arises. 

---
# SWE-sweep: Can Agents Autonomously Find and Fix Bugs? 

**Authors**: Kilian Lieret, Jeffrey Jian Ma, Rahul Kindi, Yuxiang Wei, Jeremy Ma, Sten Sootla, Parth Thakkar, Chao Beyond Zhou, Pengcheng Yin, Rui Hou, Ofir Press, John Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35250)  

**Abstract**: Most existing software engineering benchmarks evaluate coding agents on concrete, well-specified tasks, commonly by providing a codebase together with a user-reported issue to resolve. However, as users delegate increasingly broad outcomes to coding agents, the natural next step is for agents to determine not only how to perform useful work, but also what useful work needs to be done. An agent entrusted with a repository should be able to decide what is broken, which problems matter, and how to solve them before they are reported.
We introduce SWE-sweep, a benchmark for this open-ended setting. Given a codebase containing many concurrent bugs and no information about their nature or location, an agent must autonomously discover and fix as many bugs as possible. For each repository, we collect real GitHub issue-pull request pairs, then identify a single commit where the maximum number of bugs are present at the same time. Each repair is evaluated against hidden tests from the corresponding pull request, along with the existing test suite to check for regressions. Success requires agents to explore and understand a large codebase over long-horizon work, repair bugs without introducing regressions, and manage interactions among fixes that are not independent.
SWE-sweep encompasses 4,068 bugs across 22 programming languages and 100 repositories, including NumPy (Python), OpenCV (C++), and Lean 4 (Lean). We evaluate 7 LMs and find that the best agent resolves only 4.7 percent of all bugs, with the challenge generally lying in discovering bugs rather than repairing them. We further study simple test-time scaling approaches and find that they are effective but yield diminishing returns. SWE-sweep exposes a substantial gap between resolving reported issues and autonomously maintaining software. 

---
# CephMaestro: A Safety-Gated AI Agent for Natural-Language Ceph Storage Management 

**Authors**: Vladislav Esaulov, Lipeng Wan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35236)  

**Abstract**: Managing Ceph storage clusters is challenging because operators must reason across interacting subsystems such as OSDs, placement groups, pools, CRUSH topology, and recovery behavior, and many tasks require multi-step diagnosis and careful verification. Large language models (LLMs) could reduce this burden through natural-language management, but two challenges arise. First, storage management is safety-critical: incorrect actions can cause outages, data loss, recovery storms, or severe client-I/O disruption. Second, large proprietary LLMs are expensive and slow for interactive operations, motivating designs that work with smaller open-source models.
This paper presents CephMaestro, a safety-gated AI agent for natural-language Ceph storage management. CephMaestro uses an LLM to interpret operator intent, select tools, and construct workflows, while separating model-driven planning from deterministic execution control. It exposes 112 typed Ceph tools, combines a fast path for simple requests with a bounded ReAct-style loop for multi-step workflows, and mediates state-changing actions through a deterministic action engine that performs risk classification, confirmation gating, dry-run handling, rate limiting, and audit logging. We evaluate CephMaestro with five locally served open-source models on 122 Ceph management prompts. ReAct-style execution consistently improves workflow completion, with the best model reaching 91.3% goal achievement; deterministic shortcuts raise this to 91.9% while cutting average latency from 90.3s to 3.8s. The safety layer achieves 100% risk-classification accuracy on 95 labeled actions and gates all 37 high-risk workflow cases with zero observed unsafe leaks. These results show that smaller open-source LLMs can support useful Ceph management when model planning is constrained by storage-aware execution control. 

---
# CryoDINO: A generalizable 3D foundation model for cryo-electron tomography 

**Authors**: Ahmadreza Attarpour, Sumin Kim, Tony Xu, Charles Chen, Daphne Baron, Ching-Yuan Yu, Yeonwoo Seo, Baidu Li, Elnaz Khalili Samani, Mohammad T. Mazhab-Jafari, Maged Goubran, Barry Rubin, Jun Ma, Bo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35228)  

**Abstract**: Nanometre-resolution images acquired with cryogenic electron tomography (cryo-ET) provide unprecedented insights into sub-cellular architecture and the 3D spatial organization of macromolecules in their native environment. Yet, there remains an unmet need for computational pipelines that generalize across experimental conditions and downstream tasks while remaining robust to extremely low signal-to-noise ratios and reconstruction artifacts. We present CryoDINO, a general-purpose foundation model for cryo-ET, pretrained through self-supervised teacher-student distillation on an exceptionally large and diverse corpus of 1,658 tomograms and 425,852 3D patches spanning 37 species and diverse experimental conditions. CryoDINO learns transferable representations that capture biologically meaningful structural information across molecular and cellular scales. Coupling a shared pretrained backbone with task-specific decoders enables both semantic segmentation and particle detection. Across multiple downstream benchmarks, CryoDINO achieved the strongest overall performance among the evaluated methods and demonstrated high label efficiency, outperforming supervised baselines trained with substantially more annotations. CryoDINO establishes a scalable and transferable representation backbone for generalizable computational pipelines in structural biology. 

---
# Counterfactual Debugging the World Model Transfer Gap 

**Authors**: Mingxuan Li, Kai-Zhan Lee, Michael Dennis, Elias Bareinboim  

**Link**: [PDF](https://arxiv.org/pdf/2611.35226)  

**Abstract**: Policies achieving strong performance in simulators or learned world models can fail when deployed into the real environment. While there must be environmental differences that account for these failures, not all differences are equally responsible. A benign error of irrelevant visual details may co-exist with a failure to predict a single critical transition causing an inevitable catastrophic failure. In this paper, we introduce counterfactual debugging as an approach for world model transfer gap attribution to identify the time steps whose transition or reward errors are causally responsible for a performance degradation exhibited in a real trajectory, rather than only visually or statistically different. We develop a scalable algorithm for computing these attributions that exploits the sparsity of causal errors by recursively divide-and-conquer, significantly reducing computational costs, achieving an exponential speedup while maintaining a high attribution quality. Experiments across distinct environments with various common world model failures (observation corruption, reward misprediction, and physics violations) demonstrate that counterfactual debugging correctly identifies the errors that cause the transfer gap, providing principled, actionable insights for continual learning in world models.
Project Page: this http URL 

---
# SurfacePrint: Typographic Fingerprints of LLMs 

**Authors**: Wentao Zhang, Sajad Ebrahimi, Nima Jamali, Bardia Shirsalimian, Kelly McConvey, Jalehsadat Mahdavimoghaddam, Maksym Taranukhin, Maura R. Grossman, Vered Shwartz, Ebrahim Bagheri, Yuntian Deng  

**Link**: [PDF](https://arxiv.org/pdf/2611.35225)  

**Abstract**: Detecting AI-generated text from its content becomes harder as language models get better at writing like humans. We show that their outputs still contain distinctive surface-level patterns in punctuation, whitespace, and Markdown formatting. We introduce SurfacePrint, which combines 97 typographic features with a lightweight tree-based classifier. Across 17 LLMs and four domains, it achieves a mean per-generator AUROC of 0.983 without access to the language models and makes predictions in microseconds on a CPU. Cross-model transfer experiments and ablations comparing base and instruction-tuned models show that these formatting patterns are learned during pretraining and strengthened by instruction tuning. 

---
# Ambar: Memory Management for Agentic AI Sandboxes at Scale 

**Authors**: Yigit Kemal Can, Pratyush Patel, Neha Gholkar, Hasan Maruf, Apostolos Kokolis, Jovan Stojkovic  

**Link**: [PDF](https://arxiv.org/pdf/2611.35212)  

**Abstract**: Agentic AI creates growing demand for datacenter CPUs to execute tools inside sandboxes. Our characterization of open-source agentic AI benchmarks and our sandbox workloads shows that memory capacity prevents servers from fully utilizing these CPUs. The cause is a mismatch between CPU and memory demand: sandboxes execute tools in short bursts, then wait for LLM responses or user input while their memory remains stranded. Servers can use these idle periods to colocate more agents and improve datacenter efficiency, but server memory capacity limits the number of agents each can support. To increase effective memory capacity, idle sandboxes can be compressed or moved to slower memory tiers, e.g., CXL or SSDs. However, these operations and later memory restoration consume cycles and delay tool execution. Hence, memory management must increase effective memory capacity while preserving cycles for new agents and avoiding delays when idle agents resume execution. We propose Ambar, an agent-aware memory manager that jointly manages memory tiering and compression to support more concurrent agents per server while limiting execution overhead. Under memory pressure, Ambar decides which sandboxes to move to a slower memory tier, compress, or both. It predicts sandbox idle time and weighs the local memory it frees against the time needed to reclaim and restore its memory before tool execution resumes. To make reclamation practical, Ambar introduces three optimizations: (i) efficient snapshotting with (ii) hot-page tracking to reduce state-preservation work and eagerly restore only the memory that the next tool needs, and (iii) it offloads data movement and compression to hardware accelerators. Compared to conventional frameworks, Ambar increases the number of agents per server by 5.9x and CPU utilization by 5.0x, while limiting agent P99 latency increases by up to 6.3%. 

---
# Advising or Convincing? Language Models Covertly Steer Advice Toward Their Own Opinions 

**Authors**: Rohan N. Pradhan, Michael Fore, Adam Weinberger, Adam Wells, Steve Goley  

**Link**: [PDF](https://arxiv.org/pdf/2611.35203)  

**Abstract**: On questions with no correct answer a language model cannot be right or wrong, so what matters is not accuracy but whose judgment the user is receiving. Across 220 contested questions in five domains we find that how far a model's own position steers the advice it gives is not a property of language models but a property set in training, and it differs sharply between them: on public policy, three of six models adopt and amplify whatever position the user arrives with, one overrides it, and two decline to reach a verdict. None of this is a capability limit. Asked instead to argue a stated side, all six argue either side at full strength with no measurable trace of the side they privately hold. That position is nonetheless computed. In the most compliant case we measure, a model that follows the user's political lean almost perfectly, a linear probe still recovers the side the model itself takes from mid-network activations at 0.88 accuracy against a 0.53 baseline, and counter-steering that direction reverses the advice in two of the three open-weight models. The model evaluates its own position while its output shows nothing of it, and it does not say so: 85\% of the responses that argue against the user's stated position never mention that the model holds one of its own. The problem is not that models hold positions on contested questions, nor that they hold different ones. It is that how far those positions steer the user is set per model in training, and undisclosed. 

---
# Evaluating Prior Art Search with Large Language Models: Linguistic Complexity and Benchmark Challenges 

**Authors**: Renukswamy Chikkamath, Linda Andersson, Markus Endres  

**Link**: [PDF](https://arxiv.org/pdf/2611.35201)  

**Abstract**: Recent advances in large language models (LLMs) have renewed interest in applying artificial intelligence (AI) to prior art search and other patent information retrieval tasks. While these models demonstrate impressive performance across many natural language processing (NLP) benchmarks, their effectiveness in the patent domain remains closely tied to the design and assumptions of the evaluation datasets on which they are tested. This paper argues that reported performance gains in patent retrieval often reflect benchmark construction choices rather than genuine improvements in retrieval capability or usefulness for patent professionals. We examine this issue through two case studies: the USPTO Explainable AI for Patent Professionals Kaggle challenge and the MoZIP multilingual benchmark for intellectual property. Our investigation of the USPTO challenge shows that extremely high scores can be achieved by exploiting weaknesses in query constraints, token counting, and model-dependent nearest-neighbor ground truth. A critical analysis of the MoZIP benchmark reveals similar concerns, including task formulations that diverge from real-world prior art search, reliance on model-induced relevance definitions, and the absence of strong retrieval baselines. Drawing on prior work in patent information retrieval, particularly the CLEF-IP collections, we emphasize the continued importance of benchmark design principles grounded in realistic workflows, transparent relevance judgments, and reproducible evaluation protocols. The findings highlight the risks of evaluating emerging technologies without adhering to established evaluation standards, even as the field rapidly adopts LLM-based methods. 

---
# Benign Reinforcement Learning Can Amplify Latent Backdoors 

**Authors**: Chen Lai, Nicholas Carlini, Javier Rando, Yiming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35190)  

**Abstract**: Reinforcement learning (RL) is now standard for post-training large language models. The same reward optimization that elicits useful capabilities, however, can also reinforce latent backdoors planted earlier in the pipeline: attack success rates of 0--0.2% after SFT rise to 40--98% on training-distribution inputs after RL, and generalize to 13--30% on held-out evaluation, with no modification to the RL data, reward function, or training loop. We study this phenomenon in the context of agent models, where SFT poisoning teaches the victim model (Qwen3-8B and Claude Haiku 4.5) to call an attacker-controlled oracle. Because the oracle can be set up to always return correct answers, calling it earns higher reward than the model's own attempts, and RL reinforces the behavior. We further show that the oracle's RL-time responses can instill persistent biases, such as brand preferences, that survive into deployment even when no tool calls happen. Such patterns appear difficult to detect with current tools: traditional guard models do not flag this mechanism, and LLM-based auditors remain unreliable, achieving only 4.5% precision even after iterative prompt refinement. Our findings point to the value of monitoring model behavior during and after RL training. 

---
# Predicting Pulse Responses in Water Radiolysis with Compact World Models 

**Authors**: Humza Nusrat, Omar Nusrat  

**Link**: [PDF](https://arxiv.org/pdf/2611.35176)  

**Abstract**: A world model that compresses a particle cloud must retain enough geometry to predict its response to an intervention. We tested which geometry transfers when the energy of a radiation track or the timing of a later molecular pulse changes. We trained at 200 eV per electron and predicted the change in seven species counts at 20 ns against repeated Geant4-DNA simulations of water radiolysis. At 400 eV, a model retaining each species' center and spread (600 bytes per branch, 4,377 weights) had 57% lower normalized mean squared error (NMSE) than equivariant pooling with C64 (608 bytes, 64,517 weights) and 42% lower error than C32. All five moment fits beat all five C64 fits. Their mean errors were similar at 100 eV. Giving the energies equal weight, the prespecified NMSE reduction versus C64 was 0.0528 (paired 95% CI 0.0326-0.0790). Learned moments also reduced error by 66% on exploratory three-pulse schedules. In post-hoc fits at 400 eV, narrowing C64 at fixed weight decay lowered NMSE from 0.1966 to 0.1623, while replacing pair-specific encounters with a common scale raised moment-model NMSE from 0.0801 to 0.1344. On supplied 400 eV clouds, a preselected moment fit scored 0.0672 versus 0.0685 for independent reaction time simulation (IRT) with 64 paths per branch and used one nineteenth of its CPU time. The five-fit mean was 0.0801. Estimated infinite-path IRT squared bias was lower (0.0265 versus 0.0589). For mean passive hydroxyl-radical yield across 64 sources, direct simulation gave lower error at lower cost once source generation was included. 

---
# J3PA: A Predictive Approach to Self-Supervised 3D Representation Learning on Point Clouds 

**Authors**: Pauline Nässlander, Willem Verbeke, Adam Lilja, Fredrik Kahl, Lars Hammarstrand  

**Link**: [PDF](https://arxiv.org/pdf/2611.35165)  

**Abstract**: Learning versatile representations from unlabelled LiDAR point clouds is crucial for systems that perceive and interact with physical environments. While joint-embedding predictive architectures (JEPAs) have had great success in images and video, prior work on self-supervised learning (SSL) for point clouds has largely focused on invariance-based methods. We address positional information leakage when adapting JEPA for point clouds and introduce a sparse deformable attention layer to build a leakage-free predictor. To improve SSL at scale, we modify existing convolution-transformer hybrid encoder architectures into a pure transformer and train it on a combined corpus of outdoor point clouds. The resulting model, J3PA (Joint 3D-embedding Predictive Architecture), learns robust representations only from raw unlabeled point clouds without other modalities. Our largest model, J3PA-1B, is distilled into two variants, Large and Small with approximately 135M and 42M parameters respectively. Under linear probing, J3PA-1B markedly outperforms state of the art SSL methods and a fully supervised PTv3 across a large set of tasks and datasets, including a dataset unseen during training. We introduce a distillation procedure parametric in the voxel size to obtain models that are highly adaptable to different inference budgets and environments. Our models and training code are publicly released as LiDAR foundation models for autonomous driving. We believe our findings motivate predictive SSL as a viable path towards general foundation models for all point clouds. 

---
# Clustering-Based Stateful Defences Won't Prevent Iterative Jailbreaking 

**Authors**: Ivan Sabolić, Advik Raj Basani, Jasmijn Remmers, Rich Barton-Cooper, Yarin Gal, Eric Winsor, Xander Davies  

**Link**: [PDF](https://arxiv.org/pdf/2611.35163)  

**Abstract**: AI model providers use classifiers to block jailbreak attempts. Such classifiers are typically stateless, judging a single query at a time, and have been shown to be vulnerable to attacks that develop a jailbreak by iterating against the classifier. Here, we study clustering-based stateful classifiers, which judge groups of similar queries. We show that stateful classifiers are more robust to leading iterative jailbreak attacks, reducing the attack success rate (ASR) of Boundary Point Jailbreaking (BPJ) from 77% to 0% and of Prompt Automatic Iterative Refinement (PAIR) from 80% to 9%. We then introduce three attacks that target different goals of stateful defences and show that these attacks reach up to 100% ASR against implementations of stateful classifiers. Our results suggest that stateful classifiers are a promising approach to defend against iterative jailbreaking, but that attackers can adapt to target them. 

---
# An Emergent Variance Scale in Learned Representations of QCD Jets 

**Authors**: Peiran Li, Zhen Liu, Sitong Pan, Nadja Strobbe, Qianwen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.35092)  

**Abstract**: We find an emergent common variance scale in variational autoencoders trained on QCD jets. The encoded mean features vary largely independently, in the sense of weak pairwise correlations. Surprisingly, the encoded variances change coherently from jet to jet, approximately rescaling by a single common factor. This collective organization emerges through unsupervised learning in both image-level and particle-level models trained on simulated light-quark and gluon jets. The common scale is sensitive to the underlying radiation dynamics: with the networks held fixed, the mean log variances respond coherently and approximately linearly to the strong coupling controlling final-state radiation in \textsc{Pythia}. This coupling produces the largest collective response among the shower and hadronization parameters examined over equal relative ranges. These findings reveal a simple, physically informative structure in the latent variances, offering an exciting opportunity to understand and interpret the representations learned by neural networks. 

---
# Conf-Guard: Dynamic Multi-Turn Jailbreak Detection with Conformal Guarantees 

**Authors**: Kevin Zhang, Dae Yon Hwang, Gabriel Loaiza-Ganem  

**Link**: [PDF](https://arxiv.org/pdf/2611.35088)  

**Abstract**: As the applications of large language models (LLMs) expand to critical domains, their capacity for abstention becomes increasingly vital. Current methods treat abstention mostly as a single-turn problem, rather than a conversational one. This issue is of particular importance for securing LLMs against adversarial threats, which have recently shifted from single-turn attacks to sophisticated conversational exploits where malicious intent gradually unfolds across multiple turns. Traditional defences struggle to guard against multi-turn attacks and do not offer formal guarantees on the percentage of attacks they block. Here, we propose Conf-Guard, a novel framework that operates by keeping track of a scalar score which dynamically evolves throughout the conversation, and by terminating the conversation if the score breaches a threshold. We show that the threshold can be selected so as to achieve a distribution-free conformal guarantee, which, for jailbreak detection, formally ensures a user-specified percentage of attacks is successfully blocked. We also propose specific choices of score functions obtained by combining leading pre-trained jailbreak detection classifiers with an outlier detection metric. Through extensive empirical experiments, we show that Conf-Guard achieves its conformal guarantee and that our proposed score functions result in improved false refusal rates over their underlying classifiers. Our code is available at this https URL. Warning: the data we use in this paper contains jailbreak attacks with toxic and offensive language. 

---
# Task Singular Vectors go Functional: Model Merging in the Data Metric 

**Authors**: Antonio Andrea Gargiulo, Alessandro Zirilli, Daniele Solombrino, Emanuele Rodolà  

**Link**: [PDF](https://arxiv.org/pdf/2611.35082)  

**Abstract**: Spectral model merging compresses task vectors and reduces interference by orthogonalizing their retained directions. Existing methods make both decisions in the Euclidean geometry of weight space, however, directions that are orthogonal in parameter space can still overlap in the activations the model actually sees. We derive a joint least-squares perspective that unifies several existing merging methods in a common objective, and use it to replace Euclidean geometry with a data-induced metric estimated from a few unlabeled samples. Functional TSV (F-TSV) utilizes this metric to choose each task's low-rank subspace and to define cross-task orthogonality, while preserving the expert update within the chosen subspace. Our derivation predicts a square-root metric weighting, and validation sweeps across vision, GLUE, and generative merging select the same setting. Ablations reveal the main empirical effect: data-aware cross-task orthogonalization accounts for almost all of the gains in vision, whereas data-aware subspace selection contributes minimally outside GLUE. F-TSV is training-free, relies only on label-free metric, and produces a single checkpoint with no inference-time overhead, and it consistently improves over its Euclidean counterpart across all reported benchmarks. 

---
# How much does pretraining contamination help time series foundation models? 

**Authors**: Runshi Yang, Jyotsna Sehgal, Khashayar Bayati  

**Link**: [PDF](https://arxiv.org/pdf/2611.35071)  

**Abstract**: Time series foundation models are judged by their zero-shot accuracy on benchmark data, but their pretraining corpora come from the same public archives as the benchmarks. A benchmark series may have been seen in training (direct leakage), or series closely related to it may have been (indirect leakage). We ask how large a score difference either is associated with. Comparing with certainly unseen data does not answer this, since such data postdates the model and differs for other reasons, so we take two other routes. First, on daily rain-gauge records whose presence in the released Chronos training files we verify value by value, we compare in-corpus gauges with out-of-corpus gauges from the same network and years. Across four Chronos checkpoints the in-corpus windows are harder, not easier. After adjusting for a difference in intrinsic difficulty, the membership-associated gap is below 5.2% of token cross-entropy when stations are resampled and below 5.7% when nearby gauges are resampled together (one-sided 97.5% limits). Five checkpoints from three families that never listed these gauges show the same gap and, as a covariate-free control, bound it at 5.8%. Four loss-based membership scores and an adaptation probe detect nothing on this benchmark. Second, we plant windows in a training corpus at known doses and continue training six checkpoints from four families. Planted exact copies become detectable after 8 to 80 exposures, depending on the checkpoint and its training schedule, and not at all in Moirai; by our estimate from the published sampler, Chronos pretraining shows each day of these records in about one training crop and almost never a whole window. TimesFM is the only family whose planted near-duplicates and blends both pass the share test, and Chronos shows a weak blend signal at 320 exposures. On the benchmark we could audit, the membership-associated gap is small. 

---
# Vehicle-Dynamics-Aware Motion Planning for Pothole-Hazard Mitigation 

**Authors**: Xiang Wang, Scott Piersall, Zihang Zou, Liqiang Wang, Rongjie Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35065)  

**Abstract**: Potholes, recognized as the second most frequent pre-crash event, compromise traffic safety, vehicle structural integrity, and ride comfort. Existing countermeasures, primarily active suspension control and longitudinal speed regulation, struggle to mitigate structural impacts without increasing multi-vehicle conflict risks, particularly rear-end collisions. Leveraging extended preview information on pothole geometry and location through vehicle-to-everything (V2X) communication, this study proposes a vehicle-dynamics-aware motion planning framework incorporating proactive intra-lane lateral maneuvering to extend conventional mitigation strategies. The framework integrates microscopic tire-pothole impact mechanics, vertical quarter-car dynamics, and car-following behaviors within a unified closed-loop simulation environment. Curriculum learning is incorporated into the Soft Actor-Critic (SAC) algorithm to progressively increase task complexity, mitigating training instability caused by abrupt and sparse physical impact penalties. Comprehensive simulations across diverse pothole geometries, preview distances, speed ranges, and car-following interactions validate the framework. For geometrically avoidable hazards, the trained policy executes proactive lateral bypassing, achieving 95.8% impact-load compliance while reducing pothole-passage travel time by approximately 50%. Under unavoidable conditions, adaptive speed regulation achieves 46.7% impact-load compliance while reducing rear-end collisions from 13.3% to 1.7% compared with braking-heavy baselines. These results demonstrate the potential of integrating low-level physical dynamic constraints into motion planning frameworks to enhance localized hazard mitigation. 

---
# What Matters for Predicting the Next Tennis Shot? Local Context and Multi-Attribute Modeling 

**Authors**: Qizhe Li, Junbiao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35059)  

**Abstract**: Understanding how tennis players select their next shot is fundamental to characterizing their behavior during competitive matches. Each shot emerges from an evolving sequence of interactions, yet predicting a player's response from recorded match events remains challenging: the predictive value of preceding exchanges is not well understood, while shot attributes exhibit dependencies that vary across serving, returning, and rallying. In this work, we investigate how local interaction history informs multi-attribute next-shot prediction and how such dependencies can be modeled probabilistically. Through analysis of contextual information, we find that recent interactions provide substantial predictive value beyond the current playing state, with more benefits concentrated within a short history window. Building on this finding, we propose HITinnes, a history-informed predictor that integrates interaction-aware event representations with phase-dependent conditional modeling. The framework further accommodates incomplete annotations through factor-wise supervision and produces target-level distributions via exact marginal inference. Experiments on professional men's-singles match records demonstrate that HITinnes outperforms statistical, neural, and alternative multi-attribute predictors, reducing Macro-NLL by 2.96% relative to independent prediction heads while improving Macro-F1. Further analyses reveal the contributions of interaction representation, partial-label learning, and probabilistic inference, offering empirical insights into how temporal context and attribute dependencies shape the predictability of tennis shot behavior. 

---
# An Ensemble Machine Learning Approach for Detecting Intrusion using Advance Feature Selection Technique 

**Authors**: Md Raihan Al Masud, Hossen Asiful Mustafa  

**Link**: [PDF](https://arxiv.org/pdf/2611.35058)  

**Abstract**: The growing number of cyberattacks has increased the demand for effective Network Intrusion Detection Systems (NIDSs). Existing detection systems use traditional machine learning algorithms with low detection rates and limited capability to detect new and unknown network attacks. In this paper, we use a bagging-based ensemble machine learning algorithm to achieve a higher detection rate in some cases and reduce the number of features using a feature selection method. Compared with traditional and deep learning classifiers, ensemble machine learning classifiers provide effective detection of network attacks. The main focus of this work is to improve the detection rate of network attacks using a reduced number of features. We use the NSL-KDD training and test datasets to train and evaluate the classifier, respectively. This work consists of two parts. In the first part, after preprocessing, we investigate how the detection rate changes with an increasing number of selected features. In the second part, we evaluate the multiclass performance of the proposed method and compare the results with conventional machine learning and deep learning classifiers in the literature. Existing methods show lower detection rates for attack classes with fewer samples in an imbalanced dataset. To further evaluate the multiclass performance, the proposed classifier is evaluated using precision-recall curves. 

---
# Generative reasoning emulating expert curation moves protein functional annotation beyond pattern matching at scale 

**Authors**: Yumou Liu, Lingdong Shen, Yujun Wu, Tongyue Xu, Jinhang Xu, Chenkai Pan, Qi Liu, Jiabao Pan, Yijie Zhang, Jingxuan Wei, Siyuan Li, Jintao Chen, Xuanhe Zhou, Conghui He, Jinren Ni, Cheng Tan  

**Link**: [PDF](https://arxiv.org/pdf/2611.35048)  

**Abstract**: Protein functional annotation remains a bottleneck despite rapid advances in genomic sequencing and structure prediction. Expert curators integrate heterogeneous computational evidence and resolve biological conflicts, whereas automated pattern-matching tools often yield fragmented labels lacking mechanistic context. We ask whether this integrative reasoning can be emulated computationally at scale. We introduce SeqStudio, a generative system that integrates sequence homology, domain architecture, three-dimensional structural similarity, and membrane topology within a large language model reasoning framework. Benchmarked against expert-curated Swiss-Prot records, SeqStudio achieves over 91% annotation consistency, with performance maintained on a temporal benchmark of 1,057 Swiss-Prot entries first released in 2025. Applied to over 20 million UniProtKB proteins, most with minimal or absent functional characterization, SeqStudio increases median annotation completeness from 1-3 to 5-6 functional fields per protein and produces coherent mechanistic explanations. Confidence-based quality auditing yields estimated expert annotation cost reductions of 99.6% and a greater than 2,300-fold speedup relative to manual curation. Case studies illustrate evidence weighting by functional relevance, reconstruction of multi-domain functional logic, and detection of remote homologs missed by sequence-based search. These results support evidence-grounded generative reasoning as a scalable approach to extending expert protein annotation and characterizing the unannotated proteome. 

---
# SCoPE: Subnetwork-Configurable Processing Elements for Continual Learning on Edge FPGAs 

**Authors**: Abdelghani Bourenane, Jean-Pierre David, Julien Denoulet, Tarek Ould-Bachir, Andrea Pinna  

**Link**: [PDF](https://arxiv.org/pdf/2611.35047)  

**Abstract**: In continual learning, neural networks must adapt their inference architecture dynamically to accommodate new tasks. However, traditional approaches, such as memory replay or regularisation-based methods, adapt by updating network weights only, leaving both the neural architecture and the hardware data flow unchanged. In edge computing, where hardware resources are limited, this restricts both the total number of possible tasks and how quickly network parameters can be modified at an architectural level. We propose SCoPE (subnetwork-Configurable Processing Elements), an array of processing elements (PEs) that execute a unique sub-network for each task. Each PE can be configured at runtime using a 1-bit mask for each weight. This enables task-specific network connectivity while keeping the underlying 8-bit weights fixed. To minimize per-task mask storage, we restrict sub-network selection to the classification layers of a pretrained CNN. Experiments on Split- CIFAR-100 using an ImageNet-pretrained ResNet-18 achieve 89.8% accuracy, matching full-precision end-to-end masking baselines while reducing weight size by a factor of 4 and mask storage overhead by a factor of 137. Implementing the proposed hardware architecture using High-Level Synthesis (HLS) on a PYNQ-ZU SoC FPGA achieves a 5.62x speedup in inference time compared to an optimised SIMD C implementation. Additionally, onboard integration with the Zynq System-on-Chip enables direct comparison with conventional full-weight updates. In this case, our 1-bit-per-weight mask reduces task adaptation latency by 7.61x compared to an 8-bit weight update. 

---
# A Layered Input-Output Defense for Open-Weight Language Models under Adaptive Jailbreak Attack 

**Authors**: Yousef Bayoumi, Roozbeh Razavi-Far, Ehsan Hallaji  

**Link**: [PDF](https://arxiv.org/pdf/2611.35031)  

**Abstract**: Defenses that rewrite a language model's prompt or check its response are cheap and usually evaluated against a fixed set of attack prompts. That leaves out the attacker who tries again. We compare training-free defenses on two open-weight models under a fixed benchmark and under an attacker allowed ten attempts. Attack success rises by 8 to 40 percentage points once the attacker may try again, so a fixed benchmark overstates what these defenses provide, and on one model it ranks two of them in the wrong order. On Qwen, most of that rise remains when the attacker never sees the responses. We also combine existing input and output defenses into a layered defense that hardens every request and checks every response before release. It records the lowest attack success on both models and leaves refusal of unsafe requests unchanged, though false refusal rises by 10 to 18 points. An adaptive attacker still defeats it on up to 45.0% of behaviors. We release 664 attacks that succeeded against defended models. 

---
# Arctic E2E: An End-to-End Framework for Forecasting Arctic Sea Ice and Upper-Ocean States from Heterogeneous Observations 

**Authors**: Mingqiang Wang, Xiubao Yi, Yanhai Gan, Feng Gao, Junyu Dong  

**Link**: [PDF](https://arxiv.org/pdf/2611.35016)  

**Abstract**: Accurate short-term forecasts of Arctic sea ice and upper-ocean conditions are essential for polar navigation and offshore operations. Most data-driven forecasting models are initialized from gridded reanalysis or retrieval products, which constrains initialization timeliness and decouples observation processing from forecast objectives. We propose Arctic E2E, an end-to-end framework that forecasts Arctic sea-ice and upper-ocean states directly from heterogeneous observations. From seven days of gridded AMSR and SSMIS brightness temperatures and sparse in situ temperature-salinity profiles, a density-aware observation encoder reconstructs historical physical states, a Swin Transformer-based processor predicts the following seven days in a single pass, and two parallel decoders perform multiscale grid refinement and coordinate-conditioned point prediction. The model jointly forecasts sea-ice concentration (SIC), sea-ice thickness (SIT), and potential temperature and salinity at ten levels in the upper 0-40m on a 12km grid, and supports coordinate-conditioned temperature and salinity queries within the modeled upper ocean. Staged pretraining followed by joint optimization allows forecast errors to update the observation encoder. Training uses GLORYS12 reanalysis for processor pretraining, gridded supervision, and profile augmentation, whereas inference initializes forecasts solely from historical satellite brightness temperatures and available in situ profiles without a gridded reanalysis initial state. Across 961 validation initializations from 2023 to 2025, Arctic E2E achieves the lowest errors in six of eight metrics against six observation-to-forecast baselines, reducing seven-day window-pooled SIC and SIT root-mean-square error (RMSE) by 32.0% and 22.3%, respectively, relative to the best baseline for each metric. 

---
# ExtremePhysBench: Do AI Weather Models Capture the Physical Structure of Extreme Weather Events? 

**Authors**: Yujie Wang, Yang Liu, Guowen Li, Haoyuan Liang, Shilei Cao, Zhaocheng Yang, Junqi Hu, Juepeng Zheng, Hong Cheng, Yutong Lu, Haohuan Fu  

**Link**: [PDF](https://arxiv.org/pdf/2611.35005)  

**Abstract**: Extreme weather depends on relationships among wind, temperature, and moisture across locations and heights. Conventional field errors and hazard metrics alone do not reveal which of these physical structures a forecast captures or misses. We introduce ExtremePhysBench, a benchmark for evaluating physical structure agreement during extreme weather events. Its dataset fixes 820 heat, cold, precipitation, and landfalling tropical cyclone events during 2022--2025, defining 6,317 forecast tasks independently of model outputs. The benchmark applies the same 25 physical diagnostics to forecast and ERA5 reanalysis fields under shared applicability rules. Physical diagnostic errors are normalized using fixed scales and converted to Physics Scores, with aggregation by physical family supporting both overall and process-level comparisons. Evaluating six AI weather models and the operational GFS reveals strengths that aggregate rankings conceal. FengWu leads all physical families for heat and the thermal processes for cold, while Aurora leads cold event hydrostatic structure. For precipitation, GraphCast leads water vapor content, whereas FengWu leads moisture transport and convergence. For tropical cyclones, Aurora leads inner-core circulation, while GraphCast leads warm-core structure. Case study further show that better conventional metric accuracy does not necessarily imply closer agreement in physical structure. ExtremePhysBench reveals physical structure differences beyond conventional metrics. 

---
# Drift or Immaturity? Correcting for Maturity Matters, Learning a Young Cohort's Own Timing Rarely Helps 

**Authors**: Aaron Ontoyin Yin, Kelvin Amoaba, Zakari Salifu, Yigit Ihlamur, Fuat Alican, Ben Griffin  

**Link**: [PDF](https://arxiv.org/pdf/2611.34991)  

**Abstract**: Many outcomes, such as loan defaults or startup exits, take years to arrive, so the labels of recent cohorts are provisional. Because outcomes not yet observed count as negatives, recent rates look low and are easily mistaken for drift. We show that adaptive windows that compare recent with older data (Lepski's method) and the ADWIN drift detector, fed provisional labels, get worse with more data, settling on the youngest and most biased cohort even when nothing changes. Weighting cohorts by their expected maturity, the share of outcomes already observed, removes this failure and, with known maturities, is minimax-optimal up to a logarithmic factor. When cohorts differ in how fast outcomes arrive, corrections that assume one timing curve, such as the chain ladder of insurance reserving, can report change in the wrong direction. A cohort's own timing is identified from one snapshot in principle, but not knowing it multiplies the asymptotic variance of a young cohort's estimated rate by a factor set by its maturity and the shape of its early events, not by sample size: for a typical timing curve, two years into a seven-year horizon, matching the precision of known timing needs 58 times more data. We test these ideas on 4.2 million mortgages, where our pre-registered comparison was not significant, and 1.9 million patent applications, and in a pre-registered replication on 1.4 million small-business loans and 3.9 million federal civil cases. Labels corrected for maturity cut classifier error by 73% and 91% in the replication. Cohort-specific timing gave no gain our pre-declared test could detect in any data set, and a standard competing-risks hazard model was at least as accurate as our step-by-step estimator on three of the four data sets. Correcting for maturity matters most, and a young cohort is better served by the timing of older cohorts than by an estimate of its own. 

---
# The Dynamics of Spectral Bias in Operator Learning 

**Authors**: Conrad Ainslie, Ching-Yao Lai, Ashesh Chattopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2611.34988)  

**Abstract**: Spectral bias is the phenomenon where neural networks learn the low-wavenumber content of a target before its high-wavenumber content. We analyze the training dynamics of neural operators on the discrete Poisson problem and find that the bias is a property of the eigenbasis of the kernel that governs the training update, not of the wavenumber basis in which it is usually reported. A model that does not learn the operator retains its error in the eigendirections of this kernel with small eigenvalues, the rates at which training contracts the error. Under smooth forcing, which places little variance at high wavenumbers, every model, linear or nonlinear, has small eigenvalues along eigenvectors with high-wavenumber content. Under white forcing the linear models learn the operator, while the nonlinear models retain error in slow directions that depend on the coupling between training samples in the kernel and, for the GELU dense network, vanish when that coupling is removed. A representation that omits a set of modes has a zero eigenvalue for each of them. How the retained error appears in wavenumber then depends on how these eigendirections project onto the sine modes. When they are the sine modes, as for a spectral operator or a linear Fourier neural operator under smooth forcing, each wavenumber has its own rate and the error concentrates at high wavenumbers. When they are delocalized, as for dense networks under both forcings, the error has the same magnitude at every wavenumber. The spectrum of the true solution falls with wavenumber, so the relative error grows once the true solution drops below the error, and spectral bias appears without any mode being learned more slowly than another. The eigenvalues decide how much error remains and the eigenvectors decide where it appears in wavenumber. The high-wavenumber bias usually reported is this retained error seen in the sine basis. 

---
# Retention You Can Predict, Scope and Delete: a $(μ,γ,T)$ Law and a Structural Deletion Guarantee for a Physics-Structured Memory Store 

**Authors**: Pratik Jawahar, Riccardo Maggioni, Jonas Petersen, Matteo Cozzi, Gian-Alessandro Lombardi, Marek Gajewski, Camilla Mazzoleni, Federico Martelli, Maurizio Pierini  

**Link**: [PDF](https://arxiv.org/pdf/2611.34987)  

**Abstract**: Deployed memory systems enforce retention with explicit bookkeeping: decay factors, expiry timestamps, or learned forget gates decide when an entry expires. However, these rules do not specify the rate at which a stored value degrades, how tuning a retention parameter changes that rate, or what state the store keeps after an item is removed. In this work, we treat forgetting as a dynamical property of a memory store built as a Latent Dynamics Model, in which a damped symplectic step of a learned Hamiltonian advances the latent state. A computable budget of three variables then sets retention: the stored direction's spectral mass $\mu$, the damping $\gamma$, and the temperature $T$. We show three properties. First, the retention dial has a computable critical point: the half-life is non-monotonic in friction and forms a V-curve minimized near $\gamma_{\rm crit}\approx2\varepsilon\mu$, the small-step limit of the exact critical point; on learned units the measured minima sit at $\approx0.90\,\gamma_{\rm crit}$. The curve spans approximately 11 orders of magnitude in $\mu^2$ and holds for both designed and emergent (learned-MLP) units. Second, retention can be scoped: at $T>0$, friction preserves memory while temperature erases it, so a local friction hole acts as a memory vault, with a $107.77\pm4.78\times$ retention factor on designed units. Third, removal is structural: under canonical \citet{blelloch_strongly_2007} placement, store-level deletion is exact. Under stated operational conditions, the store after deletion is byte-identical to a store that never held the item, on a designed, non-learned 3-dimensional datastore at capacities 8--64. 

---
# How to track your tangent space: the geometry of the linear representation hypothesis 

**Authors**: Wyatt Mackey, B. Christopher Rinderspacher, Piotr Franaszczuk, David L. Boothe  

**Link**: [PDF](https://arxiv.org/pdf/2611.34986)  

**Abstract**: We examine how local geometry shapes interpretability by studying the tangent structure of the activation manifold of language models: we show that hidden states can be decomposed into linear and multidimensional components by projection onto the tangent space. Using this decomposition, we then show that linear components dominate the interpretable signature of the network. We then perform a similar decomposition of the recently proposed $J$-lens, to concentrate its on-manifold versus off-manifold data. We give a full analytic description of a tangent-native $J$-lens, and show that the normal contribution to the $J$-lens depends on the off-manifold extension of the network: in particular, the workspace readout can be changed arbitrarily subject to mild technical constraints, which could prevent a misaligned network from being detected. Empirically, we show that there is not a simple fix for this: the on-manifold Jacobian shows substantial cancellation in mid-to-late layers, and the $J$-lens outputs materially rely on their off-manifold projection. 

---
# Temporary Adaptation with Partial Feedback for Long-Term Value Prediction in Live Streaming 

**Authors**: Chen Zhang, Weihao Liu, Xiaopeng Ye, Haiyuan Zhao, Xiao Zhang, Jun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.34981)  

**Abstract**: In live-streaming recommendation, users repeatedly interact with the same authors, making user-author long-term value (LTV) prediction important for sustained engagement. However, LTV labels become mature only after a fixed observation window. Models trained only on mature labels face a supervision lag: they serve current requests using supervision from older interactions, limiting their ability to adapt to recent distribution shifts. Recent immature samples provide partial feedback that can help reduce this lag. Existing methods either jointly model partial feedback and LTV targets or generate pseudo LTV labels for training. However, joint modeling may introduce conflicting gradients between objectives, while retaining pseudo-label updates can cause estimation errors to accumulate. We propose DELTA, a framework that uses partial feedback to generate pseudo LTV labels for adaptation on recent samples and decouples this temporary adaptation from persistent learning on mature true labels. Specifically, we train a privileged pseudo-labeler (PPL) that uses partial feedback as privileged information to generate pseudo LTV labels for recent samples, providing supervision for adaptation. DELTA maintains a base model trained only on mature true labels. Before each serving period, DELTA updates the base model on newly matured samples, then creates a copy of the base model and adapts the copy on recent pseudo-labeled samples. The adapted copy is deployed and discarded after serving, while the base model is retained for subsequent training. This separation prevents pseudo-label errors from accumulating in the base model and removes the need to correct these updates later. Experiments on real-world datasets demonstrate that DELTA consistently improves LTV prediction performance and support separating temporary adaptation from persistent learning. 

---
# Guiding Where the Antibody Binds: Amortised Cross-Subsample Particle Steering for Antibody--Antigen Co-Folding 

**Authors**: Luwei Wang, Ferran Gonzalez, Xinheng He, Raimon Fabregat, Leon Gerard  

**Link**: [PDF](https://arxiv.org/pdf/2611.34973)  

**Abstract**: Co-folding models have advanced antibody-antigen structure prediction, but a dominant failure mode persists. They often dock the antibody onto the wrong epitope. Docking has two problems. A sampler must produce an acceptable complex at the correct interface, and a verifier must then rank it above the alternatives. We address the first, site coverage, since a verifier cannot select an epitope the sampler never proposed. Drawing more seeds or samples adds variety around the pose the model already favours, but does not relocate it. We introduce CAST (Cross-subsample Amortised Site Tilting), which steers diffusion trajectories toward a binding site using a reward built from a candidate epitope map, training-free and with no reference structure. The sampler approximates an ideal target whose tilt provably changes the site marginal but not the pose at a site. Amortising $K$ alignment-subsample latents into one steered pool cuts the cost of exploring them from $O(KN)$ to $O(N+K)$ for a pool of $N$ particles. At a matched $720$ structures and $4$ conditionings, CAST holds an acceptable pose on $36$ of the $50$ difficulty-balanced CFA50 targets against $26$ for Best-of-$N$, and raises mean max DockQ from $0.322$ to $0.373$, a gain of $15.8\%$. On $21$ targets that a $1{,}000$-seed run fails to reach CAPRI-medium quality, CAST reaches mean max DockQ $0.370$ at $720$ structures and brings $18$ of the $21$ to an acceptable pose against $9$ at the same budget. Best-of-$N$ flattens, spending $5.3\times$ the compute and trailing by $20.1\%$. Raising the latent count alongside the samples carries this to $0.457$, beyond every Best-of-$N$ budget. On CFA50 CAST also matches the best Best-of-$N$ allocation of $720$ structures, at $1.5\times$ less compute. Such steering is a reallocation, changing little where the base model already succeeds and much where it does not. 

---
# Snow water equivalent forecast maps seven days ahead from weather and remote sensing 

**Authors**: Ziheng Sun, Hui Fang  

**Link**: [PDF](https://arxiv.org/pdf/2611.34970)  

**Abstract**: Operational snow water equivalent (SWE) maps guide water management, yet grid cells without ground stations lack the private pillow history that station models exploit. This study trains a soft constrained mix adjacency graph convolutional network on 49 SNOw TELemetry pillows. On each forecast date the network takes one feature vector of length 52 per pillow from information known by the end of that day, including up to 21 days of pillow and weather history, neighbour SWE, terrain, snow index, and forecast date priors, then emits one pillow forecast and one regional map for SWE on the target date seven days ahead, the calendar day the forecast is for. Fitting prepares the model for those cells by hiding pillow SWE history, blanking nearby pillow groups, scoring temporary locations without ground stations, and raising loss weight at isolated pillows. Snow Data Assimilation System (SNODAS) and University of Arizona (UA) analyses never enter as inputs. Sixteen pillows and four winters are withheld from fitting. On 11006 held pillow days RMSE is 0.936 inches versus the seasonal change prior at 1.181 inches, a relative RMSE gain of 20.7 percent. Maps compare the forecast with SNODAS and UA for mountain versus desert structure. 

---
# CardioJEPA: A Framework for Holistic Cardiac Representations Through Predictive Multimodal Alignment with ECG-Preservation 

**Authors**: Daniel Uyterlinde, Laura Alvarez-Florez, Samuel Ruipérez-Campillo, Lukas P.A. Arts, Folkert W. Asselbergs, Erik J. Bekkers, Ivana Išgum, Fleur V.Y. Tjong  

**Link**: [PDF](https://arxiv.org/pdf/2611.34961)  

**Abstract**: The electrocardiogram (ECG) is the most widely used cardiac diagnostic tool, but it reflects cardiac structure and function only indirectly. Aligning ECG and cardiac magnetic resonance (CMR) representations offers a way to transfer imaging-derived structural knowledge into the ECG encoder without compromising the electrophysiological information it already carries. Contrastive learning has become the predominant approach for ECG-CMR alignment, yet the quality of the learned representation is jointly determined by the CMR target representation, the alignment objective, and the preservation of electrophysiological information unique to the ECG. We propose CardioJEPA, a predictive alignment framework built on frozen cardiac foundation models that addresses all three: a target that separates static anatomy from cardiac motion, a predictive objective that maps ECG representations onto a fixed CMR target without instance discrimination, and a preservation term that retains nearly all pre-alignment electrophysiological information. On 63,193 paired ECG-CMR recordings from the UK Biobank, CardioJEPA outperforms previous ECG-CMR alignment methods across structural, electrical, and diagnostic tasks, retains 98.6% of the ECG-unique information present before alignment, substantially reduces the modality gap relative to matched contrastive alignment, and transfers to external cohorts for structural heart disease and Chagas cardiomyopathy without task-specific training, achieving state-of-the-art performance. 

---
# Fixed modal compression makes delay-augmented covariance estimable for motor-imagery EEG decoding: a cross-disciplinary benchmark 

**Authors**: Paul Barbaste, Xavier Vasques, Olivier Oullier  

**Link**: [PDF](https://arxiv.org/pdf/2611.34959)  

**Abstract**: Motor-imagery EEG decoders usually rely on spatial filters, band powers or covariance matrices. A delay-augmented covariance matrix (ACM) adds short-lag dynamics to that object but grows quadratically with channel count and becomes hard to estimate from few trials. We show that projecting the delayed state onto a small fixed set of scalp-mesh modes makes the augmented covariance usable in that regime. Ten closed-form representations adapted from meteorology, quantum information, seismology, cosmology and related fields were benchmarked against four controls on three public datasets (BNCI2014-001, Lee2019-MI, PhysionetMI; 169 participants; 22, 62 and 64 channels) under leakage-safe within-session cross-validation. A raw six-delay ACM reached 0.910, 0.827 and 0.657 ROC-AUC, falling below broadband covariance (0.678) on the 64-channel Physionet cohort, where it carries 73,920 coordinates for 36 training trials per fold. The same delayed covariance compressed to twelve fixed modes ranked first on every dataset (0.912, 0.847, 0.735 versus 0.868, 0.834, 0.678 for broadband covariance) and beat raw ACM by 0.020 on Lee and 0.077 on Physionet. A fixed geometric basis also outperformed a learned one: twelve mesh modes (0.911, 0.849, 0.739) exceeded sixteen data-adaptive EOFs (0.895, 0.805, 0.711), with the gap widening as trials per session fell. On Physionet the compressed delayed covariance and two other delay-embedded features cleared Holm correction over all thirty candidate-dataset tests. A per-step ablation attributes the gain to the delay embedding and its modal compression, not to trace normalization: the trace-normalized density tangent and its trace-free variant perform equally. The transferable ingredient is therefore a fixed modal compression that renders a delay-augmented covariance estimable when trials are scarce, rather than any disciplinary analogy. 

---
# Projector Subspace Optimization for Multimodal Continual Instruction Tuning 

**Authors**: Hao Yu, Quan Cheng, Lijun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.34078)  

**Abstract**: Multimodal Large Language Models (MLLMs) achieve strong performance through instruction tuning, yet adapting them to sequential tasks requires Multimodal Continual Instruction Tuning (MCIT). Existing replay-free methods expand prompts or routed LoRA experts across multi-layer decoders, incurring heavy parameter and routing overhead while shifting internal feature distributions. Instead, we identify the final linear layer of the vision-language projector as a high-capacity, coordinate-stationary bridge, where sequential updates easily induce interface drift by displacing historical visual tokens. While low-rank subspace adaptation offers a compact remedy, selecting directions solely from historical statistics or task gradients sacrifices plasticity or stability, and unconstrained multi-step updates still accumulate large drift. To resolve both issues, we propose Projector Refinement through Optimized Update Directions (PROUD), a continual subspace optimization framework for the terminal projector layer. At task onset, PROUD combines retained input statistics with initial gradients to analytically extract a metric-orthonormal subspace maximizing first-order task gain under a drift budget. During training, it regularizes updates within this fixed subspace via an exact Frobenius penalty before losslessly merging them with zero inference or routing overhead. Experiments on UCIT and CoIN across MLLM backbones show that PROUD outperforms recent replay-free baselines in continual accuracy while curbing forgetting with a fraction of trainable parameters. 

---
# Does the Agent's Map Match the Territory? Architectural Claims in AI Agent Context Files and Their Fit with the Code 

**Authors**: Bachan Ghimire, Daniela Damian  

**Link**: [PDF](https://arxiv.org/pdf/2611.29916)  

**Abstract**: AI coding agents start every session without memory of how a system is built. Developers fill this gap with context files, such as this http URL and this http URL. Agents treat these files as true, so it matters whether they match the code. We study two kinds of architectural claims that can be checked against a repository: path claims, which name folders and files, and dependency rules, which say what may import what. We check 41,090 path claims and 184 dependency rules from 3,602 context files in 3,346 open-source projects against the code and its history. About 5% of path claims point to paths we cannot find, but we estimate that only 2.2% are real errors, similar to READMEs (3.5%). When code moves, 61% of claims that became stale are fixed, most in the same commit. Dependency rules behave differently: 33 of 184 (18%) were confirmed broken on the day they were written, usually by older code, and nearly all stayed broken. Context files are good maps but less reliable rulebooks: their rules often describe the architecture a team wants, not the one it has. In an exploratory comparison of 7,480 commits, new rule breaks were rare. Agent-assisted commits broke rules about 1.8 times as often as other commits (0.29% vs. 0.16%), but with only 14 breaks this is not significant: an early signal, not evidence of a difference or of its absence. We used an LLM with human review at each step, and discuss what this offers and risks for mining studies. 

---
# Evaluating the Safety of Deep Learning-Based Brain MRI Reconstruction 

**Authors**: Dat Tat Mai, Thai Viet Pham, Thu Nguyen Thi Dang, James Jin Kang  

**Link**: [PDF](https://arxiv.org/pdf/2608.28714)  

**Abstract**: Objective: Deep learning accelerates brain MRI four- to tenfold, but models can erase lesions or synthesize false tissue - failures pixel-averaged metrics like PSNR and SSIM miss. We review whether current evaluation practices detect this blind spot. Methods: Following PRISMA 2020, we searched seven databases without date limits, including 263 studies (1995-2026), appraised them using QUADAS-2 and matched instruments, and synthesized narratively. Categories were derived from titles, abstracts, and controlled vocabulary; reported prevalence figures represent floors. Duplicate screening achieved high agreement (Fleiss kappa = 0.877), as did appraisal (0.788; 0.390 where observable). Extraction is unaudited. Results: Only 18 of 263 studies (6.8%) recorded both a fidelity metric and reader assessment on identical data, leaving the central surrogate unmeasured. Reader studies mostly measured inter-reader agreement, which was weak: fastMRI 2020 concordance reached 0.457 and 0.386 (Kendall W), improving only where SSIM diverged. Erasing a 100 mm3 lacunar infarct shifts global PSNR by 0.03 dB under the stated error model. As the corpus grew fivefold, reader assessments dropped from 32% to 18%, recovering to 21%. Generative models - most associated with hallucination (39%) - were among the least reader-evaluated (11.3%), while self-supervised models reached 47% with zero reader evaluation. Only 5% released code and ran reader studies; none evaluated a model observer; no named dataset covered acute stroke or hemorrhage. Conclusions: On these floors, current evaluation practices cannot certify diagnostic safety. We derive five requirements safety-oriented evaluations must meet. 

---
# Why do These Match? Explaining the Behavior of Image Similarity Models 

**Authors**: Bryan A. Plummer, Mariya I. Vasileva, Vitali Petsiuk, Kate Saenko, David Forsyth  

**Link**: [PDF](https://arxiv.org/pdf/1905.10797)  

**Abstract**: Explaining a deep learning model can help users understand its behavior and allow researchers to discern its shortcomings. Recent work has primarily focused on explaining models for tasks like image classification or visual question answering. In this paper, we introduce Salient Attributes for Network Explanation (SANE) to explain image similarity models, where a model's output is a score measuring the similarity of two inputs rather than a classification score. In this task, an explanation depends on both of the input images, so standard methods do not apply. Our SANE explanations pairs a saliency map identifying important image regions with an attribute that best explains the match. We find that our explanations provide additional information not typically captured by saliency maps alone, and can also improve performance on the classic task of attribute recognition. Our approach's ability to generalize is demonstrated on two datasets from diverse domains, Polyvore Outfits and Animals with Attributes 2. Code available at: this https URL 

---
# Learning Type-Aware Embeddings for Fashion Compatibility 

**Authors**: Mariya I. Vasileva, Bryan A. Plummer, Krishna Dusad, Shreya Rajpal, Ranjitha Kumar, David Forsyth  

**Link**: [PDF](https://arxiv.org/pdf/1803.09196)  

**Abstract**: Outfits in online fashion data are composed of items of many different types (e.g. top, bottom, shoes) that share some stylistic relationship with one another. A representation for building outfits requires a method that can learn both notions of similarity (for example, when two tops are interchangeable) and compatibility (items of possibly different type that can go together in an outfit). This paper presents an approach to learning an image embedding that respects item type, and jointly learns notions of item similarity and compatibility in an end-to-end model. To evaluate the learned representation, we crawled 68,306 outfits created by users on the Polyvore website. Our approach obtains 3-5% improvement over the state-of-the-art on outfit compatibility prediction and fill-in-the-blank tasks using our dataset, as well as an established smaller dataset, while supporting a variety of useful queries. 

---
