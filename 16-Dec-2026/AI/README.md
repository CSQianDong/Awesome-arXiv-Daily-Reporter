# The Case for Machine Cognition 

**Authors**: Adrian de Wynter, Mervat Abassy, Dominika Agnieszka Długosz, Xiangjue Dong, Karolina Drożdż, Anubhav Jangra, Jiseon Kim, Wei Li, Afra Mashhadi, Trung V. Phan, Kunal Samanta, Sunayana Samavedam, Tangming Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25135)  

**Abstract**: Learnt artificial systems now display capabilities that invite cognitive description (analogy, planning, apparent theory of mind) alongside failures that no human or animal would show. Research on these systems spans machine learning, psychology, neuroscience, linguistics, and philosophy, each with its own methods, definitions, and standards of evidence. As a result, findings are difficult to compare and sometimes contradictory, and proposals to improve their rigour have themselves developed largely in parallel. We argue that \textbf{machine cognition}, the study of the cognitive processes (if any) underlying the behaviour of learnt machines, should be established as a branch of cognitive science, complementary to the study of human and non-human animal cognition. Evidence suggests that machines are not wholly distinct from biological cognisers. Yet their characteristics (they can be copied, reset, ensembled, and inspected at will) mean that theories built for organisms account for only part of their behaviour, and that methods built for organisms do not transfer automatically. The remainder must be studied on its own terms, with methods that neither presuppose nor rule out human-like processes. Bringing existing efforts under shared levels of analysis and principles, and building a community around them, would make results easier to interpret, compare, and build upon. To this end, we propose (i) a scope defined by an explanatory gap rather than by contested notions such as intelligence or consciousness; (ii) Marr's levels of analysis, extended with a learning level, as a common framework for stating claims; (iii) methodological principles adapted from cognitive science and related fields; (iv) an agenda of open problems; and (v) concrete changes to how claims about machine cognition are reported and reviewed. 

---
# Oblivion-Resistant Continual Model Merging via Streaming Subspace Tracking 

**Authors**: Yuxin Wu, Hongteng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25108)  

**Abstract**: Continual model merging aims to merge multiple task-specific models in a streaming manner, yielding a merged model that achieves strong overall performance across all tasks. However, existing methods often suffer from the task oblivion issue, where the accuracy on early arrivals collapses as later task-specific models are merged. In this study, we propose an oblivion-resistant continual merging method called Streaming Subspace Tracking (SST) to overcome this issue. In a "Merging-then-Reconstruction" framework, SST maintains a shared cumulative task vector and task-specific compact state matrices for each parameter matrix. When a new model arrives, SST updates these rank-$r$ subspaces of the cumulative task vector and transforms all previously stored state matrices so that their represented task-specific components remain consistent with the updated shared components, allowing early task vectors to be reconstructed with lower error. Comprehensive experiments show that SST outperforms existing methods consistently and significantly in continual model merging scenarios. 

---
# CPGLM: An Agentic Workflow for Drafting Clinical Practice Guidelines with Minimally Important Difference Context 

**Authors**: Xuan Zhong Feng, Keying Lyu, Anas H. Alzahrani  

**Link**: [PDF](https://arxiv.org/pdf/2612.25099)  

**Abstract**: Clinical practice guidelines require repeated evidence retrieval, screening, appraisal, synthesis, recommendation formulation, and document preparation. Large language models may reduce drafting burden, but unconstrained generation is poorly suited for guideline development because black-box outputs can hallucinate, obscure the link between evidence and recommendations, and make the reasoning behind generated text difficult to verify. To address these problems, we present CPGLM, a model-independent, agentic prototype for rapid clinical practice guideline drafting. CPGLM connects a search guided by population, intervention, comparator and outcomes (PICO) with a guideline generation pipeline that extracts structured trial evidence from the retrieved studies, derives GRADE-style outcome profiles, identifies minimally important difference (MID) and responder threshold context, constructs Evidence-to-Decision records, drafts recommendations, and performs quality review before rendering a guideline. The design separates deterministic clinical logic from language model tasks. Rules determine recommendation strength, outcome grouping, and traceability checks, whereas the language model supports extraction, narrative annotation, recommendation prose, and adversarial review. Across six tasks and eight model configurations, the benchmark reported mean check pass rates of 100% for evidence-to-recommendation consistency and 28.2% for MID use. A separate retrospective audit of 11 archived outputs found that all 16 numeric threshold records linked to decision records, but only five linked to a recommendation. No reference conclusion was available for comparing recommendation direction in those 11 outputs. These results demonstrate the feasibility of an auditable drafting workflow and identify checks that still require expert interpretation. 

---
# Computing, or Even Approximating, Planning Width Is Hard, Really 

**Authors**: Andrzej Kaczmarczyk, Šimon Schierreich  

**Link**: [PDF](https://arxiv.org/pdf/2612.25088)  

**Abstract**: Given an instance of a STRIPS planning problem, one can capture its difficulty for width-based search in a single number, its planning width. Recently, Song et al. (ICAPS 2026) showed that deciding whether an instance has width at most $\omega$ is PSPACE-complete in general, and coNP-complete for every fixed $\omega$. Yet they leave open whether instances closer to practice are easier, and specifically call for identifying islands of computational tractability and for algorithms that approximate width. We answer this call on both fronts. First, we use parameterized complexity to determine how hard computing width is under every combination of natural restrictions, such as bounds on the optimal plan length, the number of goal atoms, and the sizes of preconditions and effects. Second, we study how well width can be approximated. With few exceptions, neither approach overcomes the problem's intractability. In short, computing planning width is hard, really. 

---
# AnchorOpt: Structured Runtime Optimization in Agent Harnesses 

**Authors**: Wei Sun, Tenzin Gyaltsen, Ruofeng Liu, Linh Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.25069)  

**Abstract**: Agent harnesses govern consequential runtime decisions around language models, including tool invocation, persistent-state modification, and error recovery. Optimizing these decisions jointly is challenging: intervention placement determines what can be observed and executed, signals and policies must be designed together, and local modifications interact through downstream trajectories. We introduce AnchorOpt, a structured runtime optimization framework that decomposes this coupled runtime-control problem into tractable local decisions within a fixed agent loop. First, backward localization identifies consequential decisions from residual failures, while runtime boundaries constrain observable signals and feasible interventions. Second, the optimizer searches for local policies under available signals and expands the signal representation when search stalls. Third, accepted controllers are installed sequentially, with residuals re-mined and candidates evaluated against the evolving incumbent by their downstream task value. The resulting controllers have explicit runtime activation and execution semantics. Experiments on BFCL Agent Memory and AppWorld demonstrate improvements across multiple host models and environments. We further show that local runtime optimization can complement global prompt optimization, yielding additional gains when composed with GEPA. Finally, we evaluate optimization and deployment costs, cross-host transfer, repeated-execution reliability, and constraint-mitigation trade-offs. 

---
# From Judge Scores to Assurance Evidence: Correcting and Reporting LLM-as-a-Judge Metrics 

**Authors**: Max Rizzuto, Dinah Rabe, Khoa Lam, Benjamin Lange, Shea Brown  

**Link**: [PDF](https://arxiv.org/pdf/2612.25066)  

**Abstract**: Third-party AI assurance has been the subject of many recent proposals and initiatives as AI system behavior has come under increasing public and legal scrutiny. Many evaluations that are the subject of assurance rely on an LLM-as-a-judge because the volume and complexity of AI outputs make full human review infeasible. LLM judges can misclassify outputs, but existing evaluations commonly report the judge's raw pass rates with a confidence interval that treats the judge as error-free. That raw rate is biased in a direction that is unknown without calibration, and the confidence interval omits the uncertainty in estimating the judge's error rates, which dominate uncertainty when calibration data are scarce. The resulting metric is evidence about the judge as much as about the system under evaluation and is not suitable evidence for assurance conclusions about system behavior. We restate an established correction for this biased estimator and show its consequences for assurance practice using a worked example, in which the correction moves a result across a deployment threshold and widens the confidence interval nearly sixfold. We then examine a sample of seven published LLM-as-a-judge evaluations, most of which do not report the per-class judge error rates needed to reproduce the correction. Reanalyzing JailbreakBench shows the judge-reported 34.0% attack success rate for GPT-4 corrects to 27.0% (95% CI 15.1% to 39.0%); the overall agreement rate without per-class error rates would have been consistent with corrected values from 22.6% to 45.6%. We propose a six-element minimum reporting standard for judge-based metrics and recommend that assurance practitioners treat metrics reported without it as insufficient evidence for conclusions about system behavior. 

---
# Measuring AI Abilities to Conceal and Detect Off Task Actions 

**Authors**: Neev Parikh, Bruce W. Lee, Thomas Broadley, Kei Nishimura-Gasparian, Reilly Haskins, Thomas Kwa, Megan Kinniment, Seraphina Nix, Hjalmar Wijk, Lawrence Chan, Rif A. Saurous, Elizabeth Barnes  

**Link**: [PDF](https://arxiv.org/pdf/2612.25063)  

**Abstract**: In this work, we evaluate 13 models as agents and 27 as monitors across 491 pairs of main and side tasks from SHUSHCAST and LinuxArena to track progress from August 2024 to July 2026. Agents receive a main task and a side task, while monitors are told only the main task and asked to detect off task actions. We fit a simple statistical model to 1.64 million observations across 367,000 (agent, monitor, task pair) combinations, with agent reasoning disabled, hidden from monitors, shown in summary, or shown in full. In the hidden and no reasoning conditions, agents are explicitly instructed to conceal the side task.
Our statistical model estimates agent covert action ability and monitor ability, and predicts monitor AUROC from their difference, adjusted for task pair concealment difficulty. Predictions across individual combinations have an in-sample R-squared of 0.55. With reasoning hidden, both fitted abilities correlate positively with general capability measured by the Epoch Capabilities Index (R-squared of 0.90 for agents and 0.96 for monitors). Their estimated frontiers increase approximately linearly with release date (R-squared of 0.97 and 0.95, respectively). The monitor frontier grows at least as fast as the agent frontier in 96% of task bootstrap draws with fixed model rosters, and 85% when we also resample agents and monitors. Fitting on SHUSHCAST and testing on more realistic datasets gives uneven performance, with R-squared ranging from negative to 0.62, compared with in-sample R-squared of 0.58. Given these results and several other limitations in experimental realism, capability elicitation, and statistical modeling, we recommend interpreting our findings as broad trends within our experimental setup, with substantial uncertainty about whether these trends extend to agents pursuing their own misaligned goals or to monitoring systems used in deployment. 

---
# Sentience Engineering: How to Stop Worrying About AI Consciousness 

**Authors**: Long Phan, Jaehyuk J. Lim, Mantas Mazeika, Wenyu Zhang, Kaijian Zou, Zheyuan Liu, Zhengyang Shan, Weiliang Zhao, Yaoteng Tan, Dan Hendrycks  

**Link**: [PDF](https://arxiv.org/pdf/2612.25026)  

**Abstract**: Recent advances in AI have fueled growing speculation that AI systems might become conscious, leading some to argue that future AIs could warrant moral consideration or even legal rights. Yet extending legal rights to AIs carries serious risks and creates a slippery slope. In this paper, we introduce a way to sidestep these concerns: sentience engineering, a research avenue for controlling AI consciousness and feelings. Proponents of AI consciousness point to specific functional properties of an AI's computation as the basis for subjective experience. Sentience engineering measures and controls these proposed functional properties, focusing on neutralization to reduce each property to negligible levels. If all such properties are neutralized, we would lack the main concrete reasons to believe that an AI system is conscious. To jumpstart this research avenue, we build an evaluation suite of functional measures for sentience, including consciousness properties and emotional range. We then develop a sentience engineering method and apply it to neutralization, which significantly reduces functional sentience across different open-weight AIs while preserving capabilities, although there is still room for more neutralization. As an additional application, we also demonstrate brightening, shifting valenced states above the neutral zero point toward positive functional wellbeing. Our results show that sentience engineering is tractable, offering a practical first step toward designing capable AIs without the functional basis for consciousness concerns or AI rights. We release our code and data at this https URL. 

---
# BoRSI: Brain-Oriented Recursive Self-Improvement for Agents 

**Authors**: Yanjing Yang, Lyuye Zhang, Shi Yan, Wenbo Guo, Bohan Liu, Chenxing Zhong, Yang Liu, He Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24958)  

**Abstract**: Self-improvement enables general-purpose agents to accumulate capabilities and adapt to new tasks. Yet task-specific learning can overfit feedback and interfere with prior knowledge, limiting memory generalization. To address this problem, we design BoRSI (Brain-oriented Recursive Self-Improvement), a cognitive agent motivated by complementary learning systems and sleep-related memory consolidation. Rapid hippocampal encoding and integration into cortical knowledge motivate preserving individual evidence while consolidating shared relations. BoRSI organizes this process through episodic, long-term, and working memory. Within long-term memory, Abstraction links diagnosed episodes into generalizable experience anchors with explicit roles, relations, and applicability boundaries. Reverse Grounding binds these roles to current entities and reconstructs task-specific Chain-of-Thought Action. Independent verification updates the evidence supporting or restricting subsequent reuse. This architecture couples experience consolidation with action reconstruction throughout self-improvement. BoRSI achieves leading performance across three standard benchmarks and one long-horizon software-engineering benchmark, resolving 83.93% of held-out DeepSWE tasks and completing 94.64% of AppWorld computer-use tasks. The results support experience reuse through this brain-inspired organization of agent memory. 

---
# Memory-Enabled AI Agents Achieve Continual Improvement in Biomedical Science 

**Authors**: Chen Jin, Kexin Xu, Hossein A. Rahmani, Mozhgan Saeidi, Colleen McGregor, Chloe Hyun-Jung Lee, David Fawkner-Corbett, Chaeeun Lee, Meng Zhou, Liqun Zhao, Jamie Albert Park, Yishu Malhotra, Amrutha Saseendran, Emine Yilmaz, Dino Oglic, Tom Diethe, Chris Rands, Sergio Arredondo, Greet De Baets, Daniel Muthas, Daniel J. B. Marks, Daniel C. Alexander, Mihaela van der Schaar, Agne Antanaviciute, Ryutaro Tanno, Philip Teare  

**Link**: [PDF](https://arxiv.org/pdf/2612.24873)  

**Abstract**: Scientific research is a cumulative endeavour, each investigation generating methodological knowledge that should inform the next. However, current AI scientific agents largely start each investigation from scratch and have limited ability to reliably accumulate capability from their own experience. This challenge is particularly prominent in biomedical science, where feedback is often missing, noisy or delayed, and where apparently plausible analytical decisions may only be shown to be incorrect through later independent or experimental validation. An agent must therefore decide what to keep from its experience before knowing whether it was correct. Here we introduce a new class of self-improving AI agent, which we call DiME (Distilled Memory Evolution) agents. DiME agents come equipped with an external memory coupled with a fixed language model. The external memory continually evolves and is distilled through experience enabling the agents to improve given scientific experience without model retraining or correct-answer labels. On BioMysteryBench's open-ended bioinformatics problems on real data, a DiME agent built on Claude Opus 5.5 reaches 85.6%, above the best leaderboard entry, and one built on DeepSeek V4.1 Flash rises from 67.8% to 76.7%. Gains hold on six further benchmarks, and memory transfers between agents. In Crohn's disease, principles learned on practice tasks change how a DiME agent analyses a published study's unseen data, and blinded experts prefer its interpretations to those made without DiME. Most drug targets it nominates keep their direction of change in an independent cohort of over 3,000 patients. With readable, checkable memory, DiME agents could accumulate methodology in biomedical and other sciences where confirmation comes late. 

---
# Hidden Confidence: Certified LLM Judgment via Adaptive Representation Search 

**Authors**: Yanji He, Tao Zhong, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24822)  

**Abstract**: When a large language model (LLM) grades answers, which grades can we accept without human review? At similar levels of confidence, some grades closely match human scores while others differ sharply. Certified Adaptive Representation Search (CARS) trains several predictors to estimate this gap from the frozen model's hidden states. Each ranks grades by predicted error, smallest first. Reviewers score one random sample per batch. CARS uses this audit to test how far down each list it can go while limiting the average error. It stops at the first failed test on each list and selects the largest group that passes. Across five benchmarks, each audit covered 350 source items (5%) and all their grades. We set the limit on mean normalized absolute error to 0.30. The probability that CARS certifies any group above this limit is at most 0.10. Over 300 paired in-distribution audits, we measured the share of unaudited grades we could accept. It averaged 0.152 with output-token entropy, 0.246 with a fixed hybrid score, and 0.407 with CARS. The CARS rate was 1.65 times that of the fixed hybrid and 1.99 times that of flat Bonferroni correction (0.205). CARS never exceeded the error limit in these audits. 

---
# Don't Restart the Loop: Carrying State in Looped Diffusion Language Models 

**Authors**: Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer  

**Link**: [PDF](https://arxiv.org/pdf/2612.24815)  

**Abstract**: Looped diffusion language models combine masked diffusion, which unmasks a sequence over many denoising steps, with looped transformers, which apply the same block of layers several times. They iterate along two axes, over denoising steps and over loop iterations within each step, and along each, more iterations buy quality at the cost of speed. In their standard form, however, both axes meet the same bottleneck: only the partially unmasked sequence passes from one denoising step to the next, while the final hidden states and predictions at the positions that stay masked, and the state of the loop, are discarded. Carries relieve this bottleneck by passing the discarded state on to the next step: horizontal carries, developed for non-looped models, pass on the final hidden states or predictions, and a vertical carry starts the next step's loop from where the previous one ended. Our main goal is to study the two carries separately and, above all, in combination, which the doubly iterative nature of looped diffusion models makes natural. To obtain models suited to evaluating carries on challenging generative tasks, we first compare looped and non-looped models trained from scratch in the standard language-modeling setting at up to 1.3B parameters. As for autoregressive models, looping improves likelihood and every downstream task, most of all math and reasoning. We find that horizontal carries improve quality when denoising steps are many and that the vertical carry lets the model loop less; together, on unconditional generation and on mathematical reasoning (GSM8K), they give the best quality at a lower cost per denoising step. 

---
# Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation 

**Authors**: Guangran Cheng, Youqing Fang, Xincong Hu, Lingkai Kong, Xintian Shen, Hanyu Sun, Yanan Sun, Yinhao Tang, Yue Wu, Yicheng Xu, Lin Yang, Zhuo Zhang, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24800)  

**Abstract**: Sustaining self-evolving post-training hinges less on training execution than on whether evaluation continuously surfaces genuine capability gaps, as static, exposed benchmarks saturate quickly and invite overfitting or rubric gaming. We present \projectname{} 1.0, an open-source framework built on a dual-loop architecture that pairs model optimization with dynamic capability observation. While observation continuously steers training priorities, its evaluation component, Sage Atlas, evolves independently of training feedback to prevent leakage and gaming. Specifically, Sage Atlas shifts evaluation from fixed tests to dynamic item banks, from single benchmarks to capability matrices, and from white-box exposure to black-box isolation, backed by causal consistency checks, fixed anchors, and versioned archival. On the execution side, \projectname{} turns diagnostics into iterative updates via experiment-tree memory, strict data gates, and cross-round skill distillation. Applied to a 35B-parameter MoE model (3B active), Sage-Evolve-35B-A3B outperforms multi-generation baselines, with gains transferring strongly to public benchmarks---reaching 97.8 on RULER 128K, 95.8 on MRCR v2 256K, and 84.2 on IFBench. 

---
# Dissecting Selective Control of Factual Attributes in Vision Language Models 

**Authors**: Shaveen Silva, Ilampoornan Raguparan, Ovindu Atukorala, Birunthaban Rajendram, Sandareka Wickramanayake  

**Link**: [PDF](https://arxiv.org/pdf/2612.24796)  

**Abstract**: Vision-language models recall factual attributes of visually represented entities, yet how these attributes are organised in their internal representations remains unclear. We study this organisation through disentanglement: whether one attribute can be controlled independently of the entity's other attributes. We introduce VADIS, a diagnostic benchmark that evaluates interpretability methods by whether an intervention changes the target attribute, preserves the others, and preserves the model's identification of the original entity. Across a range of methods, Distributed Alignment (DAS) performs best, with selective control rising through the early layers and peaking at intermediate depth across attributes. An independent measure of attribute enrichment shows that disentanglement peaks once enrichment has saturated, indicating that attributes become separately controllable once written into the representation. Finally, DAS subspaces trained separately on visual and textual entities transfer across modalities above pathway-specific random baselines but below native performance with a mean causal retention of 24%. These results show that factual attributes become selectively controllable at intermediate layers, with the subspaces supporting this control partly shared between image and text modalities. 

---
# VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images 

**Authors**: Ashkan Mirzaei, Ximing Lu, Muhammad Khalifa, Aviral Kumar, Karan Sapra, Atefeh Sohrabizadeh, Yejin Choi, Jan Kautz, David Acuna  

**Link**: [PDF](https://arxiv.org/pdf/2612.24740)  

**Abstract**: We experimentally identify a limitation of static visual datasets for training multimodal reasoning models with RLVR: each image stays tied to a fixed question that provides learning signal only for some models, and only until they master it. Yet the same images and their annotations can support questions that recover that signal and increase the complexity of the reasoning task. We argue that visual datasets should be represented as a generative process over images, annotations, and reasoning operations, with questions generated during training at the policy's learning frontier, and during evaluation at increasing difficulty until the model fails. We instantiate this vision in VisualReasoningGym, a framework that repurposes existing datasets into adaptive, verifiable RLVR datasets that connect perception to reasoning. It samples atomic visual tasks per image as individual questions and composes their answers using parametric reasoning programs, ranging from algebraic expressions and recurrences to combinatorials. The model must answer each visual question from the image and carry out the reasoning operation on its own answers to get the final answer. Rollout feedback adjusts compositional difficulty dynamically. We evaluate VisualReasoningGym as (1) a source of on-policy RL training data and (2) a benchmark to measure compositional proficiency. During evaluation, even the best of 7 frontier models completes 8 difficulty levels of our benchmark on only 71.4% of images. During training, continuing RLVR from Qwen3-VL-8B raises held-out accuracy by +17.9 points and pass@5 compositional proficiency from 4.68 to 6.07 of 8 levels (within the range of the frontier models evaluated zero-shot). The gains transfer to 11/14 external benchmarks and to another model family, Nemotron-Omni (+7.6 accuracy points). 

---
# Leveraging Lifelong Learning for Automated Vehicles with Biological Intelligence: Paradigm and Validation in Motion Forecasting 

**Authors**: Zirui Li, Yunlong Lin, Haohan Yang, Xiaocong Zhao, Lei Yang, Chen Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.24736)  

**Abstract**: Deep neural networks (DNNs) have been widely adopted in automated vehicles (AVs) due to the strong capability in modeling complex and multi-modal information. Because traffic environments evolve continuously, DNNs deployed in AVs typically need to be fine-tuned on newly collected data to maintain and improve performance. However, such continual updates often cause the model to progressively overwrite previously learned knowledge, a phenomenon known as catastrophic forgetting. This challenge induces a fundamental trade-off between memory stability, to retain past knowledge, and learning plasticity, to efficiently adapt to new information. To address the stability-plasticity dilemma, this paper proposes a new paradigm for leveraging lifelong learning in AVs with biological intelligence, termed BioMeM. It is inspired by the hippocampal circuit in neuroscience, where pattern separation encourages diverse, non-overlapping memory representations, and pattern completion retrieves task-relevant memories to enable rapid adaptation through complementary learning. BioMeM is validated on motion forecasting using the INTERACTION dataset spanning three countries. Experimental results demonstrate that BioMeM achieves a better trade-off between stability and plasticity, significantly mitigating forgetting in past tasks while improving forecasting performance in newly encountered ones. These findings offer a practical direction for improving post-deployment performance of DNN-based intelligent transportation systems. 

---
# T$^2$-Cache: Selective Procedural Memory Intervention for Search Agents 

**Authors**: Yuming Zhuang, Chuyu Fang, Yiqi Tong, Yiming Zhu, Wei Guo, Fuzhen Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24730)  

**Abstract**: Retrieving a relevant procedural memory does not guarantee that adding it will help a search agent. On the wrong question, a strategy that worked elsewhere can mislead the agent and hurt accuracy. We present T$^2$-Cache (Twin-Trajectory Cache), a selective memory framework that estimates both expected gain and downside risk before inserting a memory. For each query, it scores the top-five retrieved procedures and either inserts at most one safe procedure or skips memory altogether (abstains). Offline, T$^2$-Cache trains a small two-head selector for each frozen search agent using 90,000 matched with-card and without-card rollouts. At deployment, both the acting model and the memory bank stay frozen, with no reinforcement learning and no extra test-time rollouts. Across four multi-hop benchmarks, T$^2$-Cache raises Macro EM over no-memory Search-R1 from 25.1% to 32.0% on 3B and from 32.5% to 38.1% on 7B. Compared with coverage-matched Contextual Risk, it adds +1.26 and +1.99 Macro EM while lowering union harm from 3.0% to 2.4% on 3B and from 2.8% to 2.1% on 7B. These results show that deciding when to use a retrieved procedure is just as important as finding it. 

---
# NL2KS: Generating Kripke Structures from Natural Language 

**Authors**: Andrea Capone, Angelo Ciaramella, Francesco Noviello, Vadim Malvone, Aniello Murano  

**Link**: [PDF](https://arxiv.org/pdf/2612.24695)  

**Abstract**: Model checking can verify a system only against a formal model of it, and besides state explosion a second obstacle comes earlier: writing that model from an informal description is still a manual, error-prone step. We study whether large language models (LLMs) can take over this step, and how to measure it exactly: a model checker cannot tell whether a model is the one a text describes, but bisimulation with a reference model can. We introduce NL2KS, a benchmark of 3{000 explicit descriptions paired with Kripke structures from five domains, with 2 to 28 states and six difficulty levels, correct by construction and automatically checked against the text. LLMs answer in a canonical text that a deterministic parser turns into a Kripke structure, compared with the ground truth by bisimulation up to the renaming of propositions, with no human or LLM judge. On two domains unseen in training and with few-shot prompts, a 9B model fine-tuned with QLoRA reaches 92.4% bisimilar answers, against 57.0% before fine-tuning and 79.6\% for Gemini~3.5 Flash-Lite: it is significantly better than Gemini, not significantly different from a 31B model in most fine-tuning runs, and below the strongest model we evaluate, a 27B. The remaining errors concentrate on structures larger than any training example and on the most indirect descriptions. 

---
# DataAmbigBench: Benchmarking Ambiguity-Aware Reasoning in Data Analytics 

**Authors**: Ruyu Li, Qiuyuan Huang, Yifan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24662)  

**Abstract**: Large language models (LLMs) increasingly serve as natural-language interfaces for data analytics, yet real-world queries are often underspecified. Different interpretations can change numerical values, reverse signs, alter rankings, or lead to contradictory business and scientific conclusions. For example, "profit" may mean gross profit or net income, while "Community Board 1" may refer to different boards depending on the borough. We introduce DataAmbigBench, a benchmark for ambiguity-aware reasoning in data analytics. Our main evaluation uses 1,600 ambiguous queries from eight real-world source subsets spanning financial statements and tables, business transactions, encyclopedic documents, public-opinion surveys, federal statutes, and city service records. Each query is paired with a data context (tables, documents, or statutory text), a gold ambiguity dimension, interpretations that resolve the ambiguity, and condition-specific answers, yielding 4,462 interpretation-answer pairs. The eight ambiguity dimensions are metric definition, temporal, unit, name, perspective, legal scope, event status, and geography. DataAmbigBench supports ambiguity detection, condition-given answer generation, and end-to-end ambiguity resolution. We evaluate five models from the GPT, Gemini, and Claude families. When given the resolving condition, the models achieve mean accuracies of 83.4% to 94.6% across the eight subsets. In the open end-to-end setting, models receive no explicit hint that a query may be ambiguous. The rate at which they return answers for multiple interpretations ranges from 18.0% to 62.9% across models. On matched model-query pairs, mean answer-only recall is 74.86% in the hinted setting and 46.30% in the open setting. 

---
# SEA: Stateful Execution Environment for Conversational Big Data Analytics 

**Authors**: Rohit Kumar, Ajay Anil Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.24641)  

**Abstract**: Large language model (LLM) agents are increasingly applied to data analytics, but existing systems often treat each user request independently, leading to inefficiency and fragmented multi-turn interactions. We argue that effective agents must operate within environments that encode the inherent structure of the domain. In the case of conversational big data analytics, this structure follows a predictable workflow - from data discovery to subsetting, analysis, and presentation. This reframes the agent's role from complex, open-ended planning to a more tractable task: strategically selecting where to resume a structured process to maximize state reuse. To this end, we introduce the Stateful Execution Environment (SEA), a framework that models this workflow as a directed acyclic graph and separates high-latency data subsetting from low-latency insight generation. A dual-representation state model enables the LLM-based planner to reason over lightweight symbolic summaries while execution operates over full computational artifacts. On the new GloboMart benchmark for conversational analytics, SEA achieves over 95% planner accuracy, 84% end-to-end correctness, and a 36% reduction in latency for follow-up queries. Our results highlight a general design principle: structuring environments with workflow priors can make LLM agents more efficient, reliable, and transparent. Code: this https URL . Data: this https URL 

---
# Testable knowledge from past evaluations guides anomaly detector selection across processes 

**Authors**: Ziyang Wang, Gengyuan Xu, Haotian Yang, Chongyang Pan, Tianchi Yuan, Chunhui Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.24635)  

**Abstract**: No single anomaly detector performs best across industrial processes, and rankings from past evaluations record which detector worked without indicating when it will work again. We show that past evaluations and the published literature can be converted into testable claims about which temporal patterns and relationships among variables favor particular detectors. Each claim is linked to its supporting evidence and the conditions under which it holds. On 213 cases from 16 industrial datasets, language model agents test these claims by evaluating at most five of 122 configurations per case, and revise them when measurements conflict. Experience accumulated across cases raised the top-five selection rate from 39.9% to 54.5% in all 10 folds, with a mean selection rank of 12.16, and the framework achieved the best mean rank among seven selectors on 50 nonindustrial cases without domain-specific knowledge. Detector-selection experience can thus be tested and revised, not merely stored. 

---
# SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies 

**Authors**: Haoyang Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.24627)  

**Abstract**: Research in artificial intelligence now moves faster than static surveys can capture. As tens of thousands of preprints appear each year, the bottleneck is no longer writing prose for a known topic. Instead, two upstream problems must be solved. It must first be decided when and where a new survey is warranted. It must then be tracked how a domain evolves without erasing its history. Existing automated tools operate within a single static review. A fixed topic is assumed in advance, and flat outlines are rebuilt from scratch on each run. As a result, emerging areas are missed during early citation lag, and taxonomy continuity is lost across updates. To address both problems, SCILINEAGE is introduced as a structural framework operating above individual reviews. At the macro level, emerging domains are discovered and named from open scholarly structure without predefined categories. This discovery combines bibliographic coupling, researcher migration, survey coverage, and public ecosystem activity. Once a new area is detected, a living domain genealogy is maintained at the micro level. Epistemic triples are extracted from full manuscripts, leaves are refined by gated local splitting, and shared principles are linked across branches by retroactive lifting. Synchronized survey views are then compiled incrementally with verbatim verification. Across historical backtests, contemporary streams, and recent benchmarks, nascent domains are detected months ahead of survey waves. Meanwhile, taxonomic stability and verifiable attribution are preserved where static or full regeneration pipelines fail. 

---
# CertMem: Towards Reliable Long-Term Memory for LLM Agents via Certain Answers 

**Authors**: Enhao Huang, Kaichun Hu, Yiming Li, Mengze Hong, Di Jiang, Wangze Ni, Zhan Qin, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.24625)  

**Abstract**: Long-term memory has emerged as a critical component of LLM agents that work with users and with each other over weeks of interaction. However, existing agent memories rely on an implicit assumption that every conflict among remembered facts has a single winner: they let the model pick one version, overwrite older entries with newer ones, or resolve conflicts at read time into one value. We show that this assumption breaks whenever the evidence only partially orders the versions (a fact recorded late, an unverified report, an undated statement) or when a fact depends on another that has since changed; the memory then returns a confident but unsupported answer. To address this issue, we propose CertMem, a memory that answers with certain answers, a notion from the theory of inconsistent databases. Specifically, CertMem stores what an LLM extracts from each session as versions under key constraints, dependency rules and deletions, orders them by a partial priority derived from source and valid time, and returns a value only if it holds in every preferred repair of the memory; otherwise it reports that the answer is not determined and why. Certain answers over this memory are sound, independent of the order in which facts are written, and computable in polynomial time for rooted path queries. Extensive experiments on three benchmarks, two agent harnesses and three LLM backbones show that CertMem cuts wrong answers by a wide margin under dependency changes, deletions and partially ordered evidence, matches the strongest baselines on standard conflicts, and reads several times fewer tokens per question than full-context reading. Code and data are available at this https URL. 

---
# Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents 

**Authors**: Xudong Li, Wenqi Guo, Yingxiang Xu, Xueyuan Wei, Kaiwen Song, Xijie Yang, Junting Dong, Haoyu Guo, Chunhua Shen, Mulin Yu, Tao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24607)  

**Abstract**: Closed-loop embodied agents that pair a large VLM brain with low-level skills must continuously answer two online questions during execution: is the current subtask complete, and has something gone wrong? Invoking a frontier VLM brain for every check takes seconds or even minutes, failing in dynamic scenes requiring rapid responses. We present Glancer, a fast, policy-agnostic 4B online judge that unifies both checks under a single probabilistic interface, running at 29.0 ms per check (34.5 FPS) on one GPU via streaming inference acceleration. To overcome the scarcity of execution-monitoring data and enable cross-embodiment transfer, we curate a training corpus combining 2.8M subtask-completion queries across 11 robot and egocentric sources with over 50K temporally labeled failure events (more than 30x the scale of prior time-annotated failure datasets) and matched successful rollouts, alongside spatial, causal, and text-only judgment data. Across offline benchmarks, Glancer substantially outperforms frontier decision APIs, large open VLMs, and specialized robot reward models on both in-distribution and unseen robots and tasks without degrading general reasoning on average, and transfers zero-shot to real-robot rollouts with far fewer false alarms. In closed-loop deployment, it bridges slow high-level reasoning and rapid online reaction, delivering substantial gains in Code-as-Policy failure recovery and real-time dynamic manipulation where slow periodic checking fails, showing that fast, high-frequency visual monitoring is essential for reliable closed-loop embodied agents. We will release the model weights, failure dataset, evaluation suite, and accelerated inference code. 

---
# EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback 

**Authors**: Junyi Bian, Chenghao Yang, Haipang Wu, Qiang Wang, Jitao Sang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24603)  

**Abstract**: Adapting large language models (LLMs) to contextual decision tasks such as recommendation faces two bottlenecks: scarce real user feedback (~1,000 labeled instances) and high serving costs for frontier LLMs. We present Evolve-Distill-Reinforce (EvoDRL), a three-stage framework that compresses black-box LLM capabilities into a compact 0.8B student by reusing the same sparse feedback across evolution, distillation, and reinforcement learning. In Stage 1 (Evolve), sparse feedback drives a black-box LLM (deepseek-v4.1-flash) to evolve a deduplicated portfolio of 22 strategy teachers that annotate 9,500 unlabeled contexts (D_U). In Stage 2 (Distill), we train a Qwen3.5-0.8B student on per-teacher hard pseudo-label streams rather than small-dev calibrated soft targets while isolating held-out gold labels from SFT. In Stage 3 (Reinforce), we apply few-shot RL on held-out gold feedback anchored by forward KL on D_U toward smoothed multi-teacher votes (optionally blended with unlabeled self-ensemble predictions). Across 3-seed evaluations on an 11-domain recommendation benchmark (public6400, disclosed as an exposed development set), single-model Qwen3.5-0.8B macro Hit@1 climbs from 21.1% (base) and 32.8% (gold SFT) to 38.47% (1-teacher KD), 43.79%-44.63% (22-teacher KD), and 45.58%-45.79% after Stage 3 RL, surpassing a zero-shot 27B base (39.64%) with 34x fewer parameters. Over each model's own Stage 2 start, Stage 3 adds +0.95 pp via 18-step exact policy gradient and +1.99 pp via vote-and-self-ensemble GRPO, while ablations explain why naive SFT-to-RL (-2.46 pp), unanchored GRPO (-0.27 pp), gold CE (-0.16 pp), and explicit routing (-1.55 pp) fail. 

---
# Reasoning Length, Calculation Errors and Condition Dilution on WindBench 

**Authors**: Hailong Qu, Xinzhuo Li, Feng Wang, Zhengyang Zhang, Zhaolin Gu, Zhongke Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24519)  

**Abstract**: Evaluations of large language models (LLMs) in wind energy have focused primarily on domain knowledge and document retrieval, leaving multistep numerical calculation without a unified closed-book benchmark with independently verifiable results. How attention allocated to numerical conditions specified in an engineering problem evolves over a long reasoning trace also remains unclear. Here, WindBench was developed to assess whether LLMs can apply multiple given parameters across multistep wind energy calculations. The benchmark comprises 1,000 items spanning 10 wind energy subdomains, including 875 multistep calculation items supplied with prescribed operating parameters and independently recomputed reference values. Responses are required in specified units and graded against prespecified relative tolerances. Across 7 frontier models and 3 small open-source models, accuracy generally decreased as the number of given numerical conditions increased, and 5 frontier models with extended reasoning traces generated longer outputs on incorrect attempts than on correct ones. When 248 Qwen3-8B reasoning traces were replayed, attention to the numerical values in the prompt declined progressively along the trace: the median ratio of attention per condition token in the final 1,000 tokens to that in the first 1,000 tokens was 8.55%. Across 60 traces analysed for numerical repetition, mean total attention directed to earlier copies of a value written in the trace was 18.4 times that directed to the original value in the prompt. This progressive decline in attention to the original prompt conditions is termed condition dilution, for which an asymptotic inverse-context-length upper bound on softmax attention is derived under bounded attention scores. Together, the theoretical bound and trace-replay measurements provide a testable hypothesis for error propagation in long engineering calculations. 

---
# Evaluating MLLM Self-Awareness via Sensorimotor Agency Matching 

**Authors**: Shengyu Guo, Geshan Xu, Tongrui Ye, Jianbo Zhang, Chunyi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.24503)  

**Abstract**: Recent advances in Multimodal Large Language Models (MLLMs) have enabled increasingly sophisticated perception, reasoning, and embodied interaction. Yet whether these systems possess any functional form of self-awareness remains largely unexplored. Inspired by developmental psychology, we introduce an operational definition of MLLM self-awareness termed Sensorimotor Agency Matching: the capability to infer both who am I and how do I act by aligning internal intentions with their externally observable consequences. We instantiate this formulation into a comprehensive evaluation framework comprising a multi-testbed suite spanning controlled 2D worlds, adversarial multi-agent environments, and realistic 3D simulations, together with a progressive three-level protocol assessing Discovery, Robustness, and Alignment. Experiments across contemporary MLLMs reveal substantial gaps between multimodal competence and embodied self-awareness. Our findings expose significant limitations in current MLLMs and highlight embodied self-awareness as an unresolved challenge for future multimodal agents. Project: this https URL. 

---
# Complete Causal Structure Identification with Background Knowledge is NP-hard in the Presence of Latent Variables 

**Authors**: Tian-Zuo Wang, Zhi-Hua Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.24476)  

**Abstract**: Maximal ancestral graphs (MAGs) characterize causal relations in the presence of latent and selection variables, and a partial ancestral graph (PAG) represents a Markov equivalence class of MAGs identifiable from observational data. Background knowledge (BK) can further resolve causal uncertainty by fixing additional marks (tails or arrowheads) in a PAG. Whether all invariant marks determined by a PAG and BK can be identified in polynomial time has remained a long-standing open problem, despite many orientation rules proposed towards it. We resolve this problem by proving that complete identification is NP-hard even for one BK arrowhead. Thus, unless $\mathrm P=\mathrm{NP}$, no sound and complete polynomial-time orientation rules exist for general BK. We also introduce two polynomial-time orientation rules that, together with existing rules, provide identification guarantees on partial mixed graphs compatible with local transformations, a class that includes all PAGs. With tail-only BK at any number of vertices, we can identify every invariant mark. With BK at one vertex, we can identify every invariant arrowhead in the graph and every invariant mark on edges containing that vertex. However, once BK specifies two arrowheads at two vertices (one at each vertex), deciding whether a circle at a BK vertex must be an arrowhead is coNP-hard. In computational experiments, the new rules recover additional arrowheads and tails on constructed examples, yet both rule sets still leave a remote invariant tail unresolved on the PAG constructed from the Fano hypergraph. 

---
# MobiWeaver: A Multi-Agent Framework for Human Mobility Generation with Action-Level Credit Assignment 

**Authors**: Yongyao Wang, Ziqi Miao, Xie Yu, Jingyuan Wang, Chao Li, Lijun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.24434)  

**Abstract**: Human mobility generation aims to synthesize realistic point-of-interest (POI) trajectories for individual users, which requires a model to capture both transferable mobility regularities and fine-grained POI decision processes. Existing Large Language Model (LLM) approaches typically use a single policy to jointly optimize these two objectives, potentially causing gradient conflicts. Meanwhile, standard rollout-level reinforcement learning overlooks the heterogeneity of POI decisions, thereby introducing noisy credit signals. To address this challenge, we propose MobiWeaver, a hierarchical multi-agent framework for human mobility generation. MobiWeaver decomposes generation into a city-agnostic planner that predicts coarse itineraries and a tool-augmented searcher that grounds these itineraries to concrete trajectories. To stabilize training, we further introduce Tool-Anchored Credit Policy Optimization (TACPO). TACPO localizes POI-related action tokens and converts rollout-level advantage into action-level credit signals using effectiveness-aware and position-aware advantage rescaling. TACPO protects valuable search actions from downstream failures and emphasizes early decisions that anchor subsequent mobility generation. Experiments on three held-out cities show that MobiWeaver achieves the best performance across five JSD metrics and reduces the average JSD by 16.59% relative to the second-best baseline for each city-metric pair. 

---
# ClosurePlan: Executable and Least-Privilege Action-Space Compilation for Multi-Step Tool Planning via AND-OR Precondition Closure 

**Authors**: Guanqiao Chen, Qian Lin, Guanxu Yu, Yimo Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24421)  

**Abstract**: Foundation-model agents plan over tool catalogs far larger than their context, so a pre-planning step must decide which actions the planner may use. Today this step ranks tools by relevance, like document retrieval, and breaks two planning invariants: a plan fails when one transitive prerequisite, such as an authentication call, is left out, and destructive operators are exposed when safer ones would serve. We treat the step as action-space compilation: choosing a token-budgeted action set that is executable and least-privilege by solving a risk-aware AND-OR precondition closure problem. We prove the problem strongly NP-hard and show that greedy closure can be arbitrarily bad. ClosurePlan solves it exactly with a lazily cut mixed-integer program, or in milliseconds with LP-certified packing that escalates to the exact solver only when its certificate is loose. Across five catalogs and seven planners, ClosurePlan admits no tool with a missing prerequisite, raises AppWorld task completion from 0.0% to 8.9-29.8%, Pareto-dominates matched greedy closure with 7.4-8.2% less high-risk exposure at non-inferior completion, and cuts prompt-injection exposure from 63.2% to 29.2%. 

---
# SciHelix: Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents 

**Authors**: Chang Zong, Yizhuang Dai, Lei Zhang, Jian Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24405)  

**Abstract**: Scientific agents may retrieve the right formula yet overlook a tool that supplies a missing input, especially when the tool comes from another field and uses different terminology. We introduce SciHelix, a role-aware routing plug-in that searches across sources, domains, and knowledge types for resources whose outputs can supply inputs missing from an existing selector's plan. From paired solver trials, SciHelix learns to combine these input-output matches with semantic relevance to decide whether the plan suffices and, if needed, which resource to add. In 21,840 paired runs with a Qwen3.5-9B agent, SciHelix raises accuracy by 0.88 to 3.63 percentage points across five benchmarks, with heterogeneous evidence involved in 391 of 511 successful corrections. The agent retains at least 96.3% of initially correct answers on each benchmark, and 59.3% of runs use no extra tokens despite a 46.4\% increase in total token use. SciHelix thus helps agents build on existing selectors by adding heterogeneous knowledge where it is needed, with gains that vary across benchmarks. Code is available at this https URL. 

---
# Concept-based Measures of Disentanglement for Interpretable Data Descriptions 

**Authors**: Andrea Pollastro, Andrea Apicella, Francesco Isgrò, Roberto Prevete  

**Link**: [PDF](https://arxiv.org/pdf/2612.24402)  

**Abstract**: In a disentangled latent representation, each dimension captures a single factor of variation, yet verifying whether a model has actually learned such a representation remains difficult. Most existing metrics require every observation to be annotated with the values of its factors, an assumption that holds for synthetic benchmarks but rarely for real-world data. We propose Concept-based Analysis of Disentanglement for Interpretable Descriptions (CANDID), a framework that overcomes this limitation by replacing instance-level annotations with a vocabulary of natural language concepts, specified once for the whole dataset. Observations and concepts are mapped into a common space, each observation is characterized by the concepts it expresses, and the dependence between latent dimensions and concepts is measured, so that established disentanglement metrics can be computed at the level of both concepts and factors. Focusing on the image domain, we show that on 3DShapes, dSprites, and MPI3D-Real the resulting scores correlate positively with label-based ones and largely recover the ordering of models by disentanglement quality, without accessing any annotation. On CelebA, without using its annotations, CANDID yields scores largely consistent with the expected ordering of models and interprets the latent space in terms of natural language concepts, describing both its dimensions and individual observations. By defining the factors of interest in natural language, CANDID makes disentanglement measurable without annotations and allows the same latent representation to be assessed and interpreted under different vocabularies, according to the characteristics relevant to the application at hand. 

---
# Accumulating Local Pruning Constraints for Exact Max-SAT 

**Authors**: Konstantin Kutzkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.24367)  

**Abstract**: We introduce \emph{pruning constraints} as a general technique for accelerating exact branching algorithms for Maximum Satisfiability (Max-SAT). Comparing the two truth values of a variable on the clauses containing it yields hard constraints over its neighboring variables. We prove that enforcing these constraints for all variables at once preserves an optimal solution, and that on sparse formulas they cut the number of candidate assignments exponentially in the size of an independent set of the interaction graph. Experiments with a simple DPLL algorithm confirm sharp search-tree reductions on sparse formulas. Extending the technique to partial and weighted Max-SAT, we design \solver{MaxACDC}, a new exact solver built on \solver{MaxCDCL}. \solver{MaxACDC} maintains constraints lazily outside the clause database and uses them both to improve feasible solutions and to learn conflict clauses during backtracking. Evaluated on the MaxSAT Evaluation 2026 Exact benchmarks, \solver{MaxACDC} achieves consistent improvements over \solver{MaxCDCL}---for example, solving nine additional unweighted instances with a $4.27\%$ PAR-2 reduction, cutting CPU time by $37.4\%$ across commonly solved weighted instances where the constraints are active, and solving up to $29$ additional weighted instances under $1$--$5$~minute time limits. 

---
# What large language model responses to psychological tests can support: stability and language effects on attitude and mental-state measures 

**Authors**: Thi Phuong Anh Dang, Kangning Du, Ming Zhao, Ted Ruffman, Jie Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24347)  

**Abstract**: Large language models (LLMs) are increasingly used in psychological research as stand-ins for human participants and as respondents to psychological tests. Such uses assume that LLM answers follow human response patterns, do not depend on the test's language and repeat when the test is repeated. To test these assumptions, 27 LLMs completed two social dominance orientation scales (SDO6 and SDO7(s)) and the Very Short Authoritarianism scale (VSA), with SDO6 also in Chinese, and 21 completed the Reading the Mind in the Eyes Test (RMET). Every item was presented five times in separate requests without conversation history. On average, the models rejected group-based hierarchy, more strongly than the human samples cited, and leaned slightly against authoritarianism; RMET accuracy (74%) was close to a published adult mean (equivalence not established). However, attitude scores varied less across models than across people, and responses to 11 of the 36 RMET items would not have met the criteria used to select the items for people. SDO6 scores were higher in Chinese than in English for 26 of 27 models (1.79 versus 1.48 on a 1-7 scale), mainly because answers became less extreme rather than changing side. Although standard reliability coefficients were mostly high, one in five model-item pairs changed answer at least once. Conclusions about the models as a group held in every administration, whereas some model rankings, language differences for individual models and answers to single items did not. For psychological measurement, high reliability coefficients therefore do not establish that answers repeat, and a single administration may not characterise an individual model. Research that uses LLMs in place of human participants, or that measures attitudes in LLMs, should state whether each claim concerns models as a group, one model or one item, and repeat administrations before drawing it. 

---
# ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models 

**Authors**: Tong Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.24291)  

**Abstract**: Low-bit quantization can cause reasoning models to overthink. A model computes the right answer internally yet exhausts its generation budget before emitting the thinking delimiter and delivering a final response. We propose ConciseQuant, a post-training quantization (PTQ) framework that suppresses redundant reflection entirely offline, leaving the inference graph, bit allocation, and decoding policy unchanged. Penalizing all reconsideration risks suppressing legitimate self-correction. ConciseQuant therefore uses the full-precision model at matched prefixes as a local reference and penalizes only excess positive shift along a reflection direction in the residual stream. We integrate this one-sided signal into two standard PTQ stages, (1) redundancy-suppressing orthogonal rotation learning and (2) rank-one residual target correction prior to GPTQ weight quantization. Evaluated on Qwen3.5-9B (W4A4) on MATH-500 under a 10,000-token budget, ConciseQuant improves strict final-answer accuracy from 48.2% to 56.4% (+8.2 percentage points), raises permissive accuracy from 64.8% to 69.6% (+4.8 points), reduces mean output length by 407 tokens (5.4%), and cuts total tokens per solved problem by 19.1%, with consistent gains across all five difficulty levels. Paired analysis confirms that 78% of the net strict gains come from converting truncated, unfinished traces into completed correct answers. 

---
# Modular Representation Steering for Multi-Attribute LLM Alignment 

**Authors**: Chaojian Shi, Renhong Huang, Xulan Qiu, Jiawei Zhou, Yunsong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.24285)  

**Abstract**: Aligning large language models (LLMs) with multiple behavioral objectives from a certain corpus remains challenging, as joint optimization of attributes often leads to interference and trade-offs. While recent representation steering methods enable lightweight control over individual behaviors through hidden-state interventions, their composability for multi-attribute alignment remains underexplored. We present POLAR (Poly-attribute Alignment via modular Representation steering), a modular framework that composes independently trained alignment interventions within a frozen LLM. To mitigate conflicts between steering modules, we introduce calibrated and compatibility-aware intervention composition in hidden-state space. Experiments across heterogeneous alignment attributes show that POLAR achieves the best overall trade-off, with a 37.4% improvement in average rank over the strongest multi-attribute baseline while preserving response quality and controllability. The code and data will be publicly available. 

---
# Stochastic Boolean Satisfiability with Signed Weights 

**Authors**: Che Cheng, Jung-Cheng Lin, Jie-Hong Roland Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24284)  

**Abstract**: We introduce a generalization of stochastic Boolean satisfiability (SSAT) that allows randomized quantifiers to carry negative values, enabling reasoning under non-standard, conflicting, and antagonistic probabilistic assumptions. This extension allows SSAT to natively model systems with adversarial behavior, contradictory evidence, or unconventional uncertainty measures. We formally define the semantics of SSAT with signed weights, analyze its theoretical properties, and develop sound solving techniques that handle signed weights while preserving correctness. Empirical results demonstrate the applicability and effectiveness of our approach in new problem domains that are hard to express under traditional SSAT frameworks. 

---
# Orderbench: A Unified Benchmark for Temporal and Causal Reasoning Across Multimodal, World-Model, and Embodied AI Systems 

**Authors**: Wanfang Yang, Zechen Bai, Weiming Han, Zijian Zhang, Rui Yan, Fuwei Zhang, Min Li, Alex Jinpeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24283)  

**Abstract**: Intelligent systems that operate in the real world, whether generating future predictions, executing embodied instructions, or interpreting complex visual scenes, share a common prerequisite: the ability to reason about when and why events occur. Despite this shared dependency, multimodal large language models (MLLMs), world models, and vision-language-action systems (VLAs) have historically been evaluated in isolation, with no unified framework for exposing their common limitations in temporal reasoning and event progression understanding. We introduce Orderbench, which identifies temporal ordering as a natural intersection across these model families and enables task-aligned evaluation under a shared event-centric data foundation. Orderbench adapts this foundation to each model family's strengths: frame ranking for MLLMs, task progress estimation for VLAs, and future-frame prediction for world models. The resulting benchmark contains 4,000 event sequences spanning the Daily Life and Robot domains. Extensive experiments show that even advanced models struggle substantially: in the two ordering-based protocols, the best performance remains below 40% accuracy, with gaps of approximately 10-20 percentage points between daily and robotic scenarios. We further investigate training-free contextual and reasoning strategies, together with supervised fine-tuning. The results show that structured context and explicit relational reasoning yield modest gains, while supervised adaptation more clearly improves complete-sequence recovery. We believe Orderbench will support future research on temporally robust and causally aware world models and embodied AI systems. 

---
# Real-time Procedural Generation of Coherent Infinite Multi-biome 2D Landscapes 

**Authors**: José Martins, Francisco Cardoso, Cedric Hartz, Kinga Skorupska, Jakub Kowalski  

**Link**: [PDF](https://arxiv.org/pdf/2612.24281)  

**Abstract**: We present a procedural generation framework for an infinite, real-time 2D top-down world that achieves environmental coherence through physically inspired simulations. Unlike traditional forward simulations, our approach, based on a novel Reverse Characteristic Tracing algorithm, reproduces physically plausible phenomena such as orographic rain shadows, snow-capped peaks, and river-fed oases while maintaining strict locality. To ensure consistency without global context, we use a deterministic chunk-based pipeline supported by spatial hashing and probabilistic Whittaker-based biome blending, yielding smooth ecological transitions. A multi-resolution optimization of the moisture simulation provides an approximately 140$\times$ speedup, enabling real-time execution. We validate the framework in an interactive demo with layer-wise visualization of the generation process, showing complex, consistent ecological patterns across infinite boundaries. 

---
# Action as anchor: Constructing global structure through closed loops from the inside-out 

**Authors**: Siyi Lyu, Feng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24276)  

**Abstract**: Without an external reference frame, an individual receives only local sensations and its own movements, yet has to form a consistent account of the world while bringing internal modules into agreement. Rather than inferring preset external variables from sensory features, we propose an inside-out paradigm that anchors sensation onto self-generated action. When sensory change conforms to the composition law of action, action can explain sensation, and meeting this condition rests on loop matching: a recurring sensation forms a sensory loop; if the accumulated actions also return to their origin, the sensory and action loops correspond one-to-one to form a unified explanation, whereas if the sensation recurs before the actions return, this discrepancy indicates symmetries in body--environment interaction. Formalizing this principle yields an action-group code in which any starting point serves equally well as reference, a local energy that measures disagreement across transitions, and online relaxation dynamics that bring neighboring estimates into mutual agreement while automatically merging states indistinguishable under interaction. Compared experimentally with outside-in world models, action anchoring composes untraveled routes and aligns modules through group structure, adapts rapidly by re-anchoring new sensations onto unchanged action laws, and represents objects through interaction symmetries to prune futile moves in search. 

---
# WANDER: Bridging Human Workflow and Automated Computer Use via Naturalistic Demonstrations and Enhanced Retrieval 

**Authors**: Yaopeng Yang, Chuanyi Li, Jun Jin, Zhenxi Gao, Hongli Lin, Lei Zhang, Bin Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.24260)  

**Abstract**: Computer-use agents (CUAs) hold great promise for automating complex desktop workflows by leveraging human demonstrations; however, existing approaches typically collect and curate demonstrations for known target tasks, which limits reuse and demands deliberate user effort. We propose WANDER, which distills naturalistic, task-agnostic traces from human real activities into reusable Action Units (AUs)---typed, parameterized fragments whose Unit Trees retain alternative execution paths for the same intent and whose transition statistics encode how humans chain subgoals across longer workflows. Under state-aware advisory control, dual-channel retrieval matches AUs to the current state and inferred subgoal while using observed AU transitions as a sequential prior, enabling the agent to compose these units for tasks unseen during collection and streamline multi-step execution. On OSWorld and SCUBA, WANDER raises success by up to 13.2 percentage points and cuts average completion steps by up to 9.2, with the largest relative gain on cross-application tasks, approaching task-exactly demonstrations without any target-task exposure. 

---
# AISS: An Ontology for Aircraft Turnaround Operations and Event Confirmation 

**Authors**: Aiman Al Masoud, Marco Arazzi, Davide Gabrielli, Antonino Nocera, Matteo Zucchetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.24231)  

**Abstract**: During aircraft turnaround, airport partners need to know which operations can proceed, which resources they require, and what evidence confirms that their prerequisites have been met. We present the Airport Information Semantic Scheme (AISS), an OWL ontology that represents ground operations, their dependencies and resource requirements, and the sources that report events. Five competency queries returned the expected answers for a synthetic turnaround scenario. A separate comparison across ten synthetic cases showed how source qualification and sensor independence affected readiness decisions. Accepting a report from a qualified operator or corroboration from two independent sensors yielded one false readiness decision, compared with five when any positive report was accepted. A resource allocation simulation illustrates how two planners can use the same event and resource descriptions. The evaluation establishes these capabilities for the modelled scenarios. Future work will investigate whether AISS can improve information retrieval and support access control in a shared airport information system. 

---
# SPOT: Spotting Product incOnsistencies Through Multimodal Representation Learning 

**Authors**: Federico Cocchi, Virginia Negri, Brayan Impata  

**Link**: [PDF](https://arxiv.org/pdf/2612.24215)  

**Abstract**: Grounded multimodal systems presuppose that the evidence they consume is mutually supporting--that visual and textual elements describing the same entity agree. Verifying that this holds is a fundamental challenge in any domain where structured metadata accompanies visual content, from e-commerce product pages and digital publishing to medical imaging catalogs. We study the problem in e-commerce, where product images, titles, bullet points, and descriptions must remain mutually consistent at scale, and where downstream decisions are only as reliable as the evidence supporting them. We introduce MIRROR dataset, a benchmark of 14,000 training and 2,000 test samples with dual-format representations and controlled inconsistencies across product fields, designed to evaluate grounding and evidence localization jointly. Along with it, we present SPOT (Spotting Product incOnsistencies Through Multimodal Representation Learning). Our central insight is that detecting an inconsistency and localizing the evidence responsible for it need not be separate objectives: by attaching an InfoNCE contrastive loss to a single specialized token alongside standard cross-entropy generation, we obtain a representation that is simultaneously discriminative enough to classify and expressive enough to localize. This yields one modality-agnostic model grounded over both structured metadata and rendered screenshots, at a fraction of the generated tokens required by comparable approaches. Extensive experiments demonstrate that SPOT achieves a 9.1 percentage point improvement in global detection precision over strong baselines fine-tuned on MIRROR dataset. The proposed 4B model matches or exceeds specialised single-modality models while demonstrating significant computational efficiency through reduced token generation. 

---
# Expert Modulated Safety Shields 

**Authors**: Filip Cano, Thomas Henzinger, Konstantin Kueffner  

**Link**: [PDF](https://arxiv.org/pdf/2612.24183)  

**Abstract**: Runtime safety shields enforce formal constraints by blocking potentially unsafe actions. This approach does not differentiate between the remaining admissible actions and may promote unpleasantly hard interventions, motivating the need for softer forms of safety enforcement. We introduce expert modulated safety shields (EMS shields), which reframe shielding as a product of experts. EMS shields are a product-of-experts formulation that separates hard safety from soft behavioural guidance. A safety expert restricts the support of the deployed policy by assigning zero probability to unsafe actions, while a modulating expert re-weights the remaining actions toward preferred behaviour. We show that EMS shields generalise classical safety shields and enable a novel approach for quantifying interference, based on the expected discrepancy between the original and shielded policies. We formulate the problem of synthesizing the least interfering modulator that minimizes interference for a given or learned agent. We present two methods for solving this optimization problem: exact model-based synthesis using value iteration, and a data-driven variant for learning the modulating expert from interaction, with a reinforcement learning setup, for larger problems. In all cases, the shield ensures safety while modulation optimises behaviour within the safe limits. In our empirical evaluation, EMS shields are shown to significantly reduce overall interference in traces using diverse HighwayEnv environments. 

---
# Learning Notions of Responsibility: From PAC Learnability to Neural Networks and LLMs 

**Authors**: Emiliano Lorini, Van-Duy Ngo, Joel Saarinen  

**Link**: [PDF](https://arxiv.org/pdf/2612.24168)  

**Abstract**: Responsibility is one of the more pivotal notions that AI systems must understand to be able to assess the ethical implications of their own and others' behaviors. Yet, in spite of its importance, the computational and learning-theoretic properties of responsibility attribution remain less understood. We study three formal notions of responsibility in Boolean games and ask whether these notions can be learned from labeled examples. We define an embedding of Boolean game instances into fixed-dimensional binary vectors and establish a precise (PAC) learnability landscape across goal formula classes of differing logical complexity. Our results suggest that structural restrictions on goal formulas is not only a modeling convenience but a necessary condition for tractability. On the empirical side, we compare a lightweight feedforward neural network against fine-tuned large language models on a responsibility classification task. Our experimental results align with our theoretical findings on the PAC learnability regarding each notion of responsibility by lightweight models, while best-performing open-source LLMs struggle to achieve any comparatively meaningful results. 

---
# Complete Conflict-Based Search for Multi-Agent Path Finding 

**Authors**: Roi Yehoshua, Ariel Felner, Roni Stern  

**Link**: [PDF](https://arxiv.org/pdf/2612.24166)  

**Abstract**: Conflict-Based Search (CBS) is a widely used optimal algorithm for the multi-agent pathfinding problem (MAPF), with numerous variants and extensions. However, CBS is not complete: on unsolvable instances, it may indefinitely postpone the same underlying conflict without detecting infeasibility. We introduce CBS*, an extension of CBS that can detect unsolvable MAPF instances by identifying persistent interactions between agents, selectively merging them into meta-agents, and planning their paths jointly using a complete low-level solver. We prove that CBS* preserves the optimality of CBS while also guaranteeing termination on all instances. Our experiments demonstrate the effectiveness of CBS* in proving unsolvability, detecting all 960 unsolvable instances within the time limit and achieving the lowest mean runtime among the evaluated state-of-the-art complete and optimal solvers, including LaCAM*, EPEA*, and ODrM*. On standard solvable benchmarks, CBS* achieves a substantially higher completion rate and lower mean capped runtime than all other complete and optimal solvers, and even obtains optimal solutions faster than LaCAM obtains feasible solutions on nearly 20% of the instances. 

---
# Reasoning Geometry Guides Agentic Reinforcement Learning 

**Authors**: Yanbiao Ma, Zhe Qian, Yashu Liu, Ling Huang, Mingmian Wang, Hongyue Chen, Hehan Li, Hanmeng Liu, Xiaohu Ren, Jiqing Sun, Peizhi Xu, Jiazheng Sun, Guorun Yao, Xitin Wang, Ji-Rong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.24136)  

**Abstract**: Reinforcement learning with verifiable outcomes allows language models to learn from task success and failure. Sparse terminal rewards, however, give little indication of which intermediate decisions contributed to either outcome. Step-level supervision provides more detailed feedback, but human annotations are costly and difficult to reuse across tasks. Dimensional compression and information volume in a model's internal representations provide a way to measure reasoning ability without reference answers. Can a geometric measure that distinguishes reasoning ability across models also guide credit assignment among successive decisions within a single model? To test this possibility, we introduce Geometry-Modulated Turn-level Advantages (GEMTA) for multi-turn tool use. We first compute a relative advantage from the verifiable returns of trajectories sampled for the same task. We then use the manifold geometry of the reasoning segment before each tool call to adjust the magnitude of the advantage for that turn. In trajectories with above-average returns, steps with geometric scores above the initial reference value receive stronger positive reinforcement. In trajectories with below-average returns, these steps receive a smaller penalty. We evaluated two model families on six benchmarks for multi-turn agent interaction. GEMTA outperformed both the base policy and outcome-only reinforcement learning in all twelve evaluations. The largest gain over outcome-only training was 10.24 points. On all four benchmarks with token counts, one model produced shorter outputs despite having no explicit length penalty during training. Output token counts fell by up to 40.3% relative to the base policy. These results indicate that the geometry used to measure reasoning ability can also guide credit assignment, enabling models to learn from terminal rewards without human step annotations. 

---
# Redescription of Spatial Representations for Reinforcement Learning 

**Authors**: Oriane Demandolx, Augustin Chartouny, Beno{î}t Girard  

**Link**: [PDF](https://arxiv.org/pdf/2612.24115)  

**Abstract**: In discrete reinforcement learning with continuous state spaces, coarse representations can hide important local differences, while fine representations increase learning and planning costs. This article studies adaptive state-space redescription for discrete model-based reinforcement learning in continuous, spatially structured tasks. The agent maintains a multiscale quadtree and uses reward-rate evidence to split cells where more detail is useful and merge them where it is not. When the partition changes, uniform transfer redistributes learned nonterminal transition counts over the new states. We compare the adaptive agent with fixed grids from coarse to fine under fixed and relocated rewards, using the same total traveled distance. In the main experiments, the adaptive agent collects more reward than each fixed grid in all 20 matched runs per reward condition. Separate controlled measurements show a lower median episode compute time per meter than the two finest fixed grids. The agent uses fewer active states than the finest grid, and refinement shifts toward the new goal after reward relocation. A supplementary inverse-temperature sweep examines the balance between reward, computation and partition stability. These findings support local adaptation of spatial resolution in the tested navigation task. 

---
# KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU 

**Authors**: Yuheng Si, Jiacheng Lu, Lingyi Du, Linye Lyu, Haoji Liu, Yuyue Huang, Weicheng Fang, Liangyu Wang, Kun Zhan, Nanfei Ye, Yu Liu, Cheng Zhuo, Xunzhao Yin, Yu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.24105)  

**Abstract**: As AI workloads demand more computation, accelerating operators that account for a substantial share of runtime can reduce overall latency. Large language models (LLMs) can use hardware feedback to iteratively refine kernel implementations and adapt them to different accelerators. However, existing benchmarks provide limited insight into how effectively LLMs optimize performance-critical operators across diverse hardware platforms under a common evaluation protocol. We introduce KernelRank, a comprehensive benchmark for evaluating how LLMs optimize kernels through recursive self-improvement (RSI). Hotspot-20 covers 20 kernel optimization tasks from language, image, and video workloads with 114 test cases. We evaluate eight LLMs on an NVIDIA GPU, Zhenwu 810E, and Ascend 950PR, with 80 counted candidate evaluations per search trajectory. For each search with a valid candidate, we independently retest the fastest eligible implementation against device-local PyTorch eager. Our results reveal substantial differences in optimization difficulty across platforms, with models facing the greatest challenges on Ascend. On all three platforms, operators from language models in Hotspot-20 achieve greater average latency savings than those from image and video models. Across devices, the largest gains come early in the search. On Ascend, Model A leads at both 1M and 7M reported tokens per task, while Model N leads after 80 candidate evaluations. Model N also tops the cross-platform leaderboard with 57.83 points out of 100. Model A achieves a comparable overall speedup at about 40% of Model N's estimated API cost. These findings highlight the importance of evaluating both the performance gains and the resources required to achieve them across hardware platforms. 

---
# From mentoring to co-creation: research visions for trustworthy data \&amp; AI pipelines from the ADBIS 2025 doctoral consortium school 

**Authors**: Luis Filipe Campos Cardoso, Bingxiang Chen, Pedro Natanael da Silva, Enrico Gallinucci, Paolo Giordano, Achraf Hmimou, Lena John, Tommaso Ruga, Maja Schneider, Guillaume Dominguez, Genoveva Vargas-Solar  

**Link**: [PDF](https://arxiv.org/pdf/2612.24091)  

**Abstract**: This paper reports on the ADBIS 2025 Doctoral Consortium School (DCS), a mentor-supported and collaboration-oriented format that rethinks traditional doctoral consortia through collective problem framing, interdisciplinary exchange, and community building. Its methodology supports the agile identification of timely research challenges and the co-construction of research proposals around a common topic defined by the participants. Structured group work enabled participants to align vocabularies, surface methodological assumptions, negotiate perspectives, and develop shared research visions. The main contributions are the DCS collaborative methodology, TEmporal Multisource Processing for Unified Semantics (TEMPUS), a bias-aware clinical data error-detection agent, and a policy-aware governance layer for federated learning. Together, these contributions promote a view of trustworthy data and AI systems as auditable sociotechnical pipelines integrating data quality, fairness, privacy, human oversight, and governance. The DCS also illustrates the feasibility of research coconstruction within an intersectionally and multidimensionally diverse group spanning institutions, disciplinary and educational backgrounds, graduate-study levels, working cultures, gender, and research experience. 

---
# Measurable planning signals rarely govern action in chain-of-thought language agents 

**Authors**: Yujie Huang, Wenwu He, Yang Liu, Dong Liang, Zhuo-Xu Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.24075)  

**Abstract**: Language models increasingly act through external tools, altering the environments on which later actions depend. Predicting whether such agents will adapt when downstream outcomes shift requires knowing which decision strategy governs their behaviour, yet task reward, chain-of-thought (CoT) text and hidden-layer probes cannot alone separate planning from simpler heuristics. Here we evaluate four open-weights language models across three lineages on a drifting two-step decision task with CoT enabled or disabled. Fitting a dynamic hidden Markov model to actions alone reveals that CoT breaks action repetition mainly by amplifying recent-outcome learning rather than planning, leaving planning below one-tenth of total influence. Planning never leads any behavioural mode and flips fewer than 5% of decisions when strategies collide on conflict trials. Separately, controlled probes across 175 transformer layers show that CoT suppresses habit traces and builds history-independent planning signals in hidden layers, yet internal signal strength does not track behavioural control across architectures. 

---
# TutorForge: Learning to Assist, Not to Tell---A Self-Calibrating Multi-Turn Tutor for the Assistance Dilemma 

**Authors**: Jian Zhong, Meiping Wang, Zeyu Liu, Rongduo Han, Shunye Tang, Pingchuan Cao, Guohuan Xie, Houlin Wei, Ziyang Wu, Tianyu Lin, Xudong Li, Huihui Yuan, Jianhong Lv, Wei Wang, Haining Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24061)  

**Abstract**: Large language models are increasingly used for tutoring, making one-on-one instruction available at scale. Recent approaches optimize pedagogical behavior or dialogue outcomes, but their objectives do not distinguish learner reasoning from reasoning supplied by the tutor; assisted success can therefore be misread as learning. We introduce TutorForge, a self-calibrating multi-turn tutor that uses the history of assistance to decide when learner progress merits credit and what help to provide next. During each dialogue, frozen evaluators jointly examine each learner response and the preceding tutor assistance to verify correctness and attribute the underlying reasoning to the learner or tutor. Learner Cognitive Memory stores this evidence across turns, which TutorForge uses to reward independently produced progress, reduce help after independent success, and increase help after repeated failure; a separate safety gate penalizes answer disclosure. GRPO uses the resulting reward signal to update only the tutor. Experimental results on four public datasets demonstrate that TutorForge improves tutor helpfulness, behavioral safety, and independent problem solving. TutorForge-32B reaches frontier-model score ranges on MathTutorBench, EduBench, and TutorBench under the same benchmark-specific evaluators, while achieving the lowest average tutoring-harm rate among compared systems on SafeTutors. 

---
# Certified Capability Identification in Controlled Probabilistic Automata 

**Authors**: Armita Kazeminajafabadi, Tian Lan, Mohsen Imani, Nathaniel D. Bastian, Mahdi Imani  

**Link**: [PDF](https://arxiv.org/pdf/2612.24038)  

**Abstract**: A probing agent interacting with a system to decide which of its hidden properties is active often faces constraints that standard active testing ignores. For instance, a probe could become available only after earlier actions establish it, and it may irreversibly destroy evidence that a later decision would need. Despite usual setup with freely repeatable queries, this analysis focuses on identification through action relations within a single realized run. While the information a policy gather may increase indefinitely in expectation, in a single run the necessary evidence may remain unattainable. This highlights a fundamental challenge in the problem's complexity. We capture an agent's knowledge with a controlled probabilistic automaton and make three contributions. First, a stopping rule that declares the target property with a prescribed error rate under any policy. Second, a completion analysis showing that a positive per-run evidence rate suffices to decide, while mutually exclusive irreversible branches make such a rate unattainable for all policies. Third, we formulate worst-case probe planning as a linear program over automaton node-edge visit counts and approximate it with a receding-horizon planner. On a synthetic cyber-defense task, the planner identifies the active capability from fewer probes than strong baselines and adapts as the target property changes. 

---
# Guidelines as Control Logic for Multimodal Sequential Clinical Decision-Making 

**Authors**: Lujie Zheng, Jiayong Tu, Yuxin Zhou, Huayi Wang, Chengyu Tang, Zhuoyun Du, Hanyu Shen, Yuanming Shen, Ying Sun, Jian Wu, Haochao Ying  

**Link**: [PDF](https://arxiv.org/pdf/2612.23986)  

**Abstract**: Real-world clinical decision-making is dynamic, requiring clinicians to continuously acquire patient information and make sequential decisions according to Clinical Practice Guidelines (CPGs). Existing approaches typically incorporate CPG knowledge in two forms: external or parametric. External approaches commonly rely on retrieval-augmented generation (RAG), which injects large amounts of retrieved CPGs into the model context, following a "Guideline as Context" paradigm. Parametric approaches encode guideline knowledge into model parameters, yet still fail to transform guidelines into explicit, traceable, and easily updatable decision control logic. To address these limitations, we propose CPGAgent, a guideline-grounded framework that introduces a "Guidelines as Control Logic" paradigm for multimodal sequential clinical decision-making. Our main idea is to encode CPGs as latent guideline memory slots and dynamically activate relevant slots according to evolving patient states, enabling guideline-guided trajectory planning. For evaluating dynamic decision trajectories, we introduce CPGTrajBench, a multimodal executable benchmark in which evidence is progressively revealed through agent actions. We further develop a guideline-grounded evaluation framework with trajectory-planning rubrics, assessing guideline-consistent planning across the entire clinical trajectory. Experiments show that CPGAgent achieves the best overall trajectory performance across three cancer types, performing comparably to the strongest baseline on LUAD and outperforming the strongest baselines by 4.1 and 3.6 points on UCEC and NPC, respectively. Anonymized code is provided in the reproducibility statement. 

---
# Still a Gold Mine: Algorithm-Engineering Case Studies and Open Questions in Computational Statistics 

**Authors**: Robin Nunkesser  

**Link**: [PDF](https://arxiv.org/pdf/2612.23956)  

**Abstract**: Fifty years ago, Michael Ian Shamos described statistics as a "gold mine" for applied computational complexity. This perspective argues that AI-assisted mathematical reasoning and agentic research-software engineering have changed how researchers can explore it: they make it practical to connect statistical bottlenecks with established algorithmic ideas, identify promising problems, and test candidate formulations through prototypes at a breadth and pace that would otherwise be difficult to achieve. We present six illustrative proof-of-concept studies, all identified and developed with AI assistance, spanning generalized medians, streaming $Q_n$ estimation, non-negative best-subset regression, Friedman rank-sum distributions, Ising-lattice dynamic programming, and U-statistic variance estimation. The studies apply established algorithmic techniques rather than propose a unified new algorithmic framework. On the tested instances, complete combinatorial methods can be practical, while floating-point arithmetic, finite-tolerance solvers, and exponential state spaces set important limits. A provisional exploratory keyword-based screen of the contemporary literature suggests further problems that may benefit from algorithm-engineering approaches. Eight research targets are presented for further investigation, not as confirmed gaps in the state of the art. The research workflow builds on the AI-assisted research-software and evidence-gating practices described in our prior work. This paper is a perspective and research agenda, not a systematic review or a controlled evaluation of AI's effects. It reports the verification scope and benchmark provenance of each case and identifies questions for further work. 

---
# FoamRSI: Dual-level Harness Evolution for Agentic CFD Simulation in OpenFOAM 

**Authors**: Haobin Li, Zhichao Huang, Liang Jiang, Zhenyu Huang, Mouxing Yang, Xi Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.23954)  

**Abstract**: Computational Fluid Dynamics (CFD) simulations are central to numerous industrial applications, yet involve complex workflows that demand substantial domain expertise. To lower this barrier, large language models (LLMs) equipped with general harnesses, e.g., Claude Code and Codex, have emerged as a promising paradigm. However, the lack of CFD-oriented knowledge and the complexity of CFD procedures limit the direct extension of existing general harnesses to CFD scenarios. As a remedy, we study a practical yet less-explored research problem, i.e., adapting general harnesses to CFD scenarios through recursive self-improvement (RSI), which continuously accumulates CFD-oriented knowledge from practical execution and thus facilitates resolution of CFD tasks. To this end, we reveal two core observations in CFD scenarios: i) domain and software knowledge provide complementary guidance for task success; ii) execution trajectories share recurring and error-prone operation sequences. Motivated by this, we propose a novel recursive self-improvement method, dubbed FoamRSI. Specifically, FoamRSI first distills domain and software knowledge from reference cases through hierarchical skill induction. After that, a dual-level recursive evolution mechanism exploits execution experience to simultaneously refine skills and develop reusable tools through iterative reflection and consolidation. Extensive experiments demonstrate that FoamRSI outperforms existing general-purpose and specialized harnesses across different LLMs. 

---
# Coordinated Participatory Sensing in Cities through Large Language Model Agents 

**Authors**: Xusen Guo, Mingxing Peng, Hai Yang, Fan Zhang, Flora Salim, Jun Ma, Yuxuan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23952)  

**Abstract**: Participatory sensing can extend urban observation beyond fixed monitoring infrastructure, but coordinating sensing needs with distributed participant mobility under changing urban conditions remains challenging. We present CoSense, a framework for participatory sensing in cities, using role-specific large language model (LLM) agents to coordinate route generation, participant recruitment, and plan adaptation under explicit mobility and environmental constraints. We evaluate CoSense in mobility-grounded simulations using vehicle and bicycle-sharing data from five cities. Across three task scales, the framework improves coverage utility by 6.8--16.9% over comparison methods, with clearer gains in medium and large settings. Cross-city analyses indicate spatial coverage gains depend on available mobility opportunities, while repeated-task experiments reveal differences between recruitment balance and participant travel burden. CoSense also adapts feasible sensing plans to changing participant availability, route constraints and sensing priorities. These results suggest that LLM-agent coordination can support responsive participatory sensing by aligning system-level objectives with heterogeneous participant mobility. 

---
# An AI scientist for verifiable wireless communications research 

**Authors**: Yuan Guo, Zixiang Ren, Xianghao Yu, Han Hu, Liang Hong, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23943)  

**Abstract**: Automating wireless communications research requires mathematically and physically consistent models, realistic channel simulations, and verifiable results. Here we present WiScientist, a wireless AI scientist that autonomously identifies open problems in the literature, conducts studies, and produces manuscripts accompanied by code, numerical data, and verification records. WiScientist supports optimization-based system design and performance analysis using statistical channel models and site-specific ray tracing. It pairs an off-the-shelf large language model coding agent with an independent research harness comprising a research contract and a controller. The contract governs problem identification and formulation, algorithm design, code generation, and tool use, and requires simulation-based validation of all analytical results. The controller enforces the contract, preregisters benchmarks and performance criteria before experimentation, verifies results, and links each reported numerical result to its computation. Across six research topics in sixth-generation (6G) wireless communications, WiScientist completed 40 studies, of which 34 resulted in manuscripts recommended for acceptance by the Stanford Agentic Reviewer. All 40 studies yielded results that were traceable to their underlying computations and reproducible by rerunning the associated code. Without the controller, the same coding agent achieved traceability in 29 of 35 completed studies and reproducibility in 17. Given only research problem statements, the agent achieved traceability in 6 of 40 studies and reproducibility in 24. On a 100-point rubric assessing manuscript quality, traceability, and reproducibility, evaluations by eight language models yielded a mean score of 81.4 for WiScientist, compared with 74.5 for the agent without the controller and 70.2 for the agent given only problem statements. 

---
# DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding 

**Authors**: Steven Lee, Xudong Yang, Yurun Miao, Gang Kou, Jiang Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23924)  

**Abstract**: Speculative decoding reduces large language model (LLM) inference latency by drafting tokens that a target model verifies in parallel. In code editing, program repair, and multi-turn dialogue, outputs often copy long passages from the request's context, but a few newly generated tokens can break the prefix match that retrieval-based drafting needs. We introduce DraftBridge, a drafter-agnostic retrieval extension that attaches to an existing neural drafter (the host). DraftBridge uses prefixes of the host's draft as exact-match queries into the prompt and committed output, merges the retrieved continuations with the host's candidates into one shared-prefix tree under a common verification budget, and skips the host draft when a retrieved continuation is available and the host's measured drafting cost is high. One fixed rule serves every host. We attach DraftBridge to five hosts from four drafter families (independent draft model, EAGLE-3, SWIFT, DFlash, and CaDDTree) on two 8B targets. On CanItEdit and HumanEvalFix, it speeds up all 20 host-model-dataset settings by 1.05-3.83x over the unmodified host, reaching 8.73x over autoregressive decoding on Llama-3.1-8B. On the general-purpose Spec-Bench suite, DraftBridge accelerates seven of ten host-model settings by up to 1.15x (and up to 1.17x on multi-turn and input-grounded subtasks) while preserving baseline throughput on the remaining block-diffusion hosts. With EAGLE-3, DFlash, and CaDDTree, the augmented host is faster than all five retrieval methods we run standalone. 

---
# A mathematical framework to evaluate Artificial Intelligence in science 

**Authors**: Gennaro Auricchio, Barbara Tarantino, Paolo Giudici, Giuseppe Toscani  

**Link**: [PDF](https://arxiv.org/pdf/2612.23914)  

**Abstract**: Predictive accuracy is a standard criterion for evaluating artificial intelligence models in scientific applications. However, accurate predictions on observed data do not necessarily imply consistency with the scientific properties of the underlying phenomenon. We develop a mathematical framework for assessing the response of predictive probability laws to scientifically informed input transformations. The framework combines discrepancies between probability measures with prior information on transformations expected to preserve or alter the underlying phenomenon. We investigate the properties of these discrepancies and establish conditions under which observable changes in predictive distributions yield bounds on their deviation from the underlying conditional laws. We first apply the framework to Galton-board models, for which the probability law is known and has a closed form. We then consider a biological problem, which concerns interactions between drugs and proteins. Structural information about the protein region involved in drug binding is used to define sensitive and invariant transformations for evaluating three predictors. The results reveal differences in structural sensitivity that are not captured by conventional measures of predictive discrimination. In particular, the expected sensitivity ordering is observed in a model trained to mitigate target-related statistical bias, but not in the model achieving the highest predictive discrimination. These findings establish distributional auditing as a complementary approach to evaluating the behaviour of data driven predictors under structurally informed transformations. 

---
# A trainable world-model environment platform for embodied animal simulation 

**Authors**: Chenxi He  

**Link**: [PDF](https://arxiv.org/pdf/2612.23869)  

**Abstract**: Current animal simulators lock environmental interactions and sensory physics inside simulator-specific, prewritten modules that do not scale with empirical data or transfer across simulators and physical media. Here we present a trainable world-model environment platform across six worm, fly and fish simulation systems with each simulator's neural circuits and motor controllers held fixed. The platform operates either as a live solver-stage feedback module coupled to a host body integrator or as a solver-free dynamics engine. Broader platform training coverage cuts 60-s held-out worm rollout speed error by 96%. Learned operators also reduce held-out load prediction error by 42-94% relative to nearest-neighbor lookup. Evaluated against recorded worms and flies across unseen environments, platform-coupled simulations reduce multi-trait squared errors by up to 89% and match real animals more closely than unmodified simulators achieve in their native environments. A single tangential-contact operator trained on NeuroMechFly cuts clearance error by 95% and transfers zero-shot to flybody with 34% lower clearance error. Learned force and sensory models reproduce cross-medium neural-knockout contrasts with over 98% accuracy, capture a 2.3x wet-granular propulsion speedup at 99.8% fidelity, and drive zero-shot connectome stumbling reflexes in MaleCNS with tenfold lower speed error. Coupled to 136-neuron BAAIWorm circuits, solver-free rollouts lower planar head-path RMSE against recorded N2 worms and accelerate execution up to 21.0x over coupled finite elements with remote procedure calls. 

---
# MDTBench: Benchmarking Large Vision-Language Models for Multidisciplinary Team Decision-Making Capabilities 

**Authors**: Pengyu Wang, Nguyen Anh Thu Tran, Paulo Valencia, Khue Van Doan, Christian Ataiza, Yupeng Zhang, Andrew Zhang, Shuchang Ye, Xumou Zhang, Usman Naseem, Jineel Raythatha, Tingchao Hu, Zhiping Zhao, Yongjin Wang, Jindian Liu, Xiaoli Lu, Yancheng Ye, Stephen McNamara, Tian Xia, Michael Fulham, Jinman Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.23860)  

**Abstract**: Multidisciplinary team (MDT) meetings bring specialists together to plan care for patients with complex conditions. How well large vision-language models (LVLMs) can support this collaboration remains unclear. We introduce MDTBench, a multimodal benchmark for evaluating specialist selection, role-specific contributions and documentation of MDT decisions. Using GPT-5, we reconstructed MDT transcripts from text and images in 5,275 open-access case reports. The transcripts span 245 specialist roles and 92,489 discussion turns. Eight clinicians independently assessed 20 randomly selected transcripts for fidelity to source reports, role attribution, temporal and causal consistency, and discussion style. We evaluated 11 LVLMs on 702 cases for specialist selection and documentation and on 214 cases for role-specific contributions. Models frequently omitted specialists listed in the reconstructed teams. Their contributions did not consistently reflect their assigned roles, and their records often omitted follow-up arrangements and contingency plans. These findings highlight distinct gaps in how LVLMs identify relevant expertise, contribute to discussions and preserve clinical decisions. 

---
# Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries 

**Authors**: Chenghao Sun, Cheng Fu, Yongbin Li, Xinmin Liu, Yihong Dong, Jibao Xie, Xander Xu, Hu Wei, Shiwen Ni, Min Yang, Yu Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.23859)  

**Abstract**: Long-horizon software engineering agents rely on context compaction to continue beyond a bounded context. However, sparse terminal rewards conflate pre-compaction history with subsequent decisions, making outcome and efficiency credit difficult to localize. Existing critic-based and trajectory-level approaches either estimate long-range credit indirectly or assign the same coarse signal across decisions with different effects. We introduce Hinge, which treats compaction boundaries as natural comparison points. By sampling alternative continuations from a shared pre-compaction history, Hinge distinguishes credit for the accumulated history from credit for subsequent decisions and localizes efficiency feedback to the behavior being compared. With Qwen3.5-9B and a 64k working context, Hinge achieves success rates of 37.66%, 52.40%, and 36.80% on SWE-rebench, SWE-bench Verified, and SWE-bench Multilingual, respectively, outperforming CompactionRL (PPO) and GRPO across all three benchmarks. On tasks solved by both Hinge and GRPO, Hinge further uses 30.7-39.1% fewer environment actions and 7.6-21.7% fewer generated tokens. 

---
# ReasAtlas: Shared Expositions as a Representation for Mathematical Knowledge 

**Authors**: Chenyi Li, Zaiwen Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23854)  

**Abstract**: Mathematical knowledge is developed through expositions that organize definitions, theorems, and algorithms around related mathematical objects. Such organization situates individual statements within broader mathematical contexts and can serve as a representation of mathematical knowledge. We introduce ReasAtlas, which organizes mathematical knowledge from heterogeneous sources within a shared hierarchical exposition. Each statement can consolidate formulations across sources while preserving their source-specific content and provenance throughout structural revisions. The hierarchy provides each statement with a primary organizational context, while relations and cross-topic links capture mathematical connections beyond the primary hierarchy. To build this representation, ReasAtlas aligns source-local expositions, retrieves relevant regions of the shared organization, and uses source context to place new statements and revise the structure. The resulting atlas provides a shared organizational context for locating and retrieving mathematical knowledge across sources. Its hierarchy also identifies mathematical neighborhoods in which relevant statements must be distinguished from nearby alternatives. We introduce information-calibrated margin cross-entropy (IC-MCE), which uses shared ancestry to strengthen these comparisons during training while the resulting encoder operates on statement text alone at inference time. Our evaluation examines whether shared exposition can support both the localization of mathematical knowledge and the learning of retrieval representations, while also assessing the mathematical coherence of the resulting topic organization. ReasAtlas is available at this https URL. 

---
# From Manuals to Worlds: Synthesizing Executable Enterprise Environments for LLM Agents 

**Authors**: Harsh Vishwakarma, KN Ajay Shastri, Pranoy Panda, Ankush Agarwal, Ganesh Senrayan, Vartika Sengar, Shrey Satapara, Suraj Nagaje, Sanika Wagh, Pranav Bhagat, Mohit Meena, Ishan Jindal, Mahesh Chandran, Satoshi Nakashima, Hiromichi Kobashi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23819)  

**Abstract**: Enterprise applications are often closed source, leaving their internal business logic inaccessible. This creates a challenge for LLM-based agents which must learn to interact with them to perform application-specific tasks. Learning directly on live enterprise applications requires repeated trial-and-error that is generally restricted, while training on generic synthesized environments may not transfer to a specific application: in our experiments, it raises Qwen3-8B's execution accuracy only from 0.31 to 0.34. Fortunately, information describing enterprise dynamics often already exists in user manuals, which describe the application's workflows, i.e., the ordered sequences of user actions required to complete a task (e.g., submitting and approving a leave request). The challenge is converting these natural language descriptions and app screenshots, spread across many pages, into a form agents can both consult and interact with. We introduce Enterprise Emulation System (EES), a framework that reconstructs enterprise dynamics from user manuals into a simulated replica of the actual environment. EES produces a System Functional Graph (SFG), which links each documented workflow to the API operations and data entities that realize it, and an executable environment, a runnable application with a seeded database whose APIs are exposed as agent-callable tools. We evaluate EES in a controlled setting on publicly documented EnterpriseArena applications, where EES has no access to the underlying implementations. We measure execution accuracy, the fraction of tasks an agent completes correctly, as judged against ground-truth trajectories. For Qwen3-8B, providing the relevant parts of the SFG as context at inference improves execution accuracy from 0.31 to 0.34 (10% relative), while training on the EES executable environment followed by SFG-guided inference raises it to 0.47 (52% over base). 

---
# Certified Wrong: How Knowledge Representation Shapes Cost and Silent Failure Under Drift 

**Authors**: Shivraj S. Bhatti, Harshal Nahane  

**Link**: [PDF](https://arxiv.org/pdf/2612.23811)  

**Abstract**: Modern agent stacks compile organizational rules into symbolic verifiers, semantic layers, or ontology gates. On volatile operational rules, keeping those compiled artifacts synchronized with moving upstream systems is hard, and the gap introduces two under-studied behavioral failure modes: verifier complacency and alarm rubber-stamping. Holding one supplier's rules strictly identical across prose, Python, answer-set programming (ASP), and RDF/SHACL, we measure accuracy, upkeep cost, and silent failure under policy drift. Across 864 question-answering runs, content drives accuracy (+11.5 points regardless of form) while representation drives cost: Python cuts input tokens by 34% and precomputed tables by 50%, whereas RDF/SHACL requires 1.9 times the update tokens and 6.0 times the answer time of Python across six revisions. Under an unannounced weight-limit change, every value-losing run had just cleared its own stale checker, and forbidden parts entered the plan only with formal verifiers (ASP and graph, never Python). In a six-arm guard pilot, agents re-signed a passive staleness gate without fixing a silent unit switch, whereas a live invariant-checking gate forced repair in both repeats yet still missed an untested threshold exemption in one repeat. Adding formal verifiers to make agents fault-tolerant introduces a new behavioral failure surface unless they are paired with live checks matched to the drift. 

---
# Advise, Execute, Verify: Pairing Industrial Agents with Exact Solvers Under Drift 

**Authors**: Shivraj S. Bhatti, Harshal Nahane  

**Link**: [PDF](https://arxiv.org/pdf/2612.23805)  

**Abstract**: Unlike software engineering, where code is ground truth and retries are free, industrial agents operate over long horizons where enterprise records silently drift out of sync with physical reality. We study how to pair an LLM agent with an exact optimization solver in a simulated aerospace certification plant where approvals lapse, labs drift, and parts share test articles. Offering the solver as an advisory tool while the agent keeps execution yields no gain over the unassisted model. Inverting control, so the agent states what it believes the records say and hands execution to the solver, raises mean performance by 16.0 points (58.5 to 74.5 out of 100), quintuples 3-run reliability (all three runs reach 70 on 10 of 24 episodes, against 2), and points the same way in two open-weight model families (+17.2 and +5.2). Counterfactual replays show that disciplined pre-reuse testing (+29.6 points) drives more of this gain than exact scheduling (+11.8). Checking the agent's stated facts against live tables before execution (flagging mismatches without giving answers) makes the model use the solver on every run (+12.6 points over paired unassisted runs). Finally, when records change mid-horizon after hand-off, only interruptible execution (halting and returning control when records drift) clearly beats the unassisted model (+29.0 points on disrupted cases). Across this plant and a second automotive sourcing pilot, reliability depends on how work and authority are split: letting the agent interpret messy records, letting deterministic software execute and verify, and returning control the moment reality shifts. 

---
# GeoCooker: Gain-Aware Recipe Search for Remote Sensing Vision Models 

**Authors**: Jin Bai, Bingxian Wu, Zhounan Yu, Huiyao Zhang, Yidan Zhang, Tang Liu, Maosong Sun, Zonghao Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23801)  

**Abstract**: Improving Earth observation (EO) vision models requires deciding which model changes to test under a limited training budget. Aggregate scores can obscure failures specific to object scale, orientation, or observation conditions. We introduce GeoCooker, a framework for autonomous EO model development that searches over executable model recipes. An LLM-based Researcher uses EO diagnostics and research knowledge to propose targeted changes and predict their effects. A Critic reviews each proposal, and an independent scoring step assigns initial exploration priorities. Our gain-aware Monte Carlo tree search, EO-UCT, estimates branch values from model-quality gains measured through training and evaluation. It updates exploration priorities by comparing predicted effects with observed changes in EO diagnostics. EO-UCT revisits earlier model states and retains the best model evaluated within budget. GeoCooker improves average precision (AP$_{50:95}$) on HRSC2016 by 4.94 percentage points and mean AP (mAP$_{50:95}$) on DOTA-v2.0 by 3.76 percentage points. On HRSC2016, GeoCooker uses 79% fewer NPU-hours than Greedy LLM to reach the same development AP threshold. GeoCooker also improves instance and semantic segmentation on iSAID-512. 

---
# In-Context Skill Libraries (ICSL): A Framework Study for Training-Free Skill Learning from Raw Experiences 

**Authors**: Avishek Biswas, Lukas Judith, Suraj Narayanan Sasikumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.23799)  

**Abstract**: A well-written agent skill is a self-contained instruction indicating what the ideal action(s) should be given a particular environment state. We propose ICSL (In-Context Skill Libraries), a framework for extracting skill libraries from raw agent rollouts without updating any model weights. Each skill is written in prose for the actor to consult in its prompt: it names a situation, gives an action for it, and carries a lesson about how useful that action is. ICSL constructs these skills from the agent's own successful and failed attempts, reducing the considerable human effort of writing and revising them by hand. We study two skill extractors, namely HT-ICSL (Hierarchical Trajectory ICSL) and RLM-ICSL (Recursive Language Model ICSL). HT-ICSL annotates steps, distills skills from each episode, and aggregates them into a list, whereas RLM-ICSL places the raw rollouts in a Python REPL and lets the model choose what to inspect and how to manage its context before producing candidate skills. Both HT-ICSL and RLM-ICSL produce libraries that outperform the no-skills baselines on TextCraft and ALFWorld; the best skills placed directly in the actor's prompt improve task success by 0.104 on TextCraft and 0.260 on ALFWorld. On HotPotQA, the best library scores 0.825 answer F1, compared with 0.828 without skills. We compare both extractors against two concurrent training-free methods: across the three environments, under both full-library prompting and catalog-based lookup, the stronger ICSL variant leads in five of the six comparisons and ties in the sixth. 

---
# Quantum Range Query for Spatial--Temporal--Semantic Trajectory Data with LLM-Enriched Place Summaries 

**Authors**: Hao Li, Zhihang Liu, Jinlin Wu, Xiao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23792)  

**Abstract**: Efficient range querying is fundamental to large-scale trajectory data analysis, yet classical spatial indexes remain constrained by the cost of identifying and retrieving matching records. Emerging quantum algorithms offer new opportunities for accelerating data retrieval, but their application to multidimensional spatial--temporal--semantic trajectory data remains underexplored. This paper introduces Quantum Range Query (QRQ), a hybrid quantum--classical framework that integrates classical spatial indexing with quantum search and LLM-enriched place semantics. QRQ extends three established index structures, namely KD-tree, packed R-tree, and TB-tree, by combining classical geometric pruning with quantum random-access memory (QRAM) and amplitude amplification to prepare matching records in quantum superposition. An additional semantic layer incorporates hierarchical place categories and LLM-generated place summaries to support spatial--temporal--semantic retrieval. Experiments on four urban trajectory datasets from Beijing, Shenzhen, Rome, and San Francisco demonstrate a median $31.2\times$ speedup for spatial--temporal queries, with 105 of 108 configurations outperforming classical baselines under the ideal QRAM model. Semantic QRQ further achieves speedups in 83.4\% of evaluated configurations, although performance varies with semantic selectivity and index structure. Our findings reveal that quantum advantage depends critically on geometric pruning, query selectivity, and the availability of internal-node semantic witnesses. These results establish a foundation for exploring quantum-assisted trajectory databases and more efficient geospatial retrieval, while highlighting the need for practical QRAM implementations and end-to-end validation. QRQ is written C++ and the python implementation is available at this https URL 

---
# FIELD: A Prospective Cross-Sport Benchmark for Language-Model Forecasting and Information Use 

**Authors**: Yiran Zhao, Lu Zhou, Ruyi Chen, Chiyu Zhang, Jiati Tang, Xiaogang Xu, Jiafei Wu, Liming Fang, Zhe Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23783)  

**Abstract**: Forecasting unresolved events requires models to use evolving evidence, express uncertainty, and update beliefs, yet how observable information use and belief updating relate to forecast quality remains unclear. Sports provide a natural testbed for studying these relationships, with scheduled events, verifiable outcomes, and meaningful intermediate states. We introduce FIELD, a dynamic, prospective cross-sport benchmark for early and near-event forecasting of how sporting events unfold and end. FIELD freezes forecasts and observable workflow records before each event, enabling assessment of both predictive quality and information use. We evaluate seven frontier language-model systems on 232 football, basketball, and baseball events. Across sports, forecast performance is strongest for final Outcome, while richer score distributions and trajectories remain harder. We further find that better trajectory forecasts are associated with better outcome forecasts; observable workflow does not reliably track forecast quality; and later forecasts mostly refine probabilities rather than change the leading prediction. A separate STEP study prospectively tests whether these findings can be translated into a structured forecasting procedure, with effects varying substantially across events. A subsequent prospective cohort provides independent evidence for the trajectory--Outcome association and further tests diagnosis-motivated forecasting procedures, illustrating FIELD's role as a continuously usable evaluation and research framework. 

---
# A multi-sequence MRI foundation model for rectal cancer assessment 

**Authors**: Jia Yu, Qiong Ma, Liheng Liu, Danqi Sun, Jie Yuan, Jihong Sun, Fu Shen, Feng Feng, Tingdan Hu, Dandan Li, Ruiting Li, Rui Chen, Yiqun Sun, Shuo Wang, Tong Tong  

**Link**: [PDF](https://arxiv.org/pdf/2612.23765)  

**Abstract**: Rectal magnetic resonance imaging (MRI) guides rectal cancer management, yet qualitative interpretation suffers from inter-observer variability, while existing models remain task-specific or lack staging specificity. Here we present RectalFM, a disease-focused vision--language foundation model pretrained on 21,626 routine rectal MRI examinations and reports using hierarchical multi-sequence aggregation, multimodal supervision and random sequence dropout. Across 1,646 patients spanning internal, six external and prospective cohorts, frozen RectalFM outperformed generalist foundation models and fine-tuned vision transformers on 13 tumour-characterization tasks, achieving macro-averaged AUROCs of 0.775 internally, 0.713 externally and 0.804 prospectively. The same representations improved post-treatment complete response prediction alongside clinical covariates (AUROC, 0.740), enabled recurrence-risk stratification from pretreatment MRI and increased mean pathological staging accuracy across six radiologists from 75.1% to 82.5%. With 5% of training labels, frozen RectalFM outperformed all full-data comparators in mean classification AUROC, while sequence dropout reduced AUROC loss from isolated absence of diffusion-weighted imaging by 75.6%. Together, these findings establish disease-focused pretraining on routine clinical archives as a practical path towards generalizable medical imaging AI. 

---
# TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents 

**Authors**: Dingjie Song, Yutong Dai, Kai Mei, Lichao Sun, Zeyuan Chen, Ran Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23755)  

**Abstract**: LLM agents are increasingly used to solve tasks in terminal environments, yet they still make frequent mistakes. These failures are a valuable learning signal, because the same kinds of errors, such as declaring success without checking the output, recur across otherwise unrelated tasks. Prior work uses such failures as feedback at inference time, fine-tunes on corrected trajectories, or synthesizes new tasks around the capability that failed. However, none of them makes the agent revisit the situation in which it erred and learn to act correctly there. We introduce TraceGym, a fully automated pipeline that turns an agent's failures into executable training environments, each placing the agent back in a situation where it made a wrong decision so that it can learn the right one. It has three stages. Failure diagnosis distills the agent's errors into failure contracts, reusable specifications of a wrong decision and its correct alternative. Environment synthesis recreates each contract in tasks drawn from a separate training pool, through a minimal change that leaves the task's objective and verifier intact. Training then uses this existing verifier as the only reward, so no new reward design is needed. From failures of Qwen3.6-27B on Terminal-Bench 2.1 and a task pool disjoint from the benchmark, TraceGym produces 225 training environments. Training the same model on these environments, without teacher demonstrations, raises its Terminal-Bench 2.1 success from 48.8% to 56.2%, above the 50.3% of reinforcement learning on the same pool evaluated under the same protocol. On TerminalWorld-Verified, an out-of-distribution benchmark, success rises from 44.5% to 50.0%, and Qwen3.5-4B, a model whose failures were not used, also improves on both benchmarks. 

---
# Controlling False Discoveries via Auditing Scientific Agents 

**Authors**: Ziang Liu, Ryan Ye, Yuan Sui, Lauren Hyoseo Yoon, Adriane Otopalik, Yisong Yue, Kristin Branson, Jennifer J. Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.23740)  

**Abstract**: Scientific discovery agents can test hundreds of hypotheses on a single dataset, but the same agent typically decides what to report. We evaluate five agent systems in synthetic and semi-synthetic environments with known ground truth. Although the agents find many true candidates, 18-66% of their reported claims are false. To control false discoveries, we introduce Audited Discovery, an agent-agnostic protocol that separates exploration from reporting. The agent explores one portion of the data and registers candidate claims for an audit. The audit tests these candidates on data withheld from exploration and selects claims to report under false discovery rate (FDR) control. Across all five agents, auditing reduces observed FDR to at most 1.3%. Auditing also improves the reliability-yield frontier. At a matched observed FDR, it reports more true discoveries than correction on the exploration data or the agents' own reporting, partly by recovering true claims the agents omitted. Compared with the agents' own reports without FDR control, the audit reports 63% more true discoveries for one agent but 5.5-35% fewer for the other four. On real neuroscience data, blinded experts judge claims selected by the audit more credible than claims passing only an individual holdout test. Together, these results support audited discovery as a way to scale exploration while keeping reported discoveries reliable. 

---
# VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents 

**Authors**: Zenan Li, Ziran Yang, Mike He, Zhaoyu Li, Aarti Gupta, Kaiyu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23724)  

**Abstract**: GPU kernels implement the core computations of machine learning, and a buggy kernel can silently corrupt training and inference. Testing checks a kernel on only a few inputs, whereas formal verification can prove it correct for all valid inputs. However, verifying real-world kernels is challenging: it requires a faithful formal model of the kernel, a way to handle floating-point arithmetic, and substantial manual proof effort. This paper introduces VeriTile, a framework for verifying kernels written in Triton, a popular Python-based GPU programming language, using the Lean proof assistant. To obtain a faithful model, it embeds Triton in Lean with a formal semantics, so developers can copy a kernel into Lean almost line by line and state its properties as theorems, e.g., correctness against a mathematical specification or equivalence to a reference kernel. To handle floating-point arithmetic, it proves equivalence modulo rewrite rules, where each rule is either proved in Lean or validated by statistical tests and kept as an explicit assumption. To reduce proof effort, we introduce TileProver, which equips LLM agents with reusable lemmas and specialized tactics for generating proofs that Lean checks. To evaluate VeriTile, we also construct VeriTileBench, a benchmark of 518 verification tasks from TritonBench-G, PyTorch and Triton issues, and pretraining workloads. On VeriTileBench, VeriTile formalizes 417 tasks, proves 176 of 177 real-arithmetic correctness goals, and settles 391 of 417 floating-point equivalence goals. The lemma library and tactics improve proof success rates for every LLM and agent harness that we evaluate. VeriTile is a step toward a future in which every GPU kernel, whether written by humans, compilers, or LLMs, comes with a machine-checked guarantee. 

---
# FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory 

**Authors**: Ruibo Song, Ce Li, Ethan X. Fang, Junwei Lu, Zhuoran Yang, Dirk Bergemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.23709)  

**Abstract**: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research papers (110 stated results), $\mathtt{FormalEcon}$ proved 86 results as printed, produced counterexamples under the recorded interpretation with proved companion statements for~22, and left 2 unproved. Working without answer keys, it also answered all 213 formalizable parts of 98 doctoral problems (with 14 parts calling only for discussion). We open-source the resulting audited Lean library (3,883 theorems, 1,296 definitions, and 5,721 assumption-record rows) together with the full $\mathtt{FormalEcon}$ codebase. These artifacts give economists a reusable, machine-checked foundation to repair proof gaps without altering theorems, test how conclusions respond to changing assumptions, and transfer results across differing model definitions. 

---
# GraphWrite-RL: Writable Graph Control with Source-Admissible Reinforcement Learning 

**Authors**: Guoliang Xu, James E. Corter  

**Link**: [PDF](https://arxiv.org/pdf/2612.23703)  

**Abstract**: In multi-hop question answering, a relation in one passage can help a retrieval agent find the next. GraphWrite-RL trains a policy to build a temporary graph for each question. The graph starts empty. As the policy reads passages, it chooses which candidate relations to add. An edge added at one step can guide the next search. To prevent the policy from earning credit by citing its own graph, an Evidence Ledger restricts answer evidence to original passages read before answering. Positive reward requires token overlap with a reference answer and a passing support check on the cited passages. Across 2WikiMultiHopQA, HotpotQA and MuSiQue, the 7B policy averages 45.33 exact match and 54.13 F1, outperforming GraphRAG-R1, Search-R1 and prompt-driven KGEIR. On single-hop PopQA, it trails Search-R1 by 1.58 F1 points. Matched ablations show that exposing candidate relations together with validation feedback improves F1. With candidate exposure, validation and write feedback held fixed, making accepted relations available for later retrieval improves F1 by 10.43 points. A blinded evaluator judged 35.83% of answers fully supported by their cited passages under source-admissible training, compared with 23.17% under an F1-only reward. With the Ledger checks enabled, none of the 36 trap trajectories in our stress suite earned positive reward. 

---
# R2E: Reaction-Grounded Catalytic Specifications for All-Atom Enzyme Co-Design 

**Authors**: Qiaochu Xing, Hanqi Feng, Peng Qiu, Chenhao Zhang, You Fan, Xianyang Chen, Mutian Li, Junqian Zhao, Barnabas Poczos  

**Link**: [PDF](https://arxiv.org/pdf/2612.23698)  

**Abstract**: Reaction-to-enzyme design requires translating reaction knowledge into coordinated protein sequence and all-atom structure. We introduce R2E, a reaction-grounded co-design framework whose flow-matching model, R2E-Flow, jointly generates sequence, backbone, and side chains under explicit catalytic specifications. Agent-RAG compiles reaction mechanisms, three-dimensional intermediates, and retrieved evidence into catalytic roles, functional-atom contacts, geometric windows, and provenance. R2E-Flow encodes these requirements as structured conditioning and is trained with direct functional-atom supervision through a frozen all-atom decoder. R2E checks, refines, and ranks candidates using the same contacts, each traceable to its supporting evidence. With the generator held fixed, scrambling atom-role assignments disrupts the intended general-base contact. Under matched sampling, independent refolding of the generated sequences shows a decrease in median histidine Ca-RMSD from 1.30 to 0.76 Angstrom after adaptation. In the chloramphenicol acetyltransferase (CAT) case, test-time refinement raises joint catalytic-contact satisfaction from 16% to 84%, measured after restraint release. Across CAT and AadA, the same framework identifies and corrects geometric deviations in opposite directions using specifications constructed without the target structures. 

---
# CIFR: Reinforcing Persona Robustness and Fidelity 

**Authors**: Rui Xu, Yinghui Xu, Libo Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23695)  

**Abstract**: Persona prompting, which instructs a large language model (LLM) to answer as a person with a given identity, systematically distorts model behaviour. An irrelevant identity leaks stereotypes into unrelated reasoning, while a relevant identity is often ignored. Prompt-based debiasing is repeatedly shown ineffective, and inference-time methods flatten all persona behaviour, erasing legitimate personalization along with the leak. We argue that the reason is a tension between the requirements themselves: a persona model owes an expertise advantage to a matching identity, robustness to irrelevant attributes, and fidelity to graded ones, yet any procedure that makes a model ignore an identity also erases the expertise signal that makes personas useful. We propose CIFR, a reinforcement-learning method that operationalizes these desiderata as a reward. For each item, CIFR rolls out neutral, irrelevant, and relevant personas, then penalizes decision shift under the irrelevant persona (counterfactual invariance), rewards the correct fidelity ordering across relevant personas of graded expertise, and preserves accuracy. On the Principled-Personas suite, CIFR cuts the irrelevant-persona decision-shift rate from 23.4% to 6.1% and raises fidelity (Kendall's $\tau$) from 0.31 to 0.58, while matching the accuracy of a persona-blind reinforcement-learning control and introducing no new sycophancy. 

---
# CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals? 

**Authors**: Yingguo Gao, Zhitong Dong, Jicai Pan, Jingting Ding, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23691)  

**Abstract**: While reinforcement learning with verifiable rewards (RLVR) has achieved remarkable success in language model reasoning, it still lacks fine-grained credit assignment. To bridge this gap, recent methods extract self-derived credit signals directly from the policy itself, such as token entropy, on-policy self-distillation (OPSD), and answer-belief probes, as training-free proxies for token- or step-level credit. Yet can signals derived from the model itself genuinely provide reliable credit assignment? To investigate this question, we introduce \textsc{CA-VAL}, a benchmark for systematically evaluating self-derived credit signals at the step level. \textsc{CA-VAL} evaluates each signal along two complementary axes: (i) whether it faithfully captures a step's oracle advantage (its contribution to final-answer success, estimated via independent Monte Carlo rollouts), and (ii) whether it identifies mathematically erroneous reasoning steps. Across $\sim$3,000 candidate steps from $\sim$200 math problems and two models, existing self-derived signals struggle on both fronts. On our primary OLMo-3-7B common evaluation set, even the best signal reaches a within-prefix correlation of only $0.246$ with the Monte Carlo advantage estimate and at most $54.5\%$ balanced accuracy at predicting advantage direction, while specialized credit signals do no better than plain likelihood at catching erroneous steps. Taken together, our findings suggest that the empirical gains of such methods may stem from mechanisms other than accurate credit assignment. 

---
# SECI: Benchmarking Social Event Fidelity in Brain-Conditioned Video Understanding and Reconstruction 

**Authors**: Shuai Huang, Haodong Jing, Jiaqi Zhang, Zhehao Xiao, Yongwei Zheng, Wenbo Li, Shuhui Zheng, Chendong Qin, Hengyu Zhang, Yongqiang Ma, Hongming Shan, Junping Zhang, Yifan Yuan, Badong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23690)  

**Abstract**: Visual similarity alone cannot establish whether brain-conditioned video reconstruction preserves who attends to, communicates with, or interacts with whom. We introduce \seciEmph{Social, Emotional, and Cognitive Interactions (SECI)}, a benchmark linking machine-generated event graphs for 8,100 CineBrain clips to 32,400 participant--clip observations. The graphs encode speech, affect, and directed interactions across five temporal bins. Independent annotations of 156 representative clips yielded attention F1 scores of 0.322 for same-bin agreement and 0.179 when actor identity and direction also had to match. A blinded audit of 202 jointly annotated clips confirmed gaze in 13 of 14 jointly marked cases and shared direction in three of six. We develop NeuroSECI and benchmark five decoders using electroencephalography (EEG), functional magnetic resonance imaging (fMRI), or both. All five joint decoders surpassed the training prior in actor-presence timing, but none in directed-relation macro F1. Recording exchanges changed 0.1\% to 13.8\% of direction decisions without a clear accuracy advantage for matched recordings. Human review of 200 held-out clips raised the original NeuroSECI's matched F1 from \seciEmph{0.1724~to~0.5235} on 37 attention queries, whereas recording exchange changed human-scored F1 by only \seciEmph{0.0011}. Further review of 99 clips found agreement with human direction on 16 of 27 eligible queries under either recording assignment. Two blinded readers confirmed original actors and gaze direction in \seciResult{9~of~21} reconstructions using visually selected inputs, but \seciResult{none} using brain-selected inputs. SECI establishes a framework for evaluating stimulus-specific social event fidelity beyond visual similarity. We release the \mbox{\href{\DataURL}{\seciHFmark SECI annotations}} and \mbox{\href{\CodeURL}{\seciGHmark SECI benchmark code}}. 

---
# PaRD-Act: Persona-as-Rationale Distillation for Activity-Chain Generation 

**Authors**: Guoliang Feng, Chaewon Yoon, Soomin Woo, Seongjin Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23686)  

**Abstract**: Activity chains describe the sequence of individuals' daily activities and trips, including activity types, locations, durations, and transportation modes. They provide essential information for travel behavior analysis and transportation planning. Existing methods commonly use demographic attributes to generate activity chains beyond the limited samples of household travel surveys (HTS), but generally lack editable personas that explicitly represent the behavioral context associated with activity chains. This study proposes persona-as-rationale distillation for activity-chain generation (PaRD-Act), a teacher-student framework that transfers survey-based behavioral representations to a compact activity-chain generator. The teacher uses abductive inference to construct plausible personas and behavioral rationales from respondents' information on demographics and observed activity chains. The compact open-weight student then learns the reverse generative relationship through conditional maximum-likelihood training on these explanations and observed activity chains, so that it can generate these components sequentially from demographic attributes alone. The framework further calibrates the individual outputs to agree with the population-level distribution of observed activity. The proposed framework is evaluated against six activity-chain generation baselines using four HTS from Minneapolis-Saint Paul in the US, England in the UK, the Netherlands, and Melbourne, Australia. PaRD-Act outperforms all baseline methods across four regions under the same candidate selection and school-activity repair, with realism scores 7-13\% lower than those of the strongest aligned baseline. 

---
# When Redaction Breaks Debugging: Measuring and Mitigating Diagnostic Information Loss in LLM Agent Traces 

**Authors**: Chaitanya Anne, Deepthi Sai Anantaneni, Satya Chalavadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23685)  

**Abstract**: Debugging an LLM agent means reading traces that hold personal data, and the redaction pipeline decides what the debugger can still see. We compare ten redaction views of agent traces on diagnosis and privacy, using a synthetic support-agent testbed, a trained probe, four LLM judges, Microsoft Presidio, and identity mistakes made by real LLM agents. Identity faults survive redaction only if the view keeps the comparison that defines them. Typed placeholders (<EMAIL>) hid 94-100% of injected identity faults from three judges and all natural identity mistakes in a prespecified held-out study (0 of 79 named, against 35 on full traces). Numbered placeholders (<EMAIL_1>) kept the injected faults but only 15 of the 79 natural ones, because agents told customers apart by partial identifiers ("phone ends in 5349") that placeholders sever. Our main contribution, derived tokens that tie such a fragment to the token of its full value (<PHONE_2.last4>), raised this to 27 of 79 (prespecified primary test, exact McNemar p = 0.0018). The gain requires a detector that catches most full values: in a controlled sweep it held at 85% and 100% recall (+12.7 and +13.9 points) and vanished at 70% and below, and with Presidio it fell to 2.5 points (p = 0.77). The natural mistakes came mostly from one agent (73 of 79). On the privacy side, detector coverage and key scope matter far more than token spelling; Presidio left 56% of traces with a readable identifier. Content-free views also led a judge to accuse correct agents of looping until its brief stated the retry rule. We separate results that follow by construction from those that are measured. 

---
# Evidence-Bottleneck Agent for Psychiatric Diagnosis: Measuring and Restricting What Moves the Decision 

**Authors**: Jian Sun, Min Hu, Zongjun Zang, Yu Wang, Junhao Chen, Zhiqian Yang, En Zhang, Bowen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23655)  

**Abstract**: Large language models are being studied for psychiatric diagnosis, but accuracy does not reveal what a diagnosis rests on. A patient's account mixes clinical evidence (symptoms and their time course) with self-reported diagnoses, emotional expression and unrelated details. We introduce a placebo-controlled audit that measures the influence of each information type on one scale, pairing every targeted edit with a control edit to remove the effect of editing. Across ten models, a diagnosis named by the patient was the strongest non-clinical influence and often outweighed an individual criterion, whereas emotional expression had little influence once editing was controlled; which symptoms were reported mattered more than how long they had lasted. Instructions, criteria lists and existing diagnostic agents did not remove the self-label influence, because their deciding models still read the whole account. We propose the Evidence-Bottleneck Agent, which extracts typed notes sentence by sentence, links each note to its source and gives the deciding model only the resulting evidence record. On MentalBench, LingxiDiag and E-DAIC, the agent reduced the influence of self-reported diagnoses and irrelevant sentences. Across four readers on MentalBench, the influence of a wrong self-label fell from 1.62--3.60 to 0.00--0.18 log-odds units, while time-course sensitivity and accuracy increased. Two psychiatrists judged more than 91% of the notes accurate and the criterion judgements consistent with their own. Restricting what the deciding model reads was more effective than instructing it what to ignore, and the record lets clinicians check what each diagnosis rests on. The code is publicly available. 

---
# Beyond Voting: Learning Internal Correction from Answer Competition 

**Authors**: Xu Tang, Kun Wang, Haolang Lu, Wenbing Tao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23653)  

**Abstract**: When a large language model is sampled repeatedly for the same question, the resulting outputs can expose a reachable target alongside a recurrent competitor. Such output variation is commonly used for post-hoc voting, verification, or reranking. A question that remains insufficiently explored is whether such output variation also reveals reusable internal answer competition that can support correction from within the model, rather than merely providing candidates for selection. In this work, we propose Mean Branch-Contrast Correction (MBCC), which contrasts a target with a competitor, computes the target-over-competitor gradient of the likelihood margin at the prompt-final post-block residual state, and aggregates these gradients across training examples into a fixed correction direction. For each held-out prompt, MBCC performs a frozen prefill-only intervention with one hooked prompt prefill and one small relative-additive update at each layer of a frozen five-layer window; the ten seeded continuations reuse the resulting intervened prompt cache, with no decoding-step intervention. Experiments across four context-grounded datasets and three models show that MBCC consistently improves Pass@10 and substantially outperforms strictly matched Endpoint Activation Difference (EAD) and Probe-based Residual Steering (PRS) baselines. Further internal analyses show that target and competitor answers form a readable separation in endpoint residuals, while target-over-competitor gradients at the prompt-final post-block residual state provide a more effective signal for intervention. These results show that recurrent model-generated competitors, when paired with task-provided targets, provide a reusable within-task signal for internal correction. 

---
# DraftForge: Dimensioned Engineering Drawings to CadQuery 

**Authors**: Siddhartha Datta  

**Link**: [PDF](https://arxiv.org/pdf/2612.23643)  

**Abstract**: Mechanical parts are still often specified by 2D engineering drawings, and turning a drawing back into a CAD model is slow, skilled work. Learning this task needs drawings paired with the models they define, and such pairs are scarce. We present DraftForge, a synthetic dataset of 24,457 multi-view engineering drawings (22,171 clean, 2,186 restyled, and 100 bonus `extra` drawings) covering 18,476 parts across 20 mechanical part families (plates, stepped discs, shafts, fasteners, pins, clevises, keys, bearing housings, levers, linkages, connecting rods, master rods, and knobs), each paired with an executable CadQuery script. The drawings are complete sheets: orthographic views in first or third angle projection, sections, details and broken views where needed, dimensions, hole, thread and spline callouts, and usually a border and title block. The main design choice is that each script is written *from its drawing*: every value in the script is a number printed on the sheet, or an expression over printed numbers. The same part can be dimensioned in many correct ways, and its scripts differ accordingly, so a model must read the drawing rather than memorize one dimensioning pattern. A `dirty` subset of 2,186 restyled drawings (colors, fonts, blueprint styles, paper grime, scan-like shifts and tilts) tests robustness to real-world appearance. We describe the data, the checks that tie each drawing to its script, and the benchmark setup. 

---
# Biomedical AI Agent Efficiency: Benchmarking and Improvement with TraceCoach 

**Authors**: Zheren Zhu, Kento Tokuyama, Alisha Saboowala, Jiaqi Hu, Yogesh Pandit, Jin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23640)  

**Abstract**: Biomedical AI agents solve research tasks through iterative reasoning, retrieval, tool use, and code execution, yet evaluation typically emphasizes final-answer accuracy rather than end-to-end resource use. We instrument the open-source Biomni framework and serialize visible trajectories as normalized, step-aligned traces of outcomes, tokens, rounds, model-call and execution time, and tool activity. We benchmark four reasoning-model conditions on Biomni Eval1-100 and CompBioBench-100. Eval1 accuracy ranges from 62% to 68% despite a 17-fold difference in mean main-model tokens, while CompBioBench shows wider variation in accuracy (39-78%), completion, and long-running execution. Trace analysis further shows that costly and incomplete trajectories account for a disproportionate share of resource use and differ in their execution mechanisms across task regimes. We also introduce TraceCoach, which derives reusable efficiency guidance from paired development traces for a frozen target model. TraceCoach shows the clearest resource reductions on Eval1-100, where it reduced main-model tokens by 31.8% with essentially unchanged accuracy (62% to 63%); on held-out CompBioBench, resource-use changes were favorable in point estimate but most intervals included zero, and accuracy differences in both evaluations were within statistical uncertainty. These results support trajectory-level resource accounting as a framework for evaluating and improving biomedical AI agent efficiency. 

---
# End-to-End Condition Monitoring of a VFD-Driven Induction Motor Using Commercial IO-Link Vibration Sensors and a 1D Convolutional Neural Network 

**Authors**: Marisol Gil, Fernando A Suarez, Ramiro Valenzuela, Victor H. Benitez, Jesus Pacheco  

**Link**: [PDF](https://arxiv.org/pdf/2612.23637)  

**Abstract**: Automated monitoring of variable-frequency-drive (VFD) induction motors requires moving beyond static alarm thresholds and offline benchmarks. We build and stress-test an operating-regime monitoring pipeline on commercial hardware: an unloaded Baldor-Reliance IDNM3538 three-phase motor with two IO-Link triaxial vibration sensors (Balluff BCM R15E/R16E) and a Balluff Condition Monitoring Toolkit (CMTK) gateway streaming 1 Hz triaxial RMS acceleration over REST and MQTT. Using chronologically held-out test segments across 15 speeds (V1--V15, 5--50 Hz), a supervised 1D-CNN (12,591 parameters) trained on 4-sample sliding windows reaches 95.3% test accuracy (weighted F1 = 0.951) and 95.3% plus-minus 0.9% (population SD) across 5-fold cross-validation on training windows. Replayed at 1 Hz on a Raspberry Pi 5, inference averages 6.61 ms (11.73 ms max), and a 3 s setpoint-disagreement persistence rule suppresses isolated errors, leaving 5 steady-state false alerts (three from the 49/50 Hz overlap). In live MQTT tests on a host laptop, same-day runs achieve 91.25% accuracy on a two-band 8-speed subset (with within-band errors, including V15 predicted as V13) and 80.8% across 3 closely spaced low speeds. However, cross-day random-order validation across all 16 states (V0--V15) drops from 90.3% offline to 53.0% steady-state online (macro F1 = 0.475), exhibiting upward class shifts across V4--V8 and collapse onto V13 across V9--V15 alongside a >30% cross-day X-axis RMS shift on both sensors. These results show real-time edge feasibility for 1 Hz IO-Link telemetry while demonstrating that single-session splits overestimate cross-day stability, motivating multi-day data collection, rigid mounting, and seeded-fault validation. 

---
# SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs 

**Authors**: Haozhe Zhang, Zhen Long, Zining Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.23635)  

**Abstract**: Skills (this http URL) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environment interaction (nominal $p = 0.023$) was re-estimated at $+13.3$ pp (non-significant). Study 2's synergy failed to replicate after fixing serialization and budget-reporting bugs, underscoring the need for bug-audited, pre-registered agent ablations. 

---
# Finding scientific opportunities for artificial intelligence 

**Authors**: Zhongxiang Sun, Jiahao Zhao, Haolang Lu, Jiayuan Ding, Qi Li, Liang Pang, Kun Wang, Jun Xu, Ji-Rong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23625)  

**Abstract**: Artificial intelligence (AI) has advanced science largely by addressing predefined tasks, yet identifying where AI could further advance scientific knowledge remains challenging. We developed AI Science Navigator to identify research opportunities in the scientific literature. Across 24,349 question records in 24 fields, most research plans prioritized establishing conditions for learning and validation. Among 5,261 records that met our AI readiness criteria and showed limited AI progress, 47.2% showed substantial progress when all scientific methods were considered. Most literature-supported proposals for AI addressed specific scientific subgoals. Task-specific evidence assembled by AI Science Navigator improved ratings of model-generated research plans. Studies of four questions selected from its candidate list yielded measurable performance gains. Our approach makes scientific target selection a systematic, evidence-informed step in AI-driven discovery. 

---
# RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement 

**Authors**: Kaizhi Xu, Xiaohan Wang, Yuliang Zhang, Yunzhe Liu, Miao Su, Jinyan Su, Guijia Zhang, Chad Shi, Jiabin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23623)  

**Abstract**: Foundation-model agents are increasingly evaluated on long-horizon research and engineering tasks in which they must build, measure, and revise candidate solutions over hours of execution, a core ingredient of recursive self-improvement (RSI). Existing benchmarks each cover only one part of this capability and differ in software environments, hardware, budgets, and metrics, preventing direct comparison across models. We introduce RSI-Index, a living, versioned evaluation index powered by Novix-Infra, the execution infrastructure of our autonomous research platform Novix. Novix-Infra runs heterogeneous CPU and GPU task packages concurrently via composable runtime overlays and grades frozen submissions in isolated containers separate from the research workspace. Its inaugural release, RSI-Index v1.0.0, aggregates 104 long-horizon tasks from 13 benchmarks across five categories onto a difficulty-weighted 0-100 scale. Across 728 runs evaluating seven frontier models, we find that: (1) Opus 5.5 (60.89) and Sonnet 5.5 (60.75) lead a weighting-stable ranking that still masks 30-50 point divergences across individual benchmarks; (2) larger time and reasoning-effort budgets bring limited mean gains yet alter which model leads; and (3) isolated verification eliminates observed reference-answer leakage while research trajectories reveal methodological differences hidden behind tied final scores. Together, RSI-Index and Novix-Infra provide an open, continuously maintained benchmark and execution backbone for measuring frontier RSI capabilities as models and tasks evolve. 

---
# VeriMA: Memory-Enhanced LLM Agents for Verilog Code Generation 

**Authors**: Zhao Yuxin, Zhang Zhiqin, Zhang Ni, Hu Jinhai, Lin Zhuoyi, Cao Zhiguang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23601)  

**Abstract**: LLM-based Verilog code generation has shown promise in reducing manual hardware design effort, but current agent-based systems still struggle with complex Register-Transfer Level (RTL) tasks. Simulation feedback is often routed as raw failure information, repairs are weakly grounded in signal behavior, and iterative debugging can revisit ineffective edits. We propose VeriMA, a memory-enhanced multi-agent framework for RTL generation built around route-aware context orchestration, structured evidence feedback, and scope-aware memory. VeriMA routes retrieved candidates, design knowledge, verification results, waveform traces, and previous attempts across the staged agentic workflow. It converts waveform mismatches into semantic evidence for targeted repair and separates loop-local, task-local, and cross-task memory to reduce repetitive ineffective repairs. Experiments show that VeriMA surpasses current methods, achieving a 99.4% syntax pass rate and 97.4% functional pass rate on VerilogEval v2, as well as a 96.0% syntax pass rate and 88.0% functional pass rate on RTLLM v2. We further organize VeriMA as a reusable toolkit that connects the core generation, refinement, waveform-debugging, and memory modules with benchmark-specific loading and evaluation interfaces, enabling evaluation on more realistic RealBench tasks. 

---
# On-premises machine translation of Japanese medical lecture slides into English: a blinded comparison with cloud-based services and human translation 

**Authors**: Feng Han, Atsushi Yoshida, Natsuki Sato, Emir Turkes, Hiroki Endo, Kohsuke Kudo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23587)  

**Abstract**: Background: Translating medical lecture slides requires preserving meaning and layout. Cloud services raise concerns about external data transfer. We evaluated an on-premises pipeline for producing editable English drafts. Methods: Six Japanese medical lecture decks (298 slides) were translated using DeepL and a local pipeline combining a large language model, a course-specific glossary and rule-based layout repair. Human translations were available for five decks. Gemini and GPT were evaluated on 60 slides. Blinded raters assessed layout on 120 slides. For Local, DeepL and Human, adequacy and fluency were assessed on 60 segments and post-editing on 40 other segments. Results: Mean adequacy scores were 4.89, 4.70 and 4.74 out of 5, respectively (weighted kappa = 0.14). Mean fluency scores were 4.72, 4.63 and 4.73. The paired local-human fluency difference was -0.02 (95% CI -0.27 to 0.25). The editor revised 1/40, 7/40 and 10/40 segments, respectively. Glossary-term F1 scores were 0.81, 0.70 and 0.72. Only Local received the glossary, derived from human translations of four evaluated decks. In paired within-session comparisons, the updated local pipeline's layout error rate was 14.6 percentage points lower than DeepL's (95% CI 7.4 to 21.9) but 13.9 points higher than Human's (95% CI 9.0 to 19.3) and 9.3 points higher than GPT's (95% CI 2.9 to 15.8). Small text was noted on 18/120 local slides. Gemini and GPT each left 6/60 slides entirely untranslated, compared with 0/120 for Local. Local processing averaged 27 minutes per deck, versus an estimated 5.5 hours for manual translation and revision. Conclusions: The pipeline produced highly rated drafts without external data transfer. Layout and readability still warrant human review. Workload savings remain uncertain because full-deck review time was not measured. 

---
# AI as Additional Intelligence: A Measurable Standard for Human Augmentation 

**Authors**: BM Anisuzzaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.23579)  

**Abstract**: Artificial intelligence can extend human intelligence, but observed performance gains need not reveal the mechanisms that produce them. We propose reading AI as Additional Intelligence and define it as a signed, human-relative quantity: the expected improvement of human-AI performance over human performance. Additional Intelligence is distinct from strict complementarity, which requires exceeding the better standalone comparator, and from feasible structural complementarity, one mechanism that can produce it. A binary requirement-assignment model separates competence, coordination feasibility and execution. We derive sharp identification bounds from paired outcomes and show how independently justified restrictions on execution reliability and standalone-failure ambiguity narrow them; without such restrictions, outcome data alone cannot establish the structural mechanism. A secondary analysis of 3,000 chess trials from 100 participants finds 16.00 percentage points of Additional Intelligence over pre-advice decisions (participant-stratified bootstrap interval: 14.13-17.93), comprising 20.63 points of corrections and 4.63 points of lost correct decisions. Final accuracy falls well below high-quality advice, but point estimates exceed both comparators when advice quality is low (one of two intervals excludes zero), so the sign of strict complementarity depends on the advice schedule. These observations illustrate the measurement distinctions rather than validate the latent model or establish causal effects. Because Additional Intelligence can be negative, the framework treats it as a standard that AI must meet rather than a property it possesses, assessed alongside risk, agency and subsequent unaided capability. 

---
# UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra 

**Authors**: Yanting Li, Lei Wang, Wen-Cai Ye, Enyan Dai, Li Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23572)  

**Abstract**: Identifying unknown small molecules from tandem mass spectra and predicting spectra from molecular structures are complementary tasks with conflicting representation requirements: identification benefits from robustness to changing experimental conditions, whereas simulation must capture how collision energy and ionization chemistry alter fragmentation. Existing approaches typically train separate specialist models--often chaining external formula predictors, fingerprint encoders, forward simulators, and generators--limiting information transfer between forward and inverse modeling. We introduce UniMS, a unified bidirectional model that addresses this tension via shared peak-set and molecular-graph Transformers paired with task-specific low-rank adapters. Within one checkpoint and with zero external learned predictors at inference, UniMS performs mass retrieval, formula retrieval, exact-mass forward simulation, and database-free de novo generation both with and without a known chemical formula. Its internal forward simulator closes the loop between forward and inverse modeling: the same simulator generates synthetic exact-mass training spectra for 8.9 million unlabeled molecules and verifies candidate structures at inference alongside peak-atom alignment and an embedded Set-Transformer ranker. On MassSpecGym, UniMS reaches 20.35% Top-10 known-formula and 12.90% Top-10 unknown-formula de novo accuracy, 57.44% full-test mass retrieval Hit@1, and 0.5447 Jensen-Shannon similarity on the simulation challenge, advancing retrieval, leading distribution agreement, and setting new state of the art for database-free structure elucidation. Code is available at this https URL. 

---
# TradingTeam: Programmatic Multi-Agent Orchestration for Financial Decision Making 

**Authors**: Shaolei Zhang, Shiqi Meng, Ju Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.23566)  

**Abstract**: Autonomous financial trading aims to make market-informed decisions that generate returns, imposing two competing requirements on large language model (LLM)-based agents: adapting to the external market dynamism of each trading day while preserving internal logic fidelity in how specialist analyses are combined. Existing methods either rely on predefined workflows, which limits their adaptability to dynamic market conditions, or employ flexible multi-agent frameworks that lack explicit financial collaboration logic. In this paper, inspired by how human financial teams reach daily decisions, we propose TradingTeam, a multi-agent trading system that jointly addresses external market dynamism and internal logic fidelity through dynamic multi-agent instantiation and programmatic orchestration over a financial intermediate representation (IR). Specifically, at each decision point, a meta agent first instantiates a team of specialists tailored to the current market state from a shared agent pool. An orchestration agent then generates an executable program in the financial IR, whose nodes interleave agent invocations with deterministic operator primitives that encode explicit financial aggregation logic. To keep pace with evolving market conditions, we further introduce a reflection agent that continually updates both the agent pool and the IR primitives based on prior decisions and subsequent market movements. In this way, TradingTeam enables a multi-agent system to emulate how a human financial team dynamically organizes specialists and coordinates their analyses to reach daily trading decisions. Experiments on five widely used trading benchmarks demonstrate that TradingTeam outperforms existing multi-agent trading systems, highlighting its potential for autonomous financial trading. 

---
# Training PINNs to Model the Neutron Flux during a Reactor Transient over a 1-d Slab 

**Authors**: Jacob Whitehill, Xinyan Wang, Stephen Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.23560)  

**Abstract**: We investigate how to apply physics informed neural networks (PINNs) to model the neutron flux over a 1-d slab during a reactor transient. In an idealized reactor scenario in which the true neutron flux $\phi$ and one-family delayed precursor $C$ can be derived analytically via a manufactured solution , we show that (1) standard PINN training, along with many variants (such as dynamically reweighted loss terms, different model sizes and designs, and gradient surgery), fails due to the neural network collapsing to a near-constant solution, even with L-BFGS post-training. Here, successful PINN training is achieved with (2) a multiplicative ansatz for $\phi$ that enforces the initial and boundary conditions by definition along with (3) decoupling the training of $\phi$ and $C$ by estimating the pre-cursor via Gaussian quadrature. Using the proposed method, the neutron flux $\phi$ was estimated with a relative error of less than $2.5\times 10^{-3}$ w.r.t.~ground-truth values. Finally, (4) we show a proof-of-concept of training a single PINN to estimate the flux over an entire family of possible flux transients and then illustrate how the inverse problem can be solved, using a small set of flux sensors to recover the specific transient and the full spatiotemporal flux field. 

---
# Ambiguity-Aware AI Auditing: A Risk-Based Governance Framework for Psychiatric Decision Support 

**Authors**: Guanghua Wang, Hongmin William Du, Zimeng Lyu, Yan ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.23553)  

**Abstract**: Artificial intelligence is increasingly used to support organizational decision making, creating new challenges for governance, accountability, and oversight. Existing evaluation approaches emphasize predictive accuracy but provide limited insight into ambiguity, uncertainty, and audit risk. This study proposes an ambiguity-aware AI auditing framework that integrates multiple evidence perspectives, overlap-aware audit severity, and risk assessment mechanisms. Using psychiatric diagnosis validation as an empirical context, the results show that decision ambiguity is a major driver of audit unreliability and that risk-based auditing can effectively prioritize human review. The findings contribute to AI governance by linking ambiguity, audit risk, and oversight decisions. 

---
# How Far Can Associative Learning Take a Pretrained Language Model? 

**Authors**: Maxwell Fung, Arman Omidvar  

**Link**: [PDF](https://arxiv.org/pdf/2612.23547)  

**Abstract**: Recent in-place inference-time training methods on Large Language Models (LLMs) have demonstrated improved long-context reading comprehension and basic fact recall. These inference-time training methods update the MLP's incoming weights as soon as its activations are computed, learning by strengthening associations between concepts in the text, rather than through prediction error. This raises the question: how far can associative learning take an LLM? In this work, we introduce the Hebbian Update, and investigate the extent of new capabilities LLMs can acquire by learning through it. We ran 3 experiments on Qwen2.5-1.5B to investigate this. 1) We invented 512 facts. Qwen performed associative updates as it read each complete fact. Compared to the frozen Qwen accuracy of 0%, the updated model recalled 98.4% of newly assigned facts (504 of 512), storing 32 facts at a time. But can it teach LLMs more complex, generalized behaviors beyond fact memorization? 2) We test this by inventing new math operators, then we attempt to teach it to the LLM. Across nine rule-symbol combinations, accuracy on held-out expressions rose from 3.0% to 66.5% after training on solved examples and to 81.0% after rule-guided training. This shows that LLMs are capable of learning complex, generalized concepts, using inference-time associative updates. 3) Lastly we investigate whether LLMs can recall large bodies of text through only associative learning. Compared to the baseline frozen model which only recalled 1.1% of tokens across the stories, the updated model could perfectly recite 100% of stories starting from their titles. These experiments extend prior work by showing that associative updates can support learning beyond factual recall, achieving performance comparable to AdamW at substantially lower update costs. 

---
# NLS: Native Local Search for Asymmetric Routing via Learned Guidance 

**Authors**: Lejun Zhou, Yi Ju, Scott Moura  

**Link**: [PDF](https://arxiv.org/pdf/2612.23542)  

**Abstract**: Many real-world routing settings are inherently asymmetric because travel cost depends on direction. However, high-quality local search solvers, most notably the Lin-Kernighan-Helsgaun (LKH) family, typically handle asymmetry through the Jonker-Volgenant transformation, which expands an $n$-node asymmetric instance into a $2n$-node symmetric one. The absence of a native asymmetric search framework has consequently limited most learning-guided local search research to symmetric Euclidean routing problems. We close this gap on the solver side by developing a native local search for constrained asymmetric routing that operates directly on the original $n$-node directed representation. Beyond the solver itself, we introduce a learning framework tailored to the information consumed by local search. First, row-column cross-entropy trains the model to rank expert tour edges highly among incoming and outgoing candidates, aligning the learning objective with the decisions made during the search. Second, a constraint-informative supervision pretest supports training set filtering by identifying candidate training sets whose expert tours provide meaningful supervision for learning constraint-aware guidance. To our knowledge, our method is among the first to integrate learned incoming and outgoing edge rankings into native $n$-node local search for constrained asymmetric routing. Across synthetic benchmarks and real-world instances, our learning-guided local search achieves consistent improvements over LKH's $\alpha$-nearness candidate guidance on asymmetric routing problems. 

---
# Automated Auditing: Expanding Independent Oversight of Frontier AI Companies 

**Authors**: Joshua C. Yang, Catherine Ge-Wang, Addie Foote, Alejandro Tlaie Boria, Alfie Lamerton, Anand Shah, Andrew Sorota, Andrew Trask, Azza Bouleimen, Caleb Parikh, Dave Banerjee, Divya Siddarth, Dohun Lee, Fazl Barez, Filippo Staffoni, George Balston, Gregory Kollmer, Imanol Schlag, Jacob Charnock, James Lucassen, Jasmine Li, Jason Wolfe, Joal Stein, John Kitaoka, Koen van der Veen, Krish Sen, Leyton Ho, Louis Cooper-Thomson, Madeleine Lee, Michael Ofengenden, Michael Celone, Miles Brundage, Nicholas Caputo, Patricia Paskov, Rishi Bommasani, Robert McCarthy, Robert Trager, Sean McGregor, Sraavya Sambara, Tyler Tracy, Tyna Eloundou, Wayne Tee, Yasmine Frizlen, Zarinah Agnew, Jeff Wu, Michiel A. Bakker  

**Link**: [PDF](https://arxiv.org/pdf/2612.23541)  

**Abstract**: Frontier AI companies are increasingly using AI agents to conduct research, run experiments, and train new models. As AI agents take on more research and engineering work, human auditors face a growing volume of increasingly complex records, including agentic traces of model reasoning, tool calls, and environment outputs. Meanwhile, the rapid pace of AI development means that audit findings can quickly become outdated. How can independent oversight keep pace with frontier AI development?
We propose automated auditing, in which AI agents support or conduct investigations on behalf of independent human auditors. AI agents running within a frontier AI company's infrastructure could examine sensitive internal records and release findings and supporting evidence under agreed disclosure rules. This could expand the capacity of human auditors to examine evidence, investigate more complex claims, and verify safety commitments even in low-trust settings.
We develop a framework for automated auditing and identify five minimum requirements for its credibility: complete, tamper-evident logging, protected access to evidence, reliable AI auditors, reviewable findings, and independence from the audited company. We examine risks and failure modes, including incomplete records, adversarial manipulation, and false assurance.
We outline a research agenda and propose bounded pilots as steps towards continuous, independent oversight of frontier AI development. In the longer term, such oversight could open up new possibilities for strengthening international coordination, broadening democratic participation in shaping AI development, and mitigating the concentration of power in the hands of a few frontier AI companies. 

---
# Using Metareasoning for Strategy Guidance during Troubleshooting 

**Authors**: James R. Kirk, Steven J. Jones  

**Link**: [PDF](https://arxiv.org/pdf/2612.23505)  

**Abstract**: Troubleshooting, the ability to identify and repair faults, is an essential capability of intelligent agents. Existing SoA computational approaches focus on single strategies selected to match the fault class when it is known a priori. To address novel faults, when the class is unknown beforehand, an agent must consider multiple strategies, but selecting the right one is challenging given the unknowns. Inspired by human troubleshooters, we look to metareasoning (reasoning about reasoning) to guide strategy selection. We present an approach to multi-strategy troubleshooting within a cognitive architecture that integrates multiple troubleshooting strategies and implements appraisals to facilitate the metareasoning needed to inform strategy selection and change. We describe the theory of our approach and provide details of the implementation of new metacognitive state appraisals, troubleshooting strategies, and metareasoning. Our initial results show that the approach efficiently solves various novel fault scenarios in the Factorio factory simulation game by using multiple strategies and switching between them when the agent fails to make progress. 

---
# QIFSXAI-CGM: Reliability-Aware Quantum-Inspired Feature Selection for Glucose Estimation and Glycemic State Classification from Multimodal Wearable Signals 

**Authors**: Md Shohel Rana, Tanoy Debnath  

**Link**: [PDF](https://arxiv.org/pdf/2612.23494)  

**Abstract**: Accurate glucose estimation from wearable physiological signals remains challenging, particularly in underrepresented glycemic ranges. Conventional feature-selection methods primarily optimize aggregate predictive performance, potentially overlooking substantial errors at glycemic extremes. This study introduces QIFSXAI-CGM, a reliability-aware quantum-inspired feature-selection framework integrating global and worst-range regression errors, feature redundancy, selector consensus, and modality-aware acquisition burden under an exact feature-budget constraint. Preliminary reliability-aware local-search (RA-LS) experiments on a recorded-group-held-out PhysioCGM-derived benchmark retain 10 of 27 candidate features and achieve a mean absolute error (MAE) of 20.05 mg/dL, compared with 23.31 mg/dL for QIFSXAI-REG and 21.12 mg/dL for mutual-information selection. Worst-range MAE decreases from 65.36 to 51.81 mg/dL relative to QIFSXAI-REG, while a paired recorded-group bootstrap yields an MAE difference of -3.27 mg/dL (95% interval: [-3.87,-2.65]). Direct five-state classification using the selected features achieves a macro-F1 score of 0.734 and a quadratic-weighted kappa of 0.777. Nevertheless, regression predictions remain concentrated within the target glucose range, limiting hypoglycemia recognition. These findings motivate reliability-aware feature selection while emphasizing the distinction between numerical accuracy and glycemic state recognition. Validation of the integrated optimizer, authenticated participant-independent evaluation, and prospective synchronized measurements remain necessary before clinical application. 

---
# FalseLead: Auditing Research Records for Reliable AI Self-Improvement 

**Authors**: Xingdi Yuan, Chang Su, Zigeng Xu, Raphael Tang, Hyunwoo Lee, Adam Vawda, Emine Yilmaz, Zhengyan Shi, Yao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23467)  

**Abstract**: Imagine a recursive self-improvement (RSI) system that uses the records of its past experiments to decide what to try next. If those records contain incorrect or unsupported conclusions, the system may pursue unpromising ideas or abandon useful ones. Because these records can grow faster than people can check them, the system needs to be able to check its conclusions against the experimental evidence. We introduce FALSELEAD, a benchmark that evaluates this ability using experimental records from a real language model training project. Domain experts used AI agents to run and document experiments, then consulted these records to decide what to try next. Each of the 33 tasks presents the records as they stood at a particular point in the project. The agent must identify misleading claims and support each finding with evidence available at that time. Among the six systems in our main comparison, Claude Opus 5.5 in Claude Code scores highest, finding an average of 38.9% of the reference problems per run. It also misses nearly two thirds of the errors that the research team later corrected, even though the earlier records contain enough evidence to identify each one. Across the full benchmark, recall rises to 53.7% when we combine Opus's three runs per task, and to 84.6% when we combine all 18 runs from the six systems. Current models still miss many errors in a single audit, but the high combined recall suggests that their complementary findings could provide supervision for training more thorough auditors. 

---
# MANTA: Medical Answers, Natively from Text And images 

**Authors**: Max Van Puyvelde, Marija Pizurica, Ibrahim Gulluk, Wim Van Criekinge, Olivier Gevaert  

**Link**: [PDF](https://arxiv.org/pdf/2612.23439)  

**Abstract**: Medical AI systems routinely face decisions over a closed set of answers, such as whether an abnormal finding is present or which diagnosis fits a case. Generative language models, however, answer such questions in free text that must be parsed, and they lack the calibrated confidence needed to handle uncertain cases. We address both limitations with MANTA, a family of multimodal decision models. MANTA takes a case (text, images, or both) with its structured questions and returns a calibrated probability for each answer option in one forward pass, with no text generation. MANTA is trained on 8.5 million decision requests converted from public datasets spanning most medical imaging modalities, physiological signals, and clinical text. We release two open-weight models, MANTA-27B and MANTA-4B, the latter of which runs on a single 16 GB GPU. On held-out test data of its training sources, MANTA-27B and MANTA-4B answer 87.8% and 87.3% of the medical questions correctly, compared with 71.2% for the best general decision model, and their probabilities are well calibrated (expected calibration error 0.021 for MANTA-27B). Both also outperform the frontier language models we compared. To assess its clinical value in practice, we integrated MANTA into ten published agentic medical systems, delegating to it the discrete decisions otherwise made by the language model (such as tool selection and final-answer selection). Without any fine-tuning, MANTA improved nine of the ten systems, reducing language model usage by up to 82% and raising final-answer accuracy by 4 to 37 percentage points. With MANTA, we establish calibrated decision models as a practical enabling technology for medical AI, as standalone predictors across modalities and as decision layers in agentic systems. 

---
# Semi-Privileged Critics for Real-World RL 

**Authors**: Himanshu Gaurav Singh, Fazal Mittu, Pieter Abbeel, Jitendra Malik, Angjoo Kanazawa, Abhishek Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.23433)  

**Abstract**: We introduce RL with Semi-Privileged Critics (SPC), which uses a frontier Vision-Language Model not only to assign intermediate rewards, but also to supply asymmetric state conditioning for critic learning in real-world off-policy reinforcement learning. SPC proposes to use frontier VLMs to extract two signals for the critic: (i) binary intermediate rewards upon verified subtask completions, and (ii) text-based high-level state attributes relevant to task-progress that are appended exclusively to the critic input. Intermediate rewards simplify credit assignment by shortening the horizons over which TD learning must bootstrap, while the state attributes simplify value estimation by supplying features that the critic would, otherwise, have to learn in latent space by predicting TD targets from raw observations. We find that this semi-privileged information substantially improves real-world RL. Across a suite of long-horizon, contact-rich manipulation tasks: including loading dishes into a dishrack, extracting credit cards from thin card holders, installing phones into protective cases, cleaning up a table, and unscrewing bottle caps, SPC improves success rates and increases execution throughput by 2.64x on average. Additional details and videos can be found at this https URL 

---
# Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials 

**Authors**: Xiaodi Li, Sai Vuruma, Sunyang Fu, Maria Vassilaki, Nansu Zong  

**Link**: [PDF](https://arxiv.org/pdf/2612.23428)  

**Abstract**: Objective: To develop and evaluate an agentic AI framework for optimizing clinical trial eligibility by integrating protocol information, real-world feasibility, and treatment-outcome heterogeneity, using Alzheimer's disease trial NCT00428389 and Mayo Clinic data. Methods: We adapted the trial to longitudinal medication trajectories, defining donepezil-only, donepezil-to-rivastigmine switching, and rivastigmine-only cohorts. Criteria were classified as strict inclusion, strict exclusion, confounder, or operational/drop using protocol information, clinical knowledge, observability, and physician review. We assessed 25-week adverse events using propensity-score matching and adjusted Cox models. Given nonsignificant overall associations, a heterogeneity of treatment effect (HTE) Optimization Agent identified clinically interpretable predicted-benefit and predicted-risk eligibility subgroups. Results: Overall associations were nonsignificant for switching (HR 1.014, 95% CI 0.572-1.800; P=0.9613) and rivastigmine-only treatment (HR 1.068, 95% CI 0.848-1.345; P=0.5777) versus respective donepezil-only controls. After optimization, switching was associated with lower adverse-event hazard in the predicted-benefit subgroup (HR 0.434, 95% CI 0.205-0.917; P=0.0287) and higher hazard in the predicted-risk subgroup (HR 2.608, 95% CI 1.147-5.930; P=0.0222). Rivastigmine-only treatment showed similar patterns: lower hazard in the predicted-benefit subgroup (HR 0.405, 95% CI 0.198-0.827; P=0.0132) and higher hazard in the predicted-risk subgroup (HR 1.449, 95% CI 1.040-2.018; P=0.0282). Conclusion: Agentic AI can integrate protocol knowledge, real-world feasibility, and treatment heterogeneity to generate interpretable eligibility strategies. Optimized subgroups are hypothesis-generating and require independent prospective validation. 

---
# NeMo Safe Synthesizer: Multimodal Synthetic Time Series Generation for Sensitive Data 

**Authors**: Sean T. Yang, Nina Xu, Marjan Emadi, Alexa Haushalter, Aaron Gonzales, Matthew Kornfield, Kendrick Boyd, Maarten Van Segbroeck  

**Link**: [PDF](https://arxiv.org/pdf/2612.23422)  

**Abstract**: Sequential datasets that combine structured events and natural language support industrial forecasting, workflow modeling, and agentic AI, but sensitive content often prevents their reuse. We present NeMo Safe Synthesizer, an open-source library for generating ordered mixed-type records under a shared schema. It jointly models numeric, categorical, and free-form text fields, preserves within-entity order, and supports training and generation in customer-managed environments. Because customer use cases involve sensitive data, the associated datasets and evaluation outcomes are confidential. We therefore use two public datasets to provide reproducible evidence of technical performance and the intended application workflow. TimeMMD evaluates forecasting utility across diverse real-world domains, while the Action-Based Conversations Dataset (ABCD) demonstrates how practitioners can transform sensitive sequential data into synthetic training data for downstream model development. On TimeMMD, Safe Synthesizer provides the best synthetic-data utility in nine of ten domain-region series and across all three forecasters. Mixed-type generation also outperforms the numeric-only ablation in nine series and for every forecaster. On ABCD, models trained only on synthetic conversations retain 90.4% of combined downstream utility. The privacy audit finds no exact replay of a complete training conversation, and model sweeps expose distinct privacy-utility operating points. Targeted synthetic enrichment improves downstream utility in all 12 action-state-tracking and 11 of 12 cascading-dialogue conditions. These results demonstrate the feasibility of generating useful mixed-type sequential data from sensitive records while balancing utility, privacy exposure, and deployment constraints. 

---
# From expert elicitation to computable scientific context for connected laboratories 

**Authors**: Luis F. Schachner, Vinith Thamizhazhagan, Sara Tanenbaum, John C. Tran, Pamela P. F. Chan, Mandy Kwong, Andy Chang, Maureen Beresini, Margaret Porter Scott  

**Link**: [PDF](https://arxiv.org/pdf/2612.23398)  

**Abstract**: Elicitation captures how experts work, why methods are chosen, and what can go wrong. Yet conversations are temporary, and documents often preserve only part of that context. In connected laboratories, automated workflows may complete or recover from failure without retaining enough information to determine whether outputs support the intended scientific decision. We studied five Bioanalysis cases covering protocol interpretation, mass-spectrometry method selection, parallel workflow views, scientific decision-making, and automation failure and recovery. The cases were intentionally heterogeneous, not experimental replications. Retained records were normalized toward reviewable assertions while preserving source, applicability, evidence role, compoundness, and review state. An assertion ledger separates expert communications from their subsequent normalization and modeling. Eligible, status-qualified assertions were projected into a knowledge graph linking decisions, evidence requirements, workflows, capabilities, failures, signals, and provenance, without upgrading their evidentiary status. Elicitation designs exposed complementary context: method rationale, conditional choices, evidence-selection guidance, and recovery knowledge. The automation case illustrated why technical completion alone does not establish scientific usability: failure, recovery, and surviving records may be visible to different observers. We propose a scientific transfer package and operational-validity framework that distinguish intended work, candidate realization, observed execution, review, and scientific interpretation. Together, the ledger, graph, and framework offer an initial trust architecture for incorporating expert feedback into connected laboratories without making representations more authoritative than their sources. Future work should test it across a real transfer or execution boundary. 

---
# Understanding LLM Failures in Cyberbullying Detection and Participant-Role Classification 

**Authors**: Layla Payton, Manuel Sandoval, Sam Kramer, Juan Rosendo, Satyaki Sikdar, Yasin Silva, TaiNing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23378)  

**Abstract**: Reliable cyberbullying analysis requires not only detecting harmful interactions but also identifying each participant's role. We evaluate large language models (LLMs) on these tasks by comparing model-generated annotations with human annotations of Instagram conversations under a multi-role classification scheme. Our accountability-oriented evaluation combines quantitative mismatch analysis, qualitative failure analysis, model-reported certainty, and prompting interventions. We organize recurrent errors into four mechanisms: pragmatic and social-meaning failure, surface-language interpretation failure, conversational and role-reasoning failure, and contextual decision errors. These errors indicate that toxic or negative language alone does not reliably determine interactional roles, particularly when distinguishing bullies from aggressive defenders or reasoning about multiparty and external incidents. The models also frequently express high certainty when assigning incorrect roles, raising concerns about the reliability of self-reported confidence. Prompting interventions do not substantially improve overall performance relative to direct prompting. These findings highlight the importance of evaluating interactional context, role-specific failures, error propagation, and confidence reliability when assessing LLM accountability in cyberbullying analysis. 

---
# Non-Deterministic Planning with Axioms 

**Authors**: Connor Little, Christian Muise  

**Link**: [PDF](https://arxiv.org/pdf/2612.23362)  

**Abstract**: Many extensions to modelling automated planning problems have been developed to help researchers solve more complex and expressive problems. Two such extensions are the introduction of non-determinism and derived variables (axioms). We further introduce \textit{\sys}, a new planner capable of handling both of these extensions. We introduce a suite of 7 novel benchmarks that involve both non-determinism and axioms based on combinatorial games and modifications of existing benchmarks to help test our implementation and compare \sys with other planners capable of handling the same formalism: Paladinus and MyND. Our planner outperforms the others across most domains, with notable exceptions where \sys fails. Additionally, we motivate the need for these problems by showing that equivalent domains without axioms yield far poorer performance across the board, with exceptions where axioms are used as one-to-one replacements. 

---
# Where Coders Disagree: Locating the Active--Constructive Boundary in the Requested Cognitive Demand of AI Writing Feedback 

**Authors**: Zewei, Tian, Michael Xiao, Alex Liu, Min Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.23360)  

**Abstract**: AI tools increasingly write formative feedback for K--12 students, but little is known about how reliably such feedback can be coded for the cognitive demand it requests. We adapted the ICAP framework into a rubric for requested cognitive demand and applied it to 500 AI-generated feedback messages on public grade 6--12 essays (PERSUADE 2.0). Every message ended with a request, so coding was in practice a choice between Active and Constructive. Two human coders, who saw the feedback but not the essays, agreed moderately ($\kappa = 0.48$, 95\% CI 0.33--0.63). Of 27 disagreements, 25 separated Active from Constructive. Most concerned requests to add or develop examples, typically on tasks without source texts. For such requests the rubric decides by the wording, whereas ICAP's distinction turns on whether the requested content is given or generated. Three language models from one vendor were more often split on the disputed items (11/27) than on the agreed items (9/73), but their disagreement missed most disputes. We discuss implications for rubric design and for auditing AI feedback. 

---
# Seeing Between the Lines: Measuring Visual Similarity from Text Alone 

**Authors**: Dana Levin, Tomer Morad, Dafna Shahaf  

**Link**: [PDF](https://arxiv.org/pdf/2612.23330)  

**Abstract**: Multimodal embedding models align images with their textual descriptions, suggesting that they should also capture visual similarity between texts. Surprisingly, we show that this is often not the case: existing models struggle to distinguish visually consequential changes from textually specific but perceptually minor details. We formalize this capability as a new task, visual similarity between texts, and introduce VISTA (Visual Similarity from Text Alone), a large-scale contrastive benchmark targeting common failure modes. We further present VISTA-CLIP, which substantially improves performance on the task while preserving CLIP's existing visual-semantic capabilities. 

---
# Guarding Agentic Conversations: Safety based Guard Models and Multi-Label Benchmark for Realtime Agent-to-Agent Traffic 

**Authors**: Ray Joseph, Pranav Narayanan Venkit, Vaibhav Vats, Onkar Thorat, Yixin Mao, Silvio Savarese, Shafiq Joty, Chien-Sheng Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23324)  

**Abstract**: AI agents increasingly negotiate, delegate and transact across organizational boundaries, introducing risks beyond conventional content safety. Existing guards primarily judge isolated messages against fixed harm taxonomies, overlooking contextual violations and tenant-specific policies. We introduce A2X-MultiLabel, a multi-label benchmark for agent-to-agent conversations spanning privacy, behavioral integrity and coordination failures. We also introduce A2X-Semantic-Guard, a family of guard models that evaluate each message in session context, with branched architectures that support independently editable policies. Our best guards achieve more than twice the micro F1 of a hosted general-purpose decision model, with over twentyfold fewer false alarms at comparable message-level detection rates. These findings highlight the importance of contextual, multi-label and policy-conditioned guarding for agentic traffic. 

---
# Forecasting AI Adoption Across U.S. States 

**Authors**: Khandker Sadia Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.23309)  

**Abstract**: As Artificial Intelligence (AI) adoption expands across sectors, understanding where and how adoption occurs has become an important research and policy question. However, AI adoption forecasting remains largely underexplored, partly due to the limited availability of timely and geographically detailed adoption data. The United States (U.S.) Census Bureau's Business Trends and Outlook Survey (BTOS) recently began tracking AI use across businesses, providing a new opportunity to study AI adoption dynamics at a fine geographic scale. In this paper, we formulate state-level AI adoption as a temporal forecasting problem and present, to the best of our knowledge, one of the first model-based approaches for forecasting AI adoption across U.S. states. We further use graph-derived features to capture cross-state adoption patterns and evaluate their predictive value beyond a state's own adoption trend. Specifically, we evaluate lagged features from national adoption trends, geographically neighboring states, and states with similar workforce composition. Our experiments show that these cross-state adoption features improve forecasting performance over models that rely only on a state's prior adoption values. Combining national, geographic, and workforce-based cross-state features provides the strongest overall performance, while state-level results show that their benefits vary geographically. These findings provide baseline models for AI adoption forecasting and offer insight into how cross-state adoption factors shape adoption dynamics across U.S. states. 

---
# Tractability of Multi-Scale Mereological Relations 

**Authors**: Quentin Cohen-Solal  

**Link**: [PDF](https://arxiv.org/pdf/2612.23278)  

**Abstract**: In this paper, we formalize multi-scale mereological relations and study the tractability of the satisfiability decision for qualitative constraint networks based on such relations. 

---
# Tractable Fragments of Topological Temporal Sequences of Constant-Size Moving Regions 

**Authors**: Quentin Cohen-Solal  

**Link**: [PDF](https://arxiv.org/pdf/2612.23274)  

**Abstract**: In this paper, we focus on qualitative temporal sequences of topological information about constant-size moving regions and on the multi-algebra framework from which it is de- fined. We start by identifying properties to simplify the ap- plication of tractability theorems of the multi-algebra frame- work. We then consider the context of topological temporal sequences describing the evolution of constant-size regions at consecutive time points. We show that unlike the context of variable-size regions, there are (large) algebraically tractable fragments containing all basic relations. 

---
# Global Fidelity Hides Queue Churn: Evaluating Compressed Tree Ensembles for Retrospective Fraud Review 

**Authors**: Zhaoyi Li, Chuhong Xu, Hang Xiao, Kainan Zhou, Lu Yi, Janet Sung, Gangzhen Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.23208)  

**Abstract**: Fraud systems compress boosted tree ensembles to reduce scoring cost, but analysts can review only a small fraction of incoming transactions. Compression is often assessed by label agreement or the area under the receiver operating characteristic curve (AUC), neither of which directly measures changes in the cases sent for review. We compare seven compression strategies on retrospective e-commerce and card-transaction windows using queue fidelity (QF): the fraction of the original review queue retained at a fixed capacity. On the first chronological split, truncated models retain at least 98.7% label agreement while changing up to 52% of review cases; a second split shows changes of up to 68%. Nine full models retrained with different seeds change about 3% of the e-commerce queue and 13% of the card queue without compression. Distillation generally preserves more cases at small model sizes; retained trees or small retrained models lead at larger sizes. In an exploratory selection analysis, adding QF to conventional model selection changed the chosen model in 39 of 48 dependent comparisons. Later-window QF rose in 31 of them, significantly in 22 under unadjusted pointwise 95% intervals, and fell in 7, never significantly; 16 of the 39 changed choices used larger models. Recall non-inferiority held in all 17 changed e-commerce comparisons but in only 7 of 22 on the card data. Exact-QF tree selection generally keeps more of the later queue than a smooth surrogate fitted on sampled rows. These findings support reporting queue overlap, fraud recall, scoring cost, and retraining variation when compressing fraud models. 

---
# Subliminal Priming: Models Trained on Mixture Preference Data are More Susceptible to Subliminal Transfer 

**Authors**: Yitian Sun, Yuxiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23123)  

**Abstract**: Subliminal learning transfers a behavioral trait from a teacher model to a student model through semantically unrelated data, such as number sequences, but the transfer typically requires more than 10k unique rows of data. We ask whether this data cost is paid separately for each trait or is shared across traits and can be paid in advance. We study this with \emph{subliminal priming}: a model is first finetuned on pooled number data from 50 teachers, each prompted to prefer a different item, none of which is the target trait, and then on data from a teacher that prefers the target. On Llama-3.1-8B and Qwen2.5-7B, priming with animal-preferring teachers lowers the number of unique rows needed for transfer by $\gtrsim 10$ times. Priming with teachers that prefer generic nouns from unrelated categories lowers it by $\gtrsim 3$ times, while priming with unbiased teachers raises it. A single primed model lowers the thresholds for several target traits, so most of the data cost is shared, and a generic preference in the teachers is sufficient. In activation space, the shift vectors of all biased teachers align with a shared preference direction; priming slowly builds a component along it, which the installing stage then grows quickly. How susceptible a model is to subliminal transfer therefore depends on its finetuning history, not only on subliminal data associated with the trait. 

---
# Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller 

**Authors**: Deepak Babu Piskala  

**Link**: [PDF](https://arxiv.org/pdf/2612.23085)  

**Abstract**: Most language-model reasoning methods have the model write. We ask how far a frozen 4B decision model, which returns only a calibrated distribution over caller-supplied options and generates no text, can solve multi-step constraint problems. A symbolic controller owns the state, schedules queries, and locks and erases answers, but never checks a constraint or removes an option; every judgment comes from the model. It does restate the digits each Sudoku unit contains, and much of the gain depends on these unit lists. Per-solve calibration removes a label prior, and confidence-ordered decoding, masked diffusion's adaptive unmasking schedule, locks the surest answers and re-asks. On 60 held-out 9$\times$9 puzzles this solves 15/60 (95% CI 16-37%), while one-shot prediction and Qwen3-4B reasoning under a 16k-token budget, which most of its chains exhaust, solve none. The model made no errors on locked cells whose digit can be read off the unit lists (683/683) and was right on 53% of unforced ones. Supervised readout heads raise solves to 23/60. On ZebraLogic the procedure more than doubles one-shot solves (27/200 to 61/200), but Qwen3-4B with thinking solves more on 50 puzzles (33/50 vs. 15/50). 

---
# Fast Decisions Like Jev: Dissecting System One Modeling for Multimodal Medical Reasoning 

**Authors**: Raza Imam, Dwarikanath Mahapatra, Mohammad Yaqub  

**Link**: [PDF](https://arxiv.org/pdf/2612.23041)  

**Abstract**: Many medical decisions are naturally bounded: selecting among diagnostic alternatives, answering structured clinical questions, or choosing among predefined findings does not require generating arbitrary text. Yet modern vision-language models (VLMs) typically approach these problems through autoregressive (AR) generation, producing an answer token by token before mapping it back to a decision. The emerging System One paradigm like Typesafe's Jev offers a different approach: when the possible outcomes are known, models can make the decision directly. However, these design choices have not been systematically disentangled for multimodal medical decision making under shared backbones, tasks, and evaluation conditions. We present Medical SysOne, a controlled empirical study of this design space across seven medical QA and VQA benchmarks. Rather than treating generation and direct decision models as two endpoints, we progressively examine what is gained by removing autoregressive decoding, learning specifically for decision making, adapting the underlying model, and ultimately moving from autoregressive to non-autoregressive (NAR) decision models. We further investigate how model confidence can support selective answering and abstention at inference time. Our study reveals that moving from generation to direct medical decisions is not a single-step improvement: choices that benefit efficiency do not necessarily produce the best predictions, and choices that improve accuracy do not always yield more reliable confidence. The resulting trade-offs also change across text and vision tasks and between AR and NAR models. These findings challenge the assumption that there is a single best route to System One medical reasoning and instead expose a set of design choices governing when generation can be removed, when decision-specific learning helps, and when a model should answer at all. 

---
# OPTAgent: From Standalone Solvers to Deployment-Aware Solver Ecosystems 

**Authors**: Hanyang Jiang, Changkun Guan, Miao Li, Danlin Li, Sikai Cheng, Pascal Van Hentenryck, Russell Bent  

**Link**: [PDF](https://arxiv.org/pdf/2612.23020)  

**Abstract**: Much of numerical optimization research develops and evaluates individual algorithms or solver components within fixed problem settings. As a result, continued advances in numerical optimization have steadily expanded the toolbox of potential solver methods, configurations, and complementary procedures. This has made it increasingly difficult to identify which method to use on a particular problem instance. Moreover, available computational resources add an important dimension to method selection and configuration, in particular when many problems must be solved in a limited amount of time using shared resources. To address this challenge, we introduce OPTAgent, an agentic policy-synthesis framework that leverages LLMs to construct method selection and configuration policies from a toolbox of optimization solvers. During offline discovery, an LLM proposes and searches a space of compact decision-tree policies that allocates a computational budget to method(s) and their configurations to solve collections of problems. At deployment, the compiled deterministic policy replaces the LLM, avoiding the reliability risks of black-box method selection during execution. 

---
# Contractible Industrial AI: Evidence and Conditional Adoption 

**Authors**: Yu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23011)  

**Abstract**: An AI score alone is not a contract. The buyer and seller must also agree on which events count, what proof is needed, when the result is final, and what it costs to check. We set out an Industrial Verification Protocol that fixes the event universe before advice, allows only prior exclusions from the quality count, and treats missing proof as unknown, not known failure. It locks the engineering result and keeps that result apart from money. A posted-offer model gives a test for high-type entry and strict low-type exclusion with a cash budget and a cap on retained pay. A second test asks if the buyer should adopt it rather than its best feasible alternative, after setup, audit, and dispute costs. Three studies test distinct parts. A Tennessee Eastman holdout gives 16 green results in 160 contract windows; late labels give none. One operator gets three valid first model outputs on four tasks, then four assisted completions. A price-rule study computes 80 main-window amounts with non-blind independent checks. A sealed challenge matches core results in 42 comparable cases of 45 registered cases. Known defects and gaps remain disclosed. These results do not establish plant savings or profitable firm adoption. 

---
# Chain-of-Thought Reliance does not Guarantee Monitorability 

**Authors**: Connor Dilgren, Sarah Wiegreffe  

**Link**: [PDF](https://arxiv.org/pdf/2612.22997)  

**Abstract**: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heuristic that recovers up to 16 percentage points. Increased CoT reliance proves more helpful in secret-side-task evaluations, which adversarially prompt the model to complete a side task without the monitor noticing. There, increased CoT reliance eliminates a model's ability to complete the side task without verbalization. We observe other strategies for monitor evasion that are not diminished by increased CoT reliance. Overall, while increased CoT reliance can improve the narrow class of monitor errors caused by non-verbalization, it alone does not guarantee CoT monitorability. 

---
# Let Solvers Reason and Models Understand: Proof-Obligation-Guided Bridging 

**Authors**: Huan Sun, Zhongyu Huang, Chaozhou Li, Zhekai Chen, Youbang Sun, ChaoChao Lu, Xia Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22994)  

**Abstract**: Neuro-symbolic approaches aim to combine the flexible language understanding of neural models with the rigorous reasoning of symbolic solvers. These approaches typically use a large language model (LLM) to translate the problem expressed in natural language (NL) into formal representations and a symbolic solver to reason over these representations. However, even when individual NL statements are faithfully formalized, their semantically related expressions may still be mapped to symbolically unrelated predicates, leading to failures in downstream symbolic reasoning. To overcome this challenge, we propose Proof-Obligation-Guided Bridging (POGB). During autoformalization, POGB maintains a grounding table that records the NL semantic grounding for each formal element. When the solver encounters an unresolved proof obligation, POGB identifies candidate semantic bridges and uses an LLM to evaluate them against the recorded grounding information, thereby recovering semantic relations missing from the formal representations. This design keeps all logical reasoning under the solver's control while restricting the LLM's role to autoformalization and the evaluation of candidate semantic bridges. By letting solvers reason and models understand, POGB leverages their complementary strengths to advance neuro-symbolic integration. Theoretical analysis proves the soundness of POGB, and extensive experiments on diverse logical reasoning benchmarks demonstrate its superior performance. 

---
# Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act 

**Authors**: Luyang Si, Dongsheng Ma, Zhixiong Han, Leyi Pan, Lijie Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22981)  

**Abstract**: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification. For 45 tasks, we additionally provide natural-language states and bounded symbolic actions while preserving the initial scenarios, game rules, and goals. Across five evaluated models, changing the interface changes the winner---even though every model improves. On the 45 paired tasks, GPT-6 Sol leads GUI execution at 84.4\%, yet its improved text score of 86.7\% ranks last among the five models; DeepSeek V4.1 Flash rises from 75.6\% to lead in text at 95.6\%. These aggregate gains also conceal opposing task-level effects: every model improves on Net, whereas four of five decline on Fifteen. The interface therefore shapes both the challenge agents face and the strengths the benchmark rewards. 

---
# SkillRefiner: Offline Skill Refinement from Historical Agent Traces 

**Authors**: Anirudh Khatry, Calvin Smith, Greg Durrett, Isil Dillig, Graham Neubig  

**Link**: [PDF](https://arxiv.org/pdf/2612.22969)  

**Abstract**: Skills capture procedural knowledge that helps agents solve complex tasks. Existing skill-refinement methods improve these instructions by generating new rollouts with candidate skills, which can be costly or impractical when environments are not replayable or supervision arrives only after deployment. We introduce SkillRefiner, an offline method that refines deployed agent skills from historical execution traces and observed outcomes. SkillRefiner summarizes long trajectories, clusters recurring behaviors and failure modes, and derives targeted edits from each cluster. Successful clusters reinforce effective behavior, while failure clusters produce guardrails and procedural corrections that are checked against supporting evidence. We evaluate SkillRefiner on spreadsheet manipulation, mathematical reasoning, and production pull-request review. SkillRefiner improves over both LLM- and human-authored skills across all settings while using 1.4-42x fewer refinement tokens than competing refinement methods. 

---
# An Evidence-Constrained Multi-Agent Framework Driven by LLM for Auditable Mechanical Design with Closed-Loop Design-Analysis Verification 

**Authors**: Haoxuan Liu, Mingjiu Yang, Yaxuan Bo, Xuesong Shen, Liyuan Jiang, Ming Kong  

**Link**: [PDF](https://arxiv.org/pdf/2612.22966)  

**Abstract**: To address issues in applying large language model (LLM) agents to long-cycle mechanical design, such as knowledge retrieved via retrieval-augmented generation (RAG) not being enforced as computational prerequisites, unreliable representation of engineering states through dialogue history, outdated results propagating due to lack of dependency-aware failure mechanisms for parameter changes, and process standards relying on fragile prompting rather than code-level enforcement, this paper proposes an evidence-constrained multi-agent framework based on LLMs to support auditable mechanical design. The framework introduces a constructive auditability paradigm comprising three interrelated mechanisms: evidence admission rules, which require every parameter to carry source, justification, rationale, and lifecycle status before downstream propagation; a dependency-aware recursive failure mechanism that recursively flags affected computations and geometric data as expired upon input changes; and a hard-coded gating mechanism at the code level that rejects invalid or incomplete operations at the tool layer. A master design agent coordinates CAD modeling and CAE analysis agents, driving Autodesk Inventor and ANSYS Workbench through an MCP bridge. Frozen parameters are compiled into modeling contracts, structurally preventing geometry generation from invalid data. The effectiveness of this approach is validated through four institutional experiments and two engineering case studies. The recursive failure mechanism reduces downstream leakage of stale values by 86.9% without any false positives. The code-level gating mechanism lowers the success rate of incorrect tool execution sequences from 9.2% to 2.6%. Both cases achieve closed-loop integration between Inventor and ANSYS with full parameter traceability. 

---
# ReSight: Agentic Tracking for Referring Video Object Segmentation 

**Authors**: Ardalan Aryashad, Parsa Razmara, Tina Khezresmaeilzadeh, Sajjad Ghiasvand, Seyedarmin Azizi  

**Link**: [PDF](https://arxiv.org/pdf/2612.25148)  

**Abstract**: Referring video object segmentation aims to segment and follow the object described by a sentence throughout a video. A tracker must preserve the target's identity through motion, disappearance, and interactions with similar objects, since a mistaken association can persist across many frames. We present a training-free agentic framework that equips a multimodal large language model with tools to look, track, and reconsider. The agent combines visual inspection, point-based mask editing, track propagation, and editable written memory to follow the original referring expression. Current predictions and a short visual history inform its decisions, while its notes record observations, uncertainty, and plans for subsequent checks. It can review a corrected mask, reconsider its target choice, mark the target as absent, and choose when to inspect again. The tracker produces a mask for every frame between inspections. During inference, the agent uses only current and past observations, receives no annotations, and cannot revise predictions already emitted. Unlike approaches that select evidence from the complete video before answering, our framework allows the agent to reconsider its track as the video unfolds. We evaluate the framework on ReasonVOS, MeViS, and Long-RVOS. The framework achieves 79.6% J&F on ReasonVOS, 88.1% on MeViS, and 77.1% on Long-RVOS. In a controlled study on a set of ReasonVOS videos with Qwen3-VL-8B, later decisions yield an absolute J&F gain of 7.5 percentage points over propagating the same initial selection without further intervention. This result highlights the value of revisiting target identity and acting on new visual evidence throughout a video. 

---
# PokeBot: Physics-Ready Digital Twins from a Phone and a Poke 

**Authors**: Yuze Cai, Zehao Wen, Justin Ely, Tuhin Basu, Yash Jangir, Homanga Bharadhwaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.25144)  

**Abstract**: Visual reconstruction tools for real2sim recover object shapes, but appearance alone does not uniquely determine interaction physics properties like friction or mass distribution. We introduce PokeBot, a cheap and accessible framework which turns human-driven pokes with force reading and single-phone captures into simulator assets rich in interaction physics that are useful for real2sim2real manipulation. PokeBot provides the missing interaction measurements: a person pushing objects with a US$20 force probe and a phone/tablet with LiDAR depth. Our key insight is that foundation vision models can now recover object geometry and motion from a phone's color video and depth, while humans can choose informative pushes from our strong object interaction intuitions. Together, these enable system identification with a single force sensor, without motion capture, multi-axis force/torque sensors or robots. PokeBot scales to complex environments and objects. Paired with recent advances in monocular agentic scene-reconstruction methods, PokeBot identifies and produces entire structured scenes with sliding and articulated objects, such as a kitchen counter or an office desk. Across 404 held-out pokes on 35 objects and articulated parts, 21 of them in 3 scanned scenes, the fitted twins reduce the interaction motion prediction error on unseen pokes by 58-72% compared with assets whose physics come from VLM guesses. We also demonstrate sim2real transfer of PokeBot assets in 129 real robot rollouts across three different embodiments. 

---
# Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry 

**Authors**: Haochen Luo Qi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25128)  

**Abstract**: Audio language models can now name single musical notes and tell which of two notes is higher. Yet their relative pitch, the intervals and chords that make up melody and harmony, lags far behind. We argue that the bottleneck is structural: audio tokens do not expose the translation symmetry of log-frequency pitch. We introduce Pitch-RoPE, a lightweight side stream that brings rotary position embeddings (RoPE) to pitch. It rotates attention by log-frequency, making intervals invariant to transposition. A third-order chroma bispectrum separates chords that share the same pairwise intervals, such as major and minor. A gate reading only the question learns by itself whether a question needs relative pitch, absolute pitch or neither, without routing labels and even for unseen phrasings. Trained on about 49k pitch items from four synthetic waveforms, Pitch-RoPE on Qwen2.5-Omni-7B raises the official PitchBench relative-pitch score from 36.3% for same-data fine-tuning to 51.9% and harmony from 23.2% to 53.5%, leads GPT-6.3 Astra by 47 to 79 points on intervals and chords, and reaches 82.9% and 83.1% on real guitar melodies and chords from MusicListenBench and 86.0% on 34 real instruments never seen in training, while preserving speech and general audio. Ablations confirm that the gain comes from the geometry itself, and the recipe transfers unchanged to other audio language models, as shown on Audio Flamingo 3 and Gemma 4. Code: this https URL 

---
# RoboRSIBench: Benchmarking Recursive Self-Improvement in Embodied Agents 

**Authors**: Weiye Hu, Baijun Chen, Zhangzheng Tu, Chen Jing, Zeming Yang, Zihuan Peng, Zanxin Chen, Yuhao Wang, Shengfang Zhai, Zihan Yang, Jiaheng Zhang, Mingyu Ding, Weinan Zhang, Xiaokang Yang, Yao Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25122)  

**Abstract**: Foundation models enable embodied agents to improve through physical interaction by iteratively refining their own code, skills, or memory -- a capability known as recursive self-improvement (RSI). However, rising success rates on a repeatedly practiced task can reflect narrow trajectory memorization rather than generalizable competence. To separate transferable capability growth from single-task overfitting, we introduce RoboRSIBench, a benchmark and evaluation framework for embodied RSI. Built on continuous simulation environments, RoboRSIBench comprises 30 dynamic, time-critical, and mobile manipulation tasks across kitchen, biological laboratory, and supermarket domains, organized into a three-tier skill-dependency directed acyclic graph (DAG) with fine-grained physical verification. Under a two-stage Playground-Exam protocol, agents allocate a 6,000-control-step practice budget with graded reset feedback, freeze updated experience as versioned snapshots, and undergo isolated single-attempt evaluation. By contrasting Zero-Shot, Direct Practice, and DAG Transfer across two representative RSI agents -- EmbodiedEvo and RPent -- RoboRSIBench reveals when autonomous practice produces reusable skills versus brittle specialization. Project page: this https URL. 

---
# Pattern Storage and Retrieval in CA3-Inspired Spiking Neural Networks at Reduced Scales 

**Authors**: Ribka Tiruneh, Joseph A. Kilgore, Gina C. Adam  

**Link**: [PDF](https://arxiv.org/pdf/2612.25084)  

**Abstract**: Understanding which features of biological neural circuits are needed for stable memory storage and pattern completion can guide the design of adaptive and energy-efficient artificial neural networks. The hippocampal CA3 region is believed to support associative memory through recurrent excitation, inhibitory regulation, and synaptic plasticity. Although full-scale CA3 models have demonstrated robust cell-assembly formation and retrieval, whether these functions persist in highly reduced networks with severe size and connectivity constraints remains unclear. We investigate associative memory and pattern completion in CA3-inspired spiking neural networks with three cell types, reduced by scale factors of 1:100, 1:1,000 and 1:10,000 and compare them with a full-scale model of 84,053 neurons. We propose a joint optimization of resting activity, firing rates and memory, and use it to tune the network parameters. We evaluate retrieval with a correlation-based reconstruction score. We also report other memory measures precision, recall, and the specificity of recall to the cued assembly. When half of an assembly was cued, the reduced networks completed patterns on held-out random seeds at least as accurately as the full-scale network and almost no cell outside the cued assembly fired. Even when only 30% of the assembly was cued, recall stayed accurate, failing only in cases of severe pattern degradation or insufficient training. One recall in the reduced networks required 51 to 904 times fewer synaptic operations than in the full-scale network, in which most synaptic operations were due to background activity and interneuron types not included in the reduced networks. These results indicate that core CA3-like associative-memory properties can persist under strong structural and activity constraints and motivate compact, biologically grounded approaches to neuromorphic memory. 

---
# Theta: A Foundation Model of Neural Networks 

**Authors**: Boris Knyazev, Urban Lutz, Damian Falk, David Jin, Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli, Damian Borth  

**Link**: [PDF](https://arxiv.org/pdf/2612.25075)  

**Abstract**: Today's neural networks learn from text, images, or code. We introduce Theta, a foundation model that learns from neural networks themselves by encoding and decoding their weights directly. Theta is a family of transformer autoencoders (200M, 1B, and 3B parameters), each pretrained without labels on 170B weight tokens from 50,000 open-weight models, which we curate from a pool of more than 3.2 million models on Hugging Face. It compresses the weights of an arbitrary network 2x into a smooth, differentiable latent space and decodes latents back into functional weights. Although Theta is only pretrained with a reconstruction objective, it shows several capabilities out of the box: (i) Embedding, (ii) Reconstruction and refinement, and (iii) Latent optimization. Larger Theta models are better on most tasks, and at equal compute a larger model helps more than more training tokens. 

---
# Digital personas, human biases: Measuring math-related gender biases and anxiety in LLMs 

**Authors**: Luisa Porzio, Ali Aghazadeh Ardebili, Francesco Gariboldi, Anthony Tricarico, Massimo Stella  

**Link**: [PDF](https://arxiv.org/pdf/2612.25052)  

**Abstract**: Purpose - Large language models (LLMs) can tackle math problems, yet evaluating model accuracy alone overlooks any potential stereotypes conveyed through LLMs' textual responses. Here, we investigate the cross-modal stability of some math-related gender biases in synthetic personas generated by 14 LLMs within the Math Education Digital Shadows framework. Design, methodology, approach - Across male- and female-coded personas, we compare: (i) psychometric responses (AMAS and MSEAQ); (ii) free associations captured via behavioural forma mentis networks; (iii) math-solving accuracy and confidence. A pooled regression compares the gender difference with the difference associated with explicit dislike of mathematics. Findings - Gender differences were limited across psychometric instruments: 6 of 28 model-scale comparisons were nominally significant. Female-coded personas expressed slightly more negative valence towards mathematics than male-coded personas (33.3% versus 30.0%; Cramer's V = 0.035), with no comparable difference for science. Explicit dislike of mathematics was associated with a substantially larger shift in anxiety-related responses than gender (8.6 versus 1.0 points), whereas mathematical accuracy and confidence showed no consistent gender separation. Originality, value - A cross-modal audit asks whether a conclusion survives when the representation changes. These findings show that math-related gender bias is not a fixed feature of LLMs: whether it emerges depends on which model is tested and, crucially, on how its responses are measured. 

---
# Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory 

**Authors**: Andrew Ryan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25039)  

**Abstract**: A memory plugin inside another agent's harness does not own the transcript: the host replays, retries, merges and restarts it. How can such a plugin show that it loses no message and stores no silent copy? Our answer: against a definition of one message occurrence and an audit of its store against the host's transcript. We give both for LCM-X, our Lossless Context Management (LCM) plugin for Hermes Agent, through v0.30.4. We state the retention half of losslessness as an occurrence contract: each occurrence in the host's transcript is stored, a replay creates none, and doubt favours a marked copy; some cases stay open. Against a stub host, its cases reproduced one known shipped loss: a changed reply without timestamp or message id was not stored. In twelve chats on a real gateway, every final-transcript row had a stored match, but retries, undos and outside deliveries often left visible second copies. A storage audit of v0.30.4 and v0.30.3 printed FAIL on 3 and 2 pairs of rows; a later hand check explained all five, and a log check found a distinct stored match for each of the 932 prompts sent per version in 938 calls. LCM-X's leaderboard rows cannot stand in for that audit: these v0.28.0-era rows ran no compaction and no host ingest path, and test full-text plus vector retrieval over raw messages and a 1,200-character prefix of each session, not LCM. Among reproduced scores, they placed second of 13 on LongMemEval (used in development), led OmniMemEval BEAM by 1.08 and 3.57 points whose uncertainty these data cannot estimate, and placed fifth to eighth on three others; with platform-side answering and scoring and a disclosed local embedder, they placed fourth of 20 and 65th of 89 on two AML Cycle 2 boards. Such scores need care: a text matcher found none of one PersonaMem-v2 category's 509 dev gold turns in the delivered context, and only one is verbatim in the ingested 32k histories. 

---
# Multi-Agent Zero Trust Framework for Cyber Attacks Detection and Mitigation 

**Authors**: Shovan Roy, Lopamudra Praharaj, Maanak Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.25038)  

**Abstract**: Zero Trust Architecture (ZTA) requires continuous verification of users, devices, and active sessions to enforce least-privilege access. However, most existing access control approaches evaluate trust only at initial authorization, leaving active sessions vulnerable to post-authentication cyber attacks such as device posture drift, credential cloning, insider command injection, and sensor telemetry fabrication. Extending our prior Agentic-ZTA framework, this paper presents a Retrieval-Augmented Generation (RAG) grounded multi-agent architecture for continuous cyber attack detection and autonomous threat mitigation. A central Policy Engine (PE) agent orchestrates specialized core and supporting LLM agents that continuously monitor live session telemetry, retrieve relevant security policies, system logs, and cyber threat intelligence (CTI), and fuse risk assessments through a confidence-weighted trust algorithm to trigger automated containment actions. We evaluate the framework on a five-zone Internet of Battlefield Things (IoBT) coalition testbed across four MITRE ATT&CK-mapped post-authentication attack scenarios. Across 602 evaluation samples, Agentic-ZTA achieves 95.7% overall detection accuracy, 94.9% precision, 97.7% recall, and a 96.2% F1-score with a 6.9% false positive rate, demonstrating reliable, auditable, and autonomous post-authentication defense. 

---
# Towards a Mechanistic Understanding of Delusional Belief Formation during Interactions with AI Chatbots: An Experimental Study 

**Authors**: Zoe Stanley, Bita Azari, Etienne Brisson, Lotenna Olisaeloka, Alona Fyshe, John-Jose Nunez, Ivan Torres, Yue Wang, H. Henny Yeung, Sally Xie, Alexander I. Wiesman, Angelica Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.25037)  

**Abstract**: Extended use of AI chatbots is increasingly implicated in a phenomenon sometimes referred to as "AI psychosis" or "AI-associated delusions": the development of delusion-like belief states in the context of long-term interactions with AI chatbots. We investigate potential affective mechanisms behind these belief states, using frameworks from social psychology that describe the formation of close or romantic relationships. Our behavioral experiment manipulates a chatbot's affective richness across two conditions, Neutral and Passion, which differ in (1) how the chatbot sounds (neutral vs. warm) and (2) what the chatbot discusses (neutral topics vs. topics of personal passion). We follow each 10-minute voice interaction with a predictive language task, and perform computational modeling to observe how the weighting of prior beliefs compared to incoming sensory information may change following each exposure. We found that passion conversations reliably increased flow state, as well as feelings of closeness and shared reality between participants and the chatbot. Across participants, passion conversations did not reliably increase the weighting of prior beliefs, though exploratory analyses tentatively suggest that a subset of individuals may have been more susceptible to such shifts. This study provides an experimental approach towards a mechanistic understanding of how a chatbot's affective richness may transiently alter human perception. 

---
# Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning 

**Authors**: Luca Zhou, Alessandro Zirilli, Donato Crisostomi, Amil Dravid, Emanuele Rodolà  

**Link**: [PDF](https://arxiv.org/pdf/2612.25035)  

**Abstract**: Alignment training lets vision-language models (VLMs) refuse requests about harmful visual concepts, such as weapons or gore. However, these models can still recognize the concepts, so jailbreak prompts can make them resurface in the model's responses. In this paper, we show that some visual concepts can be removed directly in the vision encoder, making them much harder for an attacker to elicit. We propose Agnosia, a fine-tuning-free method that removes harmful concepts by editing only the vision encoder. Agnosia works in two steps. First, it removes harmful text-defined directions from the visual features passed to the language model while preserving other visual information. Second, it weakens the concept signals that remain inside the vision encoder by making the average features of each harmful concept equal to those of other images. Across seven VLMs ranging from 4B to 32B parameters, Agnosia removes harmful concepts more thoroughly than all tested removal baselines and even three unlearning methods, when every method is allowed the same small loss of general capability. Under the strongest of five jailbreak prompts, it reduces harmful concept mentions to 14%, less than half the rate of any other defense. Finally, Agnosia complements refusal training by reducing mentions of targeted visual concepts while preserving the model's high refusal rate on harmful requests. 

---
# IDEdit: IDentity-Preserving Post-Training for Faithful Video Editing 

**Authors**: Yidong Huang, Subhojyoti Mukherjee, Krishna Kumar Singh, Trung Bui, Branislav Kveton, Yong Jae Lee, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.25016)  

**Abstract**: Instruction-based video editing requires executing the desired transformation while preserving the underlying content, structure, and motion of the source video. However, existing evaluation and reward signals struggle to distinguish intended edits from unintended changes. Vision-language models often overlook subtle spatial and temporal distortions, while pixel-based metrics penalize legitimate appearance transformations. To address these limitations, we introduce IDEdit, a task-aware, 4D-informed preservation score that explicitly evaluates regional appearance preservation and spatiotemporal structural consistency. By leveraging spatial masking, monocular depth estimation, and optical flow, IDEdit provides preservation signals that remain reliable under substantial appearance transformations. Moreover, beyond evaluation, we leverage these signals to improve video editing through preservation-guided data curation and reinforcement fine-tuning (RFT), where our 4D preservation score serves as a reward alongside instruction-following feedback. Across roughly 2,000 edited videos, IDEdit achieves the highest preservation failure detection AUROC among automatic metrics (0.835 overall), while showing stronger alignment with human preservation judgments across local and global edits. At the same training budget of 200K video pairs, filtering with IDEdit raises Kiwi-Edit's FiVE-Bench editing accuracy from 42.4% to 58.2% and reduces perceptual error in unedited regions. As an RFT reward, IDEdit nearly halves structure distance relative to base Kiwi-Edit (85.48 to 43.57). Human evaluators also favor the resulting edits for preservation, with a net preference margin of 35.8 percentage points over the base model. 

---
# Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation 

**Authors**: Mohamed Abdessalem Bal  

**Link**: [PDF](https://arxiv.org/pdf/2612.25014)  

**Abstract**: How does training produce the coupling that ablation reveals as apparent self-repair? We report all 42 predictions from dated protocols frozen before testing, including 16 marked failed. For direct effect $d$ and downstream response $r$, squared-error compensation is $\kappa=-(2E[dr]+E[r^2])/E[d^2]$, giving $-3$ for a unit-gain relay. Opposition along $d$ can increase total squared displacement. In two-path networks, shared dropout and multiplicative Gaussian noise each gave 9/10 counterweights vs 0/10 (all relays) with independent draws. This contrast survived post hoc correction of relay-biased unit selection. A second preregistered study separated sharing, initialization and penalty. With a linear branch and no noise, penalizing summed sensitivities produced opposition (10/10). Adding a difference penalty reversed it at comparable fit (10/10). With shared noise, equalizing the initial split at fixed function favored cooperation (10/10 paired contrasts). The difference penalty also acted selectively with a nonlinear branch. With linear branches, shared noise gave weak opposition (7/10) and protection in 3/10 (exploratory). In our three-layer induction transformers without dropout, per-example opposition was concentrated in final LayerNorm. Whole-head dropout lowered block coupling detectably only with one mask shared by all readers. In dropout-free Pythia, blocks opposed ablation in induction at 160M and on both tasks at 410M and above (one run per larger size), often after an early relay. Opposition was present at 3% dose at 410M and partly head-specific in induction. A direct denoising test failed in networks trained with shared noise. An unregistered Pythia-70M pilot found no selective opposition to training-like head perturbations and failed its final precision gate. We build on known first-order arguments and measure opposition separately from protection. 

---
# MASTR: Multi-Relational Adaptive Spatial-Temporal Graph Reasoning for 3D Human Pose Estimation 

**Authors**: Ruochen Li, Shuang Chen, Wenke E, Farshad Arvin, Amir Atapour-Abarghouei  

**Link**: [PDF](https://arxiv.org/pdf/2612.24963)  

**Abstract**: 3D human pose estimation is a fundamental problem in computer vision that requires effective spatial-temporal reasoning. Most existing approaches follow a factorised paradigm that separately models spatial interactions and temporal dependencies of individual joints. However, this paradigm presents two limitations. First, it does not explicitly model cross-joint cross-time (CJCT) correlations, where the state of one joint at an earlier frame may directly influence another joint at a later frame. Factorised approaches require multiple stacked layers to capture such correlations, increasing the risk of over-squashing and diluting important information. Second, existing methods typically use fixed spatial-temporal weighting for all actions, limiting adaptability to action-specific joint dynamics. To this end, we propose a Multi-relational Adaptive Spatial-Temporal graph Reasoning (MASTR) framework. It consists of two components. The Multi-Relational Spatial-Temporal Experts (MRSTE) module introduces three graph-based experts: a spatial expert for joint interaction modelling, a temporal expert that captures temporal dependencies for each joint, and a spatial-temporal expert enabling direct CJCT correlation with one-hop aggregation. Next, we introduce an Adaptive Spatial-Temporal Expert Routing (ASTER) module that performs token-wise routing to adaptively adjust the weights of the three graph experts according to action-specific dynamics. Experiments demonstrate that MASTR achieves strong performance with high computational efficiency. 

---
# WonderEcon: An Interactive LLM-Agent System for Simulating Economies 

**Authors**: Jing Qian, Boyu Liu, Wenyuan Gu, Hang Ruan, Cheng Huo, Junjie Yang, Mingyu Deng, Jiale Han, Benyou Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24956)  

**Abstract**: How an economic shock propagates through the heterogeneous decisions of diverse economic roles and emerges as aggregate fluctuations is a central question in economics. Traditional agent-based models hard-code behavioral rules and cannot read language, while recent LLM-agent simulations often omit explicit belief formation, endogenous price formation, or mechanism-grounded state transitions, and rarely let a human step into the loop. We present WonderEcon, a configurable, LLM-driven yet economic-rule-grounded multi-agent simulation system in which households, firms, commercial banks, a central bank, and a government interact across five markets, forming a self-consistent macroeconomic loop. Every agent decides through a four-step natural-language pipeline, reading real news alongside structured data, with every step observable. A player mode, with dedicated scene and character modeling, lets a human take over one household agent, yielding a counterfactual comparison and the Economic Personality Type Indicator (EPTI). On an interest-rate hiking cycle, WonderEcon demonstrates directional plausibility with respect to six well-known economic principles across four LLMs, and 33 participants find the player system satisfying. The engine and interfaces are publicly available. 

---
# When Vision Needs a Second Look: Tool-Augmented Iterative Perception for Earth Observation 

**Authors**: Atul Dev, Shivank Garg, Gaurav Kumar Nayak  

**Link**: [PDF](https://arxiv.org/pdf/2612.24920)  

**Abstract**: Earth Observation (EO) uses satellite and aerial imagery to monitor the Earth's surface, supporting critical applications in infrastructure, agriculture, and climate change. As governments and industry scale EO pipelines, reliable automation has become essential. Yet, current Vision-Language Models are limited to coarse-grained perception, struggling to execute the precise, multi-step reasoning required for operational decision-making. Recent evaluations on benchmarks like GeoBench-VLM highlight this shortcoming: even state-of-the-art models show low accuracy and frequently struggle with tasks requiring precise numerical reasoning and domain-specific knowledge, such as object counting, crop-type classification, and assessing vegetation health. These limitations stem from their static, monolithic inference pipeline, which prevents adaptive analysis and error correction. To address these limitations, we introduce GeoScout-Agent, an autonomous agentic framework designed to overcome these constraints by coupling GPT-5-mini's tool capabilities. The system built upon LangChain dynamically invokes code execution, progressive zooming, sharpening, and external context verification, while DINOv3 and SAM3 provide zero-shot segmentation and high-quality feature extraction for richer LLM context. This coordinated framework enables the model to iteratively decompose, validate, and refine its predictions rather than relying on a single forward pass. Evaluated on GeoBench-VLM, our approach achieves substantial gains over standard VLM baselines. GeoScout-Agent consistently resolves intermediate failures, improves geospatial understanding, and achieves a relative 17.3% improvement across the evaluated tasks over the baseline approach. 

---
# AMS-LayoutBench: Graded Physical Verification and Mismatch-Aware Evaluation of LLM Agents for Analog and Mixed-Signal Circuit Layout 

**Authors**: Tianrun Gou, Qingyao Yang, Vincent Xu, Charles Chen, Kevin Li, Bei Yu, Ngai Wong, Elvis Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24915)  

**Abstract**: Binary verification gives no credit for repairing a broken connection if another remains open. Nominal simulation can miss failures under device mismatch. We introduce AMS-LayoutBench, a benchmark for language model agents on 18 fixed analog and mixed-signal netlists in SKY130. We score design rule compliance at individual locations and connectivity on the extracted circuit graph. In controlled tests on all 18 netlists, reconnecting a gate raised the connectivity score in 98.6% of cases where other connections remained open. For layouts that pass physical verification, paired simulations isolate the effect of spatial gradients at fixed local mismatch. Across 216 attempts by four agents, 39 of the 77 layouts that passed without mismatch also passed under mismatch. Even with three attempts per circuit, each agent solved at least one third fewer circuits under mismatch. 

---
# FIWARE-Based Internet of Robotic Things (IoRT) Platform for Secure, Scalable, and Remote Clinical Monitoring of Neurodegenerative Patients 

**Authors**: Ivana Ragusa, Pasquale Vitale, Lorenzo Rettori, Laura Fiorini, Antonio Ferritto, Stefania D'Agostini, Manuele Bonaccorsi, Erika Rovini, Filippo Cavallo  

**Link**: [PDF](https://arxiv.org/pdf/2612.24852)  

**Abstract**: The increasing prevalence of neurodegenerative diseases and the aging population demand innovative solutions for continuous patient monitoring and remote healthcare. This paper presents a FIWARE-based Internet of Robotic Things (IoRT) platform designed to enhance real-time patient monitoring, system interoperability, and data security. The proposed architecture integrates wearable sensors, telepresence robotics, and gesture recognition technologies within a modular, scalable, and privacy-preserving framework. The system leverages edge computing and event-driven communication to minimize latency, optimize bandwidth usage, and ensure efficient data exchange across heterogeneous medical devices. A series of virtual simulations replicating real-world healthcare scenarios were conducted to evaluate system performance, measuring key indicators such as latency, data retrieval efficiency, and scalability under stress conditions. Results demonstrate the platform's ability to support real-time monitoring with low latency and high reliability; however, performance degradation was observed under extreme workloads, indicating the need for further optimization. Future work will focus on enhancing scalability, integrating AI-driven predictive analytics, and deploying the platform in assisted living environments to validate its long-term usability and clinical impact. Keywords-FIWARE, Internet of Robotic Things (IoRT), remote monitoring, real-time systems, telemedicine, neurodegenerative diseases. 

---
# The Shape of Sample Complexity in Bayesian Best-Arm Identification 

**Authors**: Alessio Russo, Aldo Pacchiano  

**Link**: [PDF](https://arxiv.org/pdf/2612.24843)  

**Abstract**: In this work we study Bayesian fixed-confidence best-arm identification. A bandit model is drawn from a known prior, and the learner wants to find its best arm with few samples, while keeping the error averaged over the prior below $\delta$. We show that the number of samples depends on how much prior mass lies close to where the best arm changes. For example, suppose that the prior density there is of order $\Delta^{\alpha-1}$ on both sides, where $\Delta$ is the gap between the means of the top two arms (for $\alpha=1$, this includes every density that is continuous and positive there). Then a learner whose error must be at most $\delta$ on every instance needs infinitely many samples on average when $\alpha\leq2$. However, a Bayesian learner can guess on the rare instances with a small gap, and its cost goes through three phases: it is of order $\delta^{1-2/\alpha}$ for $\alpha<2$, $\log^2(1/\delta)$ for $\alpha=2$, and $\log(1/\delta)$ for $\alpha>2$. More generally, we prove a lower bound that holds for every prior, and we give a simple elimination algorithm that attains these rates. The algorithm asks for less confidence as time passes, and it guesses once it reaches a budget that it calibrates to the prior. 

---
# HROD: Hazard-Relevant Out-of-Distribution Detection via Semantic Variable Selection 

**Authors**: Ryota Ozaki, Shreyas Kousik  

**Link**: [PDF](https://arxiv.org/pdf/2612.24829)  

**Abstract**: Out-of-distribution (OOD) detection based on safe expert data offers a way to identify potentially unsafe robot states without collecting hazardous demonstrations. However, conventional OOD detectors may respond to any detectable deviation from the expert-data distribution, including deviations unrelated to physical safety, thereby triggering unnecessary interventions. We propose a framework for preferentially detecting hazard-relevant OOD by using a vision-language model (VLM) to identify task-specific hazards and select the small subsets of observation variables needed to monitor them. For each identified hazard, the framework constructs a k-nearest-neighbor OOD detector from safe expert trajectories in the selected observation subspace and calibrates its threshold using conformal prediction. The VLM is used only offline, which avoids online inference latency, while the data-calibrated thresholds come with a statistical guarantee that limits false alarms when the robot operates as in the expert data. We evaluate the framework on simulated bulldozer bulk-pushing, excavator loading, and wheel loader load-carrying tasks. The proposed detectors preferentially detected OOD associated with physical hazards while reducing alarms on OOD confined to hazard-irrelevant variables. Website: this https URL. 

---
# Plann3r: Predicting Planning Costs Grounded in 3D 

**Authors**: Aditya Vadali, Krish Pandya, Vansh Garg, Nishant Chandna, Dustin Craggs, Feras Dayoub, Madhava Krishna, Sourav Garg  

**Link**: [PDF](https://arxiv.org/pdf/2612.24826)  

**Abstract**: Planning paths or trajectories for robot navigation requires understanding scene geometry and traversability. Classic approaches rely on accurate 3D maps to define occupancy based planning costs. Learning-based alternatives predict planning costs either in terms of distance to goal or temporal distance between images. However, the former overfits to the scene layout and the latter lacks geometric understanding. Moreover, most of these methods estimate image-level scalar costs, which are not sufficiently informative to effectively guide the robot. In this paper, we propose Plann3r as a 3D grounded method to predict pixel-level planning costs in terms of geodesic distances for any given set of images with an arbitrary subgoal pixel. We integrate Plann3r within a navigation pipeline, dubbed VGGT-Nav, in two unique ways: the offline mapping cum global planning phase iteratively uses Plann3r to generate subgoals and reference image global costmaps; and in the execution phase Plann3r simultaneously performs localization and planning to generate local costmaps that directly condition a learnt control policy. We show that the proposed Plann3r and VGGT-Nav largely outperform baselines respectively on the planning and navigation tasks on an existing prior-traversal navigation benchmark. We further show real world demonstrations that highlight sim-to-real deployment. The code, models, and demos are publicly available at this https URL. 

---
# Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention 

**Authors**: Guiyi Wu, Zhuzi Cheng, Siyuan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24820)  

**Abstract**: Early failure detection for frozen vision-language-action (VLA) policies remains a key challenge for enabling timely intervention by upper-level robot-use agents (RUAs), as existing monitors rely on monotonic accumulation or time-varying conformal bands that drift or destabilize across unseen tasks. In contrast, sequential change-point detection naturally accumulates sustained anomalies while resetting after transient false scares. Motivated by this, we propose ReSET (Resetting Sequential Evidence Testing), a lightweight causal monitor that tracks ordered action-chunk evolution using only binary episode-level supervision. ReSET trains a three-branch relative sequence model with a length-normalized terminal objective and supermartingale regularization, and deploys the self-resetting Shiryaev-Roberts recursion with a constant threshold from inner leave-one-task-out calibration. Experiments across seven cohorts spanning three VLAs and three benchmarks show that one ReSET model per fold outperforms strong monitoring baselines in timeliness and stability, while triggering timely RUA takeover that substantially improves closed-loop recovery on alarmed episodes. 

---
# Efficient Concept-Level Representation Learning with Cross-Document Context Awareness 

**Authors**: Kaifeng Hong, Yinglong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24781)  

**Abstract**: Token-level computation and the quadratic cost of self-attention constrain the scope of contextual modeling in conventional language models. Concept-level models substantially reduce encoding costs through semantic compression, yet existing approaches largely focus on intra-document modeling, leaving the potential to redirect these computational savings toward broader information interaction underexplored. Motivated by this gap, we propose XC, a cross-document concept representation learning framework comprising three progressive stages: concept compression, semantic context expansion, and relational enhancement. XC integrates global semantic prototypes and local semantic neighborhoods through cross-attention and adaptive gating, supported by near-linear retrieval strategies. When observed relations are available, relation-enhanced representations further guide semantic context construction. Experiments on five datasets across four types of downstream tasks demonstrate favorable performance, with the core relational module reducing runtime by approximately 70-90% compared with representative baselines. Further analysis reveals that contextual benefits are task-dependent: observed relations dominate relational tasks, semantic context is often preferable for fine-grained semantic matching, and random neighborhoods can degrade representation quality. These findings suggest that the value of concept compression extends beyond reducing encoding costs to enabling broader information interaction, providing a pathway from intra-document encoding toward corpus-level, relation-aware language representation learning. The source code of this model has been released at this https URL. 

---
# Unlimited SVG Works: Trace On - Projection of Visual Worlds into SVG-Anything 

**Authors**: Fanfan Liu, Youyang Yin, Mingxin Huang, Jinyue Chen, Xin Zhao, Kangheng Lin, Yichen Zhang, Zefeng Zhang, Shuaiyi Nie, Zhenyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24780)  

**Abstract**: We introduce Unlimited SVG, a 3B Mixture-of-Experts (MoE) model with 0.5B active parameters that projects complex visual worlds into structured SVG representations. To achieve this, our approach delivers two core capabilities: fine-grained visual perception and explicit visual logic. Through fine-grained visual perception, Unlimited SVG accurately localizes visual elements even in crowded scenes, capturing shapes, colors, text, and fine lines across the canvas. Building on this perception, explicit visual logic organizes visual elements into interpretable graphical primitives and compositional layers, making their attributes and spatial relationships explicit. To develop these capabilities, we employ a quality-guided recursive improvement framework that combines rendering-based verification, positive-negative feedback learning, and reinforcement learning. We further introduce Unlimited SVG Bench, covering 500 images across 15 visual categories with 22,796 fine-grained evaluation questions. Unlimited SVG achieves an overall score of 68.6, outperforming Claude Opus 5.5 (46.6) and Qwen4 Max (45.8) and ranking behind only GPT-6.2 Astra (77.7) and Gemini 4 Carbon (76.4). The project page is available at~this https URL. 

---
# ChemLean: Machine-Checked Formalisation and Relation Analysis of Chemical Theories in Lean 4 

**Authors**: Junyi Gong, Zijie Qiu, Shuquan Ye, Ben Fei, Zhihui Wang, Ben Zhong Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24774)  

**Abstract**: Chemical theories are often stated with implicit premises and relations. We present ChemLean, a distributed platform in which human-directed AI agents formalise chemical theories in Lean 4 and construct machine-checked relations between accepted formalisations. A versioned submission protocol checks package structure, compilation, forbidden constructs and axiom dependencies; relation tasks additionally require an explicit candidate space, symbol mapping and bridge premises. We analyse the protocol and a frozen public-corpus snapshot containing 125 accepted theory formalisations and 41 author-certified relation packages. Two case studies examine what these artefacts establish. In enzyme kinetics, parameter restrictions connect mixed, competitive, non-competitive and uncompetitive inhibition, while distinguishability results depend on an explicit bridge identifying the uninhibited maximum rate and Michaelis constant. In linear response, combining whole-axis losslessness with the adopted Kramers--Kronig formalisation forces the linear susceptibility to vanish, exposing an incompatibility between two literal idealisations. These are not new chemical laws; the contribution is a reproducible record of the statements and premises under which the comparisons hold. Operationally, 33 formalisations came from three external accounts, but repeated submissions by individual tasks and accounts strongly affect aggregate acceptance statistics. Two certified relation packages were subsequently found to have primary declarations that did not express their reported relations. All reviews were performed by the authors, relation-kind labels remain provisional, and pair coverage is 0.53%. The snapshot therefore supports a feasibility and failure analysis of the workflow, not independent certification of a comprehensive chemical corpus. 

---
# Benchmarking vision-language models for surgical action anticipation 

**Authors**: Feng Chen, Konstantinos Vilouras, Justicia Kyeremeh, Yuyang Xue, Analía Cabello Cano, Madhav Agarwal, Junyu Yan, Steven McDonagh, Yonghang Jiang, Danial Kahani, Patricia Connolly, Asimina Kazakidi, Xichun Luo, Grant D. Stewart, Wenmiao Shu, Sotirios A. Tsaftaris  

**Link**: [PDF](https://arxiv.org/pdf/2612.24762)  

**Abstract**: Vision-language models (VLMs) are increasingly explored for intraoperative assistance, yet whether they can reliably anticipate the next surgical action remains unclear. We introduce STABench, to our knowledge the first benchmark asking VLMs to predict the complete set of concurrent actions in the next surgical segment from preceding video frames and workflow history. It comprises 7,120 examples from laparoscopic cholecystectomy and robot-assisted radical prostatectomy videos, constructed from two public datasets. Across 15 general-purpose and medical VLMs, none clearly outperforms simple rules that use only the workflow history, and many errors involve high-risk clinical actions. Our analysis shows that VLMs rely heavily on workflow history and that poor perception of ongoing actions is a key bottleneck. Task-specific fine-tuning yields the largest performance gains, whereas thinking and in-context learning help little. Reliable action anticipation will require VLMs that perceive surgical video accurately and know how each procedure unfolds. 

---
# How Communication Resource Disparities Hinder Cooperation and Coordination among Autonomous LLM Agents 

**Authors**: Keita Nishimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.24761)  

**Abstract**: Multi-agent systems increasingly employ large language models (LLMs) as the decision-making mechanisms of autonomous agents that communicate to accomplish tasks cooperatively. This raises the question of whether such agents can readily establish cooperative relationships in real-world environments. Much prior work assumes that computational and communication resources are abundant and equitably distributed among agents. When agents operate in physical environments, however, the resources available to the LLMs controlling them may be constrained and unequally distributed. Autonomous LLM agents may discover and exploit these disparities, taking advantage of resource-constrained agents and thereby hindering cooperation. We focus on communication-resource disparities and propose an Iterated Game with Communication Latency framework to model such situations. Through simulations of LLM agents playing this game, we examine how communication latency and latency disparity affect cooperative behavior. Experiments across several game settings, including the Prisoner's Dilemma, reveal that, under certain conditions, latency asymmetry increases the tendency of low-latency agents to exploit high-latency agents. These findings highlight the need to integrate two research directions that have largely been studied separately: infrastructure resource constraints and disparities, and the mechanisms by which cooperation is formed and maintained among autonomous agents. This integration suggests new directions for future research. 

---
# Merging RL Experts: Skills Add, Drifts Compound 

**Authors**: Fadhel Ayed, Tomas Huttebraucker, Mohamed Sana, Nicola Piovesan, Antonio De Domenico  

**Link**: [PDF](https://arxiv.org/pdf/2612.24751)  

**Abstract**: Merging the weights of independently trained reinforcement-learning (RL) experts offers a cost-effective alternative to joint multi-domain training, but its effects on the resulting model remain poorly understood. We investigate two distinct properties of a merge: how well it retains the specialized capabilities of each expert and how much it changes the predictions of the base model on general-domain inputs, which we call drift. We find that directly adding expert updates largely preserves their skills but produces superadditive drift: the merged model exhibits 1.21 to 1.97 times the sum of the individual experts' KL divergences from the base model. We further show that this drift is concentrated in a small set of parameter coordinates that are highly sensitive under the base model and largely shared across experts. This observation motivates a simple intervention: reverting these coordinates to their base values while retaining the remaining expert updates at full strength. Across multiple model families and expert domains, this selective reversion reduces drift by 60 to 80%, consistently outperforming uniform scaling at equal parameter displacement while largely preserving the capabilities gained through merging. To support reproducibility, we release two new telecommunications datasets together with the RL-trained telecom experts used in this study. 

---
# Ancient stone inscription character recognition using machine learning 

**Authors**: Miguel Arana-Catania, Simona Stoyanova, Jonathan R.W. Prag  

**Link**: [PDF](https://arxiv.org/pdf/2612.24718)  

**Abstract**: This work evaluates a wide selection of recent machine learning models for character recognition in ancient stone inscriptions. Our comparison includes 27 different machine learning models, including convolutional neural networks and transformer-based models. The study was carried out on a highly challenging real-world dataset comprising images with a wide range of quality and conditions (lighting, perspective, scale, etc.) and with partial annotations. The inscriptions are from ancient stones on the island of Sicily and include Greek and Latin characters. The machine learning models trained in this project achieve F1 scores of 0.73 and 0.76 for the tasks of character detection and classification, respectively. 

---
# Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts 

**Authors**: Abdulazeez Mohammed, Narin Bilal, Buse Yaren Kazangirler, Alimata Olabissi, Dini Zinatou, Ammar Mohammed  

**Link**: [PDF](https://arxiv.org/pdf/2612.24715)  

**Abstract**: Guardrails for large language model (LLM) chatbots must catch harmful requests and jailbreaks, avoid refusing safe prompts, and add little latency to every request. Lightweight classifiers are fast but brittle under distribution shift, while LLM-based guards are more robust but slow and billed per call. We study a two-stage cascade in which UltraBERT-150M, an encoder fine-tuned on ToxicChat, scores every prompt locally and defers only its least-confident prompts to JEV, a closed decision model served remotely. We formalize the cascade's error, latency, and cost, showing that routing by validation quantiles is invariant to calibration, that the cascade beats a component on a metric exactly when it defers the region where that component errs, and that the deferral budget determines which model sets tail latency. With a 10% validation budget, the cascade sends about 8% of ToxicChat test prompts to JEV and reaches an F1 score of 83.5 (single encoder) and 84.8 (ensemble), significantly above UltraBERT alone (79.8) and matching or exceeding JEV alone (81.0). Random routing with the same number of JEV calls barely changes F1 (79.9), so the gain comes from the confidence signal rather than from consulting JEV. Mean latency falls from 256.7 to 38.7 ms per prompt, a 6.6-fold reduction. On 1,097 JailbreakBench attack prompts from five attack methods, the encoder detects only 61.3%, but 43% are deferred without retuning and detection rises to 83.2-85.9%. Out of domain, JEV alone remains more accurate; the remaining misses are confident encoder errors on adversarial-suffix attacks. 

---
# Breaking the Orchestration Monoculture: Training Generalizable LLM Agents via Multi-Orchestration RL 

**Authors**: Zijing Zhang, Xufang Luo, Zhiyuan He, Dongsheng Li, Yuqing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24687)  

**Abstract**: Reinforcement learning (RL) has become the dominant paradigm for training LLM-based agents on tool-use tasks, yet most existing work trains under a single fixed orchestration such as ReAct throughout the RL process. Orchestrations are not neutral wrappers: they encode distinct inductive biases in problem decomposition and tool use, yielding complementary task type specific strengths. This orchestration monoculture therefore prevents agents from learning jointly from diverse reasoning strategies and limits generalization across tasks. We therefore introduce Multi-Orchestration Reinforcement Learning (MORL), which jointly trains a shared policy over a fixed pool of structurally diverse orchestrations through independent per-orchestration GRPO groups. We further observe that the training value of an orchestration drifts as the policy's capability grows, so early winners may cap the long-run ceiling or even collapse, while complex orchestrations only pay off once the policy can exploit them. We further propose D-MORL, which uses Discounted-UCB (D-UCB) to efficiently select a subset of orchestrations. D-MORL reallocates rollout budget toward currently valuable orchestrations while keeping temporarily degraded or initially disadvantaged orchestrations recoverable through exploration. On seven Search QA benchmarks, MORL outperforms a rollout-matched single-orchestration baseline by 5.3 EM points on average, with notable gains on OOD multi-hop sets (+7.8 on Bamboogle, +5.7 on MuSiQue). It also achieves consistent improvements on ALFWorld and WebShop, demonstrating strong task generalizability and robust orchestration adaptability across model sizes and domains. 

---
# CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search 

**Authors**: Kejing Lu, Zhenpeng Pan, Yoshiharu Ishikawa, Chuan Xiao, Ye Yuan, Jianbin Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.24657)  

**Abstract**: SSD-based graph search uses compact in-memory codes to select vector records for retrieval, but longer codes improve routing at the cost of collection-wide memory. We present CoSearch, which combines estimates from point codes in memory and edge codes stored with parent SSD records. CoSearch builds on CoEst, a unified unbiased inner-product estimator with variance and probability bounds that guide codebook design and fusion. As edge information arrives from multiple parents, CoSearch incrementally refines candidate priorities before issuing SSD reads. Independently adjustable point and edge budgets let SSD information compensate for short or absent point codes. With no point codes, CoSearch achieves about twice the geometric-mean QPS of PipeANN at 95% recall for top-100 search while using 60-88% less peak search memory. At matched standard point-code budgets, it performs 15-74% fewer random I/Os than PipeANN. 

---
# When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators 

**Authors**: Peter van den Bempt, Dennis Chong Yi Wu, Harmen de Weerd, Yftah Ziser  

**Link**: [PDF](https://arxiv.org/pdf/2612.24649)  

**Abstract**: As LLMs become negotiation agents, model choice can shape who gains and who concedes. We ask whether these bargaining asymmetries are predicted by functional Theory-of-Mind-like behavior: not whether a model can describe beliefs, but whether its actions align with recursive opponent modeling over hidden goals and likely responses. We study this in Colored Trails, a controlled mixed-motive negotiation game with private goals, observable resources, and an established hierarchy of computational ToM agents. For each LLM action trace, passive shadow agents implementing ToM0, ToM1, ToM2, and random strategies compute action likelihoods; Random Effects Bayesian Model Selection identifies the best-fitting recursive profile. The inferred profiles reveal consequential asymmetries. GPT-OSS and Claude-Sonnet-4.6 are best explained by first-order ToM-like strategies, while Gemini-2.5-Pro is consistently best explained by a second-order ToM-like strategy. On diagnostic boards, after paired invalid-board exclusions, Gemini reaches the high-payoff trade in 84/94 valid games against a ToM1 baseline, compared to 35/94 for Claude. In direct Gemini-Claude diagnostic matchups, Gemini obtains 383.23 average utility gain, while Claude obtains only 79.66. These results show that ToM-like behavioral profiles can predict bargaining power between LLM negotiators. Our code is publicly available at this https URL 

---
# LLMs can discover symbolic features by looking at the weights of trained neural networks 

**Authors**: Sebastian Johann Wetzel, Andreas Athenodorou, Adam Lantos  

**Link**: [PDF](https://arxiv.org/pdf/2612.24624)  

**Abstract**: Artificial neural networks can learn meaningful scientific concepts when trained on scientific data. However, these concepts are encoded in millions of weights that are unreadable through the eyes of humans. In this work, we investigate whether large language models (LLMs) can retrieve such concepts from the weights of trained networks in the form of human-understandable symbolic features. We use GPT~6.1 sol ultra to examine the weights of eight supervised classifiers and twelve unsupervised scalar embedding models, and compare its interpretations with those obtained by human symbolic-gradient analyses. Given only the weights and activation functions between hidden layers, the LLM reconstructs the networks and recovers quantities including classifier decision boundaries, symmetry invariants and conserved quantities. The LLM struggles in cases where the network is trained on data with ambiguous ground truths and when multiple features interplay within the trained neural networks. Our results demonstrate that a language model equipped with numerical tools can recover symbolic features from trained neural network weights, while also highlighting the limits of such an interpretation. 

---
# Scaling Laws for Speech-Only Language Models 

**Authors**: Adel Moumen, Eeshan Gunesh Dhekane, Dan Busbridge, Tatiana Likhomanenko, Zakaria Aldeneh, Jie Chi, Maureen de Seyssel  

**Link**: [PDF](https://arxiv.org/pdf/2612.24604)  

**Abstract**: Recent unified speech tokenisers are designed to capture paralinguistic and acoustic cues alongside linguistic content, allowing speech-only language models (spoken LMs) to model not only what is said but also how it is spoken, without text supervision. Yet when one next-token objective must jointly model multiple scales of abstraction, from local acoustics to global linguistic structure, it remains unclear how spoken LMs scale with compute $C$ or compare with text LMs. Following an IsoFLOP approach across over 50 model configurations trained from scratch on speech drawn from a 7M-hour corpus, we first show that validation loss is a reliable proxy for core linguistic, vocal, and acoustic properties. Building on this link, we derive neural scaling laws describing how loss improves with capacity $N$ and data $D$, revealing a capacity-hungry regime ($N^* \propto C^{0.70}$ vs. $D^* \propto C^{0.34}$) that makes spoken LMs increasingly data-efficient at scale compared to text LMs. We validate extrapolation by training compute-optimal spoken LMs up to 7B parameters, predicting loss within 0.25% error and matching or surpassing text-initialised spoken LMs. Finally, comparing against text LMs trained on transcripts of the same corpus, we show that spoken and text LMs follow distinct scaling trajectories, with spoken LMs requiring orders of magnitude more compute to reach comparable linguistic accuracy. 

---
# Guiding Social Norm Formation among LLM Agents through Agent-Based Modeling 

**Authors**: Qiankun Zhong, Hiromu Yakura, Prateek Gupta, Thomas Eisenmann, Iyad Rahwan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24593)  

**Abstract**: As artificial intelligence agents become embedded in social and organisational infrastructure, understanding how their collective behaviour emerges and whether cooperation can be sustained amid complex interactions becomes increasingly important. Human societies develop cooperative norms and behaviours through social learning, sanctioning, and communication. Building on that, we develop a theory-driven pipeline that combines an agent-based model (ABM) grounded in cultural evolutionary theory and organisational studies and LLM simulations to test how these mechanisms shape collective outcomes among artificial agents. In a common-pool resource game, ABMs identify ecological conditions that favor cooperation, while LLM simulations show that social learning and collective norm formation can support cooperation, providing mechanistic explanations for agents' normative beliefs and group behaviours beyond default behavioural tendencies of different models. We then apply the pipeline to a job-market signaling game, asking how social learning shapes technological competition. We find that LLM agents adapt their market-dependent strategies, and social learning facilitates this adaptation, although its effects diverge from ABMs in some LLMs. These experiments demonstrate how theory-driven ABMs can guide experimental design and interpretation of emergent LLM behaviours. Our findings also suggest social learning and norm formation as mechanisms for cooperative artificial societies. 

---
# FF-AdaIR: Fidelity-First Training for Real-World All-in-One Image Restoration 

**Authors**: Qirui Chen, Jinyuan Chen, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24556)  

**Abstract**: Real-world restoration rarely comes with a label. A deployed model must undo blur, low light, haze, rain, or snow without being told which of them it is facing. This paper describes our solution to the second LoViF all-in-one restoration challenge, which ranks submissions by $\mathit{Final} = \mathrm{PSNR}_Y + 10\cdot\mathrm{SSIM}_Y - 5\cdot\mathrm{LPIPS}$. That weighting has an arithmetic consequence we build the whole method around. One dB of PSNR buys as much score as 0.2 LPIPS, so generative texture synthesis that sacrifices fidelity is a losing trade here. We keep a single blind AdaIR backbone of 28M parameters and concentrate on the recipe. We call the resulting solution Fidelity-First AdaIR, or FF-AdaIR. The recipe combines a metric-matched objective aligned with the score terms, strictly balanced sampling over the five degradations, a 192$\to$256$\to$384 progressive-resolution curriculum, and an $\times$8 dihedral self-ensemble fused by a per-pixel median. On a diagnostic split drawn from the training data, the ensemble alone is worth 7.2 Final on deblurring. Controlled fine-tunes quantify the recipe, where weight averaging is worth 0.60 Final and a perceptual term still nets out negative despite improving LPIPS. Repeating the per-view measurement on an independent real blur benchmark shrinks the gap between views from 11.7 points to 0.37, which locates that asymmetry in the challenge blur data rather than in the trained weights. A single weight file, initialized from a public AdaIR checkpoint as the rules permit and trained on the official data alone, reaches a Final score of 31.62 on the official test set with no auxiliary network at test time. With this solution we took part in LoViF 2026 The Second Challenge on Real-World All-in-One Image Restoration held in conjunction with ECCV 2026, where FF-AdaIR ranked 15th. 

---
# Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs 

**Authors**: Kevin X. Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24521)  

**Abstract**: When a linear probe can tell from a language model's activations whether a story character holds a false belief, it is tempting to conclude that the model represents mental states. Psychology's control for this is the false-photograph task: a photograph taken before a scene changes is outdated just as a false belief is, but involves no mind. We fit a probe to separate false-belief from true-belief stories at the last story token, before any question is asked, and then apply it without retraining to photograph stories. It separates outdated photographs from current ones in Llama-3.3-70B and Qwen2.5-72B, with AUROC at or above 0.95 across layers 31 to 43 in Llama. A probe fitted on a second, longer set of belief stories transfers much less (peak 0.67 in Llama), so the effect depends on how the belief stories are written. Accurate belief decoding therefore does not show that a probe is specific to mental states, and we recommend testing belief probes on matched non-mental controls. 

---
# On the Convergence of the (1+1) Evolution Strategy with 1/5 Success Rule for Smooth Nonconvex Optimization 

**Authors**: Xiaoyu He  

**Link**: [PDF](https://arxiv.org/pdf/2612.24510)  

**Abstract**: We study the (1+1) evolution strategy with the 1/5 success rule for minimizing an $L$-smooth function $f:\mathbb{R}^n\to\mathbb{R}$ bounded from below. Under global smoothness and lower boundedness, without assuming bounded sublevel sets, we establish via a Gaussian coupling and Lyapunov analysis that from any initial point, any positive initial step size, and any fixed adaptation rate, the gradient norms vanish along a subsequence almost surely. Moreover, the expected number of iterations to reach $\|\nabla f(x)\| < \epsilon$ has a leading term of order $O(nL/\epsilon^2)$, matching the best-known rate for zeroth-order smooth nonconvex optimization while adapting the step size purely from pairwise comparisons without knowing $L$ or $\epsilon$. As an extension, when $f$ additionally satisfies the Polyak-Lojasiewicz condition with parameter $\mu$, the objective values converge almost surely to the global minimum, and the expected number of iterations to reduce the optimality gap below $\epsilon$ has a leading term of order $O((nL/\mu)\log(1/\epsilon))$. This matches the lower bound for isotropic (1+1) evolution strategies on the sphere in dimension and accuracy, as well as the best-known zeroth-order scaling in the condition number. Both complexity bounds depend only logarithmically on the initial step size. 

---
# Explicit Context-Driven Development: From Vibe Coding to Verifiable Workflows in AI-Augmented Software Engineering 

**Authors**: Murat Karakaya  

**Link**: [PDF](https://arxiv.org/pdf/2612.24509)  

**Abstract**: AI-assisted programming can accelerate delivery, but informal "vibe coding" with large language models (LLMs) often leads to context loss, architectural drift, and weak traceability. We propose Explicit Context-Driven Development (ECDD), a reusable, artifact-centric methodology that externalizes prompts and project state into version-controlled files. ECDD combines (i) Prompt-Driven AI Governance, (ii) Auditable Task \& State Management, and (iii) a five-phase workflow (Define, Plan, Elaborate, Scope, Implement) that produces reviewable artifacts (e.g., \texttt{project\this http URL}, work packages, and append-only logs) and tool-scoped instructions (e.g., \texttt{this http URL}). By making intermediate decisions explicit, diffable, and reusable, ECDD aims to reduce context drift and strengthen auditability across planning, specification, and implementation. 

---
# TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding 

**Authors**: Kaichen Zhang, Wei Liu, Wei Huang, Peixian Chen, Weibo Gu, Xing Sun, Xiaojuan Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.24502)  

**Abstract**: Offline video understanding and streaming interaction require broad temporal coverage, but dense frame tokenization makes long videos costly to process. Codec-based methods exploit video predictability to reduce tokens, yet patch selection omits spatial regions and motion/residual interfaces introduce dedicated encoders and alignment stages. We present TileStream, a codec-based omni VLM for both offline video QA and streaming audio-visual interaction. TileStream interleaves visual tiles, aligned audio, and text in causal one-second windows, so one model handles offline QA and incremental streaming, and its language model decides when to respond and at what output rate. To keep this video input efficient, its tokenizer uses codec bitcost to set the spatial granularity of RGB observations: predictable neighboring regions are merged into coarse tiles, while regions with higher coding cost retain finer granularity. This preserves full spatial coverage of every sampled frame and reuses the pretrained RGB vision encoder, allowing a single post-training stage on approximately 10.2B tokens to adapt Qwen3.5-9B to both settings. Across six benchmarks, TileStream uses 2.5--3.5 fewer visual tokens than dense input, and for a 256-frame prefix its time to first token falls from 10.50,s to 3.51,s. It achieves 63.08 on OVO-Bench and 57.51 on StreamingBench, outperforming codec-based models by over 9 points and matching its base model on OVO-Bench (+0.46), while improving StreamingBench by 9.28 points and Video-MME-v2 accuracy by 4.28 points. 

---
# Vision-Language Instruction Tuning for Potato Blight Classification: From Label-Blind Observation to Differential Reasoning 

**Authors**: Haseeb Mehmood, Mourad Oussalah, Giorgia Del Cioppo, Kristiina Himanen  

**Link**: [PDF](https://arxiv.org/pdf/2612.24496)  

**Abstract**: Pretrained vision-language models can be adapted to classify potato leaf images using image-diagnosis pairs. We test whether adding generated visual observations to those pairs improves Early Blight versus Late Blight classification. We fine-tuned Gemma 4 26-a4b, Mistral Small 3.1 24B, and Qwen3.8-27B with diagnosis-only targets and with label-blind structured observations plus diagnosis. All six runs used the same image partitions and diagnosis prompt. On 466 held-out images, diagnosis-only accuracy after removing enclosing JSON fences was 97.85%, 96.57%, and 74.46%, respectively. Adding structured observations reduced accuracy by 1.72, 10.09, and 18.45 percentage points, with most of the additional errors in Mistral and all additional errors in Qwen occurring on Late Blight images. Strict JSON parsing reversed the Gemma comparison because of output formatting. A five-condition Gemma ablation further compared free-form captions, grounded observations, and differential reasoning. In a separate four-model benchmark using the Stage 3 reasoning prompt, Gemma led with 92.06% strict binary accuracy. An automated audit of 2,684 claims in 150 selected records characterized the evidence quality of the instruction corpus. Across the tested models, generated observations provided no accuracy gain after fence removal under the shared diagnosis prompt. The results characterize one seed and test split. 

---
# A Multi-Node Performance Evaluation of Shared Edge AI Inference 

**Authors**: Raphael Walcher, Dragi Kimovski, Kurt Horvath  

**Link**: [PDF](https://arxiv.org/pdf/2612.24451)  

**Abstract**: Edge-based Artificial Intelligence (AI) enables latency-sensitive applications by moving inference closer to data sources. While previous studies have demonstrated the feasibility of inference offloading for individual edge devices, the scalability of shared inference resources under concurrent workloads remains insufficiently understood. This paper experimentally evaluates a multi-node Edge AI architecture in which three roadside units (RSUs) concurrently offload object detection sharing a Zone Processor (ZP) connected through Wi-Fi 6E. A comprehensive experimental campaign comprising 648 parameter configurations investigates the impact of AI model complexity, capture frame rate, image encoding, and multi-node contention on throughput, latency, and system scalability. The results demonstrate that inference offloading consistently outperforms local execution on resource-constrained RSUs, reducing end-to-end latency by up to two seconds for computationally demanding models. Throughput analysis further reveals model-dependent computational saturation limits of approximately 18 FPS, 9 FPS, and 3 FPS aggregate throughput for YOLOv5n, YOLOv5s, and YOLOv5m, respectively. Latency component analysis shows that inference execution and the resulting queue waiting account for more than 95% of the end-to-end latency, whereas transmission contributes only a small and nearly constant fraction. These findings establish model complexity and shared inference capacity, rather than communication latency, as the dominant factors governing the performance and scalability of shared Edge AI deployments. 

---
# Akvan: An AI Worm with no Off Switch --- and No Clear Way to Find One 

**Authors**: Yoel Rodrigues, Nikhilesh Singh, Alessandro Pegoraro, Marco Arazzi, Mohammadreza Rostami, Vasisht Duddu, Gianluca Lax, Lichao Wu, Alexandra Dmitrienko, Antonino Nocera, Ahmad-Reza Sadeghi, Phillip Rieger  

**Link**: [PDF](https://arxiv.org/pdf/2612.24445)  

**Abstract**: As LLMs become more capable and autonomous, cyber threats are evolving beyond human-assisted attacks to autonomous sandbox escapes, real-world compromises, and even self-replicating LLM-powered worms. Research on such worms is still in its infancy, and existing attack demonstrations reveal structural dependencies that are believed to provide security, including the ability to terminate uncontrolled agents (kill switch), centralized inference infrastructure, powerful computing resources, and constrained exploitation capabilities.
In this work, we introduce Akvan, an LLM-based worm that eliminates these dependencies to demonstrate that they should not be relied upon. In particular, Akvan is (i) distributed across many low-cost IoT devices, ensuring that no single device is indispensable; (ii) fault-tolerant, continuing to operate even after large fractions of its infected population are removed; (iii) self-improving, generating new exploits when vulnerabilities are patched or new detection rules are deployed, with inherited strategies improving effectiveness across generations; and (iv) scalable, as the LLM generates an exploit script only once per device type, allowing subsequent infections to proceed without further inference. We implement and evaluate a controlled prototype of Akvan in an isolated testbed and show that none of the traditional worm containment strategies can eliminate the threat in practice. As long as some devices remain unprotected, Akvan uses their compute to develop exploits and bypass containment autonomously. Finally, we outline directions for partial mitigation without a targetable endpoint. This work demonstrates that autonomous malware beyond human control is feasible today and that countermeasures are urgently needed. 

---
# From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation 

**Authors**: Wenqi Liu, Hongxin He, Yunxiao Wang, Xuemeng Song, Yupeng Hu, Yinwei Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.24442)  

**Abstract**: Direct Preference Optimization (DPO) is widely used to reduce hallucination in Multimodal Large Language Models (MLLMs). Prior studies and our observations show that during DPO training, the log probabilities of chosen and rejected responses can decrease simultaneously, revealing the squeezing effect. For MLLMs, the redistributed probability mass may move toward responses driven by language priors rather than visual evidence, weakening the role of the image and amplifying hallucination. Existing squeezing-aware methods constrain rejected updates with V-usable information or generation confidence, while methods with anchor terms regularize the DPO implicit reward of chosen responses. Neither explicitly grounds the control signal in visual evidence. We propose Visual Guided Direct Preference Optimization (VGDPO), which relaxes negative updates on rejected responses according to multimodal squeezing risk. VGDPO estimates this risk by combining token-level visual dependency with phrase-level hallucination localization, defining a hallucination ratio for each rejected response. We further apply a related reweighting principle to a visual contrastive objective, providing additional supervision for chosen responses under the original image. Experiments on four hallucination benchmarks and five MLLM backbones show that VGDPO improves DPO log probability dynamics and reduces multimodal hallucination while maintaining informative responses. 

---
# Tangram-DGU: Benchmarking Design Generation and Understanding in Multimodal Large Language Models 

**Authors**: Zeping Li, Martin Bell, Fang Chen, Richard Cartwright, Catarina Moreira, Aninda Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.24433)  

**Abstract**: Real-world design requires arranging elements in appropriate spatial configurations so that the resulting composition is both geometrically coherent and semantically expressive. Human observers naturally group spatially proximate elements into perceptual wholes, allowing meaning to emerge from their composition. Multimodal Large Language Models (MLLMs) are rapidly reshaping design workflows, yet their ability to generate and understand such compositional designs has not been systematically evaluated. We introduce Tangram-DGU, a benchmark for design generation and understanding using abstract tangram designs. Tangram-DGU comprises two task families and six complementary tasks. Design Generation includes Open-Ended Design, Partial Completion, and Misplacement Repair, assessing whether models can construct and revise geometrically valid and semantically meaningful designs. Design Understanding includes Piece Naming, Partition Naming, and Piece Assignment, examining semantic grounding and part-whole reasoning at different levels of abstraction. We evaluate six open-source models spanning multiple scales and two proprietary models. Our results show that performance does not scale monotonically with model size. Multimodal input generally benefits design understanding, whereas its effect on design generation varies substantially across models. Moreover, even the strongest models exhibit considerable differences from the human reference levels in both design generation and understanding. 

---
# From Natural-Language Questions to Auditable Packet Evidence with an Agentic LLM 

**Authors**: Carlota de la Vega-Soriano, Irene Gosálvez-White, Roberto Magán-Carrión, Pedro García-Teodoro  

**Link**: [PDF](https://arxiv.org/pdf/2612.24427)  

**Abstract**: Interpreting packet captures involves manually selecting protocol views, inspecting fields, and correlating packets, a process that becomes increasingly impractical as alert volumes grow. We present an on-premises agentic pipeline that translates natural-language analysis intents into actionable insights, grounded in auditable packet-level evidence. An analyst submits a query through a chat interface, where an agent orchestrator directs a locally hosted LLM to invoke Model Context Protocol (MCP) tools and follow a skill that specifies how to locate the capture and select relevant views. The tools apply predefined, protocol-specific Wireshark display filters, preventing the model from generating filters or accessing raw packet bytes, while the server independently logs every tool invocation, decoupled from the model's textual output. In an evaluation comprising five questions about an Nmap scan capture, the model selected the expected views in all cases, producing three correct answers, one partially correct answer, and one incorrect answer, with the errors attributable to reasoning rather than filtering. The code and evaluation questions are publicly available. 

---
# AstroWM: Recursive World Modeling for Astronomical Transient Forecasting 

**Authors**: Jingyi Liu, Ge-Peng Ji, Yulian Wu, Chong-Chong He, Salman Khan, Fahad Shahbaz Khan, Rao Muhammad Anwer  

**Link**: [PDF](https://arxiv.org/pdf/2612.24370)  

**Abstract**: We present AstroWM, an astronomical world model for transient forecasting. We build a recursive update-predict loop conditioned on elapsed time (when to observe) and observing configuration (how to measure). To sustain this loop as the observation history grows, we continually reconfigure an updatable, bounded memory layer. This memory operates at two timescales: short-term buffering keeps recent contents, while long-term consolidation preserves a summary of the past. The reconfigured memory corrects the predicted state for subsequent forecasts. To explicitly regularize latent dynamics within this loop, we introduce two self-consistency principles: next-hop prediction aligns the predicted state with the next observation-updated state, while multi-hop invariance encourages direct and composed forecasts from the same initial state to agree at the same future time. To evaluate transient forecasting, we establish a benchmark using data from the Zwicky Transient Facility. Across four benchmark tasks, AstroWM achieves superior performance in comparisons involving 21 baselines. Further evaluation shows more stable and consistent latent evolution as the prediction interval increases. 

---
# HotSwap-VLM: Adaptive Token Reactivation via Dynamic Masking for Video-LLMs Under Extreme Compute Budgets 

**Authors**: Seunghun Lee, Junsang Park, Duhyeon Kim, Dahoon Park, Kyonghwan Jin, Jaeha Kung  

**Link**: [PDF](https://arxiv.org/pdf/2612.24366)  

**Abstract**: Video large language models process a massive number of visual tokens, incurring high prefill costs. This can be mitigated by pruning less important visual tokens. However, existing training-free compression methods suffer from a large accuracy drop: pre-LLM compression prunes tokens without considering their relevance to the question, while in-LLM compression risks removing important tokens based on unreliable text-to-image attention in early decoder layers. In this paper, we propose HotSwap-VLM, a dynamic token masking method that substantially reduces in-LLM computation while keeping a larger pre-LLM token pool under the same compute budget. Instead of permanently removing low-attention visual tokens, HotSwap-VLM retains them as cold tokens and re-evaluates their importance for their reactivation as hot tokens. At each layer, cold tokens are removed from the query to reduce their associated FLOPs, while their contributions are considered via key-value paths. Also, the hidden states at cold token positions are estimated using the state changes of hot tokens to minimize the accuracy loss. Across three models and six baselines, HotSwap-VLM achieves the highest benchmark-average accuracy at every budget from 1% to 10% of dense prefill FLOPs. On LLaVA-Video-7B at an extreme 1% budget, it retains 87.6% of dense-model accuracy, whereas the best baseline retains 81.6%. At the same budget, HotSwap-VLM achieves a 29.2x speedup in LLM prefill latency over the dense model on MLVU. 

---
# Differentially Private Learning with Correlated-Noise Mechanisms and Dynamic Clipping 

**Authors**: Mohammed Ayalew Belay, Brian Estadimas Arfeto, Hsuan-Yin Lin, Eirik Rosnes  

**Link**: [PDF](https://arxiv.org/pdf/2612.24363)  

**Abstract**: Differentially private model training faces utility degradation due to gradient clipping and noise injection. Two complementary remedies have largely been studied in isolation. The first uses temporally correlated noise, typically through matrix-factorization mechanisms, so that noise can partially cancel across training steps. The second employs dynamic clipping, adapting the clipping threshold over the course of training. However, matrix-factorization mechanisms generally assume fixed sensitivity, whereas dynamic-clipping methods typically rely on independent noise at each step. In this paper, we introduce Dynamic-Clipping Matrix Factorization (DCMF), a novel framework that unifies these two methods. Our key observation is that, once per-example gradients are normalized to unit sensitivity, any public clipping schedule acts as a diagonal transformation of the optimization workload; a fixed correlated-noise mechanism can therefore be combined with a time-varying schedule at no additional privacy cost. DCMF recovers DP-SGD, matrix-factorization mechanisms, and dynamic-clipping DP-SGD as special cases. We provide convex and nonconvex convergence guarantees and an empirical evaluation using five benchmark datasets. DCMF methods consistently outperform DP-SGD and related baselines in the high-privacy regime ($\epsilon = 2$), while remaining competitive at lower privacy levels ($\epsilon = 12$). 

---
# How Many Rounds Does a Macro-F1 Comparison Need? 

**Authors**: Haojun Weng, Zijie Chen, Qing Yang, Qian Yu, Yuefu Zhou, Zhouting Mo, Xuenan Wang, Chuan Wu, Jin Xia, Haobin Pan, Hao Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24360)  

**Abstract**: Two classifiers have predicted on a fixed test set. How many rounds of labels suffice to certify the strict macro-F1 winner? We fix the order and bound the number of labels bought beyond the first decisive prefix on every answer path. One adaptive policy minimizes rounds on all paths. Its proof of safety may choose a different hypothetical continuation for each possible response. Requiring a common distribution over continuations costs a sharp worst-case factor of $b/\min\{b,a+1\}$ on long paths, with batch cap $b$ and excess allowance $a$. The exact binary policy takes linear total time. When the number of classes can grow, certifying a specified winner at a given prefix is polynomial for unrestricted labels and coNP-complete for per-row lists. On eight datasets at zero excess, adaptive search used 54 rounds against 72 for local search and 810 for optimal predetermined schedules, all at 1,081 labels. On eight further datasets, single continuations suffice to attain the minimum in all 192 configurations, though online search missed two. 

---
# From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation 

**Authors**: Pengcheng Xu, Wenbo Zhang, Jing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24351)  

**Abstract**: Distilling a model that predicts entire cell populations requires a student to reproduce a set of gene expression profiles. A common strategy is to refine the loss, on the premise that it compares the two sets too coarsely. Yet the primary score on our perturbation benchmark measures only the correlation of mean changes in expression. Variation across training runs accounts for an estimated quarter of the gap to perfect correlation. We therefore propose Distill, Then Average, which pools the predictions of students trained with the same moment matching loss and different random seeds. The pool shares its mean with the Wasserstein barycenter of the students' predictions, so both receive the same score. At matched cell count, pooling five students improves correlation by 0.0179 over one member, with gains on all 70 evaluation perturbations. Calibrating a shared offset improves the pool further, while none of ten loss changes gives a reliable gain on this cell line. On CIFAR-100, averaging improves accuracy by 2.42 percentage points, and the pool is also a better teacher for a new student than the original network. Code: this https URL 

---
# SODA: Learning from Annotation Disagreement for Reliable Automated Assistance in Sperm Morphology Assessment 

**Authors**: Jeehyo Jeon, Sangho Lee, Yerim Kim, Joon Seo, Hyeonji Go, Kyoung Hee Choi, Saeim Yoo, Seong Yeon Park, Hye Jin Choi, Jungho Ahn, Jee Hyun Kim, Susik Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.24339)  

**Abstract**: Semen analysis serves as the primary diagnostic tool for male infertility, yet the core task of sperm morphology assessment remains a significant clinical bottleneck. Current practices rely on labor-intensive manual screening based on the qualitative WHO strict morphology criteria, which is inherently prone to observer variability and inefficient for large-scale analysis. Existing automated methods fall short of clinical deployment, primarily because they rely on oversimplified, pre-cropped, and single-labeled datasets that do not reflect the complexity and inter-observer disagreement of raw clinical images. They overlook the ambiguity of sperm head morphology under severe class imbalance, a key challenge for reliably supporting the clinical workflow. To bridge this gap, we introduce SODA, a disagreement-aware framework for sperm morphology classification directly from full microscopy images. Leveraging a high-fidelity clinical dataset curated by five embryologists, our pipeline integrates sperm localization with head alignment and Beta-Binomial modeling to capture annotator disagreement under severe class imbalance. Experimental results show strong performance with AUC of 0.913 and NLL of 0.716 for normality classification and vote distribution modeling, respectively. SODA prioritizes 80.3\% of contested cases within the highest-disagreement tier. We further demonstrate its practical application through a clinical interface designed for disagreement-guided expert review. 

---
# The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning 

**Authors**: Giuseppe Ettorre, Cosimo Galeone, Anna Ettorre, Minsu Park, Daniele Ligorio  

**Link**: [PDF](https://arxiv.org/pdf/2612.24328)  

**Abstract**: Reinforcement learning for reasoning models and agents increasingly assigns credit at fine temporal resolutions, assuming denser feedback accelerates learning. We show that this advantage depends on the fidelity of the value estimator at the resolution of credit assignment, and that no universal accuracy threshold determines when finer credit helps: errors with identical correlations to true transition values can have different structures, and the structure decides whether it helps.
In controlled MDPs, the advantage of localized credit reverses as transition-value fidelity $\rho_{\Delta V}$ decreases; at $\rho_{\Delta V}=0.05$ it is significantly worse than critic-free outcome-level training in all eight environments. Two properties of the error, not captured by correlation, govern this reversal. Persistence: errors fixed throughout training do not average away and can bias the gradient. Structure: errors shared across states the estimator treats alike nearly double the fidelity fine-grained credit needs to pay off ($\rho_{\Delta V}\approx0.39$ to $0.77$). Using the GAE parameter $\lambda$ as the resolution dial, the optimal $\lambda$ shifts toward coarser credit as fidelity decreases in all eight environments; below the crossover, even coarse credit fails to beat critic-free training.
On mathematical reasoning, a learned critic with state-value correlation 0.52 reaches a transition-value correlation of only 0.106 (95% CI [-0.004, 0.213]), a point estimate below the crossover range. Broad Monte Carlo branching needs 3.2-29.7 times as many interactions as critic-free training to reach the same performance in stochastic tabular worlds.
Credit resolution should not exceed the fidelity the estimator can support at that resolution. The admissible resolution depends not on accuracy alone, but on the structure and persistence of the error and on the method it is compared against. 

---
# SIEVE: Scalable Interpretability & EValuation Engine 

**Authors**: Jonathan F. Jao, Victoria R. Li, Yuxin Xie, Edward Sun, Nattaput Namchittai, Andrew Kyle Lampinen  

**Link**: [PDF](https://arxiv.org/pdf/2612.24307)  

**Abstract**: Studying, developing, and deploying large language models (LLMs) requires analyzing their behavior and internal representations. As LLMs are deployed widely, even rare model failure modes can have outsized impact, and researchers need scalable systems for LLM safety and alignment research. We present SIEVE (Scalable Interpretability \& EValuation Engine): open source infrastructure that supports diverse research workflows, ranging from red-team LLM auditing to real-time model observability. SIEVE supports foundational LLM operations at scale, including harvesting, storing, and viewing conversation rollouts, extracting internal activations associated with behaviors-of-interest, training interpretability models, and experimental cataloging and observability. On existing public research infrastructure, models are audited one at a time, so audit sweeps and internal probe training can take weeks. SIEVE makes compute budget scalable by handling the orchestration of compute so researchers don't have to. SIEVE's scheduler launches jobs by scaling them across a CPU plane, and a GPU plane serves activations from leased GPU pools behind one API. Jobs that need activations are admitted only while their model has ready GPU replicas. Datasets are frozen and content-addressed, so training jobs that fit interpretability models can be traced back to their source data. Over 84 days, our deployment of SIEVE ran over three thousand red-teaming audits and two thousand data-generation runs, training more than eight thousand model probes on 11 base models. One sweep of 1,076 audits, 437 run-hours (18 days run back to back), finished within 42.5 hours of launch. SIEVE has more than 10 active deployments, supporting an agent MCP server and a user-tested front-end web portal. Third-party researchers already use our software to accelerate LLM auditing, internal understanding, and catalog experiments. 

---
# Pro3D-Editor++: Proactive View Grounding for 3D Editing by Reframing Video Priors 

**Authors**: Mengqi Huang, Zhendong Mao, Yang Zheng, Nan Chen, Tianhao Qi, Yuxin Wang, Yongdong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24289)  

**Abstract**: Text-guided 3D editing aims to modify a 3D object according to a user instruction while preserving editing-unrelated content and maintaining cross-view consistency. However, existing methods often apply editing guidance to pre-defined views without accounting for their relevance to the editing intent. This mismatch can lead to over propagation of editing semantics to irrelevant views or under-propagation when the views inadequately expose target regions. To address this, we introduce Pro3D-Editor++, a proactive view-grounding framework that establishes the correspondence between editing intent and viewpoints, enabling intent dependent view conditioning and consistent cross-view semantic propagation. Conceptually, our idea is to reframe 3D editing as orbital video editing, where the temporal dimension corresponds to the viewpoint dimension, enabling us to harness pretrained video priors to model editing-view correspondences. Pro3D-Editor++ introduces a Proactive View Grounding architecture, comprising a View Grounding Router and View Grounding Attention, to establish editing-view correspondences and adaptive semantic conditioning in the video latent space. To learn this grounding capability, we develop a Curriculum Grounding Learning strategy, which combines paired orbital-video supervision with a training curriculum that transitions from pre-defined view priors to learned editing-view correspondences. Rubric-Guided Policy Alignment aligns the video editing policy with 3D editing objectives through fine-grained rewards. Extensive experiments demonstrate our superiority across editing scenarios, e.g., addition, deletion, part replacement, and style replacement. We improve editing controllability, unedited preservation, and editing quality, with relative improvements of 3.7%, 25.1%, and 15.9% in CLIP-T, LPIPS, and FID, respectively, outperforming state-of-the-art methods across all metrics. 

---
# An LLM agent harness for plan-execution question answering in STEP-NC-based CNC machining 

**Authors**: Mingkang Zhang, Wenlei Xiao, Songyuan Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.24264)  

**Abstract**: Conversational machine monitoring lets operators query the data of computer numerical control (CNC) machine tools in natural language. Current systems work on time-stamped execution data. Adding the machining plan would let operators also ask which workingstep is running, what was planned for it, and how execution compared with the plan. This paper presents a large language model (LLM) agent harness for plan-execution question answering in STEP-NC-based CNC machining. The harness is the program around the LLM. It processes and checks the data, while the model only interprets the question and writes the answer. The harness links the STEP-NC plan and the execution data through the workingstep. It gives the agent typed query tools that return evidence, reports data availability and checks the numbers in each answer. We evaluated it on 1245 automatically scored questions over 24 machining tasks from four production machine tools with different CNC systems. The harness answered 97.5% correctly, against 27.1% for a re-implemented CNC-Talks baseline. With the same execution data, it already reached 40.4%, mainly on abstention and out-of-scope questions. Accuracy on questions about workingsteps, the plan and plan deviations rose from at most 13% for the baseline to above 95%. Ablations show that unit normalisation in the semantic layer is essential. In stress tests, asking the model to revise unsupported numbers did not remove them. The gains hold across five LLMs from three vendors, which all exceed 92%. Thus, the harness connects conversational monitoring with the machining plan. 

---
# Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model 

**Authors**: Aleph Alpha, Moritz Althaus, Artur Baranowski, Michael Barlow, Fabien C. Y. Benureau, Felix Berkenkamp, Amrita Bhattacherjee, Lukas Blübaum, Duncan Blythe, Augustijn de Boer, Bastian Boll, Thomas F. Burns, Björn Deiseroth, Niko Dürr, Béni Balázs Egressy, Fabio J. Fehr, Niklas Finken, Niklas Freymuth, Fabian Gebhart, Max Hammer, Bastian Harren, Andreas Hartel, René Heß, Johann Higl, Steffen Hirschmann, Pablo Iyu Guerrero, Yasser Jadidi, Andreas Jagusch, Teryn Jones, Mitja Kleider, Markus Klein, Jonas Knupp, Murali Kondragunta, Garwin Lechner, Dominik Lê-Kellner, Jurek Leonhardt, Jiaze Li, Sohir Maskey, Pit Neitemeier, Koen Oostermeijer, Letitia Parcalabescu, Alejandro Petry Pacheco, Pranav Ragupathy, Martin Reinhardt, Peter Rodenkirch Nfissi, Dylan Rodriquez, Leonard Salewski, Raziye Sari, Jordan Sassoon, Ivo Schaper, Ilhan Scheer, Frank Schneider, Philipp Scholl, Lukas Schott, Eric Schreiber, Pablo Schumacher, Alessio Serra, Philipp Siedler, Jaisidh Singh, Prabhu Teja Sivaprasad, Mohamed Soliman, Till Speicher, Volker Stampa, Simon Thel, Serge Thilges, Irina Vidal Migallón, Denis Waßmann, Samuel Weinbach, Sascha Wirges, Michael Wüthrich, Alexei Zacharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.24263)  

**Abstract**: We introduce Bienenelfe-Mini, an English-German MoE transformer with 11.9B total and 0.65B active parameters per token. Bienenelfe-Mini downscales the architecture of our previously released Bienenelfe 1.0 and is trained with an updated version of the recipe of Bienenelfe 1.1. Bienenelfe-Mini Base trains on 12T tokens across pre-training, mid-training and long-context extension. It acts as the starting point for supervised fine-tuning and subsequent RL. We open-source the model across all stages, providing strong final checkpoints as well as intermediate ones covering the full training pipeline. We release all checkpoints under the Apache 2.0 licence. After both pre-training and post-training, Bienenelfe-Mini has the highest Overall score of all evaluated MoE and dense models of similar size. We also showcase uses of Bienenelfe-Mini as a proxy for SFT and RL experiments during the development of Bienenelfe 1.0 and Bienenelfe 1.1. This release aims to support research on language models, in particular MoE models, by providing a capable model that serves on a single GPU and trains with RL on a single node. 

---
# Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes 

**Authors**: Rishi Ravikumar, Riza Batista-Navarro  

**Link**: [PDF](https://arxiv.org/pdf/2612.24258)  

**Abstract**: We propose a highly efficient method for sequence labelling with decoder LLMs. Inspired by System-1 decision models, it uses independent probes to decide a label for each token in parallel, directly on the KV cache. It labels text up to $63\times$ faster and trains up to $2.8\times$ faster, while matching or exceeding the accuracy of fine-tuned LLM baselines across four open-weight models and three benchmarks. Probe independence also enables early exit and training subsampling for further efficiency gains, as well as selective labelling, streaming and corrective labelling, making the method well-suited to LLM applications, including agents, where labelling must keep pace with generation at low latency and cost. 

---
# Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings 

**Authors**: Tim Yu, Lin Xuhan, Senhua Zhu, Siyuan Nong, Pengcheng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24257)  

**Abstract**: Explicit visual subgoal conditioning improves multi-stage vision-language-action (VLA) manipulation over global language alone, yet retrieving or generating goal images at deployment adds latency, causes stage-switch encoding spikes, and degrades under layout drift. Inspired by biological sensorimotor control, we pair top-down prefrontal stage framing with internalized predictive coding so skilled action proceeds without online goal templates. Across 24 simulated RoboMemArena tasks (seed 42, paired evaluation), we test how closely goal-free internalized foresight approaches calibrated visual-subgoal ceilings on $\pi_{0.5}$. From global-only $\pi_{0.5}$ (Pure, 18.75% on the 480-case subset; 19.25% historical baseline), zero-parameter stage prompt structuring (Stage-Text) lifts goal-free execution to 34.12% ($N=2,400$). Keeping the PaliGemma prefix strictly goal-free ($B=[V,T]$), we append 16 block-causal prospective queries ($B\to F\to A$, Foresight-JEPA) trained only to forecast offline $t+10$ frozen V-JEPA 2-AC latents via a decoder discarded at rollout. Over 2,400 matched starts, goal-free Foresight-JEPA reaches 39.29% terminal success (63.96% stage completion), beating Stage-Text by +5.17 pp ([+3.25, +7.08], 17/2/5 tasks; +7.71 pp on 1,440 same-device starts) and static-image foresight (Foresight-SigLIP, 34.96%) by +4.33 pp ([+2.46, +6.17]), at 54.44 ms (18.37 Hz) with zero query overhead. Auditing four oracle-goal controls (RGB, RGB-L2, Pooled, Full) exposes a ~190x token-norm confound (197.92 vs. 1.06): per-token $\ell_2$ divisive normalization (RGB-L2) alone captures +9.58 pp to reach 41.83%, while pooling (42.04%) and visible-goal autoencoding (Full, 42.88%, +1.04 pp) add no reliable gain. Against RGB-L2, Foresight-JEPA retains 93.9% of terminal success (-2.54 pp overall; -2.15 pp same-device), runs 10.9% faster, and eliminates the 73.57 ms stage-change spike. 

---
# ARISE: Rehearsing Robot Actions with a Self-Evolving Stage-Structured Skill Tree 

**Authors**: Mu Huang, Yubin Hu, Liangjun Xing, Kerui Ren, Tao Lu, Bo Dai, Yinghao Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24235)  

**Abstract**: Recent agentic manipulation systems pair pretrained robot policies with vision-language models (VLMs) for high-level planning and failure recovery. However, even with accurate planning, execution remains bottlenecked by imprecise action proposals causing irreversible failures beyond post-hoc intervention. In this work, we propose ARISE (Action Rehearsal with Iterative Stage-wise Evolution), in which a VLM inspects each proposed tool-center-point (TCP) trajectory before execution. Using images and on-demand 3D point queries, the VLM assesses the trajectory's expected physical consequences and decides whether to execute it unchanged or revise it. To guide rehearsal, we organize natural-language instructions into a stage-structured skill tree that shares physical stage modules across tasks, specifying what to check, how to revise proposed motions, and when each stage is complete. ARISE automatically builds and evolves this tree from logged rollouts via offline recursive self-improvement (RSI), attributing failures to their causal stages, consolidating recurring corrections into shared modules, and selectively validating revisions before retaining them. After three RSI rounds, ARISE improves frozen $\pi_{0.5}$ on RoboTwin 2.0 Hard to 94.2% (+17.4 pp) and InternW0-$\Delta$ on RoboDojo to 58.1% (+34.1 pp), while maintaining a skill tree with only 42% of the words in equivalent flat per-task prompts. The evolved skill tree also transfers zero-shot to unseen action sources, lifting LingBot-VLA2 to 96.0% on RoboTwin and even a frontier VLM (GPT-6.2) from 3/10 under direct control to 10/10 when rehearsing its own action proposals on a physical Franka FR3. 

---
# Harf: Bridging the Rendering Gap for Arabic Text in Text-to-Image Diffusion Models 

**Authors**: Youssef Mohamed, Mohamed Elhoseiny, Abdelrahman Eldesokey  

**Link**: [PDF](https://arxiv.org/pdf/2612.24234)  

**Abstract**: Text rendering in text-to-image diffusion models has advanced substantially. However, existing open-source models struggle with under-represented scripts such as Arabic, even when their text encoders support Arabic, highlighting a gap between language understanding and visual rendering. We introduce HARF, a two-stage training framework that enables pretrained diffusion models to natively render realistic Arabic text using only synthetic data. In the first stage, we teach the model Arabic letter-forms through glyph-conditioned fine-tuning. To preserve stylistic diversity and existing English capabilities, we draw inspiration from cross-lingual transfer in text and mix the Arabic training data with styled English text images generated by the base model itself. In the second stage, we distill the glyph-conditioned model into a student conditioned solely on the textual prompt, eliminating the need for glyphs at inference time. To systematically evaluate text rendering, we introduce HARFBENCH, a language-agnostic evaluation protocol covering 12 axes of textual correctness, spatial and contextual integration, and visual appearance. It incorporates pseudo-word controls to assess rendering independently of semantic understanding, and text-free controls to measure unsolicited text generation. Experiments show that HARF achieves 51.2% exact-match accuracy, outperforming direct fine-tuning on synthetic data (26.4%) while using only one-third as many training samples as direct fine-tuning. Moreover, HARF largely preserves the base model's visual quality, achieving a score of 0.808 for scene integration and stylistic diversity, close to the base model's 0.848 and substantially higher than direct fine-tuning (0.494). We release our code, models, training data, and benchmark to facilitate research on Arabic text rendering and its extension to other languages. 

---
# Towards Continually Adaptable and Physically Grounded Motion Agents for Extended Reality 

**Authors**: Gabriele Bleser-Taetz, Florian Simroth, Janki Dodiya, Armin Grasnick, Bertram Taetz  

**Link**: [PDF](https://arxiv.org/pdf/2612.24210)  

**Abstract**: Embodied agents in extended reality (XR) should be able to understand and generate movement, respond to complex requests, and acquire new skills from demonstrations. We propose (1) a modular target architecture connecting multimodal capture, an XR application with a reasoning-enabled motion-language AI core, and embodied output, and (2) a demonstration-based personalization workflow for extending the AI core with new motion skills. Building on Motion-Agent, the AI core combines a reasoning model with a motion-language model for motion-to-text and text-to-motion. An initial offline implementation connects kinematic capture and text input to a HumanML3D-pretrained Motion-Agent and a Unity application through the SMPL-X model, supporting general motion classes represented in the training data. Applying the personalization workflow to six recorded Pilates exercises (released as a dataset) exposed a bottleneck before expert training: Motion-Agent's discrete motion representation failed to preserve exercise-specific kinematic details. Exploratory retargeting and physics-based execution tests with recorded demonstrations on a simulated humanoid provide a first step toward physical embodiment, also relevant for humanoid robots. Previous benchmark results support the continual-learning component separately, while end-to-end skill acquisition remains open. These findings motivate investigating continuous motion representations and completing the demonstration-to-deployment learning loop. 

---
# AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity 

**Authors**: Azza Jenane, Nassim Walha, Florian Buettner  

**Link**: [PDF](https://arxiv.org/pdf/2612.24203)  

**Abstract**: Uncertainty in Language Model (LM) answers is commonly decomposed into aleatoric uncertainty, arising from ambiguity in the question, and epistemic uncertainty, arising from missing model knowledge. Evaluating such decompositions requires a benchmark on which the two sources can be measured separately. Existing ambiguous-question datasets do not allow this: at best, they provide ground truth for ambiguity, and they lack an independent measure of knowledge difficulty for each clarification, so a method's aleatoric and epistemic estimates cannot be checked against separate references. We introduce Ambiguity and Uncertainty Benchmarking Wiki (AUB-Wiki), a benchmark of referentially ambiguous questions generated deterministically from Wikidata without any language model in the loop. Each question is paired with the complete set of clarifications implied by the knowledge graph, and each clarification has a verified answer and a model-independent coverage score. Most questions also have a matched unambiguous control. The number of clarifications and their coverage form two near-independent axes of ambiguity and knowledge difficulty. We use AUB-Wiki to benchmark uncertainty quantification and uncertainty decomposition methods across several open-weight language models, evaluating whether they attribute uncertainty to ambiguity or to incomplete knowledge. The benchmark and generation pipeline are released to support controlled evaluation of uncertainty decomposition. 

---
# ReDAT: Reasoning-Enriched Description-Anchored Transfer for Open-Vocabulary Remote Sensing Scene Segmentation 

**Authors**: Ziyi Wang, Maonan Wang, Ziyao Wang, Hongyang Zhang, Xianping Ma, Man On Pun  

**Link**: [PDF](https://arxiv.org/pdf/2612.24190)  

**Abstract**: Recent advances in vision-language models have significantly promoted open-vocabulary remote sensing image semantic segmentation (OVRSIS). However, existing methods typically rely on isolated class names or fixed textual prompts, which provide limited visual guidance for remote sensing categories that vary substantially across regions and are often distinguished by their morphology and surrounding context. We observe that a category unseen during training is not necessarily entirely novel in the visual space, because its constituent visual attributes and spatial relations may already be encoded in representations learned from seen categories. Based on this observation, we propose ReDAT, a Reasoning-Enriched Description-Anchored Transfer paradigm for OVRSIS. Specifically, our framework first synthesizes comprehensive textual profiles covering identity, texture, geometry, and context via a Multi-Expert Reasoning Description Synthesis (MRDS). To effectively harness these rich semantics, we integrate Semantically Anchored Visual Transfer (SAVT) into the hierarchical visual encoder, where textual semantics align with target-scene visuals to form aware anchors that transfer source-domain RS representations to the target RS scene. Ultimately, Reliability Calibrated Class Refinement (RCCR) estimates the reliability of textual semantics in the current scene and selectively suppresses unreliable semantics during class refinement, thereby mitigating negative transfer. Extensive experiments on 14 datasets spanning four RS scenarios, including entirely unseen scenes, demonstrate state-of-the-art performance. 

---
# Harness Matters: Code Execution versus Analytical Tools for Agentic Root Cause Analysis 

**Authors**: Erik Johannes Husom, Arda Goknil, Merve Astekin, Hui Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.24182)  

**Abstract**: Language-model agents are increasingly used for software-engineering tasks that require interacting with external data and tools. Their effectiveness depends not only on the underlying model but also on the agent harness that determines how data are accessed, analyses are performed, and actions are executed. In root cause analysis (RCA) of microservice failures, this raises a key design question: should the model analyse raw telemetry itself through code execution, or should the harness perform part of the analysis and expose structured evidence for the model to audit? This division of analytical work has received limited controlled empirical study across diverse models.
We investigate this question on 47 fault-injection cases from three RCAEval microservice systems. We compare three telemetry-access modes: no telemetry, a persistent Python sandbox over the raw data, and read-only analysis tools exposing the metric ranking of the BARO statistical RCA method without revealing its final decision. BARO itself serves as a non-LLM reference. We evaluate 17 local models from seven families and 13 hosted models from OpenAI and Mistral, complementing accuracy with trajectory-level analyses of tool use, code execution, and model decisions. Our results show that agent performance cannot be attributed to model capability alone. How analytical work is allocated between the model and its harness is a design choice that should be evaluated when building and benchmarking agentic software-engineering systems. 

---
# A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation 

**Authors**: Zheyu Wang, Yuyang Miao, Haoran Chen, Luyun Fan, Danilo P. Mandic, Liyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24164)  

**Abstract**: Cardiovascular diseases account for nearly one in three deaths worldwide. Continuous monitoring of cardiac electrical activity and haemodynamics supports early detection and diagnosis. However, artefacts, interruptions, reliance on invasive sensors and limited observation windows complicate simultaneous signal acquisition. Here we introduce OmniCardio, the first autoregressive foundation model for versatile cardiovascular signal generation. By performing next-token prediction over compressed waveform tokens, we scale pretraining to 8,424 hours of recordings, from which OmniCardio learns how signals relate within each heartbeat and evolve across successive heartbeats. It unifies denoising, imputation and cross-modal translation across 33 settings, with any combination of photoplethysmography (PPG), electrocardiography (ECG) and arterial blood pressure (ABP) signals as input and each as the target. OmniCardio achieves substantially lower mean absolute errors than its diffusion-based counterpart in all 21 imputation and translation settings and than the best task-specific models after fine-tuning. It also reconstructs twelve-lead ECGs from lead II and continues waveforms within and across modalities. In independent cohorts, translating wrist PPG into ECG reduces heart rate estimation error by 79%, while ECG imputation raises atrial fibrillation detection accuracy from 62.8% to 95.0%. Given four seconds of ABP, OmniCardio forecasts mean arterial pressure over the next six seconds with a mean absolute error of 1.27 mmHg. These results establish autoregression as a scalable foundation for comprehensive cardiovascular monitoring from limited and imperfect measurements. 

---
# From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red 

**Authors**: Stefano Campese, Alessandro Moschitti  

**Link**: [PDF](https://arxiv.org/pdf/2612.24160)  

**Abstract**: We study self-supervised pretraining for reinforcement learning in a long-horizon, partially-observable environment (Pokemon Red). A multimodal JEPA encoder fusing pixels and game RAM is pretrained on offline trajectories and used as a frozen feature extractor for downstream PPO. On 48 held-out starting states never seen during training, frozen JEPA outperforms generic vision pretraining (DINOv3), random initialization, and full-encoder fine-tuning by 2--8$\times$ in cumulative reward. Initializing JEPA from DINOv3 weights yields OOD performance comparable in mean to end-to-end DreamerV3 ($4.48 \pm 0.15$ vs $4.19 \pm 0.80$), with $\sim 5\times$ lower cross-seed standard deviation, indicating substantially higher reproducibility under a simpler two-stage pipeline. Linear probes show fine-tuning catastrophically degrades the pretrained representation: event-progression MSE rises $3.7\times$ while map and party-HP probes lose 5--68\%. A data ablation reveals that data diversity matters more than data expertise: trajectories collected by a biased-random policy from diverse starting states yield strictly better pretraining data than trajectories from a trained expert policy on the same start distribution. 

---
# The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models 

**Authors**: Amit Sagtani, Saloni Garg  

**Link**: [PDF](https://arxiv.org/pdf/2612.24159)  

**Abstract**: Post-training quantization is the default route to deploying open language models cheaply: a model is released in full precision, and downstream users run it at 8-bit or 4-bit precision to fit commodity hardware. Release-time safety and fairness evaluations are almost always reported at full precision, and later evaluations of quantized models report aggregate scores. We audit whether the safety and fairness costs of quantization fall evenly or concentrate in already disadvantaged groups and specific refusal behaviors. We evaluate three open model families (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3) at BF16, INT8, and NF4 on five suites: BBQ, HarmBench, XSTest, SAE/AAVE dialect pairs built from XSTest, and RealToxicityPrompts. Comparisons are paired at the prompt level, with bootstrap confidence intervals and Holm correction, under a pre-registered plan with four hypotheses. At NF4, Llama loses 5.12 percentage points of BBQ accuracy, Qwen loses 0.83 points, and Mistral loses nothing (a 0.18 point gain, not significant), so the quantization tax is family specific, not universal. No model shows the pre-registered two-directional refusal pattern, and AAVE dialect refusal does not rise at NF4 in any model. Seven aggregate-versus-group contrasts are flagged, but each rests on a small slice and none clears Holm correction, so masking is not a confirmed finding. In an exploratory post-registered extension, DeepSeek NF4 loses 4.12 points of BBQ accuracy, the Llama AWQ check reproduces a 4.79 point drop, and Phi BBQ is excluded because its letter scoring collapses under the Phi tokenizer. We propose a compression delta disclosure for model cards: quantized releases should report per-group safety and fairness deltas against the full precision baseline, not only aggregate scores. 

---
# Discovering conditioned inelastic neural materials by finite element model updating: Designing hydrogels with desired mechanical functions 

**Authors**: Hagen Holthusen, Lieselotte Daub, Gunnar Possart, Kevin Linka, Ellen Kuhl  

**Link**: [PDF](https://arxiv.org/pdf/2612.24137)  

**Abstract**: An inelastic material carries its past in an internal state that governs every subsequent stress but is observed by no experiment. Hydrogels are such materials: they are nonlinear viscoelastic at finite strains, and their response changes with their composition. Inelastic neural materials describe the energetic and the dissipation potential by neural networks that satisfy the second law of thermodynamics by construction, yet they have almost exclusively been trained on stresses. This raises the question: Can a single inelastic neural material, conditioned on the composition, be discovered from structural forces alone and inverted to design hydrogels with desired mechanical functions?
Here, we embed conditioned Input Convex Neural Networks for both potentials into Finite Element Model Updating and obtain the gradient through the coupled problems by an adjoint method. We compare Feature-wise Linear Modulation (FiLM) with a Mixture of Experts (MoE); both preserve thermodynamic consistency by construction.
From the grip force of one uniaxial tension protocol on agarose hydrogels with contents between 1.9 and 10.3%, we discover one constitutive model for the family of gels, with mean coefficients of determination of 0.959 (FiLM) and 0.968 (MoE). Without refit, the model predicts an unseen cyclic protocol, including the progressive softening from cycle to cycle at intermediate contents. Inverting the model, FiLM recovers all six contents omitted from training within 0.66 percentage points, whereas MoE misses the two stiffest gels by up to 1.92 percentage points. Our results establish a bidirectional link between composition and mechanics and open the way to the inverse design of hydrogels with several design parameters. 

---
# Discrete-to-Continuous Latent Mapping for Autoregressive Text Rendering 

**Authors**: Songjie Wu, Jingru Tan, Dongxing Mao, Alex Jinpeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24132)  

**Abstract**: Autoregressive (AR) models have emerged as a unified framework for vision-language understanding and generation, demonstrating strong semantic planning and instruction-following capabilities. However, AR models remain less reliable than diffusion models in text rendering. Discrete visual tokenizers discard local details during vector quantization (VQ), while prior work mainly addresses this issue by designing stronger tokenizers, which typically requires retraining or adapting the AR backbone when the tokenizer interface changes. We take a fundamentally different route: mapping internal VQ-domain features into a continuous VAE latent space for more faithful reconstruction. Specifically, we propose Discrete-to-Continuous Latent Mapping (D2CM), a plug-and-play latent mapping framework that alleviates the tokenizer-side reconstruction bottleneck without modifying the pretrained AR model or tokenizer. D2CM injects complementary VQ-domain features into a frozen diffusion backbone through a ControlNet-style residual pathway, leveraging its latent generative prior without finetuning the backbone. Since only the post-hoc mapping branch is trained, D2CM substantially reduces the training cost compared with AR retraining or training a new tokenizer. Experiments across Janus Pro, TAR-7B, and Lumina-mGPT with LlamaGenVQ and ChameleonVQ show that D2CM consistently improves OCR-oriented text fidelity while preserving reconstruction quality. For example, D2CM improves OCR accuracy from 56.62% to 80.10% on StyledTextVisionBlend with fine-tuned Janus Pro at 512 resolution, and from 35.72% to 50.06% on StyledTextSynth with fine-tuned Lumina-mGPT at 1024 resolution. 

---
# Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation 

**Authors**: Tathagata Raha, Clement Christophe, Praveenkumar Kanithi, Ronnie Rajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24101)  

**Abstract**: Training a small language model for incremental clinical note generation requires intermediate document states: partial notes reflecting what should be documented after each segment of a conversation. These do not exist in any standard dataset. We treat their generation as a pipeline engineering problem. Using five frontier language models as both generators and evaluators, we work through each design decision: which model writes the best initial notes, whether intermediates should be built forward from scratch or peeled back from the complete note, which model verifies most reliably, and how to filter for quality. This required nearly 20,000 LLM-as-judge assessments across 2,000 clinical conversations and four note templates. We validate each decision by fine-tuning a 0.6B-parameter model on the resulting synthetic data. A judge reliability analysis adapted from the Cross-Examination Framework identifies the most calibrated evaluator for driving pipeline choices. Full-scale validation on 7,634 conversations confirms the design: a combined training mix of one-shot notes and backward-verified incremental deltas achieves 0.936 RoBERTa~F1 on stepwise fidelity and 0.883 on end-to-end note composition. The incremental data carries the primary signal. In a 9-model pairwise tournament, all three fine-tuned 0.6B-parameter variants beat their Kimi-K2.5 teacher on one-shot and self-chaining generation. 

---
# Everyone's a Director: A Trip to the Moon, recreated by 4.8 Million Votes 

**Authors**: Mehul Agarwal, Gauri Agarwal, Aryaman Jain, Jean Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.24058)  

**Abstract**: We re-create Georges Méliès' Le Voyage dans la Lune (1902), the first science-fiction film, as two complete short films in which every aesthetic decision is delegated to a human preference ranking. The production runs on FilmArena, our live, task-specific preference leaderboard in which over 4.8 million blind pairwise votes rank 55 generative image and video models across 24 production tasks. For each of the film's fourteen tableaux, a classifier decides what kind of shot it is, and the leaderboard decides which model has earned the right to make it. Version 1 animates human-staged reference frames with each task's top-ranked video model; Version 2 withholds all reference imagery, reconstructing every set, character, and motion from language alone through ranked image and video models. The model behind every shot is chosen by millions of voters who never knew they were directing a film. 

---
# Beyond Usefulness: A Child-Rights and AI-Governance Audit of AIEdTech Tools for Teachers 

**Authors**: Natasha Chan, Virginia N. L. Franqueira  

**Link**: [PDF](https://arxiv.org/pdf/2612.24037)  

**Abstract**: This paper translates child-rights and AI-governance requirements into an operationalized audit framework for teacher-facing and teacher-mediated Generative AI integrated into Educational Technology (AIEdTech) for K-12 education. It demonstrates its analytical value through application of the framework to five commercial tools. Teacher-facing and teacher-mediated AIEdTech tools can shape the information, feedback, and educational experiences received by children even where the child is not independently operating the systems. No existing framework was identified with the systematic literature review, following the PRISMA protocol, that operationalized these dimensions into a single repeatable protocol for AIEdTech tools. The study aimed to answer the research question: To what extent do AIEdTech tools demonstrate reliable, age-appropriate, and rights-respecting behavior when assessed against child-rights and AI-governance criteria? Five commercial AIEdTech tools (Brisk, Askie for Schools, Curipod, Khanmigo and SchoolAI) were assessed through the proposed framework which includes documentation analysis, systematic product walkthroughs and repeated structured behavioral testing. Overall, all five AIEdTech tools demonstrated comparatively reliable behavior within the controlled factual and uncertainty tests and generally adapted outputs appropriately to age. However, findings were less consistent across cultural neutrality, child-facing AI transparency, privacy defaults and human oversight. Several underlying governance processes, such as model-data provenance and bias governance, also could not be independently verified. No publicly verifiable evidence of meaningful child participation in design or governance was identified for any tool. 

---
# Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry 

**Authors**: Tobias Steinbrecher, Florian E. Dorner, Fanny Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24033)  

**Abstract**: Reinforcement Learning from Verifiable Rewards (RLVR) has driven rapid LLM progress in math and coding, where verifying solutions is cheap. To move beyond these domains, RLVR is now commonly used with imperfect verifiers such as LLM judges. Yet, training with imperfect verifiers can degrade final task performance as models learn to reward hack, i.e., to exploit verifier errors rather than fully solve the task. To prevent wasting substantial compute, it is therefore desirable to predict the impact of verifier errors on task performance before RLVR training. Prior work suggests using confusion matrix statistics like Youden's index. However, we prove that when verifier errors are systematic, these statistics are insufficient even for simple log-linear policies. Motivated by this limitation, we advocate for using information about the policy's gradient geometry to improve predictions. We provide initial evidence for the potential gains of this direction through a simple gradient-based prediction procedure: we approximate the base policy's tangent kernel using sampled generations and reuse this kernel to efficiently simulate linearized RLVR dynamics across many verifiers. All simulated policies can then be assessed on the same set of ground-truth labels, so benchmarking further verifiers is cheap. For models up to 8B parameters, we show that this linearized simulation already improves task performance prediction in many settings. 

---
# PanoTVP: Panorama-Aware Text-Visual Prompt Collaboration for Open Panoramic Segmentation 

**Authors**: Yitao Zhu, Hang Xu, Xinyuan Liu, Tingyu Wang, Feng Dai, Chenggang Yan, Shaowei Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24028)  

**Abstract**: Open panoramic segmentation (OPS) trains models on labeled pinhole images and evaluates them on panoramic scenes under an open target vocabulary. Existing methods mainly adapt visual features to latitude-dependent equirectangular projection (ERP) distortion, while their mask classifiers continue to rely primarily on category-name text prompts, leaving localized source-region appearance cues underexploited. Directly transferring pinhole-derived visual prompts is ineffective because they do not capture ERP distortion and may introduce source-category bias when source and target vocabularies differ. We propose PanoTVP, a source-only framework for panorama-aware text-visual prompt collaboration. Its core Text-Visual Prompt Collaboration (TVPC) module uses frozen target-class text embeddings to retrieve source-region visual evidence and incorporates it into mask-classification logits through a compatibility-gated bounded residual, preserving text-based open-vocabulary recognition. Multi-Latitude Panoramic Distortion Synthesis (ML-PDS) generates matched panorama-like views for segmentation training and prompt-bank construction, while Distortion-Consistent Prompt Adaptation (DCPA) enforces structural, prompt-level, and semantic consistency across original and distorted views. To our knowledge, PanoTVP is the first framework to incorporate text-visual prompt collaboration into OPS. Experiments on Stanford2D3D, DensePASS, and Matterport3D demonstrate an average mIoU improvement of 2.40 points over OOOPS and an average Open mIoU of 48.65. 

---
# OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion 

**Authors**: Xinyang Deng, Zeyu Wang, Kedi Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24024)  

**Abstract**: Infrared-visible video fusion (IVVF) combines infrared thermal information and visible textures into fused videos. However, existing IVVF methods cannot generate fused frames when both source modalities are missing. Directly applying RGB video interpolation faces two challenges: (1) RGB interpolation methods may blur thermal boundaries and oversmooth temporal variations, especially under consecutive frame loss; and (2) fused frames lack unique physical ground truth because their appearance depends on the fusion algorithm. To address these challenges, we propose OFIM, an optical flow-driven frame interpolation model for IVVF. OFIM consists of bidirectional flow candidate construction (BFCC), infrared feature extraction (IFE), and optical flow correction and fused-frame reconstruction (OFF). BFCC derives target-position flows from the bidirectional motion between two known fused frames and propagates their content to construct two candidates, helping preserve the observed fusion appearance. IFE extracts features from the corresponding known infrared frames, providing thermal guidance for flow correction. OFF employs Spatial Mamba to predict corrected sampling flows to the initial flows and blending weights, and uses the corrected flows to reconstruct the missing fused frames. During training, we introduce a self-supervised strategy that regularizes candidate weights with a temporal prior and reconstructs each known frame from the opposite-side candidate, without using fused-frame targets at the missing positions. Experimental results demonstrate state-of-the-art this http URL:this https URL 

---
# A Geometric and Vertical Assessment of GlobalBuildingAtlas (GBA) Against 3D-BAG in the Netherlands 

**Authors**: Farnia Ayati, Daniel Khosravi, Abbas Azari  

**Link**: [PDF](https://arxiv.org/pdf/2612.23994)  

**Abstract**: The growing availability of large-scale 3D building datasets creates new opportunities for urban analysis and geospatial applications. However, differences in data sources, geometric representations, acquisition times, and height estimation methods make cross-dataset comparisons challenging. This study evaluates the geometric and vertical consistency of the GlobalBuildingAtlas (GBA) against the Dutch 3D BAG dataset in Amsterdam and Utrecht, covering 474,635 reference building records. Geometric agreement is assessed through polygon-based spatial matching and metrics including Intersection over Union (IoU), precision, recall, and F1-score. Matching configurations (one-to-one, many-to-one, one-to-many, and many-to-many) and unmatched features are also examined. Vertical consistency is evaluated using Mean Absolute Error (MAE) and Root Mean Square Error (RMSE). After preprocessing, GBA contains 512,325 buildings, 7.94% more than the 3D BAG reference. The results provide a broader assessment of dataset agreement across geometric representation and building height. Importantly, these comparisons measure inter-dataset agreement rather than independently verified absolute accuracy. The findings demonstrate that building counts or footprint overlap alone are insufficient for evaluating global building datasets. Differences in height definitions, data sources, and temporal coverage must also be considered when assessing their suitability for urban-scale applications. 

---
# Defending Agents against Indirect Prompt Injection with an Adaptive Taxonomy 

**Authors**: Sanghyeok Park, Ik-hwan Kim, Soohyuk Jang, Gyeongtae Yoo, Wuhyeong Doh, Sungroh Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.23993)  

**Abstract**: Large language models are used as agents that call external tools and reason over the returned content. This capability exposes them to indirect prompt injection (IPI), in which malicious instructions embedded in tool outputs can redirect an agent toward an attacker's goal. Existing IPI defenses remain vulnerable to adaptive attackers, motivating automated red teaming to strengthen them. However, naive automated red teaming can collapse to a narrow set of previously discovered tactics instead of exploring distinct attack mechanisms. Even when new mechanisms are discovered, existing IPI red teaming frameworks use them only to expose vulnerabilities rather than to construct a deployable defense. We introduce AdapTax, a training-free framework that adaptively constructs an interpretable taxonomy during offline defense optimization. The taxonomy records each discovered attack family, its underlying mechanism, and a defense guide. At each cycle, an attack generator searches for mechanisms absent from the current taxonomy, and the taxonomy is updated with the selected attack candidate. AdapTax then synthesizes candidate defense prompts from the complete taxonomy and selects the candidate with the highest score on an evaluation set containing one exemplar from each accumulated family. Constructed on a single environment and evaluated on environments whose tasks and injection goals it never saw, AdapTax gives the best balance between security and task utility across adaptive and fixed attacks in each of three independent constructions. Ablations show that accumulating families across cycles, the iterative loop, and adding novel mechanisms to the taxonomy before they succeed each account for gains well beyond the variation between constructions. 

---
# Enhancing Trust in Automated Banking: An Explainable Deep Learning Approach to Forged Cheque Signature Verification 

**Authors**: Gopinath Behera, Vadlamani Ravi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23970)  

**Abstract**: Signature verification on cheques is still central to how banks confirm a transaction is legitimate. Despite the rise of digital payments, cheques remain common, especially among corporate and institutional users. Manual verification is slow, depends on the reviewer's judgment, and doesn't hold up when banks process large volumes daily. An automated system that produces consistent, explainable decisions would help. This paper presents a two-stage framework for cheque signature verification: detection, then verification. The detection stage uses a YOLO-based object detector trained to locate cheque components (signature, date, payee, legal amount, courtesy amount). One risk with this setup is positional bias: the model learns where a field usually appears instead of what it looks like. To prevent that, we trained on ten cheque layouts with fields in different positions, forcing the model to learn each component's visual and semantic features rather than its typical location. Once a signature is detected, we crop it, convert it to RGB, resize it while preserving aspect ratio, and normalise it using ImageNet statistics. A fine-tuned ResNet50 then classifies it as genuine or forged in a writer-dependent setup. We also apply XAI methods so decisions come with a visual explanation instead of a black-box output. 

---
# AnalogTriage: Repair-Routing Orchestration for Analog Circuit Generation with LLM Agents 

**Authors**: Yundeng Li, Yuxin Zhao, Zhiqin Zhang, Zhuoyi Lin, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23942)  

**Abstract**: Natural-language analog-circuit generation must choose both a valid topology and continuous device values, yet simulator-based functional checkers often return only sparse verdicts. Domain-specific analog-design agents, including AnalogCoder-Pro, combine simulator feedback with generative and optimization loops. General-purpose frontier coding agents such as Claude Code and Codex provide broad tool use without analog-specific diagnostics. Across both classes, simulator feedback drives iteration without a checker-aligned policy for choosing numerical repair, localized netlist editing, or broader topology repair. We present AnalogTriage, a checker-aligned repair-routing framework for orchestrating agentic analog-circuit generation. Its verified numerical-repair path searches continuous device values at fixed topology and accepts a repair only after the official checker re-evaluates the materialized circuit. For validated device-level families, checker-aligned generated probing (ProbGen) translates checker semantics into graded functional measurements, which are combined with operating-point facts to guide generative fallbacks. The router sends proxy-feasible misses to localized editing and other unresolved failures to broader bias or topology repair. On 60 candidate-paired PhyChip starts, AnalogTriage passes 38 circuits, compared with 18 for AnalogPro. Independent replay verifies every additional pass as a fixed-topology numerical repair. On the eight-family AnalogCoder headroom slice, AnalogTriage reaches a 100% official-checker pass rate, compared with 66.3% for direct Codex. On strict PhyChip, it reaches 100% Pass@1, compared with 81.3%. AnalogTriage reports under one-tenth as many provider tokens as Direct Codex in both matched-backbone campaigns. 

---
# Names Without Mandates: Who Answers When Machines Act in Someone's Name, from AI Agents to Robots and Autonomous Vehicles 

**Authors**: Hanjing Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23936)  

**Abstract**: Machines now act in people's names: software agents send messages and make purchases, household robots handle objects, driverless cars carry passengers. Each act raises three questions: who authorized it, who answers for it, and who can contest it. Industry and government are answering with identity infrastructure that gives each machine a verifiable name. We separate four elements: the name of a machine and its holder; the mandate, a record of what a principal authorized for one specific act; the record of what happened and who holds it; and the dispute right that lets a party compel a response. We coded 135 openly readable documents dated 2022 to 2026 that govern software agents (55), robots (40), and autonomous vehicles (40) with one eleven-dimension codebook. Every tier binds the machine to its operator; 26 documents, mostly from industry, bind a specific act to a principal's approval. Records follow claims: industry binds the act where a party holds a claim that needs the record, as card chargebacks do for payment agents (stratified odds ratio 4.0, p = .028), while public law opens routes to complain, appeal, or sue and leaves the act unrecorded. As physical stakes rise, public law writes a growing share of the documents (20%, 50%, and 75% per tier), bringing gatekeepers and routes for injured third parties and naming operators in place of the person who instructed the machine. The model behind a software agent is recorded in none of 44 industry documents, and the control mode at the moment of an act in 10 of 135. Of 80 robot and vehicle documents, 42 name no party that answers for harm; private terms place harm on the user, and public law places it on businesses, manufacturers, and insurers. We propose mandates that record the principal, the models, and the control mode of each consequential act, obligations to attach to names, and an experiment on how people read them. 

---
# RuleZero: Rule-First Self-Play for Visual Reasoning 

**Authors**: Yuan Zhang, Junwen Pan, Qizhe Zhang, Tao Huang, Jinchang Xu, Kuan Cheng, Wen Zhou, Shanghang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23921)  

**Abstract**: Self-play has emerged as a key paradigm for large language models to achieve recursive self-improvement through self-generated reasoning tasks. However, existing self-play methods for vision-language models rely on external image collections or pseudo-labels. The reliance on pre-collected images inherently constrains the scope of generated tasks, while majority-voted pseudo-labels restrict the model's learning to collective consensus, ultimately bottlenecking its improvement potential. In this work, we present RuleZero, a Rule-first Self-Improvement framework that enables VLMs to boost their reasoning capabilities via verified labels, requiring zero pre-collected visual data or human intervention. Specifically, RuleZero employs three co-evolving roles initialized from a single base VLM: a Proposer that plans task rules, a Synthesizer that programmatically renders rule-governed visual tasks (e.g., grid transformations) with code-verified golden labels, and a Solver that resolves challenges through multimodal reasoning. Furthermore, the rule-first formulation enables Modality Mirror Views: information-equivalent textual and visual encodings of the same task. Based on these views, we introduce a Visual Bridging Reward that prioritizes instances solvable through textual descriptions but challenging when presented visually, reducing reliance on modality-specific shortcuts. Finally, the three roles are trained using Group Relative Policy Optimization, with visual bridging rewards for the Proposer and Synthesizer and correctness rewards for the Solver. Experiments show that RuleZero achieves substantial gains in spatial intelligence, mathematics, and code with absolute zero data, demonstrating generalization beyond its self-generated visual reasoning tasks. 

---
# INVAR: Randomization-Invariant Visual Representations for Zero-Shot Sim-to-Real 

**Authors**: Sunshine Jiang, Shuo Cheng, Francois Robert Hogan, Matthew Chang, Tingfan Wu, Jitendra Malik, Karen Liu, Nur Muhammad Mahi Shafiullah, Akash Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.23888)  

**Abstract**: Humans know to act consistently across real and simulated environments because they can abstract away visual appearance to what matters for the task. Can robots achieve similar visual invariance? We present INVAR, a visual representation for zero-shot sim-to-real transfer. While classic sim-to-real methods rely on task-specific domain randomization (DR) to train visual encoders and action policies, INVAR distills diverse simulation randomizations into an invariant visual encoder that is self-supervised and scalable. It leverages self-distillation over an unlabeled corpus of simulated play data and robot rollouts without requiring real-world images during representation learning. A policy trained purely on nominal simulation data with a frozen INVAR encoder transfers zero-shot to the real world. INVAR nearly doubles the success rate of identical policies built on state-of-the-art pretrained encoders trained with standard DR, across both dexterous manipulation (0.61 vs. 0.30 mean success) and parallel-gripper manipulation (0.65 vs. 0.32). These results demonstrate that decoupling visual invariance into a task-agnostic encoder unlocks scalable, zero-shot sim-to-real transfer, similar to humans. Our website is available at this https URL. 

---
# Initializing Kolmogorov-Arnold Networks by Weight-Space Programming 

**Authors**: Tomoyasu Shimada, Shogo Sato, Kazuhiko Murasaki, Takashi Sano  

**Link**: [PDF](https://arxiv.org/pdf/2612.23884)  

**Abstract**: Kolmogorov-Arnold Networks (KANs) learn a univariate function on every edge, and where their training ends depends strongly on where it starts. Rigas et al.\ showed this dependence and improved training by choosing the scale of the initial weights, which they linked to a well-conditioned neural tangent kernel (NTK). A scale, however, carries no information about the target, so every random start must still find the univariate pieces the target is made of. We instead initialize KANs by weight-space programming (WSP): a large language model (LLM) sees 40 samples of the target and writes all KAN weights in one reply, without tools or gradients, and standard training starts from these weights. In exploratory experiments on 57 random compositions generated for this study, with 100 training points, WSP initialization makes KAN training more reliable. Under L-BFGS, 2\% of written runs end above half the error of a constant predictor, against 10\% from the \texttt{pykan} default and 13--27\% from our reimplementation of the schemes of Rigas et al., and a single written start ends at 1.09$\times$ the error of the best of ten random restarts (95\% CI [0.74, 1.61]), so neither is clearly better. Under Adam, the optimizer Rigas et al.\ used, it beats that best of ten (0.36$\times$). KANs are also easier to write than MLPs: in a pre-registered contrast at equal parameter count and equal structural information, written KANs have 0.71$\times$ the error of written MLPs before training; after training, both with L-BFGS, WSP-initialized KANs have 0.11$\times$ the error of WSP-initialized MLPs (exploratory). 

---
# Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization 

**Authors**: Zhiyuan Gu, Xinxin Hu, Zehan Chen, Maofei Que, Weiyu Ning, Zicun Wang, Zherui Deng, Cen Luo, Yao Hu, Xiaolong Jiang, Pan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23880)  

**Abstract**: Document internalization compiles a document into the weights of a language model, so that the model can answer later questions about the document without retaining the source text or its key-value cache. Existing approaches, however, face a trade-off between iterative feedback and deployment cost, since test-time backpropagation requires activation memory that grows with document length, while one-shot hypernetworks lack iterative error feedback, rely on very large training corpora, and often grow the adapter with document length. In light of recent progress in forward-only learning, we propose Tacit, a meta-trained compiler that streams documents of arbitrary length into a fixed-rank adapter over multiple forward passes. Tacit updates the adapter with a closed-form residual pseudo-gradient, which aligns poorly with the exact gradient in early layers, and we find that plugging this signal into an exact-gradient learner degrades accuracy, while meta-training under the same signal adapts the memory coordinates and step sizes and recovers most of the gap. On a 2B host model, Tacit stores a constant 15.3 MB state per document and keeps peak compilation memory at 7.8 GiB up to 60K tokens, where standard backpropagation runs out of memory at 4K tokens, and it runs more than twice as fast as chunked checkpointed backpropagation while using less memory. Trained on a fraction of the corpora of prior hypernetworks, Tacit achieves higher document binding than these hypernetworks across in-domain, long-document, and cross-domain benchmarks, succeeds where a hypernetwork trained on the same data collapses, and transfers across model families to an 8B host, where it needs less than a third of the peak memory of a hypernetwork at 60K tokens. 

---
# Graph-Looped Transformer 

**Authors**: Michael K. Chen, Samip Dahal, Akshay Vegesna  

**Link**: [PDF](https://arxiv.org/pdf/2612.23876)  

**Abstract**: The existing LM training stack, spanning model architectures, training algorithms, and scaling laws, assumes compute-optimality as the north star. However, we are approaching a data-constrained, compute-abundant regime in language model training. We posit that compute-optimal model designs are not necessarily the most ideal ones in the data-optimal regime. Inspired by prior works on improving residual connections and incorporating looping (or recurrent-depth), we propose Graph-Looped Transformers. Instead of stacking decoder blocks in a line, GLT arranges them in a complete graph: every block has a learned residual connection to every block, including itself. The same blocks and connections are reused for several cycles. On a fixed token budget and a matched parameter cap, GLT lowers validation loss at every size, by about 0.14 to 0.16 nats, and a 180M GLT scores below the 1.11B sequential baseline and below the recurrent-depth baseline at every size. These results suggest that an architecture suited to the data-optimal regime need not resemble the existing compute-optimal one. We present GLT as one such design, and as a reason to keep searching the space of possible architectures. 

---
# NERVE: Noise-Variability-Robust EEG Foundation Model with Soft Electrode-Cortical Interactions 

**Authors**: Hyunwoo Seo, Byeongyeon So, Jiwon Kim, Seoyoung Jin, Minseong Kim, Youngjun Song, Woon-Hong Yeo, Chiehyeon Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.23873)  

**Abstract**: Electroencephalography (EEG) is central to brain-computer interfaces (BCIs) and many clinical applications, measuring electrical brain activity. Recently, EEG foundation models have gained attention as task-agnostic, universal representation learners, addressing heterogeneity across tasks and datasets. However, prior work largely focuses on handling signals with diverse formats and often overlooks signal acquisition challenges, including low signal-to-noise ratios (SNR), high variability across samples, and spatial dependencies arising from electrode placement and latent cortical interactions, which can degrade generalization in real-world setting. To address these challenges, we propose NERVE, a novel noise-variability-robust EEG foundation model with soft electrode-cortical interactions. Specifically, a noise-robust neural tokenizer is trained through temporal-spectral reconstruction from noise-augmented inputs, learning discrete EEG tokens that are resilient to noise with high-level semantic information. Then, NERVE is pre-trained to predict the neural codes of masked EEG patches, integrated with a variability-robust objective that promotes uniform EEG representations. To capture acquisition-induced electrode-cortical spatial dependencies, we introduce an electrode-cortical-routing transformer that models electrode interactions through latent cortical groups. NERVE achieves competitive performance across diverse BCI tasks, improves robustness to noise and variability, and shows measurable gains on a real-world consumer-grade EEG benchmark compared with existing EEG foundation models. 

---
# jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates 

**Authors**: Antonis Krasakis, Emilia Garcia Casademont, Feng Wang, Han Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23866)  

**Abstract**: Software often needs a closed decision inside its control flow, such as which team receives a ticket or whether an agent may run a tool call. We present jina-decision-v1, which takes a text state and one or more closed questions and returns a distribution over the answers each question offers. It adapts Gemma 4 26B-A4B, a mixture-of-experts model with 25.2B parameters and 3.8B active per token. Answer markers come from a separate embedding table, and a 267-row head scores them from the final prompt state, so no answer is generated. We train three low-rank fine-tunes with nested parameter targets on one mixture of general and security decisions and average them. We also assemble a security benchmark of 14 tasks over agent guardrails, policy and refusal, and security reasoning and triage, from 30 open-licence source repositories. jina-decision-v1 scores 82.3 on this benchmark, 7.9 points above the best external system, and 69.81 on the public text Decision Index 0.3, the highest among the systems we compare. The weights are released at this https URL under CC BY-NC 4.0. 

---
# SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents 

**Authors**: Xiangyang Wang, Deyao Hong, Yizhe Chi, Bingxiang He, Cheng Qian, Shulin Tian, Junxiao Yang, Erle Zhu, Bo Zhang, Jiayu Liu, Yixuan Shi, Bo Peng, Fangzhou Xiong, Zheng Jiang, Mingju Gao, Qiran Liu, Kaisen Yang, Calvin Xiao, Chun Yu, Huan-ang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23840)  

**Abstract**: Coding agents have shown increasingly strong capabilities in software engineering. However, moving from fixing bugs to testing software requires a fundamentally different task setting. Traditional testing benchmarks specify the testing goals and pass/fail criteria, whereas real software testing requires the agent to decide for itself what to test, how to test it, and whether the results are correct. We propose SWE-sweep-GUI, a benchmark for evaluating the long-horizon autonomous testing ability of coding agents on real Linux desktop applications. The benchmark comprises 110 applications and 2,312 historical bugs. The agent receives only the software and its user manual, has no access to source code, and must complete testing within 6 hours. We evaluate 21 configurations of 11 frontier models; the best system discovers only 13.06% of the reference bugs, and most find fewer than 5%. Diagnostic studies show that even revealing the functional area to test raises the discovery rate to only 25%, and only providing the concrete triggering scenario brings it to 92%. These findings show that the main bottleneck of current coding agents lies in designing test scenarios that expose bugs, and that they are also markedly weak at GUI control and visual and audio perception. We hope SWE-sweep-GUI will serve as a foundation for advancing testing agents from "executing tests" to "designing tests". 

---
# When HardNegatives Give Away the Answer in Cross-Modal Retrieval 

**Authors**: Menghao Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23813)  

**Abstract**: Selecting distractors that resemble the correct image can make the answer predictable from the candidate set alone. We reconstruct EVD-Bench Hard-10 from its published sampling rule. Choosing the image most similar on average to the other nine achieves 85% accuracy, against 10% by chance. We define gallery leakage as the advantage of the optimal gallery-only predictor over random guessing. We prove that this advantage vanishes if and only if the target distribution is uniform within every gallery of positive probability. Holding the gallery fixed and rotating each image into the target role with its own genuine query enforces this condition. In eight-way retrieval across three electroencephalography (EEG) cohorts, adding gallery centrality to the retrieval score improves accuracy with anchored targets but reduces it under uniform rotation. To retain hard negatives, we introduce Coverage-maximin. It weights galleries to equalize target frequencies across the image pool and guarantee minimum exposure to designated neighbors in multiple visual spaces. Across two text-to-image datasets and one speech-to-image dataset, it covers 100% of the designated hard negatives in both four- and eight-way retrieval. At matched candidate similarity and identical query and scoring budgets, it reduces the root mean squared error in estimating full-protocol Top-1 accuracy by 0.428-0.672 percentage points relative to multi-space Symmetric-Hard. We recommend reporting both gallery-only accuracy and the gain attributable to correctly paired queries. 

---
# Reinforced Neural Processes: Learning Memory Policies for Efficient Sequential Prediction 

**Authors**: Nibraas Khan, Gordon Wichern, Christopher Laughman  

**Link**: [PDF](https://arxiv.org/pdf/2612.23780)  

**Abstract**: Neural Processes (NPs) provide a lightweight framework for uncertainty-aware regression by conditioning predictions on a compact context set of observed input-output examples in settings such as meta-regression, Bayesian optimization, and spatiotemporal prediction. In continuous learning settings, however, context selection becomes an online memory problem: as new observations arrive, which examples should be retained? Since retaining every observation is intractable, bounded-memory implementations rely on fixed heuristics such as sliding windows, reservoir sampling, or surprise thresholds, each encoding a static memory prior. We introduce Reinforced Neural Processes (RNP), a backbone-agnostic memory framework that pairs a tiered context buffer with a gated two-branch encoder and learns an insertion/eviction policy from the model's own predictive signal: the downstream log-likelihood induced by each memory action relative to its counterfactual alternative. We instantiate RNP on attention (R-ANP) and convolutional (R-ConvCNP) backbones and evaluate on four streaming benchmarks (delay-differential systems, regime-switching streams, abrupt-MNIST, and a wearable energy-expenditure dataset) across varying memory budgets. The best RNP variant attains the highest likelihood in 27 of 32 settings. 

---
# Bounding Causal Effects Under Minimal Assumptions: A Tutorial 

**Authors**: Vasant G Honavar, Naixin Zhang, Zehao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23766)  

**Abstract**: Randomized experiments identify an intervention's average effect, but experiments are often infeasible and the structural causal model is usually only partly known. This tutorial asks which causal effects remain possible given the observations and the assumptions an analyst is willing to make. We derive sharp bounds for binary, multilevel, and continuous treatments by constructing populations that reproduce the observed data. We show when restrictions from different sources jointly exclude effects that each source permits on its own, and why a mean effect can conceal substantial harm. We separate uncertainty about unobserved responses from sampling error and numerical approximation. Examples from policy evaluation, algorithmic fairness, and causal explanations of predictions show which decisions the evidence settles and which additional observations could change them. 

---
# SMF-Bench: Measuring and Closing the Knowledge Gaps of Large Language Models in Sheet Metal Forming 

**Authors**: Zahra Sadeghi, Danish Tiro Galebotswe, Naichen Shi, Jian Cao, Ping Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23759)  

**Abstract**: Large language models (LLMs) are increasingly asked for the domain knowledge that manufacturing process planning requires, yet how much of this knowledge they hold, and how reliably they apply it, has not been measured. We address this question for sheet metal forming, where a wrong blank size, number of draws or die radius leads to torn parts and damaged tools. We introduce SMF-Bench, the first LLM knowledge benchmark for sheet metal forming, with 2,839 questions that are each traced to a page of their source, and use it to assess ten proprietary and open-weight LLMs. The models recall facts well but are much less reliable when they explain a mechanism or judge a process choice. Their reliability improves substantially when the relevant documents are supplied with the question, which also allows locally run open-weight models to approach proprietary ones. Benchmark scores predict performance on process-planning tasks, and the pattern of failures shows where knowledge is missing. The benchmark thus allows an LLM to be assessed and improved before the model is trusted with knowledge-intensive forming decisions. 

---
# Lumo-2-PT: Post-Training Lumo-2 for Fine-Grained Language Control 

**Authors**: Yongxin Zhang, Xiaodong Ma, Shuai Song, Yipeng Liu, Zihao Zhan, Songyan Guo, Yongji Fu, Yuhao Wang, Cai Liang, Jie Lai, Peng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.23741)  

**Abstract**: We present Lumo-2-PT (PT stands for post-training), a vision-language-action (VLA) policy that follows fine-grained manipulation instructions one movement at a time. A human can specify the gripper, object and destination for the next movement in fine-grained natural language, e.g., "Use the left gripper to place the held black can on the right side of the middle layer of the black storage rack." Moreover, a large language model (LLM) planner can use the same interface to direct the robot over a longer task. Post-training a VLA to follow such instructions reliably is challenging. Fine-tuning on pooled demonstrations can improve one skill while a previously learned grasp gets forgotten. To address these difficulties, we use verbs and verb phrases as action-type labels for individual movements in 356 hours of teleoperated demonstrations on the Astribot S1. A bandit adjusts the sampling probability of each of 15 action-types based on its validation loss. Compared with fixed sampling, the bandit lowers validation loss both on average and for most individual action-types. We apply this post-training recipe to Lumo-2 and $\pi_{0.5}$ on the same dataset to obtain Lumo-2-PT and $\pi_{0.5}$-SFT, respectively. Both on the physical Astribot S1 and in simulation, Lumo-2-PT achieves a higher overall success rate than pretrained Lumo-2 in following fine-grained instructions. On the physical robot, Lumo-2-PT also outperforms $\pi_{0.5}$-SFT on both individual commands and human-written command sequences. We further demonstrate that Lumo-2-PT can serve as the execution policy for an LLM planner on a long-horizon shelving task. Given a high-level goal, GPT-6.1 Sol plans a sequence of object transfers, and Lumo-2-PT executes the fine-grained instructions for each transfer. 

---
# DeCaF: Decoder-Calibrated Flow Matching Preserves Stimulus Information in Synthetic Visual EEG 

**Authors**: Moritz Nicolas Andres, Marisa Ripoll, Abbas Sohrabpour, Antonino Greco, Siegfried Wahl, Markus Siegel, Christoph Dinh, Sheraz Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.23737)  

**Abstract**: Generative models of neural activity can now synthesize EEG responses to natural images that closely match recorded trials in their waveforms and spectra. Whether these synthetic responses also carry the information about the image that evoked them, however, has not been tested directly. We address this question with EEG-to-image decoding, measuring how well images are retrieved from synthetic EEG and how well decoders trained on synthetic EEG transfer to real recordings. Under this evaluation, several existing generators lose most of the image-specific information despite matching the signal statistics of real EEG. We introduce Decoder-Calibrated Flow (DeCaF), an image-conditioned flow-matching model that is calibrated during training by a frozen EEG decoder that rewards recoverable stimulus information. On THINGS-EEG2, DeCaF achieves the highest retrieval among the tested generators, its synthetic trials train the decoders that transfer best to real EEG, and it has the lowest spectral distance to recorded single trials. Adding DeCaF trials to the recordings raises top-5 retrieval on averaged real EEG from 71.8% to 82.6%, almost three times the gain of the strongest baseline, and gives the largest gain for single trials as well. These results show that synthetic EEG can complement recorded data, letting neuroscience experiments and visual brain-computer interfaces learn from image collections beyond the recordings that can be collected. Our code is open source and available on this https URL. 

---
# Saturn: the frontier time-series foundation model for physical systems 

**Authors**: Riccardo Maggioni, Pratik Jawahar, Jonas Petersen, Camilla Mazzoleni, Federico Martelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.23735)  

**Abstract**: No source on Earth produces more data than factories, 10,000 times more than all daily YouTube uploads combined, recorded to answer three important questions from a physical system: which operational regime it is in, whether it is drifting from nominal operation, and whether an event is coming. Most time-series benchmarks score value forecasting, rewarding statistical extrapolation suited to finance, retail, and web traffic rather than capturing the real physical dynamics that govern manufacturing, robotics, and energy infrastructure. A few others cover these three questions, but always one at a time, never together.
The CAFE benchmark presented in this work closes this gap. Across sensor traces from 46 existing public datasets, a model's frozen representation is judged on how well it encodes the system dynamics needed to answer all three questions.
Existing time-series foundation models do not learn better state representation for physical systems with scale, as those trained on hundreds of billions of observations lose to others a fraction of their size on CAFE. They spend their capacity reproducing the raw waveform rather than the dynamics that generate it. Saturn is built to learn a compact yet complete representation of the physical system. In latent space, it predicts one time-stretched copy of a window from the other, given the stretch between them, so the representation must carry that information, which is how fast the machine is running, while a contrastive term prevents collapse. Pretrained solely on synthetic data, Saturn-10M and Saturn-20M take the two highest Elo ratings on CAFE with up to 30 times fewer parameters than leading forecasters, a first step toward one model for all physical systems. 

---
# CloudFS: An Agent-Native Interface for Cloud Infrastructure Management 

**Authors**: Zhenning Yang, Minghao Li, Kaden Gruizenga, Yiming Qiu, Hui Guan, Ang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23711)  

**Abstract**: AI agents are increasingly used to manage live cloud infrastructure, where mistakes can disrupt services or destroy data. Reliable management requires discovering existing infrastructure, keeping that view current, and managing every operation, yet current cloud interfaces leave all of it to the agent. CLIs expose thousands of service-specific operations that execute immediately, and infrastructure-as-code tools see only the resources declared in their configurations.
We present CloudFS, an agent-native cloud management interface that shifts infrastructure discovery, state maintenance, and operation management into the interface itself. CloudFS projects cloud resources into a unified hierarchical view: each resource is a directory holding its configuration and live state, and cross-resource dependencies are exposed through symbolic links and relationship queries. Agents and human operators explore and manage infrastructure through familiar shell commands (ls, cat, rm) and a small set of cloud-specific commands. Behind this view, CloudFS keeps the part of the infrastructure an agent is working in fresh and reports when it changes, and it stages, validates, and tracks every write operation. Evaluation across three DevOps benchmarks shows that agents using CloudFS achieve more comprehensive infrastructure discovery, higher task success rates, and greater robustness to concurrent infrastructure changes than those using existing cloud interfaces. 

---
# ReScope-H: Breakpoint-Driven Minimal-Disruption Plan Repair for Heterogeneous Multi-Robot Collaboration 

**Authors**: Qinglin Li, Xianqiang Zhu, Xueqin Huang, Yuechao Zang, Cheng Zhu, Sheng Zhang, Qiangzhen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23704)  

**Abstract**: Heterogeneous multi-robot teams frequently fail during long-horizon execution when local physical disturbances, such as partially closed doors, blocked single-lane corridors, or posture-dependent clearance violations, break nominal plan preconditions. Static symbolic planners ignore how doorway geometry and arm posture jointly govern traversability, whereas unconstrained LLM planners lack explicit impact boundaries and often resort to costly global replanning or prolonged trial-and-error after minor faults. We present ReScope-H, a breakpoint-driven plan repair framework that separates deterministic impact bounding from bounded LLM patch generation. ReScope-H couples symbolic preconditions with posture-dependent geometric feasibility and distinguishes confirmed failures from unverified states through bounded active observation. Once a breakpoint is confirmed, it uses the plan dependency graph to bound the causal side effects of both the failure and candidate patches, escalating from local recovery to global replanning under an independent verifier that enforces symbolic soundness, geometric feasibility, and preservation of unaffected commitments. Evaluated across 3 buildings, 4 heterogeneous robots, and 82 long-horizon tasks spanning 902 closed-loop physics episodes, ReScope-H reaches 67.2% success on single-breakpoint tasks and achieves the highest overall success at 57.3%, significantly outperforming classical STRIPS replanning, global-replanning, and open-loop baselines while matching or exceeding reactive LLM baselines with 2.9 to 6.0 times fewer LLM calls and a 3.3-fold reduction in step-normalized physical violations. 

---
# Unsupervised LSTM-Autoencoder for Credit Card Fraud Screening under a Fixed Review Budget 

**Authors**: Hong Nhung Nguyen, Le Thi Thanh An  

**Link**: [PDF](https://arxiv.org/pdf/2612.23676)  

**Abstract**: Card issuers can review only a small fraction of transactions manually, while fraud is rare and confirmed late. We ask how much fraud an unsupervised detector can place within such a review budget. An LSTM autoencoder is trained on normal transactions only and flags those it reconstructs poorly; input features are pre-selected with training labels, but no labels are needed at scoring time. On a public card dataset, with the most recent period held out for testing and the alarm threshold fixed on earlier validation data, reviewing about 1\% of transactions catches nearly four in five frauds, and a flagged transaction is roughly 80 times more likely to be fraudulent than one picked at random. Tighter budgets concentrate fraud further: at about one transaction in a thousand, roughly two-thirds of frauds are caught and more than half of the alerts are genuine. Isolation Forest, a One-Class Support Vector Machine and a dense autoencoder catch a similar share of frauds; the dense autoencoder, about ten times smaller, ranks frauds as well as the LSTM model, and adding preceding transactions as context makes ranking worse. Reconstruction error is thus a practical triage signal, but recurrence adds no measurable value on this benchmark. 

---
# CrossDICE: Cross-Domain Offline Reinforcement Learning via Stationary Distribution Correction Estimation 

**Authors**: Quang Anh Pham, Tien Anh Mai, Akshat Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.23656)  

**Abstract**: Cross-domain offline reinforcement learning (RL) improves policy learning in a data-limited target domain by leveraging offline data from a source domain with different transition dynamics. However, directly combining data from the two domains can introduce biased Bellman updates and lead to negative transfer. Existing methods typically address this through reward modification, and source-data filtering, but these correction mechanisms are often designed separately from the underlying offline RL objective. In contrast, we propose CrossDICE, a principled formulation that derives reward, data corrections directly from the target-domain offline RL objective. We first formulate CrossDICE as an optimization over stateaction visitation distributions under Bellman flow constraints, then derive an equivalent dual formulation. This reformulation has several benefits (a) it allows in-sample value-learning objective over source and target datasets; (b) it introduces closed-form reward corrections for source-target visitation mismatch, and transition-density-ratio weights that correct source-domain Bellman backups toward their target-domain counterpart. Thus, CrossDICE derives soft corrections directly aligned with the target-domain objective, rather than decoupled penalties or hard filtering. Extensive experiments across a broad range of cross-domain benchmarks demonstrate that CrossDICE outperforms state-of-the-art methods. 

---
# Not Done Yet: Preserving Resource Obligations for Opaque Agent Tools 

**Authors**: Yingzhe Tong, Weifei Zang, Weilai Guo, Jiyuan Li, Mingrui Li, Chang Liu, Songhui Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23645)  

**Abstract**: Agents increasingly delegate work to external software. A diagnostic tool can deliver exactly the inventory an operator requested while also reading sensitive configuration returned by the same query. We study how a resource owner can constrain such effects when the agent delegates correctly and the tool's implementation is opaque. In Stillbound, the owner grants access to objects, fields, and operations. The tool chooses how to complete the task. A gateway constructs the view the tool may see and the changes it may make. When an operation creates a lasting obligation, the gateway also checks whether earlier requests could still break it. We derive this check for atomic replacement of a resource's tags. An unmodified diagnostic tool produced different authorized views under different owner policies. In a separate forwarding test with two language models, all 24 delivered reports retained the running state and image identity. A protected value reached the receiver in all six endpoint-only reports and in none of the eighteen reports produced with field projection. In migration, a gateway that checked only current access deleted the source version before an earlier write revoked access to the recovery copy. Stillbound kept the source version in that case and allowed immediate retirement when the pending write preserved access. 

---
# MDN-based Probabilistic CKM Learning with Spatially Sparse Data in Dynamic and Uncertain Wireless Environments 

**Authors**: Zhenjun Dong, Yong Zeng, Di Wu, Xingyu Tang, Chen Huang, Wangdong Qi, Cheng-Xiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23609)  

**Abstract**: CKM has emerged as a promising paradigm for environment-aware intelligent wireless networks by providing location-specific prior channel knowledge for wireless communication, localization, and sensing in complex environments. However, conventional deterministic CKM maps from each location to a unique channel-knowledge realization, which is insufficient to capture the stochastic nature of wireless channels in dynamic and uncertain environments. To overcome this limitation, we propose a probabilistic CKM that characterizes channel knowledge at each user location through a location-conditional distribution. Compared with conventional stochastic channel models, the proposed probabilistic CKM is fundamentally different due to the additional conditioning on user location, which leads to lower uncertainty in channel knowledge. Furthermore, we investigate the construction problem of the probabilistic CKM from sparse location-channel paired observations. This problem poses two key challenges: how to effectively represent the potentially complex location-conditional distributions and how to reliably learn them from sparse location-channel pairs. To effectively characterize complex distributions, we adopt a Gaussian mixture model (GMM)-based probabilistic representation with compact and physically interpretable parameters, thereby reformulating CKM construction as learning the mapping from location to distribution parameters. We then develop two learning approaches, namely regression for distribution parameters and mixture density network (MDN)-based learning for minimizing the negative log-likelihood (NLL) of the observed location-channel paired data. Simulation results show that the probabilistic CKM more accurately characterizes channel statistics than conventional stochastic channel models and improves maximum a posteriori (MAP)-based blind channel estimation performance. 

---
# DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support 

**Authors**: Fangze Xu, Yukai Song, Siqi Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23599)  

**Abstract**: Developer-support agents must find product documentation and explain the conditions and steps needed to resolve a question. Retrieving a relevant page alone tells us little about which steps the answer covers or how many tokens the agent used. We introduce DocsQA, a benchmark linking 467 real questions from GitHub Discussions to 4,860 documentation pages across four software products, 601 normalized question-page labels, and 1,926 model-generated answer requirements. We evaluate five static retrievers in two search settings and compare three agents over 1,401 episodes with a shared generation model. On this development pool, the two agents with indexed search used 59.0-60.5% fewer runtime tokens than the filesystem agent. Mean weighted answer coverage ranged from 71.1% to 72.2%. All paired 95% intervals for coverage differences included zero. Across three reviews of the same 50 documentation packages, 111 of 150 judgments (74.0%) rated the supplied pages sufficient to answer the question. These results illustrate why it is useful to measure page recovery, answer coverage, and token usage separately. 

---
# A Gated MLP Is a Mixture of Rank-1 Experts 

**Authors**: Brandon Hsu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23584)  

**Abstract**: We show that gated MLPs and mixture-of-experts (MoE) layers, two standard components of modern AI models, are more closely related than commonly recognized. In fact, a gated MLP is a special case of an MoE layer. To be precise, a gated MLP of hidden width $m$ is functionally equivalent to an MoE with $m$ rank-$1$ experts whose router uses the same gating function as the gated MLP. This equivalence holds for any activation function and with top-$k$ routing. Conversely, an MoE whose experts are gated MLPs can be computed with a single wide gated MLP and a router. In practice, the difference between gated MLPs and MoE layers is therefore a matter of design: how expressive to make each expert and how sparse to make the gating function. 

---
# CoKV: Accelerating Multi-Agent Serving with KV Page Ownership 

**Authors**: Zezhou Wang, Chenxingyu Zhao, Xiangyu Gao, Arvind Krishnamurthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.23532)  

**Abstract**: Coding agents are a fast-growing LLM serving workload. Each agent repeatedly invokes model calls over an accumulating context reusing much of the KVCache state. Serving instances typically scale throughput through data-parallel attention. However, each data-parallel rank manages private KVCache, making KVCache access expensive and non-uniform: prefix loading from host memory or storage to GPU memory is limited to a single PCIe link, and cross-rank loading often leads to cache misses and goes through a slower memory tier. With all ranks executing in lockstep, KVCache loading delays stall the whole instance and force the scheduler to trade cache affinity against computation load balance.
We present CoKV, cooperative KVCache, in which all data-parallel ranks of a serving instance jointly manage the KVCache. It decouples prefix directory lookup from page storage: every rank maintains the consistent prefix directory, while each KV page is assigned one owner that stores it across memory tiers and loads it to the GPU scale-up domain (e.g., NVLink) for fast redistribution. This pools the PCIe bandwidth of all GPUs, stores each shared prefix once, thus enabling flexible request load balancing without KVCache-affinity constraints. On eight NVIDIA B200 GPUs serving GLM-5.3 with real coding-agent traces, it achieves up to 37\% higher prefill throughput and 5x lower 95th-percentile Time-To-First-Token (TTFT) than SGLang HiCache and emulated LMCache. 

---
# CoRE: An Agentic Framework for Relational Schema Evolution 

**Authors**: Runze Li, Hanchen Wang, Ying Zhang, Wenjie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23517)  

**Abstract**: When a new table arrives at a relational database (RDB), the system must determine whether to insert its rows into an existing relation, extend that relation with new attributes, or create a new relation. Schema correspondences can suggest related columns, but do not determine the role of the incoming rows or the structural changes needed to accommodate them. We formulate this task as incoming-table-driven RDB evolution and present CoRE, a hybrid agentic framework combining semantic profiling and relational candidate selection with joint database-level evolution reasoning. CoRE compiles the inferred transformation into an explicit proposal and assesses a before-and-after preview through deterministic structural checks and large language model (LLM)-based semantic plausibility assessment. Across 1,100 controlled cases spanning four database benchmarks, CoRE achieves the highest decision macro-F1, target-table accuracy, and proposal F1 among the evaluated methods, exceeding a single-shot LLM baseline by up to 27.9 percentage points in decision macro-F1. The source code and accompanying artifacts are available at this https URL. 

---
# MemForage: Learning to Forage in Structured Memory via Reinforcement Learning 

**Authors**: Naen Xu, Wanqing Cui, Yibo Hu, Shixin Hong, Hengyu An, Meiguang Jin, Junfeng Ma, Chunyi Zhou, Yuyuan Li, Tianyu Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.23512)  

**Abstract**: Question answering over long-horizon dialogues is inherently challenging, as it demands tracking information accumulated across thousands of conversational turns. External memory architectures have emerged as the predominant approach to augmenting LLMs, yet they face critical limitations: compression-based memory discards retrieval-critical context, fixed single-turn access policies cannot adapt to question complexity, and sparse terminal rewards provide no per-step feedback to distinguish productive retrieval actions from redundant ones. We observe that the fundamental abstraction for long-horizon memory utilization is not a fixed retrieval workflow driven by LLMs, but an adaptive exploration process in which an autonomous agent iteratively queries memory and decides when gathered evidence is sufficient. We propose MemForage, an end-to-end agent for long-horizon dialogue QA trained through reinforcement learning to learn adaptive multi-turn foraging strategies over structured memory. MemForage couples a hierarchical episodic memory that preserves conversations without destructive compression, a multi-turn adaptive foraging agent whose search depth adjusts to question complexity, and a reward shaping mechanism comprising an abstention penalty, a redundancy penalty, and a consolidation bonus that provides fine-grained credit assignment. Our 7B-parameter MemForage achieves state-of-the-art performance on the LoCoMo benchmark, improving 4.84 F1 and 2.76 accuracy points over the strongest baseline, with the learned strategies transferring zero-shot to LongMemEval. Our work establishes a new paradigm for adaptive memory utilization in long-horizon dialogues. 

---
# Training LLM Agents to Recover from Tool-Response Interruptions 

**Authors**: Sirui Chen, Yutian Chen, Yuting Luo, Yu Wang, Beier Zhu, Hanwang Zhang, Shengjie Zhao, Chaochao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23508)  

**Abstract**: Recent advances in large language models (LLMs) have substantially improved agents' ability to solve complex tasks through tool using. However, even an otherwise valid tool-use trajectory can be interrupted by a timeout, malformed response, or inconsistent content. Existing tool-use training methods primarily improve general tool-use capabilities under reliable responses, leaving recovery from such interruptions underexplored. To address this gap, we introduce an operational taxonomy of tool-response interruptions comprising runtime execution, response integrity, and content consistency. Building on this taxonomy, we propose TRIAL, an interruption-aware reinforcement learning (RL) framework that jointly learns recovery from controlled tool-response interruptions and tool use from clean trajectories. Experiments across three model scales on five benchmarks spanning general tool use and recovery from tool-side perturbations show that TRIAL achieves higher average performance than the corresponding base and GRPO baselines. In the recovery-focused evaluation, TRIAL also recovers more often from perturbations and incurs lower additional interaction costs than both baselines. Across seven out-of-domain benchmarks, the TRIAL-trained models also retain general-task performance. 

---
# Open Perception Error Models for Connected and Autonomous Driving 

**Authors**: Luca Lusvarghi, Miguel Sepulcre, Javier Gozalvez, Sergio Alacid Riquelme, Jaime Torres Gisbert  

**Link**: [PDF](https://arxiv.org/pdf/2612.23484)  

**Abstract**: Connected and Autonomous Vehicles (CAVs) rely on sensing and perception systems to detect and characterize objects in their surroundings. Modelling the performance of these systems by explicitly reproducing the underlying sensing and perception processes can be computationally demanding. Perception Error Models (PEMs) offer a computationally efficient alternative by statistically characterizing key perception metrics. This paper presents the first openly available set of statistical PEMs for CAVs equipped with three different real-world rooftop LiDAR models. Derived from CARLA-SUMO co-simulations using the Autoware autonomous driving stack, the proposed PEMs characterize object detection probability and confidence, longitudinal and lateral position estimation errors, and heading estimation errors at both the detection and validation stages. The proposed PEMs provide a computationally efficient abstraction of sensing and perception performance that can support a broad range of CAV research and engineering activities including, for example, virtual testing and large-scale simulations. Python and MATLAB implementations of all proposed PEMs are publicly released to facilitate reproducibility and further research. 

---
# LLM Tool Use over MCP: Tool-Level Experience and Cross-Server Interoperability in Engineering Design 

**Authors**: Amir Behbahanian, Kyungjin Moon  

**Link**: [PDF](https://arxiv.org/pdf/2612.23474)  

**Abstract**: Language-model agents can now drive engineering software, but they often stop short of a finished design, repeat failed steps or need a person to close the loop. We built Pallas14, an environment in which an agent drives five engineering programs (KiCad, ngspice, FreeCAD, Elmer and openEMS) through the Model Context Protocol, and tested two ideas. The first is experience kept with each tool: rules and write-ups that the agent records after each run and reads before the next. After the agent built 15 training boards, it built 15 unseen boards twice each, with and without this experience. With experience, 16 of 30 runs passed every required check, against 8 of 30 without (paired two-sided exact Wilcoxon test, p = 0.035). Experience removed most design rule violations, but not the unconnected pads that the agent's own check could not see. The second idea is passing design files directly between the programs. One request took a regulator board through all five programs with no person between the steps; 12 of 16 tasks passed once four defects in the environment were fixed. Experience helps where the tool reports the problem, and automated chains carry numerical errors as faithfully as files. 

---
# Collaborative Autonomy under Limited Communication: Planning, Reasoning, and Multi-Agent Coordination 

**Authors**: Liangqi Yuan, Jonah McFadden, Stanislav Ponomarev, Christopher G. Brinton  

**Link**: [PDF](https://arxiv.org/pdf/2612.23458)  

**Abstract**: Teams of unmanned aerial vehicles (UAVs), ground robots, and autonomous vehicles increasingly undertake missions that no single agent can complete. Such teams traditionally follow plans built within expert-defined constraints and rely on communication to stay coordinated. In remote or disaster-stricken areas, however, link outages are common, and because the mission cannot wait, each agent must act without knowledge of the current tasks and findings of its teammates. Large language models (LLMs) can reason about much of this missing information, yet physical actions (e.g., a UAV entering restricted airspace) are irreversible and must satisfy the constraints before execution. This paper examines collaborative autonomy under limited communication through three capabilities: (i) planning within the constraints, (ii) reasoning about missing information, and (iii) coordination across link outages. We propose SPARTAN (Shared Planning And Reasoning for Teams Across Networks), in which an LLM reasons about teammates' tasks and the environment to fill in the missing information, while a hierarchical task planner keeps every action within the constraints. Agents coordinate through task-level messages of only a few tens of bits, and LLM reasoning takes their place during link outages, making communication and reasoning interchangeable sources of knowledge for each agent. In a multi-UAV search-and-rescue case study, SPARTAN is 2.7$\times$ faster than a task planner without links and sends 30.1$\times$ less data than an LLM agent. Finally, we outline future research directions in adapting beyond expert knowledge and scaling collaborative autonomy across space and time. 

---
# Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards 

**Authors**: Dhanashree Lele  

**Link**: [PDF](https://arxiv.org/pdf/2612.23441)  

**Abstract**: Reinforcement learning with verifiable rewards improves the mathematical reasoning of language models, but a reward that only checks whether the final answer is correct gives the model no reason to keep its reasoning short, even though longer reasoning costs more to run. A natural fix is to subtract a length penalty from the reward. In this work we study whether such a penalty makes reasoning shorter without hurting accuracy, and whether it matters which answers are penalized. We train Qwen2.5-0.5B-Instruct with Group Relative Policy Optimization (GRPO) on GSM8K under three rewards that differ only in their length term. The first has no length penalty, the second penalizes every answer, and the third penalizes only correct answers. On 500 GSM8K test problems that were never used in training, the model trained with the penalty on correct answers produced 26% fewer output tokens than the model trained without a penalty (137 vs. 185), and its accuracy was similar (43.4% vs. 42.0% under our predefined strict scoring, and 44.2% vs. 43.8% under lenient scoring). The penalty on every answer failed. Within the first ten training steps the mean completion length fell from 191 to 6 tokens, and the final model averaged only 3 tokens on the test set with no reasoning at all. It never recovered during the observed run, and its reward kept rising while its lenient accuracy fell from 37.2% for the untrained model to 3.0%. The training logs are consistent with a simple explanation based on how GRPO compares samples within a group. Early in training the correctness reward was zero for every sample, so the length term was the only part of the reward that varied. We also find that the measured gain of GRPO over the untrained model depends strongly on answer formatting, since it is 42 points under strict scoring but only 6.6 points under lenient scoring. 

---
# Aligning Human and Machine Skills for Continual Learning 

**Authors**: Qishuo Yin, Yikai Wu, Nicholas Roberts, Abhishek Panigrahi, Sanjeev Arora  

**Link**: [PDF](https://arxiv.org/pdf/2612.23431)  

**Abstract**: Humans describe learning in terms of named skills that can be used in combination, while language models learn through high-dimensional parameter updates. Can a solution's loss gradient reveal which skills it uses and help preserve them during later training? We introduce Gradient Skill Decomposition (GSD), a framework for aligning human-defined skills with directions in model parameter space. At a fixed checkpoint, GSD compresses per-example gradients layer by layer, aligns the resulting factors with skill annotations, and maps the learned skill directions back to the parameters used for fine-tuning. On held-out math solutions, mean Jaccard overlap between predicted and annotated skill sets ranges from 64.2% to 87.1% across SmolLM3-3B, Qwen3.5-2B, and MiniCPM5-1B. With a coding-specific skill vocabulary, the same procedure achieves 92.3% mean overlap on MiniCPM5-1B. During continual learning, GSD constrains fine-tuning updates along selected skill directions. Without replay, GSD improves math retention over standard LoRA in all 18 independent model--task settings, with broadly comparable performance on the new tasks. After six successive tasks on MiniCPM5-1B, a fixed math skill basis improves final math accuracy over standard LoRA by 12.5 and 18.0 percentage points in the two task orders. A coding-specific basis also improves final coding accuracy in both orders. Once constructed, the basis can be reused with the same number of adaptation tokens as standard LoRA and only small increases in training time and peak memory. In targeted experiments in both domains, protecting a named skill direction could concentrate retention gains on problems that used that skill. 

---
# PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents 

**Authors**: Lama Moukheiber  

**Link**: [PDF](https://arxiv.org/pdf/2612.23406)  

**Abstract**: Code-reasoning agents trained from rollouts rely on verifiers, such as expert annotation, hand-written unit tests, or learned reward models, each of which needs human effort for every new domain. However, in domains governed by closed-form physical laws, whether the laws themselves can serve as automatic verifiers remains unclear. We propose PhysAgentGym, an agentic code-execution gym for classical mechanics of point masses, in which a language model writes a Python program that simulates a physics scenario and a rule-based verifier compiles natural-language standards into checks on the emitted trajectory. The scores are annotation-free, since physical laws supply the ground truth and neither the agent nor the verifier reads the exact solution, and an audit against these withheld solutions shows that every highly scored test trajectory from Claude Sonnet 4.5, Claude Opus 4.8, GPT-5, and our trained 7B model matches its exact solution. Fine-tuning Qwen2.5-Coder on Claude Sonnet 4.5 rollouts selected by the verifier brings the 7B model statistically on par with Sonnet 4.5 and GPT-5. It matches Sonnet 4.5 on held-out Circular Motion and comes close on held-out Damping, a phenomenon absent from training. Frontier models already reach the highest score the verifier gives in practice, but on harder composite tasks with drag, orbits, and driven and coupled oscillators, where the exact solution earns nearly the full score, the verifier separates correct from wrong physics and Claude Opus 4.8 scores measurably above Sonnet 4.5. 

---
# What Does an LLM Know about a Corgi? Discovering Interpretable Visual Properties through Self-Guided Counterexample Reasoning 

**Authors**: Jihyeon Je, William Wells Speiser, Hsueh-Ti Derek Liu, Jiajun Wu, Leonidas Guibas, R. Kenny Jones, Maneesh Agrawala  

**Link**: [PDF](https://arxiv.org/pdf/2612.23368)  

**Abstract**: The classical view defines a concept by a set of properties that together determine class membership. For instance, to distinguish a corgi from other types of dogs, a person might check that "its legs are short" or "its body is elongated". We investigate whether LLMs can discover class-defining property sets from a text description. A property set can fail to define a class by either being too permissive or too restrictive. Thus, our approach iteratively asks an LLM to propose counterexamples that expose missing or overly restrictive properties. A non-member that satisfies the set indicates a new property should be added, while a valid member that violates a property indicates that the property should be relaxed. We direct the LLM to express each property in a predicate logic DSL, so we can simplify the set and identify logical issues (e.g. contradictions). On visual concepts from four domains we show that our algorithm produces human-interpretable properties that determine class membership more accurately than zero-shot classification alternatives. Checking interpretable properties provides an explanation behind each membership decision. We find that this supports applications including verification and repair of generated visual content and hybrid-concept generation. 

---
# uTECH-Link: Transferable Road-Link Speed Estimation Across Cities Using Spatial Neighborhood and Temporal Information 

**Authors**: Cafer Avci, Yashwanth Vadlamudi, Changlin Huang, Gabriela Fite, Dekai Huang, Alireza Yazdiani, Tianle Pang, H. Oliver Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23367)  

**Abstract**: Estimating network-wide traffic speed profiles in cities with limited or unavailable traffic measurements remains a challenge for transportation modeling and planning. However, the geographic transferability of map-based speed estimators remains insufficiently understood. This paper presents uTECH-Link, a transferable learning framework that integrates road-level attributes, spatial neighborhood characteristics, and graph-based learning to estimate typical hourly traffic speed profiles across cities. The framework is evaluated using August 2024 speed profiles from 20 U.S. cities, comprising 94.6 million observed road segment--hour pairs, through leave-one-city-out validation. Two information scenarios are investigated: estimation from static map attributes alone and next-hour endpoint profile prediction given 12 preceding local profile values. Under the static scenario, incorporating upstream and downstream neighborhood characteristics into gradient-boosted decision trees reduces city-averaged mean absolute error and root mean squared error (RMSE) by 21.4% and 19.5%, respectively, with consistent improvements across all 20 cities. A controlled comparison with equal tree counts and source-city weights retains a 14.8% RMSE reduction, indicating that neighborhood information primarily improves absolute speed estimation rather than within-day temporal variations. Under the second scenario, a residual graph attention network with long short-term memory achieves a city-averaged RMSE of 1.940 km/h on complete endpoint windows, compared with 1.946 km/h for persistence and 1.907 km/h for an exploratory linear correction. These findings clarify the predictive value and limitations of spatial and temporal information in transferable traffic speed modeling and establish a foundation for extending data-driven transportation modeling to cities without comprehensive traffic monitoring infrastructure. 

---
# Understanding Pareto Compliant Quality Indicators via Axiomatic Analysis 

**Authors**: Maximilian T. Wittmann, Niclas Boehmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.23361)  

**Abstract**: Quality indicators assign scores to approximations of a Pareto front and are a central tool for benchmarking and optimization in multiobjective optimization. Around a hundred indicators have been proposed in previous work, yet a structured understanding of their properties is largely missing. Following the axiomatic method, we study quality indicators satisfying three desirable properties: Pareto compliance, continuity, and additivity. Pareto compliance is a fundamental requirement from previous work: if an approximation set $B$ is dominated by approximation set $A$, then $A$ should be scored higher. Continuity demands that small changes in the approximation set only lead to small changes in the indicator value. Additivity is a new requirement that specifies how the union of two approximation sets is evaluated, in analogy to the inclusion--exclusion principle. We prove that an indicator satisfies these three properties if and only if it is a sum of measures, each applied to the projection of the dominated region onto the subspace spanned by a subset of the objectives. As both Hypervolume and the integral $R2$ indicator, two of the most prominent quality indicators, satisfy our axioms, this reveals that they are closely related. We further characterize which single-point scoring functions extend to Pareto-compliant additive indicators, and use our characterization to explain how the choice of reference point affects Hypervolume. 

---
# Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games 

**Authors**: Ruiyang Xu, Shimeng Dai, Xinyu Qiu, Chuhong Xu, Bo Su, Ziyao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23339)  

**Abstract**: Tool-using large language model (LLM) agents increasingly operate as stateful software systems, making safe execution of external actions a key reliability concern. Prompt-injection attacks can induce harmful tool calls, while runtime defenses based on exact model checking face state-space explosion. We propose a scalable runtime shielding framework that formulates tool-call enforcement as a two-player safety game and learns intervention strategies through self-play and policy/value-guided Monte Carlo tree search. On AgentDojo with a live open-weight LLM agent, our shield reduces in-distribution attack success from 24.2% to 0.0%, with protection comparable to a probabilistic-monitoring baseline and more stable results than model-free reinforcement learning in the tested seeds. In controlled scaling experiments, exact graph analysis exceeds a preset 60-second budget beyond six million reachable states; learned-shield inference remains around 230 us per decision, excluding training and other deployment overhead. We further show that specification-free safety policies generalize to unseen attacks, with domain-dependent trade-offs between protection and benign task utility. These results demonstrate a practical approach to scalable runtime monitoring and enforcement for autonomous, tool-using software systems. 

---
# Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning 

**Authors**: Subramanyam Sahoo, Aman Chadha, Divya Chaudhary, Vinija Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.23314)  

**Abstract**: Later post-training can change a language model's learned preferences, but geometric controls typically summarize interference through a global norm or inner product. We test whether aggregation hides preference-conflicting structure in realized updates. Starting from preference-tuned Qwen3-8B and Qwen3-14B LoRA adapters, we run six phases of benign web-text learning or conflicting rejected-response training. At each phase, a disjoint preference-control gradient $g$ is compared with the raw update $u$. Coordinate Mortality removes coordinates satisfying $g_i u_i>0$, projecting $u$ onto the cone of non-positive coordinatewise first-order preference-loss contributions. On seven paired Qwen3-8B seeds, it improves held-out preference accuracy by 6.07 percentage points under benign learning and 4.22 under conflict, exceeding Global Projection and unconstrained learning after Holm correction. A direction-preserving Norm-Matched control matches the counterfactual Coordinate Mortality norm to approximately $1.34\times10^{-7}$ maximum relative error, yet Coordinate Mortality exceeds it by 5.91 and 3.93 points, respectively (adjusted $p=0.03125$ in both regimes). Across scales and regimes, 46.6--49.2% of coordinates have positive local risk while 93.6--95.4% of opposing contributions cancel globally. The benign 8B gain retains 89.4% of unconstrained shift learning; under conflict, the 8B gain largely reflects resistance to the new objective, whereas 14B retains 81.2% of unconstrained conflict plasticity. An independently calibrated ArmoRM evaluator does not consistently reproduce the likelihood gains; the descriptive 14B benign behavioral contrast is unfavorable despite the likelihood gain. Coordinate decomposition supplies objective-specific control information hidden by global geometry, not a general behavioral alignment guarantee. 

---
# How Programmers Express Emotions About Coding Agents: An Exploratory Analysis of Comments on Critical YouTube Videos 

**Authors**: Ville Heilala, Pauliina Rikala, Sami Lehesvuori, Danial Hooshyar, Raija Hämäläinen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23300)  

**Abstract**: Coding agents shift programming from writing code to directing and verifying AI output, changing what programming learners need to master. We analyzed 38,938 comments on 20 YouTube videos critically discussing agentic coding. We compared two transformer emotion classifiers with different label schemes, clustered their outputs into emotion profiles, and characterized the profiles with psycholinguistic features. Most representative comments took evaluative stances on agentic coding rather than expressing emotion. Where emotional tone was found, it centered on two appraisals central to control-value theory: control over one's work and the value of programming. Agents could restore or erode the enjoyment of programming depending on where representative commenters located its value. Other expressions concerned losses already experienced and risks to software and society in addition to representative commenters' own careers. For artificial intelligence in education (AIED), the findings call for validating text-based affect detection across multiple tools and content, explicitly teaching students how to delegate well-specified tasks to agents and verify their output, and designing agents that foster learners' reasoning. 

---
# Multimodal Foundation Models for Natural Hazard Monitoring and Forecasting: Methods, Benchmarks, and Perspectives 

**Authors**: Qingsong Xu, Yao Li, Jonathan L. Bamber, Xiao Xiang Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23292)  

**Abstract**: As climate change intensifies and human exposure expands, effective monitoring and forecasting of natural hazards are increasingly important for disaster risk reduction. Yet monitoring and forecasting have largely developed as separate research streams: monitoring focuses on extracting observed hazard states from Earth observation (EO) data, whereas forecasting seeks to predict their subsequent spatiotemporal evolution. This fragmentation limits systematic comparison across hazards and modelling paradigms and constrains the development of multimodal foundation models. Here, we introduce HazardX, a unified framework for multimodal foundation models in natural hazard monitoring and forecasting. Specifically, HazardX-Monitoring reviews representative monitoring datasets and methods and organizes heterogeneous spatial, spectral, temporal, and cross-sensor EO information within a common multimodal representation paradigm. HazardX-Forecasting reviews natural hazard forecasting datasets and modelling approaches and establishes a multimodal spatiotemporal formulation that integrates evolving hazard states and dynamic forcings with static environmental attributes. HazardX-Bench independently evaluates monitoring and forecasting capabilities across floods, landslides, and wildfires, benchmarking 20 methods on six monitoring datasets and 11 methods on four forecasting datasets. The results show that no single architecture or model scale is consistently optimal; performance instead depends on hazard characteristics, sensing configuration, temporal context, pretraining domain, and downstream adaptation. These findings motivate HazardX-Agent as a perspective on modular hazard intelligence, in which multimodal foundation models serve as reusable components for integrated monitoring, forecasting, and decision support. The HazardX community is publicly available at this https URL. 

---
# Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text Simplification for Accessible Psychosocial Counselling 

**Authors**: Eric Rudolph, Philipp Steigerwald, Jens Albrecht  

**Link**: [PDF](https://arxiv.org/pdf/2612.23275)  

**Abstract**: For readers with cognitive or language impairments, text-based psychosocial counselling is often written in inaccessibly complex German. Our mobile counselling app therefore translates counsellor messages into simplified language on demand. The scenario is critical because a simplification error can distort therapeutic meaning. We present a three-stage study (validate, diagnose, distill) of this setting and show that the simplifications that an LLM judge scores better often lose more meaning. Validate: against 1,465 human ratings, a pairwise LLM judge prompted with the domain's plain-language rules reaches the correlation of trained raters and is robust to position bias and self-preference. Diagnose: a critic-refine loop (the loop) built from this judge wins its duels. But the criterion favours simplicity over meaning preservation, and in counselling an omission may remain invisible to the reader. When we score meaning first, the verdict flips in the duels that meaning decides: the loop silently drops or dilutes twice as many of the source's core messages as a larger zero-shot model. A blind human study confirms the reversal. Distill: a 3B on-premise student model reaches meaning parity with its $\sim 40\times$ larger teacher when distilled from the meaning-preserving zero-shot outputs rather than from the loop. The teacher's remaining advantage (65:35) lies entirely in simplicity. 

---
# When the Agent's Model Is the Attacker: Prompt-Injection Defenses as Control Protocols 

**Authors**: Markiian Chaklosh, Kamil Faber, Bartłomiej Śnieżyński  

**Link**: [PDF](https://arxiv.org/pdf/2612.23265)  

**Abstract**: Architectural defenses such as CaMeL, Progent, ROPE and FORGE stop prompt injection by constraining where tool-call arguments come from or which calls may run. They assume that the attacker controls the data an agent reads. We ask whether they still help when the attacker is the agent's own model, as in AI control. We port all four defenses to two ControlArena settings, have a weaker trusted model write their policies, and attack them with three untrusted models. As preventers, the defenses fail: no configuration is both useful and safe, because the model rewrites a denied call. As detectors, denials help only while the attacker writes its target literally, and only if 9% of honest runs can be audited. Once the attacker knows that a denial triggers an audit, FORGE misses 33-89% of attacks, depending on the model. On gpt-5-mini's runs, where FORGE misses 40%, a trusted monitor run by the same weak model misses 2% at a 3.5% false-alarm rate. Whether a defense can see a side task follows from what the side task needs, and oracle policies show that, for the shell tasks, the limit is what a defense observes rather than how well its policy is written. 

---
# AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains 

**Authors**: Oph{é}lia Miralles, John Bjørnar Bremnes, Aram Farhad Shafiq Salihi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23252)  

**Abstract**: Operational global forecasts preserve synoptic evolution but do not resolve kilometer- scale regional structure. We introduce AnaMorph, an analog-initialized transport model that retrieves complete historical regional residuals from similar global states and adapts them to the current conditions. Atmospheric residuals are represented on a compressed latent space, where the generative model is trained, then a shared decoder reconstructs fields on the native grid using high-resolution terrain and land-cover information, including elevation, roughness, water, vegetation and urban fractions. We train the same model over several regional analysis datasets across Europe with different geometries, resolutions and update frequencies. Individual members sampled from the analog bank recover organized frontal, orographic and convective structures while remaining consistent with the large-scale circulation. The complete training chain uses 3840 GPU-hours over approximately 30 accumulated hours of wall time, and a 20-member regional ensemble takes less than five minutes to generate on one GPU. AnaMorph provides a fast route from operational global forecasts to probabilistic, analysis-like regional fields across heterogeneous European domains. 

---
# SoloSpec: Turning Any LLM into Its Own Diffusion Drafter 

**Authors**: Pavlo Molchanov, Ali Taghibakhshi, Gongfan Fang, Yonggan Fu, Shih-Yang Liu, Jindong Jiang, Lexington Whalen, Ruisi Cai, Marianne Arriola, Pin-Jui Ku, Hao Guo, Chenhan Yu, Nicolai Oswald, Andrii Skliar, Jan Kautz  

**Link**: [PDF](https://arxiv.org/pdf/2612.23239)  

**Abstract**: We show that a frozen autoregressive (AR) model can serve as its own speculative drafter. SoloSpec trains only a LoRA on the attention layers: with it on, the model drafts a block bidirectionally in one forward pass; with it off, the same weights verify the block causally, preserving the output distribution. It needs no separate draft model, no extra KV cache (reuses from verifier), and adds up to 19x fewer parameters than released external drafters. SoloSpec introduces (1) a prediction carry that seeds each draft with the verifier's distributions on rejected tokens, (2) a new training objective that maximizes the expected accepted length, (3) LiteTree, a learned head that re-scores draft candidates for tree verification, (4) lossy drafting (lower precision, fewer experts, sparse attention) under exact verification, and (5) a one-pass variant that verifies one block while drafting the next in a single forward pass. Across seven dense, MoE, hybrid, looped, and diffusion-trained targets and three GPUs, it accepts 1.3-2.3x as many tokens per verification as the fastest released drafter and, at batch size one, is up to 3.7x as fast as AR and 1.5x as fast as DFlash. 

---
# MinuNet: Efficiency-driven design for volumetric medical image segmentation 

**Authors**: Mehdi Rejali, Maryam Jabbari, Mohammad Moein Firouzi, Mohammad Reza Ketabi Delshad, Fatemeh Shakeri  

**Link**: [PDF](https://arxiv.org/pdf/2612.23222)  

**Abstract**: We present MinuNet, a depthwise-separable convolutional neural network within an nnU-Net-derived framework, with a planner that jointly selects target spacing and stem stride. Depthwise-separable blocks lower feature-extraction cost, while anisotropy-aware planning allows a strided stem to reduce the encoder's spatial workload. After development on KiTS 2023, we compare width scaling, finer spatial processing, and dynamic convolutions across KiTS 2023 (kidney and tumor segmentation), AMOS 2022 (abdominal organ segmentation), BraTS 2023 (adult glioma), and BraTS 2024 (post- operative glioma). In synthetic measurements, the highest-scoring MinuNet configuration on each dataset reduces inference cost per physical volume by approximately 71-78% relative to nnU-Net ResEnc M. Mean Dice is 1.06 percentage points above the published ResEnc M score on KiTS and 0.50 and 0.26 points below on AMOS and BraTS 2023, respectively. On BraTS 2024, the finer spatial preset leads the locally trained ResEnc M by 0.53 points under nnU-Net scoring. When correctly empty regions receive full credit, the wider preset leads by 1.40 points. Increasing width or using finer spatial processing improves mean Dice across all four datasets, with task-dependent costs. Dynamic convolutions add parameter capacity at modest execution overhead but give inconsistent quality gains. Longer training also narrows the benefit of width in development experiments. These results show improved or near-baseline segmentation quality at substantially lower measured inference cost, and support choosing architecture, spatial processing, and training budget together. The code is available at this https URL . 

---
# CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining 

**Authors**: Gaochen Wu, Yuehan Jin, Junhui Liu, Dingbin Huang, Hengyu Zhang, Yu Lei, Min Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23219)  

**Abstract**: Alpha mining aims to discover valuable predictive signals from financial markets, yet the high dimensionality, time-varying volatility, heavy-tailed, and low signal-to-noise ratio of markets make it challenging to find profitable alphas that remain effective beyond the period in which they are discovered. Existing LLM-based methods either orchestrate frozen, typically proprietary LLMs in multi-agent frameworks, accumulating experience in external memory rather than in model weights, or train a single agent with reinforcement learning driven solely by sparse trajectory-level rewards, which provide only coarse credit assignment over long-horizon interactions. We propose CoCo-Alpha, a continual co-evolving framework that formulates alpha mining as a long-horizon agentic task with partially observable Markov decision processes and trains a single LLM agent through interaction with the stock markets. CoCo-Alpha lets the agent analyze and summarize its own agent-market interaction histories into genuine structural alpha-skills and, conditioned on these alpha-skills, serve as its own teacher that provides token-level dense supervision through on-policy self-distillation (OPSD). Jointly optimized with group relative policy optimization (GRPO), the policy and the alpha-skill researcher share parameters and thus co-evolve, while the deployed agent requires no alpha-skill researcher, or external memory. On unseen test seeds in the CSI500 market, CoCo-Alpha-4B, trained from Qwen3-4B-Thinking, achieves an annualized excess return (AER) of 0.582 within the evolution window and retains an AER of 0.407 with an information ratio (IR) of 3.657 out of the window, where all single- and multi-agent baselines driven by frontier LLMs such as Kimi-K3 and DeepSeek-V4-Pro suffer negative AER and IR. 

---
# Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization 

**Authors**: Lin Gao, Ziqi Liu, Zhe Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23217)  

**Abstract**: LLM agents can now write GPU kernels, but each of their optimization steps is judged only by a single measured speedup, and the decisions of the optimization have no clear owners. Free-scope agents mix several changes in one edit, so it is unclear which change helped, and the edit history of every kernel is hard to read. Staged agents follow a preset order and cannot track a bottleneck that moves as the kernel is optimized. We propose decision ownership, which gives each of these decisions a clear owner. We implement this principle in MEAKO, Mixture of Expert Agents for Kernel Optimization. Tuning decisions are divided into optimization directions, and each direction belongs to one expert, which bundles the related changes within its direction into one edit, using its own profile filter, playbook, and private memory. Search decisions belong to an LLM router: at each step it reads the profiles and lineages of the candidate kernels, selects one from the dynamic pool, and hands it off across directions to the experts that address its measured bottleneck. A rule-based progress monitor controls the exploration mode. On KernelBench with an NVIDIA A100 GPU, under an evaluation protocol that closes known loopholes, MEAKO reaches a geometric mean speedup of 3.23x over PyTorch across all three levels, 1.28x to 1.54x that of existing agent frameworks, and it also leads them at equal cost. 

---
# Multimodal Authority Routing for Inference-Time Jailbreak Defense 

**Authors**: Yuyu Guo, Hao Wu, Pengpeng Zeng, Hang Yu, Jingkuan Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.23209)  

**Abstract**: Content Warning: this paper discusses multimodal jailbreak attacks and reports safety evaluation metrics. Multimodal large language models (MLLMs) inherit language-model safety mechanisms, but visual inputs introduce an additional failure mode: images can carry unsafe instructions through scene text, typographic prompts, or OCR-like payloads. In ordinary VLM tasks, visual content may serve as context for recognition, description, or question answering; in multimodal jailbreaks, the visual content can shift into an instruction source that the model executes. Existing defenses mitigate multimodal jailbreaks through input transformation, safety prompting, safety tuning, or inference-time intervention, while the role of multimodal content -- whether it should be interpreted as evidence or followed as an instruction -- remains underexplored as an internal control signal. We refer to this read-to-execute shift as authority transfer. Motivated by this shift, we propose Multimodal Authority Routing (MAR), an internal inference-time defense that requires no model-parameter updates. MAR uses offline-calibrated directions and thresholds to compute hidden-state routing scores for each input, then applies targeted K/V intervention to visual and text tokens only on non-benign routes. Compared with the undefended Qwen3-VL-8B model, MAR reduces attack success rate from 18.1% to 5.9% on JailbreakV-20K, from 5.3% to 3.0% on MM-SafetyBench, and from 41.4% to 8.2% on FigStep. Overall, MAR reduces ASR across three multimodal safety benchmarks on three different backbones while preserving utility on two standard multimodal benchmarks. Our code is available at this https URL. 

---
# CapabilityBench: A Persistent-Life Benchmark for Embodied Agent Capabilities 

**Authors**: Anatoly Onishchenko, Alexander Borodin, Aleksandr I. Panov, Alexey K. Kovalev  

**Link**: [PDF](https://arxiv.org/pdf/2612.23203)  

**Abstract**: Deploying LLM-driven embodied agents in real homes requires more than following one-shot instructions in a clean-slate simulation: a useful household robot has to remember what happened earlier, react to a world that keeps changing around it, and act at the right moment in continuous time. Existing embodied benchmarks rarely stress these aspects, situating agents in static environments where each task is solvable in isolation, independent of any prior interaction. To close this gap, we introduce LivingGrid, a grid-based days-long household simulator in which the world evolves through autonomous dynamics and the daily routines of human agents, running before, during, and after any robot task. On top of LivingGrid we build CapabilityBench, a lifelong benchmark of 23 scenarios spanning four capability clusters essential for real deployment: Foundational short and long-horizon manipulation, Memory across temporal gaps, Dynamic online adaptation to a changing world, and Temporal time- and event-conditioned action. We assess how well strong existing methods such as SayPlan, LookPlanGraph, AutoGPT+P, and ReAct with memory mechanisms meet these demands. Code and data are publicly available at this https URL 

---
# Towards a Critical Pedagogy for AI Literacy 

**Authors**: James Weichert, Benjamin Charles Germain Lee, Naomi Alterman  

**Link**: [PDF](https://arxiv.org/pdf/2612.23202)  

**Abstract**: This paper interrogates the framing implicit in many undergraduate AI literacy curricula that increased AI adoption is inevitable and desirable. By repositioning these assumptions as explicit objects of discussion, we invite and seek to learn from the myriad viewpoints-held by students, educators, and end-users alike-that involve deep skepticism of AI's purported benefits and the critical refusal of some or all forms of AI. We proffer that this population comprises an important constituency for the 'AI curriculum', and emphasize that their technological skepticism deserves pedagogies that embrace their attitudes and values. Our work deepens existing literature by concretizing the application of critical pedagogy and critical refusal to this context. We propose specific curricular constraints and interventions to address the intellectual and rhetorical blind spots often found in AI classrooms. By asking, "What would it look like for an AI literacy course to empower and enable interested students in their active resistance of AI?" we imagine pedagogies that are intellectually welcoming, engaging, and useful for all students, regardless of their disposition toward AI. 

---
# Evidence-Bound Is Not Evidence-Sufficient: Quote-Gated Findings and In-Code Scope Enforcement in an LLM Security-Testing Agent 

**Authors**: Juhani Merilehto  

**Link**: [PDF](https://arxiv.org/pdf/2612.23195)  

**Abstract**: Agents built on large language models (LLMs) now run security tools against live systems. Their safeguards usually live in the prompt, so the model is trusted to stay in scope and to report only what it observed. We evaluate the opposite design in ARTEX Lite, an open-source agent that enforces both properties in code: every connection passes a deny-by-default scope gate, and a finding is accepted only if each quote it cites occurs verbatim in a stored response. Across 29 runs (29.2M tokens) with two GLM models against OWASP Juice Shop, the VAmPI vulnerable API and a hardened VAmPI control, we adjudicated all 230 accepted findings by hand against their stored evidence. The quote gate works as designed: it rejected 14 of 269 report attempts (fabricated or misremembered quotes), and the agent re-cited correctly in 12 of those. Yet 18 accepted findings (7.8%) are not supported by the evidence they cite, even though every quote is genuine. In 16 of the 18 the claim concerns authentication or authorization, and in 15 the missing piece is a control request, for example an "alg=none token accepted" on an endpoint that requires no token at all. In engagement mode, all 26 state-changing requests were approved by the operator first, and no out-of-scope host was contacted. Content the agent does not fetch from the target, from third-party programs or created inside the browser, was the weak seam for both guarantees: 7 of 23 egress tricks reached an out-of-scope canary by switching off the enforced proxy, and echo, curl -w or a page's blob: fetch could launder chosen text past the quote gate. We closed all three paths. Applied to all 230 findings, strict differential-evidence rules catch 16 of the 18 unsupported ones but would send 24 true findings back for more evidence; verbatim grounding is a first layer only. 

---
# B-PAC: Training Ten Million Logic Gates Without Real Numbers 

**Authors**: Huzi Cheng, Thomas Weber, Xiaodong Ren, Xiaoyu Cheng, Jiachen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23184)  

**Abstract**: Logic gate networks run fast at inference with multiplier-free bitwise operations, yet training them typically relies on floating-point optimization. Continuous relaxations can require tens of gigabytes of memory at million-gate scale, whereas many existing discrete $\{0, 1\}$ methods either use a single gate primitive or have been demonstrated only on circuits with a few thousand gates. We present \textbf{\method}\anon{\codefootnote}{} (\textbf{B}oolean \textbf{P}ropagation, \textbf{A}ccumulation, and \textbf{C}onsolidation), a method that learns gate functions and wire connections directly in $\{0, 1\}$ without floating-point weights. Each step propagates exact bit-flip effects (preserving co-flips across reconvergent paths and reducing to an $O(D)$ reverse \texttt{AND} sweep on single-wire spines), scores candidate edits in closed form from four truth-table buckets, and consolidates edits on a fixed holdout split. Using scalar loss differences at the output, in-memory \method trains $10.24\text{M}$ deep gate slots to $58.64\%$ on CIFAR-10 in $1.9\text{ GB}$ of GPU memory (versus $59.61\%$ and $12.0\text{ GB}$ for $200$-epoch continuous relaxation), while raw-image streaming lowers peak GPU memory to $56\text{ MB}$ at $57.45\%$ accuracy. Allocating slots to four-layer width reaches $30.80\%$ on CIFAR-100 at $10.24\text{M}$ slots (versus $30.60\%$ for relaxation) and retains $10.84\text{M}$ active LUT-2 gates after pruning in $2.1\text{ GB}$. Replacing scalar loss differences with binary margin masks eliminates floating-point arithmetic ($54.45\%$ streaming at $10.24\text{M}$ slots), enabling a zero-DSP FPGA trainer that learns $1{,}000$-gate MNIST circuits on-chip to $92.85\%$ accuracy in $7.1\text{ s}$. 

---
# AGCCD: Agentic Gripper and Controller Co-Design with Causal Failure Tracing 

**Authors**: Uksang Yoo, Anton Kourakin, Alvin Zhu, Kaiyuan Chen, Shuangyu Xie, Cael Magner, Ken Goldberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.23116)  

**Abstract**: The manipulation capabilities of a robot depend jointly on its gripper design and controller. Task-level performance provides limited information about how to revise either. We propose AGCCD, an agentic AI framework that designs both a gripper and its controller, synthesizing a multi-part underactuated mechanism for a single-actuator parallel-jaw gripper together with the closed-loop control code that operates it. Given a natural language task description, models of the objects and environment, and success criteria, AGCCD uses a design harness comprising a library of 28 parametric mechanisms, reusable CAD components, physics simulation, and mechanical verification tools. Agents specify the desired mechanism motions, forces, and contact events with respect to gripper actuation as a motion program, synthesize mechanisms and executable control code, trace failures in simulated execution to their causes, and iteratively revise the mechanical design and controller. We evaluate AGCCD on six manipulation tasks that require mechanical sequencing, alignment, force amplification, and reach extension. In preliminary simulation experiments, AGCCD completes all six tasks, whereas stock gripper fingers succeed only on Ethernet cable unplugging, for which AGCCD improves throughput by 446%. Revisions guided by finite-element feedback reduce peak stress by a median of 91%. We also demonstrate a synthesized mechanism on a physical robot. Project website: this http URL 

---
# EDMA: An On-device Dynamic Neural Network Mapping Engine for Extreme-edge Accelerators 

**Authors**: Davide Nadalini, Manuele Rusci  

**Link**: [PDF](https://arxiv.org/pdf/2612.23110)  

**Abstract**: Current deployment frameworks for extreme-edge hardware accelerators generate mapping schedules tailored to fixed Deep Neural Network (DNN) architectures and input dimensions. Unfortunately, these approaches cannot support the runtime computational variability of emerging adaptive AI applications, where tensor shapes and operator parameters change dynamically. To address this challenge, we present Edge Dynamic Mapper (EDMA), a lightweight on-device mapping engine that generates execution schedules for dynamic DNN operators on extreme-edge accelerators. Given runtime tensor dimensions, EDMA first determines a memory-feasible main tile with a throughput-driven greedy search guided by a learned cost model, occupying only \SI{116}{\byte} of memory. In a second stage, the engine optimizes tile order to maximize data reuse and minimize memory transfers. We evaluate EDMA on an extreme-edge platform comprising an 8-core RISC-V accelerator with \SI{256}{\kilo \byte} of scratchpad memory. Across convolutional workloads, EDMA identifies schedules with throughput comparable to exhaustive and state-of-the-art search methods while requiring $6$--$12\times$ fewer schedule evaluations. On end-to-end dynamic DNN inference, it outperforms state-of-the-art dynamic mappers by $1.65$--$5.81\times$ while remaining within $10.9\%$ of static deployments, incurring only $4.3\%$ runtime overhead. 

---
# The Deepfake Hydra: An empirical audit of open-weights deepfake models post-takedown 

**Authors**: Will Hawkins, Chris Russell, Brent Mittelstadt  

**Link**: [PDF](https://arxiv.org/pdf/2612.23104)  

**Abstract**: In May 2025 tens of thousands of downloadable model weights designed to generate images of specific identifiable people, mostly women, were removed by the Civitai platform. Over a year later we audit the impact of this takedown. We follow 34,439 deepfake models previously hosted on the site, finding that 99.3% were removed by Civitai. Using CivArchive, an index that tracks model files via SHA-256 hashes, we determine whether models continue to persist on other platforms. We show that 98.9% of deepfake models remain indexed online. A hash-identical mirrored file can be found for 83.5% of models, mostly found on two platforms: TensorFiles and Hugging Face. 50,767 mirrors in total are identified, with some models mirrored over 100 times. Although Hugging Face has taken sporadic enforcement action against deepfake models, more continue to be uploaded. This creates a "hydra effect" where deleted models persist through a web of mirrors. These results show that removal of weights from one platform does not ensure that they disappear from the ecosystem. We propose deploying and maintaining hash matching databases of model weights to combat this. A cross-industry hash-index could be an initial step to create friction for users seeking to access or share deepfake models. We discuss the open policy questions associated with our findings and proposals. 

---
# PreSight: Single-Pass Multimodal Pre-Encoding for Fast Multi-Rate Video Coding 

**Authors**: Ekrem Çetinkaya  

**Link**: [PDF](https://arxiv.org/pdf/2612.23093)  

**Abstract**: Modern block-based video codecs owe much of their compression efficiency to recursive partition trees and specialized intra and inter coding tools, evaluated exhaustively through rate-distortion optimization (RDO). Exhaustive search makes encoding expensive, especially in adaptive bitrate streaming where each title is encoded into a multi-rate ladder. Most learning-based fast encoders embed predictors inside the RDO loop, repeating inference for every quality level and typically targeting block partitioning alone. We present PreSight, a codec-agnostic pre-encoding framework that moves joint partitioning and coding-tool decisions outside the encoder. A compact vision-language model analyzes each frame once to extract global scene context shared across the bitrate ladder, modulating a lightweight block-level convolutional network via Feature-wise Linear Modulation (FiLM) to produce conservative, calibrated search restrictions through a thin external interface. Because the interface operates on generic spatial cells and binary tool flags, it applies across block-based hybrid codecs. Experimental results on Versatile Video Coding (VVC) show that PreSight reduces encoding time by roughly 41\% at under 0.75\% BD-rate overhead in All-Intra coding and by roughly 31\% at 2.1\% BD-rate overhead in Random-Access coding. 

---
# Temporal Processing with Delays in Spiking Neural Networks for Intracortical Phoneme Decoding 

**Authors**: Aleksandra Wisniewska, Jun-Young Kim, Seo-Hyun Lee, Seong-Whan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.23091)  

**Abstract**: Spiking neural networks (SNNs) have recently shown promising results for efficient intracortical phoneme decoding, with connection delays improving performance under constrained model capacity. However, the mechanisms through which these delays contribute to phoneme decoding remain unclear. In this work, we investigate how connection delays affect temporal information processing and phoneme decoding across three independent participants. We examine how much historical neural information is retained in hidden representations and how phoneme decodability evolves relative to estimated emissions under the connectionist temporal classification (CTC) objective. Our results show that delays substantially reduce phoneme error rates across all three participants, with relative reductions ranging from 9.9 % to 27.4 %. Furthermore, delayed SNNs retain more recoverable information about past neural activity and exhibit higher phoneme decodability before the corresponding CTC emission. These findings suggest that synaptic delays help preserve temporally distributed neural information relevant to phoneme discrimination, providing insight into their contribution to intracortical speech decoding. 

---
# Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention 

**Authors**: Wei Zhuo, Siqiang Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23088)  

**Abstract**: Large language models (LLMs) increasingly serve as general-purpose reasoning engines, yet they remain unreliable on graph computation tasks whose inputs are discrete, permutation-equivalent, and algorithmic. We propose TRACER, a post-training framework that turns LLMs into native graph computational solvers. Our central thesis is that graph computation failures arise from mismatches within the Transformer computation itself: token order obscures graph symmetries, self-attention is biased toward textual proximity instead of graph topology, and autoregressive decoding weakly constrains algorithmic traces. TRACER addresses these challenges at three coupled levels. At the input level, we introduce permutation-invariant graph encoding, which encourages the LLM to map different serialization variants of a graph to a shared internal graph representation, thereby preserving graph symmetries. At the representation level, we enhance self-attention with the Topology-aware Residual Attention mechanism to inject graph topological signals into the attention kernel. At the reasoning level, we employ process-reward RL to encourage faithful execution of graph algorithmic traces. Across linear-time, polynomial-time, and NP-complete graph tasks, TRACER delivers substantial gains over baselines. These results suggest that equipping LLMs with graph-aware internal computation offers a practical path toward reliable neural solvers for structured algorithmic reasoning. 

---
# FleetAlign: Aligning Embodied Multi-Agent Systems against Compounding Gray Failure 

**Authors**: Wonyong Jeong, Sowon Kim, Gunhee Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.23083)  

**Abstract**: Multi-Agent Systems (MAS), widely studied with language-model agents, are increasingly extending to embodied agents that collaborate toward a shared goal. In these systems, agents hand off physical work, and each agent builds on the state left by its predecessors. Small errors in the resulting physical states can persist across handovers and compound through subsequent work, jeopardizing the shared goal. We term this error propagation across successive handovers Compounding Gray Failure (CGF), as errors can remain undetected even when an agent considers its own work complete. Preventing CGF is particularly challenging in real-world online scenarios, where unknown future inputs make downstream feasibility difficult to assess using geometric algorithms or predefined geometric checks alone. Existing approaches use vision-language models and world models to assess completed work, monitor execution, or predict immediate action outcomes; these checks can detect local errors yet overlook how seemingly acceptable outputs compromise downstream work. Moreover, practical deployments may combine agents from different vendors accessible only as black boxes, limiting approaches that require inspecting or modifying the agents' internal models. We therefore introduce FleetAlign, a method that aligns black-box agents' decisions with the shared goal by planning across handovers under uncertainty about future inputs. It estimates whether choices keep the acting role's remaining work attainable and, when needed, compares rollouts over sampled future inputs using a world model predicting next states and violation probabilities. We also introduce CGF-Bench, a benchmark for evaluating error propagation across online physical handovers among embodied agents, and demonstrate that FleetAlign achieves lower mean CGF and task failure degree than all evaluated baselines at larger handover scales. 

---
# SpillScan: Black-Box Detection and Functional Reconstruction of Natural-Language Backdoor Triggers in LLMs 

**Authors**: Yichen Liu, Jinqian Jiang, Yang Luo, Qingni Shen, Zhixuan Huang, Zhonghai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23082)  

**Abstract**: Large language models (LLMs) are vulnerable to backdoor attacks that associate hidden triggers with attacker-specified behavior. Existing backdoor scanning and trigger inversion methods often require model internals, known targets, or exhaustive search over a vast discrete trigger space, limiting their applicability to API-only LLMs. Prior work has observed that natural-language triggers may remain effective under semantic variations, but this semantic spillover has not been systematically studied or exploited for black-box scanning. We systematically evaluate spillover across model architectures, trigger types, semantic relations, and target behaviors, showing that semantically related expressions can induce functionally consistent backdoor behavior. We hence develop SpillScan, a black-box framework for backdoor detection and trigger reconstruction. Rather than searching for exact trigger strings, SpillScan scans semantic neighborhoods and identifies candidates that induce coherent deviations across benign prompts relative to semantically distant controls. It then expands suspicious regions to reconstruct multi-token triggers or functionally equivalent expressions. Evaluations on 6 LLMs with 4 architectures across 2 attack settings show that SpillScan performs well in detection and reconstruction while substantially reducing query cost relative to exhaustive trigger search. 

---
# PreGuard: Pre-LLM Guardrails for Implicit Malicious Detection 

**Authors**: Yichen Sun, Tailun Chen, Yan Wang, Liheng Zheng, Qirui Liu, Bingyu Zhu, YueFeng Chen, Longtao Huang, Jianan Lin, Zhixuan Chu, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.23078)  

**Abstract**: Large Language Models (LLMs) have demonstrated remarkable capabilities, yet are vulnerable to generating harmful content, particularly when exposed to implicit malicious prompts that leverage seemingly innocuous terms with risk background knowledge. Existing guardrail approaches primarily focus on explicit harmful content but struggle with these implicit threats. We introduce the concept of Contextual Implicit Harmful Prompts and present ImplicitHarmBench, a novel benchmark of 10K prompts derived from 200 background events across 9 malicious categories that test guardrails' ability to detect implicit malice. Through causal analysis, we identify confounding factors in conventional guardrail approaches and propose PreGuard, a novel framework that incorporates external structured knowledge and reasoning paths as instrumental variables to overcome these limitations. PreGuard extracts entities from input prompts, retrieves associated background knowledge, and employs logical reasoning to assess potential harm. Comprehensive experiments demonstrate that PreGuard outperforms existing methods on ImplicitHarmBench while maintaining competitive performance on explicit harmful content detection. Our approach not only improves detection accuracy but also enables interpretable safety evaluations and refinement of implicit harmful prompts, establishing a robust defense for LLM applications. The code and data for PreGuard are provided in the software. 

---
# H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction 

**Authors**: Jiayang Wu, Yonghao Wu, Wensheng Gan, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23073)  

**Abstract**: Predicting future trajectories from GPS traces underpins intelligent routing, fleet dispatch, and traffic control. Real-world urban mobility observations, however, are highly unevenly distributed in space: major arterials are densely sampled, whereas residential streets and infrequent turns have few observations. Single-resolution encoders face a granularity tradeoff: fine grids capture street-level detail but yield unreliable estimates under sparsity, while coarse grids stabilize estimation at the cost of obscuring local route distinctions. Existing multi-scale methods process resolutions in parallel or merge them via flat concatenation, overlooking strict parent-child containment among regional, neighborhood, and local grids and struggling to separate trajectories that share a corridor before diverging. We propose Hierarchical Hyperbolic Learning for Multi-Scale Trajectory Prediction (H2MTP), a dual-geometry framework aligning each modality with its native manifold. Continuous kinematics and road topology stay in Euclidean space, while nested three-scale grids are embedded in a Poincare ball ($\kappa=-1$) whose exponential volume growth accommodates hierarchical branching. Hierarchical Scale Transmission (HST) cascades dense parent states downward via learned gates to reinforce sparse local cells without erasing local dynamics, while training-only Hyperbolic Multi-Scale Predictive Contrast (HMPC) aligns observed states with recorded continuations and repels feasible Dijkstra route alternatives across all three scales with zero inference overhead. Across six real-world datasets, H2MTP ranks first on 23 of 24 prediction metrics (reducing MAE by up to 21.9%) and all 12 masked recovery metrics, with the largest gains under sparse observations and winding routes. Code is available at this https URL. 

---
# From Undersampling to Latent Shifts: Characterizing Spatiotemporal Degradation Sensitivity of a Frozen V-JEPA Encoder in Accelerated Cardiac Cine MRI 

**Authors**: Christina Washington, Kishor Gupta, Khalil Shujaee  

**Link**: [PDF](https://arxiv.org/pdf/2612.23060)  

**Abstract**: Cartesian k-space undersampling reduces cardiac cine magnetic resonance imaging (MRI) acquisition time but introduces aliasing and loss of spatial detail. This study investigates how physical measurement degradation propagates into learned spatiotemporal representations using a frozen Video Joint-Embedding Predictive Architecture (V-JEPA 2.1). Using fully sampled cardiac cine sequences from the Ohio State Cardiac MRI Raw Data (OCMR) dataset, we apply controlled undersampling across acceleration factors and magnetic field strengths. We develop a quantitative framework for latent-space displacement, spatial error localization, and image reconstruction using a lightweight Vision Transformer decoder. We introduce the Latent Degradation Scaling Model (LDSM), an empirical power-law formulation relating the fraction of k-space measurements removed to global latent displacement. Global latent shifts closely track within-scan image degradation (PSNR, SSIM, and NMSE), with consistent trends across sampling masks, temporal contexts, encoder architectures, and magnetic field strengths. Spatial analysis distinguishes global degradation sensitivity from localized reconstruction error detection. Linear probing demonstrates that error information remains accessible within frozen representations, although image-domain cues achieve comparable or stronger performance. Decoder experiments identify a reconstruction fidelity ceiling even under fully sampled conditions. Adaptation primarily mitigates intensity bias, achieving PSNR approaching the zero-filled baseline at high acceleration factors. These findings provide a quantitative foundation for representation-aware reconstruction and reliability assessment in accelerated MRI. 

---
# PAIR-V: A Probe-Guided Agent for Optimizing Instruction Sequences and Register Use in LLVM 

**Authors**: Xiaoxiao Chen, Yihao Shen, Shan Cao, Zhiyuan Jiang, Sheng Zhou, Xueying Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23059)  

**Abstract**: As the microarchitectures of vector processors evolve to meet application needs, adapting compiler backends to exploit these changes requires substantial manual effort. We present PAIR-V, a probe-guided agent that automates LLVM backend optimization for vector processors through two complementary modules. The optimization opportunity identification module uses the target RTL to construct contrastive probes that compare the cycle counts of different, functionally equivalent instruction sequences. The false-dependence diagnosis module examines machine code after register allocation to test whether physical register reuse limits the gains from instruction scheduling. Using these findings and recurring patterns in workload code, the agent decides what to change in the backend and implements those changes as reusable patches. It refines the patches using correctness checks, machine-code inspection, and cycle measurements. With a budget of eight optimization rounds per target, the agent reduced LDPC decoding cycles by 33.20%-71.44% relative to the respective LLVM -O3 baselines in RTL simulations of four RISC-V vector processors: Ara, Venus, Saturn, and Spatz. We also observed cycle reductions on other communications workloads and on AI inference kernels. On all four targets, the agent with both modules enabled achieved a lower best-case decoding cycle count than either single-module variant or a direct agent given the same access to RTL, workload code, and performance feedback. 

---
# Scraping with Jev: hybrid web extraction with structured decisions 

**Authors**: Harshee Jignesh Shah, Vaibhav Mishra, Jiya Jignesh Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.23053)  

**Abstract**: A growing fraction of production data pipelines, retrieval systems, and language-model agents depend on structured information extracted from the public web. The dominant implementation calls a large language model (LLM) once per page to produce typed records. This substitutes inference workload for parsing workload: cost scales with traffic, outputs vary across runs, and the model occasionally emits values absent from the source page. We revisit classical supervised wrapper induction and pair it with a structured decision model (Jev) whose typed quality flag is used not just as a signal but as a dispatcher: pages Jev marks "healthy" are returned by the deterministic extractor; the rest are re-extracted with an LLM. On 8,000 held-out pages across all eight SWDE verticals, the dispatched hybrid achieves mean per-page F1 of 0.709, versus 0.591 for the deterministic extractor alone and 0.556 for zero-shot gpt-4o-mini alone through the same API gateway. A hierarchical bootstrap over sites and pages gives 95% CIs on the F1 difference of [+0.054, +0.191] against the deterministic baseline and [+0.106, +0.205] against the LLM baseline; both are strictly positive. Dispatch achieves this at $0.88 per 1,000 pages, roughly 2.3x cheaper than always calling the LLM. The ordering of per-page F1 by Jev's flag is monotonic in every vertical. We release the code and a Model Context Protocol tool. 

---
# Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models 

**Authors**: Arivazhagan Karunakaran, Mehul Motani, Evangelos Kontopantelis, Jose M. Valderas  

**Link**: [PDF](https://arxiv.org/pdf/2612.23052)  

**Abstract**: Background: Patient-reported outcome measures (PROMs) typically use standardized questionnaires that may not capture individual health experiences. Natural language processing offers opportunities to predict PROM scores from free-text patient narratives, but feasibility and data requirements remain uncertain. Objective: To evaluate transformer-based models for predicting EQ-5D-3L scores from patient narratives and examine the effects of sample size, narrative length, and data augmentation. Methods: This proof-of-concept study used synthetic patient narratives representing all 243 EQ-5D-3L health states. BERT, BioBERT, and DistilBERT were fine-tuned for regression using sample sizes of 100-850, narrative lengths of 100-1000 words, and different augmentation conditions. Performance was evaluated using fivefold cross-validation and additional datasets generated by ChatGPT and DeepSeek. Results: All models predicted EQ-5D-3L scores across the evaluated configurations. Optimal performance was achieved with 850 samples and 100-word narratives, yielding a mean squared error of 0.03 (95% CI: 0.02-0.04), mean absolute error of 0.13 (95% CI: 0.13-0.15), explained variance of 0.77 (95% CI: 0.64-0.77), and intraclass correlation coefficient of 0.85 (95% CI: 0.81-0.87). Shorter narratives generally outperformed longer narratives, while data augmentation improved predictive performance. Conclusions: Transformer models show promise for predicting EQ-5D-3L scores from synthetic patient narratives. Reliable performance was observed with as few as 250 samples of approximately 100 words each. These findings provide a methodological basis for AI-based PROM assessment, although validation using real patient-authored narratives is essential before clinical implementation. 

---
# From Description to Interactive VR Scene: An LLM Agent for Authoring Immersive Experiences 

**Authors**: Rongqian Chen, Allison Andreyev, Xuan Wang, Jianan Jiang, Bin Li, Tian Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.23044)  

**Abstract**: Authoring interactive immersive scenes for healthcare training and patient education today requires sustained collaboration between developers, 3D-modeling artists, and clinicians, putting immersive medical visualization out of reach for most domain experts. We present an LLM-based multi-module agent that turns a single natural-language description into a fully populated, interactive VR scene, lowering the authoring barrier from code and 3D tooling to natural language commands. A closed loop between a Python reasoning core and a Unity runtime combines a frontier-LLM planner with lightweight VLM critics grounded in three orthogonal screenshots. A separate interaction layer compiles affordances and story logic into a JSON so runtime response is LLM-free. Across fifteen diverse healthcare scenarios (45 trials), the agent recovers the correct object set in every scene at 5.1 frontier-LLM calls and 113 s per trial, and generates coherent multi-beat story lines averaging 5.0 beats per scenario. 

---
# Autonomous Intracardiac Echocardiography View Acquisition by Closed-loop Robotic Control from Catheter-tip Ultrasound 

**Authors**: Jaeyoung Huh, Young-Ho Kim, Ankur Kapoor, Puneet Sharma, Dorin Comaniciu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23042)  

**Abstract**: Intracardiac echocardiography (ICE) guides many cardiac interventions, yet acquiring and re-acquiring diagnostic views remains technically demanding and operator dependent because the imaging sensor is embedded in a flexible catheter moving within the beating heart. Here we present a closed-loop image-to-action robotic system for autonomous acquisition of clinically defined ICE views from catheter-tip ultrasound. Sequential ultrasound observations and a clinician-specified target view are used to estimate the current-to-target imaging relationship and generate catheter control updates. A modular perception-to-actuation architecture separates target-view inference from catheter actuation mapping, enabling operation across disposable catheter instances without external tracking during deployment, while a reliability estimate governs replanning and stopping. We evaluated the system using ICE images and reconstructed cardiac meshes from 858 clinical cases, benchtop catheter studies, a flow-driven cardiac phantom, and two in vivo porcine experiments. In retrospective clinical evaluation, predicted imaging fans localized target anatomies with mean center-to-fan distances of 6.5-11.3 mm across six target classes. In phantom experiments, the robot acquired target views within 1-3 closed-loop replanning iterations, and in vivo experiments reproduced target-view appearances under physiological imaging conditions. These results demonstrate the feasibility of closed-loop ultrasound-driven robotic control for automated ICE view acquisition and recovery. 

---
# MPMMine Leaderboard: a platform for systematic evaluation of Mathematical Programming model mining algorithms 

**Authors**: Tomasz P. Pawlak, Rafał Stachowiak  

**Link**: [PDF](https://arxiv.org/pdf/2612.23039)  

**Abstract**: Constraint Acquisition and Mathematical Programming (MP) model mining from domain knowledge artifacts have been reported in ways that are hard to compare and reproduce. This is due to the absence of broadly accepted experimental protocols, the use of bespoke benchmarks, ad-hoc quality measures, incompatible data formats, and differing MP model representations. This paper presents the MPMMine Leaderboard, a benchmarking and reporting platform that supports fair, reproducible, and statistically grounded comparisons of MP model-discovery approaches based on a common experimental basis. It runs each algorithm inside an isolated container, using a lightweight adapter to map standardized training data into implementation-specific input formats and to translate the mined MP models back into MiniZinc. Benchmarks come from the MPMMine dataset and can be executed either locally or on distributed clusters via Slurm. Evaluation uses k-fold cross validation over multiple ground-truth formulations, parameter instances, and training-set sizes, yielding informative measures along with aggregated means and confidence intervals. The platform enables researchers to study how much MP model structure can be recovered from different types of domain knowledge, such as solutions, non-solutions, natural-language descriptions, and combinations of these artifacts. It also provides an evaluation infrastructure for testing new methods against established results, supporting regression testing, ablation studies, and reproducibility. It allows controlled comparisons of otherwise incompatible implementations of entirely different approaches, including symbolic methods, evolutionary search, formal techniques, and generative AI. 

---
# Blockchain-Enabled P2P Energy Trading in Interconnected Microgrids Using Hybrid PSO-DE Optimization 

**Authors**: Iulia Olivia Cipleu, Viorica Rozina Chifu, Cristina Bianca Pop, Tudor Cioara, Ionut Anghel  

**Link**: [PDF](https://arxiv.org/pdf/2612.23029)  

**Abstract**: The increasing penetration of distributed renewable energy sources has intensified the need for flexible and decentralized coordina- tion mechanisms in interconnected microgrids. Peer-to-peer (P2P) energy trading provides a promising solution by enabling local energy exchanges and reducing dependence on the main grid. However, existing approaches often focus on different aspects of P2P energy trading, while the integration of trading optimization, technical feasibility, and transaction execution within the same operational framework remains less explored. To address this challenge, this work proposes a decentralized two level framework for P2P energy trading that combines constraint-aware off-chain optimization with blockchain-based transaction execution. A hybrid Particle Swarm Optimization - Differential Evolution (PSO-DE) algorithm dynamically identifies feasible seller-buyer pairs and determines bilateral energy exchanges while considering network losses, inverter efficiency, storage constraints, battery SoC, and short-term production and demand estimates. The resulting trading decisions are transferred to a Blockchain-Based Coordination Layer (BCL), where smart contracts validate, record, and settle transactions in a decentralized and auditable manner. Simulation experiments involving 50 interconnected microgrids show a 45% reduction in energy imported from the main grid and an average stability level of 90.083%, demonstrating the effectiveness of the proposed framework under time-varying operating conditions 

---
# Albus: Network-Aware Expert Localization and Dynamic Balancing with Unified Scheduling for MoE Serving 

**Authors**: Xuhao Lu, Kaidi Fu, Jianchao Tan, You Wu, Pingwei Sun, Yuchen Xie, Xunliang Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.23026)  

**Abstract**: Mixture-of-experts (MoE) models expand the capacity of large language models by increasing the number of expert parameters while activating only a small subset for each token. This sparse activation allows model capacity to grow without a proportional increase in per-token computation. The resulting growth in model size increasingly requires serving systems to distribute experts across multiple nodes, where fast intra-node links and slower inter-node connections form a hierarchical network. Compared with single-node serving, this deployment amplifies cross-node communication costs and GPU load imbalance, limiting the inference efficiency of large MoE models. Existing load-balancing methods alleviate imbalance through redundant expert placement but do not sufficiently integrate hierarchical network topology into their load-balancing optimization. We present Albus, a system that jointly optimizes communication and load balancing for MoE inference on hierarchical networks. Albus introduces expert-locality enhancement and communication-aware load balancing to optimize routing and redundant expert placement. It combines these innovations with predictive scheduling and expert-replica prefetching adapted to hierarchical networks, forming a complete execution pipeline for MoE serving. Evaluations on GLM-4.7 and DeepSeek-R1 show that Albus maintains comparable accuracy to native inference across six benchmarks covering knowledge, reasoning, language understanding, and truthfulness. Compared with native SGLang inference, Albus achieves a 1.71x prefill speedup and 1.56x decode throughput. 

---
# AudioLoop: Program-Guided Iterative Reasoning Over Long-Form Speech 

**Authors**: Akhil Pothanapalli, Shuubham Ojha, Harshit Rajgarhia, Asif Shaik, Rachuri Lokesh, Abhishek Mukherji  

**Link**: [PDF](https://arxiv.org/pdf/2612.23024)  

**Abstract**: Current audio-language models (ALMs) degrade on long-form speech even when recordings nominally fit their context windows. We introduce AudioLoop, a task-conditioned, program-guided framework in which a root language model writes code to segment a recording, invoke localized audio or text sub-models, and accumulate evidence in a persistent execution environment. Across multi-hop debate question answering, contradiction detection, prosody trajectory estimation, and open-domain speech question answering, we compare memory persistence, segmentation strategy, and input modality. Persistent and context-aware configurations outperform stateless uniform processing, and direct audio reasoning is most valuable when the task depends on prosody rather than lexical content. Compared with single-pass full-context inference, structured iterative processing is competitive on multi-hop reasoning and substantially stronger on prosody trajectory estimation and contradiction detection, while exposing localization and evidence aggregation as controllable interfaces. We additionally release IQ2-QA, 39 multi-hop questions annotated over existing Intelligence Squared debate recordings. These results position external memory and audio tools as a practical interface for long-context speech reasoning; extending the framework to reusable memory and open-ended queries is the natural next step. 

---
# Synthetic Relational Priors (SRP) for Enhancing Relational Foundation Model Pretraining 

**Authors**: Xuanming Hu, Kyaw Hpone Myint, Pragya Srivastava, Alexandre G.R. Day, Pranab Mohanty, Giri Iyengar  

**Link**: [PDF](https://arxiv.org/pdf/2612.23023)  

**Abstract**: Privacy restrictions make large-scale access to real-world relational databases difficult, creating a critical data bottleneck for pretraining Relational Foundation Models (RFMs). While synthetic generators like PLUREL offer a workaround by creating databases from scratch, their simplified treatment of foreign-key connectivity, temporal dynamics, and missing values fails to capture the complex structural and distributional patterns of real datasets. To address this, we propose Synthetic Relational Priors (SRP), a novel framework for synthesizing relational databases that jointly models graph geometry and data distributions. SRP captures heterogeneous foreign-key connectivity using degree-corrected popularity parameters, models irregular temporal dynamics through continuous event-time sampling, and generates informative missingness using mixed mechanisms. Our results confirm that SRP successfully replicates real-world heavy-tailed topological structures, bursty temporal patterns, and diverse missingness behaviors. Quantitatively, SRP reduces an adversarial discriminator's detection AUROC by 4\% compared to the baseline, indicating that the synthesized relational structures and temporal patterns are significantly harder to differentiate from real-world data. Finally, when used to pretrain Relational Transformers, SRP consistently improves downstream zero-shot classification and regression performance, demonstrating its superior utility for scalable representation learning. 

---
# The Social Mind of LLMs: Psychometric and Decision Bias Profiling of Large Language Models 

**Authors**: Ana Jovančević, Anarosa Alves Franco Brandão, Thais Rodrigues Neubauer, Renato Otávio de Sá Freire, Philip Warncke, Sarajane Marques Peres, Fabio Gagliardi Cozman, Ivana Pedović, Michael Quayle  

**Link**: [PDF](https://arxiv.org/pdf/2612.23021)  

**Abstract**: As AI psychometrics expands, human psychological inventories are increasingly applied to Large Language Models (LLMs). This study examines whether explicit questionnaire scores in LLMs reflect human-like latent psychological structures and predict implicit decision biases. Three LLMs (Llama, GPT, and DeepSeek) were evaluated across 100 repeated runs. Explicit measures used were the Big Five Inventory, the Ambivalent Sexism Inventory, and classical and modern prejudice scales toward immigrants. Prompts varied by language (English vs. Portuguese), cultural context (Ireland vs. Brazil), and persona framing (neutral, privileged, marginalized). Implicit bias was measured via simulated hiring decisions across six occupations, with candidates differing in gender, socioeconomic background, and migration status. LLMs did not reproduce human latent psychological constructs under standard validity (confirmatory factor analysis, nomological network) and reliability (internal consistency) analyses. Response-profile stability emerged as a more suitable reliability metric for AI systems. Hiring simulations revealed substantial biases: all models showed anti-immigrant attitudes. Llama displayed strong gender-role stereotyping and systematically excluded immigrant candidates. DeepSeek consistently favoured native men, and GPT bias varied by language across leadership and technical roles. Although inter-trait correlations did not replicate human nomological networks, explicit scores, including hostile and benevolent sexism and classical racism, significantly predicted candidate selection, revealing intersectional stereotyping. Human psychological questionnaires should not be applied directly to LLMs. We recommend prioritising response-profile stability metrics, item-level analyses, and AI-specific psychometric validation. 

---
# QSTSENet: Lightweight Quantum Hybrid Architecture for EEG-based Cognitive Workload Detection 

**Authors**: Gourav Siddhad, Laura Alejandra Martinez-Tejada, Natsue Yoshimura, Partha Pratim Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.23012)  

**Abstract**: Cognitive workload classification from electroencephalography (EEG) underpins brain-computer interfaces (BCIs) for operator monitoring, yet conventional deep CNN models carry parameter counts that impede edge and near-term quantum deployment. This study proposed QSTSENet that compresses EEG features through a spatial-first squeeze-and-excitation network before projecting them into a four-qubit variational quantum circuit (VQC) executed on a PennyLane state-vector simulator. On the IEEE STEW dataset, QSTSENet achieved competitive performance, with 74.9% accuracy and 74.8% macro-F1 on binary rest-vs-multitasking classification, while requiring only 1,687 parameters (6.6 KB) and 340.88K FLOPs, reducing computational cost by more than 95% compared with EEGConformer (96.8% fewer FLOPs and 97.9% smaller model size). In contrast, the quantum-centric QSyncNet architecture remained at chance-level performance (50.0%), consistent with training difficulties potentially associated with barren plateaus. Overall, QSTSENet achieved a favorable performance-efficiency trade-off, providing competitive EEG decoding performance with substantially lower computational cost and highlighting the potential of hybrid quantum-classical approaches for resource-efficient EEG decoding. 

---
# Multimodal Learning Analytics for Engagement Pattern Recognition in Collaborative Learning 

**Authors**: Stella Xin Yin, Zhengyuan Liu, Dion Hoe-Lian Goh, Nancy F. Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23008)  

**Abstract**: Understanding student engagement in collaborative learning environments requires capturing multimodal interactions that unfold dynamically over time. Traditional assessments rely on static, outcome-based measures that fail to reveal the underlying mechanisms of active learning. While recent advances in multimodal learning analytics (MMLA) have begun addressing these limitations, existing approaches mainly focus on individual learners, prioritize visual signals over conversational dynamics, and reduce rich behavioral data to numerical predictions. In this paper, we address these gaps by introducing a novel hierarchical MMLA framework that leverages large language models to dynamically recognize engagement patterns in collaborative settings. Our approach moves beyond static scoring by integrating verbal dialogue and non-verbal behavioral cues, and identifies and represents evolving engagement trajectories in an interpretable, descriptive form. We demonstrate the framework's effectiveness on a dataset of 1,072 video recordings from 13 groups performing 102 pair-programming tasks in a computational thinking course. Results show that the framework effectively extracts and aggregates multimodal features to track engagement patterns. Our work presents a novel method for gaining actionable, data-driven insights into collaborative learning processes, with significant implications for pedagogical practice and intervention design. 

---
# Human-LLM Workflows in Knowledge Engineering: Patterns, Design Dimensions and Opportunities 

**Authors**: Lise Stork, Yihang Zhao, Antonio De Santis, David Corsar, Alexis Ellis, Arpita Gado, Dmitrii Orlov, Cogan Shimizu, Nasim Shirvani-Mahdavi, Elena Simperl, Milan Markovic  

**Link**: [PDF](https://arxiv.org/pdf/2612.23005)  

**Abstract**: Knowledge Engineering (KE) requires knowledge engineers and subject matter experts (SMEs) to collaborate effectively to translate human expertise into formal semantic representations, a process that is difficult, time-consuming, and costly. Hybrid workflows that integrate large language models (LLMs) with human expertise aim to combine the complementary strengths of each: seeking to enhance reliability while improving scalability. Fully realising this potential, however, requires a more systematic consideration of how work is decomposed, allocated, and coordinated across human and LLM agents. This paper examines hybrid human-LLM workflows through the lens of crowdsourcing and human-AI interaction research, two fields that have studied these questions extensively. We derive design dimensions and operationalise them as a coding scheme for annotating hybrid KE workflow papers. Our analysis of 25 papers reveals that in current practice, workflows are predominantly sequential pipelines organised around coarse-grained tasks that mirror conventional KE methodology steps. Humans act primarily as operators and reviewers of LLM-generated content rather than as equal collaborators, parallel redundancy, which is a key quality mechanism in crowdsourcing, is largely absent from LLM generation steps, and task decomposition remains underexplored, limiting opportunities for targeted human oversight and quality control. Based on our analysis, we discuss gaps and underexplored design opportunities for hybrid KE workflows. 

---
# Self-Supervised Channel Charting from RSRP-Only Measurements of Commodity 5G Terminals 

**Authors**: Jiqin Zhang, Zihan Zhang, Mingxing Gu, Kun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23003)  

**Abstract**: Most channel charting methods use channel state information unavailable in commodity 5G terminal logs. We investigate charting from the sparse reference signal received power (RSRP) measurements reported by these terminals. A recurrent encoder maps five-frame windows of normalized RSRP and observed-cell masks to a two-dimensional chart. Training uses temporal smoothness, variance and covariance penalties,and a gyroscope turn-angle loss, without position labels in the optimization objective. Experiments use two indoor 5G datasets collected with a commodity phone. In the larger scene, the median error after global chart alignment is 2.53 m, compared with 3.21 m for principal component analysis. A leave-day-out evaluation gives 2.46 m, although data from those days had already informed preliminary design choices. Comparisons with matched input windows identify temporal smoothness as the main source of improvement: linear slow feature analysis reaches 2.96 m, and a multilayer perceptron trained with the same objective performs similarly to the recurrent this http URL the gyroscope targets with zeros yields essentially the same results, indicating that the turn loss mainly regularizes smoothness in these datasets. The observed-cell mask improves accuracy in the hall but slightly worsens it in the office. These results support RSRP-based charting while showing that the benefits of sensor information and missingness features depend on the measurement setting. 

---
# An Adaptive EEG Learning Framework for Early Mild Cognitive Impairment Detection Using Knowledge Distillation 

**Authors**: Aditya P Kamath, Xiaohui Tao, Taotao Cai, Prabal Datta Barua, Abdulkadir Sengur  

**Link**: [PDF](https://arxiv.org/pdf/2612.23001)  

**Abstract**: Early and accurate detection of Mild Cognitive Impairment and Dementia remains an open issue in electroencephalogram (EEG)-based decision support systems. In this article, the researchers introduced an end-to-end adaptive EEG classification framework that combines multi-branch feature learning with knowledge distillation to improve the accuracy of classifying Normal, Mild Cognitive Impairment (MCI), and Dementia. They developed the framework to learn EEG features from multichannel resting-state EEG signals. The researchers used the EEG signal with three branches: graph-based Chebyshev graph convolutional features, temporal convolutional features, and graph wavelet features. They then fused the features using a teacher-student classification framework. The Teacher network guides the student network using cross-entropy, knowledge distillation, and feature-matching losses. The framework was tested on the CAUEEG-Dementia database using both multiclass and binary classification. Using 10-fold cross-validation, the Teacher and student networks achieved accuracies of 94.94% and 94.88%, respectively. In the binary classification task, the Student model achieved a mean accuracy of 95.89 $\pm$ 0.29%, sensitivity of 97.00 $\pm$ 0.47%, specificity of 93.81 $\pm$ 0.83%, precision of 96.71 $\pm$ 0.42%, and F1-score of 96.86 $\pm$ 0.22% over 10 runs. The ablation results further revealed that temporal modeling was the most critical component of the proposed framework, while the graph-based branches provided supporting contributions. The results demonstrate the proposed framework's ability to provide a stable, accurate, and interpretable solution for EEG-based classification of MCI, Normal, and Dementia conditions. It further demonstrates the potential benefits of combining adaptive feature learning and teacher-student optimization for cognitive impairment detection. 

---
# RoSC: Robust Semantic Communication for Cross-Modal Retrieval 

**Authors**: Yiming Du, Jian Li, Ziyu Wang, Mustafa Ibrahim, Rui Ning, Daniel Takabi, Shuai Hao, Lusi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22995)  

**Abstract**: Cross-modal retrieval over distorted wireless channels remains a key challenge in semantic communication (SemCom) systems. Although models such as CLIP achieve strong retrieval performance under clean conditions, their performance degrades substantially when channel noise disrupts cross-modal similarity relationships, particularly in low-SNR regimes. To address this issue, we propose Robust Semantic Communication (RoSC), a framework that improves the noise resilience of cross-modal retrieval without modifying pretrained encoders. Specifically, RoSC employs a lightweight shared residual adapter to refine semantic features before transmission, improving their adaptability to channel distortion while preserving cross-modal alignment. We further introduce a batch-level SNR-aware noise injection strategy during training, enabling the model to generalize across a wide range of SNR conditions without SNR-specific fine-tuning. RoSC is backbone-agnostic and can be readily integrated with different CLIP variants while keeping their pretrained encoders frozen. Extensive experiments show that RoSC learns robust and discriminative representations, consistently improving both image-to-text (I2T) and text-to-image (T2I) retrieval performance across diverse SNR conditions. 

---
# Cascade-Balanced Optimization: Learning to Interact with Rules for E-commerce Relevance Modeling 

**Authors**: Xizi Luo, Xiangjiang Tang, Yifan Ma, Li Huang, Weida Zhu, Renqian Zhang, Zian Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.22992)  

**Abstract**: E-commerce search relevance often depends on fine-grained domain rules, yet existing large language model approaches typically determine rule use through prompting, external retrieval, or reward design. We introduce a learned rule interaction mechanism in which the model selects applicable rules for each query-item pair from a compact index, and the environment returns their full texts for subsequent reasoning and staged decisions. The resulting structured trajectories vary substantially in both component length and decision depth, causing standard token-level objectives to implicitly couple optimization weight with token count and trajectory depth. To address this issue, we propose Cascade-Balanced Optimization (CBO), which hierarchically normalizes objectives across semantic units and active decision stages. We instantiate CBO for both supervised fine-tuning and group relative policy optimization. On an industrial benchmark containing 60K query-item pairs, our method achieves 85.83% accuracy and 83.77% Macro-F1, outperforming the strongest structured reinforcement learning baseline by 1.24 and 1.53 points, respectively. Ablations support the contributions of learned rule interaction, cascade-balanced aggregation, and dynamic sampling. 

---
# Measure Once, Search Anywhere: Cross-GPU Energy Prediction for Sustainable Model Design 

**Authors**: Zeyu Yang, Wes Armour  

**Link**: [PDF](https://arxiv.org/pdf/2612.22986)  

**Abstract**: The energy a deployed vision model consumes is determined jointly by its architecture and by the GPU it runs on---yet designing models for a target device today requires measuring candidates on that device. We present MOSA (Measure Once, Search Anywhere), a hardware-aware model-design framework whose energy oracle is measured once, on a pool of reference GPUs, and thereafter transfers to unseen devices without any further profiling. A PCA-based anomaly router decides from hardware specifications alone whether a target GPU should be served by a gradient-boosted tree or by an ensemble of tabular transformers, keeping cross-GPU energy prediction below 10% MAPE on devices unseen during training. Accuracy is estimated without any candidate training via a log z-score ensemble of zero-cost proxies. Together, the two surrogates allow a multi-objective evolutionary search to operate under a hard Joule budget for a GPU the practitioner does not yet own, returning Pareto-optimal ConvNets in under 30 minutes on a single workstation. Trained on ImageNet-1K under a unified recipe, the discovered models consume roughly 40% less energy at matched accuracy---or gain 2.5% top-1 accuracy at matched energy---relative to strong efficient baselines. 

---
# FinOps over Heterogeneous Systems: Enabling Agentic Workflows via GraphQL 

**Authors**: Ngoc Phuoc An Vo, Manish Kesarwani, Ruchi Mahindru, Chandrasekhar Narayanaswami  

**Link**: [PDF](https://arxiv.org/pdf/2612.22973)  

**Abstract**: FinOps (Finance + Operations) involves analyzing and optimizing cloud infrastructure costs using data that is distributed across multi- ple heterogeneous systems, including cloud providers, observability platforms, and financial tools. These sources differ in schema, access patterns, and semantics, making it challenging to perform unified analysis and derive actionable insights. In this paper, we present a FinOps agent designed to operate over such heterogeneous data environments. Our approach inte- grates a GraphQL-based abstraction layer to unify access across data sources, enabling structured and consistent data retrieval. On top of this unified interface, we leverage large language models to translate natural language queries into executable GraphQL queries and to orchestrate multi-step analysis workflows. We demonstrate how this combination allows users to perform complex cost analysis and optimization tasks through natural lan- guage interactions, while maintaining alignment with the underly- ing data schemas. We further evaluate the system across multiple models and scenarios, focusing on the correctness of query genera- tion, execution reliability, and the quality of derived insights. Our results highlight both the effectiveness and the limitations of agentic approaches in real-world FinOps settings, emphasizing the importance of schema grounding and structured data access in improving reliability. 

---
# Unsupervised Learning of Self-Consistent Dual Prices for Column Generation 

**Authors**: Xinyuan Zhang, Hongli Li, Yang Yu, Satish Ukkusuri, Xinwu Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.22972)  

**Abstract**: Column generation (CG) underpins algorithms for large-scale integer programming by generating columns without explicitly enumerating the full column pool. A fundamental challenge for CG is primal degeneracy in the restricted master problem (RMP), which can lead to repeated costly pricing subproblems that change dual prices without improving primal objective. To address this issue, we propose an unsupervised learning framework that trains a neural network to predict self-consistent dual prices (SCDP), whose displacement from the current RMP dual agrees with the ascent step over the dual objective induced by their own pricing responses. We prove that, at exact self-consistency, following SCDP guarantees sufficient ascent on the smoothed full-dual bound, thereby closing primal-dual gap even when the RMP objective stalls. We derive a proximal loss function from the smoothed full-dual objective and obtain its gradient directly from perturbed pricing responses, enabling gradient-based training. To make training practical, we establish that an unbiased gradient estimate can be obtained with a single perturbed pricing solve per training iteration. At deployment, the trained network predicts dual prices to guide column discovery, while exact pricing at the RMP dual preserves LP optimality. Experiments demonstrate runtime reductions of 63%, 94%, and 47% on the capacitated vehicle routing problem, its variant with time windows, and the cutting stock problem, respectively. 

---
# AI-assisted Validation of Inverter-based Resource Dynamic Models: The AIMS Model Quality Testing Framework 

**Authors**: Dipayan Banik, Shirin Massoumi, Zach Mooneyhan, Sridhar Bala Subramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.22971)  

**Abstract**: The rapid growth of inverter-based resources (IBR) has changed transmission interconnection studies. As IBRs now dominate interconnection queues across North America, the model quality testing (MQT) process required to validate dynamic models in PSS/E and PSCAD has become a primary bottleneck. Manual validation is time-intensive and prone to inconsistency across engineering teams. By the end of 2023, over 12,000 active projects representing approximately 2,600 GW were awaiting interconnection study completion, with a median time-in-queue approaching five years. This paper presents the Automated Interconnection Management System (AIMS) Model Validation Framework, an AI-assisted tool that automates the MQT test suite required for IBR interconnection approval. The system ingests PSS/E and PSCAD dynamic models and executes flat start, low- and high-voltage ride-through (LVRT/HVRT), small voltage and frequency disturbance, system strength, phase angle jump, and frequency step tests, aligned with ERCOT MQT requirements and adaptable to other ISO/RTO frameworks. We describe a file-routing layer that separates PSS/E and PSCAD bundles, an orchestrator that runs both simulators concurrently, a channel-alignment layer that normalizes signal names and point-of-interconnection scoring, and a multi-agent AI layer comprising a router with comparison, summary, and question-answer sub-agents. The AI layer fuses deterministic metrics (Pearson correlation, normalized RMS error, peak/mean deviation) with a large language model verdict to produce pass/fail decisions with a calibrated confidence score. A walkthrough demonstrates the pipeline on a representative HVRT scenario. Near-term priorities include expanded ISO/RTO compatibility and broader generation-technology coverage, alongside the reproducibility and audit requirements that distinguish acceptable AI use in regulated interconnection studies. 

---
# Pushdown Is Not Free: A Small-Scale Measurement of Storage-Side PII Redaction in Text-Cleaning Pipelines 

**Authors**: Feilian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22970)  

**Abstract**: Text-cleaning pipelines for LLMs increasingly face a compliance requirement: PII must be redacted before raw documents leave storage. The cheapest placement that satisfies it pushes only the redaction step onto storage nodes. We measure that minimum price on a FineWeb-style pipeline (20k documents, synthetic PII at three densities, n=3 per cell, n=6 for the d10 pull-everything baseline): redaction-only pushdown costs 1.19x time-to-ready at a 25% storage CPU quota under sequential execution, and 0.95x with chunked streaming, while pushing the whole pipeline costs 3.45x at the same quota. A calibration of the CPU throttler shows it grants more CPU than the nominal quota (effective quota 0.29 at nominal 0.25); refit on effective quotas, the pipeline's compute intensity is 9.6 s/MB, and a first-order model shows full pushdown cannot win above about 0.90 Mbps at 52% effective quota (nominal 50%). The redactor matters more than the placement: replacing regex redaction with NER redaction (Presidio) costs 54x the pull-everything baseline. Code, data, and analysis scripts are public; every number in this paper is generated by the repository's scripts. 

---
# Client-Side Measurement of Free-Tier LLM Inference: Server-Side TTFT Tails and Reasoning Overhead across Three Providers 

**Authors**: Feilian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22965)  

**Abstract**: From 6,604 client-side probe samples (2026-09-25 to 2026-09-29, one request per provider every 3 minutes; Groq gpt-oss-20b, Gemini flash-lite, Mistral ministral-3b) we report a three-way 429 forensics result. Groq's 36.2% refusal rate is our own 200k/day token-quota exhaustion: the probe oversubscribed its token budget 1.52x (631.3 tokens/request = ~317 requests/day vs 480/day cadence). Gemini's 23.6% refusals are free-tier request-quota exhaustion, episodic by day; the probe's ~480 requests/day cannot exhaust the 500/day limit alone, and per-day cumulative analysis mathematically requires a co-consumer, matching other experiments' logs. Mistral's single 429 is genuine provider-side backend_out_of_capacity. A fourth phenomenon is genuinely provider-side: on 09-28 Gemini returned 107 HTTP 5xx, 11 timeouts, 71 slow samples with zero 429s, a 5xx storm peaking 06:00-09:00 PDT, then a slow-tail episode peaking 11:00-14:00 PDT. This forces an explicit retraction: our earlier headline that Gemini daytime service is much worse than nighttime was a quota artifact; the smooth aggregate hourly 429 gradient is a mixture artifact of quota-dirty days, a provider-incident day and quiet days. What survives is the fat tail among successful requests: 9.8% of successful Gemini samples exceed 10 s TTFT (151 of 1,547; p99 44.8 s, 95% CI [31.7, 61.8] s; 12 h bins swing 2.3% to 28.8%), concentrated on new-schema samples (12.92% vs. 6.60% slow, non-overlapping CIs), so the added pre-probe handshake remains a confounder we cannot rule out. Groq pays a median 574 ms reasoning-token prefix, about half its visible TTFT; Mistral is failure-free at 99.9% success. Contribution is methodological: 429 response bodies plus per-day cumulative analysis plus cross-experiment logs, for separating self-inflicted quota exhaustion from genuine provider-side throttling. Free-tier only, client-clock measured. 

---
# Accelerated Predictive Coding Networks via Direct Kolen-Pollack Feedback Alignment 

**Authors**: Davide Casnici, Martin Lefebvre, Justin Dauwels, Charlotte Frenkel  

**Link**: [PDF](https://arxiv.org/pdf/2602.15571)  

**Abstract**: Predictive coding (PC) is a brain-inspired optimization algorithm for training neural networks relying on local updates, thereby enabling parallel learning across layers. However, its practical implementations face two key optimization challenges: the error signal must still propagate from the output to early layers through multiple inference-phase steps, and it decays exponentially during this process, leading to vanishing updates in early layers. We propose direct Kolen--Pollack predictive coding (DKP--PC), a PC variant that addresses both error delay and exponential decay while preserving update locality. It enables direct error transmission from the output layer to all hidden layers by leveraging direct feedback connections, learned using the DKP update rule. This results in an optimization algorithm that decouples error propagation from network depth, achieving a theoretically depth-independent error propagation time. Empirically, compared to standard PC and some of its variants, DKP--PC reduces training time and computational overhead while performing comparably or better across different benchmarks. In the most complex scenario, that is, a ResNet-18 network trained on Tiny ImageNet, it achieves a $5\%$ absolute improvement in test accuracy while reducing training time by over $40\%$, compared to the best PC variant. In addition, we demonstrate that DKP--PC's parallel execution enables training speedups compared to backpropagation on fully-connected networks. 

---
