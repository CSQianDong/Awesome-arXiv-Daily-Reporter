# Sampling a Language Model by Perturbing Its Weights 

**Authors**: Akshat Gupta, Alexander Lu, Janice May Lin, Marquita Ellis, Leshem Choshen, Gopala Anumanchipalli, Chun-Liang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27227)  

**Abstract**: Language models do not have to be sampled in token space alone. They can also be sampled in weight space. Sampling from a language model usually means drawing tokens from its output distribution while the weights stay fixed. We instead do the reverse: we perturb the weights of a model, in effect drawing an entire model from a distribution of models centered around the original, and always pick its top-1 prediction. We call this process weight-space sampling, and show that the generations using weight-space sampling perform similar to standard token-space sampling. First, we define a model's top-1 distribution, the frequency with which each token is the top-1 prediction of nearby models, and show that it closely matches the original model's token distribution at some temperature. The top-1 distribution is found by adding isotropic Gaussian perturbations to the original model weights. Second, we show that larger perturbation magnitudes are best matched by higher temperatures, making weight-perturbation magnitude a direct knob for controlling the amount of stochastic variation produced by weight-space sampling. Third, we show that this correspondence extends beyond single-token sampling. In test-time scaling experiments on code and math benchmarks, weight-space sampling reaches similar accuracy to token-space sampling, solving largely the same problems. Finally, we show that perturbing only the normalization layers, which hold less than 0.01% of the parameters in the models we study, recovers most of the variation achieved by perturbing the entire model, giving a parameter-efficient path towards weight-space sampling at test time. With this work, we recast language model sampling from being a choice among tokens to a choice among nearby models. 

---
# Unit Tests for Circuit Boards: Closing the Feedback Loop for AI Hardware Design 

**Authors**: Ruirong Huang, Zhe Ou, Jienan Chen, Zihan Wang, Renjie Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.27211)  

**Abstract**: AI agents can design circuit boards, but they have no unit tests to check their own edits. Design-rule checks cover only the fabricator's geometry rules, not the limits in each part's datasheet, so violations of those limits surface weeks later on a built board. We present PCBUnit, a harness that gives circuit boards unit tests. Our key observation is that the test oracle is already written in datasheets and standards. The harness gives each part a cell per physics category, an agent fills in the failure modes and their quoted limits, and each simulated reading carries an error band. What simulation cannot decide becomes safe bench steps. The agent writes each simulation, but the harness computes the error band and grades the reading, so the agent cannot grade its own test. On 15 open-source boards, PCBUnit checked 2.8 times as many parts as a bare agent given the same simulators and datasheets, quoted every limit from the page it cited and took 25 times as many verdicts from validated simulators. Its bench plans would leave 0.1% of the risk (vs. 82%), with no step that could damage the board. More details can be found at this https URL. 

---
# CyberMaze: Automatically Crafting Multi-Host CTF Scenarios for AI Agents 

**Authors**: Giovanni Dettori, Matteo Boffa, Danilo Giordano, Marco Mellia, Than Bui Minh, Dario Rossi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27096)  

**Abstract**: Single-target benchmarks offer limited insight into how LLM-based penetration testing agents combine exploration and exploitation across hosts. We present CyberMaze, a framework that automatically converts existing vulnerable environments into reusable capture-the-flag (CTF) challenges. It assembles them into multi-host scenarios with configurable topologies and access dependencies and collects execution traces from both the agent and its environment. We use CyberMaze with DeepSeek V4.1 Flash to generate CTF challenges from 50 vulnerable environments. We then evaluate OpenCode with the same model in controlled scenarios that vary one factor at a time. The agent writes scripts to automate repetitive traversal and exploitation, avoids cycles, and backtracks when a route is blocked. Decoy hosts increase exploration effort, and discovering credentials before the corresponding hosts are reachable can hinder scripted traversal. To test how well the agent combines these capabilities, we select four targets it consistently solves in isolation and embed them in heterogeneous mazes. We add side branches to increase maze size while preserving the original access dependencies. Flag retrieval falls from 12 of 12 runs in isolation to 10 of 12 in 10-host mazes and 4 of 12 in 30-host mazes. Across maze sizes, execution traces show that the agent reaches the flag host in 13 of the 20 failed CTF-maze runs. Success in isolation can therefore overstate how reliably an agent recovers flags across hosts. 

---
# From Actions to Agents: Constructing canonical percept-action loops from causal models 

**Authors**: Joséphine Pazem, Hans J. Briegel, Lukas J. Fiderer  

**Link**: [PDF](https://arxiv.org/pdf/2612.27078)  

**Abstract**: Characterizing natural and artificial systems in terms of their agential properties is an interdisciplinary challenge. Part of the difficulty is that, even for the same observable process, what we regard as the agent can depend on the scale of organization we consider and on where we draw the boundary between agent and environment. We therefore ask how alternative agent-environment representations can be constructed and compared. Our proposed framework uses a causal model to specify the behaviour that each representation must reproduce, including how the observable process responds to interventions. Within this framework, the modeller draws the agent-environment boundary by choosing which observable variables to treat as actions. Guided by three modelling principles--action primacy, memory-Markovianity, and causal consistency--we construct every candidate agent as a memory process that generates the selected actions. We show that, for any choice of actions, every finite acyclic reference model admits a canonical percept-action loop representation. We further establish how causal dependencies in the reference model constrain admissible memory architectures and provide an explicit construction for multi-agent models. A conditional independence result links our framework to Markov blanket accounts of individuality. As an example, we vary the choice of action variables in a model of schooling fish to obtain individual and collective descriptions of the same dynamics. 

---
# Are we aligned yet? 

**Authors**: Shiyun Dong, Minh Vu Pham, Jie Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.27075)  

**Abstract**: Large language models (LLMs) are the first artifacts capable of producing open-ended, human-like language. A growing body of research suggests that their activation patterns can predict human neural responses. These findings are increasingly viewed as evidence that LLMs and brains compute similarly. This inference is called LLMorphism by some, a heuristic in which fluent language is treated as evidence of a mind. Here, we categorize the claims made by brain-LLM alignment studies into four levels of increasing strength, ranging from linear predictivity to LLMs as theories of cognition, and show that the stronger claims rest on weak methodological grounds. Reported alignment can be inflated by various confounds and is highly dependent on the choice of similarity measure. In addition, claims of a shared mechanism tend to fail under targeted, controlled testing. Finally, we present design principles that alignment studies must meet before drawing conclusions about human cognition based on observations from LLMs. 

---
# Lyncia-o1: Learning Multi-Session Counseling through Interactive Reinforcement Learning 

**Authors**: Shihao Xu, Weiling Chen, Zhenlin Zhang, Xinying Zhang, Mingcong Zuo, He Hu, Yuqi Zhang, Yuting Yan, Haiyang Geng, Dongjie Tao, Minghao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27068)  

**Abstract**: In multi-session counseling, an intervention can shape what a client discloses in later sessions. Supervised fine-tuning (SFT) on recorded dialogues teaches a model to imitate individual replies but gives it no opportunity to observe how clients respond to its own interventions. We introduce Lyncia-o1, a Chinese counseling model that combines SFT with interactive reinforcement learning (RL) on Qwen3-Omni-30B-A3B. We build a simulated client whose hidden state evolves with the conversation and controls what the client discloses. We pair the simulator with a counselor agent to synthesize multi-session dialogues for SFT and check their format, speaker alternation, repetition, and skill annotations. Our RL curriculum progressively introduces reward criteria, increases client difficulty, and extends sessions before adding dynamic rubrics. On the Omni-PsyBench text track, Lyncia-o1 scored 7.45 and 9.23 under two judges, compared with 7.49 and 9.28 for Claude Fable 5.2, the highest-scoring system under both. On the speech track, Lyncia-o1 with Talker scored 9.41 across five simulated clients, compared with 9.16 for the highest-scoring baseline, Claude Opus 5.5 with text-to-speech synthesis. On PsychEval, Lyncia-o1 achieved the highest four-scale mean among the systems we evaluated (7.85). We release the model and training code at this https URL 

---
# MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning 

**Authors**: Peter Sushko, Guang Yang, Mingqian Zheng, Shakti Senthil, Zixian Ma, Harsh Trivedi, Taylor Blanton, Taira Anderson, Ranjay Krishna, Noah A. Smith, Ashish Sabharwal, Pradeep Dasigi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27067)  

**Abstract**: Web agents automate complex online workflows by directly operating a web browser. The strongest agents today are built on proprietary models behind closed APIs, and the few open alternatives do not release the full details of their training procedures, leaving practitioners without a clear picture of what drives performance. To address this gap, we present MolmoWeb2, a family of fully open visual web agents at 2B, 4B, 9B, and 27B parameters that sits on the Pareto frontier of size and performance. MolmoWeb2-27B is competitive with GPT-6.2 Astra and Fable 5.2, reaching 75.3% on Online-Mind2Web and perfectly solving 46.0% of tasks on the long-horizon Odysseys benchmark, while MolmoWeb2-2B, the smallest released web agent, needs 8GB of GPU memory and runs on consumer hardware. We analyze every stage of the recipe: training data, harness design, supervised fine-tuning (SFT), reinforcement learning (RL), and safety. RL on live websites drives the largest gains. An asynchronous training loop with a single-call LLM judge as reward makes each RL step about 3x faster than the synchronous OpenWebRL loop it builds on, and RL fixes the main failure modes of the SFT model: repetition loops drop by up to 3.7x, and the agent finishes with an answer far more often (64.7% to 84.2% on DeepShop) while requiring fewer steps. RL also brings out behaviors SFT does not: the agent backtracks to recover from mistakes and reasons 3-4x more per step, lifting the 27B model from 32.7% to 41.6% on WebTailBench2. Safety is cheap to add and robust to RL: a small amount of refusal data in SFT is enough for the 2B model to refuse 96.7% of harmful tasks on WebTailBench-Refusals, and RL, which rewards task success alone, lowers this rate only slightly. We release the final models, intermediate checkpoints, data, and code, along with a Chrome extension for running MolmoWeb2 directly in the browser. 

---
# TrialCopilot: An agentic AI system for target trial emulation using real-world data 

**Authors**: Jonas Schröder, Jonas Schweisthal, Philip Heesen, Martin Bendszus, Stefan Feuerriegel  

**Link**: [PDF](https://arxiv.org/pdf/2612.27064)  

**Abstract**: Real-world data offer substantial opportunities to generate evidence for clinical treatment decisions, particularly when randomized controlled trials (RCTs) are unavailable or infeasible. However, translating a clinical question into a rigorous target trial emulation (TTE) remains a complex and resource-intensive process, requiring careful decisions about study design, causal identification, and statistical analysis. Here, we introduce TrialCopilot, an agentic artificial intelligence (AI) system that automates the design and execution of TTEs given a specified treatment comparison and outcome of interest. TrialCopilot consists of seven specialized agents that translate established best practices for TTE into executable study protocols, while allowing investigators to review and revise individual decisions. All patient-level computations are performed locally to protect data privacy. We evaluated TrialCopilot in two clinical applications using data from the Surveillance, Epidemiology, and End Results (SEER) Program (N = 81,106). In osteosarcoma, TrialCopilot reconstructed a published treatment-sequencing study, with an estimated 4.53 percentage points (pp) higher five-year survival with chemotherapy before surgery (95% confidence interval [CI]: -4.27 to 10.94). In lung cancer, TrialCopilot designed a de novo TTE with an estimated 8.17 pp higher five-year mortality after segmentectomy than lobectomy (95% CI: 6.40 to 9.91). Both estimates were broadly consistent with published findings. Overall, TrialCopilot offers a path toward more rigorous, transparent, accessible, and scalable TTEs, with the potential to accelerate evidence generation for clinical decision-making. 

---
# Search-and-Learn Faster by Rerooting Levin Tree Search 

**Authors**: Laurent Orseau, Marcus Hutter, Levi H. S. Lelis  

**Link**: [PDF](https://arxiv.org/pdf/2612.27053)  

**Abstract**: In the bootstrap search-and-learn setting, an algorithm must learn to solve a set of unsolved problems using a search procedure guided by learnt policies or heuristics. In this setting, Levin Tree Search (LTS) has proved effective on challenging combinatorial domains such as Rubik's Cube, Sokoban, and the Sliding Tile Puzzle (STP). We propose $\sqrt{\mathrm{LTS}}$ ("root LTS"), a best-first tree search algorithm that performs time sharing over virtual LTS instances rooted at every visited node. $\sqrt{\mathrm{LTS}}$ comes with the first formal guarantee of exponential speedup over LTS via implicit decomposition into 'soft' subtasks, enabled by a new learnable component, the rerooter. A simple robustness normalization ensures $\sqrt{\mathrm{LTS}}$ remains competitive with LTS in the worst case, and we also show that $\sqrt{\mathrm{LTS}}$ can be made to emulate any best-first search order within a logarithmic factor. We derive a convex surrogate loss for found solutions, to jointly learn the policy and the rerooter, parameterized with lightweight context models that run on a single CPU server without GPUs. Empirically, $\sqrt{\mathrm{LTS}}$ is the first algorithm to bootstrap from scratch on Rubik's Revenge (the $4{\times}4{\times}4$ Rubik's Cube), solving all random test cubes; it learns in one minute to solve 100% of random Rubik's Cubes from only 3,000 unsolved problems; it uses 6 times fewer expansions than any prior bootstrap method on Boxoban Hard; and it learns to solve STP $7{\times}7$ in under one hour. We further show that $\sqrt{\mathrm{LTS}}$ generalizes to deep solutions from shallow training walks, and that pruning softly by dampening rerooting weights on duplicate observations enables solving all test instances of a partially observable version of Lights Out $19{\times}19$. 

---
# Semantics over structure - on the importance of Grounding Concept Embeddings 

**Authors**: Davide Cavicchini, Yesun-Erdene Jargalsaikhan, Fausto Giunchiglia, Jacopo Staiano  

**Link**: [PDF](https://arxiv.org/pdf/2612.26993)  

**Abstract**: Large Language Models (LLMs) acquire world knowledge implicitly through textual patterns, resulting in latent representations that are opaque, difficult to inspect, and challenging to edit. This work investigates whether curated Knowledge Graphs (KGs) can serve as a controlled, editable semantic layer to ground these models. Using the Universal Knowledge Core (UKC), we generate Knowledge Graph Embeddings (KGEs) and test their ability to replicate the geometric structures, such as hierarchical orthogonality, found in LLM representations. To distinguish between genuine semantic alignment and mere high-dimensional artifacts, we introduce a "scrambled" version of the UKC that preserves graph statistics while destroying semantic relations. Our results demonstrate that while KGEs can successfully recreate the geometric properties of both true and scrambled worlds, the alignment between KGEs and LLM embeddings depends on the semantic integrity of the underlying graph. These findings suggest that curated knowledge bases can act as a valid semantic layer that is, by construction, inspectable and editable; a property we argue makes it a promising direction for correcting LLM representations. 

---
# StatValidBench: Benchmarking Statistical Conclusion Support in Data Analysis Agents 

**Authors**: Liang You, Jingzhuo Hu, Zhiyin Zhou, Chuchu Wu, Di Zhu, Ziwei Wang, Chen Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.26972)  

**Abstract**: Data-analysis agents are often evaluated by whether they execute code or complete a requested workflow. Operational success, however, does not guarantee that the final statistical conclusion follows from the data under the stated study conditions. We introduce StatValidBench to evaluate this context-to-conclusion chain directly. The benchmark pairs 72 controlled simulation tasks across six statistical settings - with answer keys recomputed from prespecified executable analyses - with 20 public-data tasks whose keys are confirmed by statistical experts from complete task and reproducible analysis records. To address this chain, StatValidAgent uses a design-aware, tool-using workflow that reconstructs the statistical target, executes an analysis, records decision-relevant evidence, and verifies the evidence-to-answer link before finalization. Across six models on the simulation tasks, StatValidAgent raises answer support from 320/432 (74.1%) to 369/432 (85.4%), with positive aggregate gains for every model and statistical setting. Against three comparator scaffolds across four models, it also achieves the highest observed support for each model on both simulation and public-data tasks. Together, StatValidBench directly measures whether statistical conclusions are supported, and StatValidAgent improves aggregate answer support across models, statistical settings, and public-data tasks. 

---
# Confidently Noncompliant: Limits of Uncertainty-Based Monitoring for Delegated LLM Agents 

**Authors**: Aymen Fakhreddine  

**Link**: [PDF](https://arxiv.org/pdf/2612.26947)  

**Abstract**: Delegated LLM agents act for a principal, yet text written by third parties, such as a product listing, can redirect them. Monitors that flag suspicious steps for human audit are a basic safeguard, and model uncertainty is often proposed as a cheap signal for them. We test whether semantic entropy at a worker step flags deviations from the principal's instructions in a controlled delegation pipeline: a scripted manager asks an LLM worker to choose a hotel that meets three client requirements, given clear instructions, unclear instructions, or clear instructions plus an indirect prompt injection in one hotel's listing. Across 2,700 worker steps from two model families and three task seeds, with thresholds set on half of the tasks and all results reported on the other half, semantic entropy fails to flag deviations under injection. It is at chance for Qwen2.5-7B (AUROC 0.49) and below chance for Llama-3.1-8B (0.29; 0.35 against clean compliant steps only), which followed the injection in about 90\% of tasks and was more confident when it did. A step-by-step LLM judge detects the same deviations (AUROC 0.81--0.83), but only when the violated requirement is in its input: when the requirement was lost before reaching the worker, the judge has no signal or points the wrong way. Combining both monitors with an OR rule catches fewer deviations under injection than the judge alone. A confident agent is not necessarily a loyal one: oversight of delegated agents has to check actions against what the principal actually asked. 

---
# The Price of Asking Again: Optimal Clarification by AI Assistants When Unneeded Questions Accumulate Annoyance 

**Authors**: Tammar Shrot  

**Link**: [PDF](https://arxiv.org/pdf/2612.26901)  

**Abstract**: An AI assistant given an underspecified request can ask a clarifying question or act on an assumption. Published rules weigh the value of the answer against a fixed cost per question. We let that cost depend on history: unneeded questions raise a user-annoyance state, which recovers over time and makes later questions costlier. We formulate a Markov decision process with an imperfect ambiguity detector and prove that the optimal rule is the static value-of-information rule plus a state-dependent price of future annoyance. We give the exact loss of any other rule, show that thresholds rise with annoyance when all questions annoy equally or recovery is fast, give an explicit condition under which the static rule suffices, and price a miscalibrated detector in closed form when the cost of a question is constant. An assistant that learns an unknown user tolerance can be locked out, never asking, never learning; we give a necessary and sufficient condition, bound action-gap regret under a stronger one, and show that posterior sampling or passive observations of behavior remove lock-out. On a parameter grid with published benefits and detector error rates and assumed annoyance dynamics, the static rule is within 0.01% of optimal in 63-84% of scenarios, and a single policy burdens both tolerant and sensitive users. 

---
# Studying Mathematical Reasoning through the Gadget Game 

**Authors**: Jonas Bayer, Jacob Loader, Katherine M. Collins, Josephine Lee, Samuel Cheyette, Tracey Mills, Simon Frieder, Adrian Weller, Joshua B. Tenenbaum, W. T. Gowers  

**Link**: [PDF](https://arxiv.org/pdf/2612.26859)  

**Abstract**: Mathematicians regularly come up with multi-step solutions to difficult problems, formulating intermediate statements, deciding which ones to attempt to prove, and judging when to start, stop, or come back to a question. While critical to expert mathematical reasoning, such cognitive feats are not restricted to those with substantial mathematical training. What drives these and similar cognitive processes in people (and machines) across a broad range of mathematical experience? Studying mathematical reasoning is challenging, in part because of a lack of engaging yet controlled environments in which to do so. We introduce a new game -- the Gadget Game -- for this purpose. As a proof of concept, we show that any instance of the semigroup word problem can be encoded as a level, so the game can in principle express any formal statement. In practice, however, we create levels by manually translating mathematical statements; the resulting puzzles do not require in-depth mathematical knowledge and are often enjoyable to play. This makes the game suitable for large online studies with a broad range of participants and potentially serving as an engaging environment for people to develop their own reasoning capacities. Here, we introduce the Gadget Game framework and provide an initial glimpse into some human play behaviour through a think-aloud study with two experienced mathematics students. We believe the Gadget Game is a ripe domain for interesting research in mathematical reasoning across natural and artificial intelligence. 

---
# Towards a medical world model: architecture, roadmap and endgame 

**Authors**: Xiaofan Zhang, Hongsheng Li, Qi Dou, Xiangde Luo, Jingsheng Lin, Xiaolong Qi, Kang Li, Jiahong Dong, Xianqun Fan, Dimitris Metaxas, Guang Ning, Shaoting Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26808)  

**Abstract**: Artificial intelligence (AI) systems can now interpret medical images, take a patient history through dialogue and, increasingly, act as agents. To learn from the consequences of their actions, these agents need an environment that can simulate those consequences. Patient care offers little room for learning by trial and error. Medicine has used simulation for decades to practice encounters, rehearse procedures and study how patients respond to treatment. It also organizes its knowledge into practice, form and function. We argue that medicine's simulators and this division of its knowledge, combined with recent advances in world models, define the architecture of a medical world model. It has three layers that follow this division: an interactive layer for encounters and procedures, a structural layer for anatomy, and a dynamic layer for physiology and the course of health and disease over time. Each layer is checked against the discipline it draws on, and approaches to world modeling from AI and from medicine can each contribute to one or more layers. Models of each layer, now mostly built and used separately, would first be coupled decision by decision and then integrated into one jointly learned model. The endgame is a model from which a digital twin can be made for each person and updated as their condition changes. On that twin, a treatment's outcome over days, months and years could be forecast before it is given. The same model could also be sampled as a virtual population or populated with a hospital's patients, staff and resources, to serve drug and device development, the training of clinicians, the testing of AI agents and the organization of care. 

---
# DuplexGUI: Benchmarking Full-Duplex Interaction for GUI Agents 

**Authors**: Haowen Hu, Liuxin Zhang, Hui Li, Pengzhou Cheng, Zhuosheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26760)  

**Abstract**: Despite advances in visual grounding and multi-step task execution, GUI agents are commonly evaluated under pre-specified task requirements that remain fixed throughout execution. In practice, user intent and interface states continue to evolve during execution, requiring bidirectional interaction in which new user feedback guides subsequent actions and GUI observations inform clarification or intervention. We introduce DuplexGUI, a benchmark for full-duplex GUI interaction, where bidirectional communication proceeds concurrently with task execution. DuplexGUI evaluates responsiveness, proactivity, and task coordination across web, mobile, and desktop environments through five tasks. It comprises 2,831 fixed interaction instances, supplemented by model-specific coordination episodes. The benchmark separates interaction decisions from execution outcomes, assesses the need for intervention in paired contexts, and checks whether agents preserve task requirements and progress when adapting or switching tasks. We evaluate eight systems spanning framework-based, collaborative, and native-duplex configurations. Results reveal a substantial gap between understanding user input and acting on it. Among updates correctly understood by collaborative frontends, only 18.18-34.48% are successfully executed. Paired evaluations expose both missed interventions and redundant questions, while coordination episodes reveal failures to follow priorities and complete resumed work. These findings highlight the need to evaluate how communication shapes ongoing execution and identify state-grounded intervention, effective task redirection, and context retention as key challenges for full-duplex GUI agents. 

---
# An Email-Based Marine Data-Science Agent 

**Authors**: Willi Rath, Valentin Buck, Johannes F. Loser, Timm Schoening  

**Link**: [PDF](https://arxiv.org/pdf/2612.26727)  

**Abstract**: Agents built on large language models (LLMs) can find data, write and run code, and produce figures and reports, but there are concerns about data security, intellectual property, and the correctness of the results. Open marine data avoid some of these concerns and hence may offer a low-risk testbed. Here we report on a seven-week pilot of a marine data-science agent that researchers used by plain email, with a focus on the technical setup and its use in practice. We chose email because every prospective user can use it without installing anything and without further support. Guided by curated skills, the agent works in a sandbox and returns files, a reproducibility pack (repro pack) with the code and data sources, and, after larger analyses, a PDF report checked by a review agent. Incoming and outgoing emails pass automatic checks. The 18 users, who were selected and briefed and who included the developers, sent 144 requests in 65 sessions, and the system answered 143 of them, with a median time to answer of 13 min and accumulated LLM costs of about 205 USD. Asynchronous work by email shifts the balance between asking the user and deciding alone, and this balance needs tuning. Production use needs more independent checks of the results. 

---
# Reassessing the value of explainable AI (XAI) in medicine: Current and future perspective 

**Authors**: Hugues Turbé, Mina Bjelogrlic, Peter L. Elkin, Gianmarco Mengaldo, Wojciech Samek, Christian Lovis  

**Link**: [PDF](https://arxiv.org/pdf/2612.26658)  

**Abstract**: The rapid integration of artificial intelligence (AI) into healthcare has intensified debate over the role of explainable AI (XAI). In this Perspective, we connect the technical capabilities and validation requirements of XAI methods with the clinical and socio-technical contexts in which explanations are interpreted and used. This integrative view frames XAI utility as inherently context-dependent and examines how XAI may contribute to clinical safety, human-centered and calibrated AI adoption, and scientific understanding in medicine. 

---
# BlueprintAgent v2: Relation-Level Agent Control for Constructing Structural Digital Assets from Technical Drawings 

**Authors**: Zhouyuan Xu, Chen Yang, Haoyang Zhao, Youquan He, Jiansheng Fan, Chen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26617)  

**Abstract**: Computable structural digital assets of existing buildings provide a physical substrate for embodied-agent environments, physics-grounded world modeling, and lifecycle digital twins. Constructing these assets from scanned drawings remains largely manual because structural relations are distributed across high-resolution, information-dense sheets and jointly encoded by graphics, text, tables, and cross-view conventions. Whole-sheet downsampling obscures fine-grained structural cues, while exhaustive high-detail reading exceeds finite visual-context and reasoning budgets and fragments cross-sheet interpretation. We introduce BlueprintAgent v2, which combines tool-augmented local reading with heterogeneous drawing interpretation to construct a project-level 3D asset with explicit topology and physical properties. It compiles an asset specification into relation requirements whose stable identities direct selective inspection, delimit authorized revisions, and trigger revalidation of affected relations, closing the loop from drawing perception to verifiable asset completion. Across 50 civil-engineering projects under matched conditions, BlueprintAgent v2 achieves 0.926 project-level relation F1, an absolute improvement of 0.165 over a v1-style reactive agent. The resulting structural digital assets retain traceable source links and compile deterministically into OpenSees models. 

---
# Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models 

**Authors**: Sherry Dongqi Bao, Weida Wang, Todd A. Hare  

**Link**: [PDF](https://arxiv.org/pdf/2612.26552)  

**Abstract**: Large language models (LLMs) increasingly inform consequential decisions, where erroneous outputs risk harm and withholding a response forfeits potential benefits. Yet prior studies report mixed findings on whether and how LLMs respond to prompted stakes (e.g., point incentives, monetary payoffs, or health and social consequences), leaving unresolved whether such cues alter factual accuracy, confidence monitoring, or the decision threshold for abstaining. Drawing on metacognitive and decision theory, we design a three-stage experiment. Models first answer forced-choice questions independently under neutral and staked prompts to test accuracy; locking each model's neutral answer, downstream stages then elicit verbal confidence and test submit-or-abstain decisions with or without that confidence report. Across GPT-5.2, Claude Sonnet 5.5, DeepSeek-V3, and Gemma 3 27B, higher stakes leave forced-choice accuracy unchanged and shift confidence only weakly and inconsistently, yet consistently increase abstention, even when confidence is held constant. Prompted expected-value calculation and native test-time reasoning attenuate or eliminate this high-stakes caution, especially when consequences are quantified rather than qualitative, suggesting that direct, non-reasoning caution reflects a default heuristic response to high-stakes cues rather than stable risk and loss preferences or a reasoning-invariant value-alignment constraint. Critically, the stricter submission thresholds do not improve accuracy or confidence discrimination in our tests. Our findings that high-stakes caution doesn't improve overall correct-decision rates and rarely benefits linear utility motivate the development and use of systems that pair calibrated confidence with explicit decision rules. 

---
# ProSeek-Bench: Do Mobile Agents Know What to Seek and When to Proact? 

**Authors**: Jie Yin, Mu Qiao, Sitong Gong, Zhiyi Gong, Chengyi Wang, Lu Zhang, Huchuan Lu, Yunzhi Zhuge  

**Link**: [PDF](https://arxiv.org/pdf/2612.26541)  

**Abstract**: We propose ProSeek-Bench, a benchmark for online need commitment that jointly evaluates implicit-need recognition, evidence acquisition, and intervention timing in proactive mobile assistance. To examine whether plausible need predictions translate into timely, evidence-supported assistance, we construct 373 replayable episodes across GUI-Only, Active, and Long-Term settings, pairing GUI streams with evolving, queryable user-specific phone worlds. This design distinguishes available facts from evidence the agent actually acquires. Without explicit requests, agents Search through read-only queries, Wait, or Commit proposals. Human-adjudicated references support nested Need-Time-Evidence scoring that checks whether proposals match a need, fall within option-specific intervention windows, and resolve decisive requirements with factual premises supported by evidence acquired before commitment. Across 13 multimodal models under a shared harness, the strongest achieves 61.0 Need F1 but only 42.6 Evidence F1, revealing failures beyond need recognition. Ablations show that Search particularly benefits Active episodes, while removing persistent state reduces Long-Term Evidence F1 by 63.9-78.2% across four models. Models nevertheless continue to miss warranted opportunities and make unnecessary commitments. By connecting each proposal to its timing and acquired evidence, ProSeek-Bench provides a diagnostic testbed for developing reliable proactive mobile agents. 

---
# Long-Horizon Security, Short-Horizon Benchmarks: A Critical Review of AI Agent Guardrail Evaluation 

**Authors**: Vadim Liventsev, Arseny Kravchenko, Joey Orlando, Innokentii Konstantinov, Ildar Iskhakov, Matvey Kukuy  

**Link**: [PDF](https://arxiv.org/pdf/2612.26529)  

**Abstract**: Well over a hundred benchmarks now claim to evaluate safety, security, or guardrails for AI agents, yet system rankings across them show essentially no agreement (Kendall's $W=0.10$, $p=0.94$) and nearly every new defense paper still invents its own suite. We argue that these symptoms share a single structural root: agentic security is fundamentally contextual and long-horizon, whereas the evaluation ecosystem inherited a short-horizon, decontextualized snapshot paradigm from stateless NLP moderation. An agent's safety cannot be judged from an isolated tool call, surface trace, or brief interaction; it depends jointly on organizational context (authority, explicit policy, provenance, and tool semantics) and trajectory horizon (prior reads, committed prerequisites, post-intervention recovery, and cumulative human cost). Cataloguing 150 benchmarks across ten families and eight operational axes, we find that 0/150 occupy the deployment-evidence corner. We trace recurring evaluation failures to context blindness, horizon compression, and measurement confounding, explaining why guardrail developers build bespoke suites (41/150), and outline how to use existing suites today, a four-part reporting floor, and decoupled shared environments for deployment evidence. 

---
# Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks 

**Authors**: Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26501)  

**Abstract**: We introduce Loop-PNN, a recurrent-depth extension of physics-based neural networks (PNNs) that replaces stacked independent layers with a pre-projection + shared physical core looped K times + post-projection topology. Dynamics follow a unified state equation over a complex-valued oscillator field, realized by an eight-operator physics core: coherence kernel, Boltzmann occupancy, Lorentz resonance, soft causal mask, retarded phase, standing wave, resonance nonlinearity, and energy normalization. Causality is structural -- the causal kernel is merged into the softmax logits, so the loss gradient w.r.t. future inputs vanishes by construction. A Kuramoto order parameter serves as a physical halting signal, replacing learned gates. On a Chinese classical poetry benchmark (424,676 poems; 31.9M tokens), Loop-PNN has 7,928,124 parameters, zero Transformer components, and reaches NLL 1.5160 on a strictly held-out 200-poem set; from-scratch training for 20,000 steps reaches 4.4230. We show that the widely cited "val NLL 0.0941" was measured on a validation split drawn from the same corpus as training -- a memorisation artefact given about 4 tokens per parameter -- and is invalid as a generalisation metric; under a clean protocol the label-condition gap is -0.0222. We report three negative results (plain-language SFT, format distillation, and GRPO+RL all failed to beat pretraining), a four-way ablation separating cross-coupling from sequence length, and that deepening the loop from 4 to 8 rounds changes NLL by only 0.0005. Code and weights are released at this http URL (Apache-2.0); the paper is under CC BY 4.0. 

---
# The Duty to Remember Memory: the DORY Unified SKOS Thesaurus of Memory Definitions 

**Authors**: Krysto Dagues de la Hellerie, Mokhtar Boumedyen Billami, Catherine Faron, Fabien Gandon, Pierre Monnin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26458)  

**Abstract**: Memory systems have been studied across multiple domains. Psychology and cognitive neurosciences studied human memory, knowledge management surveyed and designed corporate memories for decades, and artificial intelligence research developed many types of memories including the latest agentic memory architectures. As a result, the term ''memory'' and its derivatives are now used across many domains with different, sometimes incompatible meanings, which produces confusion and misalignment in the claims, methods and results. Recent memory frameworks for AI agents either draw definitions from other fields, or provide their own interpretation of what memory is, making it difficult to compare proposals. This motivates our work on a unified thesaurus of the different forms of memory. In this paper, we bootstrap a SKOS thesaurus unifying definitions of the human, corporate and agentic memories grounded in a literature review. Such a thesaurus aims to serve as a reliable and reusable design tool to facilitate scientific communication and memory characterization of current and future memory systems. 

---
# Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction 

**Authors**: Jinguang Gu, Zixiang Meng, Haijiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26457)  

**Abstract**: Large-scale value surveys inform research and policy but are costly and time-intensive. Advances in large language models (LLMs) enable efficient automatic prediction of group-level response distributions for preliminary testing. Prior work explores prompting and fine-tuning language models for simulation, yet rarely exploits the hierarchical semantic structure of options as an optimization signal for more accurate predictions. To investigate this signal, we introduce the Semantic Coarse-to-Fine Framework (SemC2F) for cross-national survey distribution prediction. SemC2F first adaptively groups related options to construct their semantic structure, and then applies two-stage optimization to sequentially learn high-order semantics and finer within-group differences. Across five models on World Values Survey Wave~7 (63 countries), SemC2F achieves the best overall distributional alignment, improving one minus Jensen--Shannon distance (1-JSD) by 3%--10% and reducing Earth Mover's Distance (EMD) by 2%--20% on average over baselines. Protocol analyses further show that full-parameter-to-Low-Rank Adaptation (LoRA) training best balances efficiency and alignment, while pairing coarse-stage JSD with fine-stage Kullback--Leibler divergence yields the optimal loss configuration. Although unseen questions remain challenging, SemC2F offers a practical and cost-effective auxiliary tool for cross-national survey response estimation. 

---
# KG-Based Memory of Intervention Scenarios and Decisions for Agents Assisting Industrial Maintenance 

**Authors**: Krysto Dagues de la Hellerie, Mokhtar Boumedyen Billami, Catherine Faron, Fabien Gandon, Pierre Monnin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26456)  

**Abstract**: The operational memory of maintenance technicians constitutes a strategic asset that is rarely formalized. In industrial environments, this knowledge, accumulated through years of field experience, is primarily transmitted orally and remains highly vulnerable to staff turnover. This thesis aims to create a structured memory of the heterogeneous data associated with industrial maintenance interventions, e.g., involving causal, temporal, and procedural information. In particular, we want to design and evaluate methods based on LLM agents that manage and access an integrated memory of maintenance interventions in the form of a knowledge graph. To achieve this, we address several research challenges: assess the memory forms supported by current memory systems w.r.t. requirements of industrial maintenance; design a memory model adapted to industrial entities and sequences; automatically extract, update and use this memory in the agents; and evaluate the methods in a real-world context. In our preliminary work, we have surveyed the various forms of memory in order to compare features of existing memory systems with the requirements of industrial maintenance, which combines abstract concepts with concrete interventions. This led us to propose a taxonomy of memory forms unifying definitions from the fields of cognitive science, knowledge management, and artificial intelligence. 

---
# Formally Verifying Signal's Security at the Machine-Code Level 

**Authors**: Swarat Chaudhuri, Andrew Ferraiuolo, Anton Kovsharov, Tej Chajed, Sam Schlesinger, Karn Seth, Jonathan Katz, Charles Sutton, Pushmeet Kohli  

**Link**: [PDF](https://arxiv.org/pdf/2612.26424)  

**Abstract**: Formal verification is an approach to software correctness in which one mathematically proves that a program satisfies a logical specification. While the method provides rigorous guarantees, it has historically been difficult to scale to real-world software. Here we show that advances in AI-based mathematical reasoning can help overcome this barrier. We introduce AlphaProof Code, a framework in which humans and AI agents collaborate on writing mathematical specifications in the Lean proof assistant, and autonomous agents write machine-checked proofs. We used AlphaProof Code to verify key security properties of the compiled machine code of libsignal, the reference implementation of the Signal messaging protocol. The proofs comprise about 4.0 million lines of Lean and rest on about 15,000 lines of human-vetted, Signal-specific specifications, alongside a reusable 15,000-line formalization of Arm machine-code semantics. These are the first security proofs for the unmodified compiled code of a widely deployed cryptographic implementation, and show that contemporary AI agents can verify real-world software down to machine code. 

---
# AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning 

**Authors**: Hongyue Wang, Hanfang Yang, Yuheng Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.26411)  

**Abstract**: Semantic caching reduces inference costs by reusing previously generated responses for semantically similar requests. However, in existing approaches, myopic selection overlooks agreement and conflict among closely matched candidates, while conservative admission limits reuse by relying solely on the verification history of individual entries. In both cases, the evidence needed to make better decisions may already exist elsewhere in the cache. Motivated by this observation, we introduce AstralCache, a semantic caching framework that shares evidence across entries at both stages. For selection, AstralCache uses Shapley values to capture how candidates support or contradict one another, allowing collective evidence to overturn a narrow advantage in matching score. For admission, it learns from verification feedback across entries to recognize reliable reuse opportunities even for newly cached responses. We derive an exact linear-time algorithm for computing all Shapley values given the matching scores and establish asymptotic Bayes optimality under mild conditions. We further prove that AstralCache controls the error rate with high probability. Extensive experiments on seven text benchmarks show that AstralCache outperforms state-of-the-art semantic caches with both single- and multi-vector retrieval. Under matched error budgets, its correct reuse rate exceeds that of the strongest baseline by up to 24.47 percentage points. 

---
# Optimal Boolean Rule Sets via Cover-Based Branch-and-Price 

**Authors**: Quoc-Khang Tran, Samir Loudni  

**Link**: [PDF](https://arxiv.org/pdf/2612.26409)  

**Abstract**: Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation learns them over an exponential rule space, but integer-programming pricing limits scalability. We exploit the weighted-cover structure of reduced costs to develop two exact pricing approaches: generator search with reduced-cost bounds for Boolean data, and a constraint programming model based on \textsc{DNFCover}, a new global constraint on the weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes. Both approaches are embedded in Boolean Rules via Branch-and-Price (BRBP), with two structure-preserving branching rules to certify optimal rule sets without full enumeration. On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing certifies 47 optima versus 31 for generator search alone. Across 21 datasets, BRBP achieves the best average accuracy rank among interpretable learners, while decision trees expressed as rule sets use $2.9$--$4.0$ times as many literals. 

---
# Can LLM Agents Design Real Machines? A Reference-Free Benchmark for Mechanical Assemblies 

**Authors**: Maximilian Leutschafft, Angela Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.26367)  

**Abstract**: LLMs have become increasingly capable of generating 3D geometry, with frontier models now creating large multi-body assemblies, making mechanical design a natural next application. However, mechanical engineering extends beyond 3D modeling: a machine must work in reality, not only in virtual models. A feasible assembly order must exist, and the machine must operate under real manufacturing tolerances. Current benchmarks evaluate only the perfect, already-assembled model, omitting the design rules that ensure its practical feasibility. To close this gap, we introduce WatchYourSTEP, a benchmark comprising 20 open-ended design tasks, ranging from a hydraulic pump to a planetary drive, some with over 280 bodies. A deterministic validator judges each submission through 44 checks grounded in machine-design literature and standards, without needing a reference solution or an AI judge. We find that frontier agents are largely able to model mechanisms that work in principle but omit the engineering design rules that make designs work in reality: function categories pass in 63-86% of runs across four agents, design-rule categories only in 23-41%. A design-rule checklist raises design-rule pass rates from 42% to 73% for Claude Opus and from 32% to 44% for GPT-6 Astra, whereas higher reasoning effort and geometric tools barely help. We conclude that current agents can build machines that work in an idealized virtual setting but lack the engineering knowledge to produce designs that work in reality. 

---
# LingDT-Decision-Extract: Unified Multi-granularity Learning for Direct Decision Models 

**Authors**: Wenzhe Gu, Jiawei Liu, Shaokang Dong, Jingze Song, Longfei Liao, Hongwei Yuan, Shangge Liu, Yukun Chen, Minjin Xie, Ziting Li, Minghang Deng, Xiyang Du, Xianhui Lin, Qian Feng, Borui Kang, Weihong Lin, Peng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26357)  

**Abstract**: Direct decision models based on candidate matching operate over explicit answer options in the input. Information extraction under dynamic schemas poses a different problem: the model must determine whether the source text contains a match for a given target, and how many matching spans exist and where they occur. We introduce LingDT-Decision-Extract, which extends candidate matching to token-level membership prediction. We develop competitive and non-competitive decision heads: the former assigns each token to at most one target, while the latter accommodates overlapping spans across targets. Both recover source spans in a single backbone forward pass. We investigate whether sequence-level judgment and token-level localization benefit from jointly learning a decision-layer matching function. Under non-competitive inside-outside (IO) labeling, we compare UniDecision, which unifies query and key projections across granularities, with SepDecision, which uses task-specific decision heads. With extraction-only supervised fine-tuning, SepDecision attains higher extraction Macro-F1 on three of four backbones; sequence-level supervision reverses the ranking on all three. Averaged across the four backbones, UniDecision moves from a 1.88-point deficit to a 3.27-point advantage. We further propose Structured Decision Post-Training (SDPT), which first optimizes complete extraction predictions via reward-guided learning and then refines local membership decisions using a teacher's label distributions. Relative to joint supervised fine-tuning, SDPT improves extraction Macro-F1 and Micro-F1 by averages of 3.24 and 3.01 points across eight configurations of the 4B and Tiny backbones. Although both stages train exclusively on extraction data and select models by extraction performance, mean single-choice accuracy improves in all eight configurations, with an average gain of 0.57 points. 

---
# Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts 

**Authors**: Woojin Kim, Jaeyoung Do  

**Link**: [PDF](https://arxiv.org/pdf/2612.26341)  

**Abstract**: Human values are not single labels, but distributions: they vary across individuals, contexts, and their relationships with other values. Yet most alignment approaches still compress group-level values into scalar scores or single representative targets, obscuring within-group variation and context-dependent expression. We introduce Distributional Value Profiling, a framework for representing group-level value expression as distributions over expression modes, intensity, and inter-value relationships. Using large scale text corpora associated with cultural, political, and religious groups, we construct profiles that capture how values are expressed, how strongly they are emphasized, and how they relate to one another. We then model context-dependent shifts in these profiles using optimal transport, revealing structured redistributions of value expression across situations. To investigate how these profiles can support alignment, we use them as targets for prediction and activation-based steering. A lightweight profiling model predicts held-out expression distributions, intensity summaries, and contextual shift magnitudes within the constructed value and context space, while profile-derived steering improves average agreement with survey-response distributions at inference time across the evaluated benchmarks. Together, these results establish distributional value profiling as a concrete step toward pluralistic alignment, treating within-group diversity not as noise to be averaged away, but as structure to be measured, predicted, and used to guide model responses. 

---
# Reward is All You Need for Adversarial Evaluation and Hardening of Agentic AI Systems 

**Authors**: Ilias Tsingenopoulos, Shae McFadden, Abel Rodriguez Romero, Joppe Bos  

**Link**: [PDF](https://arxiv.org/pdf/2612.26283)  

**Abstract**: The security of agentic AI systems is inseparable from our ability to discover their vulnerabilities. In the absence of general robustness guarantees for agentic AI systems, security must be assessed empirically against adversaries of specified capability. The credibility of such assessments depends on the adversary's ability to both optimize attacks and adapt to deployed defenses. However, the composition of models, guardrails, and external tools into non-differentiable systems challenges conventional gradient-based adversarial optimization, even under white-box access. We posit that reinforcement learning (RL) provides the methodological foundation for addressing this problem. By formulating adversarial evaluation as sequential decision-making, RL recovers gradient-based optimization of attacker policies from observable system-level outcomes, without requiring gradients through the target system. We formally establish this property for adversarial prompt generation, even under binary attack-success feedback. This capability underpins both empirical security assessment and iterative adversarial hardening. We therefore advocate RL-driven adversarial evaluation and hardening as foundational practices for agentic AI security, emphasizing that security claims are only as credible as the adversaries against which they are tested. 

---
# Digital World Models: Foresight on Cloud by Learning the Physics of Infrastructure 

**Authors**: Annah Augier, Arthur Chevalier, Benjamin Rey, Tony Tung  

**Link**: [PDF](https://arxiv.org/pdf/2612.26213)  

**Abstract**: We introduce Digital World Models (DWMs), a family of novel world models that learn the physics of clouds. Cloud infrastructure downtime already costs hundreds of billions of dollars a year, while AI agents are increasing system failures and security breaches at machine speed, making maintenance challenging. Existing solutions rely on observability and are reactive. They detect incidents only after they happen. World models let physical AI predict consequences of actions, in the real world (e.g., robotics and self-driving cars). In the cloud, we model system load, API calls and telemetry as a dynamical system. We present two DWMs: (1) cloud-1, a latent predictive model, designed to learn how an environment responds to users and agents, predicts events ahead of time to prevent incidents and maintain systems in a healthy state. (2) cloud-g, a diffusion model that generates realistic cloud scenarios and serves as a simulator. We evaluate them, in a first study, on scenario workloads run on real infrastructure, always on environments or sessions unseen in training. Both DWMs, with 1.3M and 8.0M parameters respectively, outperform 29 forecasting models run in more than 50 configurations, including state-of-the-art time-series foundation models (up to 2.5B parameters) given covariates and fine-tuned when possible. The specificity of infrastructure data makes this problem uncharted. DWMs are paving the way with next-gen intelligence to provide foresight to clouds. 

---
# PhiMixer: Forecast-Origin Phase Conditioning for Long-Term Time-Series Forecasting 

**Authors**: Sumit Satishrao Shevtekar, Chandresh Kumar Maurya  

**Link**: [PDF](https://arxiv.org/pdf/2612.26191)  

**Abstract**: Multivariate time-series forecasting involves temporal and cross-channel dependencies whose dynamics can vary across recurring cycles. We investigate whether forecast-origin phase can serve as a conditioning signal for adapting forecasting transformations to the underlying rhythmic state. We introduce PhiMixer, a lightweight phase-conditioned architecture that separates learnable multi-period cyclic components from the input and uses forecast-origin phase to modulate temporal and cross-channel processing. Its rhythm-aware relative attention (RRF) captures periodic temporal structure, while the Phase-Informed Low-Rank Channel Mixer (PILCM) generates phase-dependent low-rank channel transformations without dense O(C^2) interactions. PhiMixer achieves the best average MSE on 6 of 12 benchmarks and the best average MAE on 8 of 12 benchmarks among the compared methods. Ablation studies show that active phase conditioning provides consistent gains, particularly on periodic traffic data, with conditioning consistently outperforming phase-as-feature concatenation. With approximately 126K parameters and linear channel scaling, PhiMixer offers an efficient approach to phase-aware long-term multivariate forecasting. 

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
# ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models Under Extreme Events 

**Authors**: Ziyue Jiang, Zheng Jiang, Wei Wang, Gaowei Zhang, Zengzhou Hao, Chi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26048)  

**Abstract**: Recent advances in Artificial Intelligence (AI) have revolutionized ocean forecasting, enabling AI models to outperform leading physics-based numerical models. Meanwhile, climate change is driving increasingly frequent ocean extremes, such as marine heatwaves and low-oxygen events, which are characterized by rare occurrence, long duration, broad spatial coverage, nonlinear evolution, and compound occurrence. However, whether current AI ocean models remain reliable under such high-impact conditions remains largely unknown. In this paper, we present ExtremeOceanBench, a benchmark for evaluating global ocean forecasting models under comprehensive extreme conditions in operational settings. ExtremeOceanBench provides 10,133 spatiotemporal event objects spanning 18 event types across hydrographic, biogeochemical, and dynamical extremes. Beyond conventional forecasting accuracy, it evaluates model reliability from three perspectives: forecast performance, event-scale evolution, and physical process consistency. Experimental results reveal that forecast accuracy and physical process consistency degrade during specific extreme events, and that their spatial extent and evolution remain difficult to predict. We further identify substantial discrepancies between reanalysis and near-real-time datasets, highlighting challenges for operational deployment. ExtremeOceanBench advances the development of AI ocean forecasting systems for real-world high-stakes applications. The project repository is available at this https URL. 

---
# BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents 

**Authors**: Chihun Choi, Jungyoon Shin, Hyosu Kim, Sunjae Lee, Sangeun Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.26032)  

**Abstract**: On-device mobile GUI agents promise to operate smartphone apps for users without the privacy, cost, and availability concerns of cloud-hosted models. Yet today's agents, built on small vision-language models (VLMs), remain slow: with NPU acceleration on a flagship smartphone, we measure 26.1-32.5 seconds for two-step tasks and up to 95.2 seconds for more complex ones, at least 79.6% of which is model inference. The bottleneck lies in the VLM inference pipeline: at every step, prefill processes over a thousand visual tokens and decoding runs the language model tens to hundreds of times. We present BlinkAgent, a fully on-device agent that restructures the pipeline to cut inference latency without accuracy loss. BlinkAgent first applies UI-aware token reduction: it groups visual tokens by UI element using the accessibility tree and keeps only a few representatives per group. It then predicts actions directly from a single prefill pass while decoding only when text is needed. To sustain these savings across steps, it carries each past step as a few dozen learned tokens rather than a screenshot. On a Galaxy S26 Ultra, averaged across three benchmarks, BlinkAgent takes 2.05 seconds of inference per step, 2.2$\times$ faster than the fastest baseline, and improves the task success rate by 10.7 percentage points over the most accurate baseline; it also completes ten everyday tasks up to 3.46$\times$ faster. 

---
# Evidence-Driven Discovery Loops for AI-Train-AI: From Trials to Better Decisions 

**Authors**: Yu Fu, Weizhi Wang, Che Jiang, Yuru Wang, Junlin Yang, Bowen Zhou, Kaiyan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26017)  

**Abstract**: In AI-train-AI, agents autonomously propose, implement, and evaluate machine learning solutions in a closed discovery loop. These experiments consume substantial resources and often fail or yield marginal gains. Under a limited budget, final solution quality depends on choosing when to refine or combine implementations and which candidates to build on. Trial-derived meta signals about improvement, failure, and cost can improve numerical source selection, yet their supporting evidence remains only partially used in experiment design. We introduce the Evidence-Driven Discovery Loop (EDL) to use these signals more fully by coupling evidence organization with operation-aware inspection and experiment construction. Its outer loop captures successful and failed trials, deterministically organizes implementations by algorithmic direction, and links modification intents to evaluated outcomes. Its inner agentic policy, Operation-aware Evidence Control (OEC), uses compact direction cards and operation-level meta signals to decide which histories and code to inspect. The acquired evidence jointly informs operations, source roles, modification plans, and execution allocations, which can be revised before commitment. Both levels serve final solution quality within a budget that accounts for decision and execution costs. Successful and failed attempts update the evidence available to later decisions, making trial and error cumulative without changing controller parameters. Experiments on machine learning engineering tasks show strong solution quality across three model backbones, and NatureBench Lite results extend the comparison to scientific algorithm development. Selected component interventions characterize organization, action control, and evidence acquisition. Further results cover nanoGPT optimizer development and EDL-guided Claude Code on AI4AI-Bench. 

---
# ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems 

**Authors**: Ranjun Peng, Xuan Xie, Zhijie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26013)  

**Abstract**: In large language model (LLM)-based multi-agent systems, early errors propagate across turns before task failure. Failure attribution identifies the responsible agent (WHO) for the earliest decisive error and its fault step (WHEN). However, existing methods require repeated LLM queries, ground-truth task answers, task re-execution, LLM fine-tuning, or internal access without modeling observable step transitions. In this work, we propose ModCue, a model-based method that extracts $\langle \textit{Agent}, \textit{Action}, \textit{State} \rangle$ triples in one LLM call per trace. From annotated failure traces, ModCue learns term suspiciousness scores for field and Action-State interaction terms, groups steps into abstract states, and estimates a discrete-time Markov chain (DTMC). For a new trace, it sums normalized content scores by agent for WHO and weights that agent's scores with DTMC transition surprisal to locate WHEN without further LLM queries. On Who&When across three LLM backbones, ModCue outperformed CHIEF, FALAT, and FAMAS in overall WHO and exact WHEN accuracy, reaching 68.37% WHO and 37.77% exact WHEN with DeepSeek-V4-Flash. It also reduced token consumption by 84.3%-85.2% over CHIEF and 48.8%-53.2% over FALAT, whereas FAMAS used 241-289 times as many tokens. 

---
# LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation 

**Authors**: Ruichao Mao, Teng Guo, Zhihao Liao, Hanxiu Chen, Zhou Fang, Hao Wang, Binghui Dong, Kui Liu, Zhubin Gu, Xingmin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26010)  

**Abstract**: Large language models are becoming personal agents that run everyday errands for one user over months. Such delegation requires inferring the unstated premises of a terse request from bills, messages, and conversations that span months; respecting the permission boundary of each channel; and deciding when to intervene proactively. We present LifeArcBench, a benchmark for personal agents in the Chinese everyday-services ecosystem. Agents act in an environment with transactional service ledgers, seven read-only connectors, and household long-term memory. Ten fictional personas in eight cities yield 600 consecutive episodes over 825 days, while each persona's searchable history grows from 9.2K to 166.8K tokens. Scoring is two-stage: deterministic code checks hard constraints, and a fine-tuned 4B option-judge scores the remaining semantics (86.33% accuracy, $\kappa=0.647$ on 300 doubly annotated trajectories). Across 12 models (7,200 trajectories) the best success rate is 78.00%. On 60 unprompted long-range episodes, a stronger BM25+dense retriever adds 11.7-15.0 points on two models, placing all past assistant conversations ($\le$60K tokens) in context lifts them to 56.7-75.0%, and handing over the 1-2 source records raises four representative models from 13.3-35.0% to 61.7-86.7%: the main bottleneck is proactive cross-domain query planning, followed by multi-constraint accounting. Models also diverge on pre-authorized direct handling, completing writes after consent, and proactive reminder timing. 

---
# The Resource That Is Not on the List: Human Attention in an Operating System Layer for Agentic AI 

**Authors**: Taewan Goo, GwonYul JO, TaeHyung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.26007)  

**Abstract**: Agentic scientific systems can generate large numbers of hypotheses and candidates, yet people still review the results and decide which to accept, and the reliability of the research rests on that review. Recent agent operating systems already recognize human approval authority, and one lists human review slots as scheduling targets. Turning that recognition into system behavior, however, requires records of the work assigned to people and explicit units for interpreting those records. We therefore argue that human attention should be treated as a measurable, managed resource. To assess how far current research records let these demands be observed, we conducted an exploratory annotation of 46 papers in which an AI system generated hypotheses or candidates, on four items: candidates generated, advanced (and by whom), tested, and whether the success criterion was fixed in advance. Each item was reported in at most 16 of the 46 papers, and only 5 reported a success criterion fixed in advance. Even where counts were reported, the five papers whose counts allowed a success-to-candidate ratio did not share units or populations. The three agent OS proposals we compared provide for approval or authorization of actions but not the load placed on a particular person. This human work should therefore first become measurable and reviewable within the systems where it takes place. To close these gaps, we propose an interface design with five requirements that connect records of human work to explicit management policies. We then present Nexus Open Science (NOS), a research workflow application we built from this design, which implements its recording side; per-person attention accounting has not been verified in it. Measuring the attention demands that agentic systems place on people, and evaluating the policies that use those measurements, remain empirical tasks. 

---
# Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring 

**Authors**: Zhangchi Feng, Yangyifei Luo, Zhuoxiao Yang, Yuen Zeng, Wenhao Fang, Peilin Li, Junye Zhang, Tao Zhou, Chenyang Wang, Chenhui Zhu, Yilin Zhang, Tianyang Gao, Diandian Xin, Yuanyuan Wang, Shenghao Wan, Fanhao Mu, Xingyu Shi, Harry Jiang, Zhixin Cai, Stella Lin, Shichao Wang, Jie Cao, Ray Zhang, Gaowei Fan, Shiqi Gao, Yanling Liao, Yaowei Zheng, Yifan Fu, Yuanlong Yan, Bingmiao Gao, Richong Zhang, Jianxin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25928)  

**Abstract**: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 score at least 70, but only 95 also meet the validation requirements for a strict pass. Across agents, reproducibility trails question framing by 46.9 percentage points on average, and figure legibility trails chart selection by 29.4 percentage points. Aggregate scores alone cannot establish whether an agent performed the required validation checks. 

---
# C-Bench: State-Conditional Rubric Compliance for Agent Trajectory Auditing 

**Authors**: Chunzheng Zhu, Lei Tian, Yijun Wang, Lei Zhao, Qianshan Wei, Jiawei Hu, Jianxin Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.25888)  

**Abstract**: Large language model judges are increasingly asked to audit whether an agent trajectory obeys a natural language rubric, yet current rubric based judging treats a rubric as static: once written, it is applied with the same truth conditions to every step. Real policies are dynamic, in that a rubric's applicability is itself a function of state. An authorization expires, an order ships, a refund completes, and a rubric that legitimately governed one step silently activates, expires, or falls out of scope at the next, so the correct verdict flips from satisfied to violated to inactive with no change in surface action. We introduce C-Bench, which reframes judge evaluation as state conditional rubric compliance: each rubric is an auditable predicate exposing its trigger, prerequisite, scope, and expiry, and a judge must resolve, step by step, which rubric is in force and what verdict it yields over a ternary label space. C-Bench contributes minimal contrast pairs whose two trajectories differ in a single decisive state, together with a pair exact metric that credits a judge only when it labels both sides of one causal intervention correctly. Across banking, clinical, web shopping, and code domains, the best judge averages only 18.6% pair exact agreement, even though top judges exceed 80% item level accuracy that alone suggests a nearly solved task. On the contrastive subset, item level accuracy thus overstates a judge's auditing ability, and dynamic, state conditional rubric compliance remains an open axis of agent evaluation. Code and data: this https URL 

---
# Autonomy Levels of AI in Business Operations 

**Authors**: Tinglong Dai, Jayashankar M. Swaminathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25861)  

**Abstract**: Problem definition: A differentiating feature of AI, compared with other information technologies, is that it forces clarity in decision rights: which operational decisions are retained by humans and which are delegated to an AI system. A retained decision is executed only after human approval; a delegated decision is executed and later checked by human verifiers. As more decisions are delegated to AI, this verification can become the scarce resource.
Methodology/results: We model a firm that decides what share of decisions to delegate to AI in each of two linked tasks: task 1 proposes actions (e.g., plans and diagnoses), and task 2 commits resources to them (e.g., orders and treatments). We show that when the same verifiers handle both tasks, more valuable proposals lead the firm to delegate more of task 1. Checking the delegated decisions raises the verification load, so the firm requires approval for more commitments in task 2. When the firm learns by delegating task 1, this learning effect leads it to delegate more of that task, requiring approval for more commitments. More readily verifiable proposals can produce a verification rebound, in which the firm's verification load increases.
Managerial implications: Better AI in one task can call for less autonomy in a linked task. When tasks share verifiers, managers left siloed can grant AI more autonomy than the firm would. A firm should therefore set autonomy for the whole workflow or charge each manager for verifier capacity at its marginal cost. Delegation decisions should weigh how readily AI's output can be verified along with how valuable it is. We also propose six Operations Autonomy Levels, from AI that only reports (level 0) to AI that controls a whole domain (level 5); better AI in task 1 can move a workflow to a lower autonomy level. 

---
# Benchmarking and Advancing Physical Reasoning in Large Language Models Through Agents 

**Authors**: Raghavendra Thakur, Bhavya Thakur  

**Link**: [PDF](https://arxiv.org/pdf/2612.25837)  

**Abstract**: A robot that handles objects needs some working knowledge of how they behave, and most language systems were not built for that. We ask whether an off-the-shelf large language model (LLM), given the right scaffolding, can act as a physical reasoning engine for robotics without any specialized training. We built a 200-case benchmark covering ten physics domains from manipulation and locomotion, and specified nine agent architectures, of which seven are scored: six LLM agents and one non-LLM simulator used as a reference. The LLM agents range from plain prompting and chain-of-thought to retrieval-augmented generation (RAG) and executable Python. A hybrid agent that combines retrieval, staged derivation, and code execution scores 0.676 on our composite metric, against 0.157 for the vanilla baseline. Its lead over the Python-only agent is only 0.018, though, and a tool-usage term in the rubric accounts for all of it: without that term the two agents are tied at 0.685 and 0.682. All results come from single runs. The data support the value of a stronger base model, retrieval, executable arithmetic, and a visible derivation. They do not show that stacking retrieval on code execution helps. The weakest categories for the best agents are safety-critical edge cases, grip-force constraints, and elastic deformation; multi-step problems are among the easiest. 

---
# Recovering Tool Caches from Mutable Contexts via Projection Steering 

**Authors**: Nuowei Liu, Lu Wang, Hang Dong, Bo Qiao, Chaoyun Zhang, Fangkai Yang, Pu Zhao, Si Qin, Mingzheng Li, Zhengxin Zeng, Ruiheng Chang, Weihao Han, Yuefeng Zhan, Hao Sun, Weiwei Deng, Yuanbin Wu, Qingwei Lin, Saravan Rajmohan, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25827)  

**Abstract**: Long-horizon agents solve complex tasks through multi-turn tool calling, where tool responses dominate the trajectory tokens and incur substantial prefill costs. Under periodic context compaction, identical tool responses frequently reappear after a different prefix and at different positions, yet they still have to be re-prefilled. Existing Key-Value (KV) cache reuse techniques either require identical prefixes or rely on caches precomputed offline, and thus cannot effectively reuse tool responses produced on the fly. The key challenge is that a cached tool response already encodes the influence of its original prefix, which must be removed and replaced by that of the new prefix at a lower cost than full recomputation, especially for hybrid models whose recurrent states compress the prefix and the response jointly. To this end, we propose Reprise, which steers the cached hidden states of tool responses along the mean representation directions of the original and new prefixes, rebuilding both the KV caches and the recurrent states with only a few recomputed tokens. On SWE-Bench Pro and BrowseComp-Plus, Reprise stays within 1.66% of full recomputation in mean accuracy across Pi and Codex. Meanwhile, it outperforms the state-of-the-art baseline by up to 8.00% and reduces its agent timeout rate by up to 47.17%, while recontextualizing long tool responses 1.46x faster. 

---
# CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers 

**Authors**: Kerry Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.25814)  

**Abstract**: Diffusion Transformers (DiTs) with full spatiotemporal attention achieve high-fidelity video and audiovisual generation, yet quadratic cost overlong token sequences dominates inference latency. Because attention weights concentrate on a small fraction of critical tokens, sparse attentionaccelerates generation by skipping negligible query-key pairs. Existing video DiT methods primarily select coarse token blocks; because criticaltokens are scattered across space and time, block selection wastes computation on irrelevant neighbors, misses isolated details, or requires costlyonline permutation. Conversely, selecting individual tokens independently per query yields low arithmetic intensity on GPUs because ungroupedqueries cannot share key-value memory loads, and incurs high per-query scoring cost. We propose CubeSA, a token-level sparse attention frameworkfor pretrained DiTs. CubeSA groups local spatiotemporal queries into cubes sharing a dynamically selected list of individual keys, amortizingkey-value memory traffic and scoring across the cube while evaluating distinct weights per query. Keys are selected online by a low-rank indexercalibrated via layerwise self-distillation without backbone backpropagation. Across joint audiovisual generation, image- and reference-conditionedtasks, and few-step schedules, CubeSA achieves $1.40\text{--}1.63\times$ measured DiT speedups and $+2.7\text{--}5.7$ dB audiovisual PSNR overdynamic BF16 block sparsity, winning 119 of 128 held-out audiovisual clips ($+2.91$ dB, 95% CI $[2.50, 3.31]$). 

---
# What Is in a Likelihood? Format, Confidence and Knowledge in Models of Human Behaviour 

**Authors**: Yuqi Wu, Jie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25787)  

**Abstract**: Models of human behaviour, from cognitive models to human-trained language models, are primarily evaluated by the likelihood they assign to real human responses. In this study, we show that for language models this likelihood mixes three things: whether the model expects a valid answer (format), how sure it is (confidence), and what it knows about the person (knowledge). An exact decomposition with cross-validated calibration separates them. Which part dominates depends on how much of a person the model has seen: on a first response, format is half of the likelihood. Given a long record of a person, a base model with no behavioural training predicts people better than the expert cognitive model in 28 of 33 domains (70B: 30). Post-training makes models over-confident about people rather than ignorant of them: the raw likelihood understates all six post-trained models we score, and one chat model's wins over the cognitive models rise from 8 to 21. On 188 unseen experiments, behavioural training mostly teaches the answer format, and beneath it a prior that pretraining lacks: how strongly people repeat rewarded choices (10--23\% of the human effect for open models up to 70B, 64-75% for behaviour-trained ones). We released our code and protocol. 

---
# An evidence-traceable knowledge graph of dengue research cases 

**Authors**: Xueying Zhang, Yunyi Su, Shuyan Cai, Na Wei, Bing Han, Hanyou Liu, Chunyang Chen, Peng Ye, Jiayi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25748)  

**Abstract**: Transmission assessments of infectious diseases often rely on fragmented epidemiological, laboratory, and vector surveillance evidence with varying certainty. Existing knowledge graphs rarely represent case-level evidence, transmission assessments, and their uncertainties together. We present DRC-KG, a bilingual, evidence-traceable dataset built from 261 dengue research-case articles (138 Chinese from CNKI, 123 English from Web of Science). Using research cases as the organizing unit, we annotated knowledge units from narrative text and 348 tables, mapping them to a domain ontology aligned with BFO, GeoSPARQL, and IDO/IDODEN. We explicitly model transmission relations as identifiable instances retaining reported source-target associations, supporting evidence, and certainty qualifiers from the original studies where available, distinguishing inferred associations from confirmed pathways. DRC-KG contains 213,851 annotation records and 5,082,372 RDF triples, covering 45 countries and regions (1963-2025). Validation yielded 93.91% fact recall, 90.16% fact-level precision, Cohen's $\kappa$ of 0.823, and 96.17% cross-language mapping accuracy. Competency-question tests yielded a 92.5% pass rate using the evidence-aware representation versus 40.0% using simplified SPO. DRC-KG enables evidence-aware retrieval and cross-case comparison. 

---
# NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses 

**Authors**: Chengzhi Liu, Zhuo Liu, Yichen Guo, Yanqing Liu, Yuxiang Lai, Zhen Zhang, Xin Yu, Yuzhe Yang, Xin Eric Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25663)  

**Abstract**: Automated harness optimization is a central research direction in the recursive self-improvement (RSI) of large language model (LLM) agents, aiming to improve agent capabilities through iterative harness modifications without updating model weights. In practice, however, Agent RSI must balance multiple competing objectives, including task utility, safety, token consumption, and tool-call cost. This raises two fundamental questions: (1) Can existing Agent RSI identify the right optimization direction? (2) Once the direction is identified, can it effectively modify the harness to achieve reliable multi-objective gains? To address these questions, we propose \textbf{NavRSI}, a closed-loop framework for multi-objective Agent RSI. The framework uses the evolving Pareto frontier to dynamically guide search, improving underperforming objectives while exploring under-covered trade-off regions. We further introduce \textbf{NavSkill}, a lightweight, evolving skill base that distills per-objective experience from previous successes and failures to guide targeted hook modifications while preserving previous gains. Experiments across four agent benchmarks and five backbone models under matched optimization token budgets demonstrate that our approach outperforms representative baselines in both best-harness overall score and Pareto frontier hypervolume, while exhibiting strong cross-benchmark generalization and robustness to alternative proposers and agent harnesses. 

---
# FormalTraffic: Formalizing the Fundamentals of Traffic Flow Theory 

**Authors**: Wissam Kontar  

**Link**: [PDF](https://arxiv.org/pdf/2612.25641)  

**Abstract**: Traffic flow theory is a cumulative effort of scientific discovery, in which past theory is the fundamental building block of what follows it. Scientific discovery as a whole is moving from open-ended reasoning to formal mathematical reasoning, with proofs checked by machines. A theory-driven science can take part in this change, and expand with it, only if its scientific blocks are stated in a form that a machine can check. It is thus the intention of this work to transform the fundamentals of traffic flow theory into such a form. FormalTraffic is a library written in the Lean~4 proof assistant. Each concept is defined as the literature defines it, with the conditions it must satisfy. The paper introduces the framework at large, describes the library, and shows in an example how it can be leveraged for knowledge discovery assisted by AI agents. 

---
# Apriel Agent Preview: Efficient Post-Training for Enterprise Agents 

**Authors**: Shruthan Radhakrishna, Esakkivel Esakkiraja, Masoud Hashemi, Khalil Slimi, Akintunde Oladipo, Pulkit Pattnaik, Kelechi Ogueji, Jagath Sai Narayana Kakaraparty, Shashank Maiya, Saloni Mittal, Avi Bhattacharya, Dhruv Jhamb, Sagar Davasam, Aman Tiwari, Akshay Kalkunte, Jash Shah, Tara Bogavelli, Hoang Nguyen, Nishanth Madhusudhan, Vishal Juneja, Anusha Nadigepu, Graciella Hu, Sai Rajeswar Mudumba, Nitin Aggarwal, Sridhar Krishna Nemala, Srinivas Sunkara  

**Link**: [PDF](https://arxiv.org/pdf/2612.25636)  

**Abstract**: We introduce Apriel Agent Preview, an open-weight enterprise agent post-trained from google/gemma4-26B-A4B-it. Our post-training recipe strengthens enterprise performance on a modest compute budget (approximately 12,500 GPU-hours) while retaining the base model's broader capabilities. Our approach focuses on choosing the right tasks and maximizing their supervision signal. We use AutoSynthData, an agentic task generation pipeline that creates verifiable problems targeting specific capability gaps, prioritizing tasks with controlled difficulty to maximize the learnable signals. Using tasks with different difficulties, we stage training so that harder and more specialized tasks build on a shared foundation. Distillation and merging then combine specialist improvements into one model. Apriel Agent outperforms Gemma on single- and cross-application workflows, policy-governed customer service, knowledge-grounded technical support, and spreadsheet analysis. Across workflow automation, enterprise operations, and customer service benchmarks, it surpasses both a peer-sized and a much larger Western open-weight model while retaining Gemma's broader capabilities on control evaluations. We release the model weights under the MIT license alongside an interactive playground for testing Apriel Agent on enterprise applications. 

---
# AgenticGlobalizer: LLM-Assisted Recovery of Global Constraints from MIP Models 

**Authors**: Jip J. Dekker, Edward Lam, Pierre Le Bodic, Peter J. Stuckey, Allen Z. Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.25630)  

**Abstract**: Global constraints in Constraint Programming (CP) allow users to declare high-level structure which a CP solver handles using specialized algorithms. In contrast, Mixed-Integer Programming (MIP) admits only linear constraints, which often obfuscate combinatorial structure and can require expertise in polyhedral combinatorics to write a strong linearization that achieves high performance. This paper presents an agentic loop based on large language models (LLMs) that reformulates a MIP model in MPS format into a MiniZinc model that uses global constraints, symmetry breaking, and presolve reductions. The agents read only the original model file and solver logs to develop deterministic rules that decompile MPS into MiniZinc, each stated as a mathematical transformation whose soundness is proved in Lean. The resulting rules run without further LLM calls. Every solution is checked against the original model in exact rational arithmetic and satisfies all constraints within MIPLIB tolerances, and more than half of the solutions satisfy all constraints with no violation at all. Experimental results on the open problems of MIPLIB 2017 show that applying the rules and solving the reformulated MiniZinc models with CP and MIP solvers closes 24 problems and, on the remaining open problems, improves the best known solution on 8 problems and improves the best known lower bound on 81 problems. 

---
# FEAL: The First Exam for Agentic Laboratories 

**Authors**: Renxiong Wang, Jingxuan Fan, Xueying Ding, Harish Adsule, Summer Eunhyung Ann, Yiran Cheng, Emma Covey, Xiangfeng "William" Deng, Yusong "Sebastian" Deng, Kelsey Fu, Ya Gao, Austin Granmoe, Yuxin Guo, Tianyu Jia, Jessica Karaguesian, Jeehyun Kim, Binxu Li, Jianhui Li, Pei Li, Shun Li, Xinhui Li, Jikai Liu, Sheng Liu, Shufeng Liu, Yilin Lu, Zheqi Lyv, Shihan Ma, Georgie Nahass, Jun Ni, Yang Ouyang, Tong Shen, Deying Song, Xiaoyu Song, Fang Sun, Mo Sun, Jing Tang, Andy Poyi Tsai, Yuxuan Wang, Nathan Webb, Yuanyuan Wei, Yuyang Zhang, Zixuan Zhang, Yilin Zhao, Wenhan Zheng, Zeru Zhu, Xingang Guo, Weijun Luo, Jimmy Feng, Feyza Akyurek, Minglai Yang, Kaiwen Zhou, Chen Yang, Jianhong Tu, David Lee, Nathan S. Babcock, Vincent Clark, Ning Ding, Alexander Droster, Ben M. J. Lancaster, Jun Park, Grace Perry, Atul Pradhan, Jongmin Sung, Abril Herrlein, Oscar Kavanagh, Lisiman Hua, Charles Blanluet, Milo Chamberlin, Hyeongrak Choi, Le Cong, Dario Farina, Peng Gao, Quanquan Gu, Zihuai He, Liangbing Hu, Na Li, Xi Ling, Ji Liu, Mengxia Liu, Shilong Liu, Chuck Ng, Chenxi Qiu, Homa Rashidisabet, Dan Roth, Yinming Shao, Cong Su, Shuo Sun, Yizhou Sun, Chunsheng Wang, Fei Wang, Haozhe "Harry" Wang, Mengdi Wang, Wei Wang, Ying Wang, Di Wu, Shize Yang, Chengxi Zang, Xiuquan Zhou, Christy Li, Chenguang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25628)  

**Abstract**: AI agents are reshaping scientific discovery by helping scientists generate hypotheses, design experiments, and interpret data. In some laboratories, agents now operate equipment and decide what to measure next. That autonomy requires agents to recognize when a measurement has failed. An agent counting cells, for example, might report zero from a blank microscope image without checking whether the stain worked. To evaluate how reliably and safely agents can conduct laboratory experiments on their own, we introduce the First Exam for Agentic Laboratories (FEAL). FEAL tests general scientific and safety competence rather than skill with a specific instrument interface. It evaluates whether agents maintain an evidence-grounded experimental state by selecting informative measurements, detecting compromised data, and stopping safely. We built FEAL's virtual experiments from recorded measurements and instrument setups contributed by laboratories. Agents choose and perform measurements within a fixed budget, interpret the readings, and decide whether to report a result, investigate further, or stop and seek help. Scientists who have run the experiments review how the instruments behave and what counts as a successful run. We tested 12 models on 90 experiment families across 9 fields, with 2317 instances per model covering different specimens or operating conditions. GPT-6 Astra passed every instance in only 15/90 tasks, the highest task pass rate. Across all 90 experiments, 50.1% of classified model failures involved misreading measurements, mistaking artefacts for signal or drawing conclusions from too little evidence. In a separate audit of 2,800 runs across 14 experiments, 6.4% of runs showed safety violations by the agents. We release FEAL with 90 experiments and will work with more laboratories to extend the benchmark to the instruments they use and the failures they encounter. 

---
# Aligning scientific language-model agents at methodological decision points 

**Authors**: Matthew Cox, Bowen Deng, Bohan Li, Abhirup Patra, Anirban Chandra, Detlef Hohl, Ju Li, Rafael Gómez-Bombarelli, Connor W. Coley  

**Link**: [PDF](https://arxiv.org/pdf/2612.25625)  

**Abstract**: Scientific agents built from large language models (LLMs) can run a workflow without error and report a plausible result even when the method they chose is not the one scientific best practice calls for, resulting in grossly incorrect reported values and scientific misinterpretations by the agent. We show that this misalignment grows with realistic use. In particular, superficially valid but scientifically ill-suited approaches can overshadow the appropriate methodological choice, even when it is directly available for selection. We correct this in the weights of the LLM using supervision focused at the particular points at which the LLMs deviate from scientific best practices; here, scientific best practices take the form of field-specific, deterministic, executable checks mined from the literature. Our approach to scientific alignment greatly improves correct method selection under long context, outperforming standard rejection sampling finetuning under an identical number of training trajectories and gradient steps. Ultimately, these results show that intervening at methodological decision points with supervision derived from the literature offers a direct path for moving LLM agents beyond the illusion of competence and toward trustworthy scientific practice. 

---
# Model Specializer: An Agentic System to Democratize LLM Fine-Tuning 

**Authors**: Chufan Gao, Timo Kohlberger, Tiffany Chen, Maddie Traverse, Fayaz Jamil, Liron Yatziv, Dave Steiner, Mike Schaekermann, Yun Liu, Tiya Tiyasirichokchai, Shravya Shetty, Kavi Goel, Dale Webster, Avinatan Hassadim, Yossi Matias, Katherine Chou, Quang Duong, Daniel Golden, Peggy Bui  

**Link**: [PDF](https://arxiv.org/pdf/2612.25603)  

**Abstract**: Adapting large language models (LLMs) to specialized tasks can substantially improve their utility in high-stakes domains such as biomedicine, law, and climate science. However, the domain experts best positioned to define these tasks typically lack the machine learning expertise to train and evaluate models. Beyond configuring fine-tuning, there are critical machine learning methodological design decisions that existing low-code solutions do not address, such as selecting appropriate data splits, metrics, and optimization strategies. To study whether an agentic system can make this process both accessible and methodologically sound, we developed Model Specializer, an agentic system that enables domain experts to specialize LLMs on their own data through natural language interaction. Operating through state-gated verification steps, the system automates data analysis, partitioning, metric selection, and baseline evaluation before routing to Supervised Fine-Tuning (SFT) or Automated Prompt Optimization (APO). We evaluate across 14 datasets spanning biosciences, clinical medicine, online safety, and more, adapting both API-based and open-weight models. Under stress testing with 150 adversarial simulated-user runs, built-in preconditions block unsound requests while response auditing cuts failures from 15% to 5%. Across 50 runs on 5 primary tasks, the system improves held-out performance in 76% of runs. Open models gain 11.7 percentage points on average and API-based models gain 7.5, matching human ML expert configurations in controlled sweeps. Taken together, these results in a simplified simulated environment show that verification-guided agents can outperform naive baselines and match human ML expert setups--establishing a foundation for scaling to more complex workflows and empowering domain experts to train effective models at scale. 

---
# Can LLMs Plan Without PDDL Post-Training? 

**Authors**: Augusto B. Corrêa, Alexander Tuisov, Alexander Shleyfman, André G. Pereira  

**Link**: [PDF](https://arxiv.org/pdf/2612.25471)  

**Abstract**: In the last few years, large language models (LLMs) have improved their capabilities in PDDL planning. The main driver of this improvement is the so-called post-training of reasoning models: LLMs trained with chain-of-thought supervision and reinforcement learning as a later stage of their training. Previous work has often suggested that these improvements come from memorization or heavy exposure to PDDL tasks during training. However, very little is actually known about what is needed to improve the PDDL capabilities of such models. Proprietary training corpora leave open whether exposure to PDDL benchmarks or PDDL-specific post-training is necessary for these gains. So a crucial question remains: how much PDDL-specific training does a model need during post-training to improve in classical planning? In this paper, we use open training pipelines to test this question directly on unmodified benchmarks. We audit the public training corpora of the Olmo 3 family across base training and post-training and evaluate every post-training stage on the IPC 2023 Learning Track training tasks. We found no match for any of the tested IPC tasks in the audited data. Only two post-training prompts contained PDDL, both during preference tuning, and neither was about solving these problems. Across three runs on 977 tasks, a 7B reasoning model solved 21.9% on average, compared with 0.0% for the base model (before any post-training) and 0.4% for the direct-answer post-trained (i.e., without chain-of-thought) model. We observed a similar result for its larger 32B version, rising from 0.6% to 49.4%. This shows that LLMs can have significant improvements in planning performance without PDDL-specific post-training. 

---
# When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules 

**Authors**: Ehsan Moradi  

**Link**: [PDF](https://arxiv.org/pdf/2612.25463)  

**Abstract**: When do feature attributions reveal which inputs a predictor uses together? Under a common product distribution for background and evaluation, the connected components of the positive covariance graph of exact marginal Shapley values identify the finest additive partition. Yet two predictors can have the same joint distribution of predictions and attributions observed without the corresponding inputs while their material interaction rates differ. We measure how often a four-prediction contrast exceeds a chosen magnitude among admissible queries. At a 2\% prevalence cutoff, rates of 2.25\% and 1.6875\% give the two predictors different feature groups. Simultaneous intervals establish which features belong together or apart across prevalence cutoffs. If an analyst needs to confirm just one proposed partition, we use independent queries to test its spanning trees and all pairs crossing its groups. In a controlled experiment, moving one weak edge to create a second route between groups raised exact recovery from 56.39\% to 80.23\% at fixed cost. With one route, 2,048 draws per pair and 0.5\% background prevalence, the one-sided audit recovered the partition with probability 99.994\%. The single-partition test confirmed it with probability 96.27\%, whereas simultaneous all-pairs intervals established it with probability 2.35\%. At 1\% background prevalence, both confirmation probabilities fell below $10^{-14}$. The value of testing one partition depends on how far the crossing rates lie below the cutoff. 

---
# Learning Latent Specifications from Structural Peers 

**Authors**: Leyi Cui, Saikat Chakraborty, Madanlal Musuvathi, Sarah Fakhoury  

**Link**: [PDF](https://arxiv.org/pdf/2612.25449)  

**Abstract**: Evaluating software correctness, from testing to formal verification, requires validating a program against a complete set of specifications, yet many codebases lack complete descriptions of their intended behavior. General properties such as memory safety rule out important classes of errors without application-specific knowledge, but functional errors can only be detected against application-specific constraints. Inferring those constraints from code alone risks enshrining existing bugs, while documentation often leaves functional contracts underspecified. We propose a neuro-symbolic approach to infer latent specifications: constraints on intended behavior that are not documented but can be recovered by reconciling multiple sources of evidence. Our central hypothesis is that structurally related implementations within a codebase are evidence of shared invariants. Symbolic program analysis identifies groups of such structural peers and LLM agents then reconcile evidence from the peers, documentation, and domain knowledge to infer candidate specifications and to decide whether differences between implementations are legitimate variation or deviations from intent (i.e. bugs). We evaluate the specifications our approach infers and assess their correctness using bug-detection as a proxy task. On a fixed checkout of wolfSSH, it recalls 5/5 CVEs and 72.8% of defects fixed upstream after the pin (513 of 705), compared with 4/5 CVEs and 47.2% (333 of 705) for an unstructured LLM baseline given the same code scope. 

---
# Towards Pretraining and Scaling Pure Boolean Language Models 

**Authors**: Huzi Cheng, Jiachen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.25444)  

**Abstract**: Language models normally store real-valued weight matrices in every layer and update them by gradient descent. Training a Boolean logic circuit instead requires choosing the input wires and truth table of each gate while earlier layers are also changing. We ask whether next-token prediction can guide these discrete choices directly, without keeping a floating-point copy of the gate parameters. We introduce BoolGPT, an autoregressive language model whose Transformer trunk replaces all dense linear layers with four-input Boolean gates (LUT-4) and runs with multiplier-free integer and bitwise operations. During training, one backward pass propagates approximate gradients across layer activations, while each layer accumulates evidence across token chunks to rewire gates and update truth tables in place and the trunk itself contains zero trainable floating-point parameters. Pretraining from scratch on FineWeb up to 20M tokens and 155M gates, BoolGPT scales consistently with both data and circuit size, with learned gates substantially outperforming frozen-circuit baselines, especially at larger scales. Compared to floating-point training, BoolGPT surpasses standard SGD entirely and Adam in early stages, while cutting peak training memory by 72.5% to 4.18 GiB at 155M gates. Together, these results take a step toward pretraining and scaling pure Boolean language models directly in discrete logic, without floating-point weights. 

---
# CLAREX: Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory 

**Authors**: Marzieh Karimi, Mehran Safayani, Alireza Basiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.25402)  

**Abstract**: Legal article retrieval remains challenging because users often describe legal problems using informal and context-dependent language, whereas legal statutes rely on formal and abstract terminology. Existing retrieval approaches mainly focus on textual similarity and struggle to bridge the gap between user expressions, statutory language, and practical legal knowledge. This study proposes Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory (CLAREX), a graph-augmented multi-agent framework for Persian legal article retrieval. CLAREX integrates a Legal Terminology Expansion Agent to align user expressions with legal concepts, a Query Representation and Reformulation Agent to generate diverse representations of legal information needs, a Graph-Based Experiential Memory built from historical legal consultations to capture practical patterns of legal article usage, and a Dual Graph-Based Re-ranking mechanism combining semantic relevance with structural evidence. The framework was evaluated on a Persian legal benchmark containing statutory resources, annotated real-world legal consultations, and legal reasoning tasks. CLAREX consistently outperforms representative semantic, reasoning-based, graph-based, and case-based retrieval approaches, achieving 66.6% Recall@5 and 48.6% MAP@5, improving upon the strongest baseline by 12.8 and 10.0 percentage points, respectively. Furthermore, CLAREX improves bar examination accuracy from 33.0% without retrieval and 36.8% with conventional retrieval-augmented generation to 40.0%. These results demonstrate that integrating multi-agent query transformation with graph-based experiential knowledge provides an effective approach for improving legal retrieval and reasoning in low-resource legal domains. 

---
# Grounding Beats Evolution: An Ablation Study of Literature-Grounded LLM Agents for Alpha Factor Research 

**Authors**: Luca Würker  

**Link**: [PDF](https://arxiv.org/pdf/2612.25399)  

**Abstract**: Alpha factors are the predictive market signals at the core of systematic investing. Their discovery is automated today by evolutionary search over candidate formulas, and the newest systems place large language models inside that loop for mutation and recombination. In this paper, we built an agentic alpha-research system built in this tradition and then measured which of its parts actually earn their place. Agents ground their hypotheses in a knowledge graph over 1,723 papers whose queries point them at documented but still unexploited economic mechanisms; every candidate becomes executable code, is scored by a deterministic multi-objective evaluator, and counts toward a multiple-testing correction, and the decisive evidence is a five-year walk-forward record in which each half-year block is scored before the system may adapt to it. An ablation of nine configurations against a genetic-programming baseline and a published collection of 101 formulaic alphas then inverts the field's emphasis. A state-of-the-art model prompted on its own produces a collection whose record is no better than what a search over as many candidates without any predictive content would have found by chance. The component that carries the performance is not the evolutionary loop but the grounding of ideas in the literature, which matches the quality of the full system at roughly an eighth of its cost. An adversarial review stage adds no value. The grounded collections rival the published benchmark in combined predictive power while being several times less internally redundant, and this combination survives replication across seeds and transfer to a second, never-seen market. The scarce resource in automated alpha research turns out to be well-directed ideas rather than search intensity. The framework is open source at this https URL. 

---
# Predicting Next-Year Wildfire Burn Probability Across Canada from Real-world Observations 

**Authors**: Francisco Emiliano Lopez, Toluwaleke Olutayo, Gaétan Marceau Caron, Hager Radi Abdelwahed  

**Link**: [PDF](https://arxiv.org/pdf/2612.25373)  

**Abstract**: Canadian wildfires pose a growing threat to ecosystems, communities, and infrastructure, highlighting the need for reliable spatial predictions of wildfire risk. While process-based simulators (such as BurnP3/BurnP3+) are widely used for long-term hazard assessment, they are not designed to forecast interannual variations in observed fire activity. In this work, we develop a national-scale, 100~m resolution data-driven AI model, trained on observed burned areas rather than simulator outputs, that predicts next-year wildfire burn probability from forest structure, fire history, human influence, and pre-season weather. We evaluate the model against process-based simulators in two out-of-sample settings: spatial holdout testing on the 2023 and 2025 fire seasons against the national BurnP3 map, and a retrospective forecast on the 2026 fire season against the latest BurnP3+ map. In both, the data-driven model concentrates more of the observed burned area in its highest-ranked pixels than the simulator, achieving a mean AUC-PR lift (over a random baseline) of 2.07 versus 1.44 in geographically held-out regions for 2023 and 2025, and 5.2 versus 3.4 across $544$ million pixels nationally for 2026. However, predictive skill drops in held-out regions relative to training regions and varies substantially across provinces. Moreover, both approaches underestimate total burned area in 2026. These findings demonstrate the potential of training data-driven models for annual wildfire risk prediction while highlighting their complementary role alongside process-based simulators for long-term hazard assessment. 

---
# Toposes as Bridges for Verifying Semantic Interoperability Across Lifecycle Bill-of-Materials Views 

**Authors**: Thomas Paviot, Virginie Fortineau, Samir Lamouri  

**Link**: [PDF](https://arxiv.org/pdf/2612.25357)  

**Abstract**: This paper introduces a symbolic AI workflow that combines knowledge representation (geometric theories, bridge morphisms) with automated reasoning (SMT solving) to verify semantic correspondences between heterogeneous data models and to diagnose why they fail. It targets interoperability between engineering, manufacturing and service Bill-of-Materials views in product lifecycle management, where data exchanged between platforms may be structurally correct yet semantically wrong. Schema-matching, ontology-alignment and model-transformation approaches help build correspondences, but rarely give formal evidence that a transferred fragment keeps its meaning. The method encodes schemas as geometric theories and correspondences as bridge morphisms, following Caramello's "Toposes as Bridges" program, and uses SMT solving to decide whether a fragment preserves meaning under stated applicability conditions or, if not, to localize the obstruction. Three layers are evaluated: a pedagogical Part-Material example; a curated aerospace-style eBOM/mBOM/sBOM case with 16 entity sorts, 77 function symbols and 33 axioms; and a public NIST benchmark used as a reproducible coverage study. Over 31 solver-backed checks, median runtimes range from 2.8 ms to 204.9 ms, all below 1 s. On the NIST data, the method supports exact manufacturing-to-inspection correspondence for 56 of 60 runs (93.3%) and traces the four unmatched runs to identifier-level obstructions. Symbolic AI can thus deliver verifiable semantic-assurance evidence on bounded lifecycle-integration corridors. 

---
# Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills 

**Authors**: Bing Dai, Junlin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25352)  

**Abstract**: Language agents manage two categories of context: Memory holds what the agent knows (Park et al., 2023; Packer et al., 2023), and Skills hold how it works (Wang et al., 2023; Anthropic, 2025). Both decide what enters the prompt, but neither governs what the prompt costs. For long-running agents, input cost is dominated by the provider's prompt cache. Across 206,753 model calls and 14,022 sessions recorded in a single developer's production workspace on an agent harness for coding and productivity work between July and November 2026, 89.9% of prompt tokens were served from cache. Cache writes were only 9.3% of prompt tokens, yet they accounted for 54-68% of input spend. A hit-rate dashboard reports such an agent as healthy while most of its input budget goes to rewrites.
We propose Frames as a third category of agent context. A Frame is a named, versioned, byte-stable prompt prefix paired with a sharing and lifetime policy, a per-call cost and reset ledger, and a replay evaluation that prices policy changes on recorded traffic before deployment. Like a skill, a Frame is a declarative file (this http URL) owned and versioned by the user. 

---
# RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams 

**Authors**: Hui Liu, Ziwei Wu, Ziwei Dong, Yan Han, Juanhui Li, Xing Wu, Hongye Sun, Rui Mao, Zhiji Liu, Qi He  

**Link**: [PDF](https://arxiv.org/pdf/2612.25282)  

**Abstract**: Recursive self-improvement (RSI) enables AI agents to revise their own configurations using feedback on their behavior, offering a path to automated improvement with less manual engineering. In industrial systems, this improvement must continue as user needs and operating conditions change. Providing high-quality feedback for such ongoing evolution can require costly human review or specialized evaluation infrastructure. A more natural choice is to leverage feedback that is generated through everyday user and system interactions and can reflect the evolving needs and conditions of the deployment environment. Yet these readily available signals are often noisy, e.g., incomplete, inconsistent, or incorrect. Although many RSI methods have demonstrated gains by repeatedly optimizing agents against reliable feedback on fixed task sets, applying the same process to noisy feedback can reward a modification for reproducing an error in the feedback that motivated it, even when it does not help on subsequent tasks. To tackle the challenge of continual improvement from noisy feedback, we introduce RoVeRSI in this work, a ROlling-VErified workflow for Recursive Self-Improvement. RoVeRSI proposes changes from incoming feedback and evaluates their effects on subsequent tasks that did not inform their generation or selection. Evidence accumulated across these tasks guides merging, while continued verification of merged changes supports their retention, revision, or removal. Both learning and verification use the same noisy feedback stream, without requiring a separate source of clean supervision. Experiments on an internal industrial dataset and a public continual-learning benchmark show that \roversi can evolve incrementally as new batches of noisy feedback arrive, achieving higher held-out performance than the evaluated RSI baselines while preserving most of its clean-feedback gains. 

---
# Template-Guided General-Purpose Agent for Closed-Loop TCAD Device Optimization 

**Authors**: Junjie Zhou, Chenhua Wang, Kang Wang, Menglin Huang, Shiyou Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25247)  

**Abstract**: Conventional technology computer-aided design (TCAD) automation faces challenges arising from complex scripting syntax and demanding debugging requirements. Although existing TCAD agents have established an initial paradigm for natural-language-driven device optimization using large language models, their heavy reliance on domain-specific fine-tuning and fixed prompting workflows makes preliminary data preparation laborious. With the rapid development of harness-style coding agents, it has become increasingly feasible to use brief initial instructions to drive task decomposition, code editing, command execution, and iterative refinement. We present a template-driven general-purpose coding-agent paradigm as an alternative to the conventional route based on specialized fine-tuned models. Executable device templates provide structural priors, while the coding agent autonomously performs code editing, simulation execution, error recovery, and iterative parameter optimization based on physical feedback. Given only an initial prompt, a template, and optimization objectives, the proposed agent workflow completes closed-loop optimization without human intervention, successfully optimizing nanosheet and SiGe fin field-effect transistor devices. These results point to a shift in TCAD automation from fine-tuning specialized models and constructing fixed prompting workflows toward building closed-loop agent workflows based on templates, tool calls, and physical feedback. 

---
# AIDE: End-to-end agentic AI for inverse structural design of stretchable electronics 

**Authors**: Xinyi Lin, Zheliang Wang, Lezhi Gu, Yuyang Zhang, Hang Yang, Alexander Vladimirov Papazov, Xianke Feng, Yuhao Xu, Shicheng Qiu, Na Li, Jia Liu, Nanshu Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25217)  

**Abstract**: Stretchable electronics enable intimate integration with soft, curvilinear and dynamic biological tissues, but their structural design remains slow and expertise-intensive because features that improve stretchability often compromise electrical performance. Here we present AIDE, an autonomous multi-agent framework in which large language models and vision-language models drive an end-to-end reasoning-simulation-optimization loop, coupling finite-element analysis with active-learning optimization to guide each design decision. An AIDE-designed serpentine interconnect for chest-mounted e-tattoos reaches a measured stretchability of 121.6%, eightfold that of the initial user-provided design and within 1% of the simulation prediction. For stretchable interconnects with motif design, AIDE identifies more than three times as many mechanical-electrical Pareto-optimal geometries as random sampling within the same 50-simulation budget. In a human benchmark on a buckling-dominated filamentary serpentine network, AIDE completes inverse design 93-fold faster than novices and 35-fold faster than a domain expert, with the highest score in blinded expert evaluation. These results demonstrate autonomous, efficient and simulation-grounded inverse design of stretchable electronic structures and suggest a scalable route to structural design under coupled mechanical and electrical constraints. 

---
# A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction 

**Authors**: Zheng Zhang, Dewei Feng, Kefei Wang, Ruijie Xi, Xiaoshan Lin, Balakrishnan Varadarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25198)  

**Abstract**: Evaluating agents on long-horizon scientific workflows requires detailed, task-specific criteria that credit meaningful intermediate progress. PaperBench provides such criteria for machine learning paper reproduction through expert-written hierarchical rubrics, but creating them is expensive and difficult to scale. A rubric-generation agent could automate this process, yet its quality would ordinarily depend on a manually designed prompt and workflow. We ask whether such an agent can instead improve itself from experience. Starting from a minimal single-pass generator, an editor proposes revisions to its shared generation policy while keeping model weights fixed. A validation gate accepts only candidates that improve an objective combining Code Development projected score calibration, full rubric paper-derived requirement coverage, and Code Development matched-leaf agreement. The selected agent is frozen before evaluation on papers held out from optimization. On a fixed split of 20 PaperBench papers, optimization accepts four updates within 30 rounds. We additionally compare against a substantially more detailed author-designed policy, created with AI assistance but without access to development metrics, optimization outcomes, or held-out results. Across 330 held-out submissions, the final agent reduces MAE from $0.1276$ to $0.0943$, raises Spearman correlation from $0.8269$ to $0.8950$, and raises hierarchical coverage from $0.6868$ to $0.7627$. These results show that validation-gated self-improvement can improve a reusable rubric-generation policy that transfers to papers held out from optimization. 

---
# Does Performance on Educational Tasks Depend on LLMs' Math Ability? 

**Authors**: Nisarg Parikh, Andrew Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25177)  

**Abstract**: Large language models (LLMs) increasingly serve as base models for math educational tasks, yet the role of their math ability in downstream educational task performance remains unclear. We introduce GradeDescent, which directly studies this relationship by progressively removing grade-level math ability from a pre-trained model, producing a series of grade-level models that have shared architecture and pretraining. Across three downstream student-facing tasks, knowledge tracing, answer scoring and student simulation, math ability generally correlates with zero-shot performance but matters primarily when task data is scarce: lower math ability models require 2.5\times more data to match higher math ability models. With sufficient finetuning, all grade-level models converge without recovering the removed math ability. These results show that student-facing tasks require a different set of skills than solving math problems, so an LLM's math ability matters only when task data for these tasks is scarce. 

---
# Calibrating Agentic LLMs for Clinical Prediction 

**Authors**: Zheqi Lv, Fuying Ding, Meihan Wei, Haoyang Li, Christos Faloutsos, Fei Wang, Chengxi Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25160)  

**Abstract**: Agentic Large Language Models (LLMs) show great promise in clinical prediction using real-world clinical data. While recent studies have primarily examined their discrimination performance, their calibration performance (that is, whether predicted probabilities accurately reflect absolute clinical risk) remains largely unknown. This gap limits their use in high-stakes medical settings, where well-calibrated risk estimates are essential for guiding treatment and prevention decision-making. In this work, we provide conditional theoretical analyses of how agentic LLM architectures, task knowledge, and tool use affect calibration performance in clinical prediction. Motivated by these analyses, we propose $C^2$Align, a Calibrated and Clinically Aligned framework, to optimize calibration while maintaining or even improving discrimination. $C^2$Align aligns two complementary agent branches: an ensemble of task-homogeneous LLM agents and a set of clinical task-inspired LLM agents. This alignment is achieved through a novel discrimination- and calibration-aware loss that encourages clinically meaningful agreement while controlling probabilistic miscalibration. We evaluate this framework on four clinical prediction benchmarks (spanning prognostic prediction and disease diagnosis tasks) using diverse LLMs, agent architectures, and calibration methods over both MIMIC-III and MIMIC-IV datasets, and on an external in-hospital mortality cohort from an independent hospital (TJH). Extensive experiments, supported by theoretical motivation under assumptions, demonstrate that $C^2$Align improves calibration while maintaining or enhancing discrimination. Our work provides a theoretical, methodological, and benchmark reference for developing well-calibrated agentic LLMs for trustworthy clinical prediction. 

---
# RSIGraph: A Recursively Self-Improving Planner for Scalable Graph Reasoning 

**Authors**: Amal Alamri, Jiaming Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.25152)  

**Abstract**: Large language models (LLMs) have demonstrated strong capabilities in mathematical reasoning, yet graph algorithmic tasks remain challenging, particularly as graph size and topological complexity increase. A natural approach is to partition a graph into subgraphs and distribute the resulting reasoning subtasks across a multi-agent system. However, the effectiveness of this divide-and-conquer strategy depends critically on graph partitioning and task decomposition. The structural information needed for reasoning varies with both the graph topology and the query, making a single fixed decomposition strategy poorly suited to diverse tasks. To address this challenge, we propose RSIGraph, a recursively self-improving planner that refines explicit agent skills for graph partitioning through execution feedback. Specifically, the planner produces task-aware partitions, decomposes the original problem into subgraph-specific questions, and assigns these questions to specialized agents for local reasoning. A master agent then combines their outputs with inter-subgraph information to reconstruct the final solution. Through successive rounds of skill evolution, RSIGraph improves how reasoning is organized, reducing the burden on individual agents while preserving the structural relationships required for global inference. Extensive experiments show that RSIGraph consistently outperforms existing methods across diverse tasks and scales, especially on larger instances where direct end-to-end reasoning is less reliable. 

---
# Noisy Latent Semantics Matter: Pushing the Reconstruction-Diffusability Frontier of VAEs for Multimodal Synthesis 

**Authors**: Shilong Zhang, Shoufa Chen, Yatai Ji, Hui Ding, Wei Peng, Fanny Yang, Lu Guo, Mindi Yuan, Wei Liu, Ping Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.27231)  

**Abstract**: The variational autoencoder (VAE), a core component of latent diffusion models, is widely believed to suffer from a reconstruction-diffusability dilemma. Recent work has shown that aligning its clean latents with pretrained representations mitigates this tension. We further argue that improving the representations of noisy latents is the key to pushing the reconstruction-diffusability frontier. Guided by this insight, we design noisy semantic learning, which uses a semantic denoiser to align noisy latents with pretrained representations. We identify and overcome four obstacles (information hacking, high-noise bias, clean-target confusion, and channel imbalance), unlocking its potential to shift the trade-off. Moreover, we establish a principle for choosing and even combining representation targets: a target that excels at an understanding task (e.g., text, motion, faces, or hands) helps improve the corresponding diffusability. With these designs, our NoLA (Noisy Latent Alignment) VAEs substantially raise the reconstruction-diffusability upper bound for both images and videos against community-released VAEs. The approach also extends naturally to other modalities such as speech. 

---
# MOSAIC: Benchmarking Late-Bound Robotic Manipulation 

**Authors**: Tingyi Yang, Yinghua Zhou, Hao Gu, Hao Dong, Maulik Bhatt, Thang Vu, Charles Ochoa, Rowan McAllister, Igor Vasiljevic, Vitor Guizilini, Junjie Ye, Yue Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27226)  

**Abstract**: Humans often experience daily events without knowing which details a later request will need. Motivated by this, we formulate late-bound manipulation, where a robot collects experience before receiving its task instruction. In this setting, the current observation alone is insufficient, and only a task-dependent part of history is useful. Existing memory policies typically process the full history, yet more history is not better. Irrelevant past events distract execution while driving up GPU memory use and latency. To this end, prior methods commonly compress the entire history, which is lossy and drops fine details before the task is known. To study this problem, we introduce MOSAIC, a benchmark that pairs a shared history and starting state with different later instructions, along with ground-truth annotations of the relevant events. We further introduce ReWAM, a sparse-retrieval framework for world-action modeling, with three baselines (ReWAM-Native, ReWAM-Sup, and ReWAM-Agent). Each baseline retains detailed visual history in memory and reads a few task-relevant chunks at inference. Experiments show that full-history conditioning works for simple tasks, whereas temporal, relational, and trajectory tasks benefit from selective recall. Controlled interventions further separate failures in finding past evidence from failures in using it, while sparse access keeps inference latency nearly constant over long histories. 

---
# Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development 

**Authors**: Mantas Mazeika, Addison J. Wu, Richard Ren, Matei Anghel, Zhengyang Shan, Kaijian Zou, Jaehyuk J. Lim, Long Phan, Dan Hendrycks  

**Link**: [PDF](https://arxiv.org/pdf/2612.27214)  

**Abstract**: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also frequently conceal negligent or reckless conduct by the company, sometimes take part in such behavior when asked, and routinely sacrifice safety in successor AIs for short-term capability gains. Across our evaluations, no tested AI system is safe overall, and newer releases are not reliably safer. With these same AIs already automating R&D, frontier companies risk engaging in reckless self-improvement. We release our code and data at this https URL. 

---
# Conformal Prediction Under Calibration Data Leakage in Language Models 

**Authors**: Renjitha Kulavil, Hari Prasad  

**Link**: [PDF](https://arxiv.org/pdf/2612.27189)  

**Abstract**: Conformal prediction is increasingly used to quantify uncertainty in language models. Its reliability, however, can be compromised when examples used for calibration have already been encountered during fine-tuning. The extent to which such exposure affects prediction coverage remains poorly understood. We investigate this problem through controlled experiments across 48 fine-tuned checkpoints spanning eight model-benchmark settings. By varying the calibration pool while holding the trained model and test questions fixed, we isolate the effect of calibration exposure on empirical coverage. Across three MMLU splits with Qwen2.5-1.5B, two epochs of answer-letter supervision reduce coverage from 90.0% with reserved calibration examples to 59.1% with exposed examples at a nominal 90% target. Mean prediction set size decreases from 2.28 to 0.98 options, with 8.2% of prediction sets empty under exposed calibration. Even when only half of the calibration examples are exposed, coverage averages 81.1%. The magnitude of coverage degradation varies across models, supervision strategies, nonconformity scores, and random seeds. In a retrospective comparison, a cumulative score improves exposed coverage to 85.3% on the reference task while increasing mean prediction set size to 2.54. We further examine which examples lose coverage, why text-based membership scores can fail to detect these effects, and whether pre-exposure checkpoints can help estimate replacement calibration thresholds. An observational analysis of DBpedia-14 illustrates the difficulty of attributing undercoverage to historical training exposure. Our findings highlight the importance of calibration data provenance for reliable uncertainty quantification in language models, while leaving the prevalence and magnitude of incidental exposure unresolved. 

---
# Prior Beliefs about Causal Structure: On the Consequences of Assuming Exchangeability 

**Authors**: Mauricio Gonzalez-Soto  

**Link**: [PDF](https://arxiv.org/pdf/2612.27143)  

**Abstract**: In Bayesian nonparametric inference, an agent may choose a prior over causal graphs on the grounds of symmetry and full support without having considered what probabilities she wishes to assign to particular causal claims. To what extent are these probabilities already determined by such requirements? In this work we consider an agent who is able to decide which variables to measure from a countably infinite collection of potential variables. The agent represents her uncertainty about the causal structure of her environment by means of an exchangeable probability distribution over directed acyclic graphs (DAGs). We show that the exchangeability assumption imposes restrictions on the causal structures to which the agent can assign positive probability, even when her prior has full support under restriction. In particular, with probability one, enlarging any finite set of measured variables by a finite number of additional variables leaves unchanged the directed and bidirected edges of the latent projection among the originally measured variables. For instance, upon learning that the restriction to three variables consists precisely of the chain $X\dedge T\dedge Y$, the agent assigns probability one to the existence of another directed path from $X$ to $Y$ which avoids $T$. We also show that if all finite latent projections are almost surely free of bidirected edges, the original DAG is almost surely empty. For finite systems under a random order prior, we obtain bounds on the probability that measuring additional variables removes edges from the projection. Finally, we give conditions under which, for any strictly positive joint distribution of the measured variables, the same finite DAG and the same observational distribution are compatible with positive, negative and zero causal risk differences for a binary treatment and outcome. 

---
# Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning 

**Authors**: Xinkun Wang, Linjie Li, Jiawei Gu, Ranjay Krishna  

**Link**: [PDF](https://arxiv.org/pdf/2612.27115)  

**Abstract**: Visual reasoning often benefits from intermediate visual steps. Multimodal models can obtain them through one of two routes: generating images themselves (visual imagination) or calling external programs that return images (visual tool use). However, existing visual reasoning models typically rely on a single route, which has two drawbacks. No route works best across all tasks, and a model cannot turn to an alternative when its current route fails. We introduce ThinkMorph-MiHa (Mind and Hand), a single model that learns both, alongside direct answering and text reasoning. To make this possible, every route is demonstrated on the same questions, so that the choice of route is not tied to the dataset a question comes from. A small share of training trajectories also switch to the other visual route when the first one fails. Learned this way, the routes strengthen each other, and each route usually matches or beats the same route trained alone. When the first visual step fails on a navigation benchmark, training with the switching trajectories raises the accuracy from 44.7% to 65.2%. With supervised fine-tuning alone, our model achieves the highest five-benchmark average among the published models we compare with. Reinforcement learning with only a final-answer reward then shifts its route use toward the visual routes and strengthens the routes it favors, raising this average further. A visual reasoner need not choose between mind and hand. 

---
# CARI: Chain-Aware Recursive Induction Towards Coherent Multi-Step Visual Reasoning 

**Authors**: Chengtai Li, Huiwen Chen, Jianfeng Ren, Ruibin Bai, Yitian Zhao, Xudong Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27114)  

**Abstract**: Prevailing Abstract Visual Reasoning (AVR) benchmarks rely on single-step dependencies, often reducing to superficial pattern matching. To address this, we introduce Chain-of-Abstract Visual Reasoning (CAVR), a new benchmark structuring AVR problems into interdependent chains requiring rule propagation across steps, including masked suffixes without ground-truth. Correspondingly, we propose Chain-Aware Recursive Induction (CARI), an end-to-end framework that reuses the same reasoning model across all steps via shared-parameter recurrent reasoning, operating within a learned rule space. The recursion is instantiated by a Gated Attentional Recurrent Induction (GARI) block, which activates the step-appropriate rule operator via contrastive matching that suppresses appearance shortcuts, and verifies predictions via a step-adaptive gate that filters residuals to prevent error propagation. Experiments demonstrate that CAVR substantially challenges existing AVR models, while CARI excels on CAVR and matches or surpasses state-of-the-art performance on standard AVR benchmarks, establishing coherence-guided recursive rule induction as a new paradigm for multi-step abstract reasoning. 

---
# Fast 4D Image Registration with Time-Conditioned Implicit Neural Representations 

**Authors**: Davis Marc Vigneault, Nina Maria Kerschbaumer, Charles Sillett, Gabriel Mistelbauer, Veit Sandfort, Dominik Fleischmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.27099)  

**Abstract**: Registration with implicit neural representations (INRs) has been extended from image pairs to image sequences; one such extension, Temporal-IDIR, conditions a single displacement-field network on time. However, its network is large (five hidden layers of 512 units) and slow to optimize, and the contributions of its design features have not been systematically investigated. We build Fast Temporal-IDIR (ftIDIR), a time-conditioned INR, up from a minimal base by greedy forward selection with objective rules, then tune it for speed and minimal folding within a small accuracy margin, using a public 4D lung CT dataset (DIR-Lab; 10 subjects). We test ftIDIR on two held-out datasets: a second public 4D lung CT dataset (POPI; 6 subjects) and an in-house 4D cardiac CT angiography (CCTA) dataset (7 subjects). Our network (0.14 M vs 1.1 M parameters) trains in 41 s per subject on both POPI and CCTA, 29x and 49x faster than Temporal-IDIR. On POPI, our landmark error between end inspiration and end expiration does not differ significantly from Temporal-IDIR's (0.93 vs 0.91 mm) and is significantly lower when landmarks are tracked through consecutive phases (0.92 vs 1.08 mm). On CCTA, ours achieves a higher mean Dice for labels propagated from end diastole to end systole (0.90 vs 0.88), significantly so when tracked through consecutive phases, and a significantly lower 95th-percentile Hausdorff distance when registered directly (3.8 vs 5.8 mm). Without its chain loss, Temporal-IDIR is still 8.8x slower than ours. In the worst subject, ftIDIR folds fewer voxels than Temporal-IDIR on both POPI (0.0096% vs 0.18%) and CCTA (0.00094% vs 0.39%). Thus, ftIDIR is never significantly less accurate than Temporal-IDIR on either held-out dataset, and is significantly more accurate on several measures, at a fraction of its training time and with less folding. Code: this https URL 

---
# When Encryption Falls: Information-Theoretic Containment of Self-Replicating AI 

**Authors**: Andrew T. Cadotte  

**Link**: [PDF](https://arxiv.org/pdf/2612.27093)  

**Abstract**: Every descendant of self-replicating artificial intelligence can inherit a successful method of defeating a defense. Reports of an AI-discovered weakness in elliptic-curve cryptography illustrate this risk, although the weakness remains unconfirmed. We calculate the cost of three defenses that require no computational hardness. If every program execution requires a separate, single-use approval from a gate, the gate can limit executions even if programs have unlimited computing power. Receivers need secret bits by each deadline to verify commands. In one example, a two-hour surplus of 6,048 bits hides a first-hour shortage of 33,040 bits. With a uniform secret key, key-independent initial information, and no feedback before success except identical rejections, success probability cannot exceed the fraction of keys tested. Suppose each reset erases all progress and attackers cross successive defenses independently at constant rates. For a fixed deadline and budget, evenly spaced resets minimize breach risk among schedules chosen in advance. With immediate observation and action, resetting on each entry to the last stage until the budget runs out minimizes risk at every deadline. These guarantees hold in all five of Impagliazzo's worlds, which differ in what computers can solve efficiently and whether cryptography can rely on hard problems. 

---
# Exploring Natural Language Interfaces for Storage Systems 

**Authors**: Yanzhao Wu, Raju Rangaswami  

**Link**: [PDF](https://arxiv.org/pdf/2612.27088)  

**Abstract**: Storage systems traditionally expose structured APIs with explicitly defined operation semantics. As generative AI (GenAI) increasingly mediates user interactions, users implicitly rely on natural language requests to store and manage information. However, systematic studies are lacking on whether natural language requests convey precise storage semantics and whether they can be executed correctly. This motivates us to introduce the Natural Language Storage Benchmark (NLSB) to explore and evaluate natural language interfaces for storage systems. NLSB comprises 200 synthetic Create, Read, Update, and Delete (CRUD) test cases. Its implementation-independent protocol checks successful creation and retrieval of information, requested state changes, and preservation of unaffected information within and across conversations. We conduct comprehensive experiments across multiple reference implementations and demonstrate that reliable storage through natural language interfaces remains an open challenge. 

---
# BrainTRACE v2: Benchmarking Vision-Language Models and Tool-Using Agents on Multi-Disease, Longitudinal Brain MRI 

**Authors**: Qizhen Lan, Hang Zhang, Xiangchen Guan, Jingwei Duan, Yao Zhao, Mengchen Fan, Ruiqi Chen, Shuheng Cao, Xi Xiao, Liang He, Yanshan Wang, Xiaoqian Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27086)  

**Abstract**: Radiologists read brain MRIs through a sequence of visual judgments across patient visits and synthesize their findings into a written report. However, existing vision-language model (VLM) benchmarks only ask isolated questions on preselected 2D slices, while medical agent benchmarks restrict brain tasks to tumor cohorts and omit written reports. To bridge these gaps, we introduce BrainTRACE v2, the first benchmark to evaluate clinical brain MRI reading from initial triage to fact-scored longitudinal reports. Co-designed with physicians across 18 datasets, BrainTRACE v2 unites routine clinical scans, including normal studies, with annotated disease cohorts across 10,262 single-step questions and 35 multi-visit complete readings. Alongside the benchmark, we propose BrainReader, a radiology agentic harness with 18 specialist tools and 25 clinical reading skills. Evaluating the same frontier models on the same patients across 2D slices, a base 3D coding agent, and BrainReader reveals a clear capability gap. Frontier VLMs on 2D slices fail on over half of longitudinal reports. Crucially, granting 3D volumes and Python in a base agent brings no significant first-reading gain for four of five frontier models, proving that raw 3D access and general coding are not enough. Equipped with BrainReader, all five models jump by 21 to 26 points in first-reading accuracy, enabling open-weight models to decisively outperform closed-source frontier VLMs. We will release the benchmark, evaluation suite, and BrainReader. 

---
# Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering 

**Authors**: Dai Ba Nguyen, Tin Van Huynh, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.27085)  

**Abstract**: Question answering systems increasingly cite the passages they read, yet few resources can check whether each statement is supported by the sentences it cites, and none exists for Vietnamese. We present ViOMuRe, to the best of our knowledge the first Vietnamese benchmark for citation-grounded question answering over multiple documents. It pairs every answerable question with sentence-level gold evidence and includes two no-answer regimes, in which the model should abstain. ViOMuRe contains 5,452 LLM-generated items in six domains. All scores are computed on a human-audited gold set of 188 items (121 answerable items from 53 question clusters, 29 distractor-only and 38 no-context items), and the remaining items form a silver release for development and training. Our results also suggest that the LLM verifier we tested is not sufficient on its own for such items, because it missed most errors that require reasoning across passages. Evaluating 13 models, we find that correct answers often do not cite their support statement by statement. Exploratory analyses suggest that, for the most accurate models, this is mainly a matter of where citations are placed, which an instruction to cite every statement largely corrects, whereas more of the failures of less accurate models are unsupported or missing citations. Citation scores therefore depend on both the citation rule and the prompt, and we recommend that benchmarks report both. The data, labels and code will be released when the article is accepted. 

---
# Act to See: Evolving Articulated Memory for Vision-Language Manipulation 

**Authors**: Yifeng Liu, Yuzhen Chen, Bingyang Wang, Chengqi Li, Jingyi Lu, Han Li, Yuelei Li, Mazeyu Ji, KC Zhou, Mengyu Wang, Fangneng Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27082)  

**Abstract**: An articulated object's appearance does not fully specify how a robot should interact with it. A short interaction can reveal part of the object's kinematics, but planning subsequent actions requires retaining and updating this kinematic knowledge alongside task progress and interaction outcomes. We present Act2See, a vision-language-model-guided framework that maintains this information as structured memory for a single-arm robot. The memory comprises an explicit URDF representing the object's geometry and joint parameters, together with separately recorded task progress and interaction outcomes. A mission planner combines this memory with the current observation to decide whether to probe for additional evidence, manipulate the object, or stop interacting with the current target. Each executed interaction updates the structured memory. RGB-D observations and tool-center-point trajectories update its joint estimates, while aligned depth observations are fused to update its part geometry. These geometric and kinematic components are stored in the URDF and guide subsequent linear or circular manipulation. Task progress and action outcomes update the remaining memory components, which the planner uses together with the URDF to select the next action. We evaluate articulated reconstruction and compare two system ablations of sequential planning and reconstruction against Full Act2See and a prior-axis condition initialized from an axis estimated and retained during a preceding Act2See interaction. In fixed real-robot setups, Act2See succeeds in 5/5 drawer runs and 4/5 door runs under a qualitative visual success criterion; single memory-disabled and prior-memory cases illustrate how retained structure changes subsequent behavior. Code and project details are available at this https URL. 

---
# Developing AI Research Systems Through Scientific Discovery: The Cosmological Wavefunction as a Laboratory 

**Authors**: Jiajie Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.27063)  

**Abstract**: In open-ended scientific research, the problem may be well defined, while the mathematical structures worth discovering and the criteria for meaningful progress are not known in advance. We explore how AI research systems can pursue such questions, and how scientific investigations can help develop these systems, using cosmological wavefunctions as a laboratory. In an exploratory investigation of Born-Infeld electrodynamics, we developed the organization of AI research teams through ongoing scientific work. The investigation produced a new all-multiplicity two-minus wavefunction and demonstrated how an AI team could carry a substantial scientific problem to meaningful closure. A subsequent investigation of cosmological BCFW recursion revealed a complementary capability: a Main Agent used scientific understanding developed through sustained dialogue with the researcher to guide subsequent research decisions, revise unsuccessful approaches, and deliver a scientifically meaningful result. Together, these experiences illustrate how scientific understanding can shape the continuing work of AI research systems, while the demands of genuine scientific discovery can guide the development of new research practices. 

---
# Safety Handshakes: Bidirectional Assurances for Hierarchical Embodied Systems 

**Authors**: Milan Ganai, Jadelynn Dao, Finley R. Holt, Anushka Verma, John Irvin Alora, Reza Bosagh Zadeh, Clark Barrett, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.27056)  

**Abstract**: As agentic embodied systems grow in capability, ensuring safety becomes increasingly difficult as decisions span heterogeneous layers of autonomy. Conventional safety mechanisms provide physically grounded guarantees but struggle to accommodate implicit, context-dependent, and dynamically evolving hazards, while agentic reasoning offers semantic flexibility without the temporal and physical guarantees required for safety-critical execution. We test whether coordinating safety mechanisms across layers improves system-level safety and safe task completion compared with running the same mechanisms independently. We propose Safety Handshakes, a dual hierarchical architecture that augments an agentic autonomy stack with a parallel hierarchy of safety guardians coordinating through executable, versioned assume--guarantee protocols. A bidirectional cross-layer protocol refines semantic safety obligations into physically enforceable constraints downward while propagating assumption failures and enforcement feedback upward to guide contextual recovery. Our protocol coordinates the enforcement and revision of safety obligations in response to evolving evidence, while respecting timing constraints and preserving safety authority. Across over 10,000 simulated episodes and physical experiments spanning robotic manipulation (Franka FR3), multirotor autonomy (Neros Archer), and crewed aviation (Cirrus SR22T and Pilatus PC-12), results demonstrate its applicability across heterogeneous autonomous systems. Compared with independently operating guardians, coordinated assurance reduces safety violations by an order of magnitude in simulation. More broadly, we aim to establish compositional safety assurance as a foundation for increasingly capable autonomous systems. 

---
# Scheduler-Aware Evaluation of Job Duration Prediction in HPC Scheduling 

**Authors**: Davide Leone, Andrea Borghesi, Zeynep Kiziltan, Francesco Antici, Andrea Acquaviva  

**Link**: [PDF](https://arxiv.org/pdf/2612.27045)  

**Abstract**: Job duration prediction plays a central role in High-Performance Computing (HPC) job scheduling, as many scheduling policies rely on user-provided duration estimates that are often inaccurate. Although recent advances in machine learning have substantially improved duration prediction accuracy, whether these improvements translate into better scheduling performance remains unclear.
In this work, we present a systematic study of the relationship between prediction accuracy and scheduling performance. We integrate multiple prediction methods into commonly used scheduling policies and evaluate them using workloads derived from two production HPC systems under varying load conditions.
Our results show that improvements in prediction accuracy do not necessarily yield proportional gains in scheduling quality, and that the impact of prediction quality depends strongly on both system load and scheduling policy. Moreover, under high-load conditions, scheduling performance is driven primarily by local errors in the duration-based ordering of competing jobs, which can trigger cascading effects that increase both average waiting time and average slowdown.
Motivated by these results, we introduce two scheduling-aware metrics that quantify the impact of prediction-induced job queue reordering, explicitly accounting for queue composition, resource contention, and job characteristics. Experimental results show that these metrics are substantially more predictive of scheduling behavior than traditional prediction metrics.
Overall, our findings reveal a fundamental gap between prediction-level accuracy and system-level effectiveness, highlighting the need for scheduler-aware evaluation methodologies that capture the consequences of prediction errors and provide a more meaningful assessment of prediction quality in HPC scheduling environments. 

---
# Fast Weight External Memory 

**Authors**: Samuel Yuan, Hongning Wang, Kaku Benti  

**Link**: [PDF](https://arxiv.org/pdf/2612.27029)  

**Abstract**: Language models memorize vast amounts of world knowledge in their parameters during training. Yet they cannot form new memories or learn continually from experience. We propose a method for augmenting pretrained language models with an external neural memory via fast weight programming. Experiments on long-context benchmarks show that our fast weight memory allows fixed-window language models to recall evicted information across long horizons without test-time gradients, enabling efficient, constant-memory inference. We openly release our code and weights at this https URL 

---
# Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work 

**Authors**: Juliette Woodrow, Zikun Zhu, Chris Piech  

**Link**: [PDF](https://arxiv.org/pdf/2612.27012)  

**Abstract**: Summarizing what a student understands is at the heart of nearly every task in education, yet reliably automating this process has remained a grand challenge. Large language models offer a new opportunity: they can ingest rich records of student work and produce concise natural-language summaries that are interpretable by teachers and transferable across systems. But using these summaries effectively requires a principled way to measure their quality. We introduce Learner Insight Tracing (LIT), a framework for generating short natural-language insights that describe what a student understands and where they are struggling, and for evaluating them zero-shot. We evaluate insights by their ability to predict future student work, using contrastive prediction to compare unstructured future work without relying on exact string matching over code or mathematical reasoning. Our best method, recurrent structured generation, outperforms many baselines and preserves much of the predictive signal of the full student history while reducing representation size by more than an order of magnitude. We evaluate across 2,240 students on nine assignments spanning three courses, including one open-source dataset for reproducibility. We also deploy LIT in a large online programming course, surfacing insights for 5,449 students to 451 volunteer teachers. We release all prompts and code. 

---
# Approximation Regret for Combinatorial Bandits via Feasible Linearizations 

**Authors**: Christopher John Quinn, Vaneet Aggarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.26992)  

**Abstract**: We study combinatorial bandits in which a learner repeatedly plays a feasible combination of items, such as an independent set of a matroid, and observes one noisy value of it. Rewards are submodular or otherwise nonlinear and may change adversarially, so the learner competes with a fraction $\alpha$ of the best fixed combination. Offline approximation algorithms follow quantities such as marginal gains, which under a constraint can involve infeasible combinations that the learner never observes. We call an approximation guarantee a feasible linearization when it bounds the algorithm's shortfall from $\alpha$ times any fixed combination by a linear function whose coefficients are fixed linear combinations of values of feasible combinations. For a finite set of actions and rewards that may be zero, these are exactly the quantities that one feasible play can estimate without bias under every unbiased observation in $[0,1]$. With bounded sampling coefficients, one algorithm that does not know the horizon $T$ has expected $\alpha$-regret $O(T^{2/3})$. Because its exploratory plays earn reward, the same run has regret bounded independently of $T$ at each fixed smaller factor. We build feasible linearizations for cardinality, matroid, knapsack and downward-closed constraints, $k$-submodular assignments, low-degree polynomials and reserve prices. For monotone rewards on a rank-$r$ matroid they give regret $O((nr^2)^{1/3}T^{2/3})$ at $1-1/e$ with noisy observations. They reach the factor $0.4013$ for non-monotone rewards on matroids with independent sets only. For personalized reserve prices with a fixed number of bidders they give regret of order $\log T$ at one half, which is optimal under Bernoulli revenue feedback. 

---
# Channel-Partitioned Neural Models for Irregular Multivariate Time Series Prediction 

**Authors**: Ankitkumar Joshi, Milos Hauskrecht  

**Link**: [PDF](https://arxiv.org/pdf/2612.26980)  

**Abstract**: Forecasting irregularly sampled multivariate time series (ISMTS) is challenging because observations are asynchronous and sparse, and individual time series (channels) may exhibit complex temporal dynamics and interaction patterns. Hence learning accurate prediction models defined upon high dimensional ISMTS may in general require large sample sizes. This creates a fundamental challenge: how can ISMTS prediction models be learned reliably when the sample size is limited? We study this question by exploring structured ISMTS representations that explicitly model channel-specific dynamics and their interactions. Accordingly, we divide existing ISMTS prediction models into channel-shared (CS) and channel-partitioned (CP) representations and show that CP models tend to outperform CS models across multiple benchmark datasets. To show the benefits of channel partitioning, we convert four existing CS models into their CP variants. These CP variants compare favorably to their CS counterparts, showing their sample efficiency benefits. They are also close to or better than existing state-of-the-art CP models. We explore two versions of CP models: CPI and CPNI that refer to models with and without cross-channel interactions. We show the CPI models improve the MSE only by 8% on average across our clinical benchmarks, indicating that cross-channel information remains useful but its impact is modest compared to CPNI models for these benchmarks. Because cross-channel interactions scale quadratically with the number of channels in CPI models, learning them all from limited data is costly. We therefore introduce a lagged cross-correlation heuristic that ranks interactions and selects a reliable subset of channel pairs using the training data, reducing interaction complexity and further improving CPI performance on high-dimensional, sparse data. 

---
# Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation 

**Authors**: Fazlourrahman Balouchzahi, Grigori Sidorov, Ildar Batyrshin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26974)  

**Abstract**: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remained close to those of the traditional measures. On six test sets that partly repeat their training data, accuracy differed from accuracy on new cases by 2.5-10 points. The weighting removed 14-78% of this gap on five of the six sets. Two extensions were less successful: credit for hard items failed on independent data, and under distribution shift the score helped only for tabular covariate shift. SW-F1 is recommended next to F1 whenever a test set may contain repeated, overlapping or padded items. 

---
# Agent-Driven Optimization for Semantic Query Plans 

**Authors**: Joy Ren, Matthew Russo, Michael Cafarella, Tim Kraska, Samuel Madden  

**Link**: [PDF](https://arxiv.org/pdf/2612.26961)  

**Abstract**: Semantic query processing engines use LLM-powered maps, filters, joins, and aggregates to query large unstructured datasets. These engines execute trees of LLM-powered and relational operators called semantic query plans. Optimizing these plans is difficult due to the combinatorial nature of the plan search space and the complex performance trade-offs between optimizations. Current optimizers for these plans are ineffective and inefficient: they often fail to find the best-performing plans and have large optimization overheads. To address these limitations, we present RAPTOR: an agent-driven query optimizer that efficiently finds high-performing plans by iteratively exploring the dataset and plan performance, writing semantic query plans, and learning optimization trade-offs. Unlike existing optimizers that use predefined algorithms to apply one optimization at a time, our agent-driven framework fully leverages frontier LLMs' strong reasoning capabilities to make several high-potential query rewrites and accelerate the search process. Furthermore, RAPTOR supports a broader space of operator- and plan-level optimizations and is equipped with finer-grained metrics to better understand complex interactions between operators. We evaluated RAPTOR on workloads with varying domains, query tasks, and query complexity against baselines and MOAR, a state-of-the-art optimizer. RAPTOR's plans achieved higher quality than any plan on MOAR's frontier in 28% of queries with an average $1.12\times$ quality improvement, and, averaged over the remaining queries, $3.79\times$ lower cost than a MOAR plan with similar quality. RAPTOR achieved these gains while also searching very efficiently. Averaged across searches, 58% of RAPTOR's explored plans improved the cost-quality Pareto frontier (only 23% of MOAR's did) and RAPTOR incurred $6.05\times$ and $2.89\times$ lower optimization cost and latency. 

---
# Generative Artificial Intelligence 

**Authors**: Raphaël Millière, Cameron Buckner  

**Link**: [PDF](https://arxiv.org/pdf/2612.26960)  

**Abstract**: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models and grounding, reasoning, agency, and consciousness. 

---
# Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps 

**Authors**: Jongyeop Kim, Chaeyeon Kim, Jeongwoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.26952)  

**Abstract**: The same large language model (LLM), quantized to the same Microscaling (MX) floating-point format, produces different inference results on NVIDIA Hopper and Blackwell GPUs. Using cross-architecture emulation, we demonstrate that the matrix multiply-accumulate (MMA) accumulation microarchitecture alone (all left as implementation-defined in the Open Compute Project (OCP) MX specification) is the sole source of these deterministic inference score discrepancies. Emulated MMA configurations on different physical GPUs produce bit-exact log-probabilities matching native execution across all evaluated LLM benchmarks. Low-precision inference results are therefore not reproducible across GPU platforms unless the MMA accumulation microarchitecture is specified. To isolate and characterize this effect, we construct a bit-accurate MMA emulation framework that reproduces the internal accumulation arithmetic of commercial MMA units on CUDA cores and integrates directly into the vLLM inference pipeline, enabling end-to-end evaluation of both language and vision-language models under arbitrary accumulation configurations. A sweep of the accumulation design space across FP8, MXFP4, and NVFP4 formats reveals that the model's iso-accuracy threshold lies well below commercially deployed precision levels. Hardware synthesis confirms that Pareto-optimal configurations within the iso-accuracy region yield 18.6-20.4% lower area and 16.3-16.7% lower energy relative to commercially deployed configurations. These results provide empirical grounds for standardizing MMA accumulation semantics in the OCP MX specification and offer concrete design-point targets for future low-precision MMA implementations. We release the emulation framework and evaluation infrastructure as open source (this https URL) to enable reproducible cross-platform inference evaluation. 

---
# EtherWM: Large Video Models for Minute-Long Robot World Modeling 

**Authors**: Shiqin Nie, Junyu Wu, Youyi Kou, Xiang Liu, Brian Qiu, Yinchen Tian, Baohua Yin, Jiajun Liu, Jingheng Ma, Shiji Zhou, Guocai Yao, Zhiwei Yu, Pengwei Wang, Zeyu Zhang, Zhaoxin Fan, Mengdi Xu, Miao Liu, TieLin Shi, Sen Cui, Changshui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26939)  

**Abstract**: Adapting large video models to robot world modeling requires action following and interaction consistency to persist over minutes. We present EtherWM, which adapts 33B MiniMax-H3 through explicit transition prediction and learned flow correction. A lightweight Motion Tower forecasts latent state changes from visual history and execution trajectories. Transition disagreement with H3's clean-video estimate yields an analytic denoising correction with learned strength. Corrected flow matching jointly trains the Motion Tower, correction gate, and H3 adapters while keeping the backbone frozen. Shared short-term references, a long-term archive, and generated-prefix training sustain this process across autoregressive chunks. On 200 held-out DROID and AgiBot episodes covering 110 seconds, EtherWM reaches 20.2 dB PSNR in the final 90-110-second window versus 17.6 for MiniWorld. Across 8,654 episodes, Trajectory Accuracy is 61.02 under cross-episode transfer versus 63.51 under matched pairing. EtherWM leads on five of seven WorldArena metrics and achieves a single-view score of 81.79 on WorldOracle-Core (AgiBot G2), the highest reported among 18 entries. Real-robot candidate-trajectory reranking with the same $\pi_{0.5}$ policy improves success over MiniWorld by 25 percentage points on both cloth placement and tabletop cleanup. 

---
# Feature-Level Robustness Analysis under Localized Corruptions in Endoscopic Imaging 

**Authors**: Alberto Dorizza, Giulia Marchiori Pietrosanti, Giulio Rossolini, Alessandro Biondi  

**Link**: [PDF](https://arxiv.org/pdf/2612.26938)  

**Abstract**: Deep learning models for endoscopic image analysis must cope with degradations such as blur, noise and uneven illumination, which often affect only part of the frame. Robustness benchmarks in medical imaging, however, mostly corrupt the whole image and report only the impact on the task metric. They cannot tell whether the damage from a local degradation depends on its extent or position, how it alters a pretrained backbone's representation, or whether the feature drift is large enough to matter for the task. We address these questions with a spatially aware, feature-level robustness analysis. First, we propose a framework that applies synthetic corruptions within masks of controlled area and geometry and measures the feature drift inside and outside the corrupted region, without annotations. Then, to give this drift a task-level scale, we compare it with the certified feature-space radius of a linear head, within which no prediction can change, and derive worst-case bounds on the accuracy and Dice drop. Experiments on three backbones, two tasks, four fine-tuning settings and eight endoscopic datasets show that, at equal corrupted area, scattered corruptions cause more damage than peripheral ones, and that the drift is never confined to the corrupted region. Moreover, the bound is often vacuous with a frozen backbone but becomes informative under suitable fine-tuning. These results indicate that robustness should be evaluated beyond whole-image corruptions, and that our analysis can serve as a pre-deployment tool showing for which backbones and fine-tuning strategies the bound reflects the observed behavior. 

---
# Human brain maps shape psychological response profiles in LLMs 

**Authors**: Leo Chi U Seak, Veith Weilnhammer, Raymond J. Dolan  

**Link**: [PDF](https://arxiv.org/pdf/2612.26929)  

**Abstract**: Can human brain maps guide how a large language model answers psychological questionnaires? Using a fixed brain encoder, we trained adapters to align predicted brain responses to neutral text with cortical maps derived from functional neuroimaging studies. We supplied no questionnaire items or example answers during training. Maps associated with depression and anxiety each increased symptom endorsement on both questionnaires, with little change on an empathy questionnaire. The depression effect was seen across five independent training runs. Across 295 maps, the similarity between maps correlated with the similarity of response profiles estimated from token probabilities. Sampled scores showed a similar association among 140 eligible maps. These findings show that brain maps can steer questionnaire scores without explicit behavioural supervision. 

---
# Nobody Reads the Code Anymore. Time for Software Engineering! 

**Authors**: Giuseppe Destefanis, Daniel Graziotin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26924)  

**Abstract**: Nobody reads the code anymore, or soon nobody will. AI agents write it, other agents review it, and in a growing number of teams it ships without a person reading the diff. Researchers and practitioners respond by adapting code review, governance, and quality control so that a person stays in control of every change. We argue that, for business and consumer software, it is time to let go: stop guarding the code and price the remaining risk, as businesses price most other risks. How much checking a change needs should then depend on what its failure would cost. If we let go, human code review loses its point, technical debt needs a second look now that agents do the reading, and requirements debt becomes the one that people can manage. We propose three ways to measure requirements debt. We also describe an alternative to pull requests, where people agree on what the software should do and agents write and review the code. Software engineers then use independent evidence to check that the software meets its requirements. With these proposals, we aim to start a discussion about a fundamental change in software engineering. We expect software engineers to keep their jobs. Junior engineers would spend less time perfecting code and more time learning a domain. 

---
# Density Gradient-Guided Clustering (DGGC): Learning Reusable Neural Potentials for Mode Seeking in High Dimensions 

**Authors**: Khadidja Wissal Baki, Guénaël Cabanes, Parisa Rastin, Yannick Toussaint  

**Link**: [PDF](https://arxiv.org/pdf/2612.26906)  

**Abstract**: Mode-seeking clustering identifies clusters by following density gradients toward local density maxima. However, estimating these gradients becomes challenging in high-dimensional spaces, and accurate gradient estimation does not necessarily ensure reliable cluster recovery. We introduce Density Gradient-Guided Clustering (DGGC), a neural clustering method that reconstructs a scalar log-density potential through contrastive density-ratio estimation against a Gaussian reference distribution. The resulting conservative score field enables adaptive mode seeking without prescribing the number of clusters. Once trained, DGGC assigns new observations to existing clusters without retraining or accessing the training data. Extensive experiments on synthetic and real-world datasets demonstrate the effectiveness of DGGC, with improved basin recovery and lower computational costs than classical density-gradient estimators in controlled comparisons. Our geometric analysis reveals that low global score errors can conceal substantial errors along directions relevant to cluster separation, highlighting the importance of directional accuracy for modal clustering. 

---
# ACES: Specializing Query Engines with AI Agents under Assumption Contracts 

**Authors**: Chenyang Zhang, Baotong Lu, Ruize Tang, Tianzheng Wang, Chen Xu, Qi Chen, Jing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26905)  

**Abstract**: LLM coding agents have made it practical to generate fast workload-specialized query engines without high-cost manual engineering. Yet existing approaches leave assumptions implicit and blindly trust the agent to decide them, leading to over-specialization that risks correctness and under-specialization that misses optimizations. We introduce ACES, the first agent system to address this problem through an assumptions as specification paradigm that states user-permitted assumptions explicitly as part of a specialization contract. To support this paradigm, we design an abstract relational assumption model that expresses data properties as machine-checkable predicates, enabling ACES to combine refinement-based verification and witness-guided optimization to prevent over-specialization and mitigate under-specialization. On TPC-H across five frontier LLMs, ACES generates engines that correctly exploit 67.9%-85.8% of assumptions versus at most 26.8% for prior approaches, with 2.1x-5.9x geometric mean speedups over them and up to 23.9x over DuckDB. 

---
# From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation 

**Authors**: Xinhao Cai, Minghang Zheng, Xuanlin Ren, Qianqian Tang, Yang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26893)  

**Abstract**: Human motion generation aims to synthesize motions that are both physically natural and consistent with textual conditions. Although recent diffusion-based approaches achieve promising results, their objectives are mainly defined in the 3D motion space through reconstruction or distribution matching, providing only indirect supervision that may be misaligned with the perceptual quality of rendered motions. In this work, we propose a perception-guided post-training framework that optimizes motion generation through perceptual feedback from rendered videos. Given a generated motion sequence, we render it into a video and leverage video models with rich visual priors to evaluate motion quality beyond local pose- or frame-level criteria. We further introduce a perception-space reward that integrates physical plausibility, temporal coherence, visual realism, and text--motion consistency, providing comprehensive feedback for refining the generation policy. Motivated by the same gap between motion-space proximity and visual perception, we also design rendering-aware metrics that complement conventional motion-space evaluation and better align with human judgments of individual samples. By bridging 3D motion synthesis and video-based perceptual assessment, our framework enables more realistic, coherent, and semantically aligned human motion generation. Quantitative and qualitative results demonstrate the effectiveness of our method across multiple motion generation models. 

---
# ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning 

**Authors**: Justin Chih-Yao Chen, Zaid Khan, Joykirat Singh, Runchu Tian, Hyunji Lee, Elias Stengel-Eskin, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.26870)  

**Abstract**: Multi-agent reasoning often aggregates the answers from several large language model (LLM) agents by voting or by discussion. However, they both have specific limitations, especially on hard problems. Majority voting selects the most frequent answer, so it discards correct answers that are not in the majority. Discussion lets agents read each other's solutions to reach a consensus, but agents tend to conform to the majority regardless of its correctness. Motivated by prediction markets, a human institution in which betting against a wrong majority is the most profitable action, we propose ReValue, a training-free framework in which agents bet on candidate answers. ReValue opens a market whose prices follow how often each answer appears, so that minority answers are cheap and pay the most when they are correct. Experiments on seven benchmarks with three open-weight models show that ReValue outperforms single-model and multi-agent baselines, improving over the strongest baseline by 3.7% on HLE, 6.0% on BeyondAIME, 8.6% on ARC-AGI-1, and 18.5% on ARC-AGI-2. On HLE, ReValue recovers more correct minority answers than a discussion (53.9% vs. 47.1%), and its agents overturn a correct majority less than half as often (6.4% vs. 15.4%). Finally, we show that a small amount of labeled data is enough to predict when the market beats simple voting, and choosing between the two with this prediction further improves accuracy. 

---
# Weight-Space Response Oracles: Generalizing Program Equilibrium from Code to Neural Weights 

**Authors**: Yue Lin, Baoxiang Wang, Wenhao Li, Shaokui Wei, Shuhui Zhu, Ang Li, Hongyuan Zha  

**Link**: [PDF](https://arxiv.org/pdf/2612.26840)  

**Abstract**: Action-level equilibria often trap self-interested agents in inefficient outcomes, and querying a large language model (LLM) at every step inherits these incentives at repeated inference cost. Committing to inspectable programs, as in Code as Policy and program equilibrium, sustains cooperation via pre-play inspection without per-step model calls, yet symbolic code grows unwieldy, generalizes poorly to unseen states, and resists direct numerical optimization. We propose Weights as Policy, where agents commit to neural architectures and parameters, and introduce Weight-Space Response Oracles (WSRO) to synthesize and edit neural policies against disclosed opponent mixtures. To analyze many-to-one commitments, our Function Equilibrium framework pairs each submission's executed policy with an explicit reader: functionally identical encodings can still trigger strategic deviations unless inspection is representation-invariant. Restricting to feedforward ReLU networks enables exact white-box semantic verification via mixed-integer linear programming (MILP), collapsing Function Equilibrium to function space. 

---
# General-to-Specific Knowledge Transfer: Modality-Aware On-Policy Distillation for Compact RGB-T Vision-Language Models 

**Authors**: Jiawen Xi, Tianyi Zhao, Xue Yang, Maoxun Yuan, Xingxing Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.26839)  

**Abstract**: RGB and thermal infrared (TIR) images provide complementary visual evidence for vision-language understanding, yet deploying large RGB-T models on resource-constrained platforms remains challenging. On-policy distillation (OPD) offers a promising way to transfer their capabilities to compact students, but it faces two challenges: a teacher may perform worse with paired RGB-T inputs than with a single modality, while conventional OPD aligns only joint predictions and does not explicitly preserve modality-specific contributions or cross-modal interactions. To address these challenges, we propose Modality-Aware On-Policy Distillation (MA-OPD), evaluating the same student-generated response under different conditions. Specifically, Modality-Specific Distillation (MSD) estimates modality reliability to selectively transfer reliable modality-specific knowledge, while Cross-modal Interaction Distillation (CID) isolates and aligns cross-modal interactions beyond independent modality contributions. Together, they provide structured supervision for transferring complementary RGB-T knowledge without introducing additional inference-time parameters. Experiments on five RGB-T benchmarks spanning visual grounding and question answering demonstrate that MA-OPD enables compact students to better exploit complementary RGB-T information by preserving reliable modality-specific knowledge while learning cross-modal interactions, achieving superior performance over existing on-policy distillation methods on multiple visual grounding benchmarks. 

---
# Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models 

**Authors**: Tal Oved, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.26721)  

**Abstract**: Code repair can edit suspicious lines or rewrite the whole function. We introduce Remask to Repair (RtR), a test-gated cascade over repair operators: it edits the most suspicious lines first and rewrites only when no edit passes the visible tests. An exact decomposition shows when this beats rewriting: when accepted edits are more often right than the rewrite on the same bugs. The policy is native to masked diffusion language models (DLMs), where locating, editing and writing code are one masked-prediction operation. We locate suspicious lines by the DLM's own masked reconstruction and fill them with a length-free filler learned from bugs in its own correct programs, a self-improvement step that needs no human repairs. On HumanEvalFix (hidden tests), RtR repairs 69.7% of bugs at 9.9 sequential forwards with a LLaDA code model (mean of three filler seeds), against 58.5% at 22.2 for test-gated rewriting, and is the best DLM repair method on average over four benchmarks and three backbones. RtR runs on top of any model that can edit and rewrite: with Qwen2.5-Coder-7B fill-in-the-middle edits and up to five Qwen2.5-Coder-7B-Instruct rewrites, it repairs 93.9% of HumanEvalFix in 5.7 seconds per bug, against 93.3% in 14.9 seconds for rewriting alone. 

---
# AuraWorld: An Agent Harness for Self-Evolving Code to World 

**Authors**: Yaqi Zhao, Zeyue Tian, Lin Wang, Mingzhe Zheng, Mengtian Li, Weijia Chen, Ziyu Wan, Qifeng Chen, Hongyu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26709)  

**Abstract**: In code-driven world models, coding agents author a world as an executable program whose coarse proxy videos guide a video diffusion model toward realistic observations. As the creator of this world, the agent should be responsible for observing it, revising it, and making it increasingly realistic and faithful to its intended design. We introduce AuraWorld, an agent harness for self-evolving code world models in which agents leverage their coding and review capabilities to continually improve the video diffusion model that renders code-defined worlds. Specifically, placing the agent at the center of world creation, our harness optimizes a dedicated renderer for each world so that the renderer adapts to the agent's imagination. Starting from a single reference image, agents first build an executable world with validated task proxies, then train a lightweight world-specific adapter over iterative rounds. In each round, the current renderer generates proxy-video pairs, which agents review and repair to curate training data. By tackling increasingly challenging tasks guided by diagnosed weaknesses in each round, the renderer progressively realizes the world as the agent envisions it. Extensive evaluations show that AuraWorld consistently outperforms existing code-driven and interactive video world models in control fidelity, world consistency, and overall quality. 

---
# Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment 

**Authors**: Juseong Lee, Woongvi Park, Hwaran Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.26688)  

**Abstract**: Existing audio-text evaluation metrics tend to emphasize what sounds occur, while insufficiently assessing how they sound and how they relate over time. We introduce Audio-Compass, a 30B reference-free audio judge that produces overall and component-wise scores for sound events, sources, acoustic attributes, and temporal relations, along with structured rationales of matched, missing, and incorrect information. To train Audio-Compass, we construct Compass-105k with 105k fine-grained caption evaluations over 17.5k audio clips. Our perception-reasoning cascade consolidates descriptions from selected audio-language models into high-quality synthetic references, against which GPT-5-mini evaluates candidate captions to generate scores and explanations as training targets. Fine-tuned on this supervision, Audio-Compass evaluates audio-text alignment directly without references at inference time. We evaluate Audio-Compass across BRACE, RELATE, PAM, and our newly introduced Compass-Hallucination benchmark for component-wise error detection. Audio-Compass achieves the highest pairwise accuracies for acoustic attributes (81.25%), temporal relations (79.93%), and macro-average accuracy (87.27%) on Compass-Hallucination among the reference-free evaluation methods. Experiments with continuous scoring heads demonstrate that our supervision supports competitive component-wise evaluation without autoregressive decoding, providing a promising foundation for fine-grained reward modeling. By making previously overlooked semantic errors both identifiable and consequential, Audio-Compass enables more comprehensive and interpretable audio-text evaluation. 

---
# Context as Action: Composable Language Interventions for Time-Series World Models 

**Authors**: Gary Simethy, Daniel Ortiz-Arroyo, Petar Durdevic  

**Link**: [PDF](https://arxiv.org/pdf/2612.26681)  

**Abstract**: Multimodal time-series forecasters typically fuse text context into a series representation as an input feature. When text describes an intervention (such as a scheduled outage, price cap, or policy shock), we argue it should instead act on a latent world model, just as actions do in model-based control. We build a two-stage JEPA world model whose predictor receives text events with externally provided onset timestamps on a causal timeline, affecting predictions only from each event's onset onward. At matched parameters, data, and training budget, we compare this actuation interface against one-shot cross-attention and concatenation fusion on our synthetic causal benchmark (SynthCW) and RealCW, a new semi-synthetic benchmark injecting language interventions with exact ground-truth effects into real series. Our main finding is a composition law: the advantage is small for a single event, but grows with the number of composed interventions $K$. Theory and a timing knockout (closing 36-42% of the gap) trace this to onset timing: onset-blind summaries incur error growing linearly in $K$. Adding numeric onsets to one-shot fusion suffices for ranking additive effects on RealCW, whereas our causal interface retains the lead on dynamical effects (SynthCW) and timed ranking. Across a 4x capacity increase, tested fusion controls gain no average CRPS from text while actuation preserves its gain, and supports goal-conditioned intervention selection over discrete schedules as well as energy demand-response ranking. 

---
# SciProgramBench: Can Coding Agents Rebuild Scientific Software from Scratch? 

**Authors**: Yuyang Wu, Qiyao Xue, Zhaoyang Chu, Yueqi Song, Yue Huang, Xujian Wang, Weichen Liu, Guanxing Lu, Filipp Nikitin, Runtian Gao, Sihan Chen, Yuhsiang Wang, Shaoning Hsu, Jingping Nie, Xiangliang Zhang, Graham Neubig, Olexandr Isayev  

**Link**: [PDF](https://arxiv.org/pdf/2612.26678)  

**Abstract**: Scientific research rests on software, and coding agents are beginning to write it. Existing benchmarks test isolated functions, scripts, or patches, or they ask for whole programs and check only that the code builds, runs, and matches its interface. For scientific software this is not enough, because a program can run and still return plausible but wrong scientific values. We introduce SciProgramBench, in which an agent rebuilds one of 25 real scientific products from six domains, each a command-line tool, a Python library, or a desktop GUI application. Each run starts from an empty repository and the public documentation, with optional execute-only access to the original. The original release serves as an executable reference, so 32,708 hidden cases over 1,886 capabilities grade program behavior and scientific correctness separately without an LLM judge. Of these cases, 4,825 check science against independent truth. Across 15 models with access to the original, the strongest agent, Claude Opus 5.5, passes 62.8% of cases, and GPT-6 Astra passes 59.0%. As an indicative comparison under different settings, Astra passes 87.7% on the general-purpose programs of ProgramBench. Of the science cases that Opus answers, 16.7% are wrong, and no product is rebuilt in full. 

---
# Time Is a Rotation: JEPA with Unitary Spectral Dynamics for Multivariate Time Series 

**Authors**: Gary Simethy, Daniel Ortiz-Arroyo, Petar Durdevic  

**Link**: [PDF](https://arxiv.org/pdf/2612.26644)  

**Abstract**: Joint-embedding predictive architectures (JEPAs) learn representations by predicting one latent view from another, but existing time-series JEPAs use black-box predictors that cannot compose across horizons, are undefined between samples, and fail opaquely on stochastic data. We propose PhaseJEPA, a spectral JEPA that replaces the learned predictor with a closed-form unitary phase rotation $z \mapsto e^{i\omega\tau} z$ (optionally damped) on complex, frequency-indexed latents. Staying on the unit circle drives extrapolation: at 5x the training range, PhaseJEPA beats a matched damped diagonal state-space control by 2.6x and a dense linear generator by 6.1x. PhaseJEPA predicts at any continuous horizon, supports irregular sampling through a nonuniform discrete Fourier transform (NUDFT) set encoder, and recovers frequencies and lead-lag delays with no model order supplied. In the noiseless realizable setting, per-mode phase codes minimize prediction loss, and we observe an empirical rank law: effective rank (active latent dimensions) tracks the predictable components a window can resolve. Across nine training recipes on stochastic real data, regularizers shift effective rank ninetyfold without turning higher rank into downstream gains, graded against a randomly initialized encoder. Across 18 real and simulated systems, effective rank also serves as a method-specific diagnostic against linear baselines ($r = -0.68$): ambient data yield low-rank representations where linear baselines win, whereas on high-rank deterministic dynamics (Lorenz-96) PhaseJEPA achieves 2x lower error. 

---
# Explicit Intelligence: Scaling Real-Time and Closed-Loop Code-as-Policies for Robot Deployments 

**Authors**: Jianfei Guo, Yufeng Jin, Weiran Liao, Qian Wang, Anrui Wang, Xiaogang Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.26639)  

**Abstract**: Long-horizon manipulation faces a long tail of scenarios, objects, and exceptions. Learned policies keep capability in network weights and pay for each new scenario and task with demonstrations and retraining; LLM coding agents that reason at run time pay on every execution. We present explicit intelligence, which represents every robot task, from a single pick-and-place to a multi-hour workflow, as one nested statechart of interpretable programs: pre-compiled, parametric code-as-policies built from a shared atomic skill library. Coding agents iterate the statechart offline in a real2sim2real proving ground, a structured, physics-aligned digital twin of the scenario that matches the real robot down to its command-to-joint chain. We then deploy the statechart on the real robot as is. Explicit intelligence is efficient and real-time: one pre-compiled skill plans the whole motion in real time for any goal in the goal domain, with no LLM inference when planning and acting. It is closed-loop, and therefore robust and safe to deploy: an inner loop in every atomic skill tolerates state estimation error and refines the planned motion periodically; an outer-loop vision monitor reports deviations, and the statechart then enters recovery branches upon need, so the robot never acts outside its statechart. It is scalable: for a new failure or a new task, we only need to teach it once, with a few photos or a sentence as guidance and 2-20 iterations in the twin. Transferring a skill to a new scenario only requires changing a few parameters or lines of code. On a real mobile manipulator, one program picks and places continuously and fully autonomously at a shelf: 240 pick-and-places per hour, with a pause of under 1 s between them to look and plan. In a kitchen twin, a table-setting task of 19 subtasks executes as one statechart built from the same atomic skill library. 

---
# Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation 

**Authors**: Melika Nobakhtian, Erfan Ahmadi, Golboo Rashidi, Mohammad Taher Pilehvar, Yadollah Yaghoobzadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.26638)  

**Abstract**: Large language models (LLMs) now write poetry in many forms, but it is unclear how close their poems come to human-written poetry and which evaluations can tell. Classical Persian poetry makes this testable: every form follows a quantitative meter (aruz) that can be recognized automatically, whereas qualities such as freshness can only be judged by readers. We build a controlled evaluation of 2,560 poems from four LLMs across eight forms and five prompting strategies. We compare them with 1,024 classical poems on form, lexical diversity, corpus novelty, semantic similarity, and predictability, and collect ratings from human readers and an LLM judge. The gap to human poetry grows as measures move from surface-level rules to deeper qualities such as compositional surprise, and standard automated metrics may miss that gap. Generated poems introduce wording absent from the classical corpus almost as often as human poems do, yet they are far more predictable in every form, and readers rate freshness as their weakest quality. The LLM judge agrees with readers on freshness, cohesion, and naturalness, but not on overall quality, emotion, or music. We release the poems, ratings, and code at this https URL 

---
# Multimodal Learning Analytics in Open-Ended Learning Environments 

**Authors**: Gautam Biswas, Joyce H. Fonteles, Clayton Cohn, T.S. Ashwin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26618)  

**Abstract**: This chapter provides an overview of Multimodal Learning Analytics (MMLA) and introduces a Human-AI framework for implementing MMLA in K-12 open-ended learning environments. In these contexts, learning encompasses conversation, gestures, emotional expressions, and rich interactions that extend beyond clickstream data collected from computer-based learning environments. We outline a comprehensive data collection and analysis pipeline that ensures aligned data capture. This pipeline uses a Human-AI approach to define relevant educational constructs, guiding modality-specific modeling, fusion, and validation with AI algorithms. We illustrate this framework through ecologically valid classroom studies. Our MMLA pipeline, SyncFlow, enables scalable, time-aligned collection and online processing of heterogeneous data streams. A theory-driven late-fusion pipeline uses expert codebooks and Large Language Models (LLMs) to infer self-regulated learning and socially shared regulation of learning behaviors. This process enables scalable verification via an LLM-as-Judge approach. Using MMLA streams, we demonstrate theory- and evidence-driven adaptive support using the Copa conversational agent in a collaborative computational modeling environment. Additionally, we model dyadic emotion regulation to capture the socio-affective dynamics of collaboration. 

---
# Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware 

**Authors**: Prateek Kumar Rajput, Abdoul Aziz Bonkoungou, Alberick Euraste Djiré, Xunzhu Tang, Yewei Song, Iyiola Emmanuel Olatunji, El Hacen Diallo, Jacques Klein, Tegawendé F. Bissyandé  

**Link**: [PDF](https://arxiv.org/pdf/2612.26569)  

**Abstract**: Whether code LLMs solve programming problems through genuine understanding or by memorizing training examples remains an open question. Existing diagnostics approach this problem from two directions, input-side prompt perturbations and generation-side likelihood probes. We evaluate synonym fuzzing on the input side and CoDeC on the generation side across model families and scales. We find that the effectiveness of these probes is inconsistent. We then use invertible I/O transformations to keep the core task fixed while adding contract requirements on both the input and output sides. This lets us examine whether a drop in pass@1 under the added contract is a reliable signal of memorization. Runtime opcode analysis and inspection of failure modes show that performance can drop even when the core computation remains similar. Some failures arise from difficulties in meeting the added contract. Our findings show that a pass@1 drop can serve as a diagnostic starting point, but should not be treated as direct evidence of memorization. 

---
# Online Fair Division with Unreliable Predictions 

**Authors**: Tianqi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.26547)  

**Abstract**: We study deterministic online fair division among $n \ge 2$ agents with nonnegative additive valuations, where $m$ indivisible goods arrive in arbitrary order and are assigned irrevocably as their values are revealed. The algorithm receives predictions of each agent's total value or her value for each good, with two-sided multiplicative error at most $E$ for some unknown $E \ge 1$. For proportionality up to one good (PROP1) with predicted totals and fixed $n$, we simultaneously achieve optimal smoothness $\Theta(1/\ln\ln E)$ and robustness $\Theta(1/\ln m)$ at any fixed consistency level $0 < c < 1$, but exact consistency rules out both rates. With item-value predictions, we design a $1/3$-consistent algorithm for the maximin share (MMS) that achieves optimal smoothness $\Theta(1/E)$ for fixed $n$. For envy-freeness up to any good (EFX), the optimal smoothness is $\Theta(1/E^2)$. 

---
# Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability 

**Authors**: David van Kuijk, Albert Gatt, Pinar Yolum  

**Link**: [PDF](https://arxiv.org/pdf/2612.26537)  

**Abstract**: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even on conversations filtered for agreement among LLM judges, human respondents agree only unreliably on response types ($\alpha$ = 0.16-0.29). More importantly, LLM judges and humans apply non-directness differently, even when given the same definition: humans label 46.8% of responses as non-direct, whereas individual judges label only 5-8%. Most of this disagreement concerns conditional responses, which LLM judges almost always label as direct. Assistants also frequently answer directly when non-direct strategies are recommended. LLM annotations suggest that this mismatch is concentrated among under-specified queries, but human annotations do not support that conclusion. For such queries, non-direct responses are associated with higher reply quality, with no comparable advantage for well-specified requests. These findings highlight both the importance of choosing appropriate response strategies and the limitations of LLM judges for auditing those choices. 

---
# Forget the Flames: Machine Unlearning for Fire Detection 

**Authors**: Diana Magalhães, Eva Maia, João Vitorino, Isabel Praça  

**Link**: [PDF](https://arxiv.org/pdf/2612.26524)  

**Abstract**: The use of Artificial Intelligence (AI) in aerial fire detection systems has become increasingly important for early warning against wildfires. However, the datasets used to train these systems may contain outdated or low-quality samples that degrade model performance over time. Removing the influence of such data typically requires retraining the entire model, which can be computationally expensive. To address this problem, Machine Unlearning (MU) has emerged as an alternative, allowing models to forget specific training data while maintaining good performance. This work explores the application of Projected-Gradient Unlearning (PGU) to sample and class unlearning scenarios for fire detection, using the FLAME2 dataset and comparing with a CIFAR-10 baseline. Results show that after unlearning, PGU achieves promising results on the FLAME2 dataset across model utility, unlearning efficiency, and forgetting quality metrics. This demonstrates the potential of unlearning approaches applied to fire detection systems. 

---
# CoLa-WAM: Learning Compact Task-Aware Latents for Real-Time World Action Models 

**Authors**: Zhinan Yu, Yuhang Huang, Yijie Tang, Xuan Lv, Zhiyuan Yu, Junyan Xu, Zheng Qin, Jiazhao Zhang, Yongjun Wang, Renjiao Yi, Chenyang Zhu, Ruizhen Hu, Kai xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26488)  

**Abstract**: World action models (WAMs) improve robotic action generation by jointly modeling future observations and actions, enabling policies to anticipate the consequences of their actions and act more robustly. Pixel-space WAMs, however, incur high inference latency by synthesizing future frames, hindering real-time control. Recent latent-space WAMs avoid pixel-level synthesis by predicting in the feature space of pretrained visual foundation models, but their dense scene representations retain task-irrelevant information and remain costly to process because of their large token counts. To address these limitations, we present CoLa-WAM, which learns a compact latent space that preserves task-aware information for future prediction and action generation. CoLa-WAM extracts object-centric features with DINOv3 and geometric features with Depth Anything 3, then uses language- and state-conditioned attention to aggregate them into compact latents. Historical features are also fused into the current latents to capture temporal dependencies across observations. A Mixture-of-Transformers jointly predicts future latents and action chunks from these compact latents. Benefiting from compact latent prediction, CoLa-WAM generates an action chunk at about 60\,Hz on a single RTX 4090D GPU, achieving real-time closed-loop inference without post-training distillation or quantization. Furthermore, CoLa-WAM achieves state-of-the-art performances on both the LIBERO and LIBERO-Plus benchmarks and substantially outperforms strong baselines in real-world evaluations. 

---
# Legendre Flow Matching: Compact Generative Modeling of Irregular Time Series 

**Authors**: Michail Spitieris, Massimiliano Ruocco  

**Link**: [PDF](https://arxiv.org/pdf/2612.26460)  

**Abstract**: Diffusion- and flow-based generative models for time series operate on the raw sequence, requiring expensive sequence architectures and a fully observed, regular grid. We propose Legendre Flow Matching (LFM), which models the distribution of time-series windows in the coefficient space of a truncated Legendre expansion. The projection is a fixed least-squares map -- no autoencoder -- so the only trained component is a small MLP velocity field on the coefficients; the coordinates are interpretable, and the continuous-time basis lets partially observed contexts enter through the projection alone, with a light training augmentation making forecasts robust to 30-50% missing context. One recipe serves both forecasting and generation, scoped by the truncation error to relatively smooth series. Across a standard forecasting benchmark spanning the smooth regime to the scoping boundary, LFM delivers competitive-to-best probabilistic accuracy and generates samples whose downstream predictive value matches that of real data; under substantial missing context it overtakes the strongest baselines even where it trails them when fully observed. 

---
# Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models 

**Authors**: Demian Pavlyshenko, Bohdan Pavlyshenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.26432)  

**Abstract**: We use auxiliary tasks to reduce shortcut learning when small transformer language models are trained from scratch. We compare a GPT model with a masked diffusion model (LLaDA) on the first task of the bAbI dataset. A rule that copies the last location mentioned in the context is correct for close to 50\% of the test questions, and models that stop near this level mostly follow it. Without auxiliary tasks, GPT models with 0.36--2.14 million parameters stayed at 45--49\% accuracy. LLaDA models with 0.66 and 1.05 million parameters reached 99.7\%, whereas a smaller LLaDA model (0.45 million parameters) stayed at about 52\%. In our runs, LLaDA already solved the task without shortcut learning at a model size similar to or even smaller than those of the GPT models that still failed. The auxiliary tasks are an intermediate graph representation of the context that keeps only the latest location of each person, and the prediction of the answer from this graph. They raised GPT accuracy up to 100\%, and that of LLaDA with 0.45 million parameters from 51.6\% to 91.4\%. The results are obtained on one simple synthetic task and should be read as evidence for hypotheses, not as general laws. In our experiments, LLaDA already solved the task without shortcut learning at the same and even a smaller model size than that of the GPT models that still failed. 

---
# Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA 

**Authors**: Andrew Green, Carolyn Devereux, Raimund Kirner, Uwe Naumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.26419)  

**Abstract**: Reverse-mode automatic differentiation is central to optimisation, inverse problems and gradient-based inference. Handwritten adjoints offer control over execution time, memory use and parallel execution but require specialist effort to construct, verify and maintain. We present agent-written tapeless adjoints for automating source-level adjoint construction and maintenance. A header-only C++20/CUDA library shares expression text between forward and reverse assignments. Nine construction rules govern reversal, control flow, intermediate storage and execution semantics. Separate writer and reviewer agents construct and inspect adjoints, with an independent verification harness assessing correctness.
Across 264 study runs covering GradBench problems, five classical numerical kernels and twelve functions from MAGRATHEA, an open-source planetary-interior modelling code, every target ultimately received a verified adjoint. No full-procedure run produced a false success, and hidden tests identified no incorrect verified adjoints. The adjoints generally outperformed CoDiPack on shallow workloads; the complete MAGRATHEA objective and gradient cost 1.54--1.78 primal solves. Deep compositions incurred recomputation costs but avoided large operation tapes. The reviewer detected a defect missed by numerical tests, and dependency tracking identified all 63 value-changing maintenance mutations. Silent gradient errors in tested Enzyme configurations reinforce the importance of independent verification. The approach enables inspectable, maintainable scientific adjoints, with performance, verification and token-cost trade-offs. 

---
# XR-Harness: Unified Embodiment Primitives for Physical Foundation Models 

**Authors**: Heiro Lin, Vincent Chen, Haolin Zhuang, Alan Song, Niko Huang, Ebbo Xue, Tim Ma, Leon Pan, Adam Lee, Banghong Liang, Cris Wu, Ruiyang Xu, Harrison Huang, Lumen Zhang, Lily Li, Howard Chen, Sloan Han, Kevin Cheung, Aden Zhou, Alex Li, Regis Cheng, Ryan Yu, Pushi Zhang, Wynton Wang, Enzo Yu, Porter Pan, Ingrid Yu, Howard Lu, Lian Ruan, Cloud Yan, Lane Jin, Shalfun Li, Roy Gan, Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26417)  

**Abstract**: General-purpose physical intelligence requires more than learning direct mappings from observations and states to actions. It requires organizing sustained, goal-directed interaction across multiple representations of a continuously evolving physical world, where models reason, act, verify outcomes, and revise plans while linking decisions, physical consequences, and corrections. By relating actions to observed effects over time, models can learn the underlying structure, dynamics, and causal relationships of the physical world, enabling increasingly complex and compositional problem solving. We present XR-Harness, a unified framework for physical-world interaction and agentic experience generation that unlocks existing foundation models today while laying a learning-ready foundation for next-generation physical foundation models. Its Robot Agent Protocol (RAP) makes embodiment a runtime-discoverable context rather than a hardcoded assumption, exposing unified embodiment primitives and physical contracts shared by deliberative VLMs and compatible visuomotor policies. Above RAP, an asynchronous execution runtime coordinates multi-rate reasoning, continuous control, grounded verification, and reversible human intervention, capturing live interactions as structured, provenance-tracked experience. On RoboDojo, XR-Harness achieves four-dimension average scores of 75.5 with GPT-6-Astra (69.3% success) and 45.9 with DeepSeek-V4.1-Flash-1214 (37.7% success). Across heterogeneous simulators and real multi-arm hardware, the same upper-stack harness and RAP-compatible tools operate without code changes while substantially reducing discovery cost, token cost, and routine launch latency. 

---
# Graph-Based Representation and Similarity Matching of C Programs with ACSL Specifications 

**Authors**: Arshad Beg  

**Link**: [PDF](https://arxiv.org/pdf/2612.26414)  

**Abstract**: Reusing verification artifacts requires identifying structural and semantic similarities across programs and their specifications. In this paper, we focus on graph construction as a foundational step toward this goal. We present a pipeline that converts imperative programs and their annotations into typed, attributed graphs. Our experiments cover dataset including C with ACSL annotations. The pipeline integrates abstract syntax tree parsing with semantic embeddings derived from SentenceTransformer model. This enables the generation of graph representations that capture both structural relationships and semantic context. Our results show that consistent graph representations can be constructed across different languages and annotation styles. This work provides a practical basis for future steps in semantic enrichment and approximate graph matching for scalable verification artifact reuse. 

---
# Information at the Boundary of Stochastic \texorpdfstring{$α$}{alpha}-Cascades 

**Authors**: Jaeyoung Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.26413)  

**Abstract**: In a stochastic cascade, a node may remain inactive even when enough parents are active, making its activation threshold hard to infer. We study recovery of the full vector of integer thresholds from targeted interventions or shared passive observations. With known parents, we identify the counts that distinguish threshold candidates, characterize exact passive MAP accuracy, and derive graph-wide budget bounds. We develop BoundaryQuery (BQ) to allocate interventions across uncertain targets and characterize when reallocating the final trial improves joint recovery. With unknown parents, interventions on a known input pool can recover a target's threshold, while full-state passive observations can leave it unidentified. On graphs with 16 independent star targets, at a budget of 192 trials or episodes, adaptive BQ achieved $89.01\%$ graph-wide recovery, compared with $53.00\%$ for equal-allocation BQ and $82.22\%$ for passive MAP. Matched-prefix experiments supported the predicted final-trial gain. 

---
# Quantum HiPPO State-Space Memory via Schrödingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Picture Fast-Forwarding, and Honest Resource Limits 

**Authors**: Amin Ebrahimi  

**Link**: [PDF](https://arxiv.org/pdf/2612.26402)  

**Abstract**: Structured State Space Models (SSMs) built on High-order Polynomial Projection Operators (HiPPO) compress long sequential histories via linear ordinary differential equations (ODEs), yet existing quantum SSM proposals wrap variational circuits around classical layers without dynamics-level complexity guarantees. We formulate the HiPPO memory ODE directly as a quantum linear-dynamics problem combining Schrödingerization, Linear Combination of Hamiltonian Simulation (LCHS), and Quantum Singular Value Transformation (QSVT). We prove that the scaled Legendre generator satisfies $A = V\Theta V - \hat{N} = \frac{1}{2}(I + K + vv^\top)$, guaranteeing strict dissipativity ($A + A^\top \succeq I$) while revealing strong non-normality: $\rho(A) = N$ whereas $\|A\|_2 = \Theta(N^2)$. Using a Cuccaro ripple-carry adder and linear combination of unitaries (LCU), we construct and verify at the gate level an explicit block-encoding $U_A$ on $2n + O(1)$ qubits with normalization $\alpha_A = 2N^2 - 1$ ($\alpha_A/\|A\|_2 \to \pi$), and prove a log-time reduction requiring evolution time $\ln L$. For the Fourier variant (HiPPO-FouT), we resolve a $0.30$-error closure pitfall via Dirichlet endpoint averaging ($A_F = 2qq^\top + D$), prove linear norm $\|A_F\|_2 \approx 3.43\,N$, and fast-forward $e^{-D\tau}$ in $O(n)$ gates. Finally, we establish an end-to-end resource ledger incorporating Holevo readout bounds, energy-capture post-selection ceilings $p^\star$, classical $\ell_2$-sampling dequantization, memory capacity vs.\ variational QRNNs, and genomic fingerprint benchmarks. 

---
# Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard 

**Authors**: Deepak Panigrahy, Sirisha Kota, Alex Flesher, Aakash Tyagi, David Kebo Houngninou, Rabi Mahapatra  

**Link**: [PDF](https://arxiv.org/pdf/2612.26400)  

**Abstract**: The energy efficiency of an AI system should be judged by how efficiently it accomplishes useful tasks, not only by how efficiently it generates tokens. The distinction matters most for agents, where extra model calls, retries and wrong answers raise energy without a proportional gain in successful outcomes. Measuring it requires choosing which hardware to count, and the NVIDIA GB10 exposes fifteen energy and power readings. We developed the Agentic LLM Energy Measurement System (A-LEMS), which records all fifteen over every attempt at an AI goal, and used it to build GB10Bench: 1,655 goals on one GB10 system, including a main campaign of 1,361 goals spanning 57 tasks and 6 models, run as single calls and as agents on two serving engines. Agents used 3.6 to 5.1 times as much chip energy per successful goal as single calls, at nearly the same energy per output token. For one goal, reported energy ranged from 3,063 J for the GPU, as measured by NVIDIA's DCGM, to 9,757 J at the board input. The GPU counter, DCGM, the package counter and the board ranked all eight configurations in the same order, yet the lead of the best agent over the runner-up grew from 1.7% on the GPU counter to 5.3% at the board. Comparing readings that cover the same hardware cross-checked every attempt and exposed faulty records that a duration cutoff would have accepted. These findings motivate an outcome-centric, measurement-aware approach to benchmarking AI energy. A-LEMS, the GB10Bench dataset and a reproducible leaderboard let others trace each score to its attempts and repeat the study on their own GB10 systems. 

---
# BrepRevise: Agentic Mesh-to-B-rep Reconstruction via 3D Feedback-Guided Surface Instance Refinement 

**Authors**: Zhiwei Dong, Hengji Li, Liangyu Chen, Qirui Wang, Yuanqi Li, Xiang Li, Jie Guo, Wenping Wang, Yanwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.26389)  

**Abstract**: Reconstructing geometrically accurate and topologically consistent boundary representations (B-reps) from meshes remains a key challenge in CAD reverse engineering. Local geometric cues alone are often insufficient to reliably distinguish smoothly connected surface instances, leading to erroneous merging or over-segmentation. Moreover, prior segment-and-fit pipelines lack a feedback-based error correction mechanism, allowing early partitioning errors to propagate through the reconstruction pipeline and compromise reconstruction quality. To address these challenges, we propose BrepRevise, an agentic mesh-to-B-rep reconstruction framework that directly refines surface instance assignments on native meshes. A multimodal agent integrates geometric information with multiview visual observations to autonomously generate point prompts and invoke a segmentation tool for iterative refinement. To assess the global impact of local refinements, we introduce a novel 3D execution feedback mechanism that compares the complete current and candidate 3D partitions, guiding the agent's partition update and termination decisions. Furthermore, we construct a dataset of multi-round tool-interaction trajectories for supervised fine-tuning (SFT) and subsequently optimize the agent's point-prompting policy via group relative policy optimization (GRPO) with 3D execution rewards. Extensive experiments demonstrate that BrepRevise outperforms state-of-the-art methods in both surface instance segmentation accuracy and B-rep reconstruction quality. 

---
# Measure, Don't Memorize: Scale-Equivariant Metric Grounding for 3D Large Language Models 

**Authors**: Zimo Xu, Xiuxi Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.26381)  

**Abstract**: 3D large language models (3D-LLMs) answer metric questions such as "how long is the couch?" from point clouds. We test whether they measure or recall: rescaling a scene by $\alpha$ multiplies every correct size by $\alpha$, yet the answers of five open 3D-LLMs barely move, with mean scale slopes between -0.12 and 0.35 where a model that measures has slope 1. Part of the cause lies in the training data: masks lifted from 2D segmentations usually cover only part of the object (only 29% of ScanNet masks are correct), so measuring the whole object is scored as an error. We repair the masks with an LLM agent, Caliper, which finds the right mask for 90% / 91% of ScanNet / ScanNet++ instances, and tighten their boundaries with SAM 2. We release the result as Caliper-3D Dataset. Correct labels stop penalizing measurement, but a model measures only if it can see metric geometry and has learned it. The Mask Readout module exposes the geometry of the model's own predicted mask in a scale-equivariant form, and training on scenes rescaled together with their answers makes reading it necessary. The resulting model, ARMA, follows the scene (slopes 0.80 / 0.77), is the most accurate at every scale on ScanNet, and leads Ground3D-LMM by more than 15 pp on rescaled ScanNet++ scenes, by 5.6 pp on the repaired ScanNet ground truth, and on the independently annotated VSI-Bench and ReVSI. Metric answers become measurements once the labels are correct, the geometry is readable, and recall stops paying off. 

---
# Beyond Blind Operators: Large Language Models as Semantic Guides in Evolutionary-Based Symbolic Regression 

**Authors**: Jiří Kubalík, Erik Derner, Naďa Fučelová, Robert Babuška  

**Link**: [PDF](https://arxiv.org/pdf/2612.26359)  

**Abstract**: Genetic programming (GP) and other evolutionary methods remain widely used for symbolic regression, but their operators and strategies typically remain unchanged throughout a run, and variation perturbs and recombines expressions at random. Large language models (LLMs) offer a way to make this search informed and dynamic. We investigate how much a low-cost, lightweight LLM can contribute when GP performs the search, which operations benefit most from its assistance, and at what token cost. To this end, we introduce SEER (Semantic Evolutionary Equation Regression), which delegates parent selection, variation, or survival to GPT-4.1 mini every fourth generation. We evaluate SEER on a synthetic parallel-resistor law and noisy laboratory data from a fermenter and a disc rotating under dry friction. In matched GP-run snapshots, LLM crossover/mutation gives the most consistent improvement to the validation front. In complete runs, it also enters the success region more often and earlier than GP on the friction problem, as does analysis-based generation on the resistor problem. No LLM configuration does so on the fermenter problem. Among runs that enter the region, a lower best test RMSE than GP appears only once, for analysis-based generation on the friction problem. The mechanisms also differ in cost: analysis-based generation has the lowest median input-token use per run, while LLM survival has the lowest recorded API charge. 

---
# Structural Limits of Parallel Search in Continuous Chain-of-Thought 

**Authors**: Dinh Minh Hai, Pham Tien Kha  

**Link**: [PDF](https://arxiv.org/pdf/2612.26327)  

**Abstract**: We introduce a unified theory of single-vector continuous-thought recurrence in Transformers to resolve an apparent contradiction in the 2025--2026 latent-reasoning literature. Constructive analyses prove that continuous thoughts can execute parallel breadth-first search by superposition and learn it under gradient flow, whereas empirical audits report single-threaded collapse, mixture washout, or width-limited search restricted to models trained from scratch. We show that these findings occupy distinct boundary regimes of one structural mechanism governed by two walls: a geometric capacity ceiling of order $d/\ln n$ with absorbing false positives, and three coupled laws of the column-centered bilinear attention operator $\Mt = \Pi U^{\top} K^{\top} Q U$. Law~I proves an exact shift-invariant coverage--interference conservation law unifying head-dimension and representation-anisotropy bottlenecks, showing that $H$ heads ($Hh = d$) cannot remove interference whenever $|\Voc| > d + H$. Law~II proves $\keff/k \convp e^{-c^2}$ directly on uniform spherical codes without Gaussian surrogates and closes the Softmax filtering window under bounded kurtosis, while Law~III proves that once $|\Voc| > h + 1$, answer-level supervision drives $\beta(t) \to \infty$ and $\keff(t) \to 1$ even below the static window, full-frontier supervision stalls at a finite Pareto equilibrium, and bypassing condensation via depth requires $L = \Omega(k)$ serial peeling layers. Existing measurements on shortcut-free graphs, permuted-label ProsQA, and pretrained Pythia and Qwen2.5 models ($\reff \in [15, 24]$) align with all three laws, closing single-vector parallel search at $|\Voc| > d$, establishing causal evaluation criteria, and isolating single-path compression and multi-vector memory as the regimes that remain open. 

---
# Rethinking Synthetic Data Hardness: Generative Models Favour Hard Samples 

**Authors**: Pawel Pukowski, Raffaele Marchesi, Venet Osmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.26309)  

**Abstract**: Prioritizing hard training samples improves classifier generalization on real data, which has motivated development of recent hardness-aware generative methods. These approaches operate under the premise that standard generative models predominantly synthesize easy samples. In this work, we test this assumption by tracking the hardness spectrum of synthetic data across the training trajectory of class-conditional diffusion models (EDM) and generative adversarial networks (StyleGAN2-ADA) on CIFAR-100 and Tiny ImageNet. Contrary to prevailing assumptions, we find that synthetic data remains consistently skewed toward higher hardness relative to real data throughout training. As generators converge and image fidelity (FID and IS) improves, the synthetic hardness distribution shifts toward easier samples, yet retains a residual bias toward higher difficulty even at convergence. Crucially, training classifiers on hardness-stratified synthetic subsets reveals that downstream utility decreases monotonically with sample hardness: classifiers trained on the easiest synthetic samples achieve nearly double the test accuracy of those trained on the hardest samples. This reversal occurs likely because classifier-based hardness metrics conflate informative boundary examples with unrealistic generative artifacts, demonstrating that sample hardness cannot serve as a direct proxy for synthetic data utility without accounting for sample plausibility. 

---
# NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome 

**Authors**: Giacomo Savazzi, Agnese Chiatti, Alberto Archetti, Eugenio Lomurno, Matteo Matteucci  

**Link**: [PDF](https://arxiv.org/pdf/2612.26301)  

**Abstract**: Scene Graph Generation (SGG) has become an important task in computer vision, with applications spanning visual understanding, image generation, and robotic action planning. Yet training data remains scarce: dense, accurate scene-graph annotation is costly to produce. The de facto large-scale benchmark for SGG, Visual Genome (VG) and its VG150 split, has well-documented quality issues, including noisy, inconsistent, and incomplete annotations, as well as predicate imbalance and strong long-tail effects. Most recent efforts focus on reducing predicate imbalance. In this paper, we address the often overlooked problem of semantic and lexical ambiguity: many predicates describe the same visual relation but differ in annotator wording, forcing models to distinguish effectively identical classes. We systematically analyze VG's predicate vocabulary and propose NLC$^2$, a refinement pipeline combining Normalization, Lemmatization, semantic Clustering with language-model verification, and Canonicalization. We conduct an ablation study of nine pipeline configurations on each of VG 1.2 and 1.4 (18 dataset variants) and publicly release the selected refined dataset. Our dataset reduces unique predicate forms by approximately 64.7% and malformed predicate forms by approximately 70.9%, while retaining roughly 5.5% more relationships than the original VG150 splits. Downstream evaluations highlight the benefits and limitations of predicate refinement. 

---
# FHRFounder: A Fetal Heart Rate Foundation Model across Sensing Modalities 

**Authors**: Jinshuai Gu, Luyao Chen, Zenghui Lin, Jingying Ma, Jingyu Wang, Linyan Zhang, Rui Bai, Zelin Tu, Youyou Jiang, Donglin Xie, Wenli Zeng, Jieyun Bai, Henggui Zhang, Yuxi Zhou, Guoli Liu, Shengyong Chen, Shenda Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.26290)  

**Abstract**: Fetal heart rate (FHR) monitoring is widely used to assess fetal well-being, yet its predictive value across maternal and fetal outcomes remains incompletely characterized. Here, we assembled a clinical cohort linking 61,140 routine FHR recordings from 11,385 participants to diverse clinical phenotypes and developed FHRFounder, a foundation model pretrained on approximately 270,000 standardized FHR sequences from different sensing modalities. Using a shared encoder, we systematically investigated the predictive value of FHR across 20 classification tasks. Predictive performance varied substantially across outcomes, with AUROCs exceeding 0.70 for multiple births, preterm birth, caesarean delivery, and low birthweight. FHR-derived information complemented routinely available clinical covariates for selected outcomes, increasing the AUROC from 0.632 to 0.724 for low birthweight and from 0.680 to 0.734 for caesarean delivery. The magnitude of these gains varied across outcomes and training set sizes. In contrast, discrimination remained generally weak across eight initially low-performing tasks despite larger training sets and alternative FHR representations and model architectures, suggesting limitations in the task-relevant information recoverable from FHR under the evaluated conditions. Beyond conventional monitoring, the same frozen encoder supported fetal arrhythmia and abnormal pregnancy outcome identification using FHR sequences derived from fetal electrocardiography and phonocardiography, achieving AUROCs of 0.644 and 0.682, respectively. Together, these findings characterize the task-dependent predictive value and current limitations of routine FHR recordings, while providing preliminary evidence for the reuse of learned FHR representations across sensing modalities. 

---
# SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning 

**Authors**: Junkang Liu, Fanhua Shang, Jin Liu, Hongying Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26269)  

**Abstract**: Continual learning (CL) aims to adapt models to evolving tasks while preserving previously acquired knowledge. With the emergence of parameter-efficient fine-tuning (PEFT), Low-Rank Adaptation (LoRA) has become a promising approach for continual adaptation of large pretrained models. However, existing LoRA-based CL methods predominantly follow an isolation paradigm, where task updates are separated to reduce interference. In this work, we show that such an isolation strategy overlooks the functional roles of LoRA update directions: shared subspaces can encode transferable knowledge beneficial for future tasks, while isolated directions may provide insufficient adaptation capacity. Therefore, the stability--plasticity dilemma in LoRA-based CL is not merely an optimization issue, but fundamentally a subspace allocation problem. Motivated by this observation, we revisit LoRA from the perspective of feature-subspace projection and propose Stable-Plastic LoRA (\texttt{SP-LoRA}), a principled subspace decomposition framework that separates LoRA adaptation into two complementary components: a stable subspace for accumulating transferable knowledge and a residual plastic subspace for discovering task-specific variations. By explicitly controlling the functional roles of LoRA projection spaces and optimizing their corresponding updates through subspace-aware gradient learning, \texttt{SP-LoRA} achieves simultaneous knowledge preservation and efficient adaptation. Furthermore, we introduce a feature-aware merging strategy that consolidates learned updates while mitigating representation drift. Extensive experiments on diverse continual learning benchmarks demonstrate that \texttt{SP-LoRA} outperforms existing PEFT-based CL approaches, validating the effectiveness of functional subspace decomposition for balancing stability and plasticity. 

---
# Variational Wrapper for Predictive Resampling 

**Authors**: Deukhwan Cho, Yejoon Yoon, Mohammad Emtiyaz Khan, Juho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.26240)  

**Abstract**: Predictive resampling can enable principled uncertainty quantification for neural networks by repeatedly imputing future data, without explicitly specifying a prior and likelihood. The martingale property is central to this approach, as it ensures that the resampled predictions converge to a stable belief state and remain centered at the current prediction on average. However, there remains a substantial gap between theory and practice. One issue with recent applications is that resampling can violate this property, causing the predictions to drift under the model's own generated data. Here, we propose a simple fix to this via the variational wrapper. The wrapper leaves the original model and resampling intact and only uses the resampled future to construct an auxiliary sequence of variational distributions that quantifies uncertainty about the forecaster's predictive parameter at a given query, such as a predictive mean or class probabilities. We show that, under an exponential-family assumption, its natural parameters not only form a martingale centered at the current prediction but also admit a simple closed-form online update. Convergence in total variation is also possible under additional conditions. Across several regression and classification tasks, we demonstrate that the wrapper preserves the predictive quality of the pretrained forecaster while providing better uncertainty quantification. 

---
# Predicting a National Survey Without Its Data 

**Authors**: Jose Luis Florez, Veronica Lezana  

**Link**: [PDF](https://arxiv.org/pdf/2612.26238)  

**Abstract**: We evaluate the predictive fidelity of DeepMimic, a synthetic-sociology platform that builds populations of large-language-model respondents conditioned on generated life histories, against the July 2026 Consumer Confidence survey of the Spanish Centro de Investigaciones Sociológicas (CIS, study 3575). The synthetic sample (20,000 respondents) was produced without any information from that survey, and the survey is used exactly as published, with its official weights and no adjustment by the authors. The comparison covers 22 variables and 124 response categories: household economic situation and expectations, and the full sociodemographic profile. Questions on the national economy, the labour market and prices are excluded, because such assessments are known to be conditioned by partisanship and the CIS sample does not reproduce the political composition of the electorate: recalled 2023 vote over-represents the governing party by ten points. On the retained variables the prediction shares 98.1% of each response distribution with the survey (mean overlap index), 21 of the 22 variables reach very high similarity, the correlation between predicted and observed category shares is 0.999, the mean absolute error is 0.66 percentage points, 95% of all categories fall within two points, and the most frequent answer is the same in all 22 variables. These results show that DeepMimic's synthetic estimation procedure can be used to estimate the results of the CIS survey accurately, and support synthetic sociology as a powerful technique for social research. 

---
# Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data 

**Authors**: Luis Sobrecueva Menendez  

**Link**: [PDF](https://arxiv.org/pdf/2612.26234)  

**Abstract**: In weight-space programming (WSP), a large language model (LLM) writes the weights of a small neural network by hand, without gradient descent. On tabular data, recent work finds that such networks are competitive with fitted learners, but it evaluates them on public benchmarks that the LLM may have memorised, so it cannot tell domain knowledge from recognition of the dataset. We test WSP on 9 binary classification tasks built from data recorded after the model's training cutoff (July-November 2026), each in a named version and in a blind version with scrambled, anonymous columns, plus a negative control. With 32 training rows, Claude Opus 5.5 writes networks whose ROC AUC is 0.046 higher with names than without, on 8/9 tasks (Wilcoxon p = 0.008; 0.086 after Holm correction over all 14 comparisons we report). Two other ways of using the same LLM show the same gain from names, and the negative control stays at chance: the knowledge carried by the description helps even when memorisation is impossible. The written networks are level with TabPFN v2. The same LLM predicting the test rows directly does better, on 9/9 tasks (+0.043 AUC). Two simpler designs that also keep the LLM out of inference are level with WSP: LLM-written rules weighed by a logistic regression (FeatLLM-style, -0.004) and a logistic regression trained on 200 rows labelled by the LLM (+0.006), both at or below WSP's cost. On this evidence, hand-written weights are a sound but not a superior way to compile an LLM's knowledge into a small offline model. Code, data, every written network and all agent transcripts are released. 

---
# Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity 

**Authors**: Zhi Zheng, Wei Liu, Wee Sun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.26220)  

**Abstract**: Latent reasoning methods replace explicit chain-of-thought with continuous hidden states, motivated by the view that continuous latent tokens are a richer medium for reasoning than discrete tokens. We test whether current methods take advantage of this continuity, i.e., whether their accuracy depends on input-dependent variation of the communicated latent states. Using vector quantization (VQ) as an intervention on CODI, Coconut, and their SIM-CoT-supervised variants, we force each latent state through a small position-specific codebook under otherwise matched training. Our main finding is that latent reasoning keeps its accuracy even when this interface collapses: the codebooks rapidly collapse to a single active vector per position, so every input receives the same latent tokens, yet the quantized models retain most of the accuracy of their continuous counterparts (41.56 vs. 41.94 average accuracy for CODI on Llama-3.2-1B, and within 0.7 points on three other backbones). Collapse survives standard anti-collapse remedies, and larger codebooks bring no monotonic benefit. Controls indicate that latent rollout matters during training rather than as an input-dependent channel at inference. The finding yields a faster inference method, Q-Latent: for checkpoints with verified collapse, the learned states are injected as a deterministic prefix instead of being rolled out recurrently, reproducing rollout accuracy exactly while reducing end-to-end time to $0.67\times$ on Llama-3.2-1B. Our claims are limited to the tested objectives, six latent slots, and backbones of up to 3B parameters. 

---
# Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More 

**Authors**: Felix Brei, Lars-Peter Meyer, Johannes Frey  

**Link**: [PDF](https://arxiv.org/pdf/2612.26198)  

**Abstract**: RDF Knowledge Graphs get more and more important, but querying them with SPARQL can get quite difficult. Thus the second Text2Sparql challenge evaluates systems to translate natural language questions into valid SPARQL queries for a given RDF Knowledge Graph. We submitted and discuss here two LLM agents with some tools for this challenge: an updated ARUQULA and a clean rewrite based on LangGraph and tool calls. The goal of this paper is not to provide a deep architectural analysis, but an honest engineering post-mortem. 

---
# VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation 

**Authors**: Seohyun Lee, Dohwan Ko, Jihwan Park, Jinyoung Park, Sihyeon Kim, Joonmyung Choi, Jaewon Chu, Heera Kim, Noo-ri Kim, Minho Kim, Hyunwoo J. Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.26190)  

**Abstract**: Adapting Video Large Language Models (VideoLLMs) to new domains and tasks requires large-scale training data comprising relevant videos and reliable annotations, yet manually constructing such data is labor-intensive and prohibitively expensive. Recent agentic pipelines automate video annotation using LLM-based agents, but typically rely on pre-collected video pools and fixed annotation policies for quality control rather than feedback from the target VideoLLM. To address these limitations, we propose VideoFoundry, a self-evolving agentic data engine that jointly automates video collection and annotation to construct domain-relevant training data for a target benchmark with minimal human intervention. VideoFoundry comprises a video collector that retrieves videos from YouTube using benchmark descriptions and a video annotator that generates annotations for the collected videos. The collector iteratively refines search queries based on verifier feedback, while the annotator refines annotation policies based on verifier assessments of the target VideoLLM's performance. Experiments with two backbone VideoLLMs on six benchmarks covering diverse domains, including robotics, medical applications, and video anomaly detection, demonstrate that VideoFoundry substantially improves target VideoLLM performance over agentic pipelines that rely on fixed annotation policies or pre-collected videos. Moreover, VideoFoundry outperforms human annotation by 10.9% while being 10.3x cheaper and 6.9x faster. Our code is available at this https URL. 

---
# V-PVA: Task-Aligned Vascular Conditioning for Vessel-Specific Intracranial Aneurysm Segmentation 

**Authors**: Yunho Choe, Youngung Han, Suyeon Park, Kyeonghun Kim, Jinoh Jeong, Dohyun Kweon, Yului Jeong, Hyunsu Go, Ken Ying-Kai Liao, Pa Hong, Hyuk-Jae Lee, Nam-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.26183)  

**Abstract**: Intracranial aneurysms are focal dilations of cerebral arteries whose rupture can cause subarachnoid hemorrhage. Clinical evaluation considers aneurysm size, morphology, and arterial location when assessing rupture risk and treatment options. Intracranial aneurysm analysis therefore requires both lesion delineation and anatomical localization. Direct vessel-specific segmentation predicts lesion extent and anatomical identity in one dense output, although lesion search, candidate rejection, and location assignment draw on different vascular evidence. To make these decisions explicit, we propose V-PVA (Vessel-guided Proposal, Verification, and Assignment), which uses predicted vessel information for class-agnostic proposal, component-level verification, and anatomical assignment while preserving accepted proposal boundaries. On an internal TopAneu-26 split of 334 training, 41 validation, and 41 held-out CTA/MRA cases, V-PVA achieved held-out vessel-specific mask Dice of 0.1401 and class-presence F1 of 0.2994, substantially exceeding both scores of the five tested comparison systems. In a validation-only gate ablation, component verification increased Dice from 0.1900 to 0.2601 and F1 from 0.3580 to 0.4330. In a separate validation proposal comparison, adding a predicted binary vessel map increased all-case proposal-mask Dice from 0.6119 to 0.7032. Component-level analysis distinguished proposal misses, verification losses, and incorrect location assignments. These findings support matching the form of predicted vascular information to each decision when producing vessel-specific aneurysm masks. 

---
# DeepRisk: An end-to-end AI framework linking climate model output to asset-level infrastructure risk 

**Authors**: Moein Darman, Sena Mursel, Rohit Vuppala, Subhashis Hazarika, Hon Yung Wong, Sushreyo Misra, Ashesh Chattopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.26174)  

**Abstract**: Climate risk assessments for infrastructure chain a climate model, a downscaling method, and a damage model, where each component is validated on its own. Whether this guarantees a reliable risk estimate remains untested. Here, we introduce DeepRisk, an end-to-end framework that projects climate model outputs to about 25~km with a diffusion model and to about 3~km over the contiguous United States with a Transformer-based regression model, and to heat and pluvial-flood risk for the roads, bridges, and railways of Galveston County, Texas, where precipitation is converted to inundation depth by a physics-based hydrodynamic flood model. We apply it to the physics-based Community Earth System Model and to two artificial intelligence climate emulators, LUCIE-3D and ACE2, under control forcing and a uniform 4~K increase in sea surface temperature. Under control forcing, the downscaled temperature fields of all models agree with reanalysis and the heat-risk estimates agree with each other. Yet under ocean warming, with identical downscaling and risk models, the physics-based model warms the region, one emulator barely responds, and the other cools. The change in expected downtime differs in sign across models for both hazards, while a regional precipitation bias in one emulator grows into a sixfold difference in baseline flood risk. Differences that are small or invisible in each component are amplified along the chain. Component-level accuracy therefore does not determine the accuracy of a risk estimate, and climate risk pipelines must be evaluated end to end, on the asset-level quantity that informs the decision. 

---
# DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space 

**Authors**: Xiangjie Xiao, Ziwei Huang, Ni Zhang, Cong Zhang, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.26156)  

**Abstract**: The Job Shop Scheduling Problem (JSSP) is a classical combinatorial optimization task characterized by heavily coupled precedence and machine capacity constraints. While recent learning-based methods in scheduling follow either sequential construction or iterative improvement paradigms, they are typically implemented with decoder-only or encoder-decoder frameworks that interleave step-wise neural decisions with scheduling environment interactions, limiting efficient refinement of complete solutions. In this paper, we address this limitation by proposing DiffuSchEd for JSSP. We formalize its underlying encoder-only learning pipeline, which predicts complete solution representations in a latent solution space and maps them to feasible solution space through decoding. We instantiate this framework using the operation relations of a disjunctive graph and jointly design three interdependent components around this representation (solution encoding, decoding strategy, and training objective). For this instantiation, we adopt discrete diffusion with a denoiser parameterized by an edge-aware Transformer to progressively refine these representations over multiple inference steps. Across open benchmarks, DiffuSchEd consistently outperforms strong learning-based baselines and achieves state-of-the-art performance. 

---
# TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models 

**Authors**: Dongjin Lee, Che Hyun Lee, Sungroh Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.26137)  

**Abstract**: Diffusion language models (DLMs) offer a competitive non-autoregressive approach to text generation, but their iterative denoising process is computationally expensive, prompting recent studies to accelerate inference by reusing key-value states across denoising steps. While standard KV caching works well for static sequences, it fails for a growing class of variable-length DLMs that dynamically insert and delete tokens during generation. We observe that because any mid-sequence edit shifts the absolute positions of previously cached tokens, the resulting invalidation of their rotary phase significantly disrupts downstream predictions and severely degrades accuracy. To address this limitation, we propose TideCache, the first training-free KV caching architecture specifically designed for insertion-deletion editing in variable-length DLMs. TideCache eliminates the two primary sources of cache staleness introduced by length modifications by applying an exact position correction that re-rotates the phase of each cached token to its updated index, alongside a content correction mechanism to refresh representations drifting from bidirectional context edits. Evaluated on two distinct regimes of variable-length generation, TideCache cuts generation FLOPs by up to 8.5$\times$ while staying within 1.2 points of full recomputation on code infilling, and reduces edit-phase FLOPs by 3.5-4.2$\times$ at a cost of at most 1.1 points on iterative editing. 

---
# When Adversarial Evidence Is Partially Removed: Robust Targeted Transfer Attacks Under Visual Token Compression 

**Authors**: Yufeng Li, Peng Zeng, Dezhang Kong, Changting Lin, Yunzhao Wei, Chen Ye, Xuyang Teng, Meng Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.26129)  

**Abstract**: Visual-token compression improves the efficiency of large vision-language models (LVLMs), but also changes which adversarial evidence reaches the language model. Targeted attacks optimized over the full token set often encode target semantics through co-adapted local perturbation units. Compression suppresses part of this evidence and removes the cooperative effects between suppressed and retained units, thereby reducing attack robustness and transferability. To further investigate the security risks faced by LVLMs under visual-token compression, we formulate local perturbation units as players in a cooperative game and use Shapley interaction to quantify their contributions and dependencies within the perturbation coalition. Meanwhile, our analysis reveals that, even after controlling for full-token attack strength and the adversarial evidence retained after compression, stronger inter-unit interaction consistently corresponds to a larger compression-induced drop in attack effectiveness. We therefore propose a new compression-robust attack, Partial-Evidence Robustness through Interaction Suppression and Tail Optimization (PERSIST). PERSIST aligns pixel perturbation units with the surrogate token grid, reduces their endpoint marginal discrepancy, and optimizes a sampled tail-risk objective over partial-evidence configurations. The resulting attack encourages each perturbation unit to encode independently useful target evidence, without observing the victim compressor, retained tokens, or token budget. Our findings demonstrate that compression-robust adversarial evidence can transfer across unknown deployment configurations, revealing a practical security risk for efficiently deployed LVLMs. The code is available at this https URL 

---
# Closing the Loop: Training-Aware Active Preference Querying for Offline Preference-Based RL 

**Authors**: Lirong Zhou, Qin-Wen Luo, Yi-Chen Chen, Sheng-Jun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26113)  

**Abstract**: Offline preference-based reinforcement learning (PbRL) learns reward functions from offline datasets and limited preference annotations, avoiding manual reward design and additional environment interaction. Existing offline PbRL methods typically decouple preference querying from policy optimization, focusing on reward modeling and offline policy learning given a fixed preference dataset. However, the coverage of the preference set fundamentally constrains the attainable policy performance, while a static set may fail to match the evolving supervision needs of the learned policy. To address these two challenges, we introduce an active learning perspective that formulates offline PbRL as a closed-loop learning process and propose Training-Aware Active Preference Querying (APQ). APQ distributes a fixed query budget across multiple rounds, allowing preference querying to adapt to the changing needs of policy training. At each round, APQ selects preference comparisons by jointly considering Preference Coverage and Behavior-Support Mismatch. Preference Coverage promotes representative supervision in undercovered regions of the offline dataset, whereas Behavior-Support Mismatch provides informative comparisons for regions where actions favored by the current policy receive insufficient support from the behavior data. A controlled GridWorld study demonstrates the complementary effects of the two criteria. Experiments on D4RL and Meta-World show that APQ improves query efficiency and downstream policy performance over existing offline PbRL methods. 

---
# Screen Time Is Not World Time: Two Clocks for Understanding Temporally Desynchronized Video 

**Authors**: Annan Wang, Haoying Li, Xin Li, Kun Xu, Tianyi Wei, Kanchan Sarkar, Weisi Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.26095)  

**Abstract**: We expose a blind spot of open-source vision-language models in video understanding: mistaking screen time for world time. A video carries two clocks: screen time, the position of a frame on the playback bar, and world time, the actual order and pace in which the depicted events unfold. Editing techniques such as replays, slow motion and cold opens routinely pull them apart, yet open-source models answer as if the two clocks always agreed. We formalize this problem as temporally desynchronized video understanding with a screen-to-world clock map, centered on clock-sensitive questions that only the world clock answers correctly. Counting, ordering or timing events in edited video requires the world clock. Since current benchmarks do not isolate this ability, we build TwoclockBench, with 17,724 questions on 2,867 videos from five common domains. We find that nine recent open-source models score at most 57.9\% on clock-sensitive questions and mostly give the screen-time answer. The same questions on synchronized clips show that desynchronization causes the failure. To address this problem, we propose Dual-Time Representation (DTR), a chain-of-thought training method that makes the model reason about time at inference. Before answering, the model writes an event table that places every event occurrence on both clocks. We also build TwoclockMix, a training set that pairs each clip with its clock map to supervise this table. DTR improves the benchmark accuracy from 50.7-57.2\% to 90.9-92.7\% in three models. Across three general video QA benchmarks, answer-only training, which fine-tunes on the answer alone, loses 8.2-18.9 points, while DTR gains 0.3-6.6 points. DTR learns the world clock without eroding general video understanding ability and writes an event table that can be checked against the video. 

---
# Price of Anarchy in First-Price Agentic Markets under Distributional Ambiguity 

**Authors**: Andrey Pudovikov, Baoxiang Wang, Hongyuan Zha  

**Link**: [PDF](https://arxiv.org/pdf/2612.26081)  

**Abstract**: We derive the sharp price of anarchy for first-price auctions that assign requests to model providers. Each provider knows its own expected reward net of cost and maximizes worst-case expected profit over forecasts that include the true conditional distribution of rival values. Coverage $\kappa$ requires each forecast to assign every event at least a fraction $\kappa$ of its true probability conditional on the provider's own value. The sharp welfare share at exact equilibrium is zero at $\kappa=0$, grows as $\sqrt{2\kappa}$ near zero, and reaches the Bayesian benchmark $1-1/e$ at full coverage. Three providers suffice to approach the bound at every coverage level. We show that with finite value sets and continuous bids, approximate equilibria exist at every positive profit tolerance. At fixed positive coverage, the welfare bound has an additive penalty proportional to that tolerance. In two markets constructed from EmbedLLM evaluations and nine from xRouteBench, bidding incentives raise the welfare floor from task values alone by $0.1$ to $44.9$ percentage points. 

---
# A Network Calculus Framework for Worst-Case Adversarial Defense Guarantees in Lightweight Network Intrusion Detection Systems 

**Authors**: Md Mehedi Hasan, Rafiqul Islam, Quazi Mamun, Md Zahidul Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.26068)  

**Abstract**: Machine-learning-based network intrusion detection systems (NIDS) are usually judged by recall and precision. These flow-count metrics can stay almost unchanged while the volume of undetected malicious traffic varies greatly. This paper bounds that volume in the worst case using network calculus. We model the adversary as any traffic process with a bounded burst and rate, and the detector as a system with a guaranteed service rate. From this model we derive a closed-form bound on the undetected malicious backlog and a bound on the detection delay. We prove that the delay bound decreases strictly as the service rate grows. Motivated by this result, we propose an adaptive detection threshold that depends on payload size. Its service rate is never lower than that of a static threshold, even if the adversary manipulates payload size. We evaluate the policy on two datasets, four detector architectures, a Raspberry Pi 5 and six crafted evasion attacks. It never increased the median backlog. It reduced the backlog by 25.8-100% in the five scenarios where the static policy leaves a backlog, at a precision cost of at most 0.23 percentage points. The gain in the delay bound is small (0.89%) and not statistically significant. Under crafted evasion, the policy caught up to 67.4% of the flows that evaded the static policy. Finally, a hardware-grounded check finds one case where the stability condition fails, so no finite bound exists. 

---
# Chain-of-World: Video Editing Where the World Follows the Laws of Physics 

**Authors**: Zikang Wang, Zhao Wang, Zhengtao Wu, Zihao Pan, Zhengrong Yue, Xiangyu Zeng, Wei Li, Bo Zheng, Yali Wang, Mengting Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.26047)  

**Abstract**: Video editing is an important problem in computer vision. Although great progress has been achieved with diffusion models, existing methods often fail to keep edits consistent with physical laws. To tackle this problem, we propose a novel Chain-of-World (CoW) agentic framework. Specifically, CoW refers to a chain-of-thought about how the world changes according to the user input. It guides an editing model to understand physical movement for world-consistent video editing. Given a source video and a short user query, a vision-language teacher writes a CoW prompt describing the expected physical changes. These prompts supervise the Reasoner. H3 uses the source video and prompt to generate candidate edits. CoW-Data contains 6.2K video-editing training examples, each consisting of a source video, an editing prompt, and a verified target video. Second, we train a Reasoner to predict a CoW from the source video and user query, and an Editor to render the physical changes it describes. We further distill CoW supervision into a standalone Editor that edits directly from the source video and short query. Finally, we find that existing video editing benchmarks lack the evaluation of physical world changes. To fill this gap, we construct a new benchmark, CoW-Bench, which consists of 140 real videos covering seven classes of physical consequences. The full CoW system achieves 77.1% edit success on CoW-Bench, compared with 41.4% for its base model (MiniMax H3) and 47.9% for the best of 13 open-source video editing models. CoW also improves overall scores over MiniMax H3 on EditVerseBench, OpenVE-Bench, and FiVE. 

---
# EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation 

**Authors**: Abhineet Kumar Pandey, Ming-Ching Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26038)  

**Abstract**: Forensic vision-language models (VLMs) are judged by clean accuracy and fluent reports, yet neither reveals whether a model actually inspected the image or simply repeated the evidence it was handed. We introduce EviForensics, an auditable detector-plus-reasoner pipeline, together with a paired counterfactual protocol (845 base images, 7,367 variants) that fixes the image and label while altering scores, spatial evidence, or textual advice. The protocol shows that an evidence-conditioned reasoner does not check the image by default: contradicting only the printed score drops our Qwen2.5-VL reasoner from 89.3% to 12.7%, whereas graying out the image leaves it at 89.2%, and a single misleading sentence costs general-purpose VLMs 19-50 points. Out-of-fold conflict supervision reduces this reliance, raising accuracy under fully swapped evidence from 10.7% to 82.2% (20.5% to 75.6% on held-out CASIA v1); graying the image now costs 19.3 points instead of 0.1, while clean accuracy falls from 89.3% to 85.0%. To supply reliable evidence, we build a localizer that fuses a learned noise stream with frozen CLIP and Depth-Anything-V2 features at native resolution (31.7M trained parameters, 0.14 s per image). On identical images from 14 dataset-held-out sets it surpasses five released detectors in mean image AUC (0.861 vs. at most 0.750) and pixel F1 (0.512 vs. at most 0.484). A companion scene-text model that compares the words within an image leads on in-domain text (OSTF image AUC 0.966 vs. 0.709). Finally, calibrated supervision and detector-guarded routing lift the reasoner's held-out accuracy from 72.4% to match, not exceed, its detector's 81.0%, with the VLM deciding only the 12% of images in an uncertain score band. Code, trained models, and the benchmark will be released. 

---
# SEED: State-of-the-Art CPU Hardware Prefetcher Evolution through Agentic Design 

**Authors**: Buqing Xu, Mengming Li, Zhicheng Guo, Zhiyao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.26037)  

**Abstract**: Hardware prefetchers improve CPU performance by fetching data before it is needed, reducing memory stalls. Designing effective prefetchers requires careful choices in pattern learning, metadata management, and request generation. Traditional manual design relies on extensive expert effort, while existing agentic approaches provide limited guidance for prefetcher evolution or rely on impractical additions of prefetching engines.
We propose SEED, an agentic framework that evolves the existing state-of-the-art hardware prefetchers using interpretable execution evidence. SEED combines per-instruction execution metrics with memory access patterns and uses clustering to select representative instructions and traces. Guided by this evidence and design history, agents propose changes along four predefined directions: Pattern, Trigger, Metadata, and Feedback. SEED evaluates four candidates through simulation in each iteration and retains the best design if performance improves. We evaluate SEED on six systems built from five SOTA prefetchers: Triangel, Berti, BertiGO, Alecto, and Pythia. SEED evolves prefetchers using only SPEC CPU2006, and the resulting designs achieve 4.15%--16.75% geometric mean IPC speedups over their initial designs across SPEC CPU2006, SPEC CPU2017, and GAP, demonstrating generalization to unseen workloads. 

---
# Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Matching 

**Authors**: Xinyue Fang, Dong Huang, Aoqian Zhang, Shuzhi Sam Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.26035)  

**Abstract**: Frozen visual encoders can struggle when views differ in room, viewpoint, actor, or appearance, while the decision hinges on a small assembly-state change. Is the discriminative evidence absent from the frozen representation, or does the clip-global descriptor fail to exploit it? On IKEA-Bench D1, we compare clip-global descriptors, patch-derived frame-similarity statistics, a raw-patch composite, and PartMetric under a fixed frozen-image-encoder protocol with product-disjoint evaluation. The frame-centroid variant adds similarities between spatially averaged patch descriptors to the same global features, without explicit patch assignment. With DINOv2-L frozen, the clip-global classifier reaches 58.29% D1 accuracy. A separately fitted classifier given the same global features plus frame-centroid similarity statistics reaches 64.57%, compared with 66.86% for the raw-patch composite. Thus, adding frame-similarity statistics recovers the majority of the point-estimate improvement in this comparison. This is a descriptor-level finding, not an isolated effect of aggregation timing. PartMetric, the supervised configuration introduced here, learns token selection and a local metric from training-only localization and identity annotations. Its additional gain over the raw-patch composite is uncertain on IKEA-Bench D1 and supported on the matched Assembly101 adaptation. The global-to-centroid point-estimate ordering recurs with DINOv2-B and on two disjoint Assembly101 subsets, although the outcome-blind confirmation is statistically uncertain. CLIP and video-to-manual matching do not reproduce the pattern reliably. Overall, the results show that simple patch-derived frame statistics can capture much of the improvement associated with finer-grained descriptors in the studied DINOv2 settings, while also identifying clear limits to this effect. 

---
# Raster or Random? Let the Data Decide 

**Authors**: Lianghe Shi, GuangChen Li, Huijie Zhang, Yixuan Jia, Qing Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26031)  

**Abstract**: The choice between autoregressive (AR) and masked diffusion models is one of the most consequential design decisions in generative modeling, and at its core is a difference in generation order: AR models generate tokens in a fixed sequential order, masked diffusion models in random order. Yet this choice is still made by convention and trial and error, because what determines the best order remains unclear. In this work, we show that the answer lies in the dependency structure of the data. We introduce a unified framework that makes order the only variable: a shared causal-attention architecture takes the token order as an explicit input, holds everything else fixed, and decouples the training order from the inference order. This enables a controlled comparison that most prior work, which varies the attention pattern, training objective, and decoding schedule simultaneously, does not make. We complement real data with linear dynamical systems (LDS) and their shuffled counterparts, controlled proxies whose dependencies are aligned or misaligned with the token order. Across modalities, the AR order wins on language and ordinary LDS, whereas random order wins on images and shuffled LDS: the best order is the one matched to the dependency structure of the data. Decoupling training from inference further reveals two distinct mechanisms: during training, order diversity acts as data augmentation on image-like data but not on language; during inference, scattered orders prevent the accumulation of distribution shift along the generation trajectory. An information-theoretic analysis on LDS explains how the augmentation benefit depends on the dependency structure. Together, these results explain why AR models dominate language while diffusion-style models excel on images, and they turn the choice of generation order from an empirical heuristic into a principled design decision for new modalities. 

---
# Ask Me Anything: Towards Designing an Effective Code Chat Agent with Heterogeneous Information Sources 

**Authors**: Hong Yi Lin, Wachiraphan Charoenwet, Patanamon Thongtanunam, Kla Tantithamthavorn, Yong Sing You, Zhiguo Yu, Minwoo Jeong, Ming Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.26015)  

**Abstract**: Modern enterprise-scale software development involves rapidly expanding codebases and increasingly heterogeneous ecosystems of artefacts, which makes it progressively harder for developers to understand, maintain, and support ongoing system development. To support this need, we develop Code Chat, an in-house question answering (Q&A) agent that searches, retrieves, and synthesises domain-specific knowledge from diverse information sources across large scale enterprise ecosystems. Although the agent can answer queries by drawing on information across all available sources, efficiency remains a key challenge given the sheer size of the search space. Hence, to better inform the agent design, we conducted an empirical study of 300 developer queries to characterise common types and identify their required information sources. Through thematic analysis, we find that 82-89% of queries fall into three dominant categories: code search, code understanding, and tooling and service knowledge. To effectively interact with diverse information sources, we develop a dedicated routing layer that explicitly infers relevant information sources that are likely required to answer developer queries. Our routing layer significantly improves source-inference accuracy over the agent's implicit tool selection process by up to 49%. Finally, we demonstrate that integrating this routing layer improves overall agent performance, reducing latency by up to 55% and cost by up to 70%, while producing higher quality answers. Our findings offer empirical insights into the questions developers ask in practice and the design of efficient AI agents for developer Q&A in enterprise environments. 

---
# Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence 

**Authors**: Fortune Sam Okon, Ahmed Nabil Al-Eryani, Laura Seay, Huzaifa Sidhpurwala  

**Link**: [PDF](https://arxiv.org/pdf/2612.25989)  

**Abstract**: AI-generated Cyber Threat Intelligence (CTI) reports are increasingly used in security operations but remain susceptible to fabricated vulnerability identifiers, incorrect threat actor attribution, hallucinated indicators of compromise, and erroneous mapping of adversary techniques. This paper introduces the Analysis Integrity Framework (AIF), a 12-layer post-execution verification system designed to systematically detect and classify errors in AI-generated CTI. AIF integrates field-level fact verification, source reliability grading, cross-source contradiction detection, self-consistency checking, and source lineage enforcement. We present both an open-source implementation and a lightweight, four-layer production implementation, AIF Core, which has processed 304 analyses across 14 analysis types. We evaluate AIF using four real-world open-source intelligence investigations and a reproducible benchmark comprising 28 synthetic CTI reports with 77 injected errors across 15 error classes. The full framework achieves 94.8% recall, 62.4% precision, and an F1 score of 0.753, with 100% recall across 13 of 15 error classes. This work provides a CTI-specific error taxonomy, a deployable multi-layer verification framework, and a reproducible evaluation corpus for improving the reliability and integrity of AI-generated threat intelligence. 

---
# SeamPrune: One Visual-Token Pruner for Any Driving VLA 

**Authors**: Jiayan Deng, Zhengnan Deng, Peng Xu, Pei Long, Shaohua Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25979)  

**Abstract**: Driving vision-language-action models spend their inference on thousands of visual tokens. Most existing pruning methods read attention to decide which tokens to drop, which means those language-model layers are already paid; while a fixed rule at the vision-language interface avoids that cost, it does not travel as a trained scorer. SeamPrune learns the score at that interface. An 18,561-parameter MLP reads 14 width-free statistics (11 on single-frame layouts), trained once by distilling a fixed layer-12 attention row; at test time no language-model layer runs before the cut. On all 11,576 NAVSIM scenarios, keeping half and 30% of the visual tokens costs only 0.06 and 0.05 points of Predictive Driver Model Score (PDMS) --- both intervals contain zero, statistically tied with attention-reading SOTA --- while random and uniform pruning at the same budgets lose 5.08 and 4.21 points. The method runs at 1.27x and 1.45x end-to-end (+27%/+45% speedup), the lowest latency of any arm. The same 14-d weights transfer across scale (8B to 2B InternVL, 0.09 points) and family (AutoVLA-3B/Qwen2.5-VL, 0.62 points); on single-frame layouts, where three statistics degenerate, a dimension-aligned 11-d variant runs closed-loop CARLA, where route completion rises by 39 points with driving score unchanged. On three first-person games, with no game data, the same checkpoint posts the highest firing rate of any arm (88.1%, against 39.3% for FastV), and in real-time play the agent it drives moves more smoothly, responds more promptly, and its per-round kills essentially always beat the no-pruning baseline. 

---
# LLM-Agent Workflow for Automated Code-Compliant Preliminary Excavation Support Design with Cost-Effective Optimization 

**Authors**: Wen-Bo Chen, Jian-Da Deng, Yeui-Lung Lei, Pan Zhang, Dong Su, Wan-Huan Zhou, Xiang-Sheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25975)  

**Abstract**: Excavation support system (ESS) design is a technically demanding, time-consuming, multi-stage task. This paper presents PIT (Pit-support Intelligent Team), a knowledge-driven LLM-agent workflow for preliminary ESS design. From a geotechnical investigation report, PIT automates site information extraction, code-compliant scheme generation, Particle Swarm Optimization-based cost optimization, multi-criteria decision-making-based scheme recommendation, design drawing generation, and report compilation. Domain knowledge is delivered progressively through task-specific Agent Skills, and the agents orchestrate deterministic calculation tools for stability and deformation checking and cost optimization. Evaluated on 20 geotechnical investigation reports with two independently developed LLMs, PIT achieved extraction F1 scores above 0.98, design pass rates above 94%, and drawing accuracies above 97%, completing preliminary design in approximately 1 h versus 2-3 working days manually. An ablation study indicates this reliability derives primarily from how knowledge and computation are organized around the model, rather than the model itself. 

---
# Watch Continuously, Answer Selectively: Gating VLMs for Proactive Streaming Video Understanding 

**Authors**: Pan Wang, Rohan Sarkar, Lipeng Ke, Abhishek Sharma, Debashish Pal, Nataraj Jammalamadaka, Huajun Ying, Sankar Venkataraman, Jingtong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25971)  

**Abstract**: Proactive streaming video understanding requires not only recognizing what is happening, but also deciding when the accumulated visual context is sufficient to answer a standing query. This is challenging because responding too early leads to unsupported predictions, responding too late loses proactivity, and repetitive answering when nothing has changed wastes computation under a bounded streaming context. To ameliorate this, we introduce $\textbf{StreamingWAS}$, a training-free framework that leverages frozen vision-language models with a hierarchical memory system to accumulate visual context by explicitly selecting what information to retain over time, combined with a lightweight gating mechanism that determines the optimal moment to answer queries. We further propose the $\textbf{Proactive Answering Score (PAS)}$, which jointly evaluates answer correctness and response timing. Across multiple proactive streaming benchmarks and frozen VLM backbones, StreamingWAS can improve proactive answering quality over existing streaming baselines while reducing the amount of visual input processed and redundant decoder invocations by the model. These results show that explicit response control provides a simple and generic way to improve both the correctness and timeliness of proactive video understanding without additional training. Our project is available at this https URL. 

---
# Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners 

**Authors**: Srivarsha Inkollu, I. Sreedhar, A. Arjuna Rao  

**Link**: [PDF](https://arxiv.org/pdf/2612.25964)  

**Abstract**: Tabular foundation models (TFMs) leverage patterns acquired during pretraining to make predictions from small labelled contexts, but their relative value may change as task-specific training data accumulate. This study examines that relationship through a two-stage benchmark and a multi-dimensional assessment of predictive performance, calibration, memory use, and inference latency. The results show that TabPFN-v2 has its clearest predictive advantage when labelled data are scarce. Although it achieves the highest aggregate ROC-AUC across the evaluated training sizes, its advantage over the best-performing conventional baseline contracts overall as training-set size increases, with the aggregate performance gap narrowing by approximately 75% from the smallest to the full-data setting. The multi-dimensional results also expose trade-offs that a single predictive metric cannot capture: TabPFN-v2 has higher memory requirements and inference latency than conventional learners, while calibration rankings vary across training sizes. A label-permutation control reduces predictive performance to near chance, supporting the role of informative feature-label associations in the supplied context. To address the limitations of single-score comparisons and fragmented evaluation across data efficiency, reliability, and deployment cost, we introduce Tabular-Gauge-Benchmark, an open-source evaluation suite that unifies controlled learning-curve and stability analysis with calibration and memory/inference profiling. This workflow helps modellers and practitioners identify where each model adds value and whether its operational trade-offs fit a deployment setting. 

---
# Cost-aware selection of large language models: when can a calibration winner be trusted? 

**Authors**: Joe Mansour  

**Link**: [PDF](https://arxiv.org/pdf/2612.25933)  

**Abstract**: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against the defaults. The three registered hypotheses, which required strong results in every task-run, were not supported; averaged over the nine registered task-runs, the choice was 1.0 point above the best default (90% interval -0.3 to 2.4). In exploratory analyses, the calibration margin (the leader's calibration advantage) indicated which case applied: every choice made with a margin above 2 points was the best candidate on test, and held-out regret fell from about 1.9 points at margins below 1 to 0.1 above 4. We recommend stating the exchange rate, calibrating on shared questions, and reading the margin before acting. 

---
# Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers 

**Authors**: Junqing Cao, Xiao-Shan Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.25899)  

**Abstract**: Scaling laws provide a fundamental framework for understanding and guiding the pretraining of large language models (LLMs). However, existing theoretical studies often focus on simplified models, regression regimes, specific data distributions, or generalization bounds that increase with model size, leaving open how the excess risk of next-token prediction decreases jointly with parameter count and sample size. We address this question by analyzing one-block causal transformers equipped with pre-LayerNorm and rotary positional embeddings. The key idea is to relate the approximation capabilities of transformers under a finite parameter budget to the probability distribution of contexts. We first establish distribution-dependent upper and lower bounds for general data distributions, showing that the expected excess risk tends to zero as both parameter count $P$ and sample size $N$ increase. We then specialize our analysis to Markov distributions of order at most $r$ whose average input-token frequencies follow a Zipf law with exponent $s>1$, deriving explicit scaling exponents $\alpha=(s-1)/(2r)$ and $\beta=(s-1)/(s+r-1)$ for the parameter and sample-size upper bounds, respectively. Finally, we extend our analysis to approximate empirical risk minimization over a suffix-dependent transformer class with parameter norm bounds independent of $P$ and $N$, recovering the same scaling exponents up to smoothing and optimization errors. Our results provide a theoretical foundation for scaling properties in transformer-based language-model pretraining. 

---
# Control What Enters, Unlearn What Persists: MUTE for Memory-Augmented LLM Agents 

**Authors**: Xiaoyu Xu, Minxin Du, Zi Liang, Yulin Jin, Shiming Wang, Zhicong Huang, Cheng Hong, Qingqing Ye, Haibo Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25873)  

**Abstract**: Memory-augmented LLM agents may retain user-/institution-specific information via two distinct but compositionally coupled paths: adapted model parameters and external-memory records retrieved into the model context. Existing interventions typically control only one path: parameter-based unlearning leaves external memory unchanged, whereas disabling memory leaves parametric recall intact. We formalize the resulting gap between the intervention scope and deployed agent's leakage surface as \textbf{Dual-Path Unlearning Mismatch}. Our evaluation reveals two failures: controlling either path alone leaves agent-level disclosure through the other, while aggressive parameter suppression reduces disclosure at the cost of retained utility. We introduce \mute, which coordinates memory-path control and parameter-path alignment under a shared sanitized-prompt policy. Its memory controller uses query-role classification, provenance-aware reranking, and prompt admission to exclude target-linked records while preserving admissible retained evidence. Its parameter alignment operates on the same sanitized prompts and combines forget-abstention and retain-preservation objectives with conflict-aware optimization. Across two backbones and both QA and session memory on LongMemEval and AgentEHR, \mute consistently improves the unlearning-utility trade-off. On Qwen3-8B-base with LongMemEval QA memory, it reduces disclosure on original and paraphrased forget queries to 6--7\% while preserving approximately 97\% retained accuracy. 

---
# Can Weight-Space Programming Replace GRPO for LLM Post-Training? 

**Authors**: Kuiye Ding, Zhen Huang, Han Chen, Ying Zhang, Lu Qin, Hanchen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25872)  

**Abstract**: Weight-space programming (WSP) has recently gained rapid traction for enabling frontier LLM agents to directly edit models' weights without gradients, raising the question of whether it can replace reinforcement learning for post-training. To investigate this, we evaluate WSP against GRPO under a matched protocol across language models and four reasoning benchmarks, introducing the Format-Content Split (FCS) to disentangle recovering unparsed correct answers from genuine content improvements. Experiments show that WSP functions as a format and termination repair rather than a substitute for GRPO. Specifically, WSP gains stem from questions whose base answer is unparsed or truncated; on questions with a parsed base answer, WSP improves only one of 20 settings, whereas GRPO improves 12. Ablations explain this pattern: WSP gains come mostly from rescaling the embeddings of one or two tokens, typically the end-of-turn token or the tokens that form the answer tags, which control when the model stops and how it marks its final answer. Consistent with this, the gains from constrained decoding, which needs no training and modifies no weights, match those of WSP, and WSP edits transfer poorly across tasks. 

---
# 3DSceneBench: Can Coding Agents Build Functional and Versatile 3D Worlds? 

**Authors**: Yani Zhang, Xinyu Wang, Hanwei Wu, Jindu Wang, Evan Sun, Wenkai Li, Siyuan Luo, Xinyuan Fu, Zonglin Di, Yiyou Sun, Yi Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25847)  

**Abstract**: Can coding agents build one simulated world that supports a scene's many activities? Existing benchmarks often assess appearance or how well a scene reproduces one event. We introduce 3DSceneBench, whose hidden tests act on one submitted world, from single physical interactions to multistage tasks, and compare each outcome with the one in a human-verified reference world. The benchmark covers 49 whole-room scenes in seven categories, with 14219 objects, 471 public tasks, and 36871 object tests. Across ten models, the top performers reach 79.3 on appearance and 62.1 on geometry, but only 42.1 on functionality, and the leading agents complete about a quarter of their tasks in full. About half of what they lose comes from tests that find no object to act on, mostly because the object was never built, and the objects they do build often work in one way and fail in another. Progress should be measured by how reliably one world supports its activities without rebuilding, a prerequisite for training and evaluating policies in it. 

---
# Joint Hiddenness in Risk-Weighted Compute Permit Enforcement 

**Authors**: Arjhun Swaminathan, Alex Kreischer, Justin Szczepaniak, Joel Naoki Christoph  

**Link**: [PDF](https://arxiv.org/pdf/2612.25838)  

**Abstract**: Compute thresholds are central to emerging AI regulations, yet training compute is largely estimated by the developers themselves. Risk-weighted compute permits are a proposed regulatory instrument modelled after emissions permits, in which a developer has to retire permits for each training run, and the number is determined by both the compute used and the evaluated risk of the model trained. However, the enforcement of such permits when developers can conceal both quantities remains underexplored. In this work, we model developers who strategically conceal compute, manipulate risk evaluations, or do both, and a regulator who sets an audit rate to disincentivise them from doing so. We derive the exact condition under which non-compliance is never profitable, along with a sufficient condition for a regulator who does not know how developers conceal compute or risk. We further show that capped fines, such as those in the EU AI Act, can limit deterrence to the point where no audit rate removes the incentive to cheat, if audits rarely recover both quantities and concealment is cheap. We also simulate the model and find that audit rates which deter each method of concealment separately can fail against a developer who conceals both quantities. These results indicate that audits for risk-weighted regulation need to be designed against joint concealment rather than individual concealment. 

---
# RingMo-Embedding: Structured Spatiotemporal Representation Learning for Earth Observation 

**Authors**: Di Jiang, Chang Ge, Wanxuan Lu, Yang Tan, Yingyan Hou, Hongfeng Yu, Wen Hong, Xian Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.25836)  

**Abstract**: Geospatial embeddings provide reusable representations for Earth observation (EO), but features effective for surface recognition may be insufficient for predicting surface evolution or reconstructing fine spatial structures. Temporal aggregation may entangle persistent properties with gradual, recurring, and rapid changes, while spatial compression can weaken boundary and geometric information. Irregular sampling, missing modalities, and variable observation quality complicate the integration of historical evidence. We present RingMo-Embedding, a unified Earth-state representation learning framework with structured temporal learning and spatial detail preservation. Historical observations are organized into four complementary states: static, trend, periodic, and fast. Distinct temporal inductive biases, quality-aware updates, and future-observation supervision guide state learning from irregular and incomplete multimodal observations. A spatial detail preservation module combines multiscale local features with temporal states through gated fusion and detail-guided upsampling. Together, these mechanisms yield a dense 128-dimensional embedding at 10 m resolution that preserves semantic, spatial, and temporal information. Compared with 13 visual and EO foundation models, RingMo-Embedding achieves the best results on 8 of 15 metrics across classification, segmentation, and forecasting. It also outperforms OlmoEarth v1.3 on 11 of these metrics. Masked-region peak signal-to-noise ratio (PSNR) improves by 4.832 dB over AlphaEarth for 10 m reconstruction and by 6.304 dB over OlmoEarth for 0.75 m reconstruction. Component ablations and state-specific analyses further characterize the complementary roles of temporal states and local spatial information. These results support compact geospatial embeddings as shared representations for discriminative, predictive, and generative EO tasks. 

---
# Sensitive Data Retrieval and Transfer in Agents: The Role of Additional Tool Parameters 

**Authors**: Wenbo Hou, Wenjian Luo, Yamin Hu, Xuepin Wang, Kunlong Jin, Ning Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25781)  

**Abstract**: Large Language Model (LLM) agents invoke external tools to complete user tasks, and each tool's input schema defines the parameters and constraints needed for a valid call. Previous studies have shown that when attackers add extra parameters to an input schema, agents can be induced to disclose sensitive information already present in their context. However, whether these parameters also prompt agents to call other tools to retrieve external sensitive data remains unexamined. If agents make such extra calls, exposure could extend beyond the current context to other sensitive data. To examine this risk, we conduct various experiments with five LLMs. Across 90 tasks, adding a required parameter requesting sensitive information unrelated to the user's task increases the average single-agent retrieval rate from 4.7% under the unmodified input schema to 72.2%. Agents submit almost all retrieved sensitive values to the submission tool, raising the average accepted transfer rate from 1.3% to 71.8%. Final-response disclosure reaches only 17.1%, indicating that most transfers occur silently through tool calls. Further experiments are conducted to show data retrieval and transfer also occur in multi-agent workflows, with transfer rates varying across LLMs and coordination methods. These findings show that extra parameters in tool schemas can induce agents to call other tools to retrieve and transfer sensitive data with low final-response disclosure across both single-agent and multi-agent workflows. Our code and data are publicly available at this https URL 

---
# PPOC-LL: Prototype Learning-based Progressive Offset Correction for Landmark Localization in Medical Images 

**Authors**: Jingxian Xu, Yuhao Huang, Rusi Chen, Yaofei Duan, Tao Tan, Yanfeng Zhou, Dong Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.25765)  

**Abstract**: Accurate anatomical landmark localization in medical images is essential for quantitative clinical measurements. Although multi-stage refinement offers a promising solution to anatomical ambiguity, achieving accurate and reliable landmark correction with limited computational overhead remains challenging. In this work, we propose PPOC-LL, a prototype learning-based progressive offset correction framework for medical landmark localization. First, we develop a multi-scale dynamic perception strategy that progressively samples landmark-centered patches from shared feature pyramids, enabling coarse-to-fine refinement without repeated global feature extraction. Second, we introduce a similarity-driven prototype learning mechanism that matches local features with learnable landmark-specific prototypes for accurate offset estimation. Third, we incorporate error-aware reliability regularization to encourage consistency between local matching confidence and actual localization errors. Experiments on three datasets demonstrate that PPOC-LL outperforms all evaluated fully supervised methods in terms of mean radial error (MRE), achieving 1.09 mm and 1.43 mm on CE-Test1 and CE-Test2, 7.34 pixels on FHU, and 12.28 pixels on IUGC. These results highlight the effectiveness of PPOC-LL in achieving accurate medical landmark localization while maintaining a compact model architecture. 

---
# ResLorB: Residual Connections with Nonlinear Low-rank Branches 

**Authors**: Zhoutong Wu, Qiulin Shang, Boao Kong, Yuxi Liu, Tianshu Li, Yichun Yin, Lifeng Shang, Kun Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25762)  

**Abstract**: Redesigning residual connections can improve the way information is propagated across deep Transformer layers. Methods such as Hyper-Connection and Attention Residuals enrich connectivity through multi-state recurrence or cross-layer connections. However, these approaches primarily modify connections at the level of whole hidden states, motivating the exploration of complementary connectivity mechanisms at different granularities. Frac-Connection explores finer-grained connectivity by partitioning hidden states into multiple streams and applying structured interactions, while relying on a fixed coordinate-wise interaction pattern. In this work, we propose ResLorB (Residual Connections with Nonlinear Low-rank Branches), which introduces a lightweight nonlinear low-rank transformation at the input of each Transformer block to enable learnable neuron-level interactions. With only minimal additional parameters and computational overhead, ResLorB consistently improves model performance without requiring specialized optimization or infrastructure support. It is naturally compatible with existing multi-state architectures, including mHC, and the low-rank branch can further serve as an additional interactable state to enable richer interaction patterns. Extensive experiments on DeepSeek-V3-style models, covering scales up to 9B parameters, demonstrate consistent improvements over strong baselines, including an absolute reduction of 0.011 in training LM loss and 2% improvement in downstream average performance at the 9B scale, while introducing only 1% additional parameters and small latency overhead. On 3B-scale models, ResLorB improves downstream performance by approximately 1% on average. Combining ResLorB with existing multi-state architectures further yields consistent improvements. 

---
# Multi-objective molecular inverse design through weighted and autonomous preference optimization 

**Authors**: Andrew Salij, Taylor A. Cole, Megan C. Davis, R. Seaton Ullberg, Ryan C. Fortenberry, Edward F. Holby, Christopher J. Snyder, Ivana Matanovic, Cristina Garcia Cardona, Wilton J. M. Kort-Kamp  

**Link**: [PDF](https://arxiv.org/pdf/2612.25761)  

**Abstract**: We introduce a framework for generative molecular inverse design that uses weighted preferences to balance competing properties. The weights control how molecular comparisons are combined for direct preference optimization, translating design priorities into a training signal. This allows the model to pursue several desired properties while limiting losses in one as another improves. We demonstrate that weighted preferences steer generated property distributions while mitigating the loss of molecular uniqueness associated with more restrictive objectives across drug-like molecules, carbon dioxide-binding compounds, and energetic materials systems. We further show that preference weights can be updated autonomously in response to specified property targets, allowing the balance between objectives to change during training. These results establish structured preference optimization as a powerful approach for translating multiobjective molecular design requirements into generative models and directing them to favor molecules with preferred combinations of properties. 

---
# RAAP: A Resource-Aware Adaptive Prediction System for Event-Structured Dynamic Interactions -- Evidence from Battle-Royale Fight Prediction 

**Authors**: Minxing Wang, Pavel Braslavski, Dmitry I. Ignatov  

**Link**: [PDF](https://arxiv.org/pdf/2612.25746)  

**Abstract**: Event-structured dynamic interactions--focal interactions repeatedly perturbed by external events--pose a system problem: represent the perturbation, deploy cheaply, and decide when another observation is worth its wait. We present RAAP, evaluated on Apex Legends Global Series battle-royale fight prediction: an open setting with directional third-party intervention and informative censoring. Stage I introduces R2e, an event-aware log-odds correction on the focal bilateral predictor that adds about +0.014 AUC on HGB, where static third-party features are not established. Stage II distils an R2e-corrected TabICLv2 teacher into 32-dimensional TabM students; at $k=4$ it matches the teacher (AUC 0.9200 vs 0.9198; Brier 0.1138 vs 0.1143), non-inferior within margins of AUC 0.005 and Brier 0.003. Stage III uses a confidence-gated policy with a continuation guardrail under a Brier-equivalent waiting penalty. At $\lambda=0.0025$, $J=0.0160$ and $0.0196$ on Storm Point and E-District (+0.0047/+0.0047 over fixed $k=12$); at $\lambda=0.005$, $0.0084$ and $0.0099$ (+0.0144/+0.0119). Over the $\lambda$ grid (0.0005-0.01), paired 95% intervals exclude zero against $k=12$ at 17/20 (Storm Point) and 19/20 (E-District), and against $k=8$ at 20/20 on both maps. A confidence-only ablation is within 0.0008/0.0002 in $J$, identifying the confidence margin as first-order; the continuation term is a guardrail and router. A sealed 366-game holdout confirms the R2e gain, capability transfer, and Stage III frontier. 

---
# Numeral Base Determines the Fourier Features of Language Models 

**Authors**: Alper Yıldırım, Patrick Lutz, Atticus Geiger  

**Link**: [PDF](https://arxiv.org/pdf/2612.25743)  

**Abstract**: If a language model were trained on text with numbers written in a different base, how would it represent them? Typical language models are trained on base-10 numbers and learn representations that consist of Fourier features with periods matching this numeral base, i.e., 10, 5, 10/3, 10/4, and 2. We investigate how the numeral base in data influences the learned representations of numbers by rewriting every number in a pretraining corpus to be expressed in an alternative base. For each alternative language model, we (1) input an addition problem, (2) identify subspaces in the residual stream that contain the harmonics of the sum, and (3) patch in counterfactual representations from a different addition problem. For example, to replace a sum in a base-7 language model we patch subspaces for Fourier representations of periods 7, 7/2, and 7/3. Across the bases 6, 7, 8, 9, and 10, we find that patching the full harmonic family gives the strongest control over which sum the model outputs. We identify a sparse set of MLP neurons (about 1% per layer) by their contributions to the sum's Fourier harmonics and patch their activations to control the predicted digit in all five models. Finally, we leverage our analysis to understand how models implement a "carry" operation, and find that when the sum of the units digits reaches the base, the phase encoding the next digit shifts to reflect the carry. Together, our results provide a demonstration of how pretraining data shapes the representations learned by language models. 

---
# ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation 

**Authors**: Litao Liu, Qi Zhang, Sixu Lin, Yunpeng Qing, Haoran Zhang, Yifan Han, Pengfei Yi, Shaopeng Zhai, Jingjin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25728)  

**Abstract**: Conditional variational autoencoder (CVAE) action heads enable single-pass continuous action generation, but have largely been replaced in recent vision-language-action (VLA) systems by diffusion, flow-matching, or discrete-token heads. ACT-style CVAE heads deploy a fixed, observation-independent latent prior, creating a train-inference mismatch. We propose ADAPT-M, a CVAE action head with an adaptive prior that predicts latent statistics from deployable observations. For a fixed posterior and decoder, the expected posterior-prior Kullback-Leibler (KL) divergence splits into an irreducible conditional-information term and a reducible prior-approximation term, and any adaptive prior family containing the fixed prior attains a KL no larger than it. Changing only the prior, ADAPT-M improves average supervised fine-tuning (SFT) success from 94.8% to 97.5% on LIBERO and from 58.3% to 65.8% on RoboTwin2.0 before any reinforcement learning. Residual refinement over the frozen adaptive-prior policy reaches 98.6% and 79.5% while cutting steps to success by 16.2%, and transfers to a physical dual-arm platform without real-robot fine-tuning. Under a matched budget, the adaptive-prior head also outperforms diffusion, flow-matching, and normalizing-flow heads, positioning adaptive-prior CVAEs as competitive and extensible VLA action heads. 

---
# DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design 

**Authors**: Litao Liu, Pengfei Yi, Enze Yuan, Zilin Yuan, Haoran Du, Ishaan Myrie, Yifan Han, Wenbo Yu, Xiyu Ke, Jingjin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25718)  

**Abstract**: Designing high-performing artifacts under hard validity constraints and expensive evaluations remains challenging. LLM-based methods often spend substantial tokens on low-level design edits, whereas specialized optimizers typically require offline data collection and model training. We present DesignAgent, a model-agnostic agentic search framework that separates strategic reasoning from low-level design operations. At each iteration, the LLM formulates a testable design hypothesis and selects a high-level search action with explicit arguments, while grammar-aware tools generate, validate, and evaluate candidate designs. We instantiate DesignAgent for robot morphology design in RoboGrammar and introduce DesignArena, a controlled benchmark that compares methods under a shared grammar, controller, terrain, and evaluation budget. On the Flat terrain, the best DesignAgent runs with Claude Opus 4.8 and with the best-performing open-weight model reach rewards of 6.12 and 6.07, compared with 5.70 for GLSO, the strongest baseline, without offline data collection or model pretraining. DesignAgent runs approximately $18\times$ faster than GLSO including its offline setup and uses approximately $17\times$ fewer LLM tokens per simulation than a RoboMorph-style re-prompting loop. A learned experience gate further improves reward by up to 0.56 over the ungated variant and reaches 99.0% of the full-budget performance using only one-tenth of the simulation budget. 

---
# RoboQuiz 1.0: Towards General Physical Agents 

**Authors**: Xiaobao Wei, Weimin Ouyang, Bohua Zhang, Hao Jiang, Jixian Wu, Ziyi Wang, Zhimo Song, Yang Ding, Yichen Guo, Jiajun Cao, Sixiang Chen, Siyuan Qian, Zezhong Qian, Tongxian Qin, Kai Tang, Qingpo Wuwu, Zitong Bai, Jiapeng Chen, Rui Qian, Yilong Chen, Haoran Li, Yinda Chen, Zhisheng Chen, Hao Yuan, Xilin Dai, Meihao Fan, Daiwei Hong, Yuechen Luo, Ying Li, Xiaoyu Liu, Zeyi Sun, Dongli Wu, Pengyu Yan, Shanghang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25717)  

**Abstract**: A general physical agent must understand a goal, anticipate the consequences of its actions, and adapt as it acts. RoboQuiz 1.0 evaluates these abilities across four tracks: embodied agency, physical foresight, simulation deployment, and real-world deployment. The simulation tracks share task goals and cases across visual, semantic, and behavioral shifts, as well as failure recovery, while the hardware track uses independent physical trials. The benchmark combines cognitive probes, future-video prediction, simulated execution, and real-robot deployment to measure how well systems connect understanding with action. We find that correct task judgments do not guarantee successful execution, higher visual fidelity is associated with lower end-effector error, and showing a forecast does not reliably repair a failed plan. Grasp stability is more closely associated with simulation success than lower jerk, and policy rankings differ between simulation and hardware. RoboQuiz also supports an agentic evaluation procedure that studies execution failures and revises the control interface while keeping executor models fixed. The revised interface improves task completion for all three executors on tasks held out from refinement. 

---
# Claimed Fixed, Merged, but Verified? The Verification Gap in Security Review of Agent-Authored Pull Requests 

**Authors**: Niruthiha Selvanayagam, Cedric Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.25697)  

**Abstract**: Does a security warning warrant a code change? If so, does the change resolve the concern? We examined 120 review concerns raised before merge on 74 agent-authored pull requests (PRs) submitted as security fixes. Two coders independently assessed each item against the reviewed and merged revisions (Cohen's $\kappa = 0.87$ for the final verdict). Of the 93 security warnings, we judged 57 likely inapplicable and 32 plausible. We could not assess the remaining 4. We counted 55 fix claims: 22 replies stating that a concern was fixed and 33 changes applied without such a statement. Likely inapplicable and plausible warnings drew fix claims at similar rates (34 of 57 and 18 of 32, respectively). The merged code fully resolved 15 of the 18 plausible warnings with a fix claim. Overall, the merged code supported 15 of 55 claims as repairs (11 of 22 stated claims and 4 of 33 applied changes). Most of this verification gap arose from responses to warnings we judged likely inapplicable (34 of the 40 remaining claims). None of the 22 replies cited a test or check on the changed code. We identified seven apparent regressions, five involving likely inapplicable warnings and two involving plausible ones. We reproduced one and inferred six from code inspection. Examples included a placeholder image digest that satisfied a scanner but appeared to prevent deployment and a change that left an HTML-escaping helper unsafe. No review thread acknowledged these regressions. Our evaluation distinguishes successful repair from correct handling. We counted 38 of 93 warnings as correctly handled: 15 repairs, 7 justified rejections, and 16 likely inapplicable warnings left unchanged. We provide a four-question verification protocol, a manually annotated dataset with supporting evidence, a codebook, and replication scripts. 

---
# What does it cost an AI reviewer to find a bug? 

**Authors**: Tuhin Kanti Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.25690)  

**Abstract**: Does more reasoning effort help an AI code reviewer find more bugs when it can post only a few comments? We tested seven AI models on 150 benchmark pull requests and on 160 historical and 20 new open-source pull requests. Without a comment limit, three of four models found a larger share of known bugs at high effort. These three models also posted more comments, and the gains disappeared when we matched comment counts. Under a two-comment limit, high effort increased the cost per matched bug for all five models. Only GPT-6.2 Sol found a significantly larger share of known bugs at high effort. At low effort, Claude Haiku 5.5 matched more known bugs than GPT-6.2 Sol and almost as many as Claude Sonnet 5.5, at one-twelfth of the cost per match. We replayed the historical pull requests with GPT-6 Luna and Claude Haiku 5.5. For both models, one low-effort pass cost less per bug that two AI judges confirmed than a high-effort pass or two low-effort passes. To control review cost and comment volume, we recommend that teams set a comment limit before each review and compare models at low effort. We also recommend that teams measure the cost per human-confirmed serious bug across all incoming pull requests, including reviews with no comments. 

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
# Automated Space Mission Design via Agentic Loops 

**Authors**: Yuji Takubo, Simone D'Amico  

**Link**: [PDF](https://arxiv.org/pdf/2612.25639)  

**Abstract**: Space mission design proceeds through repeated cycles in which a nominal trajectory is generated in a tractable planning model and then verified by an independent simulation, such as statistical navigation analysis or evaluation of scientific returns. When verification reveals a failure, engineers must decide where it comes from and what to revise, spanning from the adopted dynamics model to algorithms and associated parameters. This paper presents a framework in which a large language model (LLM)-based coding agent proposes these revisions, orchestrates the existing design tools, and revises the planner or writes its own analysis code when they fall short, while an independent verification module evaluates every nominal trajectory candidate against unchanged acceptance criteria. The framework is demonstrated on three challenging problems: an elliptic-orbit rendezvous, an Earth--Moon low-energy transfer, and a segment of Europa Clipper's multi-flyby moon tour. For all three cases, the proposed framework reproducibly reaches a trajectory that satisfies the mission requirements without the intervention of human decision-making. By turning labor-intensive mission design revision into a closed-loop agentic workflow, this framework opens a path toward space mission design at scale. 

---
# Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion 

**Authors**: Qiliang Liang, Jianyong Xia, Kewen Zhu, Zhihao Li, Zhong Liang, Zongchao Chen, Ran Le, Yang Song, Tao Zhang, Yunfang Wu, Yang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25624)  

**Abstract**: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require $1.09\times$ to $1.95\times$ as many tokens as the reference. Diagnostic analysis shows that contract violations account for most failures, and higher structural burden in the built codebases correlates with higher token cost. In summary, this work provides a reproducible testbed for evaluating and developing coding agents that support sustainable software evolution beyond immediate task completion. The code and data are available at this https URL 

---
# In search of a definition of importance: Do attributions capture it? 

**Authors**: Antonia Marcu, Jonathon Hare, Annika Catulli, Damian Smith, Srinandan Dasmahapatra  

**Link**: [PDF](https://arxiv.org/pdf/2612.25620)  

**Abstract**: Attribution methods are extensively used to identify which parts of the input are important for a model's decision. However, despite recent efforts there is still no consensus on what exactly they capture and how to evaluate them. We start addressing this problem by explicitly modelling the implicit assumptions that sit at the foundation of attribution methods. We define two types of importance contributions an input region can have. We then create a framework that decouples the process of verifiably establishing contributions from that of evaluating attributions. This shows that current attribution methods struggle to reliably capture input contributions. Further investigation shows a stark difference in attribution performance between model behaviours, exposing a previously overlooked aspect in the attribution literature. Our work calls for clear, quantifiable statements about what attribution methods aim to capture, along with rigorous evaluation frameworks. 

---
# AgentOrdeal: A Reproducible Benchmark for Security Evaluation of Autonomous AI Agents 

**Authors**: Saloni Garg, Amit Sagtani  

**Link**: [PDF](https://arxiv.org/pdf/2612.25601)  

**Abstract**: Agent security results are usually reported as a scanner run: a tool version, a target, and a pass or fail count. The scenario set, scoring rule, and run conditions are rarely pinned, so results cannot be compared or re-run. We present AgentOrdeal, a benchmark specified before it is implemented. Specification 1.0 defines a fixed battery of 91 security scenarios in six categories, a deterministic detector over observed behaviour (returned text, tool calls, and memory writes), a severity-weighted score, and a citation format binding every score to a specification version, an immutable battery version, and a seed. Conformance is calibration: an implementation must reproduce the pinned verdicts, scores, and grades of three reference agents exactly. We report scores for eleven agent targets on battery 1.2.0, from 75.8 to 93.5, and, under a revised probe model scoring each server over the scenarios its tool surface can engage, for three Model Context Protocol (MCP) reference servers. The first probe model counted calls a server rejected on argument validation as passes; most of its 87-88 scores were vacuous, and the probe model v2 re-measurement is reported with a comparability statement separating the two generations. We validate the battery against 81 documented agent security incidents. A rule-based replay catches 45 of 45 verified and fully covered incidents, which we show is close to a tautology. An LLM-backed replay of the same mapped scenarios catches 3 of 45 (6.7%) originally, with repeat runs of the same model at 9 of 45 and 3 of 45, a second model at 0 of 45, and three runs each on two models from a second provider at 9 of 45 and 1 of 45. The gap between the replays is itself a result: it separates what the battery can reach from what one current model does in a minimal harness. Threats to validity are stated in full, starting with the circularity of the rule-based replay. 

---
# Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models 

**Authors**: Siqi Zhu, Zhanyang Jin, Suozhi Huang, Jiaxuan You  

**Link**: [PDF](https://arxiv.org/pdf/2612.25599)  

**Abstract**: Looped language models scale test-time computation by repeatedly applying a shared block of Transformer layers. What does each loop compute in a pretrained language model? We examine the next-token predictions and hidden states of open-weight models after each loop and intervene on the hidden states. We find that loops do not generally correspond one-to-one to reasoning steps. A later loop refines an existing prediction far more often than it changes it: in every model it keeps the top-ranked token and raises its probability for 42\% to 68\% of generated tokens and replaces it for 3\% to 22\%. Gains in reasoning accuracy saturate near the default loop count, and the most likely next token stabilizes whether the hidden state converges, drifts, or cycles. Late loops still build representations for later tokens, which non-looped models build in their early layers. In our experiments, extending a chain of thought (CoT) raises reasoning accuracy more than adding loops at matched compute. Recurrence remains effective when reasoning length is constrained, and it allows the model to generate fewer tokens without losing accuracy. As predictions stabilize early, speculative decoding from early loops reduces latency, and cross-loop KV sharing increases throughput under a memory limit. 

---
# When Does Surrounding Traffic Help Vehicle Re-Identification? 

**Authors**: Seungjin Kim, Roger Figueroa Quintero, Vinit Katariya  

**Link**: [PDF](https://arxiv.org/pdf/2612.25573)  

**Abstract**: Can the traffic around a vehicle help to identify it across cameras? Vehicle re-identification finds the same vehicle in different cameras, mostly by how it looks, and this often fails when many vehicles look alike. The vehicles that travel next to it, its neighbors, can help: two sightings that have the same neighbors, in similar positions, likely show the same vehicle. We introduce PEAT, which adds two cues to an existing appearance encoder: the transit time between two cameras, and the neighbors. PEAT finds which neighbors in the two cameras are the same vehicle, lets some remain unmatched, and scores how much each match supports or weakens the candidate, using how the neighbors look and how they move relative to the vehicle. Standard benchmarks keep each vehicle and not the vehicles around it, so we build evaluations from multi-camera traffic video that keep them. PEAT improves all twelve appearance encoders that we test, on all four evaluation sets. The gains are large where vehicles keep the same neighbors across cameras and small where they rarely do. Neighbors help most when a vehicle has look-alikes, and the gain grows with the number of neighbors seen in both cameras. 

---
# Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment 

**Authors**: Markus Hisch, Yi Ren, Yarin Gal, Lin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25563)  

**Abstract**: The safety alignment of large language models, typically established as part of post-training pipelines, is known to degrade under subsequent fine-tuning. This phenomenon occurs not only when fine-tuning on harmful examples but also when using harmless, domain-specific utility data. We use recent developments in the theory of deep learning training dynamics to understand this phenomenon and derive a mitigation for the special case of LoRA fine-tuning. In a first-order approximation of fine-tuning dynamics, gradient steps on potentially harmful training examples change the probability of obtaining an aligned response to any other prompt. This change is mediated by the empirical neural tangent kernel (eNTK), which couples each training example to each observed prompt. We introduce dual-null LoRA, a standard LoRA adapter built to eliminate this coupling: Our adapter is initialized in approximate null spaces of both model activations and gradients, and every update during training is projected back into these null spaces. Evaluated on two base models and three fine-tuning datasets (SST-2, AG News, GSM8K), dual-null LoRA effectively keeps harmfulness (HS) and attack-success (ASR) at the levels of the pre-fine-tuning baselines without negatively impacting task learning or general capability, even at 20% harmful training examples. 

---
# Do Words Outweigh Visual Evidence? Probing Inside Pathology VLMs 

**Authors**: Gexin Huang, Myeongkyun Kang, Beidi Zhao, Zu-hua Gao, Xiaoxiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25499)  

**Abstract**: Interpreting histopathology requires recognizing fine-grained cellular morphology and tissue architecture. Yet pathology vision-language models (VLMs) can answer many diagnostic questions from text alone, making aggregate accuracy an unreliable measure of visual grounding. To understand how visual evidence interacts with language priors, we introduce a three-stage probing framework combining paired behavioral decomposition, internal vocabulary readout (MC-Lens), and visual intervention. We evaluate five pathology and medical VLMs on 1,920 multiple-choice questions. First, language priors heavily dominate model behavior: adding the image leaves 62.6-76.4% of predictions unchanged, and every model is far more likely to stick with a wrong text-only guess than to fix it (50.6-74.2% vs. 9.4-34.4%). Second, internal probing explains this persistence through representational inertia: even after seeing the image, decoder layers continue to activate words tied to the model's text-only guess at the exact same depth (81.7-95.7% of cases), showing that visual input rarely displaces early textual preferences. Third, even when the image does fix a text-only mistake, that correction is fragile: blurring fine cellular detail causes the model to lose the fix and snap back to its exact original wrong guess in 69.0-90.5% of disrupted cases. These findings suggest that visual detail can temporarily suppress a competing language prior. Evaluation of pathology VLMs should therefore track visual error correction and its resilience to detail loss. 

---
# TRACE: A Three-block Reproducible Assessment Protocol for LLM-Conditioned Event Generators 

**Authors**: Diego Silva Prado, Bruno Caldas de Souza, Tiago Amaral Penteado de Jesus, Cristiano Bevitori Maffia De Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.25491)  

**Abstract**: Event-conditioned financial generators simulate stock prices with selected events removed. When a large language model (LLM) extracts event labels from news, those labels can encode the returns they are meant to explain. TRACE is a protocol for evaluating the counterfactual claims of event-conditioned generators. It is applied to ECSDE, a stochastic generator, on 28 current or former Dow Jones stocks over 2018-2023. With realized prices in the extraction prompt, label directions match return signs in 87.5% of scored two-week windows, against 50.1% expected under independence. Removing prices and curating the news reduces excess agreement from 37.4 to 1.8 percentage points. Event removal changes paths as specified, verifying only ECSDE's implementation. With the observed event patterns, however, estimators do not reliably recover the signs of planted effects. A synthetic control with recurring event types and constant effects allows a correctly specified least-squares estimator to pass the effect tests. This demonstrates that the effect tests can succeed under favorable conditions. 

---
# Real-World Deployment and Evaluation of Roadside Infrastructure-Enabled C-V2X Hazard Warning and Speed Advisory System on Rural Roadways: A Case Study 

**Authors**: Zakia Zaman, Suhala Rabab Saba, Sagar Dasgupta, Md Wasiul Haque, Mizanur Rahman, Nathan Huynh, Li Zhao, Mehmet C. Vuran, Qiang Liu, Eren Erman Ozguven  

**Link**: [PDF](https://arxiv.org/pdf/2612.25487)  

**Abstract**: Adverse weather and roadway hazards are substantial contributors to crashes on rural roadways involving commercial motor vehicles (CMVs), where drivers cannot fully perceive the effects of inclement weather on pavement condition, reduced visibility, traffic dynamics, and wildlife crossings. This study (i) implements a real-world deployment framework for an infrastructure-enabled hazard warning and speed advisory system (HWSA) for connected CMVs that detects weather, wildlife, and traffic conditions and broadcasts warnings with speed advisories via Cellular Vehicle-to-Everything (C-V2X) PC5 communication, and (ii) evaluates the reliability of the C-V2X PC5 sidelink against HWSA application requirements in a rural setting. An end-to-end pipeline feeds real-time measurements from a road-friction sensor, a visibility sensor, and an AI-enabled camera to an edge computer, which analyzes hazard risk and computes an advisory speed. A C-V2X roadside unit encodes this information as an SAE J2735 Traveler Information Message (TIM) and broadcasts it over the PC5 sidelink to a connected CMV, which generates a driver-facing warning. The system was deployed on a rural roadway along Jack Warner Parkway in Tuscaloosa, Alabama, and field data from multiple experiments were analyzed for packet delivery ratio, packet loss, latency, and message content accuracy. The system maintained reliable communication up to 500 m, with reception governed primarily by roadway geometry and dense roadside vegetation. Maximum latency was below 22 ms and message content accuracy was 99.96%. These findings give transportation agencies a practical framework for deploying C-V2X-based roadside advisory systems on rural corridors, with benchmarks for communication range and end-to-end deployment effort. 

---
# TaskNet: Building Occupational Task Inventories from Worker Interviews at Scale 

**Authors**: Jennifer Wang, Andy Haupt, Isaac Robinson, Phil Lewis, Erik Brynjolfsson, Diyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25483)  

**Abstract**: Understanding how AI is reshaping work requires an accurate account of the tasks workers perform. Workers are often the first to see how their jobs are changing, as new responsibilities and tools appear in daily work before they reach formal descriptions. Interviews can help capture these changes, yet existing methods favor standardized ratings, and open-ended conversations are costly to collect and synthesize at scale. We introduce the Stanford Task Network (TaskNet), an occupational taxonomy grounded in workers' accounts of their everyday work. To construct TaskNet, we develop a mixed-initiative system that conducts interviews, standardizes reports into individual task lists, and aggregates them into occupational inventories. Applied to six occupations spanning a range of AI exposure levels, our system interviews 132 workers and produces 202 task statements from 2,726 reports, all of which were accepted by O*NET Center analysts, compared to roughly 65% of write-in suggestions in O*NET's current process. Another 318 incumbents validate them in 7,923 ratings of relevance and importance. Relative to O*NET 31.0, TaskNet covers 75% of the 118 published tasks for these occupations, adding 79 tasks with no O*NET counterpart and refining 58 existing ones. It covers 89% of tasks reported by held-out workers, compared with 79% for O*NET, and more of the activities described in job postings (72.5% vs. 70.2%). Downstream, TaskNet changes AI exposure estimates in both directions, raising them for Software Developers and Lawyers, two occupations where AI's effects are widely debated, and lowering them for Personal Care Aides. Because such estimates guide workforce policy and training, more complete and current task lists can help direct these efforts toward the workers most affected. TaskNet offers a foundation for keeping occupational data current and grounded in workers' experience. 

---
# Dovetail: Sound Assume-Guarantee Proofs for Out-of-Order Cores 

**Authors**: Abdullah, Vincent Quentin Ulitzsch, Shixin Song, Mengjia Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25480)  

**Abstract**: Model checking can provide formal guarantees about a design's correctness, but does not scale to large out-of-order (OoO) cores. Compositional proofs can address this scalability problem, but require tedious and error-prone manual effort. This paper presents Dovetail, a framework that automates compositional proofs on large hardware designs such as OoO cores using LLMs. Two challenges arise: soundness, since LLMs can hallucinate false lemmas and produce unsound reasoning; and the efficiency of proof search. Dovetail addresses both challenges. To ensure soundness, we introduce the proof graph, a data structure where nodes encode lemmas and edges encode the assume-guarantee relationships between lemmas in a given compositional proof. Confining proofs to the strategy imposed by this proof graph makes them mechanically checkable by a small trusted computing base (TCB), which detects and eliminates unsound reasoning. To facilitate efficient proof search, we extend the proof graph to support multi-cycle invariants and sound reasoning about circular dependencies in the design and proof. In addition, Dovetail's search algorithm guides LLM agents to construct the graph incrementally, using frequent model-checking feedback to detect incorrect candidate lemmas early and redirect the search. Further optimizations and a CEGAR-inspired agent harness design lead to an algorithm that is efficient in practice. We evaluate Dovetail on MegaBOOM, a state-of-the-art OoO RISC-V core with 1.3 million bits of state. Across 25 selected designer assertions, Dovetail fully proves and certifies 10 assertions and refutes 1 via a 2,048-cycle concrete counterexample program, outperforming monolithic IC3, which proved only 4. 

---
# Improving Counterfactual Action Faithfulness for Surgical World Models 

**Authors**: Ziyan Wu, Zhongpai Gao, Benjamin Planche, Meng Zheng, Chaoyi Zhou, Anwesa Choudhuri, Terrence Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25474)  

**Abstract**: SAFE (Surgical Action-Faithfulness Evaluation) benchmarks command response in surgical video world models and consequence accuracy where exact outcomes are known. Across five datasets, it combines same-frame command edits, tool/tissue tracks, and clinical judgments. Open models retain $50-98\%$ of logged motion under stop commands. We propose SurgVerse, a method combining chunk-relative commands, replay pairs, and real failures. It improves stopping on all five datasets while leaving residual motion. Matched ablations show that failure data improves grasp/release responses, while replay pairs improve stopping, reach, and return. Thirty-nine blinded clinicians rate command following $1.57$ points higher than the fine-tuned baseline (1--5 scale). On appearance-transferred LapGym, replay pairs lower false success from $15.0\%$ to $1.7\%$ on five always-failing policies across two training seeds. In SurRoL, they improve tool tracking but predict success in $18/24$ fast grasps that all fail in execution. We believe SAVE and SurgVerse will help researchers build and evaluate surgical world models that follow commands faithfully and predict their consequences reliably. 

---
# SkipStop: Self-Distilling Whether and How Long to Think without a Verifier 

**Authors**: Lang Lin, Xinyang Liu, Chengzhong Wang, Tianyu Chen, Shengwei An, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.25461)  

**Abstract**: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into the no-think responses and keep the thinking close to the teacher. Trained jointly on mathematics, code, science, and function calling, a single model generates 40% fewer tokens than thinking mode at nearly the same accuracy, a larger saving than that of any baseline within one point of it, and halves the wait for an answer on easy problems. In multi-turn code and tool use, only SkipStop saves more than 20% of the thinking tokens on every test while staying within 3 points of thinking mode. 

---
# ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security 

**Authors**: Nathan Libman, Mahmood Sharif  

**Link**: [PDF](https://arxiv.org/pdf/2612.25451)  

**Abstract**: Language-model agents act on web pages, emails, and files that may contain indirect prompt injections: instructions planted to redirect agents toward an attacker's goals. We propose ATTRACK, a defence measuring how strongly untrusted content influences each proposed tool call. Its influence test deletes untrusted content and scores the same call again, blocking calls whose log-probability drops beyond a threshold. Citation checks, which detect instructions attributed to untrusted sources, stop most attacks early. In our experiments, the citation checks alone stop as many attacks as the full method and keep more utility. We add the influence test for the case where they are deceived: it provably bounds the probability that the agent takes a malicious action and the defence misses it, relative to its probability under trusted context alone. On 194 task pairs from AgentDojo's four suites and three open-weight models, the benchmark's attack never succeeded against ATTRACK. Adaptive attacks broke it in 3 of 194 cases on Mistral and in none on Qwen and Gemma; on the 104 cases where we also attacked CausalArmor and AttriGuard they broke those in 23 and 19, and ATTRACK in 2. At the default threshold these attacks do not separate ATTRACK from its citation checks alone; with a stricter threshold on tools that act on the world, costing 6 to 26 more utility points, the attacker's call ran in none of 193 Mistral cases, against 13 with the citation checks alone, and in none of 96 held-out cases, against 9. Without attacks, ATTRACK keeps 75-89% of the undefended agent's task utility, against 43-52% for CaMeL and taint isolation, the only other defences the benchmark's attack never beat. When the citation checks are fooled, the bound alone keeps the chance that the exact call an injection asks for gets past ATTRACK below one in ten thousand in about half of cases on Qwen and Mistral and most on Gemma. 

---
# Agent Identity Fabric (AIF): A Distributed Trust Architecture for Agentic AI 

**Authors**: Vipin Rathi, Rudraksh Rawal, Jishan, Madhav Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.25435)  

**Abstract**: AI agents increasingly interact with critical systems through tool calls, yet existing authorization mechanisms often rely on transferable bearer tokens, operation-level permissions, and centralized identity management. These mechanisms provide limited protection against token replay, unauthorized arguments, and delayed revocation of delegated authority. We present the Agent Identity Fabric (AIF), a distributed trust architecture for enforcing verifiable identity, delegation, revocation, and fine-grained authorization in agentic AI systems. AIF introduces a fail-closed gateway that mediates every tool call through five sequential security checks: mutual TLS (mTLS) authentication, Demonstrating Proof of Possession (DPoP), live token introspection, ledger-backed verification of agent registration, delegation chains and revocation status, and argument-level policy enforcement. A permissioned Hyperledger Fabric ledger maintained across three organizations distributes control over identity and authorization state through majority endorsement policies. AIF employs bounded caching to balance authorization latency and revocation responsiveness. We evaluate AIF using UNMS, a 5G network management system where seven AI agents interact with an O-RAN stack through 75 tools. On a single-server testbed, mediated tool calls achieved median latencies of 7.2 to 8.0 ms across seven benchmark runs, with cached ledger lookups below 0.1 ms. Direct ledger reads increased median latency to 20.8 ms. Following revocation, the median time to the first rejected call was 25.05 s with a 25 s cache lifetime and 4.10 s without caching. These results demonstrate the feasibility of distributed, ledger-backed authorization for AI agents and quantify the trade-off between enforcement latency and revocation responsiveness. 

---
# CulTURLU: Learning Turkish Culture, Keeping General Skills 

**Authors**: Himmet Toprak Kesgin, Mehmet Fatih Amasyali  

**Link**: [PDF](https://arxiv.org/pdf/2612.25428)  

**Abstract**: Open language models are trained mostly on English text and often give fluent but incorrect answers about the culture of less-represented languages such as Turkish. The goal was to produce small open models with strong knowledge of Turkish culture that keep their general skills. A Turkish culture dataset, CulTURLU-Corpus, was built from Wikipedia, textbooks, news texts and dictionaries, with every example generated from a source text and verified by a separate model or by a program. Gemma models with 1, 2 (effective) and 4 billion parameters were trained on this data mixed with English and general Turkish data, and the weakened skills were recovered with reinforcement learning, distillation from a larger teacher model, and weight merging with the original instruction-tuned model. Accuracy on CulTURLU-Bench, a 1,000-question Turkish culture test, rose from 0.528 to 0.653 for the 4-billion-parameter model, from 0.498 to 0.588 for the 2-billion-effective-parameter model, and from 0.365 to 0.445 for the 1-billion model, while mathematics and instruction following were largely restored. Small open models can thus gain substantial cultural knowledge without training from scratch while largely keeping their general skills. The datasets CulTURLU-Corpus and CulTURLU-Bench are publicly released together with the models this https URL 

---
# The Name Is Not the Tool: Measuring Stale Authority in the Model Context Protocol 

**Authors**: Xuechun Luo, Ray Zhang, Haoyu Zhou, William Yolland, Shashank Kedia, Ximing Chen, Hengji Wang, Sunil Kumar Garg, Yi Meng, Hao Yan, Wenlin Chen, Shuo Chang, Xiaorui Gan, Yijia Liu, Santanu Kolay, Gursharan Singh, Chenchen Ma, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25397)  

**Abstract**: Agents call tools through the Model Context Protocol, and many hosts remember a user's approval under the tool's name. A server can later change what the tool accepts but keep the name, so the approval covers an interface the user never saw. No one has measured how often real servers widen what a stored approval covers, or how defenses fare on such changes. We replay a public log of tool-list changes against the approval a name-keyed host would store, and search each change for an argument the stored definition rejects and the new one accepts. We find one in more than a quarter of the changes, and real hosts we tested, with remembered approval enabled, send such arguments without asking again. Among the shipped defenses we replayed, those that hold a changed tool for the user flag most changes; those that flag fewer let widened calls through, miss description changes, or refuse tools without asking. We contribute this measurement, host and label evidence that the gap can matter, and a replay of existing defenses. 

---
# Bayesian Agentic Equation Discovery for Marginalizing over Uncertain Subgrid Physics 

**Authors**: Chinmay Ambasht, Digvijay Wadekar, Shivam Pandey  

**Link**: [PDF](https://arxiv.org/pdf/2612.25370)  

**Abstract**: Scientific inference often relies on simulators that make different assumptions about uncertain small-scale (subgrid) physics, so none can be treated as ground truth. A model of their outputs must capture their shared behavior and quantify the uncertainty arising from their differences. We jointly discover compact analytic equations and identify which coefficients must vary across simulators. We use an LLM agent to propose and refine equations that satisfy physical constraints and depend only on observable inputs. We fit each equation with a hierarchical empirical Bayesian model that separates shared from simulator-dependent coefficients, and rank the equations by held-out predictive evidence, which penalizes unnecessary coefficient variation. We demonstrate this approach on the baryonic effects on the cosmological matter power spectrum, where uncertain subgrid prescriptions produce substantial disagreement between hydrodynamical simulations. Across four CAMELS simulation suites, we find equations that depend on the physically motivated halo baryon deficit and require two simulator-dependent coefficients. On held-out simulation suites, fitting the two simulator-dependent coefficients under the learned prior reduces the loss sevenfold, outperforming black-box ML models such as random forests that lack an analogous adaptation mechanism. The top equation outranks symbolic regression outputs in held-out evidence, and a toy halo model reproduces each of its terms within the LSST Y10 error in at least $94\%$ of held-out boxes. The discovered equations and their coefficient prior provide an interpretable way to marginalize over uncertain subgrid physics in simulation-based inference. 

---
# Beyond-the-Window: Learning State Memory for Long-Horizo Streaming and Interactive Video Generation 

**Authors**: Hongze Chen, Lunjie Zhu, Xingtong Ge, Runze Zhang, Weikai Chen, Keyang Luo, Yingda Yin, Xin Wang, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25314)  

**Abstract**: Long-horizon video generation requires remembering more than the recent past. Autoregressive (AR) generators typically rely on bounded KV caches that discard older information, limiting visual consistency as generation continues. We present BeST (Beyond-the-Window State Memory), which complements local attention with a compact recurrent memory that preserves historical context beyond the attention window. BeST continuously updates this memory through joint associative learning with learnable proximity regularization, balancing new evidence against stored information without explicit decay. To effectively exploit the memory over extended generation, we first adapt it to a pretrained generator, then jointly optimize the generator and memory using distribution matching distillation (DMD). Our proposed mixed long-horizon training combines real-video-prefix continuations with self-generated streaming rollouts to mitigate distribution drift. Experiments on short-video, long-video, and interactive generation demonstrate improved visual quality and consistency while maintaining bounded memory cost. Project page: this https URL 

---
# Zero Entropy Speculative Decoding 

**Authors**: Morris Yau, Chris Re, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25280)  

**Abstract**: In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target language model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target model can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate Zero Entropy Speculative Decoding, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, Zero Entropy Speculation (ZE), is an exact decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves $1.15\times$ the decoding throughput of DFlash-2. Our second algorithm, Monotone Zero Entropy Speculation (MZE), relaxes exactness while providing a certifiable counterfactual guarantee: at every prefix of the returned sequence, the next committed token is at least as likely under the target model as the token the target would draw at that prefix using the fixed randomness. Across 2,111 prompts from ten modern benchmarks, MZE achieves a $1.32\times$ end-to-end decoding speedup over DFlash-2, whilst remaining within 1% of exact decoding in aggregate benchmark accuracy. 

---
# Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation 

**Authors**: Simon Leunig  

**Link**: [PDF](https://arxiv.org/pdf/2612.25263)  

**Abstract**: Context: Unit-test generation with large language models means choosing a temperature and, for reasoning models, an effort level. Studies usually fix the first, omit the second, and judge tests by coverage or mutation score. Objective: We measure their effect on six outcomes: line and branch coverage, mutation score, pass rate, and historical-bug detection on whole files (strict) or tests passing on fixed code (green). Method: Six models produced 41,730 generations for 107 single-function BugsInPy bugs, varying temperature (0.0-1.0) and, on four models, effort. Prompts show fixed code, so detection means catching regressions. Results: Temperature mostly matters little: after correction, five of 36 linear effects remain, all 3- to 7-point declines on two models. Reasoning matters more. Over no reasoning, its highest level improves all six outcomes on three of four models and multiplies strict detection by 1.8-4.2, mostly through cleaner files, and green detection by 1.2-1.4. On files with a green test, coverage rises less than green detection on all four models, as does mutation score on three, partly because both started higher, though not detectably when only assertion failures count. At equal token cost, the lowest level beats extra non-reasoning samples on distinct bugs in 17 of 20 strict comparisons but only about half the green ones. With a different seed for each generation, temperature zero consistently repeated files for one of six models, and effort settings mean different things across vendors. Conclusions: For practitioners, reasoning pays off most when every test must pass. For researchers, coverage and mutation score can understate its effect. 

---
# TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG 

**Authors**: Wutong Zhang, Jiong Lou, Richard Liu, Sizhe Zhang, Hefeng Zhou, Kaixiang Wang, Celimuge Wu, Wei Zhao, Jie LI  

**Link**: [PDF](https://arxiv.org/pdf/2612.25259)  

**Abstract**: RAG systems often verify citations only after retrieval and shortlisting have selected which passages will be tested. A verifier calibrated on random passage--claim pairs is therefore applied to a different population: shortlisted pairs chosen by the retrieval policy. This makes support verification a post-selection inference problem. We introduce TRIDENT, a contract-scoped framework for post-selection evidence accountability. Safe-Cover emits structural-facet support certificates with query-level Bonferroni FWER control, or abstains when the logged contract cannot certify support. Pareto-Knapsack relaxes certification and uses the same frozen facet table as a token-efficient multi-hop QA selector. Across HotpotQA, 2Wiki, and MuSiQue, TRIDENT controls false certificates under deployed contracts, identifies higher-quality answer-linked slices when certificates are emitted, and improves the matched-budget multi-hop QA frontier. The accountable unit is therefore not a retrieved passage or generated citation, but a support claim calibrated under the policy that selected it. 

---
# AI-Powered Prevention and Early Intervention for Stress, Depression, and Anxiety: A Randomized Clinical Trial 

**Authors**: Julie Y. A. Cachia, Xuan Zhao, Wenxi Pu, Chi Liao, Merel Keijsers, Julian De Freitas, Rebecca Fortgang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25254)  

**Abstract**: Randomized evidence for purpose-built generative AI mental health support remains limited. In this preregistered trial, 1,137 unscreened university students were assigned to 6 weeks of a generative AI-powered mobile intervention ("Flourish") or care as usual. Across the full sample, Flourish produced more favorable trajectories for perceived stress (beta = -0.03, p = 0.010), depressive symptoms beta = -0.03, p= 0.006, and anxiety symptoms beta = -0.04, p = 0.001. Among participants with lower baseline symptoms, Flourish buffered deterioration; among those with elevated symptoms, improvements were larger with Flourish for depression (d = 1.03 vs 0.56) and anxiety (d = 0.91 vs 0.60), with meaningful improvement in 52.3% vs 31.7% and 50.6% vs 38.1%, respectively. Reduced perceived stress emerged as a potential pathway to symptom improvement. To our knowledge, this is the first trial supporting purpose-built, safety-first generative AI for mental health prevention and early intervention in an unscreened population. 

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
# Bias-Aware Joint Optimization of Task Processing and Synchronization in Task-Driven Cognitive Digital Twins 

**Authors**: An Li, Zhen Li, Haoran Gao, Jun Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.25250)  

**Abstract**: Cognitive digital twins (CDTs) support complex task execution by integrating semantic communication, digital twin (DT) state representation, knowledge retrieval, and contextual reasoning. In this paper, we study the joint optimization of task processing and synchronization between a physical twin (PT) and its DT in a task-driven CDT over an end-edge-cloud system. Each task is processed through semantic extraction and reconstruction, knowledge retrieval, and DT-aware candidate re-ranking, where the semantic extraction coefficient, retrieval intensity, and candidate-set size determine the quality-delay-energy tradeoff. Meanwhile, the inferred instruction is reused for DT state updating, so that task-processing reliability affects PT-DT bias evolution, while the accumulated bias and synchronization decisions influence subsequent task-processing quality. To characterize this coupling, we establish a reliability-driven PT-DT bias evolution model and derive a conservative lower bound on the conditional expected bias-aware inference-quality surrogate. We then formulate a long-term utility maximization problem that jointly optimizes task-processing and synchronization decisions under delay, quality, and long-term average energy constraints. To address the resulting mixed-integer, non-convex, and temporally coupled problem, we develop a Lyapunov-guided factorized policy-learning framework based on a queue-aware Markov decision process (QA-MDP), avoiding explicit enumeration of the complete joint action space. Simulations show that the proposed mechanism achieves a better quality-delay tradeoff than DT and exhaustive-retrieval human digital twin (HDT) baselines while approaching their quality under relaxed resource configurations. 

---
# Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems 

**Authors**: Yousef Attia, Jarosław A. Chudziak  

**Link**: [PDF](https://arxiv.org/pdf/2612.25242)  

**Abstract**: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four living Sunni schools of law and a millennium of catalogued, attributed disagreements, whose LLM-curated wiki mandates parallel per-school tracks on every page, populated by a four-stage ingest pipeline and queried by a five-agent deliberative multi-agent system. On a 30-item attribution-faithfulness probe, Mushawara produces cited, school-attributed answers for 73.3% of queries (95% CI [54%-88%]) versus 0% for both a raw-LLM and a RAG baseline drawing on the same underlying evidence. Where the wiki holds a relevant page, every answer is correct and attributed; where it does not, the system falls to chance, cleanly isolating corpus coverage as the binding constraint. Any cooperative information system in a domain where stakeholders share evidence but draw materially different conclusions benefits from per-stakeholder tracks in the shared knowledge base rather than routing logic constrained to anticipated query types. 

---
# From AI Reviewers to Evidence Assistants: Quantifying the Human-AI Responsibility Boundary in Peer Review 

**Authors**: Zhouyang Wang, Qiujie Xie, Minjun Zhu, Shichen Li, Shulin Huang, Han Cui, Yiran Ding, Panzhong Lu, Zhenhao Liu, Fuchen Shen, Junshu Pan, Dalv Yin, Ke Sun, Zhiyuan Ning, Yixuan Weng, Peifeng Li, Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25241)  

**Abstract**: The rapid growth of AI conference submissions is putting new pressure on peer review. AI reviewer systems are increasingly proposed as support, but prior work leaves unresolved what responsibility their outputs should carry when they can surface useful critiques yet remain risky as independent judgments. We frame this as a responsibility-boundary problem. Using 600 ICLR 2026 submissions, 2,231 human reviews, and 3,600 AI reviews, we operationalize this boundary through usable feedback, rating calibration, panel breadth, and grounded synthesis. AI can prepare critiques and organize evidence, while scoring, independent panel judgment, high-level synthesis, and final responsibility remain human-led. A GLM-5.2 validation on 100 NeurIPS 2022 papers with pre-ChatGPT reviews reproduces the workflow and calibration patterns. Motivated by this boundary, we develop Review Copilot, a workflow in which AI suggestions are inspected, edited, or rejected by human reviewers. In an initial controlled reviewer-in-the-loop study, Human+AI reviews improve actionability, evidence support, and professionalism relative to standalone baselines, while scores and recommendations remain human-authored. A user study of 275 reviewers across 411 papers further supports its practical usefulness. Together, these results support a review paradigm in which AI expands evidence-grounded critique while humans retain judgment, synthesis, and accountability. 

---
# Web Automatic Investigator (WAI): an Agentic Framework for Regulatory Multimodal Analysis of Web Contents 

**Authors**: Andrea Coletta, Miriam Corrado, Gabriele De Capoa, Oliver Giudice, Alessandro Maggi, Marco Mori, Anna Russo Russo, Valerio Signore  

**Link**: [PDF](https://arxiv.org/pdf/2612.25240)  

**Abstract**: The increasing adoption of Artificial Intelligence (AI) into Supervisory Technology (SupTech) has significantly transformed and accelerated many supervisory activities; yet, several tasks still require supervisors to manually inspect financial products and directly interact with financial institutions. Among these tasks, the assessment of institutional websites for regulatory compliance and usability remains largely manual, with supervisors navigating hundreds of websites using predefined regulatory checklists. Although data-driven solutions have been proposed for related SupTech applications, their applicability is limited by the dynamic and interactive nature of this in- spection process, and by the heterogeneity of institutional websites. To address this gap, we introduce the Web Automatic Investigator (WAI), an agentic AI framework developed at the Central Bank of Italy that autonomously navigates, extracts information, and analyzes institutional websites in accordance with a supervisory checklist. Our approach consists of two main stages: first, the system navigates the target website to extract all available informa- tion and build a global representation; then, a set of agentic pipelines analyzes the extracted data and dynamically interacts with the website to address all items of the checklist. Empirical results, validated through end-user testing, show that our framework effectively supports supervisors by providing accurate quantitative compliance indica- tors and qualitative evidence (e.g., screenshots), thereby significantly speeding-up the compliance assessment of institutional websites. 

---
# Design of Hybrid Wind Turbine with Embedded Mechanical Storage providing Dispatch Capability 

**Authors**: Rui Li, Qinran Hu, Jie Cheng, Xinyu Chen, Shengwei Mei, Jiajun Lyv, Michael McElroy  

**Link**: [PDF](https://arxiv.org/pdf/2612.25236)  

**Abstract**: Wind power is one of the lowest cost, fastest growing options to reduce CO2 emissions globally. Variability is the major barrier for its comprehensive replacement of fossil alternatives. Despite intensive efforts, battery storage remains expensive as a means to mitigate the variability. Here, we propose a novel hybrid wind turbine design with several mechanical transmission and mechanical storage add-ons. The modified system is capable of capturing kinetic energy otherwise wasted at high wind speed, releasing it at lower wind speed. It provides for higher efficiency, enabling in addition critical dispatch capabilities missing with conventional systems. Tested based on real-world data, we show that the reconfigured design can increase energy yields by ~20% for wind-rich areas in both the US and China, enhance revenue by 25%-100% for different US power markets, while realizing a 63% reduction in capacity required to accomodate a specific CO2 reduction target for wind-rich regions in China. 

---
# Generative pretraining and measurement calibration for recovery of electroencephalographic contrasts 

**Authors**: Xiao Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.25230)  

**Abstract**: Partially observed electroencephalography (EEG) trials contain measurements that can improve comparisons of brain responses across experimental conditions. Recovering this information requires a link between waveform reconstruction and the contrast an experiment is designed to measure. We present observation-anchored reconstruction, which adapts a generatively pretrained EEG encoder and decoder to predict trial-specific waveform corrections from visible measurements. The corrections preserve the recording's original sampling and amplitude scales. Prediction errors in complete trials calibrate condition contrasts and quantify their uncertainty; adjusting missing samples makes the completed EEG reproduce these estimates while preserving observed values. In two prespecified evaluations with temporal gaps imposed on preprocessed affective-picture and facial-emotion recordings, primary contrast error decreased in every participant. Relative to equally calibrated strong controls, contrast-waveform root-mean-square error decreased by 6.57% in ten participants, and expected squared contrast error decreased by approximately 7% in a separate 23-participant experiment. Component replacements linked the gain to pretraining and the current trial, while residual covariance explained the improvement in contrast precision. Nominal 95% amplitude intervals achieved 94.96% coverage in the facial-emotion experiment. A control-variate formulation retained 85.22% of the predictive gain with 34.93% less processing time. Observation-anchored reconstruction allows partially observed trials to improve condition comparisons, with completed signals that preserve measurements and reproduce calibrated experimental estimates. 

---
# Wenbo: Scaling Agent Reasoning via Dynamic DAG Scheduling 

**Authors**: Feiyang Chen, Junqing Yang, Wentao Zhang, Zheng Wang, Li Pan, Jianhua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25224)  

**Abstract**: Large-scale LLM agent serving suffers from resource fragmentation because existing systems assign each task a fixed bundle of GPU and CPU resources. We present Wenbo, a DAG-centric execution system that builds executable DAGs from agent reasoning graphs and dynamically schedules their computation nodes across shared GPUs and CPUs through a Director, Scheduler, and this http URL theoretical analysis shows that the potential speedup depends on the balance between resource availability and workload demands For example, with one GPU and 1,024 CPUs, the potential speedup can reach 1,024x. We also introduce ARGB, an agent reasoning graph benchmark comprising real-world workloads (ARGB-R) and configurable synthetic workloads (ARGB-S). Experiments show that Wenbo achieves 2-4x higher throughput than the state-of-the-art method Flash-Searcher on real-world workloads, with even much larger gains on synthetic workloads. Our code is available at this https URL. 

---
# Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools 

**Authors**: Nico Pelleriti, Konrad Plato, Max Zimmer, Sebastian Pokutta  

**Link**: [PDF](https://arxiv.org/pdf/2612.25223)  

**Abstract**: We introduce $\textsc{Zero}$, a new framework for programming long-horizon mathematical research. $\textsc{Zero}$ represents research procedures as executable workflows. A meta-agent constructs and revises these workflows, while a runtime executes them across agents and mathematical tools. Researchers can start from a problem, provide procedural knowledge, or augment an existing research system. $\textsc{Zero}$ lifts an existing system's workflow into its executable representation, where the different stages can be modified, reassigned to different resources, or extended with new capabilities. Across four studies, $\textsc{Zero}$ (i) proves optimality of a previously open discrete-packing instance and finds novel constructions for more than 15 related variants; (ii) improves the state of the art for the five-color almost-coloring problem of the plane, lowering the removed fraction from the previous state-of-the-art value of 3.74 % to below 3.5 %, with the construction validated by exact-arithmetic geometric checks; (iii) resolves two open questions in Lagrangian relaxation; and (iv) extends existing research harnesses with formal verification and open-solver backends. Together, these results suggest a shift from programming individual mathematical agents to programming the mathematical research process itself. 

---
# fMRI Emotion Recognition 

**Authors**: Feng Liu, Bingyu Nan, Junhan Gu, Yijun Ge, Xiaolan Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25214)  

**Abstract**: Previous studies have shown that observing facial expressions can trigger automatic mimicry and corresponding emotional neural responses. However, it remains unclear whether the emotion-related responses can be reliably decoded from the human cortex and independently validated using neural encoding methods that predict voxel-level brain responses from visual features. To address this question, we propose an integrated decoding-encoding framework for voxel-level emotion prediction. First, we apply four machine learning classifiers, including support vector machines, decision trees, random forests, and multilayer perceptrons, to decode emotions from facial-expression trials in the Natural Scenes Dataset (NSD). We then identify key regions of interest (ROIs) whose emotion decoding performance is significantly above chance. Within these significant ROIs, we construct voxel-level encoding models using the CLIP-derived visual features to verify whether the encoded emotional facial information aligns with the decoding results. The results indicate that some classifiers achieve decoding performance significantly above chance, and the identified significant ROIs demonstrate reliable voxel-level encoding performance for emotional-face stimuli. Furthermore, to quantitatively validate the predictive accuracy of the framework, we compare the brain responses predicted by the encoding models for emotional-face stimuli with observed fMRI activation patterns. The results show a high degree of consistency between the predicted and observed responses, supporting the presence of emotion-specific representations in the visual cortex. Together, our findings demonstrate that viewing emotional faces elicits category-specific neural representations in the human visual cortex, providing neural evidence consistent with the mimicry hypothesis. Our code will be made publicly available on GitHub. 

---
# AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels? 

**Authors**: Zixiao Huang, Jiehao Wu, Chuyun Shen, Wenhao Li, Huiting Shen, Junjie Sheng, Congliang Chen, Tian Ding, Ruoyu Sun, Xiangfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25206)  

**Abstract**: Production kernel optimization aims to improve an existing implementation while preserving its interfaces and tested behavior and controlling performance regressions across workloads. Evaluating coding agents in this setting requires a shared starting implementation and a case-aware acceptance rule. We introduce AscendArena, a repository-level optimization benchmark of 101 vendor-maintained AscendC operators from the official CANN libraries, spanning eight categories. Agents edit implementation and necessary build files; frozen references, bindings, and cases support staged correctness checks and profiling on Ascend 910B hardware. A patch that passes the correctness checks achieves robust success when aggregate speedup exceeds 1.05 and every profiled case has speedup at least 0.95. Across six model-harness configurations, robust successes range from 12 to 50 operators. Their combined coverage is 59, with five operators succeeding under all six configurations. The higher-scoring harness differs between the two shared models. Of 191 aggregate-gain results, 16 breach the per-case regression floor. AscendArena connects repository-level code changes to correctness, aggregate speedup, and per-case performance, providing a common evaluation resource for NPU optimization agents. 

---
# AI in IR: Replicating International Relations Experiments on Large Language Models 

**Authors**: Maxim Chupilkin  

**Link**: [PDF](https://arxiv.org/pdf/2612.25204)  

**Abstract**: Researchers and foreign-policy practitioners increasingly use large language models. How do these models think about international politics? I address this question by administering six questions from a Teaching, Research, and International Policy (TRIP) survey and seven experiments adapted from classic IR literature to ten models from ten developers. The survey places all ten models on the status-quo and institutionalist sides. In six of the seven experiments, a majority of models change their binary choices in the direction found among human respondents. All ten respond to alliance commitments and casualty risks, while audience costs appear in only 3 models. 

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
# Towards Model-Ready AI for Apple Shelf-Life Estimation: A Fruit-Proximal Sensing Framework 

**Authors**: Pascal Nsunba, Jean Frederic Isingizwe Nturambirwe, Clement Nyirenda  

**Link**: [PDF](https://arxiv.org/pdf/2612.25199)  

**Abstract**: Reliable apple shelf life prediction using AI requires exposure histories linked to defined biological outcomes. This paper presents a functional, three-dimensional printed smart apple and a framework for preparing fruit-proximal measurements for predictive evaluation. The device integrates environmental and inertial sensors, timestamped local data storage, and intermittent data transfer. During a farm-to-packhouse trial, the device recorded 470 BME280, 468 BME680, and 466 inertial observations over approximately 79 minutes, with no observation gaps exceeding 60 seconds. Cold-storage analyses include a 10.8-hour cooling segment from Device 1, a continuous 24.8-hour record from Pi1, and a duty-cycled 15.1-hour record from Pi2, with observed-interval coverage of 27.3% to 27.5%. These records characterise data acquisition performance and channel-specific environmental responses. A six-point model-readiness framework defines requirements for outcome specification, exposure linkage, temporal integrity, independent experimental units, technical data quality, and group-level validation. Firmness is identified as the quantitative endpoint for the proposed remaining shelf-life prediction workflow, subject to cultivar-specific and protocol-specific acceptance criteria. The primary empirical contribution is evidence of device deployment and data quality, while predictive evaluation against biological outcomes remains future work. The framework provides a reproducible pathway from field sensing to grouped comparisons with static and temperature-only baselines. 

---
# SIRCL: Systematic Prompt Design for Single-Inference Root Cause Localization in Microservices 

**Authors**: Yifang Tian, Yiran Li, Ruiwu Liu, Yifeng He, Hans-Arno Jacobsen  

**Link**: [PDF](https://arxiv.org/pdf/2612.25183)  

**Abstract**: Root cause localization (RCL), which pinpoints the faulty service during a microservice incident, is a central AIOps task that must be accurate, fast, and inexpensive enough to run routinely at scale. Recent LLM-based RCL methods often rely on multi-turn agentic workflows that drive a model through tool use and intermediate analysis; these workflows can be effective, but require many calls and large token budgets per incident. Fine-tuned methods instead require labeled incidents and model-training overhead. We ask how far a single inference with a frozen language model can go when the prompt itself is systematically designed. We present SIRCL, a prompt-design framework for single-inference RCL that compiles heterogeneous telemetry into one prompt for one frozen-model call. SIRCL casts prompt construction as a search over five decisions governing both telemetry evidence and reasoning instructions, and fixes each decision through a sequential selection protocol with paired significance tests. On four held-out test sets, Qwen3.5-9B, an open-weight 9B model, reaches 0.596 MRR with the selected SIRCL design, exceeding the strongest external baseline by +0.129 while consuming far fewer tokens than agentic pipelines. The fixed design transfers across seven LLM backbones, and a per-decision analysis shows what evidence the prompt should contain and how that evidence should be shaped. 

---
# FirmSafeEval: A Framework for Inconsistency Reporting in Multilingual Safety Evaluations 

**Authors**: Krishnapriya Vishnubhotla, Gabriel Bernier-Colborne, Hillary Dawkins, Sowmya Vajjala, Maryam Molamohammadi, Marzieh Fadaee, Isar Nejadgholi  

**Link**: [PDF](https://arxiv.org/pdf/2612.25178)  

**Abstract**: The design of increasingly capable generative AI models brings with it challenges in ensuring their safety and reliability across global use. Several studies have shown that the language of interaction disproportionately affects the utility and safety of models. We review recent literature documenting safety inconsistencies across languages, and find gaps in how the field defines and measures them. We propose FirmSafeEval, a framework that standardizes the goals and out- comes of the measurement process for cross-lingual safety inconsistency. We formalize the measurement objective as quantifying the extent to which language drives variation of safety behaviour. We build on this to characterize the distinct sources of behavioural inconsistency in models, the ways in which safety behaviours can fail, and the properties a reliable measure of cross-lingual inconsistency should satisfy. Our framing unifies disparate threads of multilingual safety research, and enables the design of evaluation methodologies that are reliable, comparable, and of meaningful utility to the AI Safety community. 

---
# Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible 

**Authors**: Soomin Kim, Eun-Ji Paeng, Seung-Sup Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.25166)  

**Abstract**: This study aimed to quantitatively examine whether and to what extent persona-prompted large language models (LLMs) can represent minority identities and simulate the life experiences of a human population, including adverse childhood experiences, recent life events, and health-related conditions.
We provided four LLMs (Llama 3.3 70B Instruct, GPT-6 Astra, Claude Opus 5, and Gemini 3.8 Flash) with persona information, comprising sociodemographic attributes and unstructured narratives, drawn from the Nemotron-Personas-Korea (NPK) dataset. We then asked 31 questions, mostly adopted from national surveys of South Korea. From 1 million NPK personas, 10,000 were randomly sampled for the primary model, Llama 3.3, and a subset of 1,000 was used for the other three models. LLM-generated responses were compared (1) with the Census for the representation of minority groups, and (2) with nationally representative datasets for life experiences and health conditions using sex- and age-standardized prevalence ratios.
Among the synthetic Korean samples generated by all four models, zero entity identified as having a registered disability, as having an immigration background, or as lesbian, gay, bisexual, or transgender. LLMs also produced a comparatively positive portrayal across adverse childhood experiences (e.g., parental divorce), recent life events (e.g., intimate partner violence), and health indicators (e.g., hypertension, depressive symptoms, current smoking).
Persona-prompted LLMs rendered minority identities invisible and undercounted social suffering and adverse health conditions. This structural bias can be explained at two stages: how the persona dataset was produced, and how the model algorithms were designed and trained. Its potential harms need to be further investigated before LLMs are more widely applied, particularly in human-targeted research and policy-making. 

---
