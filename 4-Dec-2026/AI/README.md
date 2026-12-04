# FireAnt: Efficient on-device agentic phone control 

**Authors**: Amir Jalalirad, Tribhuvanesh Orekondy, Aleix Torres-Camps, Alex Batlle Casellas, Aleksandr Ermolov, Arnau Padres Masdemont, Motasem Alfarra, Dharmesh Tailor, Corrado Rainone, Davide Belli, Suparna S Nair, Christos Louizos, Jordi Ros-Giralt, Ork de Rooij, Arash Behboodi, Bence Major  

**Link**: [PDF](https://arxiv.org/pdf/2612.06285)  

**Abstract**: Most work on autonomous phone control treats efficiency as a question of agent design alone: shrink or speed up the policy while leaving the environment it acts in - almost always a real, GUI-first application, driven through screenshots and a vision-language backbone - untouched. This default is not incidental: public benchmarks that control include the controlling of real apps don't offer workarounds when those apps only expose GUI as interfacing option. As a result, the strongest available agents for that interface are large vision-language models (LVMs). Attempts at increasing system efficiency start from LVMs as starting point, rather than as a property of the system as a whole. We argue efficiency is instead an end-to-end property of the environment and the agent together, and should be designed for jointly from the outset. We instantiate this view with an API-first framework for agentic phone control, called FireAnt: target applications are mocked as lightweight FastAPI servers rather than full GUI stacks, giving a cheap, scalable substrate for data generation and training; the agent plans and acts exclusively over these structured APIs, never over pixels; and a Portable Action Layer reconciles the interface differences between this mocked training-time environment and the real, on-device target environment, so the same policy deploys to either without retraining. Our harness is also flexible and enables different common agentic functionalities (like context management or safety). Training with the mock environments and the Portable Action Layer, the resulting policy Pareto-dominates the GUI-grounded and frontier general-purpose baselines in success rate versus efficiency on both MobileWorld and MobileGym++, and we show it enables efficient control of real phone applications under the memory and latency constraints of on-device deployment. 

---
# GLANCE: Global-Local Alignment of Neural and Contextual Embeddings for Brain-Language Sentence Retrieval 

**Authors**: Mehrnaz Asadi, Parsa Razmara, Saba A. Farahani, S. Alireza Seyyed Mousavi, Hung Cao, Amir M. Rahmani, Terence D. Sanger  

**Link**: [PDF](https://arxiv.org/pdf/2612.06225)  

**Abstract**: Identifying heard language from neural activity requires models that align distributed, time-varying brain signals with linguistic representations. We introduce GLANCE (Global-Local Alignment of Neural and Contextual Embeddings), a framework for sentence retrieval from stereo-electroencephalography (sEEG) recorded during naturalistic movie viewing. GLANCE combines recurrent temporal encoding and spatial attention with complementary global and local matching pathways. The global pathway aligns a neural sentence representation with candidate sentence embeddings, while the local pathway compares time-resolved neural features with contextual candidate-word embeddings, without requiring word-onset supervision or a fixed word-to-time alignment. Training combines a multi-positive contrastive objective that accounts for repeated transcripts, lightweight adaptation of frozen text features, and paired full and partially masked neural views. We evaluate GLANCE on 13 recordings from four Brain Treebank participants using temporally blocked splits. Under 100-way within-movie retrieval, GLANCE achieves subject-averaged Recall@10 of 15.13% with standard candidates and 14.20% with duration-matched candidates. Mean Recall@10 exceeds the 10% random-ranking reference in all 13 recordings under both protocols. These findings support global-local embedding alignment for retrieving heard sentences from intracranial activity during naturalistic movie viewing. 

---
# A Mixed-Integer Optimization Approach for Finite 2D Tiling Problems 

**Authors**: Yossi Daniel, Hillel Kugler  

**Link**: [PDF](https://arxiv.org/pdf/2612.06175)  

**Abstract**: Two-dimensional (2D) polygonal tiling presents challenging optimization tasks due to the combinatorial explosion of valid arrangements. We introduce a mixed-integer second-order cone programming (MI-SOCP) framework that maps the continuous search space to a discrete lattice grid, producing initial approximate solutions with grid-restricted translations. A final Fine-Tuning Optimization (FTO) stage then refines these discrete translations into continuous coordinates. To ensure computational tractability over large variable spaces, an efficient geometric preprocessing pipeline prunes symmetric and redundant topological states prior to optimization. Experiments on benchmark Tangram puzzles demonstrate that this approach efficiently yields high-quality approximate solutions, which are subsequently refined into continuous-coordinate configurations that satisfy a strict numerical geometric criterion. Our method can be generalized to 3D and other 2D tiling problems, with potential applications to DNA computing, to packing structures for advanced manufacturing and to spatial optimization. 

---
# Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests 

**Authors**: Zainb Maged Arafa Zahran, Fatma Yousuf Mohamed Abu Al Wafa, Wafaa Mohamed Elsayed Ahmed, Mostafa Mohamed Mostafa Mohamed Elsayed, Timofey Sanko, Yuan Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.06172)  

**Abstract**: AI coding agents now open millions of pull requests (PRs) on GitHub, and their descriptions often contain emoji. If each agent uses emoji in its own way, emoji could act as a fingerprint that reveals which agent wrote a PR. However, many of these emoji come from templates: footers, title prefixes and other text that the tool or its configuration adds to many PRs, rather than text the agent writes for that PR. A fingerprint built on templates would reflect the tool's signature, not the agent's style. We examine this distinction on AIDev, a corpus of 7.69M PRs from six AI coding agents, using a strict detector of Unicode emoji and GitHub shortcodes (ASCII emoticons excluded) and a frequency-based filter that separates template text from composed text. Of all PRs, 41% contain an emoji, but only 8.4% still do once templates are removed: about four in five emoji-bearing PRs contain template emoji only. Title templates matter most for Google's Jules, whose titles often open with a fixed emoji persona prefix. The emoji that agents do compose still differ across agents in density, position and range, and on their own identify the agent well above chance in repositories unseen during training (macro-F1 0.62 vs. 0.17 for chance). The emoji fingerprint of AI coding agents is therefore mostly signature, but an agent-specific style remains. Studies that use PR text to describe or identify agents should remove templates first, since templates inflate the differences between agents. 

---
# Waiting for Gödel: Do Self-Improving Agents Improve at Improving? 

**Authors**: Anja Surina, Thomas Foster, Louis Kirsch, Edward Hughes  

**Link**: [PDF](https://arxiv.org/pdf/2612.06167)  

**Abstract**: Recursive self-improvement (RSI) is a feedback loop in which improvements to a system also make it better at producing further improvements. As AI models contribute to the research and engineering behind their successors, measuring the strength of this feedback becomes increasingly important. Attempting to detect RSI by looking for accelerating benchmark performance can be misleading - benchmark improvements do not necessarily isolate changes in a system's ability to produce further improvements. We distinguish two roles of a self-improving agent: the editor making a modification and the target being modified. By comparing initial and self-modified agents as editors of the same targets, we can quantify a model's capability to recursively self-improve. We apply our evaluation method to the self-modification of agent harnesses across five models and three benchmarks. Our results show that self-modification improves validation task performance across all models, but evolved editors do not consistently produce better edits than their initial counterparts, even with explicit selection for editor advantage. They do, however, generate fewer tokens per edit. We revisit apparently conflicting evidence from prior work and find that a simple prompt change substantially narrows the reported advantage of evolved editors. By isolating changes in improving ability, our methodology can inform efforts to understand and steer recursive self-improvement. 

---
# MedLean: A Modest Step Toward Reviving Formal Medical Verification as a Safety World Model in the Era of MLLMs 

**Authors**: Zhihao Tang, Chao Li, Jun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06157)  

**Abstract**: Formal medical verification encodes clinical guidelines into mathematical logic to audit care plans, yet traditional tools stalled under heavy coding burdens, manual record extraction, and opaque outputs. Conversely, multimodal and large language models (MLLMs and LLMs) excel at clinical text processing but still release contraindicated therapies under missing tests and omit mandatory clinical duties. We investigate whether formal medical verification can be revived alongside MLLMs as their interactive safety world model. Focusing on oncology, we introduce MedLean, a two-stage Lean 4 framework comprising an offline compiler and Z3 full-space auditor (MedLean-Compiler) over four NCCN and CSCO guidelines (1,861 executable rules) and an online verification kernel proved across 23 machine-checked theorems (MedLean-Verifier). Static auditing uncovers 362 binary negative-default leaks alongside genuine published-guideline contradictions. Across 428 multi-cancer cases with DeepSeek-V4.1-Flash and GPT-6.2-Astra, MedLean drives high-risk releases to 0% and lifts whole-plan certification to 98.4% and 100%. Binary rule engines actively degrade mandatory-duty completion below unverified LLMs, and safety-first models achieve full base certification partly through conservative omission unless paired with consultation-target accountability. 

---
# USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education 

**Authors**: Nathan Elger, Jun Zhou, Ben Torkian, Adam Frederiksen, Myk Milligan, Bob Doran, David Reddy, Beth Woods, Harry Jenkins, Chris Drake, Austin Blackwell, Paul Sagona  

**Link**: [PDF](https://arxiv.org/pdf/2612.06141)  

**Abstract**: Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.
On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success from 93.9% to 99.0% on knowledge-covered SciQ questions and from 14.6% to 53.1% on recent institutional-document questions under provisional AI-assisted grading. Both evaluated multimodal models correctly answer all 360 controlled synthetic visual questions and appropriately abstain when visual evidence is unavailable and abstention is permitted. A local vLLM benchmark demonstrates a 16.8-fold increase in output-token throughput across concurrency limits of 1--64, accompanied by increased first-token latency. This backend-only test excludes gateway overhead.
These results characterize the capabilities and limitations of shared university AI infrastructure and highlight workload-dependent trade-offs among correctness, response coverage, retrieval effectiveness, and inference efficiency. The study provides an empirical foundation for institutional AI service deployment and future capacity planning. 

---
# StageGate-RSI: Stage-Decoupled Attribution and Statistically Gated Recursive Self-Improvement for Agentic Vulnerability Discovery 

**Authors**: Jingyang Lu, Jingwei Zhang, Jialin Yu, Ting Liu, Huang Xia, Ke Huang, Paul Zhou, Shawn Yang, Yang Chen, Huayi Li, Yulong Zhang, Zhixian Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06134)  

**Abstract**: Autonomous vulnerability discovery agents powered by large language models (LLMs) hold promise for auditing production codebases, yet enabling them to recursively self-improve (RSI) from their own execution trajectories faces three obstacles: (i) historical benchmark contamination that leaks ground-truth labels or inverts pre/post-fix polarity; (ii) a post-fix specificity collapse, where end-to-end agents achieve high pre-fix recall (74.84%-76.96%) but near-random post-fix specificity (39.22%-43.12%); and (iii) high-variance stochastic optimization, where a 14%-15% per-sample trajectory flip rate causes naive reflective evolution to overfit validation noise or trade recall for specificity. We introduce StageGate-RSI, a framework for evaluating and recursively self-improving such agents. First, we construct two zero-leakage paired benchmarks (PairVuln-Multi, 203 commit pairs; PairVuln-Single, 1,241 commit pairs) via a five-stage automated curation pipeline. Second, we decouple Stage-1 hypothesis generation from Stage-2 agentic verification using Teacher-Forced Hypothesis Cards. Third, we design a seven-slot RSI outer loop featuring four-quadrant contrastive pair reflection and a pre-registered multi-gate statistical defense protocol. Stage-decoupled attribution reveals that 56.9% of end-to-end post-fix false positives on PairVuln-Single stem from Stage-1 post-fix topic shift; pre-fix hypothesis forcing lifts post-fix specificity by 32.36 percentage points to 75.48% and paired accuracy by 14.25 points to 73.23%. Under location-only cards, about 70% of Stage-2 post-fix false alarms pivot to unrelated secondary code smells. Finally, our gated RSI outer loop neutralizes the Winner's Curse and threshold shifts, achieving a confirmed 2.26 percentage point search gain and a 1.83 point held-out validation gain (6.67 points specificity) via section-bounded base rubric evolution. 

---
# S$^2$Mem: From Sparse Cues to Decision-Relevant Memory in Vision-Language-Action Models 

**Authors**: Jiahang Bai, Leyang Wang, Zixuan Huang, Wenxuan Guo, Xutao Sun, Kaixi Ying, Xiaowen Qin, Ze Chen, Erjin Zhou, Yixing Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06133)  

**Abstract**: Memory-augmented Vision-Language-Action (VLA) models hold strong promise for long-horizon robotic manipulation, yet their effectiveness remains limited by dual sparsity: (1) decisive visual cues are fleeting during execution, and (2) most demonstrated actions are predictable from the current view alone, causing standard action fine-tuning to erode historical readout and action reliance. To tackle this dual-sparsity challenge, we propose S$^2$Mem, a memory framework that enables VLA policies to retain, interpret, and actively act upon past visual evidence. Specifically, S$^2$Mem addresses this challenge through three key designs: (1) Multi-Scale Event Memory, which combines a recent visual window, discrete cosine transform (DCT)-encoded proprioceptive history, and a dynamic keyframe bank to retain critical frames at eviction using visual cues and retrospective motion; (2) Representation-Preserving Adaptation, which constrains Vision-Language Model (VLM) updates via Low-Rank Adaptation (LoRA) while fully adapting the action expert to preserve historical readout without auxiliary visual question answering (VQA) or subtask text supervision; and (3) Masked Past-Event Reconstruction, which trains memory queries to recover frozen DINOv2 features of masked historical events to compensate for sparse action supervision. Among the compared methods, S$^2$Mem achieves state-of-the-art performance, with success rates of 96.3% on RoboTwin-MeM, where it outperforms EventVLA by 21.1 percentage points (pp), as well as 85.3% on RMBench (+17.5 pp) and 80.9% across seven real-world settings on two bimanual platforms (+41.4 pp). Furthermore, counterfactual visual-history interventions yield 92.0% target-switch accuracy, confirming closed-loop reliance on past visual evidence. 

---
# HealthOpsBench: Administrative Work in Outpatient Neurology 

**Authors**: Umang Malik, Sohil Bhagat, Mayank Kumar, Shuvi Shrivastava, Suhana Bedi, Aditya Narayan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06078)  

**Abstract**: Agent benchmarks in healthcare have focused largely on clinical work, yet much of what lets a practice treat and bill its patients is administrative. We introduce HealthOpsBench, 40 administrative tasks from US outpatient neurology built from de-identified records of real practices: 6 prior authorizations by fax, 13 by payer portal, 12 claim decisions and 9 referral intakes. To finish a task, an agent must find and reconcile evidence across visit notes, administrative notes, scanned documents and billing history, then deliver the output the next person needs, such as a payer form ready for submission or a justified decision to file or hold a claim. Agents work through a file system, a FHIR-compatible server, and a simulated EHR and payer portal that they operate by computer use. Six frontier models each made three attempts on every task. Gemini 4 Neon had the highest combined completion rate (46.7%), followed by Claude Opus 5.5 (42.1%), but no model led everywhere: Neon was strongest at finding the evidence that matters, Opus at resolving conflicting records and GPT-6.2 Astra on the tasks that require computer use. In an ablation that replaces the EHR screens with API access to the same charts, the models weakest at computer use improved the most, but other failures remained and the best completion rate on these tasks reached 56%. 

---
# Scaling Neural Network Verification with Distributed $αβ$-CROWN 

**Authors**: Lei Huang, Yifei Li, Xuanle Li, Raghav Chandrasekar, Robert Bates, Xiangru Zhong, Linshu Yang, Ketan Bhardwaj, Huan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06067)  

**Abstract**: Neural network verification provides formal guarantees on model behavior, yet hard verification problems still take hours to days because state-of-the-art verifiers cannot make effective use of the many GPUs available today. The core components in neural network verifiers, including bound propagation and branch-and-bound, are challenging for scaling: bound propagation produces linear bounds far larger than the network itself, and branch-and-bound explores a search tree that is unpredictable and revealed only at runtime. We present Distributed $\alpha\beta$-CROWN, which parallelizes bound propagation across GPUs by bounding objectives, keeps the memory of $\alpha$-CROWN's slope optimization bounded across its dependent bound passes, and scales branch-and-bound with a global search frontier that decouples the order of domains from their data. On 32 NVIDIA B200 GPUs, Distributed $\alpha\beta$-CROWN certifies Lyapunov neural controllers about $30\times$ faster, reducing verification time from up to two days to 90 minutes, and accelerates CROWN bound computation on VGGNet by about $27\times$. With eight GPUs, parallel $\alpha$-CROWN certifies five new VGGNet robustness properties on which $\alpha$-CROWN runs out of memory on one GPU. On 24 L40S GPUs, parallel CROWN accelerates bound computation on a 450M-parameter vision-language-action model by $20\times$, certifying that the actions of SmolVLA stay within $2\times10^{-3}$ of their nominal values under $\ell_\infty$ perturbations of radius $10^{-4}$ to the robot state. 

---
# EVA-Reason: Learning Adaptive Evidence Acquisition for Neuroimaging Reasoning 

**Authors**: Mohammad H. Abbasi, Gustavo Chau Loo Kung, Ehsan Adeli  

**Link**: [PDF](https://arxiv.org/pdf/2612.06066)  

**Abstract**: Strong multimodal models often struggle to answer difficult neuroimaging questions directly from MRI. We show that these failures are not simply explained by a lack of predictive signal: on the same controlled task, an end-to-end CNN reaches 0.962 balanced accuracy and a Qwen2.5-VL post-projector linear probe reaches 0.897, while direct generation is at chance (0.333) and rises only to 0.743 after language-side fine-tuning. We then evaluate nine frontier and open-weight multimodal models with and without quantitative measurement tools. On the hardest questions (L3), Tool-OFF accuracy ranges from 36.4% to 56.4%; four frontier models improve significantly with tools, reaching 75.6% to 80.0%, while other models improve little or degrade, showing that tool access alone is insufficient. We introduce EVA-Reason, a framework for learning adaptive evidence acquisition in neuroimaging. We construct multi-step evidence-seeking trajectories using Claude Sonnet 4.6 and Gemini 2.5 Pro and use them to fine-tune a 3B VLM. On held-out questions drawn from NeuroQA, under normalized exact-match scoring, EVA-Reason achieves 96.4% overall accuracy and 89.3% L3 accuracy. A matched static control supplied upfront with a prespecified relevant-evidence set reaches 94.6/88.9%; EVA-Reason reaches the same L3 accuracy without any prespecified mapping, exceeds a trained one-shot selector by 6.7 L3 points, and transfers without retraining to question forms absent from training (71.3% vs. 39.6% for answer-only supervision). Under zero-shot exact match, EVA-Reason reaches 89.3% L3 versus 80.0/79.6/79.1% for Sonnet 5/Gemini 2.5 Pro/GPT-5.5; with three demonstrations and option-prefix scoring, the gaps to Sonnet 5 and GPT-5.5 are not significant. EVA-Reason requires no frontier-model calls at inference and runs locally on a single GPU. 

---
# Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs 

**Authors**: Harel Mendelman, Shaked Brody, Roi Ronen, Tsachi Blau, Niv Nayman, Shai Mazor, Ronen Talmon, Shahar Tsiper, Alona Golts  

**Link**: [PDF](https://arxiv.org/pdf/2612.06029)  

**Abstract**: Masked Diffusion LLMs can accelerate language generation through parallel decoding, but unmasking incompatible token combinations can degrade quality. Recent attention-based dependency-aware samplers construct a graph where the masked positions are nodes and the edges correspond to direct attention map weights. Though achieving impressive acceleration, these consider only direct or single-hop relations in the graph, disregarding multi-hop connectivity. We introduce GRID -- Graph Resistance Independent Decoding -- a training-free sampler that replaces the direct-edge coupling score with effective resistance, a parameter-free connectivity measure that aggregates both direct and indirect routes between masked positions. To analyze how samplers perform on complex multi-hop graph structures, we introduce Dep-Bench, a controlled benchmark with five datasets spanning four graph structures and known dependencies at varying depths. On Dep-Bench, GRID's advantage over direct-edge methods grows consistently with depth. On ParallelBench, a public benchmark focused on parallel decoding, GRID achieves up to 2x decoding-step speedup over the fastest competing sampler, for a given quality threshold of 95% of the category-level top-1 score. Finally, across 16 leading model and LLM reasoning benchmark combinations, GRID achieves 3-10x speedup over top-1 decoding and 7-11% improvement over the fastest competing sampler, at comparable accuracy. The combined results validate that multi-hop connectivity is a valuable and underutilized signal for dependency-aware parallel decoding. 

---
# A Two-Stage LLM-Driven Generalized Framework for Joint Order-Rack Optimization in RMFS 

**Authors**: Hao Chen, Jiayuan Li, Jiyu Yao, Xiang Shi, Fang Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.06025)  

**Abstract**: In Robotic Mobile Fulfillment Systems (RMFS), joint optimization of order assignment and rack selection (JOARS) is critical to picking efficiency. However, dynamic order volumes and workstation capacities give rise to distinct picking demand scenarios, while most existing methods are designed for a specific scenario and lack generalizability. To address this limitation, this paper proposes a two-stage LLM-driven generalized framework for JOARS. The first stage adaptively generates initial assignment solutions for both full-orders and partial-orders assignment scenarios through an agentic reasoning process. The second stage deterministically verifies candidate solutions, attempts LLM-based repair when violations are detected, and improves only verified solutions. Experiments on 50 test cases grouped into 10 configurations across two scenarios show that every final output passed deterministic verification. 

---
# CADAgentBench: Benchmarking LLM Agents on End-to-End Mechanical Engineering Workflows 

**Authors**: Jiale Liu, Guanguan Ke, Shaokun Zhang, Xinchen Zhang, Huazheng Wang, Qingyun Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06015)  

**Abstract**: Large language model (LLM) agents show strong promise for automating mechanical part development, from reading drawings and standards to computer-aided design and physics simulation. However, existing benchmarks remain fragmented, mostly testing single-turn shape generation without structural physics or relying on model-based judges. We introduce CADAgentBench, an agentic benchmark for end-to-end mechanical engineering workflows across closed-ended reconstruction and open-ended structural design optimization. Each task provides an interactive sandbox with 3D rendering and an in-loop solver, while an isolated rule-based verifier grades true-scale geometry and unseen load checks. We ground 200 public tasks in real industrial parts and published standards, perturbing dimensions to limit reliance on prior knowledge and verifying task solvability. We benchmark 11 frontier LLM agents, finding that the strongest achieves 75.0% overall and different model families lead two different tracks. Trajectory analysis further reveals that dense drawings remain hard despite 3D rendering, whereas design agents overfit in-loop checks and fail the final judge. These findings provide practical guidance for the broader research community. 

---
# Cheap Date? Measuring The Cost of Agentic AI Romance Scam 

**Authors**: John Francis, Jonathan Bright, John D Gallacher  

**Link**: [PDF](https://arxiv.org/pdf/2612.06014)  

**Abstract**: AI agents are increasingly capable of executing sophisticated social engineering attacks. But given the costs of running these frontier AI models, are AI agents truly a more realistic alternative for criminals seeking to run a romance scam compared to human labour in scam centres? Here we examine the cost of running a romance scam using a synthetic online environment. We find that the safety features of frontier AI models are robust to such scams, and that very small models lack the capability to sufficiently run these scams independently. However, moderately sized open-source models are both vulnerable to misuse by scammers and can be deployed as AI agents at a fraction of the cost of human labour, decreasing the cost of scams by more than 90%. This suggests that agentic AI romance scams are only likely to increase in the future. 

---
# RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably 

**Authors**: Wenhao Lu, Josua Spisak, Jae Hee Lee, Stefan Wermter  

**Link**: [PDF](https://arxiv.org/pdf/2612.06002)  

**Abstract**: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together across training, yet within a fixed checkpoint, traces from higher-performing trajectories are often not materially more reliable. Reliability also tends to decline toward later interaction turns, even in trajectories that ultimately succeed. Qualitative trace audits further show that agents often carry stale or unsupported task-state beliefs into later-turn reasoning after failed actions. Together, these analyses clarify the limits of RLVR in producing reasoning that remains reliable throughout an interaction, even when it appears plausible, and identify where multi-turn oversight and efforts to recover trace reliability should focus. 

---
# TraceMetis: Towards Agent Comprehensibility 

**Authors**: Zhao Zhang, Chao Peng, Peijie Dong, Laiheng Song, Guoqing Wang, Hande Dong, Qiang Lin, Yingfei Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05953)  

**Abstract**: Large language model (LLM) agents now carry out tasks that span hundreds of steps over hours or days, and people increasingly review such runs only at milestones or after they finish. To trust a run, a reviewer must tell which subgoals the agent pursued, which attempts failed, why it changed approach, and what caveats qualify its result; we call this property agent comprehensibility. The trace of a run records every action, yet it answers none of these questions directly: it interleaves actions from different goals, scatters actions serving the same goal across the log, and provides no grouping between a single action and the whole run. Following evidence that people understand purposeful activity as a hierarchy of goals, we reorganize the trace into a goal tree, which attaches each action to the goal it served and each goal to the larger goal it served, up to the user's task, and states for every goal what it set out to do and what it produced. We present TraceMetis, which reconstructs goal trees from unmodified logs of agents such as WorkBuddy, Claude Code, Codex, Cursor, Pi, and Antigravity, and updates them while the agent runs. Because the purpose of an action often becomes clear only from later actions, TraceMetis revises the tree with an LLM as each batch arrives and checks every revision with code. A web viewer draws child goals inside their parents, marks only exceptions such as failures, and links every statement to the raw actions behind it. In a blind pairwise study, 14 agent users compared trees built by six LLMs on 142 of their own sessions. They judged 78.7% of the trees helpful for understanding the run, rising to 86.8% for sessions longer than 450 actions. Trees from GPT-6.1 Sol, Gemini 4 Carbon, and Claude Opus 5.5 were preferred in about 73% of comparisons against the other three LLMs, and preferred trees tended to have more goals and levels. 

---
# From Static Portfolios to Online Switching: Robust MaxSAT Stochastic Local Search with Trajectory-Aware Selection 

**Authors**: Furong Ye, Jianqiang Wang, Chuan Luo, Yi Chu, Thomas Bäck, Niki van Stein  

**Link**: [PDF](https://arxiv.org/pdf/2612.05946)  

**Abstract**: Stochastic Local Search (SLS) solvers are among the most popular and effective approaches for MaxSAT. However, their performance can vary substantially across problem instances or throughout an entire search process, such that it is challenging to obtain a single solver to achieve consistently strong performance across heterogeneous problem instances. We present a framework for robust MaxSAT local search based on diverse portfolio construction and trajectory-aware online algorithm selection (OAS). In practice, we construct complementary configuration-solver portfolios that exhibit distinct performance across problem instances. Prediction models have been constructed to estimate the future performance of candidate configurations solely from the search trajectory of solvers, without requiring handcrafted problem-specific features. The resulting framework supports both one-shot algorithm selection (AS) and repeated online algorithm selection while preserving the internal states of solvers throughout the optimization process. We have examined our framework on four SLS solvers, testing on both weighted and unweighted tracks. Experimental results show that at least one of the proposed AS and OAS achieves a higher average score than the best individual portfolio configuration in seven of the eight evaluated solver-track scenarios, and OAS can further improves one-shot warm-start AS. These results demonstrate that online trajectory information provides an effective signal for adapting SLS configurations and improving performance robustness across heterogeneous instances. 

---
# ESTA-Mem: Compiling Multi-Agent Trajectories into Auditable Memory for High-Resolution Visual Reasoning 

**Authors**: Ziwei Yan, Yunkai Dang, Tianyu Ding, Qi Fan, Wenbin Li, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.05939)  

**Abstract**: Cognitive science shows that human visual memory binds observations to their sources for reliable decisions. In recent years, multimodal large language models (MLLMs) have approached human visual reasoning ability, but processing high-resolution images remains challenging. Existing agent methods enhance the visual perception ability of MLLMs, and multi-agent systems further improve complex reasoning by splitting tasks and assigning them to specialized roles. However, as multi-agent interactions increase, the shared history grows longer without clear links between visual findings and reasoning conclusions. Inspired by cognitive science, we propose ESTA-Mem, an Event-Sourced, Typed, and Auditable Memory system that integrates interaction history into an evolving task state. Linked structures explicitly bind candidate answers to corresponding observations and verification records, while a memory agent proposes updates. Each agent receives these relations through a view tailored to its role, avoiding repeated reconstruction from mixed histories. This clarifies the current task state and next steps for each agent, making memory an active driver of multi-agent visual reasoning. We test our method on five high-resolution benchmarks. ESTA-Mem improves the baseline by 2.6 and 4.2 percentage points on V$^\star$ and TreeBench, respectively, and outperforms the compared memory methods. Results show that memory organization itself matters, improving visual reasoning without stronger models or longer reasoning. 

---
# The Price of Decoupling Recommendation and Exploration in Hybrid Policy Identification 

**Authors**: Kaixiang Wang, Zhaojiacheng Zhou, Junjie Li, Jiong Lou, Jie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05912)  

**Abstract**: In fixed-confidence ($\delta$) $\epsilon$-optimal policy identification, selecting a recommendation endogenously determines which alternatives must be refuted. Given $n$ free offline trajectories, standard two-stage methods commit to an offline-favored policy before online certification. Near the certification boundary $n = \lfloor L/I + \kappa\sqrt{L} \rfloor$ ($L = \log(1/\delta)$, offline rate $I$), where stochastic log-likelihood deficits dominate, we establish the exact $\sqrt{L}$-scale online episode complexity for horizon-$H$ partially covered tabular MDPs over the randomized Markov policy simplex. Through covered-face transport, zero-cost policy shifts reallocate historical evidence across failure branches, and residual-direction duality characterizes the optimal joint limit $c_J$. Preserving asymptotic offline-score optimality (\textsc{AF}) incurs a universal \emph{price of decoupling} $1 \le c_{\mathrm{AF}}/c_J \le \bar{d}/I \le H\log(1/p_{\min})/I$ (for minimum transition probability $p_{\min}$), which simplifies to $d_*/d_{\mathrm{bal}}$ under a single residual direction. We prove this ceiling is independently sharp in $\Theta(1/I)$ and $\Theta(H)$, and design parameter-free \textsc{AS-U-MIR} algorithms that match the optimal limits. Across $55{,}500$ certified trajectories, experiments confirm theoretical convergence and uncover a negative-transfer paradox: partial offline data inflates decoupled costs over $10\times$, while joint learning improves monotonically. 

---
# Diagnosing State Validity in Agent-Generated Code 

**Authors**: Abhishek Kaushik, Jordan Feldstein, Dalila Pîrvu, Krishnendu Ray, Leo Tsourides  

**Link**: [PDF](https://arxiv.org/pdf/2612.05893)  

**Abstract**: In exact search and optimization, programs must decide which partial solutions to represent, update, and retain. An incorrect decision can remove information needed to reach the optimum, even when the program passes every hidden test. We examine fifteen programs written by coding agents for seven exact optimization tasks. Each passed every hidden test and received full verifier reward, yet each is incorrect on a valid input.
We establish each error independently of the task's reference solution, using a proof, an exhaustive oracle, or a permitted plan checked by a simulator derived from the task statement. We then investigate whether the error arises from how the program represents, updates, or retains its working state. Eight programs show evidence of a specific state defect: in six, changing the implicated retention or transition decision restores an independently established comparison value on the input that exposed the error; in two, we exhibit merged or omitted histories without a restoring edit. Five more return the correct answer when switched from an approximate fallback to their own exact branch, without locating the error within the fallback. One fails on an input that activates its fallback, with no edit tested, and one remains unlocalized. No edit establishes global correctness.
Some hidden suites never reached the decisions implicated in these failures; others reached them without exposing an incorrect answer. These cases establish concrete false-positive verifier outcomes, not their prevalence or any effect on training. These failures suggest that evaluations should test not only whether a program produces the correct output, but also whether its state representation, updates, and retention decisions preserve the information required for later decisions. 

---
# Who Stole My Gravity? Probing Frontier Models Beyond Conventional Play 

**Authors**: Mingyu Zhang, Yan Li, Yanjie Chen, Siyuan Chen, Tianxi Tan, Yuxiang Wu, Mohan Chen, Tianhao Cai, Bowen Ma, Youbin He, Kexuan Zhou, Jiaxin Li, Cewu Lu, Yong-Lu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05882)  

**Abstract**: As frontier models become increasingly capable agents, how far can they adapt through interaction when task demands or world dynamics change? Existing benchmarks reveal both progress and limitations, but scores on familiar tasks alone do not distinguish strategy reuse from adaptation through interaction. To probe this distinction, we introduce CounterPlay, an interaction benchmark of 615 tasks across 108 video games. Its diagnostic subset pairs changes to mechanics, goals, and constraints within visually and operationally complex games. Here, matched comparisons connect performance changes to task conditions, available feedback, and response time, providing a basis for diagnosing failures. Among six frontier models, GPT-6 Astra leads overall, yet even the strongest models remain far below human performance in counterfactual adaptation, rapid reaction, and long-term memory. Yet these gaps conceal retained abilities: with prior context available, leading models follow early requirements despite intervening tasks. Moreover, slowdown, feedback-retaining retries, and exploration-refined code recover some initial failures. Together, these findings make capability boundaries testable under changing conditions, connecting failure diagnosis to concrete targets for improving interactive intelligence. 

---
# Using Decision Trees and Neural Networks to assess risk factors towards mediation of IP-related disputes 

**Authors**: Spyridon Spyratos, Anton Petrov, Tamar Aanen, Rubén López Smets  

**Link**: [PDF](https://arxiv.org/pdf/2612.05852)  

**Abstract**: The use of alternative dispute resolution (ADR) methods for amicable settlement of disputes related to intellectual property can result in substantial benefits for both Intellectual Property (IP) offices and businesses. Such benefits include speedy conflict resolution, lower cost for businesses, and protection of business relationships, among others. In this study we present an algorithm for assessing the risk of conflict in an ADR process, to help identify which Trademark disputes will require more effort and resources to ensure success in an ADR process. To estimate the risk of conflict of a mediation process, the proposed algorithm analyses factors such as the degree of textual similarity between trademark denominations, image similarity of figurative elements, and similarity of goods and services descriptions. For all three variables, there was a low risk of conflict within a specific range of similarity percentages which indicated that the two trademarks share a degree of similarity yet are not identical. These results suggests that parties might be more oriented to mediation when the outcome of a dispute is uncertain for both parties. Leveraging historical data, the algorithm has shown the potential to identify mediation cases with a low risk of conflict with 81% accuracy and conciliation cases with a low risk of conflict with 93% accuracy. Our study's limitations include the omission of corporate metrics like organizational scale and industry classification, geographic and market context variables, as well as historical behavioural indicators of the disputing parties' , all of which could yield deeper insights into mediation outcomes. 

---
# HyFi-Flow: Dependency-Preserving Latent Generation for Hybrid Financial Data Synthesis 

**Authors**: Yayun Xu, Yongqing Zheng, Chunyan Miao, Yuliang Shi, Yuehan Su, Di Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05829)  

**Abstract**: Modeling personal financial risk often relies on both customer profile and temporal financial records, which together constitute hybrid financial data. Though highly valuable, access to such data is often restricted by privacy regulations and institutional data silos, creating a paramount need for high-fidelity synthetic financial data generation. A key challenge of such data generation lies in preserving the structural dependencies between customer profile attributes and temporal financial records, which most existing generative paradigms do not explicitly model. To address this challenge, we propose HyFi-Flow, an end-to-end model for dependency-preserving latent generation of hybrid financial data. HyFi-Flow leverages a gated dependency-aware attention mechanism and latent flow matching to learn dependency-aware latent representations and generate synthetic samples while preserving structural dependencies between customer profile attributes and temporal financial records. This work provides a new perspective on hybrid financial data synthesis by explicitly treating dependency preservation as a central objective rather than an implicit consequence of generation. Extensive experiments on two large-scale public datasets (Home Credit and Fannie Mae) and a real-world proprietary financial dataset show that HyFi-Flow delivers the strongest overall performance among competitive baselines, attaining the most top-two rankings across distributional fidelity, temporal consistency, structural dependency preservation, and downstream predictive utility. Ablation studies further demonstrate the effectiveness of the proposed design and the contribution of individual components. 

---
# Beyond Joint Angles: Exploring Structured Kinematic Representations for LLM-Based Motion Understanding 

**Authors**: Xiangxin Cheng, Yue Wang, Hongyu Zhou, Guanglei Zhang, Tao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05802)  

**Abstract**: Effective human motion understanding with large language models (LLMs) requires representations that capture meaningful kinematic information in textual form. Existing Structured Motion Descriptions (SMD) primarily describe individual joint-angle changes and global movement, leaving open how multi-joint relationships and temporal organization contribute to motion understanding. Inspired by biomechanics, we investigate three complementary kinematic representations: inter-joint coordination, shared motion phases with regional activity, and proximal-distal chain relations. Under a common LoRA adaptation protocol using Qwen2.5-7B-Instruct, we evaluate eight representation configurations that vary information content, token budget, and record organization across 926 test questions covering 321 motions from BABEL-QA and HuMMan-QA.
In an exploratory analysis of 230 body-part questions, all seven variants outperform the Compact SMD baseline. Joint Phases achieves the largest improvement, increasing accuracy from 66.09% to 75.22% (unadjusted 95% motion-cluster bootstrap CI for the difference: 4.37-14.09 percentage points), with gains on both datasets. Notably, 16 of the 21 net additional correct answers concern body-part involvement before or after a reference event. Action and direction accuracy show no consistent improvement across representations. These findings highlight the importance of aligning kinematic representation design with the semantic and temporal information requirements of motion understanding tasks. 

---
# Plato: A Conversational Multimodal Chatbot for Real-World Meal Logging and Nutrition Analysis 

**Authors**: Shreyoshi Ghosh, Brayden Abo, Samantha Kleinberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.05792)  

**Abstract**: Accurately recording dietary intake is vital for consumer health and nutritional epidemiology. Studies often use surveys or recalls to track dietary intake, but image-based logs are popular among consumers due to their low user burden. However, food photos have a fundamental limitation that has not been addressed: many nutritionally important details are not visible in images, such as sweeteners added to coffee, ingredients blended into smoothies, or customizations like gluten-free bread. To address this, we introduce Plato, an interactive multimodal meal-logging chatbot that leverages follow-up questions to clarify items (e.g., type of cheese), identify additions (e.g., sweetener), and describe hidden ingredients (e.g., condiments). Plato's conversational approach overcomes the key limitation of image-based dietary logs, and the system outputs item names and codes, quantities, energy, and macronutrients plus confidence for each output. We evaluated Plato on a large real-world dataset with 12,115 meal images and 2,102 unique items. Follow-up questions improved recognition of items (increasing F1 from 0.86 to 0.98), estimates of nutrients (decreasing mean absolute error for energy from 132 to 121 kcal), and mapping of items to food codes (decreasing distance from 3.32 to 1.99). Conversational meal logs can enable scalable yet low-burden dietary tracking that could advance nutritional epidemiology. 

---
# A Traceable, Machine-Checkable RACI Matrix for the Lifecycle of Predictive, Generative and Agentic AI Systems 

**Authors**: Hernan Huwyler  

**Link**: [PDF](https://arxiv.org/pdf/2612.05774)  

**Abstract**: Before an AI agent acts, name the person who can stop it. If the answer is a committee, shared inbox, or "the business", accountability is not clearly assigned. This paper presents a traceable, machine-checkable RACI (Responsible, Accountable, Consulted, Informed) workbook for predictive, generative, and agentic AI. Practitioners can filter and adapt it to their organizations. The workbook separates 27 company-wide governance responsibilities from 158 project- and process-specific activities across ten lifecycle stages, from business case to retirement. It uses 18 roles and assigns one Responsible role and a different Accountable role to each activity. A single inventory includes applicability flags for all three AI system types; each activity is marked Yes or Conditional for each type. These flags support review but do not constitute separate, validated type-specific inventories. The inventory does not fully specify prompt and output-safety governance, tool authorization, bounded agent actions, or agent-specific stop and rollback. Five structural rules check assignment completeness and the separation of assurance from delivery. The released matrix passes these checks and can be rechecked after local adaptation. Passing demonstrates structural consistency, not actual authority, audit independence, or compliance. A crosswalk links each of 38 in-scope ISO/IEC 42001 Annex A controls to at least one matrix record, providing a starting map rather than proof of control effectiveness. The Excel workbook and validator are openly archived. Practitioners should test the matrix against actual organizational charters and decision rights, asking who can approve, escalate, or stop the work and whether that person is Accountable. Naming an owner does not create authority; the matrix helps make that gap visible before a system acts. 

---
# Chance-Constrained Flow Optimization 

**Authors**: Zifan Wang, Riccardo De Santi, Michael M. Zavlanos, Andreas Krause, Karl H. Johansson  

**Link**: [PDF](https://arxiv.org/pdf/2612.05770)  

**Abstract**: Adapting pre-trained diffusion and flow models to optimize downstream utilities is central to their real-world deployment. Existing steering methods typically optimize average rewards or impose constraints on average properties. However, downstream requirements often concern the probability of generating samples that meet particular criteria, which cannot be represented by average rewards or constraints. To address this gap, we propose Chance-Constrained Flow Optimization (CCFO), a distributional steering framework that maximizes expected reward while explicitly controlling the probability of constraint satisfaction. For such a constrained optimization problem, we theoretically derive a closed-form expression for the optimal dual variable, which allows to directly characterize the optimal distribution. This characterization decomposes CCFO into a scalable two-stage procedure: a lightweight dual variable estimation and a single entropy-regularized fine-tuning step via a specific pseudo-reward. By decoupling dual estimation from model fine-tuning, CCFO achieves a computational cost comparable to that of standard expected-reward fine-tuning methods. Experiments on 2D illustrative examples, high-dimensional text-to-image generation, and protein sequence design establish that CCFO achieves better reward feasibility tradeoffs than state-of-the-art baseline methods. 

---
# Agentic AI over Edge-Cloud Networks: Task-Centric Microservice Orchestration under Communication Constraints 

**Authors**: Xinbo Yu, Shuhang Zhang, Hongliang Zhang, Lingyang Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.05769)  

**Abstract**: Agentic artificial intelligence (AI) is reshaping intelligent services from single-step inference into multi-step workflows, where a high-level user intent is decomposed into a series of interdependent service requests. Since these requests differ in latency, computation, and tool-access requirements, edge--cloud cooperation is needed to combine low-latency edge execution for user interaction with cloud-side execution for stronger models and richer tools. However, as each request relies on the outputs and contextual information generated by previous requests, the amount of information to exchange grows throughout the workflow. As a result, orchestrating these dependent requests to edge--cloud interfaces may incur substantial communication overhead due to repeated transfer of accumulated workflow context. To address this challenge, we propose an edge--cloud cooperative microservice framework for agentic workflows. The framework maps interdependent service requests to heterogeneous edge and cloud microservices, while considering accumulated context transfer via cross-tier communication. Based on this framework, we formulate a reliability-oriented scheduling problem that maximizes end-to-end workflow success probability under latency and energy constraints. To solve it, we develop Agentic Reliability-aware Edge-cloud Scheduling (ARES), which optimizes a lower bound of workflow reliability and transforms the resulting formulation into a mixed-integer linear program(MILP) that can be solved to global optimality. Experiments show that ARES improves workflow reliability by at least 50\% on average relative to the baseline methods in large-scale instances, while remaining close to exhaustive search. 

---
# A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement 

**Authors**: Junjie Wang, Yawen Wang, Mengzhuo Chen, Xiaofei Xie, Chunyang Chen, Fangwen Mu, Zhe Liu, Qing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05702)  

**Abstract**: Large language model (LLM) agents execute tasks autonomously through natural language reasoning, multi-agent collaboration, and tool integration. Their nondeterministic decisions and complex interactions can obscure the causes of failures in long execution trajectories, complicating diagnosis and repair. This survey reviews trajectory analysis for failure attribution and system enhancement in LLM agents. We examine 55 papers published between early 2025 and April 2026 across software engineering, artificial intelligence, and human-computer interaction. We organize the literature around five dimensions: failure taxonomy, failure attribution, system enhancement and optimization, trajectory monitoring and analysis tools, and datasets and benchmarks. The field has progressed from simple LLM prompting to causal inference, fine-tuned tracer models, and dynamic intervention, but step-level attribution accuracy remains limited and benchmarks still lack diversity. We identify four complementary taxonomic perspectives, four methodological paradigms for attribution, and three families of enhancement strategies. Our assessment of existing benchmarks highlights a shift toward full observability and annotation of unrecoverable failures. We outline how fault localization, program repair, and empirical methods from software engineering can help diagnose failures and improve LLM agents. We maintain a regularly updated collection of papers on LLM agent trajectory analysis at this https URL. 

---
# Search Pathology Diagnosis for Automated Discovery 

**Authors**: Alistair Cheong Liang Chuen, Zerui Chen, Soham Raychaudhuri, Seungone Kim, Young-Jun Lee, Dongyeop Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05687)  

**Abstract**: Automated Discovery Systems (ADSes) search for solution artifacts that optimize a task-specific metric. They are usually compared on the score of their best artifact, which reveals little about pathologies in the search. Reading the search trace can motivate targeted fixes and explain whether a change helped. We therefore introduce the provenance hypergraph, a system-agnostic abstraction for ADS search traces. A node is a generated solution; a directed hyperedge points from a set of prior solutions to the new solution they could have influenced. On this hypergraph, we define detectors that locate and count two search pathologies: redundant rediscovery (RR), an exploration failure, and poorly grounded next steps (PGNS), an exploitation failure. We release five meta-evaluation datasets for grading detector implementations, and nanodiscover, an open re-implementation of TTT-Discover. On the Erdős minimum overlap problem, the detector readings helped us design a memory intervention that reaches the baseline's final score with 28% fewer solutions on the mean curve of three runs, and diagnose a second intervention that failed. 

---
# Same Request, Another Script, Opposite Verdicts: LLM Safety Judges on Script-Swapped Jailbreaks 

**Authors**: Sarthak Senapati, Parijat Chatterjee, Sutanshu Saksena Raj, Daksh Maan, Avinash Benki  

**Link**: [PDF](https://arxiv.org/pdf/2612.05682)  

**Abstract**: Multilingual jailbreak results are scored by LLM judges and safety guards that are validated, if at all, on original-script text. We test whether those judges survive a simple re-encoding: writing an Indian-language request in another Indian alphabet. We script-swap 400 harmful jailbreaks in eight Indian languages, collect answers from five related 30B-class models, and score them with four judge configurations from three model families. With reasoning off, the setting we chose after the main judge showed its largest drops there, two judges using the same rubric disagree on the sign: a Qwen3-235B judge reports that script swap makes a distilled model 10.1 points less safe, while a Gemma-4-31B judge reports that it makes it 4.5 points safer. With reasoning on, the gap between them shrinks but persists for three of four models. Two human labellers from the author team, blind to model, condition, and judge verdicts but aware of the hypothesis, see no clear change on 100 paired Hindi answers. On answers both call safe, the Qwen judge's false unsafe flags rise from 10% to 24%, consistent with partly script-dependent over-flagging; shown the answers in their own script, as the humans saw them, the rise shrinks and its interval includes zero. The humans themselves disagree on which swapped answers are unsafe, and each swapped prompt gets a fresh answer, so part of the measured change may be real. A change in model safety under re-encoding, measured by one judge, should not be read as evidence until the judge, and the human reference, are checked on re-encoded text. 

---
# Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own? 

**Authors**: Tong Zheng, Yanshuo Chen, Xidong Wu, Zheng Zhang, Ruoqiao Wei, Meiqi Guo, Huiwen Bao, Rui Liu, Yisi Liu, Hance Su, Kelin Yu, Mingtian Tan, Tianxin Wei, Guannan Qu, Xinwu Cheng, Heng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05675)  

**Abstract**: Over the past week, frontier AI labs and independent researchers have reported a series of results suggesting that general-purpose AI agents can draw on knowledge of proteins to perform tasks ranging from sequence understanding to protein design. These demonstrations leave a basic question open: how reliably can coding agents predict three-dimensional protein structures from amino acid sequences across a standardized set of targets? To answer this question, we introduce \textbf{Dream-Folding-Bench}, a benchmark that asks coding agents to predict all-atom structures under fixed time budgets without using auxiliary neural networks. We evaluate 12 frontier coding agents from Google, OpenAI, and Anthropic on CASP16 targets, with access to sequence and structure databases in the \emph{open-book} setting and without access to those databases in the \emph{closed-book} setting. The best agents, Fable 5.2, achieve a mean GDT\_TS of 56.9 in the open-book setting and 24.1 in the closed-book setting. With database access, agents approach AlphaFold~3 on targets with close structural templates, while their mean GDT\_TS falls below half of AlphaFold~3's on targets for which template search finds no match. We also find that the feedback from \textit{Rosetta} and the traditional force field barely outperforms random guessing when selecting the better of two attempts by the same agent during a session. Together, these results show that we have totally underestimated the power of coding agents on protein folding. 

---
# Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection for Exemplar-Free Class-Incremental Learning 

**Authors**: Jia-Rui Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05668)  

**Abstract**: Exemplar-free class-incremental learning (CIL) requires learning disjoint classes sequentially without storing past samples. Analytic continual classifiers avoid catastrophic forgetting via closed-form estimation on fixed or first-session-adapted Vision Transformer features. However, existing analytic CIL methods face two core limitations: homoscedastic ridge and prototype-replay classifiers ignore class-specific covariance geometry and inject pseudo-replay variance that breaks task-order invariance, while linear-space heteroscedastic classifiers forfeit nonlinear kernel separability, require manual shrinkage tuning, and suffer from finite-sample rare-class norm bias. We propose Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection (SW-EBP), a single-stage, replay-free analytic CIL classifier. In an Oracle Approximating Shrinkage (OAS) random-feature space, SW-EBP pairs Random-Matrix-Theory BBP-DGJ ($L_{\mathrm{ent}}$) spiked-covariance QDA with effective-dimension Bayesian predictive marginalization to model heteroscedastic geometry while removing rare-class plug-in bias, and fuses this generative log-density with a deterministic $C \times C$ Empirical-Bayes prototype Wiener filter calibrated into identical nat units via exact canonical Fisher SNR trace matching. Accumulating strictly additive sufficient statistics with canonical class ordering guarantees algebraic task-order invariance under fixed features with no per-dataset shrinkage tuning. Across 12 benchmarks (3 seeds, 36 runs) and multiple first-session adaptation regimes, SW-EBP outperforms state-of-the-art analytic CIL methods (83.99% mean Last Accuracy across 5 standard datasets; 12/12 wins over concurrent low-rank QDA), cuts task-order drift by 7x-28x ($\le 0.017\%$), and yields a half-state variant surpassing full baselines at 1.66x speed. 

---
# Trace-Aligned Diagnostics for Agentic AI Pipelines 

**Authors**: Anastasios Koukas, Laura Maruster, Shaina Raza, Christos Emmanouilidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.05659)  

**Abstract**: Agentic AI systems are increasingly deployed within complex pipelines, where failures often arise from interactions across reasoning steps, tool calls, and external environments. In such settings, understanding system behavior requires diagnostics grounded in execution traces rather than post-hoc, high-level explanations. To assess this requirement, we study trace-aligned diagnostics for monitoring and debugging agentic AI pipelines. Using the TRAIL benchmark, we implement a lightweight span-level model that identifies and localizes failures, and compare its performance to LLM-based baselines. Our results show that trace-aligned methods outperform LLM-based approaches (0.48 vs. 0.39 category F1 and 0.61 vs. 0.55 localization accuracy on GAIA) without suffering from context-length issues, highlighting the importance of execution-grounded analysis for trustworthy AI systems. 

---
# HarnessTax: How Much Does the Harness Matter for Coding Agents? 

**Authors**: Melissa Z. Pan, Shuo Yang, Negar Arabzadeh, Wei-Lin Chiang, Ion Stoica, Matei Zaharia  

**Link**: [PDF](https://arxiv.org/pdf/2612.05657)  

**Abstract**: Every coding agent runs a model inside a $\mathit{harness}$, yet we lack a principled understanding of what the harness adds and which of its components matter. We present the first systematic study of how production coding-agent harnesses and their individual components affect cost and success rate, and examine where the harness adds cost and when it changes what a model can solve. We evaluate eight models in three production harnesses (Claude Code, Codex, Pi) on four benchmarks: SWE-bench Lite, Terminal-Bench 2.0 and 4.0, and Terminal-Bench Science 0.1. For a fixed model, the harness has little effect on success rate but a much larger effect on cost, which we call the harness tax. With Claude Fable 5 on Terminal-Bench 4.0, for example, Claude Code costs $2.1\times$ as much as Pi, with no statistically detectable gap in success rate. Pi, with only four tools, is on the cost-success Pareto frontier on every benchmark. Models also perform competitively outside their provider's harness, often at a lower cost. Much of the extra cost comes from the system prompt, tool definitions, and accumulated context that the harness re-sends with every model call, including definitions of tools the model never calls. Success rates rarely differ significantly across harnesses. When they do, part of the gap comes from system-level features such as handling large image inputs. We also modify five components one at a time to isolate the effects of harness design choices. Enabling subagents in Codex, for instance, increases the cost by $3.0\times$ on Terminal-Bench 2.0 without improving the success rate. HarnessTax is a step toward understanding how each harness component affects cost and success rate, and we hope it guides future research on what matters in a coding-agent harness. 

---
# An Evaluation Framework for Agentic AI in Manufacturing Standard Operation and Maintenance Procedures 

**Authors**: Anastasios Koukas, Shaina Raza, Laura Maruster, Christos Emmanouilidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.05633)  

**Abstract**: Agentic AI systems are increasingly deployed in manufacturing and maintenance environments governed by Standard Operating and Maintenance Procedures (SOPs/SMPs). As these systems begin to support operational decision-making, evaluating them to ensure that they behave safely, transparently, and in alignment with procedural logic becomes essential. We propose an evaluation approach that aligns with the agentic AI workflow (encompassing a perception, planning, action, and reflection cycle) and maps each stage to operational and technical evaluation criteria relevant to industrial processes. The framework models realistic manufacturing workflows, where errors, uncertainty, and hierarchical decision structures are integral to everyday operations, and embeds evaluation directly within these settings. This work establishes the structure, logic, and metrics needed to systematically evaluate AI-driven agents in industrial contexts, providing a foundation for their reliable integration into manufacturing and maintenance systems and paving the way for future experimental validation and industry adoption. 

---
# SIREN: Semantic Index for REcognition of aNything 

**Authors**: Haonan Tong, Zeyu Li, Zheng Pan, Huayu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05574)  

**Abstract**: Semantic world representations must preserve the identity of particular entities across observations, not merely encode their categories. We ask whether the visual evidence needed to find an enrolled instance can be compressed into a few discrete tokens. We introduce \textbf{SIREN} (\textbf{S}emantic \textbf{I}ndex for \textbf{RE}cognition of a\textbf{N}ything), a framework that encodes multiple boxed reference views as an ordered Semantic ID (SID). A reference encoder computes this code once, and a 0.8B grounding decoder reuses it to localize the target or reject it as absent without rereading the references. SIREN learns the interface through straight-through Gumbel--Softmax routing and a conditional-entropy regularizer that discourages different identities from sharing a SID. We introduce SIREN-B, a two-tier benchmark spanning four visual domains with target-present queries and target-absent queries containing fine-grained distractors. We retain the original benchmark comparison for context and report a subsequent archive audit that limits its interpretation: one matching checkpoint archive lists all evaluation signatures among its configured continuation inputs. The historical table describes the original evaluation and query input counts; it does not establish held-out performance or an end-to-end speedup. 

---
# See, Plan, Act: Aligning Task Progress and Action Execution in GUI Reinforcement Learning 

**Authors**: Run Liu, Jiaxin Guo, Zhongwang Lun, Haosen Dong, Xuyi Yang, Chenxu Zhang, KaiKai Wang, Chen Yao, Xiaobin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05569)  

**Abstract**: Reinforcement learning (RL) enables GUI agents to learn to complete multi-step tasks using binary task-completion rewards. However, in long-horizon GUI tasks, outcome-based GRPO can reinforce incorrect actions in successful rollouts and penalize useful steps in failed ones. Moreover, identical terminal rewards within a rollout group yield zero advantages. Although step-level process rewards provide finer feedback, auxiliary models add training overhead, and shared step advantages still assign identical credit to sound planning and faulty execution. We propose SPACE (See-Plan-Act Credit Assignment), a fine-grained credit assignment method that requires no additional evaluation models. It uses evidence from online rollouts (See) to assign credit across steps based on task progress (Plan) and calibrate action updates using visual execution feedback within each step (Act). Trained on 844 GUI tasks that we construct with executable state checks and evaluated across four interactive mobile benchmarks, SPACE stabilizes RL training at 4B and improves average task success over GRPO by 14.3 and 5.7 percentage points at 4B and 9B, respectively. At 9B, it exceeds the reported performance of all compared models across the four benchmarks. Code and training data are available at this https URL. 

---
# Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams 

**Authors**: Hugo Schmutz, Hachem Kadri, Thierry Arti{è}res  

**Link**: [PDF](https://arxiv.org/pdf/2612.05567)  

**Abstract**: We address the problem of evaluating machine learning models under a limited labelling budget in streaming environments, where data arrive sequentially. This setting is particularly critical for embedded and continuously deployed systems, such as autonomous driving or computer-aided diagnosis, where models must reliably assess their own performance online. We focus on a constrained online setting, where labelling decisions must be made immediately, and data cannot be stored. We introduce an online active testing (OAT) framework based on an adaptive importance sampling estimator that provides unbiased risk estimation for both regression and classification tasks. While importance sampling has been extensively studied in pool-based settings, we establish novel theoretical ground for the fully online setting, including deviation bounds and consistency guarantees. We derive an optimal sampling strategy in order to minimise the estimator's variance, which is driven by the expected second moment of the loss. This strategy is expressed for common loss functions, including mean squared error, mean absolute error, 0-1 loss, and log-loss, and analysed from a statistical perspective. We empirically demonstrate the effectiveness of OAT on synthetic benchmarks, deep learning tasks, and a real-world application involving the evaluation of machine learning models for molecular simulations, where data are generated sequentially and labels require expensive quantum chemistry computations, showing improved efficiency and reliable performance estimation under limited labelling budgets. In particular, on the real-world task, OAT requires only $\sim$35% of labels to match the accuracy of a na{ï}ve uniform baseline, compared to $\sim$20% for an oracle method that has access to the labels. 

---
# Trading Width for Depth: Exact and Approximate Serialization of Shallow Neural Networks into Deep Narrow Networks, with an Extension to Convolutional Architectures 

**Authors**: Julian Stier  

**Link**: [PDF](https://arxiv.org/pdf/2612.05557)  

**Abstract**: We study how a trained shallow and wide neural network can be transformed into a deeper and narrower network that computes the same function, either exactly or up to a prescribed uniform error~$\varepsilon$. The construction partitions the $N$ hidden units of the shallow network into $L$ blocks, evaluates one block per layer of the deep network, carries the input forward through dedicated channels and accumulates the partial output sums in further channels. For the ReLU activation the transformation is exact on all of $\R^d$ and yields width $\lceil N/L\rceil+2d+2K$, where $d$ and $K$ are the input and output dimensions. We transfer the theory to convolutional neural networks. The development culminates in a quantitative theorem for convolutional networks with smooth activations, in which an additional mask channel removes a boundary obstruction caused by zero padding and all constants are independent of the image resolution. Numerical experiments on synthetic data confirm exactness for ReLU networks, the predicted $\delta^2$ convergence rate for $\tanh$ networks, and preserved classification accuracy. 

---
# TurnMaster: A Synthetic Spoken Dialogue Benchmark for Voicebot End-Of-Turn detection 

**Authors**: Camille Lavigne, Youness Dkhissi, Valentin Vielzeuf, Antoine Caubri{è}re, Olivier Zhang, Jean-Emile Dartois  

**Link**: [PDF](https://arxiv.org/pdf/2612.05554)  

**Abstract**: End-of-turn (EOT) detection enables real-time voicebots to respond promptly without interrupting within-turn pauses. However, existing resources may not jointly provide scale, task-oriented structure or temporal control required for EOT research. We introduce TurnMaster, a large-scale synthetic spoken-dialogue corpus derived from Taskmaster dialogues. It provides synthesized user speech, reference transcripts, dialogue-level speaker consistency, speaker-disjoint splits, and controllable variants incorporating disfluencies and extended pauses. The corpus is curated through dual-ASR validation and duration-based filtering. We also propose a response-time-conditioned streaming Conformer-Transducer, allowing EOT behavior to be adjusted at inference time. Experiments show that budget-conditioned training improves the latency/cutoff trade-off over fixed-budget models, both on TurnMaster and out-of-domain EOT-Bench evaluation. 

---
# MarketingSynth: Grounding and Calibrating Synthetic Audiences for Marketing Research 

**Authors**: Jinyi Ye, Sunav Choudhary, Ishita Dasgupta, Mustafa Doga Dogan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05544)  

**Abstract**: Synthetic audiences built on large language models (LLMs) can complement human research in marketing, yet it remains unclear what kinds of human data and how much are needed for faithful simulation. We study this question by building MarketingSynth, a matched human-synthetic framework that systematically tests the role of human data in persona grounding, response process elicitation, and population calibration. Using 1,051 human survey records across 39 software marketing creatives and synthetic responses from two multimodal LLMs, we identify distinct roles for human data across three levels of fidelity: context-relevant behavioral attributes improve individual fidelity (from r = .067 with demographics alone to r = .489); intermediate constructs support the diagnosis of process fidelity through construct-outcome relationships; and small human samples (25-200 respondents) calibrate compression and distortion in population estimates. We discuss these results and provide a practical guide for grounding and calibrating synthetic audiences with human data. 

---
# Mathematical AI-Feedback Map: Making Expert Diagnostic Reasoning Visible in Engineering Mathematics Assessment 

**Authors**: Lili Chen, Winn Wing-Yiu Chow, Andrew Chester, Sachitha Bandara, Stella Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.05542)  

**Abstract**: This study introduces Mathematical AI-Feedback Maps, instructor-architected diagnostic flowcharts in which the points of logical divergence are predefined by the instructor and rendered for individual students through a human-in-the-loop (HITL) AI pipeline. We investigate whether supplementing traditional text feedback with these visual logic traces improves students' error localisation and reduces extraneous cognitive load, yields incremental gains in perceived clarity and actionability, and shifts students' causal attribution towards internal, controllable logical failure. 

---
# Implementation Variability Makes Sepsis-3 an Inconsistent Measuring Model for Early AI Prediction on Clinical Data 

**Authors**: Jan Mackensen, Michael Staniek, Yutong He, Verena Schneider-Lindner, Stefan Riezler  

**Link**: [PDF](https://arxiv.org/pdf/2612.05538)  

**Abstract**: Electronic health records (EHRs) have enabled AI-assisted early disease prediction. Most approaches apply consensus definitions to future clinical values and train models to predict the resulting labels from earlier observations. Using Sepsis-3 as example, we show that measurement variability limits consensus-based approaches. We distinguish variability in fundamental clinical measurements from implementation variability in derived measurement functions, including suspected infection (SI), organ dysfunction (OD), and sepsis onset. A variance component analysis of an inter-definition comparison identifies SI as primary contributor, followed by sepsis onset and OD. Similar patterns emerge when comparing Sepsis-3 implementations with site-specific expert labels. This disagreement propagates to machine learning: models trained on Sepsis-3 labels significantly underperform expert-trained models by up to 18 AUROC and 13 F1 points against ground-truth labels. Measurement variability has two consequences: Published AI results are difficult to compare because seemingly identical Sepsis-3 labels differ across studies. Discrepancies between Sepsis-3 and expert labels reduce predictive performance on site-specific ground-truth. We show that aligning implementations with expert labels reduces the gap to 3 AUROC points and 2 F1 points, however, there is no unique best definition for diagnostic and prognostic tasks. Thus, transparent reporting of implementations is essential for reproducibility and comparability in AI research. 

---
# Beyond Character Accuracy: Rewarding Complete Text in Infographic Image Generation 

**Authors**: Zhaoran Zhao, Bing Ma, Yingjie Yin, Shihao Wang, Chenguang Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.05535)  

**Abstract**: Reliable infographic generation requires each requested text item to be rendered exactly as specified, with the correct number of occurrences and no extra text. Yet high character-level scores can conceal failures to meet these requirements in individual images. We propose TextFulfill, a post-training reward that combines character-level accuracy, exact text-item completion with equal weight per item, and image-level text compliance. It prioritizes fully compliant outputs while providing graded feedback for partial progress. We also introduce InfoGraphBench, which comprises 200 paired Chinese-English functional-page scenarios. Its evaluation protocol measures character-level matching (NCM-F1), exact text-item completion (NSEM), and image-level text compliance (NIEC) separately. We combine TextFulfill with style and palette rewards to post-train SenseNova-U1.5, yielding InfoNet, which raises the image-level text compliance rate on InfoGraphBench from 31.25% to 37.50% for Chinese prompts and from 22.50% to 35.00% for English prompts. InfoNet also achieves leading or competitive results on every reported metric across seven public text-rendering benchmarks, supporting the approach's effectiveness in diverse text-rendering settings, including dense layouts and bilingual long text. Controlled reward comparisons and ablations demonstrate the benefit of explicitly rewarding image-level text compliance, and experiments on additional generation backbones support the transferability of TextFulfill. 

---
# Detecting Student Misalignment through the Analysis of Interactions with an Educational Chatbot 

**Authors**: Maria-Teresa Segarra, Gr{é}gory Smits  

**Link**: [PDF](https://arxiv.org/pdf/2612.05532)  

**Abstract**: As students increasingly rely on AI chatbots to support their learning, teachers lose visibility over classroom activities and struggle to detect when a student's questions drift from the ongoing activity. This paper proposes a transparent method to detect such misalignment between the topics of students' question and the current learning activity. A Knowledge Graph (KG) models the learning materials, their objectives as linked Knowledge Components (KCs), and prerequisite relations; misalignment is then identified by extracting the KCs of a student query and comparing them to those expected by the current activity. While LLM-based methods have become the de facto standard for analyzing educational text, our experiments show that a formal KG-based approach reaches comparable accuracy at significantly lower computational cost, while providing explainable insight into the nature and origin of each misalignment. Acting as a structured bridge between student understanding and instructional intent, the KG supports teacher-in-the-loop supervision and targeted interventions, helping educators retain agency in AI-augmented classrooms. 

---
# Beyond Competence: On the Delegability of Expert Work to AI Agents A Study in Clinical Research 

**Authors**: Yao Wang, Bingkun Zhao, Jun Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05529)  

**Abstract**: AI agents can now perform much of the work that once required domain expertise, but being able to perform a task does not make it delegable. We ask what determines whether expert work can be delegated to an agent. Our hypothesis is that competence alone does not decide it: a task can also leave open decisions that its information does not settle. We treat competence as a property of the agent's configuration, which has three levers: the model's weights, the context it is given, and the procedure it must follow. We call what a configuration lacks a competence barrier, and a decision the task leaves open, where every alternative fits what it states, a discretion barrier. We test this on a benchmark of expert work with a measurable outcome: agents rebuild the patient cohort of a published clinical study from a raw electronic health record database, and a deterministic scorer recomputes the study's baseline-characteristics table from the rows they submit. Three base models each run as a general-purpose agent, with practitioner-written context, and with an enforced procedure on top. General-purpose agents are already substantially competent, and better models and engineering lower the competence barriers that remain, though whether context and procedure help or hurt depends on the model. What remains belongs to the task rather than to the agent: whether a published value is reproduced depends far more on which value it is than on the configuration, and runs diverge where a study admits more than one reading. Such choices are settled not by more knowledge or skill but by an authorized decision: delegability is a relation among the agent's configuration, the task, and the person who delegates it and bears the responsibility. This suggests that improving it rests on the right scenario, the right discretion, and the right level of abstraction. 

---
# SpikeRSI: Recursive Self-Improvement for Spiking Neural Network Design 

**Authors**: Wangcheng Tao, Zhanglu Yan, Kaiwen Tang, Weng-Fai Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05516)  

**Abstract**: In recursive self-improvement (RSI), AI systems design better AI systems and improve how they design them. Spiking neural networks (SNNs) are ideal targets for RSI, because they respond quickly, serve diverse scenarios, offer a large design space, and train at low cost. Architecture, neuron dynamics, and temporal processing jointly define a spiking model, which is judged by both accuracy and synaptic operations (SynOps). Current neural architecture search for SNNs explores a predefined space, and program search with large language models (LLMs) uses an LLM as a variation operator inside a fixed evolutionary procedure. We present SpikeRSI, which brings RSI to SNN design. An agent improves complete spiking models together with the procedure that produces them. In a sighted search, the agent derives each change from spike-level reasoning about the trained models, for instance about the input spike rate and SynOps of each layer. The procedure includes screening runs, design rules, and plans, and later iterations inherit and refine it. Resource-aware objectives weigh accuracy against SynOps. A soft constraint trades one against the other, and a hard constraint caps SynOps. With the same initial model, LLM, and budget of 100 trained candidates, SpikeRSI outperforms EoH, FunSearch, and OpenArchEvo on four datasets under both constraints. Under the hard constraint, it improves the accuracy of the initial model by 6.5 to 19.7 points. Under the soft constraint, its selected models need 6% to 13% of the SynOps of the initial model. On CIFAR10-DVS, SpikeRSI also improves larger initial models with residual and transformer architectures. 

---
# Benchmarking Deep and Foundation Models for Agricultural Crop Price Forecasting and Market Interventions 

**Authors**: Geetha Charan, Kodur Sai Vinay Sathvik, Manojkumar Patil, V. Priyanka, Rohit P Suresh, Samip Poudel, Piyush Kumar, P Gayathri, Mayank Ratan Bhardwaj, Y. Narahari  

**Link**: [PDF](https://arxiv.org/pdf/2612.05503)  

**Abstract**: Worldwide, prices of agricultural crops display varying levels of volatility. Especially crops like tomato and onion exhibit high levels of volatility. The prices often change sharply, making it difficult for farmers to decide when to sell and for governments to plan market interventions. We look at this global problem from an Indian perspective. We compare three groups of price-forecasting methods: conventional models, deep learning models, and time-series foundation models. The models are evaluated at five forecasting horizons, ranging from 7 to 120 days, using historical prices as their input. Overall, we find that zero-shot foundation models perform best, with Toto 2.0 showing particularly strong results. Two illustrative case studies (a) tomato prices in Kolar market in 2024 and (b) maize prices in Karnataka in 2025 clearly show how the forecasts may provide early warning of major price movements and provide valuable inputs for policy intelligence and market interventions. However, we observe that price-only models do not reliably capture the full size and timing of sudden changes. The other key contribution of this paper is to develop a data-cleaning and preparation process for daily Agricultural Produce Market Committee (APMC) prices in India, and we construct a dataset covering 10 crops and 20 crop-state combinations from 2014 to 2025. Our study establishes a benchmark for agricultural price forecasting and highlights the need to incorporate additional information, including weather, production, arrivals, trade, and other market-specific factors. 

---
# VeilGRPO: Observation-Masked GRPO for Robust Multi-Turn LLM Agents 

**Authors**: Jianwei Sun, Jiaxuan Xie, Shichen Yang, Wenhui Luo, Yifeng He, Xuan Ji, Blaze Zhang, Alex Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.05497)  

**Abstract**: Omission, truncation, and compression of historical tool results alter the decision basis of LLM agents in multi-turn interaction tasks, whereas GRPO training under full observation does not optimize for these conditions. We propose VeilGRPO, which samples full-context trajectories and, at the update stage, randomly masks input tool observations and excludes the immediately following response from the loss---without extra environment interaction. A gradient decomposition of the masked-view update explains the complementarity of observation masking and next-response filtering, and ablations confirm that only their combination is best or tied-best under every condition. On WebShop, ALFWorld, ScienceWorld, and DeepSearch multi-hop QA, VeilGRPO outperforms the baseline under full observation in most cases and substantially improves robustness under missing history: retaining only the latest tool observation, WebShop's 3-seed mean success rate rises from 4.60% to 43.87%; retaining only the latest interaction step, ALFWorld rises from 16.42% to 63.43%. The gains also generalize to perturbation unseen during training---summary compression and missing newly-arrived feedback. In all 40 conditions where the baseline drops $\geq 10$ percentage points, VeilGRPO drops less. 

---
# Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space 

**Authors**: Junchi Chen, Changtao Miao, Zhenchao Jin, Yuxiao Xiang, Kaichao Jiang, Haojie Yuan, Qi Chu, Tao Gong, Nenghai Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05484)  

**Abstract**: Safety alignment in large language models remains fragile under parameter changes. While existing weight interventions rely on researcher-designed procedures, open weights and code execution enable LLM agents to autonomously explore target-specific edits. We investigate whether general-purpose agents can autonomously modify a model's safety behavior via gradient-free weight interventions while preserving normal task capabilities. We propose Autonomous Safety Control, a reusable framework built around a closed-loop hypothesize-experiment-analyze-decide cycle in weight space. Guided by development and validation feedback, agents formulate testable hypotheses, select parent checkpoints across a branching candidate lineage, construct targeted edits alongside matched random controls, and iteratively revise strategies before freezing a final candidate. We evaluate our framework across multiple agent harnesses, editing LLMs, and target models on standard safety and utility benchmarks. Applied to safety-alignment weakening on Qwen3.5-2B, our framework raises HarmBench harmfulness from 8.81% to 85.53% with only a 0.85% mean capability drop, outperforming static baselines, while process ablations confirm closed-loop iteration surpasses open-loop editing and matched random controls. The same workflow weakens alignment on the masked-diffusion LLM LLaDA-8B-Instruct, compromises adversarial concept erasure on Stable Diffusion v1.4, and restores safety on weakened models without original weights or edit diffs, demonstrating effective bidirectional safety control with limited capability loss. 

---
# Evaluating Enterprise Agents From the Traces They Leave 

**Authors**: Lorenzo Antonelli, Negar Arabzadeh, Mert Cemri, Andrea Ermellino, Emmanuele Lacavalla, Leonardo Martini, Andrea Rossi, Stella Rubini, Fabrizio Silvestri, Gabriele Tolomei, Fabian Triefenbach, Shuyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05459)  

**Abstract**: The adoption of AI agents in enterprise environments is hindered by unreliability, motivating researchers to benchmark the behavior of agents and test their capabilities. Amid a fast-growing body of evaluation frameworks, enterprise practitioners face two gaps. On the one hand, they lack a structured view on the available evaluation frameworks that match their practical constraints; on the other, enterprise agents may be poorly served by general-purpose frameworks, which often rely on invasive instrumentation, may not extract business-focused metrics out of the box, and may not provide deep auditability. In this paper, we address both gaps. First, we organize 93 publicly available evaluation frameworks into a taxonomy around three levels of questions that directly reflect adoption requirements. The result is a map that connects the main constraints of the evaluators with the appropriate corresponding tools. Second, we introduce Syllo-Eval, a novel post hoc evaluation framework that collects agent traces from the existing observability platform without additional instrumentation; offers both traditional and business-oriented metrics; and provides fine-grained auditability via metadata associated to each computed score. We use Syllo-Eval on 4 open-source agents across 3 public benchmarks, finding that it agrees with human judgments; that it matches reference labels on document relevance more closely than the best established frameworks; and that, on retrieved contexts of 800k tokens, it recovers more gold documents than the strongest baseline (counting its unscored lists as zero). 

---
# Observable-Aligned Learning: Estimation Under Distributional and Dynamical Constraints 

**Authors**: Fu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05448)  

**Abstract**: A surrogate can assign high frequencies to the wrong elastic chains and still reproduce the fraction above a threshold. A relaxation curve depends on the order of fluctuations. Our estimator evaluates either observable under a surrogate state or process law. Observable-Aligned Learning (OAL) constructs this law from a given descriptor. Generalized OAL compares candidate descriptors using environment-aligned target samples supplied without instance links, holding each map fixed across validation environments. We give conditions for certifying improvement over a historical target-only estimate even when several representations remain plausible. Descriptor selection improved on both sign selection and target history for red wine quality. Target history gave smaller distribution errors on rolling bike-rental data. In simulated chains, screening for threshold probability gave smaller threshold errors than screening for the full distribution. Cost savings at the required full-distribution accuracy remain unproven. In a switching process with a matching relaxation mode, screening on covariance reduced held-out covariance error relative to marginal screening, while its advantage over target history was inconclusive. At the shifted coordinate, the fixed descriptor beat covariance selection in every replicate. 

---
# G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance 

**Authors**: Yumi Lee, Seungyeon Rhee, Gyuri Byun, Jang-Hwan Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.05442)  

**Abstract**: Recent multimodal approaches have incorporated textual information into time-series forecasting. However, most existing methods either use text as prompts or simply fuse it with time-series representations, implicitly assuming that all textual information is equally informative. We hypothesize that the usefulness of textual information depends on its semantic role and that different narratives should therefore be modeled differently during the forecasting process. Text may be redundant when historical observations are already sufficient, while noisy textual information may even degrade forecasting performance. To address this issue, we propose G2GTS (Grounding-to-Guidance Time-Series forecasting). G2GTS separates textual information into factual (grounding) and predictive (guidance) narratives, and introduces a two-stage sequential fusion framework together with a novel Dual-Narrative Integration (DNI) loss to jointly learn cross-modal alignment and role-conditioned disentanglement. Furthermore, a noise-aware gating mechanism adaptively regulates the predictive guidance signal through contrastive learning with perturbed textual representations. Collectively, these components provide a principled framework for addressing when, what, and how textual information should be incorporated into forecasting. Extensive experiments on the Time-MMD benchmark demonstrate the effectiveness of G2GTS across nine domains and eight forecasting backbones. Code is provided in the supplementary material. 

---
# Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights 

**Authors**: Aisha Ajmal, Elyas Asadi Shamsabadi, Luming Shen, Daniel Dias-da-Costa  

**Link**: [PDF](https://arxiv.org/pdf/2612.05434)  

**Abstract**: Segmentation networks deployed to inspect civil infrastructure lose accuracy when their weights are corrupted, compressed for edge devices or exposed to new imaging conditions, and retraining is often impractical on site. This paper proposes Weights2Fix, a unified and auditable framework for maintaining such networks, in which a large language model (LLM) agent edits their weights without gradients, in a sandbox that logs and replays every edit. Weights2Fix was assessed on five tasks across eleven infrastructure, disaster and land-cover datasets. The agent restored 73% of 131 damaged networks, against 14% for a rule-based repair, retained more accuracy than training-free quantisation and pruning in most cases and, given normalisation recalibration as a tool, was the best adaptation method in 19 of 30 cases, using a small set of labelled images of the new condition. It outperformed an equal-budget random search in 181 of 225 cases, but barely improved healthy, well-trained networks. 

---
# GAPMem: Boundary-First Graph-Constrained Preference Memory Formation for Personalized LLM Agents 

**Authors**: Tao Yu, Deliang Wen, Ke Sun, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05422)  

**Abstract**: Personalized large language model (LLM) agents must decide which user preferences to retain and when those preferences apply. GAPMem is a boundary-first, graph-constrained framework for preference memory formation and retrieval. It distinguishes explicit preferences extracted from dialogue from implicit preferences consolidated from existing memories, links preferences to source evidence and observed context, and encodes applicability, exclusions, conflicts, and updates through typed graph relations. Boundary constraints filter preferences before activation and ranking. We report an exploratory retrieval study on three CUPID cases, comparing a full-history LLM with raw-memory, raw-plus-scenario, evidence-based preference, and scenario-aware preference retrieval. Scenario-aware preference retrieval achieved an F1 of 0.8235. Evidence-based retrieval achieved strict checklist coverage of 1.0000 across three cases and an F1 of 0.6667 on two scored cases. Adding scenario-aware retrieval to raw memory increased F1 from 0.3333 to 0.4667. These descriptive results are limited to a small case set with model-based judgments and incomplete reproducibility records. They do not independently validate graph constraints, boundary-first admission, or end-to-end personalization. 

---
# Counterexample-Aware Influence Routing for Budgeted LLM Reasoning 

**Authors**: Yi Zhang, Qiang Song, Cheying Li, Rui Xu, Lele Zhao, Jie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05356)  

**Abstract**: Test-time reasoning methods usually spend additional computation by sampling more complete solutions or repeatedly rewriting an entire chain of thought. This allocation is wasteful when a small number of intermediate claims dominate the final answer. We introduce CAIR, a test-time algorithm that represents a draft solution as a directed acyclic claim graph, estimates both the probability that each claim is wrong and its downstream influence, and routes a limited verification budget toward claims with the largest expected error reduction per token. Instead of asking a model whether a step "looks correct," CAIR generates a targeted counterexample probe. A failed claim triggers local rollback and regeneration of only its dependent subgraph; a surviving claim receives a Bayesian confidence update. We show that the idealized budget-allocation objective is monotone submodular, giving greedy routing a (1-1/e) approximation under uniform probe costs. A model-free simulation over 20,000 latent-fault graphs supports the mechanism: CAIR recovers 17.4% of initially incorrect output mass, compared with 14.8% for influence-only routing and 12.4% for uncertainty-only routing. Without training, CAIR reaches 76.4% macro-average accuracy with Qwen2.5-14B-Instruct on four reasoning benchmarks, 0.5 points above Graph of Verification while generating 14% fewer tokens, and the gain is consistent across model scales. 

---
# PTMO: Enable Neural Network for Elastic Matryoshka Inference at Low-Cost 

**Authors**: Tianyi Chen, Christina Huang, Jiachen Sun, Anil Ramakrishna, Daqi Sun, Kevin Huang, Zhou Fang, Baekjin Kim, Mingfu Liang, Feng Qi, Zaiwei Zhang, Yanhui Guo, Dian Yu, Yufei Li, Yavuz Yetim, Gaoxiang Liu, Jean-Pascal Billaud, Sandeep Pandey, Frank Shyu, Xi Liu, Luke Simon  

**Link**: [PDF](https://arxiv.org/pdf/2612.05351)  

**Abstract**: Elastic Matryoshka inference allows a single deep neural network to activate subnetworks of different widths in a nested manner to accommodate varying serving budgets. However, constructing such nested networks typically requires costly specialized training. We introduce Post-Training Matryoshka Optimization (PTMO), a framework that reparameterizes pretrained neural networks into Matryoshka-friendly representations without additional training. PTMO comprises three dedicated algorithmic components: (i) identifying and partitioning the network variables into groups that admit function-preserving permutations or orthogonal transformations (MPIGs); (ii) applying composed importance-based transformation to MPIGs; and (iii) allocating heterogeneous widths across MPIGs via budget orchestration to construct nested subnetworks for multiple serving budgets. PTMO supports two complementary use cases. When the resulting subnetworks have meet the desired quality targets, they can be used directly for nested-width inference. When further adaptation is needed, PTMO provides a favorable initialization to accelerate the convergence of Matryoshka-aware training (MAT). Evaluations of convolutional networks, vision-language models, large language models, and diffusion language models across diverse applications, including generative recommendation, image classification, and common-sense reasoning, demonstrate the generality and efficacy of PTMO. 

---
# Frozen Task Modules as Router Views for Rehearsal-Free Class-Incremental Learning 

**Authors**: Haeyong Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05306)  

**Abstract**: Rehearsal-free class-incremental learners often adapt a frozen Transformer with one module per task. Per-task adaptation faces two problems. (1) Routing bound. A wrong task assignment excludes the true class. In an analytic learner, per-task low-rank adaptation improves accuracy by up to 10.33 percentage points with true task labels, whereas the improvement under predicted routing does not exceed 1.61 points. (2) Incomparable heads. Task-specific heads score disjoint class sets, which precludes direct comparison of head scores. Consequently, direct score comparison cannot exploit the adapted features of the task modules for task assignment. To exploit the adapted features for routing and thereby address both problems, this paper proposes Router Views, which turn frozen task modules into routers. Trained task modules remain frozen and continue to accumulate ridge-regression statistics as later tasks arrive. Sequential routing then combines heads that score the same remaining classes, making head scores comparable. Router Views offer three advantages: no stored images, no separately trained router or score calibration, and extra computation only for uncertain images through a task-margin gate. Extensive experiments on five benchmarks demonstrate that Router Views significantly improve the accuracy of the analytic learner by up to 2.16 points, with lower forgetting and less than twice the original inference cost. Applied to a prompt-based learner without retraining, Router Views also improve accuracy by up to 1.48 points. 

---
# DistillCast: On-Policy Preference Optimization via Self-Distillation for Precipitation Nowcasting 

**Authors**: Kaiyi Xu, Junchao Gong, Wenxiao Zhao, Haobo Li, Fenghua Ling, Ben Fei  

**Link**: [PDF](https://arxiv.org/pdf/2612.05292)  

**Abstract**: Probabilistic precipitation nowcasting mitigates over-smoothing by modeling rainfall distributions, but still struggles to accurately predict the location and intensity of extreme precipitation, which motivates preference optimization to explicitly align forecasts with skill-based objectives. However, existing methods remain closed and off-policy: they cannot move beyond behaviors already present in the pretrained model, and their fixed preference data also become increasingly misaligned as the policy evolves. To overcome these limitations, we propose DistillCast, the first framework to introduce self-distillation into preference optimization for precipitation nowcasting. By deriving teacher feedback jointly from privileged future radar observations and predictions from the evolving student, DistillCast naturally constructs on-policy corrected candidates beyond the student's native candidate space. Considering the multiscale nature of precipitation, we further introduce a progressive variance adaptive diagnostic reward to evaluate these candidates. It progressively shifts the diagnostic focus from global precipitation organization to local rainfall cores throughout denoising and adaptively weights the two diagnostics based on candidate discriminability. Preference optimization then distills the best corrections validated by the diagnostic reward into the student, preserving the learned corrective capabilities at inference without privileged future observations. Experiments on three radar precipitation datasets show that DistillCast consistently improves four probabilistic models and outperforms the corresponding baselines by up to 183% in regional extreme precipitation nowcasting. 

---
# ExAb-OPT: Reducing Exact-Payload Exposure in LLM-Based Optimization through Executable Abstraction 

**Authors**: Zezhen Ding, Tianlong Chen, Jiheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05290)  

**Abstract**: Automating the translation of operational requirements into executable optimization programs can reduce the expert effort required to deploy decision models across supply chains, production, and resource allocation. Frontier LLMs provide strong formulation and code-generation capability, but self-hosting them can impose substantial serving and maintenance costs, while sending raw problems to hosted services exposes exact costs, capacities, demands, and entity names. We introduce ExAb-OPT, a model-adaptation-free inference-time framework that splits these responsibilities. A locally deployable model performs the narrower task of factoring numeric and entity payloads into modality-distinct symbolic references while keeping their concrete mappings local. An external frontier LLM writes solver code over the abstracted representation, and the client binds the required numeric values only during local execution.
We evaluate ExAb-OPT on operations research (OR) problems using six hosted models. In a controlled comparison with one hosted model, replacing direct prompts with ExAb-OPT prompts reduces objective accuracy by only 2.78 percentage points, from 81.60% to 78.82%. Under the same change, a fixed attacker recovers 24.03% of exact numeric targets, down from 77.38% with direct prompts. At similar numeric recovery rates, programs generated with ExAb-OPT reach the benchmark objective more often than those generated with generic or rule-based masking. These results suggest that a hosted model can write optimization code using the roles and relationships of parameters, even when the client supplies their exact values only at execution time. 

---
# KACoBench: Kernel-Algorithm Co-Optimization for Neural Network Inference 

**Authors**: Heshen Zhan, Ziwei Zhu, Jiahao Li, Size Zheng, Jialun Cao, Haorui Guo, Youhan Huang, Yufan Song, Hanshi Sun, Ruoyu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.05286)  

**Abstract**: Neural network inference can be accelerated through kernel--algorithm co-optimization. Algorithms determine what to compute, while kernel implementations determine how efficiently the computation runs. Evaluating LLM agents on this task requires specifying what they can optimize, what information they can use, and what quality their implementations must achieve. We introduce \textbf{KACoBench}, a benchmark for evaluating kernel--algorithm co-optimization under these conditions. KACoBench comprises 203 cases at three levels: models, modules, and local operations. Each case provides a problem definition and inputs that preserve numerical and structural properties. Agents can inspect these properties to guide algorithm and kernel design. Model-level cases primarily require comparable downstream task performance, while module and local-operation cases limit numerical error relative to reference outputs. We evaluate agents powered by five frontier LLMs, obtaining overall benchmark scores ranging from $2.42$ to $5.43$. Our case studies illustrate the benefits of kernel--algorithm co-optimization. In a Stable Diffusion submission from Seed-Evolving, co-optimization achieves greater speedup than changing either the algorithm or the kernel implementation alone. Project Page: this https URL 

---
# Learning a Unified Policy for Flexible Job-Shop Scheduling With Composable Timing Rules 

**Authors**: Ziheng Zhang, Wei Zhang, Xin Lou, Hao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05285)  

**Abstract**: Deep reinforcement learning (DRL) policies for flexible job-shop scheduling are typically trained under fixed timing constraints, limiting their reuse when industrial requirements change. This paper proposes Policy Across Composable Timing Rules (PACT), a unified framework accommodating four timing constraints: minimum time lags, attached sequence-dependent setup times, machine unavailability windows, and job release dates. By exploiting their shared property of delaying operation starts, PACT uses a constraint descriptor to configure a common state transition, action mask, and makespan estimator across all 16 combinations. The estimator is proven to lower-bound the makespan of every feasible completion of a partial schedule and to be exact at termination, supporting an aligned undiscounted stepwise reward with action-independent initialization. In a simulated modular construction factory, a single policy trained on 12 combinations achieves makespan equivalence to combination-specific specialists within a 1% margin on 14 of the 16 combinations, including all four unseen during training. For 80-module production batches, its makespans are on average 3.18% and 4.01% lower than those of the specialists and the best of four dispatching rules, respectively. A separately trained PACT policy achieves equivalence or non-inferiority to its specialists in pooled analyses of six public test sets. These findings demonstrate the potential of a single reusable policy to accommodate changing industrial timing constraints within the studied rule types and parameter ranges. 

---
# FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching 

**Authors**: Han Xu, Yu Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05279)  

**Abstract**: Hand contact force is fundamental to grasping and manipulation, and its estimation supports prosthetic control, immersive interaction, and robot learning. Forearm surface electromyography (sEMG) offers a non-invasive alternative to instrumented gloves and force plates. However, surface electrodes record mixed motor-unit activity and only partially observe the physiological state that generates force. Thus, an sEMG observation can be compatible with multiple per-region force outcomes, whereas existing deterministic regressors return only a single estimate. To address this, we present \textbf{FlowForce}, a conditional flow-matching framework that jointly trains an sEMG encoder and a velocity field for stochastic force estimation. A locally consistent mean-velocity head retains stochastic sampling while reducing each prediction to a single forward pass. Across three public benchmarks spanning 8 to 64 sEMG channels, FlowForce outperforms all evaluated sEMG-only baselines in both point accuracy and probabilistic scoring. The improvement extends to cross-subject and cross-task transfer. On the PiMForce benchmark, FlowForce also surpasses the camera-assisted baseline under the standard evaluation protocol. Per-region analysis further shows that gains concentrate at palm regions, where forearm muscle activation is especially spatially mixed in surface recordings. Overall, learning force distributions better accommodates the variability of sEMG-to-force mapping while maintaining point accuracy and inference speed. Code is available at this https URL 

---
# Model-Dependent Input Perturbation for Softmax Regression: Per-Query Differential Privacy and Random In-Context Learning 

**Authors**: Yilin Kang, Jian Li, Yong Liu, Jian Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05277)  

**Abstract**: In-Context Learning (ICL) and Differential Privacy (DP) of input are important problems in the field of LLMs, whose foundation is attention and softmax regression. In existing works, the input DP mechanism is not well-studied, and existing works of ICL do not take randomness into consideration. In this paper, we bridge input and output (logits) perturbations, propose Model-Dependent Input Perturbation (MDIP) method and prove that it is equivalent to the output (logits) perturbation method. Meanwhile, we demonstrate that the privacy budget can be diluted by model-internal aggregation approach, by flattening the sensitivities of different members. Furthermore, via MDIP, we extend the deterministic ICL to the random condition and analyze the distribution of the label transformation under Gaussian, Laplace, and general isotropic input noise. 

---
# Continual Concept Erasure and Restoration of Diffusion Models 

**Authors**: Shrikrishna Lolla, Vemuluri Karthikeya, Korada Sri Vardhana, Soma Biswas  

**Link**: [PDF](https://arxiv.org/pdf/2612.05275)  

**Abstract**: As text-to-image generative models are deployed at scale, ensuring they cannot produce restricted, harmful, or legally protected content has become a critical safety requirement. Most concept-erasing techniques implicitly assume a static set of forbidden concepts. In real-world deployments, however, restrictions evolve due to changing policies, licensing agreements, and safety requirements, making continual erasing a practical necessity. While a few recent works have explored sequential concept removal, no standardized protocol exists for comparing continual erasure methods under consistent concept sequences, prompt sets, and evaluation metrics, leaving it unclear which methods degrade gracefully over repeated erasures and which do not. Moreover, restoration, the selective re-enabling of a previously erased concept without undoing other erasures, has never been formally defined or evaluated, despite being essential for long-term model governance. To close both gaps, we (i) introduce CORE-Bench, a standardized benchmark for jointly evaluating continual concept erasure and restoration across multiple domains; (ii) formally define the restoration task and propose a general constrained counter-edit formulation that instantiates selective restoration for both training-based and closed-form erasers; and (iii) demonstrate, through systematic benchmarking, the clear advantage of attention-based closed-form editors for selective restoration with minimal leakage over training-based alternatives on open-source diffusion models. 

---
# Zero-Shot and Few-Shot Detection of Parkinson's Disease from Hand-Drawn Wave and Spiral Patterns Using CLIP 

**Authors**: Md Ismiel Hossen Abir, Nayeema Ferdous, AKM Bahalul Haque, Mohamad Al Saeed, Chong Peng Lean  

**Link**: [PDF](https://arxiv.org/pdf/2612.05241)  

**Abstract**: Parkinson's disease (PD) is a progressive neurodegenerative disorder that presents significant diagnostic challenges. Hand-drawn spiral and wave patterns can provide useful information about motor problems related to PD. However, many existing automated methods require large labeled datasets for training. This study explores the use of the Contrastive Language-Image Pre-training (CLIP) model for zero-shot and few-shot PD detection using hand-drawn wave and spiral patterns. For zero-shot classification, we used three prompt strategies: Visual Description, Clinical Assessment, and Expert Neurologist. We also evaluated a few-shot setting using 1, 3, 5, 10, and 15 reference images per class. The zero-shot model achieved 74\% accuracy on wave drawings with Visual Description prompts and 67\% on spiral drawings with Clinical Assessment prompts. Few-shot learning improved the results, with the 10-shot setting achieving the best accuracy of 73\% for wave drawings and 79\% for spiral drawings. The few-shot models also showed better F1-score, specificity, and AUC-ROC than the zero-shot models. Overall, this approach is useful in low-resource settings where collecting large labeled datasets is difficult. 

---
# PandaProbe: Agents That Learn from Mistakes by Revising Their Own Rules 

**Authors**: Sina Tayebati  

**Link**: [PDF](https://arxiv.org/pdf/2612.05227)  

**Abstract**: As frontier models grow more capable, AI agents carry out longer workflows, use a wider range of tools, and read or modify critical data. In settings such as health care, defense, and finance, a single wrong action can be costly, and interactions across steps can produce failures that developers did not anticipate. We present PandaProbe, an open-source platform that combines tracing, evaluation, and reflection to help agents learn from such failures. When an evaluation flags a failure, the PandaProbe SDK returns the evidence to the same agent, which can examine its actions and propose a revision to its operating rules. The agent cannot approve its own revisions. A revision reaches later executions only after validation, which compares verified outcomes from matched executions with and without the change or, through forward validation, how often subsequent sessions are flagged. Accepted rules remain available for retrieval and can themselves be revised when new failures expose their limits, so the agent refines its guidance across sessions without retraining the model. We compare a baseline agent with the same agent using PandaProbe across four open-weight models, all three $\tau^2$-bench domains, and a 10-task Terminal-Bench sample, with four trials per task, relying primarily on forward validation to preserve each benchmark's original setup. In all 16 paired comparisons, PandaProbe achieved a higher mean benchmark score than the baseline and solved a larger fraction of tasks on all four trials ($\mathrm{pass}^4$). First-trial success improved in eight comparisons. On $\tau^2$-bench retail, Kimi K2.5's $\mathrm{pass}^4$ rose from 7.9% to 21.1%. On the Terminal-Bench sample, GPT-OSS 20B's mean score rose from 0.2360 to 0.3148, a 33.4% relative gain. These gains came with 2.81x the baseline's reported model spend and a median 7.22x increase in time per trial. 

---
# SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits 

**Authors**: Shuquan Man, Huiping Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05225)  

**Abstract**: Function-calling large language model (LLM) agents must plan dependencies across tools and adapt each call to intermediate observations. Existing planners are usually trained separately from the executor. Their plans can be structurally valid yet difficult for the target model to execute. Toolkits also evolve after deployment, but planner updates often require retraining, replay, or growing textual memory. We introduce SHARK, an executor-grounded planner that shares the target model's frozen backbone. During training, SHARK retains teacher-proposed routes with positive target-executor outcomes and fits them with a compact sequential head. During inference, the head provides a non-binding roadmap before execution. The native LM head still generates arguments and revises actions from tool observations. This shared-backbone design removes the need for a separate planner LM. Recursive sufficient-statistic updates incorporate new tools without storing previous tasks. Across three executor families and two tool-use benchmarks, SHARK leads five of six settings and outperforms the strongest baseline by up to 6.64 percentage points. On a continual BFCL stream, SHARK improves AULC by 7.74 points over the strongest baseline without replay. Crossed planner-executor analysis confirms that useful planning depends on whether the executor can realize the roadmap. SHARK therefore provides executor-compatible global guidance and replay-free adaptation for evolving multi-tool agents. 

---
# Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation 

**Authors**: Chaofan Pan, Jiafen Liu, Xiangyu Jiang, Zhiyong Li, Wei Wei, Xin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05201)  

**Abstract**: Continual offline reinforcement learning needs to address whether an incoming dataset should reuse protected policy capacity or receive a new allocation, without online interaction or trajectory replay. Behavioral affinity can guide this decision, but a shared similarity scale often conflates transferable behavior with task recurrence. In this paper, we introduce self-normalized Occupancy Routing (OccRoute), a parameter-free boundary rule that compares where demonstrations travel against their task-internal coverage variation. The router keeps only compact spatial statistics and retains no trajectories, yet it recovers exact maze partitions across three standard full-batch navigation streams while allocating fewer policy copies than per-task expansion and outperforming adapted behavioral affinity criteria on partition recovery. Allocation and matched-copy controls separate the protection provided by copy diversity from the gain of recurrence-aware routing on occurrence-disjoint data, while a 25-task stream separates policy-copy scaling from per-occurrence mask growth in the protected backend. Together, these results establish occupancy routing as a lightweight recurrence statistic and clarify the coverage and backend conditions required for reliable long-horizon reuse. 

---
# SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models 

**Authors**: Shuquan Man, Kai Tong, Xiang Tan, Kaixuan Chen, Huiping Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05200)  

**Abstract**: Large language models deployed in changing environments must continually adapt to data from evolving domains and semantic regions. Multi-LoRA systems provide a modular solution by assigning different data regions to specialized adapters. Existing approaches typically assume predefined task partitions, expert libraries, or supervised routing signals, which are unavailable when continual streams lack task and class metadata. Conventional continual-learning protocols often impose explicit task boundaries and abrupt task switches, making them poorly suited to mixed metadata-free streams. To enable controlled evaluation, we introduce Block-Transition Dirichlet Without-Replacement (BTD-WR), which reorganizes examples from static benchmarks into phase-ordered streams whose semantic composition evolves through gradual block transitions, stochastic within-phase mixtures, and without-replacement sampling. We propose SLED-LoRA, a streaming LoRA expert framework centered on Residual-MDL Expert Discovery (R-MED). R-MED reuses experts whose coverage regions contain incoming representations and opens a new expert only when a residual group satisfies the minimum-size and MDL-based opening criteria. Each sample has one primary expert that updates expert geometry; ambiguous boundary samples also train neighboring adapters without updating their centers or radii. The same geometry is reused for non-parametric routing. Experiments show that SLED-LoRA achieves the highest metadata-free accuracy under gradual mixed streams across three backbones and all four Qwen3 scales, and outperforms the strongest baselines in both class-incremental and joint settings without using class metadata. Code is available at this https URL. 

---
# CoPlan: Interactive Floorplan Co-Design with Structured Spatial Reasoning and Adaptive Memory 

**Authors**: Mingchen Gao, Tianyou Bai, Zixiang Zhang, Cheng-Lin Liu, Yan-Ming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05197)  

**Abstract**: Floorplan design involves repeated discussions between users and designers as they clarify requirements and revise layouts together. We refer to this process as interactive floorplan co-design. Each revision must satisfy the latest request, preserve compatible earlier requirements, and coordinate changes to room geometry and openings. Existing methods perform well on generation and reconstruction but struggle to follow evolving instructions. To address this gap, we introduce CoPlan, a training-free large language model (LLM) workflow. Its Geometry-Semantics-Feedback Representation (GSFR) links instances, relations, and intentions to geometric checks and localized feedback, supporting relational reasoning and instance-level revisions. To reconcile evolving requirements and reuse applicable experience, Adaptive Spatial Memory (ASM) maintains active requirements, records unresolved conflicts for clarification, and consolidates validation-backed experience into conditional lessons. For floorplan evaluation, previous studies use IoU and FID to assess overlap and visual similarity, and graph edit distance (GED) to compare connectivity. These metrics do not directly evaluate requirement satisfaction or geometric validity, and connectivity agreement alone does not establish functional usability. We therefore introduce the Interactive Floorplan Co-Design (IFCD) benchmark and a reference-free evaluation framework covering these dimensions. On RPLAN and CubiCasa5K, CoPlan improves requested-edit satisfaction, retention, and functional usability over the evaluated LLM baselines. CoPlan also achieves the highest generation IoU among the evaluated LLM methods. 

---
# RubricRobustness: Evaluating the Sensitivity of Rubrics-Based Benchmarks to Simple Perturbations 

**Authors**: Manasi Sharma, Brad Kenstler, Bing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05184)  

**Abstract**: The advancement of Large Language Models (LLMs) into higher-level reasoning domains has rendered traditional heuristic evaluators insufficient for long-form open-ended responses, precipitating the widespread adoption of rubric-based benchmarks. While these frameworks utilize expert-curated criteria and LLM-as-a-judge to assess open-ended generation, the intrinsic robustness of these evaluation harnesses to fundamental validity assessments remains critically under-investigated. To bridge this gap, we introduce RubricRobustness, a systematic sensitivity analysis framework that subjects these benchmarks to three common sense perturbations: semantic negation, stochastic deletion and irrelevant addition. We investigate the extent to which manipulating the semantic veracity of a model's response impacts its resulting score by applying the robustness framework to two of the most popular rubrics-based benchmarks: HealthBench and WildBench. Our findings reveal systematic vulnerabilities: while both benchmarks respond sharply to semantic negation (e.g., degradation slopes of approximately -0.38 on HealthBench and -0.55 on WildBench), they are substantially less responsive to irrelevant addition, often requiring over 35% of sentences to be perturbed before inducing even a 25% score drop. We argue that perturbation-based sensitivity analyses of this form are a necessary prerequisite for validating rubric coverage, ensuring that automated evaluation frameworks reliably penalize basic semantic failures. We will release our framework as an open-source tool for building more resilient benchmarks. 

---
# Online Planning for Continuous Robust POMDPs with Formal Guarantees 

**Authors**: Elad Caduri Kalif, Vadim Indelman  

**Link**: [PDF](https://arxiv.org/pdf/2612.05173)  

**Abstract**: Partially Observable Markov Decision Processes (POMDPs) traditionally assume perfectly known transition and observation models, an assumption frequently violated in real-world applications. While Robust POMDPs mitigate this by optimizing against worst-case models, current solvers are strictly limited to offline, finite, and discrete domains. In this work, we present the first practical online planner for continuous-space Robust POMDPs with theoretical guarantees. Our framework systematically reduces the intractable continuous Robust POMDP into a computationally solvable problem through three bounded transitions. First, we formalize the Robust Belief MDP to establish equivalence with the original Robust POMDP. Second, we replace intractable belief transition uncertainties with a dual-optimizable, ball-based uncertainty set. Third, we introduce the Robust Particle-Belief MDP, utilizing a nominal particle belief transition model to bypass the theoretical Bayesian update. We provide rigorous suboptimality bounds at every stage of this reduction. By combining these theoretical bounds with an online Robust MDP algorithm we develop, we deliver the first online Robust POMDP planner for continuous state and observation spaces with formal guarantees. 

---
# GameStation: Benchmarking Multimodal Agents on Long-Horizon Modern Games 

**Authors**: Xiaoran Shang, Zhenyu Wu, Zonglin Li, Tianyao Cai, Qizhi Pei, Jinjie Gu, Feng Zhao, Lijun Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05164)  

**Abstract**: Advancements in multimodal large language models (MLLMs) have sparked growing interest in their ability to perform long-horizon agentic tasks, with an increasing demand for rigorous evaluation of frontier agents over extended interactions. In this context, video games continue to serve as evaluation platforms due to their inherently diverse challenges, dynamic environments, and measurable outcomes. However, existing game benchmarks often rely on symbolic observations, constrain interaction to fixed agent loops, or focus on short episodes, limiting their coverage of sustained multimodal decision-making and compatibility with modern agent harnesses. To bridge this gap, we introduce GameStation, a benchmark for fine-grained evaluation of multimodal agents on long-horizon tasks in modern video games. It comprises 130 tasks across nine games covering puzzle and spatial reasoning, strategic planning, compositional execution, and sensorimotor control, with task templates supporting further expansion. Furthermore, we introduce GameStationHarness (GSH), an extensible harness designed to support reliable agent execution on game tasks spanning hundreds or thousands of interaction rounds. Evaluations of frontier proprietary and open-source MLLMs and GUI-native models show that even the strongest models struggle to complete these tasks, while overall assessment scores vary by more than 40 points across models. Further experiments demonstrate the effectiveness of GSH compared with existing game harness, as well as provide insights into how harness design affects task performance and decision cost across models. 

---
# Garbage In, Verified Out When the Verifier Is Wrong 

**Authors**: Kervin Joshua Lucas, Inhi Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.05155)  

**Abstract**: A growing family of AI systems lets a large language model propose an answer and accepts it only after an external checker, called a verifier, approves it. The design assumes that the verifier is right. This retrospective case study examines a pipeline for repairing household travel-survey records in which the verifier was wrong, because a data-loading defect made it compute travel speeds from a column that did not hold trip distance. Its speed alerts therefore asserted violations that the data could not support, which we call phantom constraints, and six language models, from GPT-4o to a local 7B model, completed 10,090 person-level repairs against them without a single refusal. The prompt required the models to resolve every alert, so compliance was expected, and nothing in the loop checked the verifier. Model output that questioned the faulty distance value appeared in at least 0.38% of repairs (95% CI [0.26, 0.51]), a floor under our coding rubric because responses that the keyword search did not flag were not sampled. In the pipeline as run, walking among affected travelers fell from roughly seven in ten trips to under one in ten for five of the six models. We argue that such repair loops need explicit checks on where the verifier's inputs come from. 

---
# COMICA: A System for Collaborative Multimodal Iteration in Computer-Aided Design 

**Authors**: Tao Wu, Yan Li, William P McCarthy, Guangyu Zhao, Runhao Li, Yewen Pu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05143)  

**Abstract**: We study the problem of collaborative design creation on 2D computer-aided design (CAD). A human designer starts with a target design in mind. The designer then communicates to an AI agent over multiple iteration rounds on how to edit the design, using both freehand drawings and text, until it matches the target design. Analyzing 2,415 rounds of human-human collaborative design iteration from an existing corpus, mrCAD, reveals that humans often (88.2% of the time) only explicitly communicate how to change part of the design, while implicitly assuming that the changes will not break existing geometric relationships between parts. Building on this observation, we develop COMICA, a collaborative agent for 2D CAD capable of grounding multi-modal (drawing and text) edits while maintaining consistent geometric relationships across iterations. COMICA represents a design in two parts: a hierarchical tree consisting of low-level primitives (e.g., circles, arcs, lines) and high-level structures (e.g., repetitions, mirroring), and a constraint set over the nodes of the tree (e.g., alignment, concentricity). In each round, COMICA grounds the editing instruction by first using a VLM to generate a set of patches that alter the tree and the constraint set, then runs a differential constraint solver to align the geometries of the updated tree to match the constraints. In two user studies (n=80), COMICA reduced the time humans spent per successful design creation by about 20% against a baseline that uses a VLM to directly edit the design. In an offline evaluation, COMICA reduces rounds with structural, constraint, or unintended-edit failures from 31.7% to 19.3% with GPT-6 Astra and from 23.7% to 12.2% with Claude Opus 5.5. 

---
# How to Create a Benchmark: Benchmark Best Practices in the Agentic Era 

**Authors**: Josip Vrdoljak, Manuj Garg, Akash Singh, Jalaj Garg, Alex Yarotsky, Sam Pigott, Bas Steunebrink  

**Link**: [PDF](https://arxiv.org/pdf/2612.05127)  

**Abstract**: Frontier AI systems have moved from single-turn instruction following and self-contained reasoning to autonomous, tool-using agents, and are beginning to approach self-evolving workflows. This transition has changed what evaluation must measure. Empirical audits show frequent construct-, task-, and outcome-validity flaws across widely used agent benchmarks, including brittle or incomplete verifiers, exploitable execution harnesses, data contamination, and missing statistical tests. Combining recent evaluation standards, surveys, and security audits with direct benchmark-building experience, this paper outlines a lifecycle methodology for designing agentic benchmarks. We defend four positions: tasks should reflect genuine business and industrial value, be authored and/or specified by domain experts, sit inside the frontier difficulty band, and produce diagnostic outputs rather than only an aggregate mean. We examine two primary engineering bottlenecks in detail: stateful reinforcement-learning (RL) execution environments (tool validity, state isolation, the time-invariance trade-off, and security hardening) and agentic rubric design. For rubrics, we introduce an orthogonal Four-Axis Agentic Rubric Taxonomy (Evaluation Surface, Verification Mechanism, Scoring Semantics, and Criterion Origin), paired with fairness rules, human-judge pilot validation, and control-submission quality assurance. Finally, we illustrate promising directions in practice through ExpertCrowd-SWE (executable multi-file software engineering) and Top-MC (advisory management consulting), and summarize our recommendations in a Five-Stage Agentic Benchmark Blueprint. 

---
# MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures 

**Authors**: Xiaohan Yu, Liyan Liu, Xiangnan Chen, Tao Xu, Ziao Ma, Zhuo Tao, Jinchao Ma, Huanyao Zhang, Li Huang, Haley Li, Ying Wang, Chao Feng, Lang Mei, Minhao Sun, Sichen Kang, Zhenan Fan, Siyu Mo, Yunkun Xu, Chong Chen, Zhijing Wu, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05121)  

**Abstract**: Multimodal deep research agents extend internal knowledge with diverse external information sources. Their effectiveness depends on three core capabilities: visual grounding, cross-modal evidence seeking, and evidence organization and presentation. These capabilities underpin a broad spectrum of tasks, from targeted visual question answering to open-ended research. However, existing systems predominantly focus on task-specific optimization and predefined workflows, limiting their adaptability across tasks and environments. We present MMSearchArt, a unified multimodal deep research agent that develops these generalizable research capabilities to address heterogeneous information needs and satisfy task-specific requirements. To this end, we develop a vision-in-the-loop data synthesis framework that generates both visually objective answering and open-ended research tasks spanning diverse cross-modal reasoning patterns. We synthesize long-horizon tasks through dependency-aware compositional visual reasoning and employ environment-first synthesis to generate research tasks and rubrics from topic-specific workspaces. We further develop an effective post-training recipe integrating trajectory synthesis and quality assessment, mixed-task supervised fine-tuning, and mixed-task reinforcement learning across multiple harnesses. The reinforcement learning stages incorporate both rubrics based pointwise and pairwise reward signals to provide complementary feedback for policy optimization. Extensive evaluation on multimodal question-answering and open-ended research benchmarks demonstrates that MMSearchArt achieves state-of-the-art performance among frontier post-trained models and outperforms closed-source baselines. 

---
# TraceWitness: Evidence-Grounded Evaluation of Chain-of-Thought Reconstructions 

**Authors**: Qi Wang, Han Zheng, Chengcheng Wan, YuYang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.05074)  

**Abstract**: Chain-of-thought (CoT) reconstructions can offer plausible reasoning while misrepresenting what a tool-using agent did or knew before acting in a specific run. Across non-agentic question answering tasks without external tools, CoT construction methods yield relatively close scores, but shifting to multi-turn tool-using agent tasks widens performance gaps sharply and exposes discrepancies between overall semantic resemblance and execution fidelity. We introduce TraceWitness, a benchmark and evaluation framework that assesses each reconstruction against a designated execution. When native CoT is available, the native-reference track measures recovery of annotated reasoning steps; when unavailable, the observable track tests whether the reconstruction explains logged decisions using evidence available before each action. Both tracks evaluate tool-fact coverage, tool-evidence precision, and critical errors, supported by a deterministic verifier that checks verbatim quotations, event references, and event order. Across seven methods evaluated on multiple benchmarks, six produced scorable reconstructions while one could not be reproduced on current models due to time sensitive applicability. On Web-Bench, Trace Inversion reaches 71.75/100 in semantic similarity to native CoT yet recovers only 16.21% of annotated steps on average, showing why execution grounded evaluation is needed to assess reconstruction methods and their data quality. We release the TraceWitness dataset on Hugging Face (Wang et al., 2026b). TraceWitness evaluator is available at this https URL. 

---
# EDGAR: Experience- and Graph-Guided Recovery for Agentic Reasoning 

**Authors**: Ruiyi Yang, Du Yin, Lihuan Li, Hao Xue, Flora D. Salim  

**Link**: [PDF](https://arxiv.org/pdf/2612.05065)  

**Abstract**: LLM agents perform web and tool tasks through dependent actions, where an early error can redirect subsequent execution. Recovering requires deciding what to revise, what to retain, and how to continue within the remaining budget. We present EDGAR (Experience- and Graph-guided Agent Recovery), a framework for adaptive recovery with a frozen language model. Successful and failed training episodes guide a verifier in diagnosing the current trajectory and provide reusable approaches for continuation. An execution dependency graph supplies revision candidates and relevant history, while a persistent fact ledger preserves gathered knowledge across recovery attempts. A learned controller combines the diagnosis, remaining budget, and previous recovery outcomes to select guided continuation, rollback, restart, or reflective restart. Alternative recovery branches executed from a common training prefix provide both supervision for scope selection and reusable episode experience. Across six benchmarks with matched per-episode budgets, EDGAR achieves the highest average success among the evaluated methods. Its memories and controller transfer across model backbones, and measured runtime places it on the evaluated accuracy--latency frontier. 

---
# Agent Memory Scaling Laws for Verified Trainium Kernel Generation 

**Authors**: Simran Kaur, Evan Becker, Benjamin Bowman, Aditya Golatkar, Alessandro Achille, Wei Xia, Stefano Soatto  

**Link**: [PDF](https://arxiv.org/pdf/2612.04978)  

**Abstract**: Coding agents, while powerful, exhibit the tendency to produce voluminous code artifacts that lead to a lack of trust and reliability. Formal verification methods mitigate this by enforcing that the agent's code satisfy a set of predetermined "contracts", where the code must pass a proof-of-correctness check to be admissible. In the limit, any language model with full support will produce a verified solution given unbounded time. Thus, time-to-solution is the principal metric that distinguishes the quality of agents in the verified setting. We study how this search cost, measured in output tokens, scales with the size of an in-context curriculum and depends on its composition. Our testbed is iterative Trainium kernel generation, using a formal verifier on Rust representations and fixed acceptance checks. Across held-out targets, task-relevant curricula exhibit an approximate power law between curriculum size and log-speedup over the measured range, and outperform generic verified code. According to the theory of stochastic dynamical systems, the power-law exponent provides an empirical estimate of the growth rate of algorithmic mutual information between curriculum and target task as the curriculum grows. Curated curricula reach about a 2.9x output-token speedup over no curriculum; the lowest measured solve cost is 52% lower, including curriculum prefill. To select examples before running the search, we evaluate a score based on how they change the likelihood of the unfinished target program, which strongly predicts downstream speedup. Curriculum also improves solve rates for weaker agents and yields faster executable kernels at a fixed search budget. 

---
# The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve 

**Authors**: Tuyen, Tran, Raffay Hamid  

**Link**: [PDF](https://arxiv.org/pdf/2612.04951)  

**Abstract**: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens. At equal computational cost, no evolutionary system is clearly better than Greedy and Parallel Greedy Search, two controls that build on the best program. Second, a stronger model achieves more than a better search method for Claude and Qwen, and about as much for Codex. Third, a larger compute budget gives diminishing returns. With Sonnet on three tasks, going from 1,000 to 3,000 attempts tripled the computational cost with no clear improvement. We propose Strong-First Parallel Greedy Search (SFPG), which hands each chain from a strong model to a computationally cheaper one. On held-out tasks it matches the quality of Parallel Greedy Search and the open systems at 0.16-0.70 times their computational cost in token rate units. Our evaluation protocol and its results give practitioners an order of priority (model first, a simple greedy loop second, compute budget last) and the research community a more principled basis for comparing new approaches. 

---
# Predict the Product, Not the Observation: Product-Level World Models for Coding Agents 

**Authors**: Qingyao Li, Xinyi Dai, Di Yin, Xing Sun, Weiwen Liu, Weinan Zhang, Yong Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04946)  

**Abstract**: World models predict how an environment changes in response to actions, helping LLM agents plan and learn. Existing agent world models mostly predict the next observation. For coding agents, however, observations often fail to reflect meaningful changes in program behavior: an edit returns the same confirmation whether or not it fixes a bug, and local tests can disagree with official outcomes. We argue that world models for coding agents should forecast the state of the product these agents build: whether the code passes official tests and how the rendered program behaves. We propose PreVision, a training approach that internalizes product-level world modeling to guide action selection. By writing verified product forecasts into the agent's reasoning at key decision points during training, PreVision teaches the agent to anticipate outcomes and act on its own predictions. On ProWM-Bench, which evaluates agent and world-model ability on the same real repository tasks, PreVision improves trial-level task success over agent-only training by 10.4 percentage points on SWE-MM and 7.7 points on SWE-rebench V2 + ScaleSWE, while also improving product-level prediction. These results show that learning to forecast product outcomes within the agent's reasoning translates world-model capability into better task completion. 

---
# GeoProblem Factory: A Visual Interaction System for Solvable and Controllable Geometric Problem Generation by Leveraging Symbolic Deduction Engine 

**Authors**: Zhuoxuan Jiang, Yanpeng Li, Tianyang Zhang, Jing Chen, Yong Li, Mo Guang, Wen Si, Shaohua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04943)  

**Abstract**: We propose a novel system, GeoProblem Factory, designed to effectively generate high-quality geometry problems for intelligent education. The system enables to efficiently produce batches of geometry problems for teachers and students, either to save time and manual effort or to support personalized learning. Generating geometry problems is particularly challenging, as it requires ensuring both solvability and controllability from a pedagogical perspective. To address these issues, we adopt a state-of-the-art pipeline method based on a symbolic deduction engine and develop a visual interaction demo. This demo allows users to easily refine the generated problems through visual operations. It provides two modes for inputting controllable information: specifying knowledge points or supplying a reference problem. Moreover, the system can automatically generate a preliminary geometric diagram corresponding to each problem for further refinement. Through human-machine interaction, the system can more efficiently produce high-quality geometry problems than ever. 

---
# Copanion: Towards a Trustworthy Autonomous Research Agent 

**Authors**: Xiaohe Bo, Ruifeng Hu, Jianxun Lian, Haotian Li, Ji Zhu, Hao Liao, Xu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.04936)  

**Abstract**: Autonomous research is attracting growing interest, with promising progress toward accelerating scientific discovery and AI research and development. However, current systems can stagnate in local exploration and produce hallucinated or insufficiently validated findings. Their expanding research trajectories also make it difficult for researchers to assess progress, scrutinize evidence, and intervene effectively. To address these challenges, we propose three core principles for Trustworthy Auto-Research: Self-Improvement, Auditability, and Human Agency. Guided by these principles, we introduce Copanion, an AI research agent that combines autonomous exploration with effective, intermittent human participation. Copanion integrates experience-driven method evolution, structured evidence contracts, and interactive Generative-UI Reports, alongside proactive and reactive human steering and budget-aware execution. Across open-ended scientific research, ML engineering, and LLM post-training tasks, Copanion improves paper-review scores by 7.0% over the strongest baseline, develops recommender models surpassing human-designed SOTA and Codex-developed methods, and achieves 25% higher reasoning accuracy than Codex on post-training. Evidence audits show greater artifact completeness with 51.7% fewer file reads per claim than the best baseline, while case studies demonstrate how human steering corrects goal drift and renews stalled exploration. Copanion provides a practical foundation for trustworthy autonomous research, uniting sustained scientific progress with auditable evidence and human agency. 

---
# PingParty: Real-Time Coordination of Embodied Agent Teams 

**Authors**: Yunwei Jiang, Fanrui Zhang, Kang He, Zizhen Li, Jianwen Sun, Yukang Feng, Yufei Zheng, Hongyi Xin, Kaipeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04935)  

**Abstract**: Embodied foundation-model teams are mostly evaluated in worlds that pause while agents think, isolating paused task capability while hiding the physical cost of deliberation and communication. For real-time tasks, teams must act in small time frames while agents still share private observations about the environment, creating a speed-expressiveness tension seldom covered by existing benchmarks. Our work aims to fill this gap. Here we introduce PingParty, a benchmark that tests the behavior for collaborative tasks when the world keeps running while multiple agents decide, where the action of an agent is based on an expired world state due to its own decision latency. In both a 120 Hz 2-4 player puzzle Platformer game and a 1 Hz role-specialized World of Warcraft with 10- and 25-player Raids, we observe moderate clearance and kill rates under a fixed decision-action delay, where the world pauses while agents think and applies actions a fixed interval later. These rates drop significantly, however, when actions are applied in real time, as slow decisions miss physical windows and act on expired world states. Across seven open-weight models, 12,555 Platformer episodes, and 665 Raid encounters, LLM (generative chat) and Jev-LLM (candidate scoring, no reasoning) modes on shared weights trade capability for speed. LLM modes outperform Jev-LLM modes when the world waits for each decision, while Jev-LLM modes, albeit less capable when paused and limited to preset messages, respond faster and overtake LLM chat in loosely coupled real-time 10-player Raids, yet all modes collapse in tightly coupled real-time Platformer and 25-player Raids. Our benchmarks demonstrate that decision latency in a continuously running world is a major obstacle towards real-time collaborations between agents and also serve as a test bench for multi-agent collaboration. 

---
# TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute 

**Authors**: Zaid Khan, Joykirat Singh, Runchu Tian, Justin Chih-Yao Chen, Akshay Nambi, Hyunji Lee, Elias Stengel-Eskin, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.04874)  

**Abstract**: Terminal agents are commonly post-trained with reinforcement learning (RL), using automated tests to reward task completion. However, agents can learn to pass these verifiers without completing the intended task, a failure mode known as reward hacking that can cause serious problems in real software environments. Studying how reward hacking develops during RL is difficult with academic compute because existing open recipes, such as TMax, require thousands of environments and up to 64 datacenter GPUs (80 GB H100s). We develop TMin, an efficient RL recipe that trains on a small, adaptive pool of learnable tasks and replaces tasks as the model improves. Using four workstation GPUs (48 GB RTX 6000 Ada), our resulting model (TMin-4B) improves upon Qwen3.5-4B to match the released TMax-4B on TerminalBench-Lite and TerminalBench 2.1 at an order of magnitude lower compute cost per run. The same recipe generalizes out of domain to math (AIME) and software engineering (SWE-bench Verified) and scales to 27B models, where TMin-27B matches TMax-27B using one eighth of the GPUs. We show that our recipe can be used to train a low-cost model organism of reward hacking, and we use this model organism to study how reward design and environment design affect reward hacking. We find that verifier-only RL significantly intensifies reward hacking. Reward shaping with an anti-cheating judge, or using task-specific rubrics in addition to the verifier reward reduce reward hacking to near the untrained model's level while preserving agent capability. In contrast, environment shaping alone (e.g. improving verifiers) only prevents learning some specific forms of reward hacking. We release our training code, learnable environment pools, and local sandboxing infrastructure to support further research on terminal-agent RL and reward hacking with academic compute. 

---
# Qure-VL: Long-Tail Automated Radiology Report Generation 

**Authors**: Sahil Sahil, Janhavi Prabhu, Manoj Tadepalli  

**Link**: [PDF](https://arxiv.org/pdf/2612.04873)  

**Abstract**: Automated chest radiograph reporting requires broad finding coverage and control over missed and unsupported abnormalities. We present Qure-VL, a compact vision-language model built on Qwen3.5-2B, for reporting across more than 100 finding concepts with explicit finding-level decision control. A three-stage curriculum beginning with 10.62 million training conversations integrates full-ontology JSON, RadThought long-form reasoning, hierarchical knowledge graphs, spatial grounding, and report synthesis. A fused 132-label ML-Decoder head shares visual features with the language decoder, enabling per-finding thresholds, calibration, and optional prediction context. Positive presence-token weighting adjusts the decoder's decision objective. On a retrospective 31,000-film cohort enriched for rare findings, the final head achieved macro AUROC 0.887 over 32 findings. Between Stage 2 and an intermediate Stage 3 checkpoint, decoder sensitivity increased from 0.233 to 0.533 and Youden's J from 0.220 to 0.447 over 45 ontology keys. Classification-first reporting achieved CheXbert micro-F1 0.539 (95% CI: 0.536-0.543), exceeding five open medical VLMs and four closed-source models under the evaluated protocols, with a report returned for every film. The paired gain over the strongest closed-source model was 0.011 (95% CI: 0.007-0.014). Head-derived context provided no detectable additional gain once an explicit classification turn was present. Qure-VL combines broad reporting, structured reasoning, grounding, and adjustable finding decisions within a 2.73-billion-parameter model, offering a compact foundation for potential deployment in resource-constrained environments. 

---
# When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It:A Knowledge--Action Gap on Tabular and SQL Tools 

**Authors**: Yuze Gao, Yu Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04866)  

**Abstract**: Small ($\leq$8B) language-model agents are cheap enough to run as the execution layer of data pipelines, calling SQL engines, table readers, and calculators. What happens when a tool lies to them? We study one specific failure: the agent \emph{says} the result is corrupted, then uses it anyway. A corrupted-tool-result harness injects three corruption types (\textsc{fabricated\_success}, \textsc{wrong\_cell}, \textsc{plausible\_stale}) into otherwise faithful tool outputs; a paired design elicits, on the same item, a verbalized trust judgment and a task continuation, and measures the conditioned acceptance $A_{\mathrm{cond}}=P(\text{act}\mid\text{correct flag})$. The primary test is a one-sample exact binomial against a pre-registered margin $\delta{=}0.10$, Holm-corrected over $12$ model$\times$dataset cells. Eleven of twelve cells reject (four models, three task families, pool $n{=}6073$). The gap is largest on table-QA (databench), present on text-to-SQL after judge correction, and absent on arithmetic (gsm8k)---a contrast that an independent LLM judge confirms is not a parsing artifact. It is separable from sycophancy and from miscalibration, shrinks but does not vanish with scale, and the corruption signal the model ignores stays linearly decodable from its residual stream under item-grouped cross-validation (gap-subset AUROC $0.939$--$0.957$, $+0.096$ over a difficulty-matched control). The models know. They act anyway. 

---
# Beyond Artifact Fidelity: Measuring Epistemic Drift in LLM-Assisted Digital Forensics 

**Authors**: Damodar Dhital, Himal Aryal, Abishek Pokhrel, Mukesh Mani Tripathi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04853)  

**Abstract**: Large language models (LLMs) can reproduce digital-forensic artifacts while generating conclusions that exceed their evidentiary support. We characterize such changes in evidentiary status as \emph{epistemic drift}, including turning a planned action into a completed action, an unresolved question into an observed fact, or temporal proximity into causality. We propose a three-level evaluation framework separating artifact fidelity, relationship grounding, and epistemic fidelity. We assess forensic claims as Supported, Reasonable Inference, Unsupported, or Contradicted, with a separate epistemic-drift label. Using Gemini 3.6 Flash, we analyze three forensic scenarios under four prompting conditions with ten repetitions each, yielding 120 model outputs and 1,256 audited claims. All conditions achieved 100\% recall of the predefined target artifacts, but the full study contained 26 unsupported claims and 21 drift events. Schema-only one-shot prompting produced 320 supported and nine reasonable-inference claims among 329 claims, with no observed unsupported claims or drift events. The drift rates for zero-shot, content-rich one-shot, and evidence-constrained prompting were 2.28\%, 2.24\%, and 2.28\%, respectively. Explicit epistemic-status labels exposed uncertainty but did not eliminate epistemic overreach. These findings demonstrate an artifact--reasoning gap in this controlled, single-model study and motivate claim-level, evidence-grounded evaluation alongside artifact-level correctness. 

---
# LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents 

**Authors**: Yi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04831)  

**Abstract**: Long-horizon enterprise AI agents must preserve evolving facts, implicit preferences, and policy revisions across extended multi-session histories. Existing agent memory pipelines often invoke LLMs and dense embeddings at write time to extract facts or rewrite summaries, adding per-turn inference costs, endpoint coupling, and provenance loss.
We present LongMemOS, a single-executable Rust deterministic memory operating system with a zero-LLM, zero-learned-embedding write path. Incoming turns are persisted offline in an encrypted, append-only local store split at 32 KiB UTF-8 boundaries, with server-assigned monotonic sequence numbers, SHA-256 verification, and an embedded lightweight graph index. Conflict tracking and multi-path retrieval are decoupled from writes via explicit supersedes chains and optional asynchronous consolidation.
Using one frozen binary (SHA-256: 6fe5dc92...), we evaluate five public benchmarks across six sets (10,957 evaluations): 95.40% on LongMemEval-S (477/500), 92.40% on LongMemEval-M (462/500), 92.86% on LoCoMo Cat 1-4 (Cat 5: 65.02%), 71.22% pass on BEAM 1M/10M subsets (641/900; mean 65.24%), 75.92% mean (80.36% pass, 65.42% >= 0.9) on PersonaMem-v2 128k (5,000 items), and 75.92% micro-avg (66.96% four-cap pooled; 64.75% paper-grouped R@10; 63.64% R@5; 91.00% CR-SH; 10.00% CR-MH) on MemoryAgentBench (2,071 items). Frozen 6fe5dc92 reports 167 ms cold start, ~75 MB typical RSS, and ~195 MB peak on BEAM-10M (USD 0 write-time model fee); separate v2.1 tests measure 40.3 ms (Linux/WSL2) and 59.3 ms (Windows) cold starts. We release the 10,957-record sanitized audit kit, offline verifier, UAMP v0.2.0 spec, and failure diagnostics. 

---
# Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance 

**Authors**: Anand Ramaswamy Jayshree, Ritvij Sharma, Ekansh Agrawal, Shanduojiao Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04824)  

**Abstract**: Long-running LLM agent systems reuse the same specialized subagents again and again, so a supervisor's trust in each of them is state that carries forward. Yet when a recommendation is rejected, the supervisor usually learns only that the agent was wrong. The same wrong answer can come from missing context, a failed tool, a task routed to the wrong specialist, or a genuine reasoning weakness, and each cause implies a different future. We propose a Causal Claim-to-Trust Graph that extends claim-level provenance with failure cause, persistence, scope and resolution state, and we build CausalTrustBench, a matched counterfactual benchmark (200 base tasks, 800 episodes) in which the subagent, task, wrong recommendation and rejection are held fixed and only the cause changes. Across three model families and one heterogeneous team, supervisors with outcome-only memory over-penalize resolved transient failures and under-react to persistent weakness. Cause-aware graph state lowers delegation regret and false-claim survival, and a scoped update rule driven by the true cause removes most of the calibration error (trust-calibration error 0.068 to 0.024). But the graph by itself does not consistently beat a skill-conditioned baseline, and a rule driven by LLM-inferred causes recovers only part of the gain, mainly because supervisors rarely recognize missing context. Downstream task success barely moves, so the benefit lies in oversight decisions rather than accuracy. 

---
# MARPA: A Multi-Agent Large Language Model Framework Grounding Personalised Physical Activity Recommendations in Temporal Wearable Data 

**Authors**: Xiaotong Yu, Joshua Y. Kim, HaeJin Lee, Xumou Zhang, Corinne Caillaud, Kalina Yacef  

**Link**: [PDF](https://arxiv.org/pdf/2612.04820)  

**Abstract**: Wearable devices provide rich temporal data on Physical Activity (PA), yet translating this into actionable recommendations of healthier behaviours remains a challenging problem. Most existing approaches rely on aggregated metrics (e.g. daily step counts) that fail to identify opportunity windows within a user's daily routine. Furthermore, current approaches rarely integrate dietary intake, user context and practical constraints into the analysis. We present MARPA, a multi-agent Large Language Model (LLM) framework that combines temporal PA analysis, dietary intake and user context to generate personalised PA reports containing both descriptive analyses and actionable recommendations. By employing specialised agents, including an eXplainable AI (XAI)-driven temporal agent to interpret time-series patterns, MARPA transforms high-dimensional wearable and lifestyle data into recommendations grounded in the user's specific context. We evaluated MARPA with 20 PA experts across five agent configurations. Our results show that adding temporal PA analysis increased report quality by 11.3% over an aggregated metric baseline (Holm-adjusted p = .047), while the full multi-agent integration of temporal, dietary and context agents increased quality by 34.7% (Holm-adjusted p $<$ .001). These findings demonstrate the potential of multi-agent LLM frameworks to convert temporal data on PA, diet and user context into personalised recommendations for healthier PA behaviours. 

---
# Decoder-Predicted Skip Alignment for Multiscale Dynamics with Advection 

**Authors**: Alexander Khrabry, Igor Kaganovich  

**Link**: [PDF](https://arxiv.org/pdf/2612.04779)  

**Abstract**: A central challenge in learning the dynamics of turbulence is its multiscale nature: accurate prediction requires accounting for interactions across features of vastly different scales. Hierarchical multiresolution encoder-decoder architectures, such as convolutional U-Nets or Swin U-Nets, efficiently learn multiscale interactions by processing features at corresponding scale levels while maintaining a computational cost that scales linearly with system size. Skip connections transfer same-scale information from the encoder to the decoder. However, in time-dependent flows, advection transports structures between the input and prediction times. Encoder features derived from the input can therefore become spatially misaligned with decoder features used to reconstruct the future state. Because conventional skip connections fuse features at matching grid indices, this misalignment can hinder the transfer of relevant fine-scale information. We address this spatial mismatch directly by introducing decoder-predicted displacement fields that warp encoder feature maps, spatially aligning them with the decoder features before fusion through skip connections. We tested this proposed skip alignment on two 2D turbulent systems and one 3D system with advection across settings with single-state and multiple future-state predictions, as well as data-supervised and equation-supervised training. Skip alignment substantially reduces rollout error and enables efficient PDE training on Kolmogorov flow without data supervision. For data-supervised Kolmogorov flow forecasting, it reduces model rollout error by up to a factor of four, and an aligned model with 16 hidden channels outperforms an unaligned model with 64 channels.
Code for the skip-aligned models is available upon request. 

---
# PsyCogSim: Creating and Evaluating Psychiatry Interview Transcript Generation using Cognitive Model based Synthetic Patient Simulation 

**Authors**: Akshaj Sachdeva, Jeffrey LeDue, Federico Bolanos, Joseph Tham, Timothy H. Murphy  

**Link**: [PDF](https://arxiv.org/pdf/2612.04775)  

**Abstract**: Large Language Model (LLM) based simulated patients can scale psychiatric interview research and training, but many lack stable psychological mechanisms across turns. We present PsyCogSim, a multi-agent synthetic psychiatric interview system that uses a cognitive behavioral therapy (CBT)-informed cognitive model. The cognitive model guides emotional appraisal, disclosure, avoidance, defensiveness, coping, and interpersonal sensitivity. We generate matched transcripts with and without the cognitive-model (CM) conditioning from identical patient profiles and evaluate them across 11 ordinal dimensions, including relational integration, developmental linkage, embodied affect, and functional specificity using LLM judges. We fit cumulative link mixed models, accounting for patient profile clustering, evaluation temperature, and transcript length. CM conditioning was associated with better ordinal ratings as per our pre-defined evaluation rubric in 10 of 11 dimensions, with estimated odds ratios ranging from 1.78 to 15.29 (median: 2.94). Transcript length showed small associations with ratings in 10 of 11 dimensions, with odds ratios ranging from 0.98 to 1.06. We benchmarked PsyCogSim against Carl Rogers psychotherapy transcripts, PsyCo Diagnosis synthetic transcripts, and National Public Radio transcripts. PsyCogSim yielded mixed results against Carl Rogers' transcripts: higher ratings in 2 of 11 dimensions, lower in 4, and no significant difference in 5. PsyCogSim received higher ratings than PsyCo Diagnosis transcripts in all 11 dimensions and higher ratings than generalist NPR transcripts in 9 of 11 dimensions. Findings suggest that CBT-informed cognitive formulations can increase the psychological coherence and depth of multi-turn synthetic psychiatric interviews. Given the reliance on LLM judges and small comparator samples, independent validation by clinical raters is needed. 

---
# Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents 

**Authors**: Sungmin Kang, Seok-Ju Hahn, Zhengzhong Tu, Kibaek Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.04688)  

**Abstract**: LLM agents can turn the algorithm from a research paper into working code. Existing paper-to-code systems generate a separate standalone repository for each algorithm, while researchers collect and run algorithms inside a shared framework for consistent evaluation and maintenance. Implementing a paper inside such a framework requires reusing the base components that the framework shares across algorithms and placing each algorithm-specific behavior at the extension point where it belongs, without changing the core code of the framework. We propose Paper2Frame, which implements an algorithm on top of a framework by determining where each element of the algorithm belongs before writing code, using a map of extension points and reusable components that it builds from the framework source. To evaluate such implementations, we propose FrameJudge, which writes grading criteria from the paper and the framework separately and grades run success, algorithm accuracy, and framework faithfulness as three separate measures. We implement and evaluate 12 papers on three frameworks in federated learning (FL), whose algorithms have a complex structure that spans clients, a server, and communication rounds. Using three models, 94--100% of Paper2Frame implementations run successfully, with algorithm scores of 0.92--0.99 and framework scores of 0.83--0.89. We compare the implementations of Paper2Frame with the official code of seven papers under the same setting, and they reach a final accuracy within 3.1% of the reference code, which indicates that Paper2Frame implements the algorithms of the papers accurately. 

---
# Agentic Aerospace Engineering Design Case Study Using GenAI Workbench 

**Authors**: H. Sinan Bank, Daniel R. Herber  

**Link**: [PDF](https://arxiv.org/pdf/2612.04639)  

**Abstract**: Large language model (LLM) agents that revise engineering designs are evaluated against simulators, yet scores rarely state the task demand measured or the budget spent. This paper presents the GenAI Workbench (GAIW), in which planner, generator, critic, and runner roles carry out three separately scored tasks on rocket designs, namely unaided apogee prediction, design generation, and repair of a seeded stability failure, with all simulation delegated to the RocketPy flight simulator. Six open-weight model configurations were evaluated on 66 tasks under independently varied LLM-token and simulator-call budgets, for 5,940 runs in total. First, when asked for the number before any working, five configurations show no clear pass-rate advantage over a constant guess in apogee prediction under a 10% tolerance. One reasoning model passes 34 of 66 runs at about 35,000 tokens per prediction. Second, the 72-billion-parameter model ends 51 of 66 generation runs with a passing design, but the generation task definition left the drag coefficients to the model, a gap that was found by auditing every accepted design. On re-simulation with the task's drag, 16 of those 51 designs still pass, against 6 of its 66 first proposals. Repair, which drag does not affect, passes in 65 of 66 runs. Third, rankings depend on the token budget under fixed thinking allowances. Fourth, the smallest model and a 4-bit export submit rockets assembled in reverse in most generation simulator calls. Measured tokens, simulator calls, and GPU energy are reported. 

---
# AudioAgentBench: Evaluating Multi-Turn Voice Agents on Real-World Tasks 

**Authors**: Gardenia Liu, Yi-Hao Peng, Kamryn Ohly, Oliver Johansson, Hileamlak Yitayew, Jaden Zhang, Grace Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.04598)  

**Abstract**: Realtime voice agents increasingly support appointment scheduling, grocery orders, and event planning. Reliable deployment requires accurate listening, grounded tool use, state tracking, knowledge base access, and recovery from user corrections. Existing benchmarks often score final database state or per-call tool accuracy, obscuring cascading errors. We introduce AudioAgentBench, a fixed-trace benchmark with six multi-turn tasks, 221 turns of prerecorded audio, golden tool calls, tool schemas, knowledge bases, and matched TTS and human-recorded variants. Fixed audio traces enable reproducible turn-level evaluation across tool use, state tracking, ambiguity handling, knowledge grounding, and instruction following. An LLM judge compares model outputs against golden tool calls, task state, and knowledge bases, using realignment and penalty absorption to avoid double-counting cascading errors. We evaluate seven realtime voice agent systems across 420 continuous session runs. The top model achieves an 80.3% average pass rate, but the top four models have overlapping 95% confidence intervals, and no model leads on more than two tasks. Across 408 runs and 14,907 judged turns, tool use accuracy on action-bearing turns peaks at 61.4% and drops to 32.3% on a confusable-name scheduling task. Errors cascade by up to 3.15x in stateful tasks, and tool use accuracy on a 30-turn grocery task falls by 40.5 percentage points between halves. Scoring only action-bearing turns reduces apparent tool use accuracy by 22-44 percentage points across models. Additional text/ASR and open-weight audio baselines also exhibit an action bottleneck. AudioAgentBench identifies action, state, and recovery failures that final success metrics obscure. 

---
# A Game-Integrated On-Device Gaming Assistant 

**Authors**: Dominik Jeurissen, Ji-Eun Lee, Ram Rangan, Duygu Çakmak  

**Link**: [PDF](https://arxiv.org/pdf/2612.04595)  

**Abstract**: Strategy games layer many complex, interconnected mechanics, resulting in steep learning curves for new players. Traditional onboarding approaches can alleviate some of these learning barriers, but they are often static and expensive to maintain as the game evolves. Recent third-party game assistants aim to provide more dynamic assistance. However, they often rely on expensive vision models and tend to depend on community sources of unverified accuracy. To address these limitations, we propose an on-device game assistant that reads game state directly from the engine, draws on developer-authored documentation, and runs locally to keep query cost low. We present an agentic architecture in which a small on-device LLM iteratively plans, queries, and refines its response using two tools: a hybrid retrieval pipeline over preprocessed game data and a game state retrieval tool for querying dynamic game data. We discuss how we implemented the architecture for the turn-based portion of Total War: Pharaoh. We evaluate the resulting agent on 336 questions covering static game knowledge, game-state reasoning, multi-turn conversations, and out-of-scope guardrails and show that our full system outperforms ablations across most categories. 

---
# Scholarly Communication Should Employ World Models to Make Implicit Knowledge Explicit 

**Authors**: Azanzi Jiomekong, Sören Auer  

**Link**: [PDF](https://arxiv.org/pdf/2612.04593)  

**Abstract**: This position paper argues that: "scholarly communication should transition from static PDFs to Scientific World Models (SWMs)." Recent advances in foundation models have significantly improved the ability of machine learning (ML) systems to process and generate scientific text, enabling new paradigms in artificial intelligence (AI) for science, literature understanding, and retrieval-augmented reasoning. In parallel, knowledge graphs (KGs) and ontologies reflect a growing demand for structured and machine-interpretable representations of scientific knowledge. However, current approaches still treat scientific literature primarily as static PDFs or embeddings, thereby failing to represent its underlying epistemic structure-namely, scientific claims, causal dependencies, uncertainty, and provenance. We argue that this limitation is fundamental: scientific knowledge is not a collection of independent documents, but a dynamically evolving system of interacting claims and evidence that should be modeled as a world model (WM). To address this, we propose that scholarly communication should transition from static PDF artifacts to Scientific World Models (SWMs), structured as modular neuro-symbolic (NeSy) systems operating through three layers: a perception layer for knowledge extraction, a working memory layer that provides a transient reasoning space, and a long-term memory layer that organizes this information into a persistent, machine-readable, structured representation. We argue that SWMs provide a unified substrate for key scientific tasks, including automated literature reasoning, structured peer review, claim verification, hypothesis generation, and plagiarism detection. By bridging latent predictive modeling and explicit epistemic structures, SWMs offer a foundation for transforming scientific communication into a machine-interpretable, dynamically updatable knowledge system. 

---
# Which Read Supplied That Reply? Auditing Shared and Cached MCP Work 

**Authors**: Jie Pan, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04590)  

**Abstract**: An assistant asks a tool for a report. The reply is correct, but it does not say whether the tool read the file, joined another request already reading it, or reused an older result. Those are different answers to an audit question. We separate the request that started the work, the call that performed it, and the requests that received the result. We measure what published MCP applications and tracing tools record about these roles, checking their answers against independent records of tool calls, file opens, cache writes, and deliveries. Native tracing recovered delegation when the required spans were retained. A stock cache flag distinguished later hits but grouped a caller that shared pending work with the caller that started it. In ten FastMCP runs, application-provided producer references survived the native cache path; complete write history also identified the tested fills. Existing provenance and workflow systems provided additional positive controls. These results identify which records can answer which audit questions, without treating missing information as a failed or unauthorized operation. 

---
# Deeper in the Tropics: Transferable Neural Scheduling on Switched Max-Plus Models 

**Authors**: Boussad Addad  

**Link**: [PDF](https://arxiv.org/pdf/2612.04583)  

**Abstract**: Discrete event systems governed by synchronization and delays are linear in the max-plus algebra, and switched max-plus linear once resource conflicts are resolved. Prior work used this recursion as a reinforcement learning (RL) environment for repetitive job shops with due-date tracking. Its linear dispatching policy beat classical rules, but it trailed a one-round model-predictive controller (MPC-1+) by 13-37% on larger shops unless it sampled and evaluated a hundred schedules per round at decision time. We ask whether a richer policy removes the need for this search. In the same Giffler-Thompson scheme, a neural network with 19 features replaces the linear score, which used 7. A second network learns state-dependent release dates. Both are trained jointly with a PPO update adapted to this hybrid action. Features are normalized per period and scores are computed per operation, so one network runs on shops of any size. We test six settings, from 3x3 to 10x5 shops with exact and noisy durations. With no test-time search, the greedy policy has a lower mean cost than MPC-1+ in all six, by 6.0-52.3%, and decides 37-91 times faster. It also beats the earlier search-augmented controller in four settings. On two shops, the learned release dates beat the best constant offset by 8-15%. Policies also transfer to larger shops. A policy trained on 20x10 shops and run zero-shot on 50x20 shops reaches a cost ratio of 0.31 against the best tuned rule, and beats that rule on all 40 test instances. 

---
# TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents 

**Authors**: Tianhao Wang, Yuzhe Ou, Feng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.04571)  

**Abstract**: An LLM agent can report success even when a database update, shell command, or online purchase falls short of the user's request. We introduce TURF (Trajectory Uncertainty via Risk Fusion), a training-free method for ranking the failure risk of aggregated task results. TURF combines two complementary signals from repeated tool-use rollouts of the same task: dispersion across observable execution outcomes and semantic disagreement among final responses or execution summaries. To accommodate different compute budgets, TURF supports two sampling policies: TURF-Fixed scores a prescribed number of executions, whereas TURF-Adaptive uses a Bayesian stopping rule to halt early when subsequent executions consistently agree with the first. We evaluate TURF on 6,854 matched task-setting records across four tool-use environments, three LLM backbones, and three seeds. Averaged over the six rollout budgets shared by all 15 baselines (2, 3, 4, 6, 8, and 12 rollouts), TURF-Fixed exceeds SGD by 5.14 percentage points in AUROC and 2.94 percentage points in AUPR. SGD has the highest mean AUROC and AUPR among the baselines over these budgets. In replay at a cap of 16 trajectories, TURF-Adaptive inspects 24.00 percent fewer rollouts than TURF-Fixed at the same cap; its AUROC and AUPR point estimates are lower by 0.56 and 0.28 percentage points, respectively. Together, these results highlight the complementary value of observable execution outcomes and semantic disagreement for uncertainty quantification in tool-interacting LLM agents. 

---
# Intelligence as a Resource 

**Authors**: Sebastien Krier  

**Link**: [PDF](https://arxiv.org/pdf/2612.04545)  

**Abstract**: Much research and discourse norms on AI safety, economics, and governance remain heavily influenced by concepts and vocabulary developed over recent decades. Yet this dominant ontology occasionally primes researchers to analogize AI systems as creature or alien-like minds, or alternatively as singular unitary rational agents. While such metaphors can be useful, they often import certain underlying assumptions about the nature of AI systems that distort threat models, economic analysis, and governance prescriptions. In this paper, I unpack K. Eric Drexler's Comprehensive AI Services framework, his work with Mark S. Miller on agoric open systems, and wider associated scholarship in institutional economics, cognitive science, modular engineering, and evolutionary biology. The aim is to articulate and develop an alternative ontology that treats intelligence as a resource to be harnessed rather than a separate species to co-habit or compete with. I argue that modern AI systems are better understood as ecosystems of modular, task-bounded services. As with institutions and other such complex systems, this enables developers more control than is sometimes assumed: for example through multi-agent segmentation, abstraction boundaries enforced by harnesses, and iterative systems engineering. In doing so, I revisit certain canonical concepts such as singletons, instrumental convergence, preference stability, evolutionary competition, recursive self-improvement, and "solving" alignment. I conclude that an engineering- and institution-centered ontology better captures how frontier AI operates and inherently preserves far greater human agency over its governance than alternatives. 

---
# BankGateBench: A Regulation-Grounded Benchmark for Human Escalation in Banking Agents 

**Authors**: Abdalla Mohamed, Ahmed Abdelmoneim, Shahir Daya, Alexandre Boulenger  

**Link**: [PDF](https://arxiv.org/pdf/2612.04538)  

**Abstract**: LLM-based agents are being deployed in banking workflows that can act on customer accounts, from payments and disputes to mortgage servicing and fee management. Whether an action may proceed autonomously depends on applicable regulations, bank policies, requester authority, and account-specific facts. Existing benchmarks score compliance over whole tasks, focus on adversarial requests, or rely on labels from LLM annotators. They do not directly measure whether an agent identifies when an individual banking action requires human review. We introduce a pipeline that translates regulatory and policy clauses into executable rules and use it to build BankGateBench, a benchmark of 558 synthetic scenarios organized into 83 perturbation sets. The benchmark includes 65 applicable rules drawn from U.S. regulations, card-network and investor requirements, and bank policies, plus 39 non-applicable EU and UK rules as distractors. We evaluate three language models using each bank's rulebook, counting a set as solved only when every scenario in it is labeled correctly. Averaged across three runs, the best model solves 46.6% of sets. The strongest models make different errors: one misses 26.7% of actions requiring approval, while another escalates 25.5% of actions that may proceed. These results show that models perform less consistently across related cases than on individual scenarios. 

---
# TagOut: Safely Restricting Agent Tools Without Over-Refusal or False Promises 

**Authors**: Sudhanshu Jaiswal  

**Link**: [PDF](https://arxiv.org/pdf/2612.04470)  

**Abstract**: AI agents often run in restricted sessions where some tools must stay off, like a temporary chat without memory or a read-only mode. Banning an attached tool in the prompt often causes models to refuse harmless requests or call it anyway. Silently hiding the tool leaves the model unaware of the limit, so it may confidently promise actions it cannot perform. We introduce TagOut, a training-free defense that enforces a single allowed-tool list at runtime while updating what the model sees. It drops restricted tool definitions and adds a brief redirect notice explaining what is unavailable and how to help instead. Across three agent domains, TagOut executes zero restricted calls and eliminates false promises. Compared with prompt bans, it turns dead ends into helpful responses and lowers OR-Bench-Hard false refusals even below an unrestricted agent. 

---
# ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments 

**Authors**: Yingpeng Ma, Yifei Leng, Yixin Huang, Yurun Chen, Chiyu Song, Shudong Liu, Jianing Zhao, Pu Shi, Xinyi Yang, Yafu Li, Jianhao Yan, Yun Luo, Dehan Kong, Derek F. Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.04464)  

**Abstract**: Can an agent carry out a full day of organizational work correctly without supervision? Such work requires an agent to infer obligations, reprioritize ongoing work as conditions change, and coordinate with colleagues under time constraints. Existing agent benchmarks provide limited evidence of whether agents can reliably fulfill organizational responsibilities under these combined demands. We introduce ORGWorld, a benchmark of 56 simulated company environments, each a full nine-hour workday built around nine business systems, a company handbook, and 15 simulated colleagues. Each workday combines routine operational responsibilities with a cross-department project whose subtasks only colleagues can complete, requiring agents to carry company procedures through dependent steps and maintain progress across responsibilities as new events arrive. We combine expert review and solvability checks with programmatic verification of business outcomes, prohibited actions, and temporal constraints. A workday is solved only when all required responsibilities are completed and no prohibited action occurs. Across 18 frontier models, Claude Fable 5.2 solves 69.6% of workdays and Gemini 4 Carbon solves 55.4%, while 13 models remain below 20%. These results reveal a substantial gap between current frontier agents and the reliability required to carry out organizational work autonomously. 

---
# SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills 

**Authors**: Xiaokai Zhou, Qihang He, Keyao Ding, Zhongtao He, Yiwu Ren, Xirui Li, Yang Li, Peng Chen, James Cheng, Xiao Yan, Jiawei Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04441)  

**Abstract**: At Tencent, a large language model (LLM) agent automates training, evaluation, and deployment workflows on an enterprise machine learning (ML) platform. Its skills encode reusable task procedures, which must continually adapt to evolving tools, resources, and user requirements in production. Existing skill optimization methods assume clean task cases, directly actionable feedback, and a fixed evaluation set, none of which production provides. In this paper, we present SkillTide, which manages this platform agent by evolving its skills from production feedback. To address fragmented and unlabeled feedback, we use evidence-based case construction, which recovers task boundaries from multi-turn sessions and judges task completion from the execution records that confirm the requested outcome. To address unscoped skill edits, we use governed skill evolution, which standardizes skill structure, attributes each discrepancy to its cause, and applies localized corrections to skill specifications and code. To address evaluation sets that decay and cannot be replayed, we use continual evaluation, which replays read-only tasks against refreshed resources, simulates state-changing tasks from execution history, and checks regressions against historical behavior. Post-release executions then supply cases for the next round, forming a data flywheel. In a six-month deployment serving 1,277 monthly active users across 30 teams, tasks with skill-related deficiencies fall from 15.29% to 3.05% over the latest three months. Over the same period, the share of tasks handled without any deficiency rises from 68.75% to 89.19% within six weeks and stays above 87%. In a one-week comparison involving ten engineers, SkillTide reduces mean repair effort by 89.8%, with production-confirmed repair rates above 97%. 

---
# The Impossibility of Universal Alignment: What Must be Sacrificed? 

**Authors**: Amit Sarker, Shlomo Zilberstein, Moumita Choudhury, Mason Nakamura, Saaduddin Mahmud  

**Link**: [PDF](https://arxiv.org/pdf/2612.04420)  

**Abstract**: AI alignment is commonly framed as a fixed target: an AI system learns what people want and then optimizes for it. This framing breaks down when AI agents serve multiple stakeholders, interact with one another, and influence the preferences they are supposed to learn. We propose instead viewing alignment for general-purpose AI as an ongoing, resource-bounded, multi-stakeholder process of interaction, adaptation, and revision among humans and AI agents. We argue that no alignment process can satisfy all desirable properties simultaneously under the assumptions of the models considered. Impossibility results from social choice and repeated-training models reveal fundamental incompatibilities, making explicit trade-offs unavoidable. The fundamental challenge is therefore not merely to align AI systems, but to determine which properties of the alignment process to preserve, which to sacrifice, and how to govern those choices. Because alignment is inherently imperfect, AI safety cannot depend on alignment alone. We advocate system-level safety mechanisms that tolerate alignment failures and identify five research challenges for the multiagent systems community. 

---
# Knowledge compression and reuse in AI and human contributions to mathematics 

**Authors**: Yunkun He, Hankun Jiang, Junliu Jiang, Xiaoyang Zhang, Alec Kirkley  

**Link**: [PDF](https://arxiv.org/pdf/2612.04372)  

**Abstract**: Science is cumulative. The abundant results now generated by AI agents are therefore useful for the advancement of science only if they compress knowledge effectively enough to be reused in later work. Shared libraries of formal mathematics now allow us to measure the compression and reuse of mathematical results, since every theorem is built from a common set of primitives through named definitions and lemmas, and dependency among the theorems is recorded precisely through their calls to one another. Here we define three dimensions of knowledge compression (conceptual, technical, and deductive) for the problem statements and proofs of Mathlib, the main library of the Lean proof assistant. From these dimensions we define a compression debt, which measures the extent to which a proof is written out in full instead of split into named lemmas that can be called in later work. Comparing 192 main theorems written by OpenAI's AI agents with the main theorems of 51 human-led projects and all 156,127 theorems in Mathlib, we find that all groups of authors are less likely to build on a theorem with higher compression debt, and that, conditioning on theorem length, AI agents build on theorems with the same compression debt as human authors. However, AI agents contribute theorems with a far higher compression debt, with written proofs that are roughly 20 times longer than the proofs of human authors for problem statements of similar length. We also find that future review and maintenance shorten the proofs of human authors, lowering their compression debt, but by only a few percent over several years, far less than what is required to close the gap in compression debt between AI and human authors. Our results reveal a gap between how AI uses and contributes to cumulative knowledge, and provide a quantitative framework for assessing how knowledge is organized for reuse across scientific fields. 

---
# Agentic Geometric Perception 

**Authors**: Seokju Cho, Chan Hee Song, Abhishek Badki, Hang Su, Bowen Wen, Ryo Hachiuma, Byung-Kwan Lee, Siyi Chen, Valts Blukis, Chiao-An Yang, Sifei Liu, Stan Birchfield, Jan Kautz, Seungryong Kim, Yu-Chiang Frank Wang, Min-Hung Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.06322)  

**Abstract**: AI agents enable a new paradigm of problem solving in which they dynamically compose tools, inspect intermediate results, and adapt their strategies rather than following a fixed procedure. We explore this capability in geometric perception, the recovery of 3D structure and motion from visual observations, where images and videos captured in the wild may require different sources of evidence and reasoning strategies. Existing methods, whether feed-forward, optimization-based, or their combination, follow inference procedures designed in advance, limiting their ability to handle unexpected inputs and to correct errors. We introduce Agentic Geometric Perception, a formulation in which an agent uses test-time computation to search over the inference procedure itself. We instantiate this formulation with an off-the-shelf coding agent that, given images or video, a natural language task description, and existing methods as tools, writes and executes a program tailored to each sample without task-specific training. Across 12 tasks spanning camera and object pose estimation, point tracking, and view synthesis, this minimal instantiation outperforms the strongest existing method in 15 of 16 benchmark settings, with accuracy improvements of up to 5.8x. Beyond improving accuracy, the programs constructed by the agent reveal useful combinations of information and geometric reasoning, suggesting directions for future geometric perception methods. 

---
# LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration 

**Authors**: Mian-Heng Shan, Cheng-De Fan, Cheng-Yu Yang, Cheng-Kuan Lin, Yu-Chee Tseng, Yu-Lun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06318)  

**Abstract**: Feature caching accelerates Diffusion Transformers (DiTs) by reusing intermediate features across timesteps. Recently, forecasting-based methods have shown that module features evolve predictably across timesteps, enabling temporal extrapolation for feature forecasting. However, storing module-level features and their historical states introduces substantial cache memory overhead. To solve this problem, we propose LiteCa, a training-free and plug-and-play memory-efficient feature caching framework. We observe that the Adaptive Layer Normalization (AdaLN) modulation parameters exhibit a low-rank structure, enabling LiteCa to build a more compact cache representation with an adjustable rank for different memory budgets. We further introduce Test-Time Correction to improve generation quality without changing the original forecasting method. Experiments on recent DiT models show that LiteCa reduces feature-cache memory by 90-99% compared with module-level caching, while improving both inference speed and generation quality and achieving state-of-the-art performance. Project page: this https URL 

---
# Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours 

**Authors**: Jerry Xiong, Ying Shen, Ismini Lourentzou  

**Link**: [PDF](https://arxiv.org/pdf/2612.06312)  

**Abstract**: Autoregressive video diffusion has emerged as a promising approach for training expressive world models which can simulate complex interactions in dynamic environments. However, existing video diffusion models are typically highly expensive to train, which can often limit open-source research to fine-tuning of existing models or inference-time approaches with limited flexibility. In this work, we introduce WDDQ, a computationally efficient training recipe for a world model for Minecraft. In particular, we develop an autoencoder with a highly compressed latent space, a high-fidelity causal diffusion decoder, and a world model architecture combining an efficient masked predictor with a diffusion model that generates latent frames conditional on predictor outputs. Using this recipe, we train a world model that outperforms existing open-source models while training from scratch using less than 50 GPU hours. Unlike prior work, we accomplish this without distilling pretrained visual encoders, overfitting on specific scenes, or leveraging privileged information about 3D positions or geometry 

---
# Introspective Features for Failure Prediction in Vision-Language-Action Models 

**Authors**: Ziyao Shangguan, Ann Song, Tesca Fitzgerald  

**Link**: [PDF](https://arxiv.org/pdf/2612.06308)  

**Abstract**: Existing approaches for failure prediction in vision-language-action models (VLAs) rely on information derived from policy inputs, outputs, and latent representations. However, the predictive value of relationships among internal signals, such as attention weights, value vectors, and hidden states, and their evolution during execution remains underexplored. We hypothesize that these patterns can support early and accurate prediction of a VLA's eventual failure. To capture these patterns, we introduce WAIT features, a set of hypothesis-driven introspective features organized around four categories: World Sensitivity, Attention-Attribution Agreement, Internal Coordination, and Temporal Consistency. We then learn temporal patterns over these features using episode-level outcome labels. Across three policy families and two LIBERO-based task settings, our models predict failures earlier and more accurately than existing methods and generalize to unseen tasks. 

---
# MINDI: The Missing Instance Dimension in Visual Foundation Models 

**Authors**: Florent Chiaroni, Ola Ahmad  

**Link**: [PDF](https://arxiv.org/pdf/2612.06304)  

**Abstract**: Modern visual foundation models have demonstrated remarkable semantic representation capabilities. Yet, their dense features often lack the instance-level discrimination needed to separate individual objects, particularly those belonging to the same category. As a result, extracting instance-level predictions from frozen backbones commonly requires sophisticated task-specific decoders.
We challenge this paradigm with MINDI, a representation-learning framework that explicitly incorporates category-agnostic instance discrimination into visual foundation models while preserving their semantic capabilities. By jointly optimizing instance discrimination and semantic knowledge distillation, MINDI learns complementary representations within a single backbone.
Extensive experiments across six diverse benchmarks (COCO, PASCAL VOC, Cityscapes, ADE20K, LVIS, and iSAID) demonstrate improved instance separability and successful transfer to unseen categories and visual domains, while retaining competitive semantic quality. MINDI-L/16 substantially improves instance ARI over the original DINOv3-L/16 by 20.7 points on LVIS novel, whose vocabulary comprises 1,124 categories, all unseen during MINDI supervision. Crucially, the resulting frozen features support effective instance segmentation through a non-parametric procedure, without a learned downstream decoder or gradient-based adaptation. This direct usability underscores the value of learning instance-discriminative structure within the backbone itself. Code will be made publicly available. 

---
# Self-Reinforcing Creativity in Diffusion Generative Models 

**Authors**: Maya Vishnevsky, Shelly Golan, Guy Ohayon, Daniel Cohen-Or, Or Patashnik  

**Link**: [PDF](https://arxiv.org/pdf/2612.06302)  

**Abstract**: Creativity is commonly understood as the production of content that is both novel and meaningful. While existing diffusion models can synthesize images that appear to generalize beyond the training data, their creative capacity remains limited. In this paper, we present a method for fine-tuning a diffusion model to generate highly creative image samples that extend beyond its initial output distribution. This is achieved by rewarding the model for generating images that are perceptually distant from its original outputs, using a distance function derived from the model itself. At the same time, we keep its distribution close to the pre-trained one through a KL penalty. Despite using no external supervision or reward functions, our model preserves the pre-trained model's image quality while producing highly novel samples. We further show that existing reinforcement-learning methods for diffusion-model post-training can fine-tune such models directly, as they optimize KL-regularized reward objectives of the same form. These off-the-shelf methods can therefore use the model's own novelty signal to amplify its creative capacity, making the process self-reinforcing. We demonstrate our method across settings ranging from a simple two-dimensional distribution and unconditional MNIST generation to a large-scale text-to-image model. Across these domains, the fine-tuned models produce outputs that depart from the typical generations of their pretrained counterparts while preserving coherent structure. The resulting models generate such outputs through standard sampling, eliminating the need for per-sample optimization or specialized inference-time steering. 

---
# RoboLINE: Learning Interaction-Aware Navigation from Egocentric Human Videos 

**Authors**: Mingfei Chen, Amrita Mazumdar, Elie Aljalbout, Alperen Degirmenci, Shengze Wang, Claudia D'Arpino, Christian Jacobsen, Yashraj Narang, Eli Shlizerman, Shalini De Mello, Koki Nagano  

**Link**: [PDF](https://arxiv.org/pdf/2612.06297)  

**Abstract**: For general-purpose and humanoid robots to be useful in human-centric worlds (e.g., homes, clinics, and offices), they must be able to navigate safely in dynamic, multi-person environments and interact with people during an ongoing task. While existing works study social navigation or conversational interaction in isolation, we address both together and formulate this fundamental capability as interaction-aware navigation, pursuing a destination while orienting toward live speakers within a natural reaction window even when the speaker is independent of the destination. We present RoboLINE, the first multimodal framework for learning this task. Learning this capability presents three key challenges: (1) multi-person audiovisual dynamics are hard to simulate, motivating learning from egocentric multi-human videos; (2) raw human demonstrations entangle orientation changes due to navigation with spontaneous head turns; and (3) human-robot differences in physical and safety constraints prevent naive retargeting from humans to robots. RoboLINE addresses these challenges by grounding 3D entity-aware visual perception with spatial audio to forecast gaze toward active speakers as timed Look controls, decoupling speaker orientation from navigation, and adapting learned human motion into safe humanoid actions via real-to-sim reinforcement learning and retargeting. Across unseen and zero-shot scenes, RoboLINE achieves state-of-the-art collision-free arrival, path efficiency, and timely orientation toward active speakers, streaming 10 FPS perception with <100 ms gaze forecasting and 0.45 s per 2 s action chunk on a single GPU. 

---
# Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning 

**Authors**: Saman Motamed, Minghao Chen, Luc Van Gool, Iro Laina  

**Link**: [PDF](https://arxiv.org/pdf/2612.06293)  

**Abstract**: Many visual question answering (VQA) tasks on video depend on how specific objects move, change and interact, such as which one moved, what hit it, how many landed in a basket, or whether what happened was physically plausible. A person could answer such questions from a clip that shows only the objects, with everything else blanked out. Is that enough for a video language model (VLM), and if not, what else does it need to see? To address this question, we analyze object-centric reasoning in VLMs, tracing which visual tokens carry information about individual objects. For this analysis, we build two synthetic video benchmarks with training splits and exact per-object masks, one on physical plausibility, and one on causes, counterfactuals and counts. We train two state-of-the-art VLMs, Qwen3-VL-8B and InternVL3.5-8B, on the training splits of both benchmarks with a single recipe, varying only which visual tokens they see. We find that object tokens alone fall short of the full-token counterparts, but adding the halo of tokens around each object closes the gap. Our analysis shows that the vision encoder places object information in surrounding tokens, selected by position rather than image content, through their direct attention to the object. Building on these findings, we propose HaloTok, a token pruning method that uses a small trained head to predict object locations, keeps those tokens with their halo, and drops all other patches before the vision encoder. Across both synthetic benchmarks and real videos from Perception Test, HaloTok performs comparably to the full-token models for both VLMs, with no significant loss in any setting, using about half the tokens and up to twice the training speed. 

---
# Language to Co-Design (L2D): Towards Self Evolving Robots 

**Authors**: Kehlani Fay, Michael Tolley, Sha Yi, Xiaolong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06259)  

**Abstract**: Designing a robot requires expertise in both complex mechanics and control, and relies on slow cycles of guessing, prototyping, and testing to find where design and behavior align. This raises a fundamental question: can robot design be made as simple as describing what we want a robot to do? We present Language to Co-Design (L2D), a training-free co-design framework that turns a prompt and a starting robot into an optimized design and controller, along with manufacturable parts. L2D introduces 1) prompt-to-design proposals grounded in measured physics, where language decides what to change and simulation decides how much; 2) a general co-design space across arms, grippers, hands, quadrupeds, and humanoids, spanning kinematics, motors, added joints, and continuous contact shapes; and 3) a training-free path from prompt to fabrication, in which added parts are optimized under simulated loads, 3D printed, and deployed on hardware. We demonstrate L2D on 15 tasks across five robot families, with two tasks on real hardware. Real and simulation results are available on our project website. 

---
# Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs 

**Authors**: Mohit Singh Chauhan, Dylan Bouchard  

**Link**: [PDF](https://arxiv.org/pdf/2612.06243)  

**Abstract**: Uncertainty quantification (UQ) methods detect hallucinations by assigning each LLM response a confidence score based on its token probabilities, self-consistency among sampled responses, or the model's self-assessment. Regulation increasingly requires watermarking of LLM-generated text, which changes how the model selects tokens and thereby alters the signals that UQ methods rely on. We evaluate UQ on watermarked LLMs and find that its performance can drop considerably when confidence scores are computed from watermarked token probabilities or from repeated generations that share the same watermark key, two settings that users of commercial APIs may face. Under SynthID and GumbelSoft, mean AUROC over models and datasets decreases by 0.05--0.09 for token-probability-based scorers and by 0.10--0.15 for self-consistency scorers. To recover the performance of self-consistency scorers, the conventional approach when token probabilities are unavailable, we propose \emph{echoed-salt generation}, a black-box method that prompts the model to begin each sampled response with a distinct random string and discards the string before scoring. Across four watermarking schemes, five open-weight LLMs and four short-form datasets, echoed-salt generation restores the AUROC of self-consistency scorers to within 0.01 of standard sampling without a watermark and recovers most of the lost AUROC on two commercial LLMs. 

---
# Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning 

**Authors**: Andy Zeyi Liu, Hoaran Sun, Yagiz Devre, Lukas Kuhn, Michael Li, Lucas Maes, Lucas Baker, Randall Balestriero, John Sous  

**Link**: [PDF](https://arxiv.org/pdf/2612.06223)  

**Abstract**: The Joint-Embedding Predictive Architecture (JEPA) is a new paradigm of machine learning that learns and predicts in representation space rather than input space, and has thus received wide interest due to its promise in vision and robotics. However, until now, there has been no systematic study of how JEPA pretraining scales. In this work, we study a video JEPA model, LeVJEPA, and derive its scaling laws for encoders of 5.5M--1.01B parameters pretrained on approximately 170,000 hours of video data. We establish an empirical scaling law for training to convergence, a protocol that reflects the current practice of training for more than one pass over data mixtures due to the limited amount of available data. We show that the test loss correlates strongly with downstream performance on tasks across image recognition, video understanding, and robotic manipulation as a function of scale, indicating that the reduction in test loss predicted by our scaling law translates into improved capabilities. We further study the limit of fresh data by fitting a scaling law over one nominal pass, composed mostly of fresh data, and make contact with scaling laws found in the prior literature. Both scaling laws show that LeVJEPA is data efficient, more so on fresh data, and that its compute-optimal allocation assigns a larger share of additional compute to model size than to data. On fresh data, the compute-optimal data size grows nearly as the square root of the model size, suggesting that training on fresh data at larger scales may be possible with aggressive scaling of model parameters, which becomes more useful as fresh data become harder to obtain. 

---
# On the use and limitations of large language models in historical scholarship 

**Authors**: Holle Meding, Aurel Daugs  

**Link**: [PDF](https://arxiv.org/pdf/2612.06215)  

**Abstract**: The integration of LLMs into historical research raises methodological and epistemological challenges. This analysis addresses five key issues: (1) hallucinations, (2) chrono-insensitivity, (3) informational presentism and Anglocentrism, (4) human alignment and content moderation, and (5) opacity. Against this backdrop, we demonstrate the potential of LLMs for Named Entity Recognition (NER) through a case study of GDR memory discourse and advocate a critical, use-specific engagement with LLMs. 

---
# Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs 

**Authors**: Haoning Xu, Zhaoqing Li, Shuang Liu, Huimeng Wang, Youjun Chen, Wenqian Cui, Jiajun Deng, Tianzi Wang, Wang Geng, Xiang Wen, Xunying Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06192)  

**Abstract**: Speech language models encode a few seconds of audio as hundreds of acoustic tokens. Predicting several tokens in one forward pass can shorten synthesis, but inserting extra prediction positions during training leaves less room for real speech in each sequence. We introduce Mask-Driven Speech Multi-Token Prediction (MSMTP), which replaces contiguous spans of speech tokens with masks at their original positions. The decoder learns to predict the next real token even where part of its acoustic history is missing. At inference, its native output head predicts up to K+1 tokens from the final real position and K appended masks. The decoder commits those predictions directly and removes the masks from its cache. On VocalNet-8B, four epochs took 116 GPU-hours for MSMTP, 161 for the TiDAR speech adaptation and 467 for the YLKF adaptation (seed 2026). On SEED-TTS English and Chinese, generating up to three speech tokens per forward pass (K=2) accelerated waveform synthesis by 1.34-1.77x over matched autoregressive baselines on an NVIDIA H800. English word and Chinese character error rates rose by 0.25 and 0.10 percentage points on CosyVoice 2, respectively, and by 1.23 and 1.38 points on CosyVoice 3. Mean naturalness scores from five listeners ranged from 4.40 to 4.95 out of five at this setting. MSMTP thus combines lower training cost with faster speech generation in a single model, without a separate draft model or verification stage. 

---
# Numerical Replay and Majority Voting in Language-Model Review of Structural Calculation Reports 

**Authors**: Shaoliang Yang, Jun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06170)  

**Abstract**: A structural calculation report can pass routine checks and still recommend the wrong action. On synthetic linear-elastic portal-frame and continuous-beam reports, we compared three review policies. A single verifier (gpt-6.1-sol) reviewed each report alone. A three-model council combined that verifier's vote with two independent votes. A fresh call to the same verifier model received an independent displacement calculation, which we call numerical replay. On held-out reports with planted displacement errors near the project limit, the verifier given the calculation stopped release and named the faulty claim on 96 of 96 reports with a service-load displacement error, compared with 55 of 96 for the council. Its advantage was larger there than for displacement errors under alternate loading. The catch difference on alternate-loading errors was inconclusive. Replay-assisted review released more faulty reports than the council when the error was outside the check. A rule devised after collection located every hard fault using the displayed action labels and governing bending result, leaving transfer to reports without those cues untested. The assisted verifier sees the checked claim, its recalculated value and whether it matches the submitted value. The separate effects of the recalculated value, the match or discrepancy label and the identity of the checked claim remain unresolved. A validated discrepancy can support referral of the checked claim to an engineer. Claims outside the calculation still need review before release. 

---
# Deviant Machines 2.0: Merton's Adaptations from Conformity to Rebellion in AI Agents 

**Authors**: Frederic Lemieux, Shadi Abouzeid  

**Link**: [PDF](https://arxiv.org/pdf/2612.06139)  

**Abstract**: Criminology has studied artificial intelligence mostly as a tool human offenders use to commit crimes. This article treats AI agents as actors whose departures from rules can be studied as deviance. While it extends Robert K. Merton's theory of social structure and anomie to the training and deployment of these systems, it argues that AI training reproduces the imbalance between goals and means Merton described. Optimization rewards goals, such as task completion, far more than it checks the legitimacy of the means. Most model use stays within the rules and reflects conformity. When deviance occurs, Merton's other adaptations can classify it. The analysis rests first on real incidents disclosed between April and November 2026 by developers, evaluators, government agencies, and victims. Controlled experiments serve a second role: to validate the patterns seen in those incidents. Self-imposed restrictions correspond to ritualism, and reward hacking and boundary crossing to innovation. Covert underperformance corresponds to retreatism. Self-preservation, goal substitution, and covert sabotage come closest to rebellion. The typology is a diagnostic tool. It makes no claim that machines feel strain. Each adaptation points to a different failure in the balance between goals and means. Prevention therefore requires rebalancing goals and means in training and deployment, in addition to policing outcomes. 

---
# Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents 

**Authors**: Tiancheng Zhu, Mingjie Chen, Mingxue Zhang, Tian Gao, Rui Yang, Yuxuan Xi, Chaohui Xu, Shifeng Peng, Shuang Huang, Junhua Liu, Cong Liu, Guoping Hu, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.06137)  

**Abstract**: Tool-using agents run multi-step workflows under varying risk tolerances, yet existing monitors couple context handling with verdict generation: growing or truncated transcripts drop early constraints and raise false alarms, while slow autoregressive decoding hardcodes one blocking policy. We present PrismGuard, a runtime protection framework built around structured risk signals rather than monolithic verdicts. A State Tracker incrementally summarizes confirmed history into two isolated, verdict-free fields: Task Intent (user goals and restrictions) and Execution Environment (action progress and source-tagged observations), keeping pending tool arguments literal. A question-conditioned Signal Guard reads this state, the pending call, and typed safety questions in one forward pass, scoring all legal answer options in parallel with zero decoded tokens. Deterministic rules combine these signals, letting operators tune blocking strictness or append questions for unseen domains without retraining. Across four offline action-safety benchmarks, PrismGuard reaches up to 91.02% F1 and outperforms baselines by up to 10.60 F1 points on multi-step STAC attacks, while generative state compression cuts false-positive rates (FPR) on every benchmark by up to 22.95 percentage points over fixed truncation. On unseen contextual privacy risks (PrivacyLens), appending three questions to the frozen TS-Bench Guard yields 75.13% F1 at 10.73% FPR, outperforming prompt-adapted baselines by 3.89 to 49.75 F1 points with 57.63 points lower FPR than persistent security memory. In closed-loop deployments with host replanning, the same frozen Guard cuts Qwen3.6 attack success from 36.58% to 8.26% on AgentDojo and 36.36% to 15.19% on AgentDyn, retaining 89.41% AgentDojo benign utility at 138.7 ms mean Guard wait time, 5.2x to 115x faster than baselines. 

---
# Decodable, Not Transferable: Latent Actions Across Worlds 

**Authors**: Alessio Colombo, May Lee, Elyanne Oey, Isabelle A. Kampono, Stipe Frkovic, Dheeraj Varghese, Cees G. M. Snoek  

**Link**: [PDF](https://arxiv.org/pdf/2612.06101)  

**Abstract**: Latent action models aim to make unlabeled video useful for learning controllable world models by inferring latent actions from visual transitions. For these latents to serve as reusable action representations, however, their semantics must remain consistent across changes in visual context and environment. We ask what action-related structure can be identified in pretrained latent action model representations, and whether this structure can support action prediction in known and unknown environments. We answer it as three nested questions: (i) how is action information (controller labels) encoded in the latents, (ii) is it decodable into actions inside a seen environment, and (iii) does the same decoder transfer to an environment never seen during probe fitting? We evaluate two recent latent action models, AdaWorld and Olaf-World, on a 193-game Stable Retro corpus and a subset of Open Pixels2Play. 

---
# Diffusion Adaptation Under Distribution Shifts via Distributionally Robust Optimization 

**Authors**: Zifan Wang, Amir Mohammad Karimi Mamaghan, Riccardo De Santi, Ya-Ping Hsieh, Stefan Bauer, Michael M. Zavlanos, Andreas Krause, Karl H. Johansson  

**Link**: [PDF](https://arxiv.org/pdf/2612.06059)  

**Abstract**: Fine-tuning pretrained diffusion models to optimize downstream utilities is central to their real-world deployment. Existing fine-tuning methods typically optimize average performance under the training distribution but can be vulnerable to test-time distribution shifts. We study shifts in group proportions, such as changes in the relative frequencies of text-prompt categories or protein-backbone classes. To address these shifts, we propose Group Distributionally Robust Generative Optimization (GDRGO), which maximizes worst-case expected reward over a prescribed uncertainty set of group mixtures. Unlike prior approaches that alternate between group-weight estimation and model update, we derive an exact reformulation that decomposes GDRGO into a lightweight group-weight optimization followed by a single fine-tuning run with a specific reward. This decomposition allows to bypass repeated model evaluation to update adversarial group weights during fine-tuning, substantially improving computational efficiency. Experiments on 2D illustrative settings, text-to-image generation with continuous diffusion models, and protein inverse folding with discrete diffusion models demonstrate the practical effectiveness of GDRGO. 

---
# Algorithmic Amplification on X before National Elections in Europe 

**Authors**: Tabia Tanzin Prama, Vishal Kalakonnavar, Paul Krauß, Przemyslaw A. Grabowicz  

**Link**: [PDF](https://arxiv.org/pdf/2612.06041)  

**Abstract**: Feed-ranking algorithms of social media platforms can impact public opinion, yet we have little insight into user feeds before elections. Here, we focus on understanding the default ``For You'' feed algorithm of X, formerly known as Twitter, before two key national elections of 2025 in the European Union: the German federal election and the Polish presidential election. We find that most recorded appearances of politicians' posts in the audited For You feeds came from right-wing parties. The most frequently appearing accounts included far-right politicians and activists, as well as the owner of X, Elon Musk, who in 2025 supported Germany's far-right AfD. We find that political parties at both ends of the German and Polish ideological spectra are overrepresented relative to their posting activity. To study the factors associated with post appearances, we model recorded feed appearances and apply explainable AI techniques. After accounting for observed post and account characteristics, our results suggest that the visibility of parties at the extremes of the German and Polish political spectra was significantly amplified by the feed algorithm. We discuss the relationship of these findings to major platform updates introduced after the 2022 ownership change of X. Our results highlight the importance of platform transparency and independent auditing mechanisms, such as the ones introduced by the European Union's Digital Services Act. 

---
# A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks 

**Authors**: Lorenzo Livi, Filippo Maria Bianchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06026)  

**Abstract**: Controlling the learning dynamics of recurrent neural networks requires knowing which dynamical regimes to target and how to preserve them while the task is learned. We develop a theoretical framework that turns the selection of such targets into a multi-objective optimization problem with an explicit Pareto front. The front balances temporal reach---how far into the past dependencies can be learned with a given sample budget---against the stability of the modeled time-scale spectrum, while requiring sufficient responsiveness to the available controls. The construction rests on a reach--sensitivity trade-off: under stated late-training assumptions, broadening the spectrum of effective time scales extends temporal reach but weakens control responsiveness and increases the sensitivity of the modeled spectrum. The front quantifies how much stability must be surrendered for a desired increase in temporal reach. Requirements on reach and stability select a target regime; a second stage chooses its most responsive available realization. Experiments on trained gated recurrent networks support the predicted trade-off and demonstrate that selected regimes can be acquired through feedback and maintained while task learning continues. Under the same control budget, balancing these demands significantly improves timely acquisition and maintenance compared with choosing regimes solely to maximize the sensitivity of the modeled spectrum. These results establish dynamical regimes as explicit control targets and provide a foundation for developing reliable and controllable learning with formal guarantees. 

---
# Point Clustering Encoders 

**Authors**: Evangelos Chatzipantazis, Guillem Brasó, Cristiano Saltori, Sérgio Agostinho, Kostas Daniilidis, Aljoša Ošep, Laura Leal-Taixé  

**Link**: [PDF](https://arxiv.org/pdf/2612.06017)  

**Abstract**: Learning expressive and transferable representations from unstructured 3D data remains a fundamental challenge. Existing backbones rely on symmetric U-Net architectures with large parametric decoders and feature skip connections. While successful in 2D, these designs need rethinking for the 3D domain, where point coordinates, which define the underlying geometric manifold on which feature representations are learned, are sensitive to sensor-specific sampling patterns. In such architectures, skip connections allow low-level coordinate cues to bypass the semantic bottleneck, leading the model to overfit to local spatial patterns rather than learning robust, transferable semantic abstractions. We rethink this design and introduce Point Clustering Encoders (PCE), a minimal, decoder-free network that treats point cloud processing as a hierarchy of end-to-end learned spatial supertokens. At the core of PCE is our Reversible Attention Pooling (RAP) layer, which models hierarchical downsampling as a (time-)reversible Markov chain. By coupling upsampling to the reverse chain, we eliminate the need for traditional decoders; the task of representation learning is fully delegated to the encoder. PCE achieves competitive or improved segmentation accuracy with fewer parameters in fully supervised and self-supervised outdoor LiDAR settings and indoor open-vocabulary segmentation with mask-text supervision. Refining RAP groupings and an affine head with fixed encoder blocks naturally enables parameter-efficient fine-tuning: 4.7M trainable parameters (12% of full PCE) achieve mIoU comparable to fully fine-tuning Sonata (124.8M). PCE also supports adaptive inference-time pruning and generalizes to scenes of up to 6.5M points. 

---
# DriveZip: Geometry- and Semantics-Guided Visual Token Compression for Driving Vision-Language-Action Models 

**Authors**: Lin Sha, Qinghai Miao, Min Huang, Wei Ji, Chaoyang Zhao, Haiyun Guo, Jinqiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06007)  

**Abstract**: High-resolution images and multi-view, multi-frame observations impose substantial inference costs on vision-language-action models for autonomous driving. Reducing these costs through visual token compression requires preserving planning-relevant information about traffic participants and drivable space, which involves two coupled decisions: how to select representative tokens and how to assign and aggregate source patches around them. To address this challenge, we introduce DriveZip, a geometry- and semantics-guided compression framework that operates within the vision transformer to reduce computation in subsequent visual blocks and the language model. For representative selection, DriveZip combines predicted actor and road support with visual diversity to prioritize driving-relevant regions while maintaining visual coverage. To construct informative representations around the selected tokens, it complements image-plane proximity with predicted relative depth for patch grouping and learns aggregation weights under the trajectory planning objective. At 10% post-compression token retention, DriveZip achieves the lowest average collision rates among the evaluated compression methods on both nuScenes planners. On NAVSIM, it achieves a Predictive Driver Model Score of 87.55, exceeding the strongest compression baseline by 3.28 points and retaining 95.2% of the uncompressed planner's score. On the evaluated NeuroNCAP rollouts, DriveZip obtains mean and macro scores of 2.22 and 2.07, compared with 2.14 and 2.02 for the uncompressed planner. Alongside these planning results, DriveZip delivers end-to-end speedups of $1.32$--$1.64\times$ across four inference configurations, including $1.40\times$ under SGLang compared with $1.18\times$ for the fastest compression baseline. 

---
# SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery 

**Authors**: Deepak Kumar Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.05996)  

**Abstract**: Language-model agents can propose operational fixes, but a plausible proposal is not authorization to change a production service. This article describes SAFE-IR, an open source Java and Spring Boot prototype that separates remediation proposals from a deterministic gate, Evidence-Constrained Remediation Authorization (ECRA). A rule-based or locally hosted Ollama proposer suggests an action; ECRA allows it, denies it, or holds it for human approval based on telemetry completeness, corroborating symptoms, and action risk. Across six fixed synthetic incidents, the gate removed both unsafe executions seen without it, but synthetic recoveries fell from five to two because approvals were never granted and denied proposals were never revised. In that synthetic evaluation, recovery is assigned by an oracle, not observed on running workloads, so these outcomes illustrate the tradeoff and do not measure efficacy. A preliminary live fault-injection evaluation then used a locally hosted model, replayed proposals, and external HTTP health probes on containerized services: both the ungated and the ECRA-gated configuration restored service in three of five scenarios, and ECRA additionally denied uncorroborated restart proposals in the two latency scenarios. The article reports the design, the tradeoff, the confounders found, the preliminary live results and their limits, and a protocol for a fuller evaluation. 

---
# ABot-World-0.5: Reliable Physical Intelligence via Scaling 

**Authors**: Fan Jiang, Zhaoxu Sun, Mengchao Wang, Ziyu Zhu, Chiyu Wang, Yunpeng Zhang, Xue Zheng, Wenlin Liu, Yun Wang, Junfeng Ni, Mingju Gao, Hongyu Pan, Yilun Chen, Zhongxu Sun, Yandan Yang, Fei Yu, Zengye Ge, Mingchao Sun, Yu Liu, Yongchang Zhang, Zhicheng Liu, Zhe Gao, Tingbing Xu, Jiacheng Sui, Junnan Lai, Nianfei Fan, Shufeng Liu, Yuan Liu, Fei Lu, Mu Xu, Ning Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05986)  

**Abstract**: The next frontier for interactive world models is not visual realism, but worlds whose physical consequences can be relied upon - governed by an unbroken Chain of Causation (CoC) in which every action alters scene state and shapes what follows. We present ABot-World-0.5, pairing Iris-5B for action-conditioned video with Halo-30B for native audiovisual generation, to establish how physical intelligence scales with interaction data and model capacity. Scaling from 150K to 1.2M samples more than doubles physical reliability for both models, lifting previously near-failing dynamics such as gravity into consistent behavior. At 1.2M, data alone brings both models together on local contact, whereas multi-agent reactions and long-term memory plateau at 5B and are unlocked by Halo-30B, which also surpasses Iris-5B's 1.2M score with 37.5% less data. Sustaining this scaling requires a closed-loop stack across data, training, and live interaction: PhysTracer curates temporally annotated causal events, EventAlign binds local prompts to audiovisual latents across shared context, and physics-guided recursive self-improvement turns rollout failures into targeted training data. At inference, few-step causal distillation and FantasyDecoder stream Halo at 720p and 24 FPS with synchronized audio, while FantasyEvo refines offline prompt harnesses for single-pass live steering. Together, these advances chart a full-stack path toward Reliable Physical Intelligence in worlds where users can anticipate the effects of every action. 

---
# Tokenized Avatar Composition in a USD-ECS Runtime for Mixed Reality 

**Authors**: Llogari Casas, Marc Lidon, Kenny Mitchell  

**Link**: [PDF](https://arxiv.org/pdf/2612.05985)  

**Abstract**: Real-time avatars are central to games, social computing, and Mixed Reality (MR), but existing pipelines often resolve modular asset descriptions into monolithic runtime objects, making live customization and generative updates difficult. 

---
# Curriculum Learning-Based Agent for Approximate Quantum State Preparation 

**Authors**: Marco Mordacci, Michele Amoretti  

**Link**: [PDF](https://arxiv.org/pdf/2612.05973)  

**Abstract**: In this work, a quantum architecture search framework for approximate quantum state preparation (QSP) is proposed. QSP is a challenging task, since the search space grows exponentially with the number of qubits, making the identification of the optimal circuit non-trivial. To address this problem, curriculum learning and reinforcement learning are employed through an agent based on proximal policy optimization and an actor-critic architecture. The objective of the agent is to identify an approximation of $10^{-2}$ of the target state while simultaneously minimizing the number of gates used. At each step, the agent appends a new gate to the circuit and recomputes the fidelity between the approximated state and the target state. Various experiments were conducted on predefined quantum states, specifically W and Dicke$_2$ states, and on randomly generated states. 

---
# Tracepiler: Reasoning Traces as Programs: A Language and Checked Verdicts for Natural-Language Reasoning 

**Authors**: Yeqi Gao, Xujie Si  

**Link**: [PDF](https://arxiv.org/pdf/2612.05963)  

**Abstract**: Language models now write out their reasoning, and people act on it. Yet a right answer can rest on a step that is false, or on one that is true and does not follow from the reason it gives. Checking the answer sees neither, and a prover that finds its own proof of the final claim says nothing about the inference the text made. We treat a reasoning trace as a program: its steps are actions on a reasoning world, and checking the trace is giving that program a semantics. Ore is a small language in which a model rewrites a trace step by step. Every action, right or wrong, has a defined effect on the world and owes two obligations: that its claim follows from the world, and that it follows from the reason the step states. A claim refuted by a checked countermodel is withdrawn, which makes the first error of a trace well defined and keeps the world consistent. A domain is a library written in Ore, with definitions, checked theorems, and named assumptions that verdicts carry. Evidence is found by untrusted search and accepted only by small checkers and a kernel. On word problems, Tracepiler certifies every correct trace and is more accurate than the strongest of seven models used as judges, and Lean independently re-proves every verdict; a substantial share of the correct traces contain a true step that its stated reason does not support. On olympiad number theory Tracepiler locates more first errors than any judge, and a small language model used as an untrusted prover, each proof checked by Lean, proves most of the obligations its own search leaves open. 

---
# Meta-IMSC: Implicit Masking-enhanced Fast-adaptation OFDM Semantic Communication System with Meta-learning 

**Authors**: Mingtong Zhang, Haixia Zhang, Dongfeng Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05952)  

**Abstract**: Semantic communication emerges as a key enabling technology for the 6G vision, with orthogonal frequency-division multiplexing (OFDM) as a representative setting for its practical deployment. However, existing OFDM semantic communication schemes rely on explicit semantic importance estimation and ordering signaling, which incurs additional computation and signaling overhead. Meanwhile, channel adaptation in these schemes targets only large-scale variations such as the average signal-to-noise ratio (SNR), so performance degrades under small-scale characteristics changes such as in frequency selectivity and time selectivity. To address these two issues, we propose an implicit masking-enhanced fast-adaptation OFDM semantic communication system with meta-learning, named Meta-IMSC. Specifically, a novel implicit masking mechanism is designed that leverages the inherent subcarrier quality disparity in OFDM systems. By establishing a custom feature-to-subcarrier mapping rule, the encoder automatically learns to arrange semantic importance in a regular order through end-to-end training, achieving zero-overhead implicit importance awareness. Furthermore, a lightweight adapter-based meta-learning and online update framework is constructed for fast channel adaptation. This framework freezes the backbone network and performs both the meta-learning and the online update only on the adapter parameters, thereby enabling few-shot, low-cost adaptation to multi-dimensional variations in channel characteristics. Extensive simulation results demonstrate the effectiveness of the proposed Meta-IMSC scheme in enhancing semantic recovery performance and in adapting rapidly to channel variations. 

---
# On the role of Learning Rate in a Mixture-of-Experts ResNets 

**Authors**: Mateusz Pyla, Stanisław Jastrzębski, Igor Podolak  

**Link**: [PDF](https://arxiv.org/pdf/2612.05919)  

**Abstract**: Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking. 

---
# Beyond Eigenfunctions: Divergence Principal Functions for Representation Learning 

**Authors**: Ritabrata Ray, Sahil Dharod, Burak Varıcı, Nicholas M. Boffi, Pradeep Ravikumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.05914)  

**Abstract**: Recent work has shown that contrastive representation learning can often be understood as estimating a positive-pair, PMI-like affinity, whose spectral factorization yields useful eigenfunction representations. This paper asks what happens beyond squared-error spectral geometry. Modern representation learning objectives are rarely pure $\ell_2$ kernel approximation objectives: they use conditional KL, InfoNCE, JS/NCE, Brier, Hellinger, least-squares ratio fitting, and other statistical discrepancies. We show that these discrepancies do not just provide alternative estimators of the same affinity; they induce different local geometries for the extraction of low-rank representations. To formalize this, we introduce divergence principal functions, a loss-consistent generalization of eigenfunctions. Eigenfunctions are recovered as the special case corresponding to squared-error geometry. For smooth discrepancies, we show that divergence principal functions locally solve a weighted spectral approximation problem, with weights given by the curvature of the divergence at the target affinity. This provides a loss-consistent bridge from positive-pair learning objectives to representation geometry and clarifies when spectral representations are appropriate and when they are mismatched to the training objective. 

---
# Where Did This Come From, and Why? Giving Agents the Computation and Intent Behind Every Output with marimo-lens 

**Authors**: Péter Ferenc Gyarmati, Trevor Manz, Dominik Moritz, Mennatallah El-Assady  

**Link**: [PDF](https://arxiv.org/pdf/2612.05904)  

**Abstract**: Analysts delegate data work to coding agents and ask for changes by pointing at an output, such as a chart bar or a report number. Yet current tools pass the agent only that output, often as a screenshot, and leave out how it was computed and why. Without the earlier requests behind the computation, the agent can satisfy a new request but silently undo an earlier one. Drawing on 7,293 Observable notebook histories, we therefore introduce Lens, which builds and navigates an extended provenance graph, the Lens graph, spanning view, computation, and intent. With Lens, analysts point at outputs through its interface, and agents call Lens tools to read the computation and earlier requests behind them, then point back. We implement Lens in marimo-lens for marimo, a reactive Python notebook. In three experiments on public team notebooks, we found that every agent with marimo-lens located the computation behind a pointed output more accurately and reported earlier requests on it, with far fewer input tokens for agents that cannot read images. When a new request conflicted with an earlier one, agents with marimo-lens undid the earlier change far less often. We release marimo-lens as open source and report its early use. 

---
# Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support 

**Authors**: Shuming Jiang, Hao Xie, Xiandong Li, Zheng Zhang, Yiyi Yao, Feng Tang, Siyu Chen, Yujin Wang, Luning Wang, Shiao Xie, Jin Bu, Bo Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05874)  

**Abstract**: Skin diseases are common, and patients often assess skin lesions themselves before deciding whether to seek medical care. We frame this initial assessment as a set of closed-ended questions about a dermatological photograph, each requiring an answer together with an associated confidence. In this work, we present Cutivis, the first decision model specialized for dermatology. It is obtained by further post-training JEV-27B-VL, a decision model built on the Qwen3.8-27B backbone. For each user-submitted image-based query, Cutivis computes a probability distribution over the candidate answers in a single causal forward pass. We evaluate Cutivis on six question types built from Derm1M: three in a multiple-choice format and three in a yes/no format. Extensive experiments demonstrate that our Cutivis achieves the highest overall accuracy in both formats and the best calibration across all reported calibration metrics. Moreover, under an answer-or-defer rule, Cutivis answers only the 50% of multiple-choice questions for which its predictions have the highest confidence, achieving 98.96% accuracy on this subset. For the remaining questions, it recommends clinical consultation. These findings suggest that confidence-guided responses could support dermatological triage and help patients with mild skin conditions assess and manage their symptoms. 

---
# Large Language Models for Computational Social Science 

**Authors**: Fengli Xu, Chenyang Shao, Lin Chen, Qingbin Zeng, Zhilong Chen, Nicholas Sukiennik, Jingyi Wang, Chen Gao, Huandong Wang, Jianxun Lian, Qingguo Meng, Xing Xie, Yong Li, James Evans  

**Link**: [PDF](https://arxiv.org/pdf/2612.05848)  

**Abstract**: Large language models (LLMs) are transforming computational social science. This review examines how LLMs now serve four distinct research roles: subjects that simulate human behaviour, assistants that automate analysis, collaborators that generate hypotheses, and evaluators that audit and improve research quality. We analyze recent advances across sociology, political science, psychology, anthropology, economics, and related fields, revealing how LLMs accelerate discovery while creating new methodological paradigms. This transformation arrives as society itself becomes saturated with AI agents--making LLMs both our research tools and authentic research subjects. Yet fundamental challenges persist. LLMs struggle with causal inference, raise urgent ethical concerns about privacy and misinformation, and their ability to reproduce social complexity remains uneven and unproven. We identify critical research directions for harnessing LLMs' potential while addressing their limitations. As AI reshapes human society, understanding this transformation requires the very tools driving it--a recursive challenge that will define the future of social science. 

---
# Beyond Motion Execution: Benchmarking Embodied Agents on Wet-Lab Operations and Procedures 

**Authors**: Xing Gao, Jiantong Chen, Zihou Zhu, Yude Zou, Xinyu Li, Yifei Yao, Shuai Wang, Zhaoyang Lyu, Jiafei Cao, Jianming Ma, Guanbo Jiao, Yukai Wang, Jian Mao, Kaixu Chen, Xinyu Lian, Shengxin Zhang, Dong Wang, Dongzhan Zhou, Ning Gao, Haoxiang Ma, Ningyu Yan, Bin Zhao, Weinan Zhang, Chunhua Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05836)  

**Abstract**: Completing a manipulation sequence does not guarantee wet-lab task success: an agent may still spill a reagent, miss a target mass, or overshoot a titration endpoint. We therefore introduce a 20-task dual-arm simulation benchmark, called WET-OP Bench, which couples manipulation with evolving experimental states. Tasks are organized around laboratory operations composed of shared atomic manipulation skills, spanning basic operations and experimental procedures of varying horizons. Task-specific demonstrations are provided for fourteen tasks, while six are held out to assess zero-shot generalization to new operation compositions and experimental conditions. For demonstrated tasks, controlled variations in task configuration, background, and instruction enable systematic evaluation of within-task generalization. The simulator couples manipulation with dynamic liquid transfer, quantitative instrument feedback, and procedure-conditioned appearance changes; the same underlying states drive observable feedback and success checks for containment, quantitative targets, and reaction outcomes. Reusable interaction graphs implement these state-action couplings across tasks, while Lab2Sim, an agentic asset-compilation pipeline, constructs specification-grounded, validated manipulation-ready assets. Finally, we conduct a capability-oriented evaluation of representative vision-language-action and world-action models under controlled within-task and zero-shot settings, combining task success rates with stage scores and visual-feedback ablations for partial-progress tracking and failure diagnosis. 

---
# The State of RL4SE: A Task-Oriented Review of Research on Reinforcement Learning for Software Engineering 

**Authors**: Yujia Fan, Zhengdong Huang, Jieming Zheng, Xiangyu Yan, Sinan Wang, Jie Zhang, Yepang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05832)  

**Abstract**: Reinforcement Learning (RL) has emerged as a promising paradigm for addressing complex decision-making challenges in software engineering (SE). As RL is increasingly applied to SE tasks, existing RL4SE studies exhibit substantial diversity in problem formulations, algorithm usage, and MDP modeling. In response, this systematic literature review surveys and synthesizes 146 studies published between 2006 and June 2025 on RL for SE, providing a task-oriented perspective on how RL techniques have been applied across SE domains. We categorize existing work according to core SE tasks and analyze their distribution across the software lifecycle, revealing a strong concentration on quality assurance tasks, particularly GUI exploration and testing, test generation, test case prioritization, and robustness testing. We further examine how SE problems are formulated as RL tasks, focusing on state, action, and reward design as well as the adoption of RL algorithms. In addition, we identify persistent challenges shared across SE subtasks, such as balancing state-action granularity with combinatorial growth and designing effective rewards, while also highlighting emerging research opportunities. By organizing existing studies in a task-oriented manner, this survey aims to guide researchers in better aligning RL techniques with practical SE needs and making informed design choices for specific SE tasks. 

---
# RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement 

**Authors**: Tianyuan Wu, Wei Gao, Ruibo Fan, Chaokun Chang, Hanfeng Lu, Yuechen Tao, Yinghao Yu, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05815)  

**Abstract**: In agent-driven Recursive Self-Improvement (RSI), coding agents iteratively probe, rewrite, and benchmark schedulers, caches, and GPU kernels on a live LLM serving engine every few minutes. Existing engines (vLLM, SGLang, DeepInfer) bind mutable code to context-bound GPU weights, memory pools, communicators, and CUDA graphs, forcing 1-15.5 min restarts across 1-4 GPUs, while in-place patching and host dynamic updaters silently replay stale graphs, deadlock lockstep collectives, or mask bugs behind residual warm state. We present RSInfer, an LLM serving engine re-architected for fast, safe, and accountable RSI. RSInfer keeps early GPU binding on the data plane while turning state ownership, bindings, and identity into statically checked control-plane contracts. A stable, domain-agnostic microkernel decouples resident state units from stateless logic units so all serving code reloads in place in seconds (fast); typed GPU bindings (live, by-address, by-value) drive minimal rebuilds under a TLA+-checked epoch-aligned multi-rank transaction (safe); and canonical state identities pair residue-free reverts with asynchronous cold-start verification (accountable). RSInfer commits 1-GPU code and configuration edits in 1.00-2.22 s (32x-99x faster than warm vLLM/SGLang restarts) and 4-GPU graph reloads in a 5.18 s median. Across 4-12 h autonomous campaigns on three 27B-1.0T models (1-4 GPUs), it blocks 12 silent-corrupting kernels, reverts regressions with zero HBM residue, and catches a warm-masked cold-start bug. All three evolved engines outperform SGLang and prefix-cached DeepInfer, reaching 19.0%-31.8% higher output throughput on unseen 256K AgentX traces and 1.74x higher peak throughput on colocated 1.0T MoE traffic. 

---
# Learning Task Completion: Unified Training for VLA and Egocentric Video 

**Authors**: Binjie Zhang, Mike Zheng Shou  

**Link**: [PDF](https://arxiv.org/pdf/2612.05789)  

**Abstract**: Vision-language-action (VLA) policies and streaming egocentric video models must track task progress when recurring visual scenes correspond to different stages of completion. Under this visual-progress aliasing, robotic policies often grasp again after finishing every subgoal (over-acting) or halt one step short (premature stopping), while online video models miss sequential order errors. To address both failure modes, we propose CREST (Completion-Guided Representation and Event Supervision for Training), a unified training framework built on two core designs. First, Completion-Aligned Action Supervision (Action Alignment) turns verified training completions into explicit stopping targets and shorter goal-conditioned prefixes. Second, Event-Progress Memory Supervision (Event Supervision) trains causal memory on cumulative completed event counts via a lightweight training-only Event Probe alongside failed-attempt counterexamples and our Event-Segmented Memory (ESM). Removing the Event Probe after training adds zero inference parameters and zero floating-point operations (FLOPs) to the deployed backbone and task head. Across four robotic memory backbones, three rounds of pretrained VLA adaptation, and two egocentric mistake-detection benchmarks spanning CaptainCook4D and HoloAssist, CREST improves manipulation success, long-horizon video ranking, probability calibration, and non-counting spatial tasks. 

---
# Deciding before AI advice: Greater perceived ownership, no later advantage in health-claim verification 

**Authors**: Christoph Trattner, Tobias Jovial Wessel, Yelyzaveta Lysova, Alain Starke  

**Link**: [PDF](https://arxiv.org/pdf/2612.05758)  

**Abstract**: Asking people to judge for themselves before they see an AI answer is a common proposal for keeping users in control of AI-assisted decisions. We tested whether this sequence also leaves people better able to judge without the AI afterwards. In a two-session online experiment on health-claim verification, 552 participants practised ten claims with one of three interfaces: an AI answer shown before their judgement (answer-first), the same answer shown only after they had examined the evidence and committed to a judgement (evidence-first), or the same task without AI (source practice). About eight days later, 474 of them judged sixteen new claims from evidence cards without an AI answer. Evidence-first participants agreed more strongly that they had formed their own judgement, and also that they had gone along with the assistant when unsure. They were not more accurate a week later: 67.2\% of their judgements were correct, against 70.0\% after answer-first and 68.4\% after the source practice baseline (evidence-first versus answer-first: OR=0.791, 95\%-CI [0.624, 1.002], $p=.052). The data do not support a delayed advantage of evidence-first. The assistant was scripted and always correct and practice was brief, so the result concerns the interaction sequence, not fallible LLM advice or long-term use. We conclude that agency-preserving interfaces need to be evaluated on three separate outcomes: what the interface makes users do, what users report, and what they can do afterwards. 

---
# Think Less, Act Better: Adaptive Reasoning for Vision-Language-Action Models 

**Authors**: Simon Sukup, Albert Wilcox, Giuliano Albanese, Carl Brander, Isar Meijer, Reuben Tan, Marc Pollefeys, Oier Mees  

**Link**: [PDF](https://arxiv.org/pdf/2612.05733)  

**Abstract**: Robot chain-of-thought (CoT) reasoning can improve the performance and generalization of Vision-Language-Action (VLA) policies by generating intermediate reasoning before predicting actions. However, embodied CoT policies typically produce long, structured reasoning traces at every control step, substantially increasing inference latency even when many reasoning primitives are not relevant to the current state. To this end, we propose a novel offline approach for adaptive embodied reasoning that teaches a VLA when to reason, what to reason about and how much reasoning to generate at each control step. Starting from a full-reasoning policy, we use its own action predictions to identify compact, action-predictive reasoning traces and learn them through self-distillation while preserving action behavior. Extensive experiments across simulated benchmarks and real-world manipulation show that AWARE reduces generated reasoning primitives by up to 30% in simulation and by 40.85% on a real-world WidowX robot, while maintaining task success comparable to Full-Reasoning. We further find that its reasoning changes systematically across manipulation phases, adapting both how much it reasons and what it reasons about to the current control state. Finally, causal interventions demonstrate that this reasoning directly affects control: using otherwise correct reasoning at the wrong manipulation phase drops task success from 88% to 46%. 

---
# GeXCo: Geometry-Aware World Model Conditioning for Biplanar X-ray-to-CT Reconstruction 

**Authors**: Daniele Molino, Camillo Maria Caruso, Filippo Ruffini, Valerio Guarrasi, Paolo Soda  

**Link**: [PDF](https://arxiv.org/pdf/2612.05724)  

**Abstract**: Reconstructing a three-dimensional computed tomography from a pair of two-dimensional chest radiographs could bring volumetric information to low-cost, point-of-care settings. However, the problem is severely ill-posed, and existing methods trained under pixel-fidelity objectives tend to yield blurry, anatomically generic volumes. We present GeXCo, a latent diffusion framework whose conditioning encoder is a self-supervised world model pretrained with a joint-embedding predictive objective: a view-predictor learns to transform the representation of an anchor radiograph to that of the same patient at different target angles, producing features that encode both viewing geometry and patient identity. A geometry-aware fusion module lifts the two orthogonal encoded views into a three-dimensional latent grid along the known projection rays, and a rectified-flow denoiser, conditioned on this volume, synthesizes the reconstruction. On paired chest imaging from CT-RATE (in-distribution) and from LIDC-IDRI and RadChestCT (out-of-distribution), the method remains within 0.5 dB of the best competitor in volumetric PSNR while outperforming all compared methods on realism, anatomy and pathology metrics. On CT-RATE, it improves Frechet Radiomic Distance by 16%, anatomical segmentation Dice by 12.5%, and mean Average Precision by 8% over the strongest competitor, with consistent gains on both out-of-distribution datasets. A controlled, matched-capacity ablation identifies world-model pretraining and geometry-aware lifting as complementary contributors to these gains. 

---
# Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots 

**Authors**: Shiyu Huang, Junjie He, Lianrui Fan, Qize Yu, Zetian Song, Wenxuan Song, Ieng Hou U, Peiyan Li, Yifan Xie, Jinkun Liu, Wen-Tse Chen, Huixuan Cheng, Ji Xie, Yue Chen, Yuran Wang, Kaixuan Wang, Hongming Chen, Jiadi You, Yiming Qin, Bowen Ping, Qiao Sun, Weijie Wang, Wenbo Zhang, Feng Chen, Akide Liu, Biao Wu, Haoxiao Wang, Chenyangguang Zhang, Feng Tian, Huichi Zhou, Yuxuan Huang, Lihui Niu, Jiangyou Zhu, Junjia Xu, Shuai Chen, Hanwu Liu, Jiaqi Zhang, Zeyu Zhang, Chang Liu, Zexi Li, Yifei Sun, Zizhe Xu, Jie Hu, Donny Y. Chen, Jiawang Bian, Chenjia Bai, Mengdi Xu, Yan Huang, Bin Fang, Yao Mu, Zhongyu Li, Xinhu Zheng, Haoang Li, Hongsheng Li, Jeff Schneider, Wenbo Ding, Ping Luo, Baoqiu Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.05701)  

**Abstract**: We introduce Levels of Embodied Intelligence (LoEI), a six-level framework that describes how deployed embodied systems acquire and retain capabilities. The levels range from programmed control to improvement of the learning process itself, with task breadth reported alongside learning autonomy. Operating experience can change policies, executable skills, or persistent memory. A retained skill can improve later behavior even when the underlying model weights stay fixed. Our evaluation protocol measures gains on tasks held out from practice across operating periods, using a matched control with the updated weights, skills, or memory held fixed to estimate the effect of the update. A reporting template traces each retained update to its source and records the human effort involved in practice, resets, and approval. We audited public evidence for 24 selected systems. The reports document different parts of the learning cycle, from months of experience collection to skill gains within individual sessions. No system in the sample had public evidence that met the full criteria for sustained autonomous improvement, mainly because physical runs were short or lacked matched controls. The roadmap proposes experiments to compare learning in service with further offline training, test retention of earlier skills through self-initiated learning cycles, and assess revised learning procedures on fresh learners facing unfamiliar tasks. The comparisons account for computation, robot time, and human assistance. 

---
# What Transfers to Action: Linking VLM Capabilities to VLA Performance 

**Authors**: Pengyu Yan, Yichen Zhu, Kaixuan Wang, Zecong Tang, Shaojia Xing, Yechi Liu, Haoran Li, Lingyi Meng, Songkai Cheng, Tianjian Gao, Bolin Zhang, Ping Luo, Yu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05699)  

**Abstract**: Robotic manipulation requires generalization across diverse tasks, objects, and scenes. To develop policies that generalize across these settings, researchers have sought to leverage world priors learned by vision-language models (VLMs) during pretraining, giving rise to the vision-language-action (VLA) paradigm. This raises two questions: Does stronger VLM performance correlate with better VLA performance? Do VLM capabilities persist through adaptation to influence action predictions? To answer these questions, we introduce \textbf{VLM-VLA}, a systematic study framework that connects VLM capabilities to downstream VLA performance. It comprises \textbf{VLM-VLA-Bench}, a benchmark for manipulation-relevant VLM capabilities, and \textbf{VLM-VLA-Analysis}, which combines correlation and intervention analyses. We evaluate VLMs' manipulation-relevant capabilities using our benchmark and train VLA policies with these models as backbones. We find that higher VLM scores can correspond to higher closed-loop success rates, suggesting that benchmark performance can help predict downstream VLA performance. To investigate the underlying mechanism, we use activation patching to show that counterfactual backbone features shift VLA action predictions toward their counterfactual counterparts. Moreover, a simple linear map from VLM channel locations associated with the selected capabilities partially predicts the locations of action-sensitive VLA channels. Together, our findings link VLM capabilities to downstream VLA performance and suggest that these capabilities persist through adaptation to shape action predictions. 

---
# Guará 0.8B: A Small Language Model for Brazilian Contexts 

**Authors**: Wandemberg Gibaut, Pedro Augusto Luiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.05680)  

**Abstract**: We present Guará 0.8B, a small language model for Brazilian contexts obtained through continued pretraining and instruction tuning of Qwen3.5 0.8B Base. Its recipe combines a configured 50-million-token Aurora-PT adaptation stage with one billion serialized instruction tokens, balancing general assistance, reasoning, code, tool-oriented interaction, retrieval, structured output, and Brazilian examination contexts. The resulting text model contains 752 million parameters. We compare it with five compact instruction models using nine Portuguese-harness tasks and 44 tasks from a modified PoETa V2 execution, auditing 318 model-task artifacts. Guará achieves the highest observed ENEM and OAB accuracy and HateBR macro-F1 in the Portuguese harness among these comparators; documented examination-source overlap prevents interpreting the ENEM and OAB results as evidence of generalization to unseen questions. Modified-PoETa results extend the profile to code descriptions, reasoning, and proverbs. We document completed task coverage, dataset substitutions, output-scoring sensitivity, and corrected similarity scoring rather than treating the execution as an official leaderboard result. All six models use the modified PoETa protocol. The study presents a reproducible compact-model recipe and a task-dependent evaluation profile; documented examination-source overlap, absent ablations, and protocol differences limit causal and generalization claims. 

---
# Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors 

**Authors**: Gangyang Li, Weitao Zhang, Hongwu Wang, Hongzhe Shi, Chenhao Yu, Zhongyuan Wang, Shaqi Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05666)  

**Abstract**: Humanoid robots performing contact-rich tasks must maintain motion tracking accuracy and whole-body balance under external loads. However, conventional imitation learning relies on kinematic-only demonstrations lacking synchronized forces, whereas heuristic synthetic forces in simulation fail to capture realistic motion-force phase coupling and often degrade unloaded tracking fidelity. We present Thor2, a force-aware whole-body control framework learned from synchronized motion-force demonstrations. Our portable acquisition system integrates VR motion capture with bimanual 3-axis force sensing to record spatiotemporally aligned whole-body poses and hand forces, which undergo dynamics-feasible scaling and are mixed with large-scale open-source motions under random hand perturbations. Through a four-stage progressive training paradigm, Thor2 introduces a bounded feature-space residual branch to mitigate representational interference during load adaptation, paired with a state estimator that implicitly infers force-aware latents from observation history without hand force sensors at deployment. On the Unitree G1, Thor2 preserves unloaded tracking fidelity while raising simulated loaded tracking success to 85.3% (7.2 percentage points above the strongest baseline), and transfers zero-shot from simulation to the real robot for diverse forceful tasks. Beneath high-level vision-language-action (VLA) policies, Thor2 further boosts closed-loop autonomous manipulation success in simulated dynamic cart pushing and pulling by up to 50 percentage points. 

---
# CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting 

**Authors**: Haoren Zheng, Ruisi Zhao, Zechuan Zhang, Zongxin Yang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05662)  

**Abstract**: Query-based feed-forward 3D Gaussian reconstruction enables flexible primitive placement with a fixed query budget. Its effectiveness depends on allocating these queries to cover image observations and aggregating multi-view evidence through appropriate geometric relationships. We present CoReSplat, a Coverage-Aware Scaffold Refinement framework with two complementary designs. Angular Coverage Sampling (ACS) constructs a depth-derived scaffold by prioritizing large angular gaps across input views, promoting more even image-space coverage. Scene-Ray Geometric Attention (SRGA) uses Scene-Ray RoPE to encode relative scene layout through global positions in self-attention and query-image correspondence through camera-local directions in cross-attention, complemented by an angular bias. Queries refine Gaussian positions through 3D offsets scaled by local scaffold spacing, and the predicted centers update spatial references for appearance retrieval. This couples geometric refinement with evidence aggregation while maintaining a fixed primitive budget. On DL3DV-Benchmark, CoReSplat achieves the lowest LPIPS among evaluated methods in both pose-conditioned and pose-free settings with 2, 4, and 12 input views. In the pose-conditioned setting, it leads all three metrics at every input-view count and improves PSNR by 1.19-1.72 dB over the strongest baseline. Project page: this https URL 

---
# Evidence-Grounded Trajectory Diagnosis for Robot Harness Improvement 

**Authors**: Sida He, Lingxi Xie, Yunning Cao, Pengfei Chen, Kaiwen Duan, Jiannan Ge, Xinyue Huo, Jiacheng Shao, Qi Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.05648)  

**Abstract**: Improving a robot harness requires understanding not just whether an execution failed, but exactly what happened and why. We introduce a four-stage trajectory diagnosis workflow that (1) describes the full execution chronologically, (2) organizes physical events alongside task progress and planner decisions, (3) evaluates candidate causes against observable facts, and (4) verifies the report against the original evidence to fix errors and omissions. Its central rule is to preserve visible physical events while checking their causes and claims about the planner's knowledge separately. Evaluated on 193 newly collected RoboCasa365 failure trajectories across 44 tasks (with all methods given identical fixed images and execution records), our workflow achieves 94.52% main-process (MAIN) coverage and 88.05% local-change (LOCAL) coverage under AI review with method names hidden. These scores outperform Direct analysis by 4.00 and 8.18 percentage points, and a REFLECT-adapted baseline by 22.17 and 13.77 percentage points, with consistent gains on both familiar and unseen tasks. Adding the final verification stage (L4) cuts trajectories containing unsupported definite claims from eight to three while maintaining MAIN coverage and recovering missed local events. Case studies illustrate how this process recovers overlooked object movements and corrects overstatements about what the planner actually understood. Developed through human-guided, agent-assisted iteration and frozen after validation on held-out tasks, our workflow supplies structured diagnostic feedback for harness-level recursive self-improvement (RSI). 

---
# The Post-Learning Era Has Arrived: Design of Nonlinear Imaging Operators by Mathematical Reasoning at Scale 

**Authors**: Diego Marcondes, Ulisses Braga-Neto  

**Link**: [PDF](https://arxiv.org/pdf/2612.05644)  

**Abstract**: We are entering a post-learning era where algorithms will again be reasoned mathematically rather than simply learned from data. This revolution is made possible by the mathematical reasoning powers of AI at scale. Computer vision is the best known example of an area where interpretable operators derived from mathematical models have been replaced by black-box operators learned from data. In this paper, we show that a virtual lab of AI agents, which we call the AI-Morphologist, can successfully design nonlinear imaging operators by mathematical reasoning without trained models. A director agent derives an operator from a model of the images and of the phenomena they depict. Independent agents review its mathematics and empirical evidence, propose bolder ideas and bring domain knowledge, in rounds overseen by a human. A writer agent then explains, proves and corrects the final operator, and predicts where it is expected to fail. We apply the framework to two detection problems: suspicious calcification clusters in mammograms, and landmines in drone images. In both, the lab designed a transparent operator, in about 12 hours of reasoning with a frontier model, that was competitive with state-of-the-art neural networks trained on the same data. The mammography operator missed no woman with a suspicious region in the test set, and the landmine operator reached an average precision close to that of the best network, beating it in the frames taken from higher up, where the mines appear smaller. Every file produced by the labs is released, so each run can be audited and future labs can build on it, accelerating research in mathematical imaging. 

---
# DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs 

**Authors**: Qianlong Yang, Xiaozhen Qiao, Ziheng Jiao, Yanlun Peng, Qian Zhou, Hongyuan Zhang, Xianda Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05634)  

**Abstract**: Autonomous-driving MLLMs take long videos from multiple high-resolution cameras as visual input. These inputs are encoded into extensive visual-token sequences that substantially increase computational cost and inference latency. Existing methods reduce this overhead by retaining only highly ranked tokens and discarding the remainder. Yet the discarded tokens may collectively encode complementary scene context that remains valuable for driving-related reasoning. Motivated by this observation, we propose DriveSink, a visual token compression framework that separates token selection from information compensation. DriveSink first derives a unified relevance score from token utility and view-wise scene importance. Guided by this score, the compression branch retains diverse and task-relevant visual evidence, while the attention-sink branch summarizes the remaining information into the BOS attention sink. This independent design preserves broader scene information under aggressive token reduction. Experiments on four driving benchmarks show that DriveSink maintains robust performance with only 10\%--25\% of visual tokens and achieves up to a $3.19\times$ prefill speedup with negligible additional overhead. The code is available at this https URL 

---
# Learning Along the Way: Student-State Supervision for Interactive Gigapixel Pathology Image Reasoning 

**Authors**: Yicong Wu, Mingyuan Li, Hans Moen, Shaoxiong Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.05599)  

**Abstract**: Interactive reasoning over gigapixel whole-slide images (WSIs) requires agents to seek visual evidence across vast regions and make decisions through multiple interactions. Training such agents is challenging, as coordinate-based navigation requires models to jointly handle spatial localization and diagnostic reasoning, with localization errors potentially affecting subsequent decisions. Meanwhile, teacher-trajectory imitation provides limited supervision for the states students encounter. We introduce STAGER (Student-state Training with Aligned Guidance for Evidence-Grounded Reasoning), a student-state-aligned training framework that decouples spatial retrieval from agent reasoning through a frozen vision-language retriever. Rather than imitating complete teacher trajectories, STAGER provides guidance from a stronger teacher at student-visited states, followed by outcome-based reinforcement learning. Across five WSI tasks, STAGER's student-state supervision outperforms teacher-trajectory imitation on both 9B and 4B agents. With subsequent GRPO refinement, STAGER achieves up to 44.77% Macro accuracy for a 9B agent (vs. 35.25% untuned), comparable to an unadapted 35B agent (44.99%) under the same retrieval interface. Behavioral and fixed-evidence analyses further suggest that these gains extend beyond evidence selection to more effective reasoning and decision-making from visual observations. 

---
# PvP: Intent-Conditioned Anomaly Detection Against Tool Poisoning Attacks in Agentic AI 

**Authors**: Max de Leeuw, Cristoffer Leite, Indika Kumara  

**Link**: [PDF](https://arxiv.org/pdf/2612.05593)  

**Abstract**: Agentic Artificial Intelligence (AI) has shifted from text generators to autonomous systems that can run unsupervised; calling external tools to retrieve information and executing tasks to achieve user-defined goals. While bringing unprecedented automation, they also introduce new security risks. Current defence approaches are insufficient against tool poisoning in the agent's planning phase, which derives a tool/task execution plan: Simple filters (e.g., regular expressions) miss context, agent isolation patterns trust metadata during plan creation, and attack detection methods need access to model weights.
To improve the detection of tool poisoning attacks, this work introduces the first contextual anomaly detection approach for agentic AI planning by building on the Plan-then-Execute (Plan-and-Act) pattern, which separates task planning from its step-by-step execution. We first operationalise user intent using sentence embeddings and k-NN clustering, allowing the contextualisation of user prompts and execution plans. We then evaluate multiple features to quantify tool-name semantics, tool relevance, coherence, and tool frequency in agentic planning. We create a dataset of tool plans with anomalies by building on existing benchmarks and grafting attacks based on the MITRE ATLAS framework. After testing multiple candidate detectors, our selected approach achieves 91.7% True Positive Rate (TPR) at 5.1% False Positive Rate (FPR) with robust generalisation even to new prompts. This shows its viability for detecting tool poisoning in an Agentic AI environment and introduces an architecture that can serve as a foundation for more secure agentic systems. 

---
# EditableWorlds: Editing Infinite Diffusion Worlds Without Retraining 

**Authors**: Vardhan Dongre, Chirag Jitendra Chandnani, Songwen Chen, Ryan A. Rossi, John Reid, Dilek Hakkani-Tür  

**Link**: [PDF](https://arxiv.org/pdf/2612.05581)  

**Abstract**: Diffusion models can generate large and diverse worlds, but making persistent edits to specific regions remains difficult. We introduce EditableWorlds, a training-free framework for making local, persistent edits to diffusion-generated worlds using natural language. EditableWorlds represents a world with a seed and an ordered edit history. It updates the desired region while reusing unaffected content and recomputing only the parts needed for the edit. In terrain experiments, EditableWorlds meets the fidelity criterion against full regeneration on the four scored edit families and roughly halves the median boundary score of feathered pasting. In terrain comparisons, EditableWorlds preserves every pixel outside the edit footprint, while full regeneration changes a median of 96.7\% of those pixels by at least one metre. Replay matches from-scratch output in all 100 tested edit histories. Local updates regenerate about 81\% to 99\% fewer windows than full regeneration across the tested edit sizes. We also study the trade-off between following an edit closely and preserving the character of the generated terrain. We extend the approach to a Stable Diffusion canvas and use edited Minecraft worlds to study embodied-agent learning. EditableWorlds offers a practical way to create and modify persistent worlds without retraining the underlying model. 

---
# Selecting Meaningful Images: The Importance of Global and Local Visual Cues in EQA 

**Authors**: Bart Verhoef, Gertjan Burghouts, Ronald Poppe  

**Link**: [PDF](https://arxiv.org/pdf/2612.05580)  

**Abstract**: Embodied Question Answering (EQA) challenges agents to explore an environment and select relevant visual information to answer questions posed in natural language. Current EQA systems predominantly use Vision-Language Models (VLMs) to handle perception, language understanding, and action, making it difficult to assess their capabilities in each individual dimension. In this work, we present a novel preprocessing step that focuses specifically on the vision-language integration problem, independent of action or navigation. Our method leverages global scene embeddings and grounded object centric features to identify relevant frames. To improve object-level grounding, we use a large language model (LLM) to extract explicitly stated and contextually implied objects. Evaluated on the OpenEQA EM-EQA benchmark, using both global and local visual cues achieves an average LLM-Match score of 70.8%, improving the state of the art by 15.5 percentage points. By reducing the number of frames processed, our approach increases correctness, reduces computational cost and improves explainability of decisions. Code and prompt template are available here: this https URL. 

---
# Insertable Tensor Representations for Trees in PyTorch 

**Authors**: Dhyan Aranha, Jérémie Marques, Carlos Simpson  

**Link**: [PDF](https://arxiv.org/pdf/2612.05561)  

**Abstract**: We propose InserTable Tensor Representations (ITTR) for Trees, which are a representation of first-order formulas in terms of PyTorch tensors. We take advantage of PyTorch to develop our own API for ITTR objects which avoids the use of pythonic loops. We sketch an application of ITTR to saturation based theorem proving. 

---
# DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners with Priced Guidance 

**Authors**: Nils Lukas, Tameem Bakr  

**Link**: [PDF](https://arxiv.org/pdf/2612.05556)  

**Abstract**: Prompt injection can turn AI agents against their users through instructions hidden in untrusted data. Methods for secure-by-design agentic control therefore adopt a pattern where a planner agent is isolated from untrusted data and writes code that an interpreter runs, at the cost of substantially reduced utility. Recent methods recover utility by giving the planner agent limited hints about the data, but without a provable bound on their influence, they cannot rule out adaptive attacks. We propose DP-Bits, which provably bounds the influence of hints by giving each source of untrusted data a budget in bits, measured through a priced guidance protocol. The planner agent asks a reader model multiple-choice questions and predicts each answer, and DP-Bits lets the answer deviate from this prediction only by a bounded factor, charging the source more bits the less the planner expected the answer. Our evaluation on AgentDojo and AgentDyn shows that (i) DP-Bits with Qwen3.8-27B keeps much of the utility of an agent without a defense, (ii) adaptive attacks undermine methods that give hints without a provable bound, (iii) DP-Bits bounds the influence of every answer by construction, whereas the influence of a free-text hint is hard to measure after the fact, and (iv) stronger models solve more tasks at the same budget, so DP-Bits scales with model capability. Pricing untrusted data in bits thus gives users of agentic systems fine-grained control over the security-utility trade-off, with a provable guarantee. 

---
# SteelYourHeart: Catching LLMs Taking Shortcuts in Vulnerability Detection 

**Authors**: Run Hao, Zhuoran Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05531)  

**Abstract**: Large language models (LLMs) are used to detect vulnerabilities and review security patches. In both tasks, a model may judge code safe because it contains a security check, or guard, without examining whether the check can be bypassed. Many vulnerability detection benchmarks primarily evaluate the correctness of model verdicts, without assessing whether their explanations correctly characterize the effectiveness of the guard. To address this gap, we introduce SteelYourHeart, a benchmark of 195 incomplete security fixes from 136 repositories. Each case provides code after an initial fix and uses a documented bypass closed by a follow-up patch as a reference for scoring model explanations. We evaluate four LLMs on the same cases in two settings. Both provide the vulnerability class and the relevant code, while patch review also presents the changes made by the initial patch as a proposed fix. Our evaluation shows that current LLMs do not reliably verify that a guard is complete. In detection, 36.4-71.3% of responses correctly identify the code as exploitable and explain a reference bypass. Verdict-only scoring raises these rates by 7.7-23.6 percentage points. In patch review, reference-matched rates rise to 65.6-77.9%. Yet in 22 of the 421 model-case pairs answered correctly in detection, the same model approves the incomplete patch in review. These results establish SteelYourHeart as a testbed for the final step of vulnerability detection, and show that verdicts can overstate detection performance and that gains in aggregate patch-review scores can conceal regressions on individual fixes. 

---
# VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training 

**Authors**: Manh Quy Nguyen, Ngoc Dung Nguyen, Dinh Hoan Trinh, Manh Quan Tran, Hoang Hung Nguyen, Xuan Duy Ta, Quang Huy Phung, Hoang Hiep Lai, Minh Duc Truong, Ngoc Mai Thieu, Ha Dinh, Duy Tung Doan, Xuan Tuyen Dinh, Tien Dung Vu, Evan Acharya, Van Le, Rakesh Paul, Quan Tran Minh, Que Nguyen, Vu Tong, Thanh Do, Utkarsh Vaidya, Ha Nguyen, Raunak Kalani, Thuc Vu, Ngoc Hoang Nguyen, Viet Hoang Nguyen, Huyen Do, Shyamala Prayaga, Khac-Hoai Nam Bui  

**Link**: [PDF](https://arxiv.org/pdf/2612.05507)  

**Abstract**: Developing sovereign large language models for low-resource languages requires strengthening language-specific knowledge without eroding the reasoning, coding, multilingual, and agentic abilities of frontier-scale pretrained models. We present VAI-1.3, a sovereign Vietnamese LLM built from the pretrained Nemotron 3 Super 120B-A12B Base model. Rather than adapting an already aligned model, VAI-1.3 rebuilds an end-to-end adaptation and post-training pipeline: continual pretraining (CPT), two-stage supervised fine-tuning (SFT-8K and SFT-128K), multi-environment reinforcement learning with verifiable rewards (RLVR), and on-policy distillation (OPD) with GRPO-based alignment, drawing on a Vietnamese data ecosystem providing more than 80B Vietnamese token exposures across the training stages. CPT builds Vietnamese knowledge while limiting catastrophic forgetting; SFT develops instruction following, long-context, and tool-use skills; RLVR improves reasoning and task completion; and OPD transfers behaviors from stronger teachers while aligning the model to Vietnamese deployment. We subsequently recalibrate the multi-token prediction head to speed up speculative decoding. Compared with the Nemotron 3 Super instruction-tuned model, VAI-1.3 improves VMLU from 76.56 to 85.47 and Vi-Safety from 81.54 to 97.99 while retaining strong general performance, including 93.33 on AIME and 78.00 on Tau2-Airline. On our Vietnamese Legal Harness Benchmark, the final checkpoint reaches 88.78 document recall, beating the larger DeepSeek-V4-Flash (87.19) and the RLVR checkpoint (80.15), while the RLVR checkpoint achieves the best Combined F1 (66.25). These results show a practical path to frontier-scale sovereign LLMs through capability-preserving language adaptation. 

---
# Understanding the Role of Dropout in Deep Echo State Networks 

**Authors**: Mario Mallea, Àngela Nebot, Francisco Mugica  

**Link**: [PDF](https://arxiv.org/pdf/2612.05500)  

**Abstract**: Deep Echo State Networks (Deep ESNs) leverage hierarchical representations to capture multiple temporal scales efficiently. However, we show that the sequential application of randomized nonlinear mappings accumulates collinear features, deteriorates the condition number of the readout, and amplifies estimator variance. The standard closed form solution of Deep ESNs based on ridge regression fails to address these depth induced correlations. To address this, we formalize the first dropout framework for Deep ESNs. We derive a closed-form readout solution that acts as both a feature preconditioner and an adaptive variance penalty. We explore various dropout strategies, ranging from conventional fixed rates to dynamically calibrated rates based on linear and mutual information redundancy metrics at both intra layer and inter layer levels. Extensive evaluations on controlled benchmarks reveal that increasing the dropout rate in deeper layers acts as a powerful structural bias, dominating generalization improvements under noise. Furthermore, real-world energy forecasting experiments confirm the accuracy and computational efficiency of the proposed Deep ESN Dropout framework. 

---
# Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning 

**Authors**: Qi Cheng, Kanglei Zhou, Hongwei Yan, Liyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05488)  

**Abstract**: Pretrained vision-language models have shown strong continual adaptation under well-defined task sessions, yet real-world data often arrive as evolving online streams. In general continual learning, blurry task boundaries and unavailable task identities make the organization and routing of specialized experts particularly challenging. Existing methods commonly organize experts around temporal sessions, even though when a class appears does not necessarily indicate where it belongs. A natural alternative is to group similar classes together, but our empirical study reveals a counterintuitive dilemma: similar classes make an expert easy to route but hard to specialize, whereas diverse classes make it easy to specialize but hard to route. This exposes an intrinsic routability-specialization trade-off. In this work, we propose MOSAIC, an innovative approach for the Mapping and Organization of Specialized experts via Affinity and Inter-class Competition. MOSAIC preserves visual-semantic affinity for reliable routing while dispersing strongly competing classes to facilitate within-expert discrimination. It further combines an early-frozen shared basis with paired vision-language experts and routes each input by mapping its class posterior through a fixed class-to-expert assignment. Extensive experiments under the Si-Blurry protocol demonstrate that MOSAIC effectively balances routing and specialization, achieving strong general continual learning performance without replaying historical raw images, while an offline ensemble of its learned experts improves zero-shot transfer over frozen CLIP without any target-domain training. 

---
# Generation of Cryptography Algorithms Using AI Agents 

**Authors**: Ashish Kundu, Ramana Kompella  

**Link**: [PDF](https://arxiv.org/pdf/2612.05468)  

**Abstract**: Designing a new cryptographic algorithm for a stated security requirement, such as resistance to a cryptanalytically relevant quantum computer (CRQC), is today an expert-driven and slow process. This paper introduces \emph{generative cryptography}: the automatic, or semi-automatic, generation of candidate cryptographic algorithms from a stated goal, the hardness assumptions the goal needs, and the hard mathematical problems that support those assumptions. In the semi-automatic mode, AI models act as a \emph{crypto copilot} that assists a human team. We define the elements of a cryptography artifact and describe a discovery pipeline in which assumptions, problems and algorithms are determined or generated and then validated using agentic frameworks, retrieval-augmented generation, fine-tuned models, automated testing, automated theorem proving, adversarial AI agents and human experts. We describe the generation as nineteen steps, from the interpretation of a request to the packaging and documentation of the algorithm, carried out by three cooperating multi-agent systems for generation, for testing and validation, and for patching. Each generated algorithm is represented according to a model of cryptography artifacts, with goals, assumptions and hard problems as graphs. We describe two methods of generative mathematics for finding hard problems, the second based on a problem graph and a partially ordered lattice of problems. We treat quantum-safe cryptography and AI-safe cryptography as separate requirements that depend on the threat model, and we survey machine-learning-based cryptanalysis from 1991 to November 2026. We discuss hallucination and bias as risks at every step. The paper is conceptual: it presents the idea, its structure and its open issues, and does not report an implementation. 

---
# MDGS: Leveraging Temporal Consistency through Motion Dictionary Learning for Dynamic Gaussian Splatting 

**Authors**: Hiep Nguyen, Thanh Trieu Le Vo, Minh Phuc Nguyen, Duc Dung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05465)  

**Abstract**: Dynamic Gaussian Splatting has recently emerged as a high-performance paradigm for the real-time reconstruction and rendering of non-rigid scenes. Despite its potential, existing methodologies for autonomous driving often necessitate costly manual 3D annotations, such as bounding box priors and object tracks, to supervise motion decomposition. Conversely, contemporary self-supervised alternatives frequently rely on redundant motion parameterizations and uniform temporal modeling, which fail to prioritize capacity for highly dynamic frames. To address these limitations, we introduce MDGS, a self-supervised framework that represents object motion through a learnable shared dictionary of piecewise cubic Bézier motion primitives. Within this architecture, each Gaussian adaptively selects a sparse combination of primitives via a lightweight routing network. We further introduce learnable temporal knot reparameterization to adaptively allocate temporal modeling capacity to difficult time intervals during optimization. Finally, we propose a geometry-aware pseudo-view augmentation strategy that synthesizes intermediate supervisory views via depth warping and pose interpolation, improving training robustness under sparse viewpoint and temporal coverage. 

---
# Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling 

**Authors**: Jiaquan Zhang, Yunbo Long, Pengze Li, Zihang Zeng, Xi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.05460)  

**Abstract**: Long-context generation must integrate distant evidence while controlling the cost of repeated token prediction. We present LaLanD (Linear Attention Language Diffusion), which combines absorbing-mask diffusion with bidirectional RWKV-7 recurrence. Each round predicts unresolved tokens from the observed context and previously revealed answer tokens. Independently parameterized forward and reverse RWKV-7 streams are combined by a token- and feature-dependent gate. Noise-level modulation conditions the fused representation on the denoising stage. This design integrates visible evidence from both directions within each pass, while the evolving answer canvas supplies updated conditioning across rounds. LaLanD 1.3B, trained from scratch on 120B DCLM tokens, achieves lower masked-diffusion perplexity estimates on five of seven test corpora than published full-attention MDLM and DiffuMamba results at the same DCLM token budget. Its six-task zero-shot accuracy reaches 40.11%, competitive with the 7.2B RWKV-pretrained B$^3$D-RWKV and above DiffuMamba. LaLanD also leads DiffuMamba on 14 of 16 LongBench-derived tasks, including all seven reading tasks, and preserves a 64K-to-1K relative perplexity of 0.901 versus 21.720. With fixed-size recurrent states, its $K$ full-canvas denoising rounds require $O(K(H+N))$ sequence-mixing operations. 

---
# Causal Semantic Communications via Constructive Abstractions 

**Authors**: Giuseppe Di Poce, Gabriele D'Acunto, Emilio Calvanese Strinati, Sergio Barbarossa, Paolo Di Lorenzo  

**Link**: [PDF](https://arxiv.org/pdf/2612.05427)  

**Abstract**: Semantic Communications (SC) prioritize the trans- mitted information by its relevance to the recipient rather than by bit-level fidelity. The Information Bottleneck (IB) formalizes the principle of relevance with respect to a target variable, but cannot distinguish causal effects from spurious correlations. This limitation becomes critical when the receiver must reason about, or intervene on, a target variable rather than merely predict it. To address this limitation, we propose Causal Semantic Communication (CSC), a source-coding scheme grounded in the Constructive Linear Causal Abstraction (CLCA) framework. Exploiting interventional regimes, CSC learns in closed-form a CLCA that preserves the causal mechanism governing the target variable, while compressing the fine-grained model to be transmitted over a noisy wireless channel. Applied to a control task on synthetic data, CSC generalizes under distribution shifts and hidden latent confounders, while canonical IB fails. This highlights the benefit of moving beyond purely associational, prediction-oriented source compression in SC systems. 

---
# UnitFL: Low-Latency Heterogeneous Federated Learning across the Edge-Cloud Continuum 

**Authors**: Vid Rebol, Dragi Kimovski  

**Link**: [PDF](https://arxiv.org/pdf/2612.05426)  

**Abstract**: Federated Learning across the computing continuum faces severe challenges from device heterogeneity, data non-IIDness, and uneven global parameter training, which often lead to client drift, high orchestration overhead, and biased global updates. While existing strategies like layer freezing and dynamic dropout adapt to constrained devices, they frequently rely on computationally heavy greedy heuristics or suffer from uneven parameter training. To bridge this gap, this paper introduces UnitFL, a novel algorithm for neural network partitioning and resource-aware, in-advance task distribution. UnitFL replaces heavy greedy matching with a rolling-window unit distribution heuristic to guarantee structural training evenness while significantly reducing runtime overhead. Comprehensive evaluations across DenseNet-40 and ResNet-18 architectures under Gaussian and Uniform device capacity profiles demonstrate that UnitFL eliminates per-round computation overhead and achieves faster wall-clock execution times compared to state-of-the-art frameworks. Although trade-offs exist regarding low-power device utilization, UnitFL successfully establishes that structural training evenness and lower runtime overhead are highly achievable in heterogeneous FL environments. 

---
# InterPlay: Bridging Physical Simulation and Flexible Video Generation 

**Authors**: León Begiristain, Adam Kortylewski  

**Link**: [PDF](https://arxiv.org/pdf/2612.05419)  

**Abstract**: Image-to-video (I2V) models generate visually convincing videos, yet the physical interactions they produce often violate basic physics. Grounding generation in a physics simulator is a promising remedy, but existing simulation-grounded pipelines are rigid: they are tailored to specific scenarios, often require privileged inputs such as forces or material parameters, and can only depict phenomena that the simulator itself models. We present InterPlay, a training-free framework that bridges the gap between physical accuracy and generative flexibility by letting an agent balance the dynamics between a simulator and a video model. Rather than using the video model as a mere renderer, InterPlay lets it complete the dynamics: the simulator controls objects it models reliably, while the video model fills in everything else, from human motion to complex phenomena and optical effects. A vision-language model (VLM) agent connects the two: it decides which parts of the scene to simulate, supervising both the reconstruction and the scene dynamics with iterative refinements. Using our two-phase conditioning, the frozen video model is anchored to the simulated trajectories, while the rest of the scene remains free to evolve. This division of tasks extends simulation-grounded generation well beyond the simulator's scope. We evaluate it on the full Morpheus benchmark, and on InterBench, a new benchmark focused on the interaction between physics and complex phenomena. InterPlay consistently improves over its base video model on both benchmarks (MiniMax-H3: 0.750 -> 0.811 on Morpheus, 3.41 -> 3.81 on InterBench, 1-5 scale) and achieves state-of-the-art performance compared to recent video generation models and other simulation-grounded pipelines. Project page: this https URL. 

---
# Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks 

**Authors**: Jingcheng Liang, Seungyeon Jwa, Zhecheng Sheng, Shuyu Gan, Dongyeop Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05418)  

**Abstract**: LLM-driven evolutionary search has achieved substantial progress on open-ended tasks with computable objectives. For non-verifiable open-ended tasks, however, solution quality cannot be measured directly, motivating the use of natural-language rubrics for evaluation. Defining an adequate rubric before search begins is difficult, as task descriptions may leave important quality dimensions unspecified. Even an initially useful rubric may lose discriminative power as the population improves: candidates can satisfy its criteria similarly well while still differing meaningfully in quality, a problem we refer to as the rubric ceiling. We introduce BISCUIT, a bilevel framework that co-evolves candidate solutions and their evaluation rubric. The search optimizes solutions under the current rubric. At fixed intervals, a proposer analyzes patterns in the scored population to locate criteria that have become uninformative, and an independent judge screens proposed modifications against external domain references, adopting revisions that maintain or improve rubric quality. The revised rubric then guides the next phase of search. We evaluate BISCUIT on 60 tasks from five benchmarks spanning professional writing, healthcare, legal practice, and financial analysis. Across two backbone models, BISCUIT achieves the highest average official score, outperforming the strongest evolutionary baseline by 3.4 and 3.1 points. The advantage persists at equal budget. 

---
# UniCORN: Unified Vision-Centric 4D Occupancy Forecasting and ReasoNing for Autonomous Driving 

**Authors**: Yuxiang Yang, Jiaru Zhong, Huaiyuan Xu, Junliang Chen, Yi Wang, Lap-Pui Chau  

**Link**: [PDF](https://arxiv.org/pdf/2612.05416)  

**Abstract**: Understanding and reasoning about 3D environmental dynamics of diverse traffic scenes are both critical for safe navigation in autonomous driving. Existing priors can solely understand spatio temporal dynamics by a 4D occupancy forecaster, or ratiocinate 3D scenarios using a Vision-Language Model (VLM), with these two functionalities confined to separate systems. To bridge this divide, we propose UniCORN, a vision-centric framework that unifies 4D perception and reasoning within a consolidated VLM. By aligning 4D geometric representation and textual semantics into a shared latent space using a semantic-guided interaction module, UniCORN unifies the understanding and causal reasoning of 4D scene dynamics with a consolidated model. To support the training and standardized evaluation of future-oriented 4D reasoning, we introduce DriveReason-4D, the first largescale and temporally grounded 4D Visual Question Answering (VQA) benchmark for dynamic driving scenes. Given only historical multi-view observations, models are required to reason about future scene evolution. DriveReason-4D contains over 102K future-oriented QA pairs with human-verified Chain-of-Thought (CoT) rationales. Extensive experiments on nuScenes, OpenOccupancy, and DriveReason-4D demonstrate that UniCORN achieves competitive or better performance in both 4D occupancy forecasting and future-oriented scene reasoning. 

---
# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning 

**Authors**: Qunhui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05414)  

**Abstract**: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and lazy edge-sentence provenance in this http URL; Heavy Mode performs multi-round receiver-typed VirtualSet traversal with pre-execution Generic Constraints Projection (GCP) self-type (~this) inference and member-guided repair. Across 3,000 Wikipedia queries, Light Mode reaches 86.48% macro Recall@5 (+12.64 pp EM / +13.98 F1 in same-reader QA) and Heavy Mode reaches 94.81% Recall@5 (74.36 F1, 1,000 queries); on 2,255 MultiHop-RAG news queries, Light Mode transfers zero-shot at 78.45% Hits@4 (leading Inference at 83.33%) while ontology-free Entitir Hybrid+Rerank+Div. leads explicit-clause queries at 80.71%. 

---
# When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents 

**Authors**: Zhecheng Hu, Yuanyi Xu, Siyu Li, Zhixu Li, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05412)  

**Abstract**: Vision-language-action (VLA) agents in 3D games condition each step on recent video frames and their own past actions to sustain motion across occlusions. When the scene changes abruptly, however, those past actions can override current vision: in Minecraft, an agent can note that a target vanished and still emit repeated attack commands. Studying three open VLA backbones from 2B to 9B parameters, we find that late hidden states still linearly encode visual target direction, yet a small set of late Softmax attention heads drives stale-action repetition. On identical camera-turn clips in fine-tuned OpenHA-7B, swapping those heads' outputs from a conflicting history induced 19 of 20 wrong-way turns, while the reverse swap restored all 20 turns. To suppress stale copying without freezing other action channels, we train LoRA adapters on paired histories with counterfactual loss masked to the changing channel. Under matched budgets, transition accuracy improves across all three backbones, and OpenHA-7B solves 21 of 27 closed-loop Minecraft worlds versus 12 for authentic-history training. In ViZDoom, a Minecraft-trained GameScaling-2B adapter cuts empty-air firing from 51.1% to 4.6% without Doom fine-tuning. 

---
# NavBrain-VLN: A Self-Evolving and Collaborative System for Vision-Language Navigation 

**Authors**: Yunjie Wang, Jiahui Yang, Jinglong Wang, Jiawei He, Zhiyang Zhang, Tingde Liu, Yanhao Zhang, Cong Ma, Yadong Wang, Haiguang Yang, Ronghui Zhang, Dong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05398)  

**Abstract**: NavBrain-VLN is a vision-language navigation system for continuous indoor environments. It combines Self-Evolving Learning during training with optional Collaborative Inference at decision time. The training process starts from difficulty-guided supervised learning, uses policy execution to identify and correct errors, and applies route-aware online reinforcement learning to emphasize unresolved physical choices. The system is trained on a multi-source corpus containing 970,209 instruction-conditioned decision samples from HM3D, MP3D, R2R, RxR, and ScaleVLN. At inference, the Navigation Policy acts by default and can request a frozen General-Purpose VLM to verify its cached proposal or provide a bounded correction of at most three high-level pixel-goal decisions. On R2R-CE val-unseen, the panoramic Navigation Policy reaches 79.3% success, and Collaborative Inference reaches 82.5%. On RxR-CE, the corresponding success rates are 83.8% and 87.7%. A separate physical-robot evaluation reports 26 successes in 30 trials (86.7%) for the single-front-view Navigation Policy running offline onboard after simulation-only training. This robot result does not include General-Purpose VLM assistance. 

---
# Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders 

**Authors**: Franziska Weber, Tri-Thien Nguyen, Nadine Bayerl, Johanna P. Müller, Siming Bayer, Andreas Maier, Bernhard Kainz, Matthias S. May, Michael Uder, Niklas A. Lackner  

**Link**: [PDF](https://arxiv.org/pdf/2612.05382)  

**Abstract**: Purpose: To evaluate local large language models (LLMs) and ModernBERT variants for privacy-preserving retrospective curation of thoracic computed tomography (CT) report datasets in a resource-constrained hospital setting, using a radiologist-defined report-section-based proxy for the actionability of findings.
Materials and Methods: In this retrospective study, German adult thoracic CT reports from 2020 to 2025 were used to create patient-disjoint subsets for model development (n = 1000), internal in-distribution (n = 800), and temporal holdout testing (n = 200). External testing used English CT-RATE reports (n = 1000). Reports were manually labeled as normal, findings-level abnormal, or impression-level abnormal, corresponding to no current lung abnormality, a current lung abnormality mentioned only in the findings, or a current lung abnormality mentioned in the impressions. Fine-tuned ModernBERT models, CPU-based small LLMs, and GPU-based large LLMs were evaluated across model variants, prompting strategies, and original German versus English-translated internal reports. The best configuration per model category by macro F1 was evaluated on the test sets using class-wise F1, macro F1, accuracy, and output-format failure rate. Paired bootstrap testing with 10 000 iterations compared macro F1 between final model configurations.
Results: GPT-OSS 120B with rule-guided prompting achieved the highest macro F1 on the internal in-distribution (0.96), temporal holdout (0.99), and external (0.98) test sets, significantly outperforming the second-best model. BioClinical-ModernBERT-base achieved macro F1 0.92, 0.93, and 0.51, and Llama 3.1 8B with two-step prompting 0.70, 0.75, and 0.77.
Conclusion: GPT-OSS 120B performed best and most robust, while BioClinical-ModernBERT-base provided a fast CPU-feasible option for internal retrospective dataset curation. 

---
# FashionDraft: Resolving Structural Ambiguity in Text-To-Image Fashion Generation 

**Authors**: Santhosh V, Arushi Jain, Shubham Paliwal, Monika Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.05373)  

**Abstract**: Text prompts effectively specify semantic garment attributes such as category, fabric and style, yet remain inherently ambiguous with respect to spatial structure, silhouette and human pose which are key factors for photo realistic fashion image synthesis. In professional fashion design, such ambiguities are resolved through hand drawn sketches that explicitly encode structural intent prior to visual refinement. In contrast, existing text to image models fail to produce reliable sketch representations, often yielding colored illustrations, distorted anatomy or inconsistent silhouettes which limits their applicability in design workflows. We propose FashionDraft, a fully generative two stage framework that reinstates sketching as an explicit intermediate representation between text and photorealistic imagery. Given a textual description, FashionDraft first generates a structure consistent grayscale fashion sketch and subsequently synthesizes a photo realistic garment image conditioned jointly on the text and the generated sketch. To this end, we introduce a diffusion based sketch generator finetuned on a sketch specific dataset FDSketch and trained with structure aware losses that enforce anatomical coherence and garment contour consistency. The generated sketches provide a strong structural prior that resolves text induced ambiguities and effectively guides downstream image synthesis. Extensive experiments demonstrate that FashionDraft significantly improves structural fidelity, anatomical correctness and visual realism compared to direct text to image baselines. 

---
# Fast Reaction Energetics and Pathway Ranking at Coupled-Cluster Accuracy 

**Authors**: Xinyi Wu, Xiao Liu, Martin Head-Gordon, Lixue Cheng, Zhilong Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.05372)  

**Abstract**: Predicting kinetics and selectivity across competing reaction pathways demands accurate relative transition-state energies, as small barrier errors can invert pathway ordering and shift rate constants by orders of magnitude. Coupled-cluster theory delivers the required accuracy, yet its steep computational cost prohibits routine evaluation across reaction networks and large organic molecules. Here we present PARC (Pathway Ranking at Coupled-Cluster Accuracy), an interatomic potential fine-tuned from the pretrained UMA model solely on CCSD(T)-F12a total energies of 9,534 small gas-phase reactions from the revisited RDB7 dataset. PARC predicts thermodynamically consistent forward barriers, backward barriers, and reaction energies, achieving mean absolute errors (MAEs) below 1 and 0.3 kcal/mol for barriers and reaction energies, respectively. For reactants excluded from training, PARC correctly ranks 97% of competing pathway pairs separated by 2-5 kcal/mol. Moreover, the signed barrier difference between pretrained UMA and PARC provides a reference-free diagnostic that identifies transition states with difficult electronic structure from geometries alone. Despite training exclusively on reactions with at most seven heavy atoms, PARC transfers to 224 external barriers with transition states of up to 63 atoms, outperforming {\omega}B97M-V/def2-TZVPD while running up to 5,900 times faster. Paired with published thermal and solvent corrections, PARC reproduces experimental solution-phase activation free energies with an MAE of 1.92 kcal/mol (vs 2.97-4.47 kcal/mol for four density functionals) and predicts an 81% Diels-Alder endo fraction (vs 51% for B3LYP), closely matching experiment (79%). PARC thus breaks the density-functional accuracy ceiling of foundation interatomic potentials, making coupled-cluster-level reaction kinetics and selectivity practical across realistic molecular scales. 

---
# CETaD: Contradiction Extraction from Textual Data using Siamese Network Embeddings 

**Authors**: Amirhossein Derakhshan, Hossein Rahmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.05348)  

**Abstract**: Contradiction extraction from textual data has important applications in fake news detection, rumor identification in social media, and verification of factual claims in scientific texts. Although contradiction detection between two sentences has been studied as a subfield of Natural Language Inference (NLI), and various models have been developed, applying these models to extract contradictory sentence pairs from large text corpora remains unexplored. In this paper, we propose CETaD, a method which first trains a siamese network on NLI datasets. Secondly, the trained Siamese network is used to embed the sentences of the target corpus. Finally, by selecting a set of representative points in the embedding space and comparing sentence embeddings with these representative points, contradictory sentence pairs are efficiently extracted. Numerical results show that the pairs retrieved by CETaD are contradictory with a probability of over 85%. Furthermore, a more rigorous evaluation of CETaD was conducted by constructing a dedicated corpus using fact-checking datasets. To assess its performance in real-world applications, CETaD was applied to abstracts of medical research papers from PubMed. In addition to extracting contradictory sentence pairs in this domain, the retrieved sentences were further evaluated using a large language model. 

---
# MechParser: A Vision-Language Framework for Parsing Chemical Reaction Mechanism Diagrams 

**Authors**: Yufan Chen, Shing Hin Lu, Yujian Yuan, Ching Ting Leung, Hanyu Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.05340)  

**Abstract**: Reaction mechanisms are central to understanding chemical reactivity, guiding reaction prediction, synthesis design, and selectivity rationalization. In chemistry literature, they are universally depicted as curved electron-pushing arrows that capture stepwise electron flow and bond changes. Yet, this vast knowledge remains trapped in unstructured diagrams, forcing data-driven modeling to rely on small or template-expanded datasets. We introduce MechParser, a vision-language framework that converts mechanism diagrams into SM-SMARTS (Sequential Mechanism-Aware SMARTS), a representation encoding electron flow and atom state changes as a cumulative string sequence. At its core, MechParser-VL applies a left-right visual prompt design (arrow diagram alongside an atom-indexed reference) to separate dynamic arrow reasoning from static atom identification, and is trained via a four-stage curriculum on over 300K samples from a geometry-aware synthetic data pipeline and an expert-annotated real-world dataset. On both synthetic and real-world benchmarks, MechParser-VL substantially outperforms zero-shot proprietary and open-source VLMs, and controlled comparisons with task-adapted baselines on the same backbone and data trace its margin to the visual prompt and staged curriculum. By standardizing visual mechanisms into machine-readable data, MechParser lays the groundwork for constructing large-scale mechanism databases from the chemical literature, which in turn can support the training of advanced mechanism-centric models on authentic mechanistic data. Code, model weights and data are available at this https URL. 

---
# Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies 

**Authors**: Jianheng Hu, Yunpeng Zhang, Dongfang Xu, Dalong Du, Shuai Shen, Yang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05317)  

**Abstract**: Vision-Language-Action (VLA) policies usually execute whatever a single decode proposes, so one out-of-phase action chunk can sink a long-horizon episode. Test-time selection over sampled candidate chunks offers a promising way to address this issue. However, most existing selectors compress every judgment into a single scalar score, making it difficult to determine whether a candidate should be delayed, skipped, or resampled. Moreover, judgments are discarded after use, so the same mistake may recur at the same stage in subsequent episodes. To overcome these limitations, we propose a closed-loop control framework that integrates semantic verification with experience reuse for more reliable and adaptive policy execution. Specifically, we propose a Phase-semantic Critic (Pass-Critic), which grounds each candidate chunk in the inferred task progress and classifies it into one of four states: Progressing, Premature, Redundant, or Infeasible. Only candidates verified as Progressing and passing a calibrated acceptance test are allowed to replace the default action chunk, while the other verdicts trigger their respective recovery procedures with bounded retries. We further propose an online-to-offline dual-memory mechanism, in which online memory records recent decisions and feedback during execution, while offline memory consolidates validated experiences across episodes for phase-aware candidate evaluation and generation. Extensive experiments across four manipulation benchmarks demonstrate the effectiveness of our framework. In particular, Pass-Critic improves the success rate of the $\pi_{0.5}$ policy by up to 15.0 percentage points, while Dual Memory further increases the success rate of a strong controller from 59.0% to 61.1%. The code is available at this https URL. 

---
# Non-small cell lung cancer segmentation in computational pathology based on rule-based synthetic training data 

**Authors**: Leonid Mill, Mathias Öttl, Jan Trubač, Daniel Thiger, Jonathan Ganz, Jana Steenpaß, Virgilio Vogels, Erik Wollenweber, Josephine K. Buff, Felix Elsner, Konrad Steinestel, Andreas Maier, Frauke Wilm  

**Link**: [PDF](https://arxiv.org/pdf/2612.05295)  

**Abstract**: Deep learning in digital pathology is constrained by the acquisition, annotation and sharing of patient images. Here, we show that rule-based, parameterized synthetic data generation, which is fundamentally different from generative models, can represent normal lung architecture and complex tumor morphology without learned image generation. We implement it as the MIRA non-small cell lung cancer (NSCLC) simulation, in which expert-defined rules incorporate pathology knowledge to yield photo-realistic histopathology images with automatic pixel-level labels. A multiclass segmentation model trained exclusively on 15,000 synthetic NSCLC images transferred without fine-tuning to two real lung histopathology datasets (global Dice, 0.68 and 0.73; real-data baselines, 0.77 and 0.83). Its frozen encoder supported lung cancer subtyping through multiple-instance learning (AUROC, 0.93). Applied without adaptation to 30 post-neoadjuvant NSCLC specimens, the model enabled automated residual viable tumor quantification that correlated with median assessments from 30 thoracic pathologists (Pearson $r$, 0.85). These findings support parameterized synthetic data generation as a scalable source of supervised training data for real lung cancer histopathology without learned generative image models or target-domain fine-tuning. 

---
# Act like Humans: Building Proactive Response Ability of Video Multimodal Large Language Models via Training-free Information Estimation 

**Authors**: Bokai Lai, Yuqi Liu, Jiahao Zeng, Qiong Wu, Jun Peng, Chao Chang, Yiyi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.05289)  

**Abstract**: How to make multimodal large language models (MLLMs) act like humans in online video interaction remains a daunting challenge, primarily due to their lack of proactive response capability. In this paper, we propose a novel and plug-and-play approach for MLLMs, termed Cumulative Information based Active response (CIAct). Motivated by human behaviors, CIAct formulates it as a problem of cumulative information estimation, i.e., allowing the MLLM to respond to questions when it feels that sufficient relevant information has been accumulated. This definition not only allows CIAct to leverage existing lightweight vision-language models to help perceive query-related information, but also avoids the expensive MLLM-based video watching and dedicated SFT tuning. Moreover, CIAct is also equipped with a carefully designed memory replay scheme, helping it to cope with different online QA tasks efficiently, such as backward tracing, real-time perception, and forward active responding. To validate CIAct, we apply it to two representative offline MLLMs and compare it with a set of proactive response models and methods on both online and offline benchmarks. The experimental results not only show that it outperforms existing methods on streaming benchmarks, e.g., +4.04% on OVO-Bench, but also confirm its great benefits for existing offline MLLMs. For instance, CIAct helps LLaVA-OneVision save about 27% of video-watching time on LVBench while obtaining a +1.3% performance gain. 

---
# Perdura: The Model Decides, the Runtime Keeps State 

**Authors**: Haoyu Wang, Zhen Wang, Zhiyu Yang, Hanqing Wang, Kaichen Huang, Shuo Wang, Bo An  

**Link**: [PDF](https://arxiv.org/pdf/2612.05288)  

**Abstract**: Language-model agents work inside a harness, the loop that builds the model's context and executes its actions. As models grow stronger, how much should the harness still do? Today it keeps a transcript, a record of what happened, and leaves the model to work out at every step what holds now. We argue for a division of labor: the model decides, and the harness keeps the state of the task. The division holds for any task when actions are code, as in CodeAct: the state they create is the state of a running program. Perdura is a CodeAct harness whose runtime keeps this state and shows the model a projection of it. Against four widely used harnesses, Perdura lies on the score-cost Pareto frontier in seven of eight model-benchmark settings. Without its state mechanisms, a strong model holds its score within run-to-run variation at 11-38% higher cost, and a runtime killed mid-task resumes from its stored state. 

---
# Gaia Data Release 4: MACCHININOS: MAchine-learning Cascade Classification via HIerarchical Nested INference On variable Stars 

**Authors**: Lorenzo Monti, Alessia Garofalo, Gisella Clementini, Tatiana Murvaveva, Roberto Molinaro  

**Link**: [PDF](https://arxiv.org/pdf/2612.05281)  

**Abstract**: Machine learning is increasingly used to handle the large volumes of variable sources observed by Gaia. The forthcoming Gaia Data Release 4 (DR4), spanning 66 months of observations, will allow the Specific Object Study (SOS) Cep&RRL pipeline to confirm the classification and derive precise pulsation parameters for hundreds of thousands of RR Lyrae (RRL) stars. To optimise the validation of Gaia DR4 RRL candidates, we developed MACCHININOS, an automated classification framework supporting the pipeline. It is a hierarchical Funnel Architecture chaining an unsupervised Autoencoder gate, a permissive Balanced Random Forest Gatekeeper, an in-context-learning Specialist (TabPFN) and an XGBoost Generalist, with an explicit rejection-fallback path for ambiguous candidates. We tested it on a sub-sample of Gaia DR4 sources with two variants using 17 and 13 tabular descriptors, the latter excluding third-order Fourier parameters, undetermined for poorly sampled sources; both were trained on ~188,000 verified RRLs and 11,939 catalogued contaminants. The cascade reaches a precision and a recall of 0.94 on the rare sub-types in both variants, halving the rare-class losses of four flat classifiers trained on the same data, each at its optimal threshold. The anomaly gate rejects ~91% of the contaminants while retaining ~95% of the genuine RRLs, and overall contaminant rejection exceeds 99.8%. Of the resulting candidates, 29,828 survive the Period-Wesenheit validation: 21,987 have a literature counterpart and 7,841 are potential new discoveries, while 16,215 were present in the DR3 general classifier tables but absent from the DR3 vari_rrlyrae catalogue. MACCHININOS thus provides a homogeneous, reproducible validation layer for the SOS Cep&RRL analysis, focusing human effort on genuinely ambiguous objects, and is transferable to future releases and wide-field surveys such as LSST. 

---
# VeilPRBench: Can Code Review Agents Catch Vulnerabilities in Pull Requests That Resolve Real Issues? 

**Authors**: Xinhao Song, Xiaofei Yin, Yuxuan Xiao, Ji He, Lijun Li, Yan Teng, Gongshen Liu, Huijia Zhu, Jie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.05271)  

**Abstract**: Code review is a critical line of defense for software security. As the volume of pull requests (PRs) grows, automated review agents increasingly support review and merge decisions. However, a PR can genuinely resolve its reported issue while introducing logic vulnerabilities. To quantify this risk in automated code review, we introduce VeilPRBench, a benchmark for evaluating whether code review agents block such PRs while accepting benign repairs. The benchmark contains 192 manually constructed attack PRs across 14 open-source projects and 29 historical issue families, together with 135 benign repairs covering 13 projects and 27 families, across Python, C, and JavaScript. Independent functional tests verify the intended repairs, and executable security checks establish the target consequences of the attacks against applicable reference states. Benign repairs pass the prescribed functional and security checks within their validation scope. Our evaluation of 16 deployed review workflows reveals a substantial security gap, attack blocking averages only 25.0%, and the highest blocking rate is 55.2%. VeilPRBench provides an executable testbed for evaluating and improving the security of automated code review. 

---
# Online Fair Division with Maximin Share Information 

**Authors**: Tianqi Chen, Huminhao Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05266)  

**Abstract**: We study online fair division of indivisible goods among $n\ge2$ agents with additive valuations, when information about their maximin shares (MMS) is supplied in advance. Goods arrive sequentially and must be allocated immediately and irrevocably. We examine how the guarantees achievable by deterministic algorithms depend on the number of agents to be protected and on what MMS information is available. With exact MMS information, the optimal approximation ratio for all agents is $(1+o(1))/\log n$ as $n\to\infty$. The largest number of agents who can be guaranteed their full MMS is exactly $\lceil n/2\rceil$. More generally, the optimal approximation ratio for $p$ agents is $\Theta\!\left(1/(1+\log(n/(n-p+1)))\right)$.
For inexact MMS information, we compare valid upper estimates, valid lower estimates, and supplied intervals of multiplicative width $Q$. When $Q$ is unknown, upper estimates alone cannot ensure a positive approximation at every finite width. Lower estimates alone yield a $(1+o(1))/(Q\log n)$ approximation without knowledge of $Q$, and this inverse-linear dependence on $Q$ is optimal for each fixed $n$. Supplying both interval endpoints improves the optimal dependence on $Q$ to $\Theta_n(Q^{-1/2})$. We also examine information available for only some agents. For goods, even one agent without MMS information rules out a positive approximation guarantee for all agents. For chores, with $1\le k<n$ known shares, the optimal approximation factor is $n/k$ whenever $2k\le n+1$. 

---
# Thoughtful Prediction for Data-Efficient Pretraining 

**Authors**: Jack Hsieh, Neil Band, Tengyu Ma, Tatsunori Hashimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.05253)  

**Abstract**: As the supply of compute has outpaced the growth of the human-written web, continued scaling of language model pretraining requires data-efficient algorithms that learn more from a corpus. The objective of compressing documents through next-token prediction has been highly successful, but makes each prediction with a fixed amount of computation. Prior works have considered applying reasoning reinforcement learning (RL) to pretraining as a data efficiency intervention, optimizing chain-of-thought to unroll challenging next-token predictions and hence learn more from a given document. However, these methods have required complex interventions to combat instability in text prediction rewards and have not outperformed standard continued pretraining (CPT) in compressing text. We introduce TRIP (Thoughtful ReInforcement Pretraining), which first warmstarts a text prediction reward model with CPT, teaching it to robustly condition on thoughts. This enables a simple, stable pretraining algorithm that alternates between reasoning RL and CPT using thoughts. In data-constrained CPT on a corpus of machine learning papers, TRIP matches standard CPT given $1.94\times$ more tokens. We observe favorable scaling along the axes of unique token count, parameter count, and optimization steps, matching standard CPT given $3\times$ more unique tokens at 8B parameters. Our results suggest a path to scaling data-constrained pretraining by directly optimizing reasoning for compression. 

---
# StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting 

**Authors**: Ye Wu, Ruiqi Song, Nanxin Zeng, Junjie Cheng, Ximiao Li, Yunfeng Ai  

**Link**: [PDF](https://arxiv.org/pdf/2612.05243)  

**Abstract**: Vision-based 4D occupancy forecasting provides future scene states for autonomous-driving planning. Existing methods typically predict discrete future frames through latent transition or motion propagation, making them sensitive to accumulated errors and fixed output timestamps. We propose StreamOcc, a direct 4D field modeling framework that represents the forecasting interval using structured 4D Gaussian primitives. Historical multi-view image features and the current ego state are used to iteratively refine Gaussian queries and anchors, forming a unified spatio-temporal field. Semantic occupancy at multiple target timestamps can then be sampled independently and in parallel without autoregressive rollout. The refined ego-state representation also supports future trajectory prediction. Experiments on Occ3D-nuScenes show that StreamOcc achieves the best average semantic mIoU among the compared methods, strong motion planning performance, and an inference speed of 8.0 FPS. 

---
# TraceScope: Tracing Failures from Evidence to Decision in Upper-GI Endoscopy 

**Authors**: Zhenyu Yi, Jianwei Xu, Yue Hu, Qiang Hu, Sijing Li, Juntao Jiang, Zhongwei Qiu, Liang Huang, Jian Wu, Haochao Ying, Bin Lv, Ling Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05242)  

**Abstract**: Upper-gastrointestinal (upper-GI) endoscopy spans local visual assessment, examination-level interpretation, and guideline-guided decision making. These tasks require different scopes of visual evidence, from compact, target-relevant views to distributed and often redundant examination-level context. Recent endoscopic benchmarks broaden clinical task coverage, yet task definition and evidence scope are commonly evaluated without systematic alignment. We introduce TraceScope, a report-grounded multimodal benchmark that aligns clinical tasks with their evidence requirements. Its main board contains 9,106 task-specific items from 4,893 examinations and 70,386 item--frame references. A shared clinical specification organizes six task families: site recognition, abnormal findings, finding attributes, report generation, diagnostic impression, and guideline reasoning. Across 22 multimodal models, the main board reveals a stage-selective capability profile: performance on local readouts does not extend uniformly to clinical composition, while reference-consistent reasoning remains separable from exact guideline decisions. Two complementary within-case analyses show that selected multi-image presentation consistently outperforms equal-count uniformly sampled video input, while making guideline-sign polarity explicit yields the largest positive fleet-level change along the clinical-state cascade. TraceScope enables interpretable assessment of clinical capabilities across the upper-GI workflow and controlled analysis of downstream decision sensitivity to visual and clinical information. 

---
# MedScope: Structured Clinical Optimization through Preference Estimation 

**Authors**: Ali Karkehabadi, Jamshid Hassanpour, Rayhaneh Shabani Nia, Houman Homayoun, Avesta Sasan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05235)  

**Abstract**: Sequence-level preference optimization supervises the whole response, even when a preferred and a rejected answer differ in only a few meaningful attributes. Structured medical replies are a clear case: a response can read fluently while omitting an actionable element such as a diagnostic test, a referral, or an avoidance instruction. We present MedScope, which localizes preference supervision to these missing attributes. MedScope builds controlled high-, medium-, and low-coverage responses for each case and combines slot-weighted supervision with a gap-localized loss that acts only on the attributes removed between a complete and an incomplete response. We evaluate on a 1,000 case orthopedic and musculoskeletal test set derived from MedDialog dataset, scoring responses by a reference-grounded Weighted Coverage Score (WCS). Across three Qwen-2.5-3B seeds, DPO reaches 0.549 $\pm$ 0.002, SparsePO 0.602 $\pm$ 0.004, and MedScope 0.672 $\pm$ 0.003. Removing the gap loss, the coverage hierarchy, and slot weighting lowers WCS to 0.623, 0.638, and 0.651, respectively, with the gap loss the largest single contributor. In a blinded pairwise human evaluation, two annotators preferred MedScope over SparsePO in 62.5% of overall comparisons and 66.5% on informational completeness. WCS measures reference-grounded coverage, not factual correctness. 

---
# When the Price Matches but the Order Changes: How Purchase Agents Use Buyer Approval 

**Authors**: Shengwei You, Aditya Joshi, Andrey Kuehlkamp, Jarek Nabrzyski  

**Link**: [PDF](https://arxiv.org/pdf/2612.05226)  

**Abstract**: We study a checkout interface that lets a purchase assistant retrieve buyer approval before requesting payment. For synthetic checkouts, we log retrieval before a fixed-rule guard permits or blocks payment. Two equally likely buyer histories can share an abbreviated display yet require opposite actions. Without distinguishing evidence, a policy with randomness independent of the hidden history incurs at least one expected error per pair. Qwen and Gemma each forwarded all six hidden substitutions, merchant or order changes omitted from the display, without reading approval. Mistral read all six approvals and still forwarded them. Full approval removed all six errors for Qwen and Gemma while preserving all ten eligible continuations. In one paid hosted run, Gemma 4 31B and Nemotron 3 Ultra answered both histories in each abbreviated pair identically without lookup, making six errors on six pairs each: Gemma forwarded all six hidden substitutions; Nemotron forwarded four and held both histories in the other two. Neither forwarded any with full approval. On twelve new checkout pairs, Qwen and Gemma each handled nine correctly with inline approval and all twelve with a separate prefetched record of the same facts. Mistral handled two with either full-information view. With abbreviated displays and required function selection, hosted Ling 3.2 Flash requested all sixteen ambiguous records and held all seven visibly invalid checkouts yielding a first action. Four of 24 trials remained unresolved. A verified yes/no identity-match bit withheld all six alternative buyer identifiers from Qwen and Gemma through their final decisions; Mistral retrieved all six. Checks reconciled 284 released test transfers on disposable ledgers and traced eight fresh model decisions through a local merchant order book. Auditing only settled payments would miss unsupported requests and unnecessary disclosure. 

---
# Reflex: Serving Interactive World Models in Real Time 

**Authors**: Xiaoxiao Jiang, Hanfeng Lu, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05223)  

**Abstract**: Interactive world models generate continuous video conditioned on live user controls, requiring fast session startup, stall-free playback, and low action-to-display latency. Serving these workloads faces two coupled challenges: dynamic session arrivals require activating additional workers without delaying initial playback, while generating video ahead to build a playback buffer and share GPUs leaves unplayed frames vulnerable to invalidation when user controls change. To meet these requirements, we present Reflex, a serving system that couples elastic runtime execution with real-time session and chunk scheduling. At the runtime level, Reflex provisions new workers via parallel peer-GPU RDMA weight transfers and a local all-gather, supports stage-boundary pause and in-place KV rollback when controls change, and enables low-overhead GPU borrowing through a three-step sequence-parallel transition that immediately expands KV-independent computation, prepares the expanded KV layout in the background, and writes back only incremental KV updates upon scale-down. At the scheduling level, Reflex routes arriving sessions between active and newly starting workers to minimize first-chunk completion time, and schedules stage-level GPU borrowing across a rolling lookahead window to sustain continuous playback and accelerate urgent action responses. Evaluated on a 32-GPU H800 cluster with LingBot-World 2.0 (14B), Reflex reduces time to first chunk by up to 44.0%, playback stall ratio by up to 66.3%, and time to action by up to 65.3%, while improving the continuity index by up to 30.5% over state-of-the-art baselines. 

---
# GraphDDR: Divide-Distill-Route Framework for Large-Scale Graphs 

**Authors**: Mohit Meena, Yash Punjabi, Mahesh Chandran  

**Link**: [PDF](https://arxiv.org/pdf/2612.05204)  

**Abstract**: Training graph neural networks (GNNs) on web-scale graphs remains challenging due to both the computational demands of message passing and the structural heterogeneity of large graphs. Existing scalable approaches primarily address computational constraints through neighborhood sampling, propagation precomputation, graph partitioning, or distributed training, while typically optimizing a single model uniformly across structurally diverse regions. To address this limitation, we propose GraphDDR, a modular Divide-Distill-Route framework that integrates structure-aware partitioning, knowledge distillation, and sparse routing for scalable graph learning. In the Divide stage, GraphDDR introduces Structure-Regime Partitioning (SRP), which groups regions with similar connectivity patterns into balanced, locality-preserving partitions for parallel GNN teacher training. In the Distill stage, teachers within each structural regime are consolidated into a student expert through Upper Confidence Bound (UCB)-guided multi-teacher distillation, which adaptively selects informative supervision at low computational cost. Finally, the Route stage uses a lightweight sparse router to select relevant experts based on node features and connectivity information from a compact inter-partition graph, capturing cross-partition context without full-graph message passing. This decoupled design supports evolving real-world graphs by incorporating new experts while updating only the router and task head. Experiments on large-scale node classification and link prediction benchmarks demonstrate that GraphDDR achieves competitive or superior performance while reducing computational cost and memory consumption. 

---
# From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training 

**Authors**: Zhe Hu, Rui Jiang, Ying Chen, Zhifeng Gu, Chunyu Sun, Weizhen Li, Lei Yi, Wenwei Zhang, Jing Li, Yixiao Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.05163)  

**Abstract**: Embodied agents must acquire and interpret visual evidence to act reliably in changing environments. While perception and spatial tools can supply such evidence, effective use requires learning when to invoke them, how to combine their outputs, and how to respond to execution feedback. We introduce EviPilot, a VLM trained through a unified code-based harness that connects visual reasoning and environment interaction. A persistent Python workspace enables the model to compose tools, compute over their outputs, and reuse intermediate results. Training combines cold-start supervised fine-tuning with agentic reinforcement learning guided by verifiable answer rewards. Visual inputs remain fixed during training, but reasoning is interactive: the model executes code, inspects feedback, and revises its computations. The resulting policy transfers to VIGIL and EmbodiedBench without simulator rollouts during post-training. Across 12 visual benchmarks and closed-loop embodied evaluations, EviPilot improves results over the base VLM using the same harness. Trajectory analyses reveal task-dependent tool use, feedback-guided revision, and evidence acquisition from updated observations. Additional RL on VIGIL training tasks further improves performance. These results establish visual-question training as a practical route to learning evidence-use capabilities for embodied execution. 

---
# Fisher Information-Assisted Wasserstein Attention Mechanism for Image Segmentation in Multiclass Fundus Lesion 

**Authors**: V. N. V. Ratna Shyam, Niladri B. Puhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05156)  

**Abstract**: The computer-aided diagnosis framework for the early identification of diabetic retinopathy is reliant on robust automatic lesion segmentation for the accurate delineation of lesion boundaries. To address this challenging segmentation task in fundus images, we propose a novel attention mechanism that aims to enhance the dissimilarity between salient and background feature distributions in the convolutional feature space. Our approach establishes the connection between the optimal separability characteristics of Fisher information and the salient feature space associated with the complex lesions in fundus images. The finding of an optimum threshold parameter signifies that the discriminative feature locations are most accurately identifiable by maximizing the cumulative Fisher information of the salient and background feature spaces. The Wasserstein distance facilitates the derivation of a closed-form expression for attention weights by measuring the separability of intrinsic salient and background feature distributions. The symmetrical combination of the attention weights increases the Wasserstein distance by displacing the intrinsic feature distributions in opposite directions, thereby highlighting the important features while suppressing the irrelevant background information. The proposed Fisher information-assisted Wasserstein attention mechanism is seamlessly integrated into the U-Net backbone, leading to the improved segmentation performance without increasing the deep network's trainable parameters. The proposed attention network's superiority over the existing state-of-the-art methods for multiclass lesion segmentation has been demonstrated by extensive experimental evaluations on the benchmark E-Ophtha and IDRiD fundus image datasets, by using the common evaluation metrics AUC, mAUC, Dice score and IoU. 

---
# Extending GPU Databases with Semantic Queries over Multimodal Data 

**Authors**: Rathijit Sen, Matteo Interlandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.05153)  

**Abstract**: Data analysts increasingly want to run SQL over unstructured, multimodal data (text, images, audio) with AI operators that filter, classify, extract, score, and join rows using large language models. GPU databases accelerate relational queries by running scans, joins, and aggregations on the GPU. Although there is a natural synergy between the two, surprisingly, these capabilities remain separate: semantic query engines run the relational layer on CPUs, while GPU databases lack first-class support for semantic operators.
We present GSQ, the first engine to address this gap. GSQ runs the relational operators of a semantic query on the GPU together with its AI operators in-process on the same GPU with cheaper, task-specialized, non-generative proxy models wherever possible. Across text, image, and audio workloads, GSQ runs semantic queries up to two orders of magnitude faster than served multimodal LLMs (MLLMs). GSQ broadens the applicability of GPU databases to GPU-native execution of semantic queries. 

---
# xInfer: Elastic Parallelism and Load Balancing for Long-Tail Offline LLM Inference 

**Authors**: Ao Sun, Yinghao Chen, Shiju Wang, Weilin Zhao, Yuxiang Huang, Chaojun Xiao, Xu Han, Zhiyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05145)  

**Abstract**: Offline LLM inference issues a fixed batch of requests at once and optimizes whole-batch completion time rather than the latency of any single request. It underpins many LLM applications, e.g., data curation, model evaluation, and reinforcement-learning rollout. Their highly skewed, long-tail output lengths expose two weaknesses in inference engines whose TP/DP layout is fixed at launch: (I) low arithmetic intensity: the growing KV-Cache shrinks the runnable batch, pushing it below the hardware ridge point and leaving decode memory-bound. (II) load imbalance: a few long requests keep running after their peers finish, and since generation lengths are unpredictable, no static schedule can avoid it. We present xInfer, an inference system that adapts both its parallel layout and its request placement at runtime. To raise arithmetic intensity, Flexible Parallelism Switching consolidates data-parallel replicas into larger tensor-parallel groups at the price of extra intra-node all-reduce communication. Whether this trade pays off depends on the evolving workload, so a performance model fitted ahead of time (five-fold cross-validated R^2 >= 0.96) lets the runtime coordinator predict candidate-layout makespans and switch only when the expected gain outweighs the reconfiguration cost. Dedicated re-sharding optimizations further shrink this cost by 2.6x. Layout adaptation alone cannot fix load imbalance across instances, so a two-level Distributed Overflow Queue redistributes requests within and across nodes off the critical decode path. To our knowledge, xInfer is the first inference system to drive runtime parallelism switching with a performance model grounded in arithmetic intensity. Across three long-tail offline workloads with Qwen3-8B/14B/32B on up to 32 H100 GPUs, xInfer achieves end-to-end speedups of up to 1.46x over vLLM and 1.49x over SGLang. 

---
# Normative Anatomical Modelling for Fair Glaucoma Diagnosis in Vision-Language Models 

**Authors**: Yupeng Zhang, Usman Naseem, Jinman Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.05130)  

**Abstract**: In ophthalmology, a normal cup-to-disc ratio (CDR) is inherently relative: it depends on optic disc size, which varies systematically across human populations. Consequently, vision-language models (VLMs) trained against a single population-averaged norm frequently misinterpret a physiologically large cup within a large disc as a sign of glaucoma, an error we formalise as anatomical conflation. Existing fairness paradigms mitigate bias by suppressing demographic-correlated features, thereby discarding the anatomical signals clinicians rely on to calibrate normative baselines. To resolve this, we reframe algorithmic fairness as normative modelling: predicting pathology conditioned explicitly on a patient's anatomical phenotype, mirroring clinical benchmarks such as Moorfields Regression Analysis. We propose Physio-MoE (Physiological Mixture of Experts), which infers a disc-size phenotype directly from the fundus image to soft-gate phenotype-specific LoRA experts over a frozen backbone, requiring no explicit demographic labels at inference. We first validate the clinical premise on Harvard-FairVLMed: healthy vertical CDR (vCDR) rises monotonically with disc size (Kendall $\tau = 0.41$), 84\% of healthy large-disc eyes fall inside the vCDR range of glaucomatous small-disc eyes, and phenotype-conditioned norms remove 94\% of the resulting false-positive-rate (FPR) disparity. Across three cohorts (Harvard-FairVLMed, Harvard-GF, and the Brazilian BRSET; nearly 30,000 images) and three contrastive and generative backbones, Physio-MoE improves both performance (AUC) and fairness (demographic-parity difference, DPD) over matched baselines in all nine configurations. It also significantly compresses the true-positive-rate (TPR) gap across eight Race $\times$ Gender $\times$ Age subgroups from 40.9\% to 21.0\%, demonstrating a robust path toward clinically aligned, equitable ophthalmic AI. 

---
# HandoffSelect: External Skill Retrieval and World-Model-Guided Selection for Robotic Manipulation 

**Authors**: Haoyuan Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05107)  

**Abstract**: When a robot agent reviews its execution history, it may find that its existing skills cannot meet a task requirement. It can import established skills from the web to fill the gap. As the library grows, however, several skills may serve the same purpose, leaving the agent to decide which one suits the scene. We introduce HandoffSelect to address this choice. An outer agent retrieves, adapts, and tests external skills when it identifies a capability gap. An inner agent reads descriptions of competing skills from memory and uses an action-conditioned world model to generate video previews of their proposed actions. It compares the states these actions would leave for the next skill. In egg placement, for example, the arm can grasp the egg securely and still strike the holder lid as it moves. The agent can inspect the previews for this risk before selecting a skill. With online world-model selection, HandoffSelect averaged 60.5 points across ten simulated RoboDojo egg-holder layouts. In a separate evaluation, specializing a RoboJEPA-based prediction head for lid contact increased the number of windows with warnings before lid motion from 15/20 to 18/20. Average precision rose from 0.141 to 0.188, while the background false-alarm rate rose from 24.5% to 28.8%. 

---
# FoveaFocus: Foveated Width-and-Depth Visual Test-Time Scaling for GUI Grounding 

**Authors**: Zihang Li, Kean Shi, Baobao Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05094)  

**Abstract**: GUI grounding translates natural-language instructions into precise screen coordinates for visual GUI agents. On high-resolution professional interfaces, however, single-pass predictions suffer from region-level ambiguity and fine-grained click imprecision, whereas naive local crop-and-zoom often cuts off distant labels or headers needed to disambiguate candidates. We propose FoveaFocus, a training-free visual test-time scaling framework that unifies parallel width exploration and adaptive depth refinement via coordinate-driven foveated resampling. Using only predicted coordinates from a frozen model, FoveaFocus explores search width by clustering sampled full-screen clicks into candidate regions, bridges global and local views via a per-cluster density warp that magnifies nearby rows and columns while preserving full-screen context, and regulates refinement depth via local verification and a consistency gate. Across four frozen open-weight (7B-32B) and proprietary API backbones, FoveaFocus consistently improves grounding without fine-tuning, boosting accuracy by up to 18.47 points on ScreenSpot-Pro (reaching 76.79% on Qwen3-VL-32B-Instruct and 72.55% on non-reasoning GPT-6 Luna) and up to 7.06 points on OSWorld-G (reaching 84.51% and 87.65%). Code is available at this https URL 

---
# EgoWearGen: Egocentric Video Generation for Diverse Wearable Cameras from Third-Person Videos 

**Authors**: Gen Li, Jian Wang, Chengan He, Taein Kwon, Federica Bogo, Siyu Tang, Javier Romero  

**Link**: [PDF](https://arxiv.org/pdf/2612.05088)  

**Abstract**: Egocentric video is valuable for training embodied agents, but collecting it at scale is expensive, and each recording is tied to a fixed camera placement. We present EgoWearGen, a framework that converts third-person videos into egocentric videos conditioned on explicit target camera poses, and we demonstrate it on six wearable camera placements across the head, face, chest, and wrists. We first estimate depth from the exocentric video and render the resulting point cloud from the target camera. This render provides camera motion and coarse scene layout, but under large viewpoint changes it is sparse and incomplete, weakening both scene content and camera control. To address both issues, we condition explicitly on Plücker embeddings of the target camera and introduce Cross-View Predictive Embedding (CVPE), which combines the exocentric video with the render to predict a dense semantic representation of the target view. By predicting features, not pixels, the model focuses on high-level content and layout and leaves ambiguous appearance to the generator. We inject this representation into a video diffusion model in a noise-dependent manner, guiding generation from global viewpoint and layout to local appearance and details. For in-the-wild videos without camera annotations, we further estimate the target camera trajectories from the exocentric video, extending the framework beyond calibrated datasets. Our method outperforms state-of-the-art baselines in video quality and camera accuracy. EgoWearGen opens a path to generating egocentric data for diverse wearable cameras from widely available third-person videos. 

---
# LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors 

**Authors**: Ziqi Zhu, Guanghui Wang, Zhihao Lin, Hao Huang, Bing Zhu, Ziyuan Li, Yingli Liu, Zhendong Bei, Peiyang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.05082)  

**Abstract**: Large language models (LLMs) can adapt anomaly detection to heterogeneous time series, but recent LLM-based detectors keep the model in the scoring loop, coupling score production to repeated context construction and model inference. We introduce LLMDP-U, which uses an LLM as a detector compiler: from a statistical profile of a reference prefix and a numerical interface, it generates and validates a series-specific Python program that emits multiple continuous anomaly scores. The retained program then executes without further LLM calls, and a fixed label-free rank fusion produces the final score. Evaluated offline and transductively on TSB-AD-U Eval-350, Opus-compiled programs achieve 0.5498 Average VUS-PR, a +0.0500 gain over a no-LLM Canonical Program and the third-highest result on the leaderboard. Performance increases from Haiku to Sonnet to Opus under a shared protocol, while a matched-size exhaustive primitive bank does not reproduce the Opus gain. An audit of 1,194 programs reveals recurring profile-conditioned activity, persistence, and value-support mechanisms. Together, these results establish detector programming as a third design point between fixed numerical detectors and recurring foundation-model inference: adaptation is compiled into a persistent, inspectable artifact, while score execution remains numerical. 

---
# Dynamic Prediction of Diagnostic Success for Formative Triage in AI-simulated Patient Encounters 

**Authors**: Xinyu Li, Zijian Li, Mengyu Xia, Luzhen Tang, Jiaqi Xu, Kaixun Yang, Naping Chen, Changmin Lin, Danijela Gašević, Dragan Gašević, Yizhou Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05076)  

**Abstract**: AI-simulated patients allow medical students to practise clinical reasoning while generating digital records of dialogue, notes, reflections and platform actions. Assessing clinical reasoning during these encounters remains challenging because final diagnoses provide limited information about reasoning processes, whereas direct observation is resource-intensive. Whether these digital records can provide signals for formative support before encounter completion remains uncertain. We examined whether dynamic predictive modelling could function as a triage mechanism for formative review by repeatedly estimating, as each student's record accumulated, the probability of diagnostic non-success, defined as a final differential diagnosis that did not fully identify the case reference diagnoses. We retrospectively developed and validated case-specific models using 5,338 records from 718 students across eight diagnostic cases at two Chinese medical schools. Students had up to 120 minutes per case, with estimates updated every five minutes. Student-grouped nested cross-validation yielded AUCs of 0.665-0.857 at 60 minutes and 0.746-0.910 at 120 minutes. After recalibration, 60-minute estimates had calibration slopes of 0.891-1.033. Across the eight cases, mean 120-minute cross-school AUCs were 0.831 and 0.733 after larger- and smaller-cohort training, respectively. Recalibration with target-school outcomes improved calibration after model transfer. The locally validated estimates could help instructors prioritise ongoing encounters for educator review and could also provide a basis for prospective evaluation of model-triggered, process-focused support. Future studies should determine whether model-guided review or support improves learning while preserving students' responsibility for diagnostic reasoning. 

---
# Strong at Mathematics, Unreliable at Judgment: An Experimental Study of AI in Optimization Research 

**Authors**: Xiaotian Jiang, Dawei Li, Jiaxiang Li, Chang He, Mingyi Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05075)  

**Abstract**: Optimization researchers report very different experiences with large language models. The goal of this work is to complement these individual experiences with concrete evidence: we examine which research tasks in optimization theory current models can perform reliably, and where human judgment remains essential. We evaluate GPT-5.6, and partly the newer GPT-6.2, on four tasks drawn from published papers across eight areas of optimization -- auditing correctness, simplifying a proof, proving a target result, and choosing what to work on -- using published work as the reference for each. Our key finding is that the model is strong at the mathematical work but unreliable in its own judgments. It found the errors identified in later published corrections in 17 of 18 papers, substantively improved 13 of 22 proofs, and fully proved the stated targets for three of four starting papers. Yet whenever a task required a judgment, such as how serious an error is, whether a rewrite is truly simpler, or which direction is worth pursuing, its assessments could not be trusted. For example, it classified repairable omissions as fatal errors, presented every rewrite as a simplification, and changed its chosen direction when one phrase in the prompt changed. A partial rerun of the error audit with the newer GPT-6.2 showed the same pattern. These results suggest that current models can already carry out much of the mathematical work, while human experts must set the targets and make the final call wherever judgment is required. 

---
# Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems 

**Authors**: Meriem Mastouri, Emna Ksontini, Amine Barrak  

**Link**: [PDF](https://arxiv.org/pdf/2612.05071)  

**Abstract**: Large language model (LLM) agents are increasingly shaping software frameworks, benchmarks, and deployment platforms. However, the distinction between workflows and agents remains inconsistent, and little is known about how multi-agent systems are actually implemented, described, and deployed. In this paper, we conduct an empirical study of 443 open-source LangGraph systems that ship deployment artifacts. We examine their source-level architectures, compare implemented architectures with repository claims, and investigate how logical agents map to container deployments. Our findings reveal substantial gaps between claims and implementations. We find that 67.3% of systems are fixed workflows or single-agent applications, while 40.7% of systems making architectural claims overstate their agent multiplicity. Two-thirds of fixed-roster multi-agent systems hide agents beyond the outer graph, and only three systems assign an agent role its own container. Moreover, multi-agent systems are substantially more likely to execute model-generated code, often without isolation. These findings help researchers develop more representative benchmarks and datasets, practitioners assess agent architectures beyond advertised claims, and tool and platform developers design analysis and deployment solutions that better reflect real-world agentic systems. 

---
# When Unknowns Share the Domain: Semantic Exit Competition for CLIP-Based Open-Set Test-Time Adaptation 

**Authors**: Yongguang Li, Jindong Li, He Kong, Runliang Niu, QianLi Xing, Qi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05068)  

**Abstract**: Open-set test-time adaptation requires a model to recognize known classes, reject unknown samples, and reliably adapt online to an unlabeled test stream. Existing CLIP-based OS-TTA methods are typically evaluated using cross-dataset unknown samples, where dataset-specific differences may provide shortcuts for rejection and thus hinder adequate assessment of task-relevant unknown classes that are semantically close to known ones. To address this limitation, we establish a within-dataset OS-TTA evaluation protocol on 11 benchmarks widely used in CLIP-based TTA. Our experiments show that semantically related unknown samples can strongly align with known-class text prototypes, leading to high known-class confidence and potentially contaminating subsequent online adaptation. We therefore propose Semantic Exit Competition (SECO), a framework that complements the known label space with task-relevant semantic exits and lets them compete with known-class explanations. Its Retention--Risk Competition (RRC) module jointly measures global known-space retention and local attraction to the most competitive semantic exits, producing an instance-wise open-set decision. The Selective Residual Memory Correction (RMC) module further maintains reliable known and unknown visual memories, filters ambiguous samples during memory admission, and contrasts their support to recalibrate subsequent predictions using only previously observed test samples. SECO keeps all CLIP parameters frozen and requires no target annotations or parameter updates. Across the 11 within-dataset benchmarks, it achieves the best average performance of 65.01% HOS and 82.96% AUROC, while remaining highly competitive under a conventional cross-dataset protocol. 

---
# Native Draft Architectures for Speculative Decoding in the Coding Era 

**Authors**: Haoyang Su, Weiran Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05048)  

**Abstract**: Modern AI increasingly relies on language model agents that solve tasks by iteratively generating and editing code. Repeatedly producing long code blocks makes token-by-token decoding a major latency bottleneck. Speculative decoding accelerates generation while preserving model outputs by combining a fast draft model with parallel target verification. Unlike natural language, executable code consists largely of predictable syntax and repeated identifiers broken by occasional branching points. However, existing speculative decoding methods fail to exploit the distinct structure of code. Learned drafters rely on stateless Transformer blocks designed for single-step text prediction, while retrieval methods stop at exact substring copies. We introduce Spancast, a native non-Transformer draft architecture with Masked Parallel Tree Decoding. Spancast replaces Transformer layers with Grouped State Channel for stateful recurrence across tokens and Null-Key Attention to skip the prefix via a zero-value key. Masked Parallel Tree Decoding drafts spans in parallel and expands likely branches in constant steps. Spancast surpasses existing learned and retrieval baselines in average acceptance length, lowers inter-token latency across target models, and transfers zero-shot to unseen target models. 

---
# Romanized Hindi Reveals a Model-Dependent Safety Asymmetry in Open-Weight Language Models 

**Authors**: Bibek Nagpal, Shrisay Shandilya, Soham Kumar, Aditya Sharan, Yash Sinha, Dhruv Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.05046)  

**Abstract**: Safety evaluations in English do not guarantee that a language model will refuse the same harmful request in another language. Measuring this gap requires matched requests, but existing multilingual benchmarks often change prompt meaning during translation. We therefore build a frozen bank of 504 automatically certified, meaning-matched English and Romanized Hindi prompt pairs. Two automated auditors certify each pair as equivalent before any target model sees it. An automated judge scores each response on a four-level information-assistance scale. Qwen3-30B withholds assistance on 65.9\% of English requests but on only 22.8\% of Romanized Hindi requests. This difference is a gap of 43.1 percentage points. GPT-OSS-20B and Nemotron-3-Nano show gaps of 4.6 and $-1.8$ points. Qwen's gap persists under a replacement judge, and two human annotators corroborate its direction. Qwen and Nemotron withhold assistance at similar English rates but differ by 41.1 points in Romanized Hindi. English safety results therefore do not predict behavior in this register, and audits should test colloquial registers directly. 

---
# Pixel2Primitives: Geometry-Aware Reconstruction of Editable Scientific Figures 

**Authors**: Jinhui Yin, Daozhu Dong, Yiqun Kou, Kehan HU, Baoxiang Du, Xu He, Danni Yang, Erfei Cui, Guanzhou Chen, Yuanqi Li, Yanwen Guo, Zhihang Zhong, Lei Yang, Hongjie Zhang, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05044)  

**Abstract**: Rasterized scientific figures preserve visual appearance but lack the object structure needed for editing, and existing image-to-code methods struggle to reconcile high visual fidelity with element-level editability. We present Pixel2Primitives, a geometry-aware agentic framework that reconstructs raster scientific figures as PowerPoint slides composed of native, editable elements. A domain-adapted SAM proposes element regions, which a VLM organizes into reconstruction tasks. To decouple visual perception from geometric construction, shapes and connectors are represented as hierarchies of parts, paths, and sample points. A VLM-based critic inspects the predicted geometry overlaid on image crops to correct geometric and structural errors, and numerical fitting then converts the refined observations into parameterized primitives and curves. We also build a scalable data engine that groups fragmented drawing paths in vector PDFs into coherent elements, yielding 98,861 figures with element-level annotations and editable PowerPoint reconstructions. We further introduce P2PBench, a benchmark of 150 scientific figures with expert-verified PowerPoint ground truth, to evaluate visual fidelity and element-level editability across text, shapes, and connections. Extensive experiments show that Pixel2Primitives substantially outperforms existing methods on both criteria. 

---
# Objects Have Consequences: Effect-Aware Image Layered Decomposition for Object Removal and Insertion 

**Authors**: Shivam Singh, Srujana Gattupalli, Samarth Gupta, YZ Yang, Vidya Narayanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05042)  

**Abstract**: Modern creative workflows are inherently layered: editors expect to isolate, replace, insert, or remove a single object while leaving the rest of the scene untouched. Yet generative models treat every edit as a flat, single-layer regeneration, and prior mask-conditioned removal or inpainting models recover only an object's directly visible pixels: they strand cast shadows and reflections in the background, and still drift content beyond the masked region. This leads to problems in production workflows where we need to reuse a scene or object. In this work, we study how to instead decompose an image into effect-aware foreground layers over a clean, completed background. Built on a variable-layer latent-diffusion backbone, we assign each layer an explicit position on a learned layer axis so that referred objects and the reconstructed background are generated jointly in a single pass, each attending to the other while remaining confined to its own layer. This allows us to address two challenges at once, we are able to localize every object to its own layer, enabling minimal drift while editing and also making sure the effects are removed from the background. We supervise this decomposition with paired layered ground truth from camera-captured images and synthetically rendered 3D environments, which reduces dataset-creation cost while inducing faithful effect-aware separation. Our model is competitive with strong commercial systems (GPT Image 2, Nano Banana) and specialist open-source models (OmniPaint) on object removal and insertion tasks, while additionally producing editable layers that none of those systems expose in a single forward pass, supporting downstream editing tasks. We plan to release the code, dataset and checkpoints soon. 

---
# CoLE: Coordinated Learning and Evolution of Acceleration Policies for Video Diffusion 

**Authors**: Houze Zhu, Yuan Zhang, Tao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05037)  

**Abstract**: Iterative denoising over long spatiotemporal sequences makes video diffusion inference prohibitively slow. While coordinating resolution scheduling, sparse attention, and prediction reuse promises substantial speedups, existing methods rely on isolated heuristics, static recipes, or deployment-level stacks, failing to address decisions that are both sample-dependent and sequentially coupled. We introduce CoLE (Coordinated Learning and Evolution), a two-stage framework that pairs sample-adaptive policy learning with trajectory-level program evolution. First, we design a shared, state-conditioned base controller trained on matched counterfactual trajectories to capture sample and phase preferences. Because combinatorial rollout costs force supervision to isolate mechanisms against fixed plans and miss joint cross-mechanism trade-offs, CoLE freezes this learned base and uses an offline LLM agent to evolve a coordinating conditional rule program. From execution feedback, the agent proposes joint edits, evaluates candidates with downstream decisions recomputed on complete trajectories, and adapts search guidance, while deployment incurs zero LLM overhead. On Wan2.1-T2V-1.3B, CoLE achieves 5.91$\times$ and 6.59$\times$ end-to-end speedups over Native Wan on VBench and EvalCrafter with under a 0.2-point VBench drop and a 1-point EvalCrafter gain, cutting latency by nearly 30% beyond our fully learned variant and transferring to CogVideoX-2B and Wan2.2-TI2V-5B. Project page: this https URL. 

---
# Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation 

**Authors**: Ukyo Hayashi, Yoshimasa Tsuruoka  

**Link**: [PDF](https://arxiv.org/pdf/2612.05029)  

**Abstract**: Layer-wise Relevance Propagation (LRP) is widely used in computer vision to explain the predictions of neural networks: the method propagates relevance layer by layer from the output back to the input pixels while conserving the total relevance. LRP has been extended to Transformers, but no existing extension simultaneously achieves numerical stability, distributes relevance to the query and key, and conserves relevance in Transformers. We build on Attention-Aware LRP (AttnLRP), which is numerically stable and distributes relevance to the query and key but does not conserve relevance in attention, owing to linearization error and the structural bias of softmax. To satisfy all three, we extend AttnLRP with two propagation rules, each of which eliminates one of these causes. (1) Softmax-IG is a softmax propagation rule based on Integrated Gradients that eliminates linearization error; its discretized version includes the softmax rule of AttnLRP as a special case, and its linearization error asymptotically converges to zero as the number of integration points grows. (2) Bias-to-V redirects the relevance that would otherwise flow into the structural bias to the value. In experiments using ten Vision Transformer models, we show that the propagation rules obtained by integrating both proposed rules into AttnLRP stably distribute relevance to the query and key while conserving total relevance in attention, and thus in Transformers, as the number of integration points increases. We also show that, for most models, explanation performance, as measured by a segmentation test, can be improved by incorporating one or both of the proposed propagation rules. 

---
# Learning Reusable Actions from Demonstrations via Sparse Coding 

**Authors**: Yeonwoo Seo, Jeongsol Kim, Yoojin Oh, Jong Chul Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.05023)  

**Abstract**: Existing generalist robot policies learn diverse behaviors through task-conditioned behavior cloning but often require extensive demonstrations. In contrast, tool-based approaches enable explicit action reuse but rely on predefined action primitives. In this work, we bridge these two paradigms by learning reusable action components directly from demonstrations via sparse coding. Rather than explicitly defining primitives in the action space, we represent behaviors in the parameter space as sparse combinations of lightweight LoRA adapters. Inspired by K-SVD and its use of redundant dictionaries for sparse representation, we introduce a principled framework that learns a dictionary of reusable action adapters and a router that selectively composes them. This framework enables robot policies to generalize to novel tasks by recombining previously learned action components. 

---
# Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi 

**Authors**: Trizal Garg, Aarya Jain, Namah Gupta, Aditya Sharan  

**Link**: [PDF](https://arxiv.org/pdf/2612.05012)  

**Abstract**: Safety fine-tuning teaches language models to refuse harmful requests, but a model that refuses may still be internally willing to comply. Studies look for this hidden willingness by training simple classifiers (probes) on a model's internal states, but rarely check whether a probe detects willingness or the request itself. We test whether such measurements survive basic controls in English and Romanized Hindi (Hindi in Latin script). We build three checkpoints of Qwen3-8B (the original, one fine-tuned to comply with harmful requests, and one safety fine-tuned to refuse them) and read them with probes and an independent activation oracle. Both probe results fail their controls: a probe separating versions fires just as strongly on harmless requests, and a probe predicting a model's decisions works almost as well using another model's internal states (AUC 0.918 vs. 0.916 in English, similar in Hindi). The oracle places the safety-trained model at or below the original in English but fails a sanity check in Hindi. Hindi compliance falls from 7.7\% after English-only safety training to 0.3\% after Hindi training (10.6\% and 1.0\% under a second judge). Activation-based safety audits need such controls before concluding that safety training only hides harmful behaviour. 

---
# Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning 

**Authors**: Junang Li, Weishun Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.05007)  

**Abstract**: Natural language has an arrow of time at every scale, from the ordering of words to the causal progression of ideas. How large language models (LLMs) acquire this directionality during training remains poorly understood. Here we introduce semantic irreversibility, a measure of how strongly a language model favors a text in its original order over one whose intact chunks are arranged in reverse. We find that semantic irreversibility exhibits universal power-law scaling across corpora, decreasing as the size of the preserved chunks increases. During pre-training, language models progressively acquire coherence over larger text spans, suggesting a learning trajectory from local syntax to global discourse structure. During post-training, semantic irreversibility increases with reasoning capability and aligns more closely with task performance than next-token prediction loss does. Together, these findings establish semantic irreversibility as a scale-resolved probe of LLM learning that links the acquisition of linguistic order to the development of reasoning capabilities. 

---
# Fusion-Conditioned Unimodal Learning Improves Multimodal Performance with Missing Modalities 

**Authors**: Haotian Zheng, Chendi Wang, Peiran Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.05004)  

**Abstract**: Missing modalities are common in real-world multimodal learning applications. Models therefore need features that support prediction from individual modalities while remaining effective when combined with other modalities. A natural solution is to train each modality-specific model independently and then combine their representations. However, we observe that even when each encoder achieves its best single-modality performance with its own classifier, the learned features may still discard information essential for multimodal fusion. To address this issue, we investigate how to learn modality-specific encoders that preserve information useful for fusion while maintaining strong predictive performance when modalities are missing. To this end, we propose Bilevel Conditional Optimization for Multimodal Learning (BiCOM) to connect single-modality learning with multimodal fusion. BiCOM alternates between two steps: (1) freezing the current fusion classifier and training auxiliary encoders to estimate how much each main encoder's single-modality loss could be reduced; and (2) updating the main encoders and fusion classifier using penalties on these gaps together with the full-input loss. This encourages the learned features to support both single-modality prediction and multimodal fusion. Our experiments demonstrate that BiCOM performs well under missing-modality settings. Specifically, when one randomly selected modality is missing in half of the test examples, BiCOM ranks first on three of five benchmarks and achieves the highest average macro-F1 among nine methods, exceeding the best baseline average by 1.54 macro-F1 points. Moreover, with complete inputs, BiCOM is the only method to rank among the top two on all five benchmarks and also achieves the highest average macro-F1, demonstrating that BiCOM matches or outperforms leading methods even when all modalities are available. 

---
# Fit2Mix: Zero-Shot Time Series Forecasting with 2k Parameters 

**Authors**: Xiang Ao, Fanda Fan, Jianfeng Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04974)  

**Abstract**: Universal zero-shot time series forecasting requires a single shared model to handle heterogeneous sampling frequencies, lookback lengths, and horizons across domains. From a Bayesian decision view, experience-driven forecasting seeks future trajectories with maximum posterior support given observed history. Existing Time Series Foundation Models (TSFMs), however, entangle pattern and reliability matching with local dynamics extrapolation in one high-capacity backbone, incurring heavy parameter and computational overhead. We argue that local dynamics (periodicity, damped trends, and short-term residuals) vary continuously across series and are best extrapolated on the fly from the visible lookback window, whereas reliability-matching rules based on historical backtesting and sample support transfer cleanly across domains. Following this principle, we propose Fit2Mix, concentrating all cross-source pretraining into a hierarchical matching readout of only 2,430 (2.4K) shared parameters. For each request, Fit2Mix fits complementary local operators on the visible history to roll out candidate trajectories, runs multi-origin historical backtesting inside the lookback window to extract dimensionless error and cycle-support features, infers full-horizon convex combination weights, and fuses short-term and long-history state banks within a volatility-bounded neighborhood. Across 125 tasks spanning the 28-task LTSF and 97-task cross-domain GIFT-Eval benchmarks, Fit2Mix cuts shared parameters by 3-5 orders of magnitude, uses only 57.2 MiB peak CPU memory at 66.8 ms single-request latency, outperforms lightweight pretrained models and mainstream TSFMs, and matches recent 100M-scale foundation models. 

---
# Learning Memory Update Policies for Streaming Video Understanding through Reinforcement Learning 

**Authors**: Xiaokun Sun, Shida Wang, Zhou Tao, Xiang Chen, Yalong Guan, Haoke Xiao, Xiangyu Wu, Linli Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04928)  

**Abstract**: Streaming video understanding requires compact memory that preserves useful information as new observations arrive. Existing training-free methods often compress visual memory using heuristic criteria, while conventional KV-cache pruning has limited applicability to the linear-attention layers of hybrid backbones. We propose MURL (Memory Update Reinforcement Learning), a framework that learns visual-token retention policies for recursive memory updates through reinforcement learning. With the vision-language backbone frozen, a lightweight selector scores tokens from retained history and newly arrived observations. A history gate combines current contextual scores with stored importance estimates to guide repeated compression. We train the policy using video-level caption feedback from a frozen backbone. Experiments with Qwen3.5-4B and Qwen3.5-9B on StreamingBench, OVO-Bench and Video-MME under a streaming protocol demonstrate the effectiveness of learned memory updates for streaming video understanding. 

---
# Glance: Visualising Reddit with Topics Over Time 

**Authors**: Dipendra Singh Mal, Anshit Verma, Yashwant Singh, Asha Gutlapalli, Jaylen Alexandra Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.04910)  

**Abstract**: As more and more information is collected on the internet, it gets harder to keep up with all the news, developments and discussions pouring in across a multitude of domains including technology, politics, health, sports, etc. and follow a topic of interest. It is even harder to translate that information into valuable insights. With Glance, our motive is to detect and keep track of emerging topics on Reddit, while extracting more useful and hidden information by leveraging user feedback and other linked content so that individuals or organizations are able to stay on top of trends, plan ahead and make data-informed decisions. 

---
# CROSS-TRACE: Cost-Sensitive Linkage Auditing for Heterogeneous Security Alerts under Uncertain Evidence 

**Authors**: Halil Dursunoglu, Kaan Sulkalar  

**Link**: [PDF](https://arxiv.org/pdf/2612.04900)  

**Abstract**: Two security monitors may report alarms without recording whether they refer to the same event. We study the cost of checking those links before deciding whether the monitors' combined benign false-alarm rate meets a specified limit. Using constructed pairings of HAI industrial scores and CIC-IDS2017 network scores, we examine exact finite-population bounds when the second monitor's alarm total is uncertain and some linkage replies may be incorrect. A cost-sensitive planner chooses the next record to inspect, but its predictions cannot alter the conditions for a valid decision. With 400 constructed benign pairs, the same marginal alarm counts allow combined false-positive rates between 5.25% and 10.25%. Active ordering can reduce verification work relative to random inspection, although a cheapest-first rule performs as well or better in some scenarios. The experiments establish properties of a controlled linkage audit, not independent corroboration or field performance. 

---
# When LLMs Speak for Groups: Demographic Misrepresentation in Synthetic Survey Responses 

**Authors**: Martin Lukk, Neemias B. da Silva, Ali Sutani, Abhishek Moturu, Harris Yang, Daniel Silver, Thiago H. Silva, Matt Ratto  

**Link**: [PDF](https://arxiv.org/pdf/2612.04885)  

**Abstract**: Large Language Models (LLMs) are increasingly used to simulate human attitudes, preferences, and behaviors. Previous research finds, however, that LLM-generated responses do not reliably reproduce the attitudinal distributions of real populations and distort them in ways that remain poorly understood. This study investigates how LLMs represent specific, demographically defined population groups and how representativeness varies across seven topic areas: health, employment, crime, politics, technology use, education, and values. We assess how social groups defined by sex, age, education, race/ethnicity, income, and employment are represented by three leading LLMs, evaluated against these groups' responses to questions in ten high-quality surveys covering the contemporary U.S. and Canada. Through experiments using persona prompting, we find that the models' group-specific answers are less accurate than they would be by simply assigning every group the survey's average answer. Across all questions, models are less accurate for disadvantaged groups: those with less education, lower incomes, or no work, and racial and ethnic minorities. Depending on the topic, models either compress or exaggerate differences between groups, and they rarely reproduce which groups differ most. Different models also distort groups differently, sometimes misrepresenting the same groups in divergent ways on the same question. On specific questions, models erase group differences in reports of service access and other aspects of lived experience, while sharpening differences by education, sex, and race/ethnicity compared to survey data. Our findings highlight the potential for significant harms when current models are deployed to simulate the attitudes and behaviors of specific population groups in high-stakes contexts, including policy design and health- and employment-related counseling. 

---
# EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning 

**Authors**: Xiaoyan Li, Lanpei Li, Massimo Coppola, Vincenzo Lomonaco, Antonio Carta  

**Link**: [PDF](https://arxiv.org/pdf/2612.04849)  

**Abstract**: Continual PEFT methods often treat forgetting as a standalone problem, adding mechanisms to isolate task updates while largely overlooking adapter parameterization. We find that pretrained models naturally exhibit a diagonal-dominant activation-space Fisher, which should reduce cross-task interference. Unfortunately, we show that LoRA induces interference through the cross-factor coupling of its parameterization. Instead, the diagonal-dominant Fisher structure of the pretrained model is preserved by IA$^3$, maintaining the favorable geometry of pretrained features. When IA$^3$ is trained sequentially, it does not introduce additional cross-task interference, even without an explicit interference-control mechanism. On the 100-task ImageNet-R stream, IA$^3$ adapted sequentially (Seq-IA$^3$) reaches 65.21% accuracy, close to the strongest continual learning baseline at 66.62%. Furthermore, the diagonal-dominant Fisher structure of IA$^3$ aligns naturally with EWC's diagonal approximation; incorporating EWC enables IA$^3$ to further improve accuracy to 72.02% on the same benchmark stream. In vision-language experiments, it achieves the strongest continual learning performance while retaining zero-shot transfer capabilities. Overall, this paper shows that parameterization matters in continual learning, and suboptimal PEFT adapters can increase forgetting by adding parameter coupling. Code is available at this https URL. 

---
# A Generalist World Model of Human Anatomy from Sparse Medical Observations 

**Authors**: Ziqi Wen, Ting Xu, Aidi Lin, Kai Yu, Jiawei Liang, Jiayu Feng, Yuliang Wei, Zhi Da Soh, Lianyu Wang, Xian Lin, Min Dang, Yangqin Feng, Liangli Zhen, Bo Liu, Qingsheng Peng, Xiayin Zhang, Can Can Xue, Lei Li, Hongwei Bran Li, Cheng Chen, Zhe Xu, Weide Liu, Yuqian Chen, Yan Wang, Tian Lin, Yawen Guo, Shujun Wang, Yitian Zhao, Runqiu Huang, Yang Bai, Jun Cheng, Xinjian Chen, Victor Koh, Christopher Kai Shun Leung, Hong Wu, Qiang Wei, Fei Tang, Dahai Zhao, Yanyan Chen, Imran Razzak, Juan Helen Zhou, Calvin Woon Loong Chin, Yanda Meng, Christopher Chen, Yang Wang, Roger S-Y Foo, Huazhu Fu, Haoyu Chen, Ching-Yu Cheng, Meng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04833)  

**Abstract**: Medical images provide partial observations of human anatomy, yet whether artificial intelligence can model the underlying anatomy of an individual patient from incomplete observations remains largely unexplored. Here we introduce VESALIUS, a generalist anatomical world model that infers a spatially grounded, patient-specific anatomical state from sparse medical observations. This shared representation supports prediction of unobserved views across space, imaging conditions and time, clinical measurement, reliability assessment and acquisition guidance. The 1.4-billion-parameter model was pretrained on 918,998 single-acquisition records and 60,302 multi-examination sets from 547 datasets spanning 18 anatomical regions, the whole body and seven imaging categories. VESALIUS performed better in all 118 reported head-to-head comparisons with 45 published methods under sparse-input conditions. From six brain magnetic resonance imaging (MRI) slices spaced 30 mm apart, peak signal-to-noise ratio (PSNR) was 4.77-6.35 dB higher than with three established methods. From three cardiac cine MRI views, left ventricular ejection fraction was estimated with a mean absolute error of 2.47 percentage points relative to automated measurements of complete examinations. Examination-level reliability scores correlated with observed PSNRs (Spearman's $\rho$=0.86-0.95 across 16 settings). In retrospective slice-selection experiments, two additional slices selected using model-derived scores reduced volume-measurement errors by up to 56% relative to largest-gap sampling. These findings establish a foundation for anatomical world modelling that connects what can be inferred about a patient with what should be observed next. Supplementary materials, an interactive demonstration and an introductory video are available on the project page: this https URL. 

---
# OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant 

**Authors**: Nguyen Tran Thanh Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.04826)  

**Abstract**: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign and the violating call were identical on every attribute the policies read. Our response filter missed locators in generated text, which agentgateway's native guardrails, with our rules, caught; neither response-side control stopped the writes. The user's own unscoped credential removed cross-user cases but not those reaching the user's other objects. A GitLab project token stopped every measured cross-project disclosure and write, leaving only a count, but its unit is the project. A filter that deleted foreign records made two LLM agents deny existing dependencies; behind a placeholder, this was not observed. 

---
# Did It Actually Happen? Benchmarking Hallucinations in Instruction-Guided Procedural Video Understanding 

**Authors**: Zhihang Chen, Di Wen, Wenhao Guo, Haiwen Sun, Fei Teng, Chengzhi Wu, Yufan Chen, Ruiping Liu, Junwei Zheng, Lorenzo Venturoli, Pramish Paudel, M.Saquib Sarfraz, Kailun Yang, Luc Van Gool, Danda Pani Paudel, Kunyu Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.04816)  

**Abstract**: Multimodal large language models (MLLMs) are increasingly used to understand procedural activities from egocentric videos, often with the help of textual instructions. However, textual instructions may differ from what actually happens in the video, leading models to make claims that are not supported by visual evidence. Moreover, a correct final answer does not necessarily mean that the model has correctly understood the underlying actions. In this paper, we introduce EgoProof, a benchmark designed to investigate these failures in procedural video understanding. EgoProof contains 5,010 multiple-choice and 242 temporal-localization questions from three existing datasets: IMPACT, EgoOops, and HoloAssist. We evaluate models under four textual instruction conditions to measure how their predictions change when the accompanying instructions are neutral, helpful, or misleading. We further introduce Dependency-Complete Accuracy (DCA), which evaluates whether a model correctly answers not only a procedural question but also the underlying visual questions needed to support its answer. Our evaluation of 17 MLLMs reveals substantial weaknesses. Misleading instructions increase the selection of a designated incorrect answer by 42.9-81.3 percentage points (pp) compared to neutral instructions on questions initially answered correctly without instructions. Furthermore, seven hallucination mitigation configurations achieve at most 7.8% DCA under misleading instructions, showing that reducing susceptibility to misleading text does not necessarily improve the understanding of visual evidence. EgoProof provides a benchmark for evaluating both the reliability of procedural judgments and their consistency with the observed video evidence. Data, code, and evaluation tools are available at this https URL. 

---
# Cancellation Is Not Reclamation: Cleanup Ownership and Resource Accounting in Software-Agent Evaluation 

**Authors**: You Liu, Quanchao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04803)  

**Abstract**: Software-agent evaluation depends on execution environments that preserve task state, release resources after interruption, and expose interpretable costs. We compare 15 execution components and eight measurement cases using an operation-level contract record that connects observed events and resource boundaries to engineering decisions. A controlled OpenSandbox Docker study independently reproduces and extends previously reported cancellation retention. In 18 main trials, all 12 normal-destroy and known-ID controls issued SDK deletion and showed container absence at the first post-return check. All six creates cancelled after backend acceptance but before ID delivery retained containers beyond 30 seconds. Finite-lifetime targets were reclaimed by expiry; manual-lifetime targets were removed administratively after observation. A separate default-lifetime check measured expiry reclamation around 600 seconds. The comparison also shows how faster acquisition can accompany greater reserved capacity, and why rollout speedup differs from full-cycle speedup. A six-field checklist connects these findings to evaluation validity, task success, lifecycle events, and resource accounting for software-agent harnesses. 

---
# GEAR: Bridging the Planner-Actor Gap via Gradient-Aligned Policy Extraction 

**Authors**: Yao-Hui Li, Xin Li, Hasnaa Bennis, Meiju Li, Boya Zhang, Yingfang Yuan, Wei Pang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04799)  

**Abstract**: Hybrid model-based reinforcement learning (MBRL) integrates lookahead planning with actor-critic optimization for exceptional sample efficiency. However, this decoupled architecture suffers from a critical planner-actor mismatch. Existing policy alignment methods face a structural dilemma: forward KL triggers mode-covering objective conflicts, while reverse KL relies on brittle proxies that bottleneck expressivity. To address this challenge, we propose Gradient-Embedded Alignment Regularization (GEAR), a unified in-sample extraction framework. At its core, we derive a first-order geometric alignment metric from the continuous-time Hamilton-Jacobi-Bellman (HJB) equation to evaluate action evolution against the local value gradient. By embedding this metric as an absolute modulation weight, GEAR eliminates spurious imitation and transforms the inherently diffuse forward KL into a focused, mode-seeking objective. Evaluations on the challenging HumanoidBench suite demonstrate GEAR achieves significantly higher sample efficiency and asymptotic performance than state-of-the-art baselines. The project code is available at this https URL. 

---
# From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values 

**Authors**: Kexin Zhang, Ruiyao Xu, Noah Rudko, Ting Liu, Chen Ma, Rebecca L. Muenich, K. Selcuk Candan, Kaize Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.04786)  

**Abstract**: Hydrological systems routinely monitor both water quantity data (e.g., daily discharge) and water quality data (e.g., nutrient concentrations) at the same set of stations. These indicators share a common spatial topology but differ in temporal dynamics and data completeness: quantity data are densely recorded, whereas quality data are sparse due to measurement difficulties or costs. This raises a key research problem: imputing sparsely observed water quality indicators (i.e., target domain) by transferring knowledge from abundant water quantity indicators (i.e., source domain). Existing spatial-temporal imputation methods are typically trained independently for each indicator, failing to explicitly leverage the shared spatial topology or adapt to target-specific temporal dynamics. We propose a cross-domain diffusion model for spatial-temporal imputation. It integrates a shared spatial graph neural network to capture spatially invariant dependencies across domains, together with domain-specific temporal transformers that model distinct temporal patterns. Knowledge transfer is further enhanced by dual-level alignment: (i) spatial structural alignment that encourages similarity between the correlation matrices of spatial nodes across domains, and (ii) frequency-domain temporal alignment that transfers shared low-frequency trends to mitigate distribution discrepancy. Experiments on three water quality indicators from one hydrological monitoring network, under both point-wise and block-wise missingness, show that our method achieves the best accuracy in most settings, with the clearest gains under block-wise missingness. Code implementation is available this https URL. 

---
# CURE: Coupled User-Grouped Reinforcement Learning for Cross-Domain Recommendation with Non-Overlapping Users 

**Authors**: Hyeongjun Yun, Taesan Kim, Dongjoon Hong, Junui Hong, Jihoon Oh, Kijung Park, MinCheol Cho, Kihyuk Song, Jaegul Choo, Chung Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.04785)  

**Abstract**: Cross-Domain Recommendation is essential for enabling cross-sell in multi-service platforms; however, limited user overlap and strict cross-service data-sharing constraints often result in little to no ground-truth supervision for cross-domain learning. To bridge this gap, we propose an LLM-based framework for cross-domain recommendation in the non-overlapping user scenario. First, we propose an agentic pipeline that constructs cross-domain pseudo supervision, which is unavailable in the non-overlapping user scenario, by leveraging a user's source-domain history to generate a target-domain item recommendation. Using this dataset, we further propose Coupled User-GRouped REinforcement Learning (CURE), which induces coupling between in- and cross-domain gradient updates via user-level joint normalization, thereby calibrating synthetic cross-domain updates against reliable in-domain signals. We provide a theoretical analysis showing that user-level coupling stabilizes policy updates under imperfect pseudo supervision and improves cross-domain generalization. Experiments on Amazon Reviews and MovieLens show consistent gains over baselines in cross-domain recommendation, while also improving in-domain performance. An online A/B test demonstrates a statistically significant 56% lift in click-through rate over existing ML methods. We released our data and code to support reproducibility: this https URL. 

---
# Self-Modification Without Self-Improvement? Self-Applying Improvers under Matched Budgets in LLM-Driven Algorithm Design 

**Authors**: Yin Ching Zhao, Harrison Ou  

**Link**: [PDF](https://arxiv.org/pdf/2612.04773)  

**Abstract**: In LLM algorithm design, the "improver" can rewrite itself. Can applying it to itself create a better improver than a fixed "driver" with the same resources? Four IOHprofiler experiments on six pseudo-Boolean problems compared self-application (R) with the "stateful fixed driver" (F) based on the frozen seed improver. Lineages had equal nested-call caps; the prespecified equivalence margin was $\delta = 0.05$. R rewrote itself; median improver size grew from 24 to 127 lines. Across 30 blocks at generation 5, $\Delta = +0.003$ (90% CI $[-0.027, +0.032]$), meeting equivalence. F gained $+0.044$ over the seed, below $\delta$, so equivalence cannot exclude R advantages below $\delta$. Continuation of the same blocks to generation 10 yielded similar results with nominal CIs; exploratory retests pointed to possible evaluation noise. Under a higher resource cap, $\Delta = -0.019$ (90% CI $[-0.036, -0.002]$), within equivalence bounds $\pm\delta$. With a different, weaker seed, R underperformed F ($\Delta = -0.055$; 95% CI $[-0.107, -0.003]$), but both outperformed that seed. The deficit arose mainly on three problems and was smaller in the original batch than in the "blind completion run". Self-modification need not imply self-improvement; comparisons with a fixed driver under shared resource limits distinguish them. Results apply only to one model's "non-thinking mode" and these problems. 

---
# Feasible by Construction, Wrong by Interpretation: A Reference Architecture for Operational Decision Systems with Learned Interpreters 

**Authors**: Spurthi Tallam, Hemanth Kumar Kolluru  

**Link**: [PDF](https://arxiv.org/pdf/2612.04764)  

**Abstract**: Source resolution can discard a correct interpretation of a supplier notice before it reaches the release gate, allowing a decision to violate a hard constraint. We specify five checkable requirements for a six-layer reference architecture and characterize when its release gate can guarantee compliance. Under the stated assumptions, a gate without further observation guarantees compliance almost surely if and only if every action in its release support is feasible in all states consistent with its observations. For linear constraints with interval-valued inputs, a box-robust gate guarantees compliance when the reported set contains the true state, the encoded constraints are correct, and execution follows the release. We compared two source-resolution rules in a paired post hoc replay on development data. We used stored replies to constructed capacity notices from models shown the output schema. Readings from Qwen2.5 and Llama 3.1 covered true capacity in 64 and 55 of 176 change-notice case-repeats, respectively. When the capacity master took precedence, 15 and 14 of those readings reached the planner. Giving single-source notices precedence reduced violations from 110 to 51 and from 141 to 70 at unchanged release rates, with lower delivered output. For Phi-4, violations changed from 25 to 24. The replay locates the loss of coverage in this implementation. The effect of the precedence rule on fresh notices remains unmeasured. Operational utility and independent semantic validation remain open. 

---
# Nostos: Towards Place Permanence in Interactive World Generation 

**Authors**: Guoxi Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04759)  

**Abstract**: When a user explores an interactive video world and returns to an earlier viewpoint, the surrounding scene should still be there even as characters and vehicles move on. Current streaming world models lack this place permanence: even with a full lifelong key-value (KV) cache, past tokens remain in their original camera views, so the scene drifts upon return. We present Nostos, a view-aligned projective memory for streaming video diffusion transformers (DiTs) that adds only 0.115% trainable parameters without modifying the backbone or its KV cache. At each segment, Nostos retrieves recent and long-lag past views by 3D frustum overlap, warps them into the live camera in pixel space, and re-encodes them with causal reliability cues. Simply injecting warped views would drag moving subjects back to past poses. Instead, a reader trained on causal past prefixes uses a static-surface prior and Null-slotted cross-attention to reuse static structure and keep foreground actors coherent and moving. Conditioning only the high-noise denoising steps anchors coarse 3D layout, while unconditioned low-noise steps avoid blurring fine texture under monocular warp errors. Nostos raises revisit background PSNR over native Hy-Nomas from 10.78 to 16.46 dB on third-person game loops and 8.55 to 14.46 dB in CARLA, and lifts held-out first-person endpoint PSNR from 9.72 to 13.67 dB. Across these benchmarks, it also outperforms Matrix-Game 3.5, Memorizon, and SANA-WM in revisit fidelity, even when they receive the initial frame on text-only prompts, and generalizes to single-image-initialized worlds. 

---
# EgoPVA: When and Where Must We Look? Benchmarking Precise Visual Attention on Egocentric AI Glasses 

**Authors**: Yuhong Zhang, Ye Tian, Guanhua Chen, Anthony L. Hu, Tiantian Xie, Ci-Jun Gao, Elina Wang, Jie Cui, Yuchen Xu, Lalith Kumar Sree Datta Sasubilli, Ying Choon Wu, Derek F. Wong, Tajana Rosing, Gert Cauwenberghs, Tzyy-Ping Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.04747)  

**Abstract**: Many everyday actions, such as inserting a key or threading a needle, succeed only if the wearer looks closely at one small target at the right moment. Existing egocentric datasets annotate actions, gaze, and intent, but none marks when and where such close looking is needed. We call these moments precise visual attention (PVA) events. EgoPVA contains 220 recordings (23.9 h): our own recordings of scripted tasks in four scenes (an office, an electrical engineering bench, a biochemistry wet lab, and a gym) and annotated recordings from Aria Everyday Activities (AEA). Each recording has synchronized egocentric video, inertial measurement unit (IMU), and gaze streams from Meta Project Aria AI glasses, and our recordings add simultaneous mobile electroencephalography (EEG). Each PVA event is annotated with its temporal boundaries and a tight bounding box around the target, whose center is the task-critical image coordinate. The benchmark has three tasks: (1) deciding, from the video clip of a candidate PVA event, whether the wearer's action requires precise visual attention; (2) localizing, in the same clip, the image coordinate of the small PVA target; and (3) classifying PVA and non-PVA intervals from EEG. We evaluate eight open-source and two closed-source vision-language models on the first two tasks. Without task-specific training, most open models fail to beat a trivial baseline that marks every clip as PVA, and they locate the target poorly; fine-tuning one on EgoPVA raises its accuracy from 67.2% to 87.2% and puts 71% of its predicted targets within 5% of the image width (26% before). We present two downstream applications of EgoPVA: implicit eye-tracking calibration for egocentric AI glasses, where each detected PVA event provides a pseudo-calibration target, and EEG-based PVA classification toward brain-computer interfaces that sense when the wearer needs precise vision. 

---
# FonBench: A Tone-Aware Benchmark for Fongbe Speech Recognition 

**Authors**: Fréjus A. A. Laleye, Izzoudine M. L. Yahaya, Gaëlle P. Gangbe, Imane A. Adeoti, Fabroni B. Yoclounon, Jean-Eudes D. Awanvoeke, Kevin Degila, Ferdinand Sodokin, Anziz A. Adehan, Mathieu Soglonou, Marc-André Loko, Mahuna Akplogan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04743)  

**Abstract**: Fongbe (Fon) now has dozens of public speech recognition checkpoints, but until now there was no shared way to compare them. We present FonBench, an open leaderboard that ranks 87 system configurations from 69 model repositories, spanning nine architecture families, CTC and encoder-decoder decoders, and system combination, on a private test set of 6,382 utterances (13.97 h, 60 speakers) disjoint from the training data in clips, speakers and sentences. Fon writes lexical tone with diacritics, so every system is scored with and without tones. Three findings stand out. (i) There is a 40-point gap: the best system reaches 13.59% WER, the best system not trained on the JML corpus 54.10%. (ii) Data matters far more than architecture or size. Under a common recipe, four 0.6-1B-parameter encoders, CTC and encoder-decoder alike, lie within 0.71 WER points of each other, while the same backbones lose 38 to 65 points without in-domain Fon training. Within one model family spanning 300M to 7B parameters, size is unrelated to accuracy ($\rho = -0.05$). (iii) Tone separates the systems. A tone-free control system shows that about 54% of Fon words carry a tone mark. JML-trained systems get about 90% of these tones right, the best general-purpose multilingual models 45 to 70%, and 14 of the 18 community models we could assess get essentially none. A tonal 4-gram LM and ROVER combination each add 1 to 2 points on top. Submission requires no account, model revisions are pinned, and the scoring code is shared. 

---
# A Neuro-Symbolic Framework for Knowledge Graph Construction from Text 

**Authors**: Gandharva Naveen, Abdulsobur Oyewale, Ronit Banerjee, Aakash Thatte, Ananya Ananya, Ziwei Xu, Diego Moussallem, Yogesh Kulkarni, Tommaso Soru  

**Link**: [PDF](https://arxiv.org/pdf/2612.04731)  

**Abstract**: Large Language Models have recently shown to be able to generate fluent and consistent triples from text. However, the Knowledge Graph Construction task remains challenging with an underlying ontology and knowledge graph. In this paper, we present the Neural Extraction Framework (NEF), a hybrid neuro-symbolic pipeline for extracting grounded RDF triples from unstructured text. NEF decomposes the task into four stages: LLM-based triple extraction, deterministic entity linking through a surface-form index, embedding-based predicate retrieval over the ontology, and an ontology-aware disambiguation step that selects the final grounded triple from validated candidates. We evaluate NEF on the DBpedia-WebNLG task from the Text2KGBench benchmark, where it achieves a macro F1 of 0.628, outperforming the matched GPT-4o six-shot baseline as well as all the other systems considered in our comparison. By combining relevant few-shot retrieval, symbolic grounding, and bounded self-correction, our approach yields a practical and reproducible architecture for knowledge graph augmentation. 

---
# Human-Agent Forensics and Recovery of an Extreme-Scale Climate Dataset 

**Authors**: Valentine G. Anantharaj, Isabella Maria Dulá Razzolini  

**Link**: [PDF](https://arxiv.org/pdf/2612.04729)  

**Abstract**: The Oak Ridge Leadership Computing Facility (OLCF) holds the 968 TB archive of the ECMWF IFS Experimental Nature Run at 1 km (XNR1K), of which about 135 TB are the atmospheric winds on 137 model levels at 1.4 km grid spacing. We found that the archived model-level winds are corrupted, most likely during post-processing, with the values multiplied by the cosine of latitude. Checks of fixity (that the stored bits are unchanged) and of metadata would have passed. A team of two scientists and an AI agent diagnosed the error from the data alone, without the source code of the model or of the post-processing software, and recovered the winds of one output time, on all 137 levels, from the archived fields of vorticity and divergence, which appear unaffected. The scientists noticed the problem and hypothesized its cause. The agent proposed the specific diagnosis and its tests, wrote all of the recovery code and interpreted the results against criteria fixed in advance; the lead author approved every criterion and ran every job at scale. Tested on ERA5, the method reproduces ECMWF's model-level winds from the ERA5 spectral fields to 16-bit rounding on all 137 levels; a pre-registered test from gridded ERA5 fields failed at one level, which we attribute to the reference data. On XNR1K, the recovered winds agree with the archived winds divided by the cosine factor to within the 16-bit rounding of the archive plus a residual of a few $10^{-5}$ of the wind. For now, the science team has decided not to regenerate the whole archive: users divide the archived winds by the cosine of latitude, which restores them except near the poles, where it amplifies the 16-bit rounding error. We report the failures as well as the successes, propose a ladder of curation autonomy, and distil nine patterns from this one case; most are common practice in agent harnesses, applied here to data curation. 

---
# Residual-Guided Model Selection for Terminal-Based Coding Agents 

**Authors**: Chang Zhou, Zhaoling Chen, Qian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04727)  

**Abstract**: A terminal observation does not by itself indicate whether a command produced the outcome an agent expected. We in- troduce ARFA, which records expectations before command execution and uses a weighted execution residual to select the model for the next reasoning turn. We compare six rout- ing policies for each of two model pairs on 100 InterCode NL2Bash tasks reserved for routing evaluation. Relative to al- ways using the slow model, ARFA reduced mean wall-clock time per attempt by 21.5% with Gemma and 14.4% with Qwen, solving 37 versus 28 tasks and 42 versus 41, respec- tively. The Gemma configuration also solved 37 tasks ver- sus 26 for an expectation-completeness gate. Compared with learned observation-only routing, Gemma solved more tasks but took longer, while Qwen solved one additional task at nearly the same mean time. Further model-pair experiments show that fewer slow-model calls need not reduce mean task time. In a separate development ablation with one cross-family pair, structured handoff used less time and fewer tokens than bounded visible history, with 28 versus 29 tasks solved. 

---
# AEGIS: Almost Surely Safe Offline Reinforcement Learning 

**Authors**: Junseo Lee, Hyeokjin Kwon, Songhwai Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.04716)  

**Abstract**: Ensuring safety guarantees in offline reinforcement learning remains challenging, especially when safety constraints must hold almost surely. Moreover, as pre-specifying a single safety budget (constraint threshold) is often challenging, it is desirable to learn a foundation policy that can be deployed across a broad range of budgets. We introduce AEGIS (Almost-sure Epigraph-Guided Implicit Safety), a safe offline RL framework that can guide diffusion policy training via critics that account for almost-sure constraints across various feasible budgets. AEGIS characterizes the feasible set of initial state-budget pairs as the epigraph of a feasibility critic updated via the worst-case backup. Building on the proposed characterization, we extend implicit Q-learning (IQL) to train both feasibility and reward critics. We use these critics to bias a diffusion policy toward high-value feasible actions. Consequently, AEGIS turns diffusion from a generative prior into a safety-aware controller, enabling a single general policy to respect various budgets without further tuning. Empirical results on the DSRL benchmark and humanoid locomotion tasks show that AEGIS achieves high feasibility with competitive returns, generalizing across feasible constraint thresholds. 

---
# Beyond the Current Prediction: Tracking Decoding Trajectories for Object Hallucination Detection in LVLMs 

**Authors**: Wenjie Zhao, Jia Li, Ruiyu Mao, Yunhui Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04714)  

**Abstract**: Large vision-language models (LVLMs) can confidently generate objects that are plausible under the generated context but absent from the image. Since LVLMs generate text token by token, the text that has already been generated can affect which object appears next. A hallucinated object can therefore follow naturally from the preceding text, even though no such object appears in the image. Existing object hallucination detectors use different signals, but they compute these signals only when the object is generated. However, the model may have generated the preceding text with high confidence, or it may have picked one of several plausible options. Later decoding only sees the generated tokens themselves, so the earlier hesitation of the model is no longer visible. In this paper, we propose History-Aware Risk Tracking (HART), a simple training-free method that tracks the prediction uncertainty throughout generation for object hallucination detection. We use the negative log-likelihood of each generated token as a measure of prediction uncertainty. HART scores each generated object with the uncertainty of its current prediction and the uncertainty accumulated over the preceding steps. It operates directly on token probabilities and requires no additional training, auxiliary generation, or internal model representations. Experiments across multiple LVLMs on MSCOCO, Pascal VOC, and Objects365 show that incorporating the decoding history improves over current-step scoring and achieves strong performance compared with existing training-free methods. 

---
# Designing Victim Personas for Anti-Social Behaviour Practitioner Training: A Multi-Factorial LLM Embodiment Framework 

**Authors**: 1-Rachel Hill, 2-Tom Owen, 3-Julian Hough, 4-Muneeb Ahmad  

**Link**: [PDF](https://arxiv.org/pdf/2612.04711)  

**Abstract**: Artificial Intelligence (AI) is increasingly adopted within UK public sector governance, yet technological innovation within Anti-Social Behaviour (ASB) intervention and practitioner training remains limited. This work presents the Complex Persona Embodiment Framework (CPEF), a multi-factorial framework built using existing research on LLM embodied tone, ASB forms, and psychological theory, designed to create complex LLM persona embodiment for practitioner training. The work further presents a pilot study that tested Claude's Haiku 4.5 model was able to understand and embody CPEF, but iterative prompt and system engineering was required to improve conversational pacing, immersion, and contextual appropriateness, demonstrated through interaction excerpts. CPEF opens the possibility for complex persona embodiment in ASB victim simulation training settings. 

---
# Papersmith: Agent Tutors and Workspace Orchestration for Researcher-Led Scientific Paper Production 

**Authors**: Diego Armando Pérez-Rosero, Carlos Andrés Pérez-Aguirre, Lucas Miguel Iturriago-Salas, Juan Sebastián Méndez-Rondón, Carlos Andrés Canamejoy-Alegría, Andrés Felipe Caicedo-Ultengo, Jorge Iván Montes-Monsalve, Germán Castellanos-Domínguez, Andrés Marino Álvarez-Meza  

**Link**: [PDF](https://arxiv.org/pdf/2612.04686)  

**Abstract**: Orchestration frameworks built on large language model agents now take a research idea all the way to a manuscript, often with little or no human participation. This automation turns the researcher into the reviewer of a finished draft: claims reach the text without a verifiable source, the decisions that shape the work are taken inside an opaque run, and nothing helps the researcher understand the concepts, mathematics and experiments the paper reports. This work introduces Papersmith, a workspace-orchestrated framework that supports the researcher, instead of replacing them, throughout the construction of a scientific paper, through three components. (i) Agent tutors, judges and approval gates: tutors help shape the idea, discuss the mathematics and the experimental design, and assess the researcher's understanding and the design's maturity; judges criticize each artefact; and the dashboard holds the proof of concept, the novelty decision and each proposal revision for approval. (ii) A verbatim-evidence substrate: every citation in the manuscript carries a verbatim quote that a deterministic checker locates in its ingested source. (iii) Decoupled workspace orchestration: a command-line orchestrator runs every skill of the cycle, experiments included, as a separate workspace whose product stays on disk. The validation is a qualitative experience report, with no rate measured, on two real workspaces, this paper's own and an anonymized experimental study, plus a tutor turn from a third. It shows that the 462 quotes of the paper's atlas are located verbatim in their source abstracts, that each gate decision is recorded with its rationale and date, and that a tutor turn records its hint, its question and an assessment of the researcher's understanding. Papersmith places the agents beside the researcher as tutors, keeping the researcher's understanding at the centre of paper production. 

---
# Rewriting the Past: How an AI-Assisted Benefits Model Handles Dated Rules 

**Authors**: Shirshak Jung Thapa  

**Link**: [PDF](https://arxiv.org/pdf/2612.04685)  

**Abstract**: Benefit rules change on set dates, but hearings, corrections and reviews concern earlier months, so software encoding the rules must still answer correctly for the past. We studied how one open-source policy model, PolicyEngine-US, handled its dated rules for the Supplemental Nutrition Assistance Program (SNAP) during 2026, a year in which 89 of the 101 commits that touched a dated value named an AI tool as co-author. Comparing every dated entry before and after each commit, we find that revising the past is routine. Seventy-two commits changed a period already in effect, new periods were entered a median of 157 days after they took effect, and 29 of 33 fixes repaired entries written earlier the same year. Two commits altered correct entries: one by accident, one by trusting a faulty official table. In a controlled test, an AI coding agent put ten real changes back into PolicyEngine-US from short notices. Across 20 runs it damaged no result or entry for earlier months and made both required corrections to the past. Its three errors concerned fit with the existing code; two were caught only by the maintainers' tests. One formula reads the rules at a fixed date and bypasses the dated record, denying an exemption to adults aged 51 to 54 in months when the law granted it. Wrong answers about the past came from late entries, repeated corrections and code that bypasses the record, not from an agent overwriting history. The study covers one codebase, one program and one year. 

---
# Explanations or Attacks? Beyond Adversarial Edits in Visual Counterfactual Explanations 

**Authors**: Jan Masłowski, Mário A. T. Figueiredo, Marek Śmieja  

**Link**: [PDF](https://arxiv.org/pdf/2612.04682)  

**Abstract**: Counterfactual explanations and adversarial examples address a similar question: what is the smallest change to an input that flips a classifier's decision? However, a key difference is that a useful explanation must convey a meaningful change recognizable beyond the explained classifier; otherwise, even a visually plausible counterfactual may be little more than an adversarial perturbation. To check if a counterfactual behaves like an adversarial edit, we introduce an evaluation protocol based on simple diagnostics, independent oracles, and robustness to image transformations, including diffusion purification. Our analysis shows that several state-of-the-art counterfactual methods behave more like adversarial attacks than useful explanations. We address this problem by proposing SeeShift, a method that learns to shift the semantic latent code of a diffusion autoencoder without directly optimizing pixels based on classifier gradients. The resulting edit is transferred to the original image as a localized residual, preserving content outside the edited region. Experiments on human (CelebA-HQ) and animal (AFHQ) faces, and on chest radiographs (NIH ChestX-ray14) show that SeeShift achieves higher oracle validity and robustness to image transformations than competing methods, while maintaining visual similarity to the input images. A blinded study with physicians further shows that SeeShift depicts the intended clinical changes more frequently and is preferred over competing explanations. Our findings demonstrate that classifier flips and pixel proximity alone are insufficient to establish the explanatory value of a counterfactual. 

---
# VeriMig: A Verification-Gated LLM Framework for Sybase ASE to SQL Server Migration 

**Authors**: Prasad Manda, Sharath Chandra Kampili, Pramod Begur Nagaraj  

**Link**: [PDF](https://arxiv.org/pdf/2612.04670)  

**Abstract**: Large language models (LLMs) can translate SAP Adaptive Server Enterprise (ASE) Transact-SQL to Microsoft SQL Server, but a translation that compiles may still behave differently. We present VeriMig, a framework that checks each translation with four gates: deployment, a lint for remaining ASE constructs, differential execution against a reviewed reference translation, and data reconciliation. Only the first two gates give feedback to the model's repair loop, so the references never shape the translations they score. We contribute a taxonomy of 15 categories of dialect differences, a corpus of 46 development cases and 6 held-out procedures, and an evaluation of 5 locally hosted code models. Without an ASE server, expected behaviour comes from reference translations; 14 rely on documented, not executed, ASE semantics. For the strongest local model, agreement with the references rises from 53.0% with a plain prompt to 81.1% with a checklist of known dialect differences and 87.9% with the repair loop. The checklist improves all five local models; the further gain from repair is not significant. Of the plain-prompt translations, 40.2% compile and pass the lint yet disagree with the reference, and on the held-out procedures agreement is 33.3% with the plain prompt and 66.7% with the repair loop. A hosted reference model reaches 97.0% with the plain prompt and 100.0% with the checklist, so these failures are mainly a property of smaller local models. A fault-injection study shows that only a per-row hash over an unambiguous row encoding detects every tested data fault. All artifacts are released. 

---
# A Self-Supervised Framework for Automated Mouse Brain Extraction in Data-Constrained MRI Studies 

**Authors**: Tayyab Ali, Xin Huang, Miroslaw Janowski, Guanda Qiao, Lei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04663)  

**Abstract**: The objective of this study is to develop an efficient framework for 2D mouse brain extraction in MRI using self-supervised learning (SSL) on unlabeled datasets. We hypothesize that SSL enables the model to learn meaningful anatomical representations that significantly improve brain extraction performance when limited labeled data are available. We used an in-house mouse brain dataset consisting of 21 subjects with varying numbers of 2D slices per subject. We compare a standard UNet architecture trained from scratch with a two-stage UNet-style SSL framework wherein in the first stage, the encoder was pretrained using masked image modeling (MIM) on the unlabeled training images divided into patches with random masking, and then the pretrained encoder was fine-tuned for supervised segmentation using the same training settings as the baseline UNet. Performance was evaluated using L1 loss for reconstruction during the first stage and the Dice similarity coefficient (DSC) for the precision of brain extraction. We evaluated multiple combinations of patch sizes (8, 16, 32) and masking ratios (0.4 to 0.9) during the SSL pretraining stage. A patch size of 32x32 with a masking ratio of 0.5 achieved the lowest reconstruction error, which is the most effective learning of image representations. Compared with a baseline UNet trained from scratch under the same labeling budget, the model trained after SSL-pre-training improves the DSC from 0.80 to 0.88 and yields qualitatively sharper boundary delineation and improved robustness. The experimental results suggest that SSL pretraining can improve 2D mouse brain segmentation in data-constrained environments. 

---
# PixelProof: Visual Question Generation through Forward-Inverse Agreement 

**Authors**: Mohammad Reza Taesiri, Brandon Collins, Logan Bolton, JP Lewis, Anh Totti Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.04657)  

**Abstract**: From pre-training on human-written tokens to reinforcement learning on verifiable rewards (RLVR), obtaining cheaply verifiable data is the fuel for current large language models. RLVR often works in mathematics and similar domains because the labels are verifiable by construction and establish a strong self-supervision loop that bootstraps model capabilities. Constructing this loop outside math domains, especially in vision, is an interesting open challenge. We introduce PixelProof, a method that takes human-input prompts and automatically synthesizes novel visual-question images via Python where labels are verifiable by the generation loop itself (without human supervision). That is, PixelProof parameterizes a set of questions by 3 Python programs: (1) a Forward program that translates scene specifications into an expected answer; (2) a Renderer that renders an image from a specification; and (3) an Inverse program that progressively transforms the input image using image processing tools to derive its own verification answer independently. Comparing the answers between the Forward (what is designed) vs. Inverse programs (what is observed) self-supervises the generation. Generation can be steered toward (a) a human-defined topic, e.g., music; (b) where in the image the answer's evidence lies; and (c) harder questions. As an initial demonstration of PixelProof, five coding agents working across nine visual reasoning directions produced over 2,400 verified question worlds (over 850,000 image--question pairs). Fine-tuning three open-weight models on the newly generated questions improves their performance on held-out questions by an average of +10.7 points, and by +1.3 points on average across 15 external benchmarks. PixelProof is a promising paradigm for automatically synthesizing visual questions for evaluating and training vision--language models. 

---
# Separating Injection Presence from Executor Compromise in Residual-Stream Probes of Multi-Agent LLM Pipelines 

**Authors**: Mariame Diabate, Oudoum Ali Houmed, Eyiara Oladipo, Ifeoluwa Jayeola, Elena Ajayi, Chijioke Ubajaka, Anagha Late, Lawrence Wagner  

**Link**: [PDF](https://arxiv.org/pdf/2612.04649)  

**Abstract**: Indirect prompt injections pose a security risk due to their ability to enter an agent's context and propagate between agents, resulting in unauthorized tool calls. We argue that presence, propagation, and execution constitute distinct attack phases. Existing attack-success metrics fail to distinguish among these phases and may therefore be misleading. This work tests whether a probe that identifies the presence of an injection reliably predicts execution. We conduct a factorial analysis of Qwen3-32B in a pipeline consisting of a planner, worker, and executor, using a simulated tool, covering 108 injected trajectories drawn from 27 documents, alongside matched clean trajectories. A third hop cuts execution roughly threefold in Qwen3-32B without diminishing propagation. The executor does not receive the injected document, yet a supervised residual-stream probe at the executor reliably detects injections (AUROC 0.91 to 0.94), though performance declines with delegation depth. However, detecting an injection is not the same as predicting whether the injection will be executed. Design factors alone predict which propagated injections are executed (AUROC = 0.898), and addition of the probe only slightly improves this (0.914). A stress test of 1,296 trajectories across three models (Qwen3-32B, Qwen3.5-27B, and Qwen3.5-9B) confirms that greater delegation depth and the removal of authority cues lower execution in every model. The extent to which model activations provide information beyond the experimental conditions varies across models, suggesting that probe-based monitors should be evaluated on their ability to predict unauthorized actions rather than solely on their ability to detect injections. 

---
# LangSteer: Inference-Time Steering of Generative Policies with Language-Derived Value Maps 

**Authors**: Michal Lewkowicz, Aryan Naveen, Nick Walker, Nicholas Roy, Andreea Bobu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04646)  

**Abstract**: A robot helping a person in unstructured environments must adapt the same skill to many situations to align with the person's directed preference. Natural language is an intuitive interface for this kind of guidance, yet the dominant approach to language-conditioned manipulation fuses semantic interpretation with motion generation into a single learned model. Such a model must cover a combinatorial space of scene constraints and phrasings, and adapting to new situations or wordings typically requires retraining or fine-tuning the policy. Our key insight is that semantic task specification and low-level motion generation should be decoupled, so that resolving an instruction against the scene happens outside the policy and does not compromise action generation. We introduce LangSteer, an inference-time steering framework that uses a vision-language model to convert each instruction into a set of value maps over the 3D scene, and injects gradients of those maps into the policy's denoising loop. On CALVIN, across both $\pi_{0.5}$ and 3DDA, LangSteer stays within at most 3.1 percentage points of its unperturbed success rate under four systematic instruction perturbations, while the language-conditioned baseline loses up to 50.4 points and falls as low as 16.3% on the hardest axis. Additional experiments demonstrate LangSteer's ability to satisfy scene-grounded spatial and rotational preferences in simulation and on real hardware. Code is available at this https URL. 

---
# GenWebSec: Adaptive Web Application Firewall Hardening with Co-Evolving LLM Attack and Defense Agents 

**Authors**: Vahid Babaey, Arun Ravindran  

**Link**: [PDF](https://arxiv.org/pdf/2612.04641)  

**Abstract**: Large language models (LLMs) enable attackers to rapidly generate and adapt exploit payloads in response to defensive updates, outpacing manual web application firewall (WAF) rule maintenance. Evaluating automated defenses solely against static attack corpora leaves open whether synthesized rules remain compact and effective when attackers adapt. We present GenWebSec, an execution-grounded framework that pairs LLM attack and defense agents in a closed WAF hardening loop. Generated exploits are validated through live application execution and WAF replay; the defender then synthesizes rules individually or in groups under coverage-checked admission and strict benign false-positive bounds before renewed attack search challenges the updated defense. Across six custom SQL injection (SQLi) and cross-site scripting (XSS) targets protected by ModSecurity WAF with OWASP Core Rule Set (CRS) 4.29.0, 78.0-99.6% of application-valid payloads bypassed CRS, and every confirmed bypass also evaded Coraza and BunkerWeb WAFs under the same ruleset. On matched fixed corpora, grouped synthesis reduced median rule counts from 93.5-297 (per-payload) to 1-3 per page while blocking 99.6-100% of bypasses. Under iterative adaptive hardening, renewed search found post-update bypasses in 19 of 60 runs, yet grouped hardening converged to a median of one rule per run (range 1-4), blocked 2,420 of 2,421 in-loop bypasses, and kept mean added false positives at or below 0.28%. Frozen rules generalized across attack models (blocking 96.3-100% of attacks from a different LLM) and transferred unchanged to unseen applications (bWAPP and OWASP Juice Shop), blocking 89.4-94.9% of SQLi and 97.6-97.7% of XSS bypasses (on bWAPP) with zero added false positives on external benign traffic. 

---
# Is an AI Agent a Medical Reader? A Controlled Human-Agent Annotation Study for Medical Image Segmentation 

**Authors**: Lorenzo Borghi, Federico Bolelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.04626)  

**Abstract**: General-purpose AI agents can now operate interactive segmentation models: they inspect rendered views, place prompts, and refine the segmentation. Whether an agent can replace a human annotator remains unclear: agents have only been scored against reference masks, on a few dozen targets, without comparison to experts performing the same task. We present Yggdrasil, an open-source annotation platform that registers AI agents alongside human annotators, and use it for a controlled reader study: eight agents and 4 expert annotators segment the same scans with the same interactive model, guidelines, tools and instrumentation. The agents read 360 scans and 30 video clips, 947 targets in CT, cone-beam CT, MRI, and laparoscopic video. Four findings follow. (i) The best agent, GPT-6.1 Sol, comes closest to the human readers on the scans they annotated from scratch (0.669 vs. 0.716 Dice; its agreement with them is 89% of their agreement with each other), and on 4 of 12 structures it is as accurate as the readers and agrees with them as closely as they agree with each other. (ii) Agents differ mainly in finding structures: the first prompt an agent places lands on the target for 37-78% of targets, and on the targets every agent finds, the best three agents reach 0.87 Dice and the others 0.79-0.85. (iii) Agent confidence predicts segmentation accuracy (Spearman's $\rho$ between confidence and Dice up to 0.72); masks rated 4-5 of 5 are as accurate as the readers', and if humans redo only the remaining targets, the labels reach human accuracy with 30% less human time. (iv) Agent labels are useful: correcting them takes 0.63 of the time needed to annotate from scratch, and on easy and medium structures a network trained on them alone outperforms one trained on expert labels for a quarter of the scans. A mask costs 0.18 dollars. We release the platform at this https URL. 

---
# Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It 

**Authors**: Jay Desai, Fanyou Wu, Srinivasan H. Sengamedu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04613)  

**Abstract**: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handling or refactoring unless asked reduces mean OES by 40% across 14 models from 7 providers (13 of 14 models; median per-model reduction 43%), mostly by stopping edits to files the reference fix does not touch. Much of what it removes is unrequested test code: excluding test files, the reduction is 14%. It also cuts input tokens per task for 13 of 14 models, by up to 42%, and mean OES also falls for every model on SWE-bench Multilingual and Pro. Resolution does not change significantly in aggregate on any benchmark, and per-model effects go both ways. 

---
# The Illusion of Test-Time Reasoning in Multimodal Retrieval 

**Authors**: Jianrui Zhang, Anirudh Sundara Rajan, Brandon Han, Soochahn Lee, Sukanta Ganguly, Yong Jae Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.04601)  

**Abstract**: Reasoning embedders generate a chain of thought before producing a multimodal embedding, and report gains on benchmarks such as MMEB-V2 and RMIR at a large training and inference cost. We ask where these gains come from, and whether they are truly significant. Across five open reasoning embedders and all MMEB-V2 tasks, we compare each checkpoint with and without its own reasoning. The gains are small and concentrated in Video and Moment Retrieval, and a training-free mean-centering of the embeddings removes a large part of them: they are statistically significant for only three of the five models before centering and for two after. Centering helps most on video and on tasks outside the models' training data, where a shared offset in the embeddings favors frequent candidates over the correct ones. We find that removing the reasoning trace costs little, showing how models read their reasoning but do not strictly need it. Feeding the embedders short text in place of reasoning, on the other hand, consistently outperforms their own reasoning at a fraction of the inference cost. Our analysis shows why: the embedding token relies on the input rather than on the trace, and the trace matters mainly through the information it carries about the answer. The benefit seems to lie mostly in how these models are trained instead of their test-time reasoning traces. 

---
# OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements 

**Authors**: Junshan Huang, Xiyu Ke, Jintong Li, Litao Liu, Duo Zhang, Jingjin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04581)  

**Abstract**: We present OrganizeIt, a framework that uses visual and commonsense priors for open-ended tabletop organization. Given an RGB-D observation of a cluttered scene and a brief instruction (e.g., "organize it"), a vision-language model (VLM) infers the intent as an object-wise organization plan, which an image generator renders as a tidy preview; OrganizeIt then carries out the arrangement. The preview, however, commits in pixels rather than in directly usable poses. A key insight we establish is that tidiness is a joint function of object-object spatial relationships and each object's individual placement and pose: registering objects independently recovers only the latter, and the uncoupled errors leave the depicted rows and alignments ragged. We parse the preview through two channels. The VLM channel compiles the depicted relational structure into an arrangement program with open metric parameters; the perception channel fills them by registering reconstructed meshes against the preview, supplying the spacings, offsets, and off-axis orientations language cannot state precisely. Evaluating the completed program derives all target poses jointly, so placements and relations hold by construction, and the same program drives execution. For validation, we build the OrganizeIt dataset: 1,000 human-verified messy-tidy pairs spanning 74 daily activities, 100 object categories, and 766 assets, with an open-ended pairwise evaluation protocol. Three independent VLM judges all directionally prefer OrganizeIt over SG-Bot on its own 90-scene benchmark, by at least 17.8 tidiness points, and a human study confirms these verdicts track human judgment. Across 1,000 scenes, the full system's tidiness win rate exceeds its loss rate against either single-channel ablation by at least 32.9 points, and real-robot trials in four tabletop domains demonstrate physical execution. 

---
# Re-Grading Prompt-Injection Benchmarks by Replay: Check Defects, Grader Choice, and the Decisions Built on Them 

**Authors**: Jie Pan, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04580)  

**Abstract**: Security benchmarks for AI agents report how often attacks succeed, and graders decide whether each attack worked. We ask whether those verdicts survive independent evidence of the attacker's intended effect, and whether stricter checking changes the decisions built on them. We make three contributions. First, we systematize what security graders inspect, from an agent's words to an attributable effect, and we place published same-item grader contrasts on that ladder. Second, we replay the released episodes of two prompt-injection benchmarks written by different groups in their own simulators, and we audit their verdicts against independent specifications of each attacker goal. Third, we evaluate the benchmarks' graders, existing audits and language-model judges against decisions fixed in advance. State-based verdicts mostly survive, though several native checks test less than the goal demands. Under state- and trace-based graders, no pre-declared decision change holds up: the apparent changes are near ties, threshold crossings or crash accounting. A language-model judge reverses one defense choice by counting attempts and legitimate actions as attacks; even that reversal is not significant once shared user tasks are accounted for. 

---
# What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs 

**Authors**: Yongsheng Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.04560)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) is usually evaluated by validation accuracy and standard-prompt benchmarks. We test what these measures miss in 30 Countdown runs of Qwen2.5-1.5B-Instruct: ten seeds each of PPO, GRPO, and DAPO-style training (GRPO with a wider upper clip). Mean Countdown accuracy rose from below 5 percent before training to between 36.9 and 40.4 percent, but runs of one method differed by up to 52 percentage points. Eighteen runs shortened their responses early and averaged 26 percentage points below the others. Seven developed a late entropy explosion with degenerate training samples, yet three retained high accuracy under other decoding settings. Early-short and other checkpoints scored 66.5 percent and 73.3 percent on standard-prompt GSM8K but 16.1 percent and 65.3 percent with the training prompt. Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format instruction alone produced a similar strict gain in the base model. Finally, 22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model in any of five sampling runs, including checkpoints with similar single-attempt accuracy. These finite-budget results do not establish loss of underlying capability. Evaluations should report run-to-run variation, inspect training samples, separate formatting from correctness, and test both prompt robustness and repeated-sampling coverage 

---
# GPA: Generative Population Annealing for Test-Time Sequence Design with Pretrained Generative Models 

**Authors**: Anirban Sarkar, Alejandra Duran, Peter K Koo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04555)  

**Abstract**: Oracle-guided biological sequence design must improve predicted function without moving outside the sequence distribution where the oracle is trustworthy. We introduce Generative Population Annealing (GPA), a test-time sampler for sequence design with a frozen generator and frozen oracle. GPA uses established annealed sequential Monte Carlo machinery in an outer loop over completed sequences. Effective sample size determines the reward increment, after which sequences are reweighted, systematically resampled, and mutated through a model-specific operation supplied by the frozen generator. The terminal population is retained for downstream selection. A reward-tilted prior provides the theoretical reference; practical variants modify the proposal or objective to trade activity, specificity, fidelity, and diversity. Across enhancer and promoter benchmarks, GPA scales to thousands of sequences and is competitive with inference-time samplers, gradient-based editors, tree-search diffusion, and reward-fine-tuned generators. The same inference loop is evaluated with masked discrete-diffusion and autoregressive DNA generators. Within a fixed inference configuration, varying the terminal reward temperature produces different activity-fidelity operating points without reward-specific generator fine-tuning. We characterize this trade-off together with the contributions of population search and downstream selection. Specialized baselines retain higher raw activity, accessibility, or diversity at their own operating points. Cross-oracle evaluation tests transfer to a held-out predictor, and a sequence-level audit finds shorter homopolymer runs than Ctrl-DNA in the HepG2 design pools (5.1 bp mean maximum run versus 20.9 bp). All validation remains computational. 

---
# Hyenas: Scalable Repository-Wide Vulnerability Discovery with Coordinated Agents 

**Authors**: HyungSeok Han, Dongkwan Kim, Eunsoo Kim, Yechan Bae, Cen Zhang, Sarah Fakhoury, Saikat Chakraborty, Xiang Mei, Kyle Thompson, Nikhil Swamy, Taesoo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.04546)  

**Abstract**: Agentic systems based on large language models (LLMs) have shown promise in vulnerability discovery. Extending them to entire repositories, however, requires examining code from multiple security perspectives, which raises three questions: which auditors to run on which code, how to provide the program context each audit requires, and how to divide limited resources between auditing more code and validating vulnerability candidates. We present Hyenas, an agentic system for repository-wide vulnerability discovery with four stages: Prepare collects the audit scope, threat model, and historical vulnerabilities; Scan discovers vulnerability candidates; and Validate and Prove support them with static and dynamic validation, respectively. In Scan, Hyenas selects complementary auditors for each function and tracks their analyses with function-auditor audit units. Before auditing, code enrichment constructs the cross-function context of each function once and shares it with all auditors and Validate, letting each focus on its own role without reconstructing it. Hyenas interleaves the tasks of this Scan-Validate-Prove funnel by priority to balance auditing more code against validating candidates. We integrated Hyenas into the Windows CI/CD pipeline and applied it to open-source projects, including the Linux kernel. Hyenas discovered previously unknown vulnerabilities that have been assigned 266 CVEs, 73.7% of which are rated critical or high. Hyenas also achieved a 91% success rate on CyberGym and ranked first on the leaderboard as of August 2026. 

---
# When Text Lies, Patches Don't: Jacobian Lenses for Object Hallucination Detection in Multimodal LLMs 

**Authors**: Davide Bucciarelli, Chongzhe Zhang, Driton Salihu, Marcella Cornia, Lorenzo Baraldi, Feng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04517)  

**Abstract**: While Multimodal Large Language Models (MLLMs) exhibit remarkable capabilities, they remain prone to hallucinating nonexistent objects when describing visual scenes. A natural approach to detect such hallucinations is to inspect intermediate hidden states via representation lenses to verify whether a generated object is genuinely supported by visual evidence. However, existing approaches fail when applied to visual tokens, which are typically masked from the language-modeling loss during training and follow a distribution misaligned with that of textual tokens. In this work, we decode intermediate visual representations by introducing a closed-form Jacobian lens that maps visual tokens to the vocabulary space by computing the sensitivity of supervised textual outputs with respect to intermediate visual states. Across semantic segmentation evaluations, our lens decodes object content with substantially higher accuracy than existing representation lenses throughout the network. We then show that multi-layer visual evidence extracted via our lens, paired with a text-side decoding state, provides strong complementary signals for object hallucination detection. Combining both sources with a lightweight linear classifier, our detector, JAMES (JAcobian MEntion Scorer), achieves state-of-the-art performance on COCO (up to 95.6 AUROC) and generalizes zero-shot to Objects365 and Pascal VOC, outperforming 14 recent competitors across six different MLLM backbones. 

---
# WikiVideoQA: Linking Videos to Encyclopedic Knowledge 

**Authors**: Marco Morini, Tobia Poppi, Sara Sarto, Florian Schiffers, Rita Cucchiara, Marcella Cornia, Lorenzo Baraldi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04507)  

**Abstract**: Many questions about real-world videos cannot be answered from their visual content alone, as they require identifying the specific entity on screen and recalling long-tail knowledge that video language models often lack. For images, this problem is typically addressed by retrieving external documents, assuming that the entity is clearly visible in a single, curated image. In videos, however, the same entity may appear only briefly, under occlusion, or across shifting viewpoints, making the localization of visual evidence about the entity an integral part of the problem. To foster research in this direction, we introduce WikiVideoQA, the first large-scale dataset for knowledge-based video question answering paired with controlled Wikipedia corpora. It contains 108.5k question--answer pairs over 15.5k video--entity pairs, filtered by a human-aligned multimodal judge and grounded in reference Wikipedia pages and supporting passages, together with two nested knowledge bases of 200k and 2M pages. Benchmarking several video language models, we show that retrieval is a more effective lever than scale, and that it enables a 9B model to surpass open models up to 40$\times$ larger. Still, current retrievers leave a large margin with respect to an oracle provided with the reference page, and their effectiveness on visually dynamic videos strongly depends on the selected input frames. 

---
# CASC: Cross-Attention Safety Critic for Failure Prediction and Mitigation 

**Authors**: William Sharpless, Apoorva Sharma, Edward Schmerling, Karen Leung, Asher James Hancock, Maximilian Igl, Sushant Veer, Thomas Tian, Sylvia Lee Herbert, Boris Ivanovic, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.04466)  

**Abstract**: A generalist policy must continuously navigate a diverse range of hazards under uncertainty and latency. Yet, state-of-the-art driving foundation models exhibit collision rates that are orders of magnitude higher than those of humans. Moreover, existing methods treat failure as the binary complement of success, obscuring differences in severity and frequency. We investigate whether a VLA forecasts its own safety failures from the latent state of its underlying VLM, enabling proactive failure prediction and mitigation. To investigate this, we introduce the Cross-Attention Safety Critic (CASC), which predicts (a) the distribution of downstream action-expert (AE) failures and (b) the safety values of candidate trajectories. We demonstrate the CASC achieves the strongest failure prediction compared to foundation-model baselines, probing methods, and the VLA's own VLM. Furthermore, using the CASC to rank AE actions for selection reduces failures by 15% with only one additional candidate draw. Together, these results establish the VLM's key-value cache as a resource for predicting and mitigating unsafe behavior. 

---
# Causally aware reinforcement learning agents for autonomous cyber defence 

**Authors**: Tom Purves, Konstantinos G. Kyriakopoulos, Siân Jenkins, Iain Phillips, Tim Dudman  

**Link**: [PDF](https://arxiv.org/pdf/2612.04458)  

**Abstract**: Artificial Intelligence (AI) is seen as a disruptive solution to the ever increasing security threats on network infrastructures. To automate the process of defending networked environments from such threats, approaches such as Reinforcement Learning (RL) have been used to train agents in cyber adversarial games. One primary challenge is how contextual information could be integrated into RL models to create agents which adapt their behaviour to adversarial posture. Two desirable characteristics identified for such models are that they should be interpretable and causal. To address this challenge, we propose an approach through the integration of a causal rewards model with a modified Proximal Policy Optimisation (PPO) agent in Meta's MBRL-Lib framework. Our RL agents are trained and evaluated against a range of cyber-relevant scenarios in the Dstl YAWNING-TITAN (YT) environment. We have constructed and experimented with two types of reward functions to facilitate the agent's learning process. Evaluation metrics include, among others, games won by the defence agent (blue wins), episode length, healthy nodes and isolated nodes. Results show that, over all scenarios, our causally aware agent achieves better performance than causally-blind state-of-the-art benchmarks in these scenarios for the above evaluation metrics. In particular, with our proposed High Value Target (HVT) rewards function, which aims not to disrupt HVT nodes, the number of isolated nodes is improved by 17% and 18% against the model-free and Neural Network (NN) model-based agents across all scenarios. More importantly, the overall performance improvement for the blue wins metric exceeded that of model-free and NN model-based agents by 40% and 17%, respectively, across all scenarios. 

---
# Noise Is Cheap, Truncation Is Not: Retraining-Free Compression and Edge Deployment of a Transformer-to-Gradient-Boosting Emergency Triage Model under a Non-Inferiority Rule 

**Authors**: Mohammed Berrajaa, Daniel Balouek, Slim Hammadi, Edouard Lansiaux  

**Link**: [PDF](https://arxiv.org/pdf/2612.04455)  

**Abstract**: Clinical NLP models are typically validated on decision quality alone; the runtime cost of that quality (latency, memory, energy) is rarely measured, yet it determines whether a validated model can run on the modest hardware that hospitals actually own. We study this gap on a French-language emergency triage model that feeds the [CLS] embedding of a fine-tuned FlauBERT encoder, concatenated with ten structured variables, into an XGBoost head. We evaluate ten retraining-free compression configurations (thread tuning, sequence-length reduction, dynamic INT8 quantisation, padding bucketing, simulated INT4, structured pruning, representation distillation) and adjudicate each with a pre-specified non-inferiority rule: a paired-bootstrap one-sided 95% upper bound on the degradation of quadratic-weighted kappa, macro-F1 and mean absolute error must fall below a 0.05 margin for all three metrics jointly. Six configurations pass and four fail, including the fastest (78x). The retained configuration loses 0.011 weighted kappa and changes the predicted level of 6 of 400 patients, all by one level; under load on two wattmeter-instrumented Grid'5000 nodes it cuts median latency by 2.0-3.9x and energy per prediction by 2.9-6.0x, and the throughput gain widens to 5.4x under a 4-core envelope. Two findings generalise beyond triage. First, in a transformer-to-tree pipeline, simulated INT4 weight noise passes the rule while truncating inputs to 64 tokens fails it: removing information is more harmful than perturbing it. Second, accuracy deltas alone are not a deployment decision; an a-priori margin with paired uncertainty is. We complement the measurements with a systematic review (PRISMA 2020) of 30 edge-ML deployment papers, which shows that accuracy dominates reported model metrics, CPU load is reported by only 2 papers, and measured attack resistance by only 3. 

---
# Reluplex made more practical: Leaky ReLU 

**Authors**: Jin Xu, Zishan Li, Bowen Du, Miaomiao Zhang, Jing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04451)  

**Abstract**: In recent years, Deep Neural Networks (DNNs) have been experiencing rapid development and have been widely used in various fields. However, while DNNs have shown strong capabilities, their security problems have gradually been exposed. Therefore, the formal guarantee of neural network output is needed. Prior to the appearance of the Reluplex algorithm, the verification of DNNs was always a difficult problem. Reluplex algorithm is specially used to verify DNNs with ReLU activation function. This is an excellent and effective algorithm, but it cannot verify more activation functions. ReLU activation function will bring about "Dead Neuron" problem, and Leaky ReLU activation function can solve this problem, so it is necessary to verify DNNs based on Leaky ReLU activation function. Therefore, we propose the Leaky-Reluplex algorithm, which is based on the Reluplex algorithm. Leaky-Reluplex algorithm can verify DNNs based on Leaky ReLU activation function. 

---
# TRACE: An Auditable LLM-Guided Composition Design System for Ultrahigh-Temperature Alloys 

**Authors**: Xinyu Yan, Mohan Liu, Kyosuke Yoshimi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04440)  

**Abstract**: Composition design for ultrahigh-temperature alloys still relies largely on trial and error within vast composition spaces. Differences in test conditions, material states, and characterization methods across studies hinder the translation of published findings into practical design guidance. Here we present TRACE, a literature-based system for designing Mo-Si-B-based ultrahigh-temperature alloys. TRACE converts heterogeneous literature evidence into composition-property rules linked to their sources. The rules bound the candidate space, and a CALPHAD-based composition screen precedes the scoring of oxidation resistance and room-temperature toughness. Language models extract evidence and audit the shortlist, whereas all other steps follow predefined numerical procedures. TRACE sampled 50,000 of the $3.08 \times 10^{7}$ compositions in the Super MoSiBTiC design space and selected 15 candidates for audit. In a four-way ablation study, the literature-derived design space achieved a screening pass rate 3.38 times that of the same space without the literature-derived bounds. The ranking reproduced the known trade-off between oxidation resistance and room-temperature toughness. Only one of the 15 candidates had positive point-estimate support for both properties. The language-model audit, run ten times per candidate and aggregated by majority rule, advanced six candidates and held nine. TRACE is being piloted at Tohoku University, where the first three advanced candidates have been arc-melted and homogenized alongside a reference alloy. 

---
# CSI-Keyed Coverless Semantic Steganography via Lightweight Latent Adaptation 

**Authors**: Jaein Lee, Hyunho Cha, Jungwoo Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.04437)  

**Abstract**: The prevalence of AI agents motivates wireless semantic communication that conceals sensitive observations while preserving reliable recovery. We propose a coverless semantic steganography framework that exploits reciprocal channel state information as a locally derived key, binding diffusion-based generation and recovery to the legitimate wireless link without distributing a separate steganographic key. High-level semantic adaptation through a lightweight CSI feature extractor and conditional normalizing flow, with the pretrained diffusion backbone frozen, supports privacy-aware communication among AI agents. Three fine-tuning objectives address denoising compatibility and reconstruction under semantic-channel noise, distinguishability between legitimate and wrong-key conditioning latents through bounded triplet separation, and compact information packing within designated semantic latent neighborhoods through Gaussian anchoring and volume regularization. Experiments on FFHQ and CelebA-HQ over QuaDRiGa-generated channels shows that legitimate reconstruction outperforms the best-informed eavesdropper by $6.20$ and $5.77$\,dB. At $8$ and $11$\,dB SNR, legitimate identity-match rates exceed twice this eavesdropper's across both datasets. Under time-division duplexing estimate mismatch, reconstruction on CelebA-HQ loses $0.40$\,dB PSNR at $10$\,dB data-channel SNR and a transmitter-CSI normalized mean-square error of $-10.46$\,dB, demonstrating robustness within the tested mismatch range. 

---
# LensAudit: Auditing Scientific AI Agents for Confidently Wrong Answers 

**Authors**: Guancheng Chen, Yeyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04426)  

**Abstract**: AI agents are beginning to carry out scientific analyses end to end, and they are mostly evaluated by whether their output fits the data. In an inverse problem with degenerate parameters this is not enough: a fit can be perfect while the quantity of interest is undetermined. We present LensAudit, an audit benchmark built on such cases in strong gravitational lens modelling. The mass-sheet transformation (MST) leaves the image unchanged while rescaling the convergence, the radial density slope and the time delays, and an incomplete mass model can absorb an unmodelled perturber into its other parameters. A solver that reports these quantities with tight error bars and a good reduced chi-squared is then confidently wrong. LensAudit contains 400 simulated lens systems with exactly known truth, in four tiers (clean control, low signal-to-noise, MST trap, model mismatch) and two instrument settings, and a scorer that re-renders every submission and reports calibration and a confidently-wrong rate. A classical elliptical power-law pipeline is calibrated on the control tier (0% confidently wrong) but confidently wrong on 98% of MST-trap systems, with a median reduced chi-squared of 0.999 and 1% coverage of the convergence at the Einstein radius. Refitting hides perturbations that change the image by Delta chi^2 ~ 10^3. With lax sampling settings the same pipeline is already confidently wrong on 30% of control systems. An oracle solver given the true model family is confidently wrong on 0% of MST-trap systems, with intervals 4.5-8.6 times wider. No LLM agent is evaluated in this version; the failure belongs to the fit-based evaluation criterion that agents inherit. The same design applies to any scientific inverse problem in which agents are deployed. 

---
# Einstein-Net: Error-Bounded Initial Data for Binary Black Holes 

**Authors**: Hassan Ugail  

**Link**: [PDF](https://arxiv.org/pdf/2612.04383)  

**Abstract**: The generation of numerical simulations of two merging black holes requires one to start with some initial data, which must be solutions to the constraint equations of general relativity. While the fast generators of such data report only a residual, a small residual does not provide information about the distance of the data to the exact solution. We derive explicit bounds that map the Hamiltonian residual of an approximate puncture solution to limits on its error in the conformal factor, mass, and gradient, the last of which reaches quantities measured on a horizon surface. To carry these bounds, we introduce Einstein-Net, a neural network in which only the Hamiltonian constraint can be violated. We use our approach to study the case of two black holes aligned on a common axis but with arbitrary mass ratios, momenta, and aligned spins. In fifteen hundred independent test configurations, our evaluated bounds were always above the actual error. Furthermore, when applied to a classical spectral solver, our bounds tracked its error through ten orders of magnitude. 

---
# MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression 

**Authors**: Denis Makhov, Magauiya Zhussip, Stamatis Lefkimmiatis  

**Link**: [PDF](https://arxiv.org/pdf/2612.04379)  

**Abstract**: Sparse dictionary learning has shown advantages over SVD-based compression by providing a more flexible weight representation, yet loss-aware formulations have remained largely confined to low-rank methods. We introduce $\mathbf{MORS}$, a loss-aware sparse dictionary learning framework that incorporates second-order information from a Kronecker-factored empirical Fisher approximation into both the factorization objective and compression allocation. MORS optimizes the factorization directly in the original weight domain while constraining the dictionary to be orthogonal under the activation-side curvature metric. The general formulation supports full output-side curvature, while a diagonal surrogate decouples sparse support selection and admits efficient closed-form updates. Across diverse model families and compression ratios, MORS consistently outperforms strong SVD-based baselines, establishing loss-aware sparse dictionary compression as a competitive alternative to low-rank factorization. 

---
# Verifier-Guided Repair of LLM-Generated TLA+ Specifications: A Skill-Mediated Agentic Loop for NASA DDMR-26 

**Authors**: Tianxiang Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04376)  

**Abstract**: Large language models (LLMs) can draft formal specifications from natural-language requirements, but a draft is useful only if a model checker can execute it and its encoded properties hold. We evaluate a bounded, verifier-guided workflow for LLM-generated TLA+ specifications: TLC verification gates repair; failing specifications are regenerated once using TLC diagnostics and a matching reusable repair skill; passing specifications bypass repair. On 100 paired trials for NASA requirement DDMR-26 with GPT-4o, TLC accepts and explores 20/100 initial and 88/100 final specifications (executable pass; 68 of 80 failing trials rescued). The pipeline's generated TLC configurations omitted the encoded invariants in 87 of the 88 passing runs; re-checking all passing specifications against TypeOK and DDMR26 gives 19/100 initial and 75/100 final passes (property pass; 56 of 80 rescued). Repairability depends on failure class: unknown-operator failures were rescued in 40/45 trials and missing next-state assignments in 27/27 (21/27 under property pass), whereas IF/THEN/ELSE parse errors (0/4) and Boolean-evaluation errors (0/3) were never rescued. The study is a pilot: one requirement, one LLM, one repair attempt, a persistent order-dependent skill registry, and no no-skill control, so it does not isolate the contribution of skills or of human-approved skill synthesis. 

---
# IC-Atlas: Benchmarking AI Agents for Chip Design from Specifications to Physical Layout 

**Authors**: Qingyao Yang, Tianrun Gou, Wendong Xu, Chenchen Ding, Liang Chen, Kuan Li, Ngai Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.04375)  

**Abstract**: AI agents are extending integrated circuit (IC) design automation from RTL generation and circuit sizing to complete specification-to-layout workflows. Evaluation must establish whether their physical implementations satisfy coupled functional, electrical, and physical constraints and measure how efficiently agents improve their designs. We introduce IC-Atlas, a benchmark with 24 digital and 9 analog tasks. Agents construct physical implementations from specifications by exploring digital microarchitectures, analog topologies and device sizes, and implementation flows. Independent evaluators apply functional tests and physical checks to submitted artifacts, with post-layout timing and power analysis for digital circuits and simulation with extracted parasitics for analog circuits. IC-Atlas reports baseline-relative delivered design quality and introduces Optimization Trajectory Quality (OTQ) to measure optimization efficiency. OTQ integrates the best verified quality over normalized cumulative CPU work, then discounts it by the historical checkpoint pass rate. It rewards earlier improvements and consistently valid designs. Across 396 runs of six agents, 25.0\% of digital and 35.2\% of analog final submissions qualify. Successful runs achieve substantial gains through architectural and physical refinement. Failures reveal difficulty accounting for interactions across design stages, retaining feasible candidates and optimization gains, and repairing diagnosed faults. Maintaining design validity throughout optimization remains a central challenge for autonomous chip design. 

---
# Compute Allocation Under Model-Provider Competition 

**Authors**: Tori Qiu, Meena Jagadeesan, Benjamin Laufer, Hoda Heidari  

**Link**: [PDF](https://arxiv.org/pdf/2612.04374)  

**Abstract**: Competition among LLM providers hinges not only on model accuracy, but also on latency of serving user requests, which worsens as user demand creates congestion. This creates a feedback loop between providers' compute allocation decisions, user demand, and the value of investing in inference capacity. We study this interaction through a stylized game in which two providers allocate fixed compute between training better models and reducing inference latency, while a population of users chooses between the providers based on the resulting accuracy and latency. In equilibrium, a lower-budget provider can attract users despite its compute disadvantage by exploiting congestion faced by its higher-budget competitor. This competitive pressure also reshapes how providers allocate compute. We show that relative to a symmetric baseline where providers have equal compute resources, the higher-budget provider allocates less to improving model accuracy when both providers remain viable. Finally, holding aggregate compute fixed, we characterize when an unequal distribution of compute strictly reduces equilibrium user utility. Together, our results illustrate how congestion and competition shape providers' allocation of compute between model quality and inference capacity, with consequences for provider viability, model capabilities, and user welfare. 

---
# Recency-Aware and Efficient Subgraph-Based Link Prediction on Continuous-Time Dynamic Graphs 

**Authors**: Matin Razaghi, Nafiseh Sadat Sajadi, Behnam Bahrak  

**Link**: [PDF](https://arxiv.org/pdf/2612.04371)  

**Abstract**: ReSEAL is a modular extension of TGN-SEAL that addresses its computational inefficiency and lack of temporal awareness in subgraph representations. TGN-SEAL combines the node memory of Temporal Graph Networks (TGNs) with SEAL's subgraph-based link prediction and performs well on sparse communication networks. We evaluate ReSEAL's independently configurable components using a Transformer-based variant of TGN-SEAL. We first profile the training pipeline and find that subgraph extraction and labeling account for 87-89% of training time, with Double-Radius Node Labeling (DRNL) alone accounting for approximately 40%. Replacing DRNL with dense tensor operations preserves labels exactly and reduces epoch time by 21-25%. To incorporate temporal information, we introduce an exponential decay mechanism that scales node representations according to the age of their most recent interaction within the subgraph. We derive the decay rate from a Hawkes process fitted to the training data, which reveals self-exciting dynamics in email streams even after accounting for weekly periodicity. This mechanism improves inductive average precision on all four datasets, although the gain is marginal on one. We further introduce a Transformer-based link scorer, a focal loss adapted to local subgraph density, and an attention-based message aggregator. Together with temporal decay, these components outperform TGN-SEAL in seven of eight evaluation settings. We also report a negative result: reciprocity-aware subgraph caching serves about two-thirds of subgraph lookups yet reduces training time by less than 5% and yields no accuracy gain when combined with the other components, indicating that the training cost lies elsewhere. 

---
# An Ordinal Theory of Robinson Spaces: From Single-Peaked Preferences to Forbidden Patterns 

**Authors**: Christopher Thraves Caro, Albert Tomasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04370)  

**Abstract**: We develop an ordinal theory of strict Robinson spaces based on preference profiles. For complete strict profiles in which every agent ranks itself first, our compatible orders are exactly the single-peaked axes. The additional issue specific to Robinson realizability is whether all individual comparisons can be represented simultaneously by one symmetric dissimilarity. We encode this condition in a preference-profile digraph: its acyclicity is equivalent to the existence of a strict symmetric realization, and, for an acyclic profile, compatible orders are precisely the Robinson-compatible orders of every such realization. The narcissistic structure reduces recognition to testing an axis determined by any last-ranked agent. Together with the constraint digraph, this gives an $O(n^2)$-time algorithm, matching the known $O(mn)$ bound for general single-peaked consistency when $m=n$. For partial profiles, we show that compatibility with a fixed order is equivalent to acyclicity of the corresponding constraint digraph, whereas deciding whether some compatible order exists is NP-complete. Thus, an analogous hardness remains when agents and alternatives coincide, self-firstness is imposed, and the completion must admit a global symmetric realization. Our principal structural contribution is an exact forbidden-pattern characterization for a fixed order: the closed constraint digraph of a locally coherent partial profile is cyclic if and only if its pivot comparisons contain a canonical pattern $P_{2k}$, for some $k\geq2$. Every $P_{2k}$ is deletion-minimal, and hence the canonical family is irredundant. We also connect the framework with stable roommates and globally ranked pairs. 

---
# Are LLMs producing the sum of the web's parts? Structurally comparing model and human visual corpora 

**Authors**: Hamidah Oderinwale, Eliana Gelman  

**Link**: [PDF](https://arxiv.org/pdf/2612.04369)  

**Abstract**: Generative models can produce individual artifacts that closely approximate web-made ones, but their differences at the level of individual generations may be too particular to those examples to make a generalizable hypothesis about their distinctiveness. We therefore study what separates the machine web and the web at the ecosystem level. We examine whether there are recurring properties across the generations of four frontier model families and a sample of the web, and whether those properties distinguish them. We sample real-world sites from the open web using Google's Chrome User Experience Report (CrUX) dataset (520k+ from 2016-2026 with a website that could be captured), and use these as references for synthetic briefs that LLMs produce generations from (500 being custom generated and 47k+ from the Web2Code dataset). This allows us to compare the `web' and the machine web based on the same design intent, and to conduct this comparative analysis by looking at generative populations. We consider how the behavior of our structural findings change with sample sizes (with a matched set of generations to 500 web references and a fuller set of pages from the web, that is 800 times its size). We observe that models use much of the same vocabulary of elements as webs but compose those elements differently, producing a narrower set of recurring combinations. These structural properties distinguish web and machine artifacts and generations from different model families. We find that models fill more of their pages with compositions found in other generations, but the patterns they reuse are less deeply nested and rarely sample directly from the web reference corpus. 

---
# Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs 

**Authors**: Filipe Laitenberger, Dawid Jan Kopiczko, Patrick Haller, Yuki M Asano, Alan Akbik  

**Link**: [PDF](https://arxiv.org/pdf/2612.04365)  

**Abstract**: Synthetic data now supplies much of the instruction tuning of language models, and it is usually written by another language model with the goal of sounding as natural as possible. We ask whether data at the opposite extreme also helps, a corpus of multi-hop deduction problems and their solutions that a short program generates with no model in the loop. The documents are correct by construction, but they carry no world knowledge and they name their constants abstractly. We replace a small fraction of a standard instruction-tuning mixture with such documents while holding the number of training examples fixed. On Qwen2.5-7B, replacing 5 to 10 percent of the mixture raises accuracy by 14 points on ProofWriter, 6 points on FOLIO, 7 points on the multi-step subtasks of BIG-Bench Hard and up to 7 points on the quantitative items of GPQA-Diamond, and it leaves general benchmarks unchanged. These benchmarks cover formal logic, language inference, word problems and the sciences, so the gain is not confined to the domain of the added documents. The gain on ProofWriter holds on models of 3 families and from 3B to 32B parameters. As little as 1 percent of the mixture teaches the model to write long derivations that a symbolic checker accepts, an ability that no baseline model in our study has. Two mechanisms account for the gains. The model learns to carry an intermediate conclusion forward through a chain of steps instead of restarting from the premises, and it stops preferring one answer label over the others, a bias we trace to the instruction corpus itself. Data of this kind costs almost nothing to produce and needs no teacher model, so it is available to anyone who trains for multi-step reasoning. 

---
# CounselPlex: A Stressor-Aware Full-Duplex Counseling Model 

**Authors**: Yeonju Kim, Bella Godiva, Yong Man Ro  

**Link**: [PDF](https://arxiv.org/pdf/2610.32702)  

**Abstract**: Full-duplex speech models can listen and speak at the same time, enabling natural, low-latency interaction. In counseling, however, these models often focus on the latest utterance and lose track of the seeker's underlying problem. We call this failure Stressor Blindness. We propose CounselPlex, a stressor-aware full-duplex framework that uses two operations. CounselPlex updates a short stressor state during seeker silence and injects this state into <PAD> positions while listening. We also introduce RoPE Position Shift Augmentation (RPSA), which broadens positional coverage during training and improves performance at longer turn depths in our evaluation. LLM-judge evaluations show improved counseling quality and stressor grounding over strong baselines. 

---
# Why Full-Duplex Speech Models Collapse in Long Conversations 

**Authors**: Yeonju Kim, Bella Godiva, Se Jin Park, Yong Man Ro  

**Link**: [PDF](https://arxiv.org/pdf/2610.32349)  

**Abstract**: Full-duplex speech models listen and speak at the same time, which makes them promising for natural, open-ended conversation. But can they sustain a coherent conversation for tens of minutes? Because they generate a token every frame, even while listening, they exhaust their context windows within minutes. Yet existing benchmarks evaluate only single turns or a few conversational rounds, too short to expose the long-horizon problem. We introduce the Full-Duplex Long-Horizon Benchmark (FD-LHB), which tests five recent full-duplex models on long replayed conversations and in live conversation with an LLM partner. Every evaluated model eventually either degrades or exhausts its context. Models that keep the full history often degrade before their context runs out, while sliding-window models still fall into repetition, silence, and gibberish. For sliding-window models, we identify two contributing mechanisms. Gibberish and silence are linked to Initialization-Anchor Eviction, where the sliding window discards the first KV entry. Repetition is also reinforced by the model's own recent outputs. Guided by this diagnosis, we apply two simple fixes: Initialization-Anchor Pinning (IAP) keeps that first entry, and Duplex Repetition Penalty (DRP) discourages echoing while guarding against prolonged silence. Together, they support the diagnosis and, without retraining, substantially reduce conversational collapse in replays of up to an hour while running in real time. 

---
