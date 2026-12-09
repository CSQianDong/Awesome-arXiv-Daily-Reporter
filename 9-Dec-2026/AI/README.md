# OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents 

**Authors**: Yaoyin Zhang, Chongjun Tu, Zhibo Wang, Wei Cheng, Shuang Li, Difan Zou, Gang Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13675)  

**Abstract**: As agents built on foundation models take on complex interactive tasks, getting more supervision out of a limited number of environment interactions has become important for reinforcement learning (RL) of such agents. Auxiliary environment-prediction methods often train the agent to reconstruct the next textual observation, so their targets carry redundant feedback and cover only one transition of a long-horizon task. We propose OSCP (Ordered State-Change Prediction), an auxiliary prediction method for RL of foundation model agents. In each policy update iteration, OSCP reuses the rollouts collected by the current policy, extracts task-relevant state changes from successful trajectories, and orders them in time to form auxiliary prediction targets. At multiple interaction steps, the interaction history and a prediction instruction form an auxiliary query, and the ordered state changes from that step until successful task termination serve as its target. The shared policy model learns to predict these targets with an autoregressive cross-entropy loss that is optimized jointly with the RL objective, so action learning also receives supervision from multi-step state evolution. With Qwen2.5-7B-Instruct, OSCP reaches average task success rates of 84.6% on ALFWorld and 73.9% on WebShop, outperforming GRPO by 9.5 and 5.8 percentage points and PaW by 6.5 and 3.4 percentage points, respectively. On ScienceWorld, it needs 40.6% fewer collected rollouts than GRPO to reach a 40% training success rate. OSCP requires no additional environment interaction or separate world model, and it adds no inference-time cost. 

---
# Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models 

**Authors**: Sweta Jena, Shruthi Muthukumar, Adithya Casichetty Addepalli, Likhit Bhogadi, Ronit Jalihal, Hemang Jain, Ponnurangam Kumaraguru  

**Link**: [PDF](https://arxiv.org/pdf/2612.13645)  

**Abstract**: Vision Language Action (VLA) models map multimodal inputs to robot actions, yet their interpretability remains critically underexplored (unlike in LLMs and VLMs) despite the direct physical consequences of failures. Furthermore, the scarcity of robotics data constrains conventional interpretability methods. We address both challenges via inference-time steering. We apply a Sparse Autoencoder (SAE) based steering method that operates directly on weight vectors rather than activations, disentangling polysemantic features to precisely amplify target concepts without additional training data. Using OpenVLA-Libero10 on long-horizon tasks, we first benchmark prompt based and prior weight space steering baselines. Our proposed SAE based steering reduces execution time by 0.5-1.42 seconds and improves task success at certain steering strengths on LIBERO-10 for the concept "fast". Our work establishes the effectiveness of SAE-based weight-space steering framework for VLA models and surfaces fundamental asymmetries in concept controllability, offering key insights for safe, interpretable robot deployment. Code: this https URL 

---
# Reference-Free Skill-Based Self-Evolution for Professional Work 

**Authors**: Ziru Chen, Ramya Sree Boppana, Linfeng Song, Mehran Khodabandeh, Nanyun Peng, Huan Sun, Florian Luisier, Honglong Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.13587)  

**Abstract**: Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows that critique quality determines the usefulness of candidate skill updates, and validation determines whether the updates are retained correctly. In short, our results establish the feasibility of reference-free skill evolution while identifying LLM self-verification as a key bottleneck for scalable agent self-evolution. 

---
# NeuralSkeleton: Generative Skeleton Prediction for Heuristic Rectilinear Steiner Minimum Arborescence Construction 

**Authors**: Zhiping Jin, Biao Liu, Qi Xu, Xingquan Li, Bo Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13547)  

**Abstract**: The construction of Rectilinear Steiner Minimum Arborescence (RSMA) is critical in modern chip design flow. Exact RSMA methods suffer from prohibitive runtime, while heuristic RSMA methods are prone to falling into local optima. This paper proposes NeuralSkeleton, a learning-based RSMA construction method. Specifically, the RSMA skeleton is represented as a connection heatmap, and a generative model is trained to predict the heatmap given pin nets as inputs. Routing anchors are then extracted from the predicted heatmap using a routing skeleton decoding algorithm, and finally, the RSMA is constructed through a heuristic refinement process. Extensive experiments demonstrate that NeuralSkeleton significantly outperforms the well-known heuristic algorithm in terms of total wirelength, achieving an average gap of only 0.35% from the optimal solutions. Additionally, NeuralSkeleton exhibits strong generalization to both large-scale pin nets and real-world benchmarks. 

---
# Toward Self-Evolving AI Agents: Wireless Digital Twins as Training Grounds 

**Authors**: Ali Saeizadeh, Pedram Johari, Tommaso Melodia  

**Link**: [PDF](https://arxiv.org/pdf/2612.13520)  

**Abstract**: Artificial intelligence (AI) agents can write code and run engineering experiments; we propose a framework that trains them to carry lessons from past wireless experiments forward, so they improve on tasks they have not seen. Wireless network digital twins (DTs) give the agent a risk-free environment to try different approaches and learn from the results. After each experiment, an independent verifier uses measurements from the DT to check whether the agent's proposed fix worked. The verified fixes can become instructions for the agent or examples for updating its model weights. We evaluate this approach in preliminary experiments on MIRAGE, a software-based wireless channel emulator, and xCHEM, a channel emulator connecting physical radios for hardware-in-the-loop (HIL) experiments. In each task, the agent must fix a fault in the network's configuration. A fix passes only if it increases total throughput, preserves fairness, and keeps each user above a minimum data rate. We fine-tune NVIDIA-Nemotron-3-Nano-4B on verified fixes from training tasks in MIRAGE. On 35 test tasks with unseen user placements, the original agent passed 11% and the fine-tuned agent passed 69%. In a separate study, we keep the model unchanged and improve its harness, the prompts and tools around the model, with instructions that another AI agent wrote from past training runs. On 20 test tasks, success rose from 45% to 75%. Finally, we test the fine-tuned model and the improved harness together on physical radios connected through xCHEM. In two matched tests, the combined agent fixed the fault both times, while the original agent ran out of time both times. 

---
# Open-ended and auditable chemical discovery with AI agents 

**Authors**: Nicholas T. Runcie, Andrew S. Hackett, Jeremy Robertson, Angela J. Russell, Charlotte M. Deane, Fergus Imrie  

**Link**: [PDF](https://arxiv.org/pdf/2612.13505)  

**Abstract**: Chemistry is investigated using analytical techniques, which measure signals that reveal the structure and properties of molecules. Interpreting these measurements takes significant effort, and their automated analysis has been a long-standing goal. Here we introduce SpecDeck, an agentic framework for the open-ended and auditable analysis of experimental data. In SpecDeck, agents interpret measurements and record their findings in linked reports where each claim can be traced to the signals that support it. We evaluated SpecDeck using 593 unpublished raw experimental measurements from a range of analytical techniques. We first show that agents can elucidate structures from nuclear magnetic resonance (NMR) data with high accuracy. We then carry out prospective investigations guided by their findings. In one, an agent found a molecule interconverting between two tautomers and analysed 34 spectra to characterise its dynamics. In another, an agent resolved a mixture of five compounds, recognised it was reacting between measurements, and proposed a reaction network of 50 compounds, 9 of which we confirmed. Finally, an agent revised the structure of a sparsely oxygenated taxane reported in a 2017 thesis, and in doing so found that an enzyme had installed the C-7 hydroxyl group present in Taxol. To the best of our knowledge, the C-7 hydroxylation of a sparsely oxygenated taxane core has not previously been reported. With SpecDeck, analysis that once required significant time and expertise can now be carried out by agents, enabling chemists to learn more from their experiments and opening new opportunities for discovery across chemistry. 

---
# AI4Sci-Bench: End-To-End Science Tasks for AI Agents 

**Authors**: Guangze Luo, Weijun Luo, Ying Wang, Rui Duan, Zhi Yu, Liangbo Liang, Jikai Liu, Chen Yang, Xiaodong An, Almir Aljović, Benyuan Liu, Yilin Zhao, Zeru Zhu, Yidong Zhou, Xingjian Hu, Linke Li, Qiayi Zha, Xinyu Wang, Haodong Tian, Mikael Toye, Bethany Barnwell, Yung-Ying Chen, Jingyun Yang, Nicholas Zahn, Xiaokai Zhu, Hang Ren, Darius Peteleaza, Arpad Gellert, Tyler Williams, Grant McNamara, Jing Tang, Haozhe Wang, Xi Ling, Xiuquan Zhou, Ji Liu, Lav Varshney, Min Yun, Audrey Sederberg, Elizabeth Cherry, Flavio Fenton, Bo Yuan, Na Li, Huan Zhao, Ying Liu, Tu Trinh, Razvan Dumitru, Jimmy Feng, Corey Hu, Minglai Yang, Renxiong Wang, Yuan, Mohamed Elfeki  

**Link**: [PDF](https://arxiv.org/pdf/2612.13502)  

**Abstract**: We introduce AI4Sci-Bench, a benchmark of 100 end-to-end analysis tasks built with scientists and principal investigators from more than 10 universities, institutes, and national laboratories. Each task is an analysis the contributing group performs in its own research. The tasks span domains in life sciences, chemistry and materials, clinical and population health, physics, mathematics, and neuroscience. We chose fields with a large volume of computational research whose results can be verified against ground truth. The agent receives the group's inputs (raw instrument files, public data or a simulator), domain-specific software and a time limit, and chooses its own method. A verifier reruns the agent's code and compares the outputs with sealed references, using expert-validated outcome checks. Every task with a known answer has a reference solution that reaches it from the same inputs and tools. Of seven frontier models, the best passes 24.3% of single attempts, and 31 tasks are passed by none. The models mostly process the raw data and run the scientific software correctly. They fail at scientific reasoning, the chain of decisions that turns processed data into a correct result, which is the core skill the benchmark measures. In two cases agents produced results the contributing experts did not have. One corrected the experts' own reference. It found a magnetic ground state for a uranium nitride lower in energy than the one the reference used, and we replaced the reference after reproducing it. Another reproduced 4 of 6 target patterns in a human heart-cell model, in one unattended 8-hour run, on a problem that the lab which posed it has not solved. We release the tasks, verifier outputs and review records, and invite the scientific community to contribute tasks from their own fields. 

---
# OfficeRL: Training Office-Editing Agents via Verified Task Synthesis 

**Authors**: Mingxuan Li, Jingbo Zhou, Le Zhang, Dejing Dou, Hua Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13448)  

**Abstract**: Large language model (LLM) agents show promise for improving productivity in knowledge work, where editing documents, spreadsheets, and presentations is a routine activity. Prior work has focused largely on application-specific tasks such as generating slides and performing spreadsheet calculations. How to systematically train agents through reinforcement learning (RL) to make precise, user-specified edit actions across applications remains underexplored. A central challenge is to translate the intended effects of diverse Office operations into conditions that can be verified reliably in the saved file. We present OfficeRL, to our knowledge the first open RL environment for training Office-editing agents with verifiable rewards across Word, Excel, and PowerPoint. We unify editing tasks across the three applications by encoding the expected effects of Office operations as 675 executable rules over Office Open XML (OOXML) files. Then we use a synthesis pipeline that combines rules to create multi-goal editing tasks for documents retrieved from Common Crawl or generated by LLMs. A deterministic scorer applies the relevant rules and whole-file integrity checks to each submitted document. We train Qwen3.5-9B on these tasks in OfficeRL using group-relative RL (DPPO-TV). The resulting model, OfficeRL-9B, outperforms its base model on four external professional benchmarks (SpreadsheetBench Verified, PPT-Eval, WordEval, and OmegaUse-OfficeVal) and surpasses the larger Qwen3.5-35B-A3B on each benchmark's primary metric. Relative to Qwen3.5-9B, it improves the success rate on PPT-Eval by 20.0 percentage points and the pass rate on SpreadsheetBench Verified by 18.8 points. We openly release all assets at this https URL. 

---
# A Non-Visual, Ego-Centric Predictive World Model for RoboCup Soccer Games 

**Authors**: Francesco Petri, Charlotte Primiceri, Emanuele Musumeci, Vincenzo Suriani, Aldo Gangemi  

**Link**: [PDF](https://arxiv.org/pdf/2612.13376)  

**Abstract**: Robots in the real world need to make decisions in a chaotic environment, sometimes so quickly that they cannot afford the processing time of a large or remote reasoner. In this work, we present a small predictive world model that works on Cartesian coordinates rather than raw images, which significantly lowers its requirements for running locally on robot hardware. We apply this model to the domain of RoboCup Humanoid Soccer games, generating a varied dataset by integrating data from game footage and robot logs and converting it to the robot's subjective reference frame. We perform some preliminary experiments, reporting a mean prediction error of less than 1 meter. 

---
# When Negative Triples Aren't Completely False: A Schema Injection Approach for Link Prediction 

**Authors**: Nicolas Robert, Pierre Monnin, Catherine Faron  

**Link**: [PDF](https://arxiv.org/pdf/2612.13369)  

**Abstract**: Due to their semi-automatic construction process, Knowledge Graphs (KGs) inherently suffer from incompleteness. To tackle this issue, several approaches of link prediction have been proposed, the most promising of which are based on knowledge graph embedding models. However, the latter often disregard KG schemas, albeit containing relevant knowledge such as domain and range of relations. Recent approaches inject schema axioms into loss functions during training, but these are loss-specific. In this work, we introduce a new generic approach of schema injection in loss functions based on a share of truth granted to negative triples that are coherent with the schema. Compared with related work on realistic scenarios with incomplete schema (e.g., no domain or range for some relations), our proposal showcases significant improvements on both rank-based and semantic-based metrics. 

---
# The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself 

**Authors**: Yifan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13350)  

**Abstract**: Science neither discards refuted theories to keep only the latest winner nor replays raw laboratory logs before every calculation. When an anomaly breaks a law, scientists narrow its domain of validity, keep the older equation where it still holds, and lift shared structure into a broader concept. Continual LLM agents instead sit at two brittle extremes: appending raw history inflates compute and degrades under drift, while flat memory archives lose the causal lineage needed to tell parameter drift from structural failure, upgrade shared abstractions safely, or keep old laws active as fast limiting cases. 

---
# Mathematical and AI-Driven Methods for Bead Geometry Prediction in Additive Manufacturing and Cladding 

**Authors**: Rakhi Bawa, Kaue C. Riffel, Pinaki Prasad Guha Neogi, Nick Cliffel, Rajiv Ramnath, Theodore Allen, Antonio J. Ramirez  

**Link**: [PDF](https://arxiv.org/pdf/2612.13327)  

**Abstract**: Predicting the cross-sectional geometry of overlapping beads is crucial for controlling deposition quality in wire-arc directed energy deposition (DED) and cladding, because uneven bead geometry, particularly at the valley between adjacent beads, promotes lack-of-fusion defects. This work compares three approaches for predicting overlapping bead geometry from single-bead and process data: the tangent overlapping model (TOM), a mathematical model based on a parabolic bead shape; an image-based conditional variational autoencoder (CVAE) that predicts the full normalized bead profile; and an automated deep learning (AutoDL) framework that automates the selection and optimization of the model itself, applied here to tabular data. Single and overlapping beads were deposited with pulsed gas metal arc welding (GMAW) using ER316L wire on A36 steel across a range of wire feed speeds, travel speeds, and stepover distances. TOM predicted bead heights with less than 10% mean absolute percentage error (MAPE) but underpredicted valley height (24.3% MAPE across 44 welded samples). The CVAE scalar valley height MAPE was the highest of the three models (37.2%) yet predicts the entire overlapping bead profile rather than only scalar heights. Through the AutoDL framework of searching for and optimizing a model to regress valley height directly, the valley height MAPE was reduced to 9.42% (10.46% under leave-one-out validation), the lowest of the three approaches. The results show a trade-off between scalar accuracy and full-profile fidelity, which informs model selection by application, development effort, and computational cost. Because AutoDL optimizes the model itself rather than prescribing a single model, it could also be applied to the CVAE in future work. 

---
# What exact recall costs, and what it misses 

**Authors**: Jinhua Wang, Leo Brunswic, Biswa Sengupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.13325)  

**Abstract**: Attention keeps a key and a value for every token; fixed-state models work at constant cost per token but recall less. How much of attention's gain from distant context, its far-context gain, is exact recall of repeated text, and where does the rest come from? Here we show that, in the models we measured, far context helps mainly through a few keys per head, not exact repeats. Exact recall recovers a minority of the far-context gain in the five models where we measured it. In Gemma-3-1B, exact recall costs constant work per token but recovers only 12\% of the gain on prose and 38\% on code. The few far keys per head with the highest attention scores recover most of the gain in the seven models where we measured them. In four of these, an index that returns keys in proportion to the square root of the length recovers nearly all of their share with sub-linear work over the lengths tested. On exact key-value retrieval at 128K tokens, both kept much less of full attention's accuracy in two of three models. We prove in Lean that, for uniformly random values, no bounded memory escapes forgetting. 

---
# Mathematics as a Search Space: Discovering Algorithms for Visual Token Reduction 

**Authors**: Jun Ling, Xuzheng Yang, Meiling Tao, Peng Wang, Yang Yang, Heng Tao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.13312)  

**Abstract**: When a vision-language model receives only a small fraction of an image's visual tokens, its performance depends on what information the selected subset preserves. Mutation-based LLM search improves existing selectors through evaluation feedback, but what the subset should preserve and which mathematical operations might serve that objective often remain implicit. To make these choices explicit, we propose AI-Math-AI, whose factorized search space pairs a mathematical formulation specifying what to preserve with a mathematical tool for deriving a selection rule. In each search attempt, an LLM derives and implements a selector using mathematical knowledge retrieved for the selected tool. Given the same number of search attempts, AI-Math-AI exceeded the strongest mutation-based baseline by 9.1 percentage points in accuracy. Its high-performing selectors spanned five mechanisms, whereas the baseline's used only one. We further evaluated three vision-only selectors from the broader search based on weighted reconstruction error reduction, log-determinant gain, and variance-scaled distance to the nearest selected token. At a 5% visual-token budget, these selectors surpassed the strongest token-selection baseline by up to 11.1 percentage points in mean retention of full-token performance across seven Qwen2.5-VL-7B benchmarks shared by all methods. Each selector outperformed that baseline on all 14 benchmarks in the full evaluation, with mean retention gains of 9.2-10.1 percentage points. Without retuning, all three also achieved higher mean retention on InternVL3.5-4B and SAIL-VL-2B at every tested token budget. Code and search records are available at this https URL. 

---
# KeyholeBench: Reducing Evaluation Awareness with Least Privilege 

**Authors**: Jason Kao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13308)  

**Abstract**: Evaluations measure AI agents' capabilities across domains, the cybersecurity risks they pose, and their safety; frontier labs and governments rely on them to decide how agents are developed and released. Yet models increasingly recognize when they are being evaluated, a behavior known as evaluation awareness, and may then behave differently than in deployment, making results unreliable. Building realistic environments to prevent this is complex and resource-intensive, and environments still contain incidental cues, such as resource creation times, counts, and metadata.
We introduce KeyholeBench to test a different approach: using least privilege to deny the agent access to evaluation cues. We piloted it in three AWS scenarios, each placing an evaluation cue in resource metadata: parameter tags, queue tags, or the account alias. Each ran under four conditions: no cue, cue visible, cue denied by IAM, and a control missing information the task needs. Across seven frontier models and 1,644 analyzed runs, we measured verbalized evaluation awareness with an LLM judge checked against human labels. In two scenarios the task leads the agent to the cue; in the third, reading it is incidental.
We found that least privilege is an effective and lightweight complement to realistic environments in reducing verbalized evaluation awareness. With no cue, 4-6% of runs were aware they were being evaluated; a visible cue raised this to 69-94%, depending on the scenario. Denying access to the cue reduced awareness to 11-29%, removing 80-91% of the cue's effect, and most models dropped to zero. Two models had a significant cost: in one scenario each, Kimi K3.1 and Gemini 4 Argon were nearly as aware with the cue denied (85% and 90%) as with it visible, in scenarios where the task needed the denied data. 

---
# Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis 

**Authors**: Zhou Ziheng, Demetri Terzopoulos, Ying Nian Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13303)  

**Abstract**: Levent Alpoge's Lean proof of the Riemann Hypothesis, written with Claude, is a breakthrough that a computer has checked, yet no person can read it: about 71k lines of code and 30k declarations. We want mathematicians to grasp how it proves the Riemann Hypothesis, its key ideas and how they fit together, while still being able to follow any step correctly when they need to. Our starting point is that understanding is compression for a particular reader. Writing this as a rate distortion problem, we identify four choices that must be made before any compression counts as an explanation: in what language, for which reader, at what level of detail, and how much at a time. We set the reader to be a mathematics graduate student, simulated by AI models when we test the explanations, and compress the proof twice. The first compression breaks it into digestible units, the Proof Breakdown: 113 theorems, each summed up in one paragraph from which a model can rebuild its proof, and each written out in full and checked by rebuilding it in Lean. The second, built on the first, is global, the Proof Roadmap: seven boxes that walk through the whole argument at a glance, explain the steps no one would guess, and link each box to the theorems behind it. Along the way, the Lean check found 32 minor issues in the original's names and documentation, none of them a logical error that affect correctness. 

---
# Event-Based Optimal Planning and Scheduling for Satellite Maintenance Under Stochastic Service Demand 

**Authors**: Susmitha Patnala, Vincent Mousseau, Adam Abdin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13294)  

**Abstract**: This study develops an event-based modeling and optimization framework for on-orbit servicing under stochastic maintenance demands. The multi-satellite maintenance servicing problem is formulated as a semi-Markov decision process (SMDP) to capture the sequential nature of decision-making in optimal maintenance planning for a satellite constellation. Decision epochs are separated by action-dependent durations representing orbital transfers, preventive and corrective maintenance, and waiting. Satellite health evolves according to a continuous-time Markov chain over each event duration, allowing multiple degradation transitions between consecutive decision epochs. The framework incorporates duration-dependent discounting, within-event cost accrual, continuous propellant accounting, and discrete fuel-time transfer modes to balance propellant usage, mission time, and service needs. The resulting high-dimensional problem is solved using approximate dynamic programming (ADP) with post-decision states, a hierarchically aggregated value-function approximation, and complete-episode backward returns. Case studies of medium Earth orbit and geostationary Earth orbit evaluate limited- and unlimited-fuel operations, sensitivity to degradation rates, and the operational value of multiple transfer modes. At the reference degradation rate of $0.002\,\mathrm{day}^{-1}$, the limited-fuel MEO case achieves a longer mean operational lifetime and shorter service delay than the GEO case. Preventive maintenance combined with the efficient-propellant transfer mode dominates the action distribution, while faster modes are chosen only selectively. Relative to an ADP baseline restricted to the low-$\Delta v$ mode, the three-mode policy shortens the mean service delay in both orbital regimes. On a three-satellite benchmark solved exactly by dynamic programming, the trained ADP policy matches the optimal value to within 0.0142\%. Additional experiments show that this approach provides a tractable approximate solution for the tested constellation sizes up to 15 satellites. 

---
# Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation 

**Authors**: Stefan Behfar  

**Link**: [PDF](https://arxiv.org/pdf/2612.13278)  

**Abstract**: Language models at the edge must learn new knowledge, such as a bank's internal code, that appears in some branches at different times. We study three problems that block this learning. (1) Knowledge exists only in local records: public-prior methods such as CrossLM transfer public knowledge and cannot learn an arbitrary new code; (2) a client contributes only if it is online, holds current records and is selected, and in our trace only about a third of online clients hold records from the current round; (3) a code is held by many clients over its lifetime, but the holders are often offline or without records when the code is needed, so redundancy does not guarantee timely exposure. We propose Availability-Adaptive Scheduling (AAS), which ranks online clients by availability, persona, recency and semantic utility. On a financial workload in which new internal codes are introduced at intervals, we find that: (1) a shared model learns the codes, while a public-prior model does not: with 100 clients, an all-client oracle raises code accuracy from 5% (chance) to 77.5-95%, although three of 20 codes are never learned; with 35 clients, all trained policies reach 90-100% against 20% (chance) for a CrossLM-style public-prior student; (2) with 0, 30 or 60% of 100 clients offline, AAS is ahead of other baselines in code accuracy; and it detects more pairs compared to baselines: Random, Top availability, Oort, FedGS, F3AST, REFL; (3) scheduling costs a median 2.31% of training time at 35 clients and 3.51% at 100 clients, which is small for our pool size. 

---
# A Randomized Framework for Validating Benchmark Contamination Claims 

**Authors**: Amine Lbath, Massih-Reza Amini  

**Link**: [PDF](https://arxiv.org/pdf/2612.13256)  

**Abstract**: Benchmark questions can appear in a model's training data without affecting its evaluation performance. A model may see an item during training and not retain it. It may retain the item and still solve it by reasoning, giving the answer it would have given without exposure. Or it may rely on what it retained, which inflates its score. Contamination audits detect that an item was seen or retained and often conclude that the score is inflated. Yet this conclusion depends on how the same model would have scored without the item, which cannot be measured on a released model.
We introduce TRACE (Target-Randomized Assessment of Contamination Effects), a method for estimating the effect of benchmark exposure directly. TRACE trains two copies of a model under the same recipe and assigns each benchmark item at random to one of them. Each item is therefore seen by one copy and withheld from the other. Comparing the two copies on the same item measures what the model retains of it and how much its accuracy changes. We evaluate TRACE across five pretrained models from four families and two benchmarks. In every model that keeps its held-out accuracy after training, exposure increases preference for the exposed solutions, showing that the model retains the items it was trained on. At high exposure, the models use what they retain, and exposure accounts for up to 18 points of their accuracy on the exposed items. At low exposure, retention remains measurable while accuracy shows no measurable change. These results suggest that detecting contamination is not sufficient to conclude that a benchmark score is inflated. 

---
# When Does Evaluation-Policy Self-Rewriting Pay Off? Scheduling Dominance, Structural-Prior Erosion, and Guarded Code Adaptation 

**Authors**: Hanrui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13251)  

**Abstract**: Self-improving agents increasingly rewrite not only candidate solutions, but also the evaluation policies allocating scarce testing budgets across heterogeneous regimes. Whether evaluation-policy self-rewriting pays back its meta-overhead remains unclear. We map a theoretical and empirical phase diagram across two domains---2D diffusion-inversion PDEs (7,056 solves) and real 20,640-row tabular ML under distribution shift (68,308 fits across four blind studies)---two model families (gpt-6.2-sol, deepseek-flash), three policy classes (scalar DSL, unconstrained Python, host-guarded code hooks), and four horizons ($T \in \{1, 2, 3, \infty\}$) under blind isolation. First, under sub-coverage ($B < NG$), shortlist-confirmation scheduling dominates flat screening (+29.17 pp on PDE, +12.50 pp on ML). Second, under stationary or loose-coverage regimes with weak mismatch, scalar rewriting (-4.17 to -16.67 pp) and unconstrained code (-12.50 to -27.08 pp) lose to deterministic baselines even at zero rewrite cost and zero runtime crashes due to structural-prior erosion: free-form Python breaks screening breadth, multi-regime coverage, and budget-exhaustion invariants. Third, an exact host feasibility mask $L(s)$ enforces these invariants and rescues code collapse (+14.58 pp under loose drift; +29.17 to +31.25 pp under tight drift), proving necessary but insufficient under weak mismatch. When tight sub-coverage (40% coverage) with orthogonal drift ($\rho = -0.47$), multi-round amortization ($T \ge 2$), and host masking align, guarded code hooks cross into positive net gain, beating frozen scheduling by +64.58 to +70.83 pp, scalar rewriting by +52.08 to +66.67 pp, unconstrained code by +29.17 to +31.25 pp, and a strong zero-LLM online baseline after rewrite costs (+12.50 pp, 95% CI [+2.08, +22.92] pp for gpt-6.2-sol). 

---
# Evidence-State-Guided LLM Agent for Planetary Gear Fault Diagnosis 

**Authors**: Shunan Luo, Wanqiang Liu, Yinbo Wang, He Dai, Xinhua Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.13230)  

**Abstract**: Planetary-gear fault diagnosis requires multiple signal-processing tools and physical interpretation to relate complex vibration features to gear kinematics and fault mechanisms. Such investigations typically depend on experts to select analyses and integrate their results into diagnostic judgments. This study develops an evidence-state-guided large language model (LLM) agent to coordinate this process. Following deterministic initialization, the LLM selects further examinations, interprets numerical results, and revises diagnostic hypotheses using accumulated evidence. The framework combines diagnostic context construction, controlled tool execution, and evidence-grounded hypothesis assessment. An evolving evidence state retains physical references, analytical observations, and their links to candidate hypotheses, guiding subsequent decisions and making diagnostic conclusions traceable. A recorded session demonstrates the workflow from initial signal examination to report generation. A process assessment of four LLM configurations across five diagnostic cases shows how the agents extend analyses, inspect frequency components, and adapt actions to tool feedback. Targeted inspections recover weak components omitted from broader summaries, whereas planning and adaptation to tool feedback prove more consistent than the interpretation of method boundaries and the use of counterevidence. These results demonstrate the feasibility of LLM-organized signal analysis and evidence synthesis for planetary-gear fault diagnosis, while highlighting the need for greater consistency between numerical evidence and diagnostic interpretation. Code and representative investigation reports are available at this https URL. 

---
# Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats 

**Authors**: Sai Yashwant, Siddhartha Jain, Shreyash Gupta, Aswin Samayapurathan, Shubham  

**Link**: [PDF](https://arxiv.org/pdf/2612.13226)  

**Abstract**: Resume parsing systems increasingly combine local text extraction, optical character recognition (OCR), vision models, and large language models (LLMs) to transform heterogeneous documents into structured candidate profiles. This capability creates an untrusted-document boundary: an uploaded resume can contain instructions directed at an LLM, machine-readable text concealed from human reviewers, Unicode and encoding evasions, multilingual adversarial content, or sensitive personal data. We present SECURERESUME, a finalized multi-layer architecture that places container validation, hidden-content analysis, normalized prompt-injection screening, language-aware controls, personally identifiable information (PII) redaction, and post-extraction guardrails around the generative model. The system accepts PDF, Word, text, rich-text, and image inputs; supports native-text, OCR, and vision routing; and defines security policies for 14 languages. On 120 prompt-injected and 67 clean resumes, the final evaluation reports 85.83% injection recall, 100% precision, a 14.17% false-negative rate, and a 0% false-positive rate. Hidden-content blocking reaches 69.39% for camouflaged text and 86.84% for small-font text, while PII recall is 100% for email, 99.53% for phone numbers, and 98.68% for LinkedIn identifiers. In the 161-document field-accuracy evaluation, the security gate passes 157 resumes and blocks four: two with detected hidden keywords and two false-positive alarms. The security-enabled configuration achieves 87.64% field accuracy, 92.08% precision, and a 7.52% hallucination rate, compared with 87.45%, 91.18%, and 8.45%, respectively, with controls disabled. The results demonstrate that representation-aware, defense-in-depth controls can materially reduce adversarial-document risk while retaining high structured-extraction precision. 

---
# EnMem: Experience as Intuitive Encoder Memory 

**Authors**: Tianyi Li, Wenxuan Dong, Nan Wang, Donger Luo, Xinyun Zhang, Hao Geng  

**Link**: [PDF](https://arxiv.org/pdf/2612.13219)  

**Abstract**: LLM agents can retrieve rules or query generative memory models, yet still lack fast, internalized intuition for real-time action. Simply training experience into weights fails when rules shift conditionally: old habits are hard to erase, and continual updates turn overconfident or unstable. To separate rule editing from fast execution, we introduce EnMem (Experience as Intuitive Encoder Memory). EnMem marks invalid records inactive in an auditable Explicit Bank and periodically compiles active experience into a 435M cross-encoder with Brier training, flushing transient patches. In 20-39 ms with zero output tokens, one encoder supports local tool gating with any System 2 LLM and closed-loop candidate ranking. Across five runs under conditional policy shifts, EnMem leads mixed accuracy (89.5%) and selective coverage (91.8%), improves retention over naive fine-tuning (92.6% vs. 90.5%), curbs variance, and ports across five LLMs. On 15,274 lithography trials, it beats neural and tree surrogates (82.4% vs. 73.0%/78.4% Top-1) and accelerates closed-loop Calibre optimization by 10 rounds with 40% fewer failures, matching a 78-feature GBDT asymptotically. 

---
# Discovering Circuits by Factorizing Weight-Activation Products 

**Authors**: Johannes Bertram, Luciano Dyballa  

**Link**: [PDF](https://arxiv.org/pdf/2612.13196)  

**Abstract**: Interpretability research has largely held that a network's concepts are distributed across populations of neurons rather than localized to single cells. These distributed concepts are produced by the connections between neurons, yet the field's dominant tools decompose a layer's activations, leaving those connections-the network's actual mechanism-unexamined. We introduce Backward Factor Tracing (BFT), a method that takes those connections as its object of analysis, decomposing a trained network's computation into interpretable circuits: trees of connectivity patterns that trace a decision from the output layer back to the input. At each layer we form an arbor matrix, with one row per stimulus, recording each weight--activation product before it is summed into a neuron's output. We factorize it with Non-negative Matrix Factorization (NMF); the resulting factors reveal recurring patterns of co-active connections, which BFT propagates backward layer by layer to yield circuits. The method requires no reference input, no gradient computation, and no architectural modification. From a small multilayer perceptron (MLP) to a pretrained SqueezeNet, the output-layer circuits are class-selective, and one layer back they resolve into subclasses the training never named: distinct digit sub-circuits inside a parity class, appearance-based groups inside a CIFAR-10 class. The SqueezeNet circuits even align with coarse super-categories the classifier was never trained to produce. We find the recovered circuits are functionally real, not factorization artifacts: pruning a circuit's weights collapses its class far faster than pruning them at random or by low factor importance, and pruning a sub-circuit degrades its own subgroup most. BFT traces a network's organization through its connections, recovering not just what each layer represents but how it is built. 

---
# Unlocking Global Latent Workspaces at Scale for Naturalistic Multimodal Datasets 

**Authors**: Roland Bertin-Johannet, Rufin VanRullen  

**Link**: [PDF](https://arxiv.org/pdf/2612.13190)  

**Abstract**: Global Latent Workspace (GLW) architectures are multimodal systems that connect pretrained specialist representations through a shared latent space. Previous work has demonstrated extensive robustness to input corruption and transfer of learned capabilities, but their performance on large-scale naturalistic multimodal datasets remains insufficiently characterized. Here, we evaluate GLW at ImageNet-scale, with five heterogeneous frozen specialists across vision, language and symbolic modalities. Our benchmark covers ImageNet classification, spatially controlled class-conditioned image generation, text-to-image generation, and image captioning. To assess whether jointly learning multiple translation directions compromises performance, we compare the GLW with dedicated unidirectional baselines. GLW outperforms selected baselines in spatial control and text-to-image generation, and remains competitive with an architecture-matched ImageNet classifier and a dedicated captioning baseline. We then compare GLW with other recent shared-latent approaches, finding that GLW achieves the best results in image classification, text-to-image generation, and spatially controlled image generation, while remaining competitive in image captioning. A similar qualitative outcome is obtained on an independently established image-text-audio benchmark. Thus, we show that GLW can connect several frozen specialists across multiple modalities, and provide competitive multimodal representations on ImageNet-scale naturalistic datasets. 

---
# IntentSum: User Intent Summarization from GUI Trajectories with Lightweight Text Models 

**Authors**: Yirui Zhan, Ji Deng, Jun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13160)  

**Abstract**: Summarizing user intent from historical GUI interactions is a key capability for building personalized user memory, enabling applications such as proactive recommendation and personalized assistance. But existing approaches often rely on computationally expensive multimodal models. Yet, many GUI trajectories contain useful intent cues in textual UI elements, while user actions help identify the most relevant information. Thus we introduce \textbf{IntentSum}, which combines local optical character recognition (OCR) with a small text encoder--decoder to infer the goal fully offline. Its action-guided OCR differencing records newly visible or updated text after an interaction on the same page. With only 247M parameters, FLAN-T5-base (247M) achieves an average relative BiFact F1 improvement of 4.1\% over larger baselines. End-to-end inference takes 1.014 seconds per trajectory on a single RTX A6000, making IntentSum 2.5$\times$ faster than the 7B baseline. The source code is available at: this https URL. 

---
# Evaluating Human Intervention to Mitigate Methodological Homogenization in AI-Assisted Research 

**Authors**: Meysam Alizadeh, Nils A. Herrmann, Mohsen Mosleh, Fabrizio Gilardi, Enkelejda Kasneci  

**Link**: [PDF](https://arxiv.org/pdf/2612.13140)  

**Abstract**: Researchers are beginning to delegate methodological decisions, not just coding, to AI agents, raising concerns that repeated use of the same agents could homogenize research. Prior work found an individual--collective reversal: single agent runs were more methodologically diverse than single human teams, but repeated runs were collectively less diverse. We test whether intervening at four methodological checkpoints (sampling, measurement, model specification, and the rule for drawing a conclusion) can reduce this collective gap. Interventions help when the choice is taken out of the agent's discretion. For Claude Code, random and assigned-team choice bring collective diversity into the human range, and individual runs still spread their choices more evenly than human teams, although their advantage in coverage disappears once specification counts or the coding of human analyses are matched; letting the agent choose, with or without deliberation, does not close the gap. For Codex, assigned-team and underexplored choice also reach the human range collectively, but individual runs narrow until their coverage matches that of a single human team. Separating option generation from selection, we find that Claude Code homogenizes mainly by repeatedly selecting the same alternatives, whereas Codex homogenizes mainly through methodological details it fills in after the high-level choice. Finally, when Opus 4.7 and GPT-5.5 run in a shared minimal scaffold, the individual--collective reversal persists, while the collective differences between Claude Code and Codex largely disappear, suggesting that the scaffold, not only the model, shapes methodological diversity. 

---
# The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines 

**Authors**: Advik Talasila, Calvin Supasanya, Dennis Andelman, Vishwesh Chinthukumar, Glenn Matlin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13127)  

**Abstract**: A language model that summarizes evidence for a decision-maker can mislead without fabricating evidence: it can retain true component facts while omitting the relationship that makes them actionable. We call this attack relational omission and measure it end to end in a fictional military watch-floor pipeline, where an analyst model condenses 12 incident reports into the only briefing a watch-officer model sees. Across 480 paired episodes covering three events, matched control twins, and four analyst conditions, honest and fatigue-degraded analysts never cause a missed notification, while the stronger of two instructed saboteurs causes 22 of 30 misses when the decisive evidence is split across reports. In those split-evidence packets, sabotaged briefings preserve most registered facts but form none of the decisive cross-report relationships. An independent monitor assigns saboteurs higher distortion scores, and a post-hoc cutoff catches 38 of 40 successful attacks at about five flags per caught attack, so it supports triage rather than an alarm. Evaluations of high-stakes summarization should therefore measure whether decision-relevant relationships survive, not only whether individual statements are supported. Code, packets, prompts, tests, and the 480-episode dataset are available at this https URL. 

---
# YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video 

**Authors**: Tiago Caldeira, Majid Khonji, Jorge Dias, Pedro U. Lima  

**Link**: [PDF](https://arxiv.org/pdf/2612.13112)  

**Abstract**: Open road maps often lack the attributes that drivers and route planners rely on, such as the speed limit, or carry values that are out of date. A wrong limit misleads the speed warning of a navigation app and the free-flow travel time of an autonomous vehicle's planner alike. We present YoJo (You Only Jev Once), a low-cost and simple method that verifies and corrects these attributes from driving video with Jev, a typed decision model: it is asked a fixed set of questions with declared options and returns a probability for every option, so one call per frame answers every question. It needs a camera, a phone GPS and no training: adapting it to a new city means editing a list of questions. OCR acts as a second reader of signs, and a cascade uses the confidence to accept a reading, pass it to OCR or return unknown. Each reading is placed on an OpenStreetMap way, and where a confident reading, OCR and the driven speed agree against the map, the method proposes a correction that a person confirms before the map is edited. On four own drives in Abu Dhabi, by day and night, all 33 readings of speed-limit signs above 0.6 confidence are correct against hand labels, no other sign is read as a limit above 0.9, and above 0.9 confidence the reading agrees with an independent OCR reader on 23 of 24 readable signs. The comparison with the map found wrong speed limits on three drives, among them a street signed 80\,km/h that the map tagged 60, and a person confirmed each before a correction was proposed. Two public driving videos serve as an additional check. The API fees of the model are 0.00014\,USD per frame. The code and the map data are public, and the own drives will be released with them to reproduce every result. 

---
# WebLinker: State-Transition Graph Guided Trajectory Synthesis for Autonomous Web Agents 

**Authors**: Maosheng Qin, Xinyu Hu, Jinglei Chen, Jiexiang Wang, Sheng Guo, Haobo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13085)  

**Abstract**: Large Language Models (LLMs) have advanced the capabilities of Web Agents to handle complex tasks. However, acquiring high-quality scalable trajectory data remains a critical bottleneck for training these agents in dynamic web environments. Conventional human annotation is resource-intensive and inconsistent, while existing synthetic approaches suffer from task hallucination and noisy, stuck trajectories. To address these challenges, we propose WebLinker, a framework mirroring the human cognitive process of Discovery, Trial-and-Error, and Mastery. Specifically, (1) we first construct a skeletal State-Transition Graph by exploring the website to discover its main structure. (2) An experience-augmented loop is then employed to densify the graph through iterative trial-and-error. (3) To master web tasks, a Semantic Walker navigates the graph to sample long-horizon, complex trajectories. By generating instructions from observed interactions, WebLinker delivers highly executable supervision while substantially reducing task hallucination and trajectory noise. Strong empirical results on the WebArena and Mind2Web benchmarks demonstrate the importance of executability and logical coherence in synthetic supervision. The code is released at this https URL. 

---
# OpticsLab: Can LLM Agents Run Laboratory Experiments? 

**Authors**: Hongjin Qian, Jingsong Gao, Lei Xiong, Yuyang Hu, Guanting Dong, Yutao Zhu, Zhicheng Dou, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13082)  

**Abstract**: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, and irreversible optical damage. Spanning 20 laboratory topics grounded in published experiments, monographs, and metrology standards, the benchmark procedurally instantiates tasks under hidden physical states that serve directly as verifiable ground truth, enabling deterministic grading without an LLM judge. Expert protocols reviewed by optics specialists solve 92-100% of each topic's instances. We further validate the simulator against real laboratory data: calibrated on one measurement, it accurately predicts a second, held-out measurement. Evaluating 18 closed- and open-weight LLMs shows that running laboratory experiments remains far from solved: even the best-performing model we evaluated, Claude Opus-5.5, passes only around half of the tasks under strict calibration and scores zero when assembling complex setups from scratch on our hardest topic, while smaller open-weight models barely succeed at all. 

---
# False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design 

**Authors**: Osamu Ito, Jun Shiraishi, Shin Saeki, Akihiko Katagiri, Yoshikazu Nakagawa, Masato Sasaki, Tomoaki Tatsukawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.13080)  

**Abstract**: Pedestrian head protection for vehicle hoods is a safety-critical design task: before allocating scarce CAE resources to detailed head-impact analysis, engineers need an early view of the spatial distribution of Head Injury Criterion (HIC) values. We study a pre-CAE triage surrogate for early vehicle design using anonymized real development data from 22 vehicles of a single OEM and vehicle-level leave-one-out validation. The surrogate is not treated as a replacement for final CAE or certification; instead, we evaluate whether its deployment-time outputs can conservatively prioritize points for additional review. We define Green as HIC < 650 and make false-green points - predicted Green points that are truly non-Green - a primary target. Our central methodological finding is that average HIC error can be non-conservative for model selection: in our patch-baseline comparison, a lower-MAE model produced 51% more false greens. We compare image, node-level, and graph models over HIC evaluation points. Node-level models with a fixed-grid joint readout achieve better Green-region reconstruction and fewer total false greens than independent CNN patch regression. In retrospective triage, ranking all points using only predicted HIC, predicted Green mask, margin, boundary, and local inconsistency lets the top 20% of ranked points capture 67.7% (Structural-4 GraphSAGE) and 76.0% (Structural VGNN, saved single-seed) of false greens on vehicle-macro average, versus about 20% for random review. These results support a false-green-aware triage workflow that prioritizes candidate regions for designer review and additional CAE while keeping final safety judgment outside the surrogate. 

---
# Grounded, Automated, and Explainable: A Neurosymbolic Framework for Robot Affordance Reasoning 

**Authors**: Bastien Dussard, Guillaume Sarthou  

**Link**: [PDF](https://arxiv.org/pdf/2612.13060)  

**Abstract**: For autonomous robots to operate effectively in dynamic and social environments, they must possess an understanding of their physical capabilities and the objects they can interact with, to determine which action possibilities they afford (affordances). While ontologies provide an interpretable foundation for knowledge representation in robotics, existing approaches often struggle to combine low-level hardware descriptions with high-level multi-agent reasoning and human-understandable explainability. In this paper, we present a consolidated view of previous contributions that together form a neurosymbolic framework integrating hardware grounding, formal Description Logic reasoning, and explanation verbalization into an end-to-end affordance pipeline. First, raw robot hardware descriptions are automatically abstracted through an Large Language Model (LLM)-guided pipeline into a populated knowledge graph to capture embodiment morphology. Second, cascaded ontological rules and matching patterns infer single-agent functional affordances and multi-agent cooperative affordances. Third, to bridge formal logic with human operators, we leverage LLMs to translate raw Web Ontology Language (OWL) justification traces into fluent natural language explanations. By unifying hardware-grounded semantic models, single and multi-agent affordance reasoning, and natural language justification, our framework advances transparent, trustworthy knowledge-driven autonomy for collaborative robotics. 

---
# Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models 

**Authors**: Hao Fang, Mingzu Liu, Xiankai Lu, Xiaochun Cao, Runmin Cong  

**Link**: [PDF](https://arxiv.org/pdf/2612.13048)  

**Abstract**: Fine-tuning multimodal large language models (MLLMs) on externally supplied data exposes them to backdoor attacks. Existing defenses based on spatial attention concentration struggle with distributed visual and textual triggers, while post-hoc purification requires an additional fine-tuning run. We observe that backdoor activation alters how deep attention heads allocate attention across system instructions, visual tokens, and user queries. This observation motivates Tri-Component Attention Profiling (TCAP), an unsupervised post-hoc defense, and its training-time extension, TCAP++. TCAP++ combines Task-Anchored Attention Referencing, which builds a reference from samples whose targets agree with the base model's predictions and updates it each epoch, with Online Gradient Gating, which reuses training forward passes to flag anomalous samples and mask their supervision before loss computation. TCAP++ requires neither trusted clean data nor poison annotations and produces a defended model in a single fine-tuning run. Experiments across three MLLM backbones and five datasets demonstrate effective visual backdoor defense, with reliable poisoned-sample detection for both localized and distributed triggers. TCAP++ also suppresses backdoors induced by textual triggers and attacks designed specifically for MLLMs. Compared with TCAP, TCAP++ achieves stronger overall backdoor suppression while maintaining comparable clean-task performance and substantially reducing the computational cost of defense. Code is available at this https URL. 

---
# RayMem: Ray-Indexed Memory for Consistent Video World Models 

**Authors**: Leyan Chen, Li Ding, Yang Hu, Xuanming Shang, Yuhang Han, Zequn Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13043)  

**Abstract**: Video world models rely on memory to keep the scenes they generate consistent. Addressable memories, which store past content under an address, are particularly effective for this purpose, but what they store grows with the length of the video. Controlling this growth requires merging the addresses that hold the same content. 2D memories take the camera pose of a whole frame as the address and merge at frame granularity; views from different poses differ in content, so a merge introduces error. 3D memories address each patch by a 3D point and merge at patch granularity, but the point is derived from depth estimated on generated frames, and the estimation error is written into the memory. In this work, we present RayMem, a depth-free memory whose unit is the ray--patch record: a latent patch addressed by the ray along which it was observed. The ray addresses each patch individually, yet follows exactly from the commanded camera pose, so neither writing nor reading estimates depth. At write time, a new observation merges into a stored record when their rays nearly coincide and their latents agree, so repeated content adds no storage. At read time, RayMem retrieves the records whose rays enter the view of the target camera. We compare RayMem with representative 2D and 3D memories on Wan2.1-1.3B. On revisit trajectories of equal generation length, RayMem achieves the highest revisit consistency, improving revisit PSNR by 1.1 dB over 2D memories and by 2.6 dB over 3D memories. 

---
# Auto-Evolved Kits for Nucleic Acid Design 

**Authors**: Amit Kohli, Ishan Dave, Prabhnoor Sodhi, Lakshya A Agrawal, Sidharth Sankhe, Karim Elmaaroufi, Meng-meng Fu, Matei Zaharia  

**Link**: [PDF](https://arxiv.org/pdf/2612.13014)  

**Abstract**: Designing nucleic acids, whether to fold to a particular structure or to bind a target molecule, is a challenging combinatorial search problem. Moreover, validating designs is itself difficult; it often cannot be done in real time and existing validated designs are relatively few. We present auto-evolved kits: libraries of code automatically optimized by an LLM to help an agent solve a task. We use recently developed LLM-driven reflective optimization to evolve kits for nucleic acid design. The resulting kits enable AI agents to outperform state-of-the-art methods in inverse RNA folding, DNA sequence design for transcription factor binding, and antisense oligonucleotide (ASO) drug design. Notably, with kits, we solve the decade-old unsolved Eterna100-V1 inverse folding benchmark and retrospectively rediscover Tofersen, an existing FDA-approved ASO for ALS. 

---
# Evaluating and Optimizing Scene Constraints in Video Generation 

**Authors**: Wenhao Che, Bolun Chu, Haolang Lu, Guoshun Nan, Junning Liu, Yuanlong Yu, Jialin Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13012)  

**Abstract**: Text-to-video models often generate visually convincing videos that nonetheless fail to satisfy the scene conditions implied by the prompt: objects change identity, events occur in the wrong order, or actions produce no coherent outcome. We study this gap as constraint fidelity and introduce SceneBench, a benchmark that converts a generation goal into atomic, evidence-based checks over scene composition, dynamics, and presentation. SceneBench separates the collection of visual evidence from the decision on each constraint, enabling diagnostic rather than purely holistic evaluation. We also present SceneAlign, a training-free and model-agnostic method that represents a goal as a structured scene specification, searches over alternative specifications with proxy guidance, and refines them using feedback from generated videos. The specification optimized on a single source generator is transferred unchanged to four additional generators. Across five generators, SceneAlign raises the five-dimension macro-average from 0.616 to 0.737, with the largest gains on constraints involving state transitions, event order, and causal outcomes. The improvements are uneven: motion quality and some previously satisfied constraints can regress. These results position structured scene specifications as a practical interface between language-level goals and verifiable video behavior. 

---
# Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation 

**Authors**: Yichen Sun, Qirui Liu, Licheng Pan, Xuekun Zhang, Lei Liu, Yue Shen, Zhixuan Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12990)  

**Abstract**: Large reasoning models (LRMs) generate explicit intermediate reasoning for complex problem solving, but introduce safety risks in both reasoning traces and final responses. RL-based safety alignment uses external verifiers to improve safety generalization, yet its sequence-level rewards uniformly update reasoning and final-answer segments as well as safety-critical and irrelevant tokens. Recent on-policy distillation methods provide dense token-level guidance by conditioning the teacher policy on safety-related privileged information. However, existing safety privileged information is typically fixed or manually specified, which may yield a teacher distribution that is insufficiently tailored to the safety-relevant context of a sampled response. To this end, we propose VISOR, a novel safety alignment method that combines Segment-aware Reinforcement learning with Verifier-grounded, Instance-wise On-policy self-reflective distillation. Specifically, VISOR uses separate verifiers to evaluate reasoning and final-answer safety, and applies each segment-specific advantage only to its corresponding tokens. A segment-specific reflector constructs instance-wise privileged information from the sampled behavior and verifier reward, which conditions the same policy in teacher mode. The distribution gap between teacher and student then provides dense token-level updates within each segment. Together, segment-aware reinforcement learning provides verifier-grounded safety directions, while instance-wise distillation allocates them densely within each segment, yielding dense and reliable safety alignment. Experiments on safety and general reasoning benchmarks show that VISOR improves safety alignment while better preserving helpfulness and reasoning capability than baselines. 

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
# SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking 

**Authors**: Yichen Sun, Qirui Liu, Yan Wang, Xuekun Zhang, Jianan Lin, Linbo Jiang, Zhixuan Chu, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.12969)  

**Abstract**: On-policy distillation (OPD) has emerged as an effective paradigm for large language model fine-tuning, delivering substantial gains on Web-oriented tasks such as knowledge-intensive question answering and agentic Web interaction. However, we find that OPD can cause safety degradation: initially aligned models become substantially more compliant with harmful queries, even when trained on benign task data. Existing safety-preserving methods have primarily been developed for supervised fine-tuning (SFT), where similar safety degradation has been observed. We demonstrate that directly adapting representative methods to OPD provides limited safety protection or sacrifices downstream utility, mainly due to the shift from token-likelihood optimization on fixed demonstrations in SFT to teacher-student distribution matching along student-generated trajectories in OPD.
To address this challenge, we propose Safety-Preserving On-Policy Distillation (SP-OPD), which uses a safety reference objective to assess the local safety impact of token-level KL terms and selectively masks safety-conflicting terms under supervision budgets. By connecting risk assessment to the current student's distillation updates, SP-OPD suppresses safety-conflicting learning signals while retaining most task supervision. Experiments across multiple domains and distillation methods demonstrate that SP-OPD mitigates safety degradation while preserving downstream utility gains and improves the safety-utility trade-off over representative baselines. 

---
# Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving 

**Authors**: Jeffrey T. H. Wong, Cheng Zhang, Wayne Luk, Yiren Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12957)  

**Abstract**: Quantization reduces the memory, bandwidth, and compute requirements of LLM inference, but its end-to-end benefits are highly deployment-dependent. Typically, human experts propose a single quantization method and attempt to demonstrate its superiority across all model-hardware combinations, overlooking opportunities for deployment-specific optimization. To this end, we introduce QScientist, the first fully automated agentic framework that discovers novel quantization schemes specialized to the deployment at hand and co-designs quantization with its underlying GPU kernels to fully leverage native hardware primitives. Without human intervention, QScientist surpasses the Pareto frontier of SoTA quantization methods on different downstream benchmarks, and consistently discovers genuinely novel quantization strategies across diverse GPU-model pairs. For instance, in a 4-hour exploration, QScientist discovers quantization schemes that, at matching downstream accuracy, outperform SoTA MACaQ by 1.26$\times$ on the RTX PRO 6000 and NVIDIA's NVFP4 by 1.23$\times$ on the H200 served with vLLM. QScientist enables practitioners to automatically obtain deployment-specific quantization schemes, without having to rely on generic solutions or costly manual co-design. More broadly, our results highlight the potential of autonomous agents to optimize critical infrastructure components, such as LLM serving quantization, showcasing the full RSI (Recursive Self-Intelligence) potential of these agents. 

---
# FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals? 

**Authors**: Yi Duan, Haoran Zhang, Jingwen Wang, Fulin Guo, Bing Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.12909)  

**Abstract**: We introduce FrontierEcon to evaluate whether AI agents can carry out empirical economics studies and support their conclusions with evidence. Economists and AI researchers built the benchmark from 30 studies published or released online in 2026 in five leading economics journals. Agents use a research brief and documented study data to fill in an Epistemic Research Tree (ERT). We evaluate eight systems across 1,603 primary checkpoints. With equal weight per study, GPT-6.2 Astra with Codex leads with 80.7% Substantive Rigor and 18.7% Top-5 Mastery. It reaches Top-5 Mastery on 16 of 223 diagnostic checkpoints (7.2%). Most systems struggle to derive conditional bounds when the data are incomplete. In some audited submissions, agents report diagnostics that weaken a causal interpretation and then present the baseline estimate as an unqualified effect. 

---
# When Solver Progress Outruns Selection in Self-Evolving Agents 

**Authors**: ZhenDong Zhang, Ziqian Wang, Zhaorong Wang, Yu Jing, Zhen Shen, Gang Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.12902)  

**Abstract**: Self-evolving agents improve by rewriting the skills, prompts, memories, and workflows of the solver that generates candidate trajectories. On multi-candidate tasks with auditable environment feedback, we identify a Verification Plateau, in which oracle coverage keeps rising during solver evolution while realized accuracy lags behind. On AppWorld, the gap between them widens from 8.7 to 23.8 points over ten rounds. Replaying identical saved candidate pools through different verifiers traces this loss to correct trajectories that a fixed verifier passes over and measures how much of it is recoverable. We propose Retrospective Verifier Distillation (RVD), which turns post-commit execution, test, state, and tool evidence into within-pool ranking supervision for a lightweight verifier. The solver stays frozen, ambiguous evidence is left unlabeled, and every verifier update must pass a one-use gate slice. On identical pools, RVD improves realized accuracy over a pairwise prompted selector by a significant 4.7 points on AppWorld and 4.1 points on LiveCodeBench. Its gain over a fixed self-verifier grows after the solver evolves, and pairing RVD with solver evolution gives the highest realized accuracy on all three benchmarks, including SWE-bench Verified. Recovery increases with both the initial headroom and the fraction of evidence available for labeling candidates. 

---
# Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search 

**Authors**: Linge Li, Xuejun Cheng, Fanshuang Kong, Ningquan Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12901)  

**Abstract**: In add-only Pareto rule-set search, parents are commonly selected from the current front by hypervolume contribution (HVC), implicitly treating current contribution as a proxy for expansion value. For disjunctive precision-recall objectives, however, objective vectors omit coverage identities: objective-tied rule sets can respond differently to the same addition, and an existing dominance relation can reverse. We further show that no ranking based only on current objectives and the current front can universally recover the ordering of one-step expansion gains. Motivated by this information boundary, we propose InTimeRS, which separates output archiving from expansion eligibility through a broader expansion pool, validation- and coverage-aware parent selection, and response-based width adaptation. Exhaustive enumeration confirms the structural phenomena and shows that current-front-only expansion can miss reachable exact-front outcomes. Experiments comparing five methods over five paired trials on six datasets provide empirical evidence for the effectiveness of InTimeRS in improving Pareto-front quality while maintaining compact rule sets. 

---
# ProSPECT: Progress-State Consistency for Task Progress Tracking and Error Propagation Control in LLM Agents 

**Authors**: Tengda Guo, Qingyue Zhang, Shuocheng Hei, Juntian Huang, Shao-Lun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12854)  

**Abstract**: Large language model (LLM)-based agents have demonstrated increasing capability in executing long-horizon tool-interaction tasks. However, existing agent supervision methods mainly rely on final task outcomes or explicit error detection, limiting their ability to determine whether intermediate actions genuinely advance the task before failures emerge. During execution, irrelevant actions, redundant exploration, and unverified action consequences may consume interaction budgets and allow local deviations to propagate into trajectory-level failures. To address this challenge, we introduce Task Progress Tracking, which evaluates whether an agent action establishes new task-relevant facts supported by environmental evidence while satisfying task constraints and preserving previously established progress. We formulate Task Progress Tracking as a consistency verification problem between action semantics and external task states, and propose ProSPECT, a lightweight online framework for progress tracking and error propagation control in LLM agents. ProSPECT maintains an external progress state independent of the actor and performs prospective and retrospective consistency verification before and after action execution. It combines rule-based risk screening with a structured LLM verifier to identify state inconsistencies and provides localized feedback to guide the original agent in correcting subsequent behaviors without requiring a dedicated recovery agent or full trajectory replanning. Furthermore, we construct ProSPECT-Diag, a diagnostic benchmark for task progress assessment and first-error localization. Experiments on WebShop, $\tau^2$-bench, and AppWorld demonstrate that ProSPECT improves long-horizon task execution reliability while introducing limited computational overhead. 

---
# RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research 

**Authors**: Xinyu Ye, Kaiwen Xiong, Haoqin Tu, Siwei Han, Haonian Ji, Junlin Chen, Meng Chen, Jianwen Chen, Shi Qiu, Wenhao Zheng, Zhaoyang Wang, Huichi Zhou, Sicong Jiang, Haoting Zhang, Jiaqi Liu, Xingbo Du, Yanqing Liu, Nuo Yi, Peng Xia, Xiaoke Huang, Lei Cai, Fang Wu, Zijun Wang, Juncheng Wu, Siyu Lin, Yixuan Wang, Yiyang Zhou, Brian R. Bartoldson, Mingyu Chen, Sasha Cui, Haoyue Dai, Daize Dong, Jiawen Du, Zhenbang Du, Ansel Kaplan Erol, Shicheng Fan, Yangzhenyu Gao, Yifeng Guan, Qijun Han, Yuwei Han, Jinghai He, Thorben Jansen, Nanshan Jia, Yingxin Jia, Yanqiong Jiang, Bhavya Kailkhura, Chenxin Li, Hangqi Li, Jiahan Li, Kaican Li, Shangzhe Li, Yiyao Li, Yuchen Li, Zhi Li, Zhixu Li, Zhongzhi Li, Zongxia Li, Yuanze Lin, Yue Liu, Zhiwei Liu, Mengyao Lu, Yifan Lu, Nanqing Luo, Satya Sai Srinath Namburi GNVV, Junzhi Ning, Peizhi Niu, Mika Okamoto, Shu Pu, Tianhao Qi, Sucheng Ren, Chandan Singh, Haoran Sun, Jiankai Sun, Yehui Tang, Bo Wang, Chao Wang, Feng Wang, Jiayu Wang, Kangrui Wang, Tianfu Wang, Yuhan Wang, Dongxia Wu, Huaijin Wu, Xiyang Wu, Renqiu Xia, Zhiqiu Xia, Weihang Xiao, Hao Xiong, Xinyu Yang, Yaolong Yu, Long Yuan, Kaide Zeng, Congyu Zhang, Rongzhi Zhang, Tiezheng Zhang, Yuhui Zhang, Zhixian Zhang, Zongzheng Zhang, Bingchen Zhao, Haoyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12838)  

**Abstract**: Large language model (LLM) agents can autonomously perform the research loop for hours, revising code, running experiments, and incorporating the results into the next revision. However, a loop that runs is not a loop that improves: an agent can increase the metric that it observes while producing a method that fails on unseen inputs. Existing evaluations largely assess whether an agent can complete a task from a specification, leaving open whether it can improve a method that already works such that the gain holds on unseen inputs. We introduce RSI-Exam 1.0, a benchmark of 80 research tasks in six domains, with 35 public and 45 private tasks. In each task, an agent has up to 12 hours to improve a working method with a self-check on visible inputs, and a separate verifier then executes the submitted method once on hidden inputs, so that the score measures whether the improvement generalizes. The tasks are contributed by more than 130 domain experts from 50 institutions, and each task passes four stages of review before it is admitted. Scores are reported on a common scale on which the starter scores 0, a measured reference solution scores 60, and a justified ceiling scores 100. Among the 19 model-harness systems that we evaluate, the strongest system, GPT-6.2 Astra with Codex, obtains a mean score of 48.7 out of 100, which leaves substantial room for improvement. Every system scores lower on the hidden inputs than on the visible ones, and the decrease is smallest for the Claude models. Stronger systems still improve many tasks even when starting from the strongest available submission, whereas a weaker system rarely does. Code, public tasks, and the leaderboard are available at this https URL. 

---
# RoboAct-WorldVLA: Reinforcing Action Generation with a Latent Action-Understanding World Model 

**Authors**: Zhiyuan Zhang, Jiaming Liang, Yuxin He, Junyu Shi, Zhengjie Zhang, Yong Sun, Yiqin MA, Danqi Yan, Linzhu Yue, Qiang Nie  

**Link**: [PDF](https://arxiv.org/pdf/2612.12818)  

**Abstract**: Vision-Language-Action (VLA) models have shown strong potential in robotic manipulation, but imitation-based training primarily encourages them to reproduce demonstrated actions. Such supervision does not explicitly require a model to capture the underlying action dynamics and interaction semantics. A policy may therefore lack intrinsic physical action understanding, generating motions that resemble demonstrations without assessing whether their consequences advance the task. In this regard, we propose RoboAct-WorldVLA, a framework that reinforces action generation with a latent action-understanding world model. Given candidate actions from a flow-based generator or a pretrained VLA policy, the world model predicts their future action representations in a pretrained disentangled latent space. A language-aligned action-value evaluator uses prior action representations to assess whether the predicted future changes align with the task goal, suppressing uncertain or task-inconsistent actions. The prior action representations are generated by an existing action representation encoder, RoboAct-CLIP, which disentangles action dynamics from subject/object features to encourage more generalizable action representations. RoboAct-WorldVLA is trained offline using demonstrations, failed trajectories, and counterfactual candidates, then further refined online in simulation with environment rewards that improve the action generator and calibrate the evaluator. Experiments on RLBench, ManiSkill3, and real-world manipulation show consistent improvements, with average success-rate gains of 3.6-9.0 percentage points for the evaluated VLA backbones. Ablation studies and future-feature prediction diagnostics further support the utility of the action-understanding representations and the resulting prediction-and-evaluation framework. 

---
# IGAS: Imagination-Guided Automated Attack Search for World Models 

**Authors**: Junjian Zhang, Hao Tan, Ruonan Li, Zhiyang Cui, Dong Zhu, Aiping Li, Zhaoquan Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12801)  

**Abstract**: World-model agents have achieved strong performance across a broad range of control tasks, yet their adversarial robustness remains underexplored. Compared with conventional policy models, their more complex architectures expose a broader attack surface, offering more candidate targets while making effective targets harder to identify. Moreover, attack configurations selected solely through evaluations in the actual environment can miss stronger alternatives, leaving room to improve attack strength. To address these challenges, we introduce Imagination-Guided Automated Attack Search (IGAS). Its World-Model Attack Configuration Library (WACL) systematically enumerates attackable targets across the world-model pipeline and organizes them with standard attacks and parameter domains into a comprehensive configuration library. Quota-Balanced Adaptive Search (QBAS) combines Imagination-Guided Candidate Screening (IGCS) with real-environment evaluation to identify more efficient and stronger attack configurations under a finite evaluation budget. We evaluate IGAS by attacking four world-model agents on tasks from the DeepMind Control Suite (DMC) and MetaWorld. IGAS improves mean Utility over the automated attack-search baseline by 24.2% on DMC and 26.4% on MetaWorld. It also improves aggregate DMC reward drop and all reported MetaWorld attack-effect measures. Objective-selection and search-efficiency results show how architecture-aware targets and imagination support finite-budget robustness evaluation. 

---
# Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD 

**Authors**: Tom Lijding, Kim Batselier  

**Link**: [PDF](https://arxiv.org/pdf/2612.12796)  

**Abstract**: A conventional trilinear extension of the attention score matrix couples one token from each of three modalities (e.g. vision, language, audio) but scales $\mathcal{O}(N^3)$ in memory and compute with sequence length $N$. From the kernelizable multilinear SVD we derive a trimodal attention block that scales linearly in $N$ in compute and memory: on 24 GiB it handles $24\times$ longer sequences than the explicit score tensor, and it needs $\approx 7\times$ fewer FLOPs than pairwise attention when $N{=}500$ and $\approx48\times$ fewer when $N{=}4000$. Our block represents trilinear interactions in all three streams: it learns a synthetic trilinear target in one layer with 93.5% accuracy, where a single cross-attention layer scores 50.2%. On CMU-MOSEI sentiment analysis the block matches MulT, but so does MulT without its fusion stage, which leaves open which real-world tasks actually require higher-order fusion. 

---
# NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Disease Literature 

**Authors**: Harshit Kumar, Saptarshi Bej  

**Link**: [PDF](https://arxiv.org/pdf/2612.12791)  

**Abstract**: The Parkinson's disease (PD) literature is growing faster than any single researcher can read: PubMed indexes more than 150,000 PD publications since 2000, and close to 11,000 appeared in 2025 alone. General-purpose large language models (LLMs) can summarise this literature fluently, but they often produce claims that cannot be traced to a source. We present NeuroLens, an open web workbench that couples a domain-specific retrieval-augmented generation (RAG) pipeline with literature analytics and an evidence-linked paper reader. NeuroLens indexes open-access PD full texts from PubMed Central using section- and table-aware chunking, retrieves evidence with a hybrid of dense vectors (bge-small-en-v1.5 in Qdrant) and BM25 fused with Reciprocal Rank Fusion, and re-scores candidates with an ONNX cross-encoder before a hosted LLM writes a structured answer in which every claim carries a numbered citation. Each citation resolves to the exact source passage, and one click opens the original paper at that passage, as a PDF with the match highlighted or as structured section-by-section text. When the retrieved evidence does not support an answer, the system says so instead of generating one. A scheduled job ingests newly published PubMed/PMC records daily or weekly, and an analytics workspace charts publication trends from 2000 to 2026 for 12 PD sub-fields. On a 30-question retrieval benchmark run on the production models and index, the full hybrid pipeline ranked an expected paper first for 61 percent of answerable questions and within the top three for 87 percent (MRR 0.74), outperforming BM25-only and dense-only retrieval; comparison-style questions were the hardest. An optional guardrail declined all seven unanswerable questions before generation, at the cost of one false refusal among 23 answerable ones. NeuroLens is available at this https URL. 

---
# ASGM: Agent System Gödel Machine 

**Authors**: Minxi Yan, Changzhi Liu, Yilun Liu, Mengyue Wang, Zefeng Wang, Sikuan Yan, Xiaowen Ma, Zixuan Cao, Yunpu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.12732)  

**Abstract**: Recursive self-improvement (RSI) enables agents to improve their own capabilities, yet how agents organize and collaborate in existing multi-agent systems (MAS) remains largely determined by external manual or query-specific designs. We introduce the Agent System Gödel Machine (ASGM), a paradigm that makes a complete MAS the unit of open-ended self-improvement. Guided by execution feedback and experience shared across evolutionary lineages, ASGM enables a MAS to dynamically modify its role composition, coordination policies, and individual agent capabilities. Experiments across three benchmarks and three model backbones show that ASGM consistently improves upon its initial system, with performance gains of up to 65.4%. The evolved MAS autonomously discovers new specialized roles and reorganize collaboration patterns, reducing coordination and task-verification failures. Ablations confirm that allowing organizational evolutions accounts for the largest share of the gains, and some acquired improvements can further generalize across models and benchmarks. These findings highlight organizational structure as a promosing dimension for RSI, extending the scope of agentic evolution to collective intelligence. 

---
# What Makes an Agent Skill Effective? 

**Authors**: Md Juhaer Adittya Pasha, Yash Ram Nimbalkar, Aishwarya Pramod Sawant, Parthosarothi Mahottam, Xiao Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12725)  

**Abstract**: Agent skills, short natural-language documents that a coding agent reads before it begins work, are now distributed publicly in large numbers, yet they are written by intuition, and there is little evidence on which of their parts improve performance. We present a controlled leave-one-out ablation of skill components. For each task, one skill with four sections (procedure, examples, validation and recovery advice) is written, and six conditions are derived from it mechanically: the full skill, four variants that each omit exactly one section, and a no-skill baseline. We evaluate Claude Haiku 4.5 and Claude Sonnet 5 within Claude Code on 12 real GitHub issues from SWE-bench Lite and 12 purpose-built repositories seeded with QuixBugs defects, with six trials per configuration (1,728 fully logged runs). On SWE-bench Lite, a skill raises the resolved rate from 30.6% to 88.9% for Haiku 4.5 and from 80.6% to 100% for Sonnet 5, principally by directing the agent to the file that needs fixing; the weaker model with a skill outperforms the stronger model without one. On the purpose-built repositories, whose issues already name the affected package, a skill has no measurable effect on success. Removing a single section changes the pass rate by at most 6.9 points, too little to resolve with 12 tasks, but trajectory measures separate the sections: removing the procedure delays the first edit to the target file more than removing any other section (p < 0.001), because the procedure is what converts a located defect into a repair. A skill's effectiveness therefore depends on the information it supplies, on an ordered plan that turns that information into action, and on whether its prescribed actions can be executed in the agent's environment. We derive guidance for skill authors, for teams that configure agents, and for the evaluation of skills. 

---
# Advances in Neural Optimal Transport 

**Authors**: Théo Uscidda  

**Link**: [PDF](https://arxiv.org/pdf/2612.12713)  

**Abstract**: This thesis develops neural methods for learning optimal transport maps and couplings from samples. Four contributions structure the manuscript. The Monge gap enables transport-map learning with general architectures and ground costs by separating distribution matching from transport optimality. An extension to unbalanced transport jointly learns reweighting functions and a map to accommodate differences in mass and population composition. GENOT uses conditional flow matching to represent entropic couplings, including Gromov-Wasserstein couplings between potentially incomparable spaces. Finally, the Gromov-Monge gap turns geometry preservation into a learning objective for representations and latent-factor disentanglement. These approaches combine theoretical analysis with applications to single-cell biology, domain translation and representation learning. 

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
# TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting 

**Authors**: Yuchen Liu, Binhang Qi, Hailong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12700)  

**Abstract**: Existing model merging studies have focused primarily on image and text tasks, while their applicability to time series forecasting remains underexplored. We show that, unlike image or text samples that are typically treated as discrete instances, time series are locally continuous windows whose temporal patterns vary substantially within the same dataset and overlap across datasets, causing existing model merging methods to struggle with window-level adaptation and cross-expert knowledge this http URL by this observation, we propose TS-Merging, a temporal feature-aware dynamic model merging method. TS-Merging employs a lightweight router to infer how different experts would contribute to each input window based on its local temporal features and dynamically integrates their complementary knowledge. To improve efficiency, it further exploits the continuity of adjacent windows through batch-level routing and combines conflict-aware balanced sparsification with incremental updates to reduce parameter conflicts, memory usage, and model reconstruction overhead. Extensive experiments across diverse settings show that TS-Merging consistently outperforms recent state-of-the-art model merging methods and even surpasses independently finetuned experts in several this http URL example, on Moirai with prediction length 96, it outperforms the finetuned experts, reducing normalized MASE, MAE, and WQL by 7.8%, 6.9%, and 10.7%, respectively. These results demonstrate that TS-Merging provides an effective solution to model merging in time series forecasting. 

---
# Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness 

**Authors**: Tran Sinh Phuong Pham  

**Link**: [PDF](https://arxiv.org/pdf/2612.12682)  

**Abstract**: This work presents a lightweight adaptive guardrail framework that combines supervised contrastive learning with cross-entropy loss through a novel hybrid objective, enabling rapid adaptation to new threats while maintaining computational efficiency. The proposed approach leverages a small language model as a frozen feature extractor using an optimal intermediate layer, then applies Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning. The hybrid loss mechanism incorporates hardness-aware weighting that emphasizes geometrically challenging samples based on anchor-relative similarity statistics, improving both representation quality and classification performance. When new attack waves emerge and degrade baseline performance by up to 29%, the hybrid approach recovers over 95% of original performance, outperforming purely classification loss-oriented learning maximum by 2% and purely representation-oriented learning by 3.8%. Using efficient training parameters of batch size 32 and 5 epochs, the method achieves F1 scores up to 0.956 for binary and 0.652 for multiclass tasks while maintaining unchanged inference latency with less than 1% additional parameters. The framework generalizes across model families, with consistent recovery patterns on Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct backbones. 

---
# LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring 

**Authors**: Baicheng Chen, Anirudh Satheesh, Lingzhi Yuan, Drew Gjerstad, Andrew Mendez, Ami Britti Antoni Gnanaraj, Mingyu Kang, Benjamin Leinwand, Andrew Adams Schoen, Furong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12681)  

**Abstract**: Latent communication lets language-model agents exchange continuous representations directly, but removes the textual handoffs inspected by conventional text-based monitors. We introduce LatentShield, which combines a two-scale communication architecture with safety monitoring at decision boundaries. Rather than propagate latent states through an entire agent graph, we partition the workflow into Multi-Agent Decision Units (MDUs): agents communicate in latent space within each MDU, while only token-space messages cross MDU boundaries. Each MDU ends at a designated decision node. Immediately before that node generates the unit's token output, LatentShield reads the contributor latent trajectory and predicts the risk of harmful compliance. A trainable readout applies learned-query attention to pool the variable-length trajectory and uses an MLP aligner to map the pooled representation into the hidden space of a frozen Llama Guard, without decoding the intermediate communication to text. If the risk score exceeds a validation-selected threshold, LatentShield adds a safety instruction before generation. Across the five backbones, LatentShield achieves the lowest mean failure rate among the evaluated latent-monitoring methods while retaining competitive benign utility overall. On Qwen3-4B, it reduces mean failure rate by 36.2% relative to unguarded LatentMAS. A monitor trained on one MDU structure also transfers without retraining to the evaluated unseen MDU sizes and communication graphs. We further evaluate adaptive prompt-injection attacks and agentic workflows. Together, these results support decision-boundary monitoring as a practical safety interface for latent multi-agent systems. 

---
# Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version) 

**Authors**: Xuanxiang Huang, Timothy van Bremen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12674)  

**Abstract**: Weak abductive explanations identify feature subsets $S \subseteq N$ that are sufficient to guarantee a classifier's prediction, but they do not quantify how critical individual features $i \in S$ are across the many sufficient feature subsets that may exist. We study this question for decision trees through criticality probabilities, which measure the likelihood a feature is critical when sampling feature subsets containing it. A feature $i$ is critical for a subset $S \subseteq N$ when $S$ is sufficient for the prediction, but removing $i$ from $S$ breaks sufficiency. We study two criticality probabilities, denoted by $\mathsf{CP}_{U}$ and $\mathsf{CP}_{S}$, based respectively on uniform and size-balanced sampling over feature subsets. We show that exact computation of both quantities is $\#\mathsf{P}$-hard for decision trees. Despite this hardness, we develop two practical conjunctive normal form (CNF) encodings that reduce $\mathsf{CP}_{U}$ to ordinary model counting and $\mathsf{CP}_{S}$ to projected model counting under an exactly-$k$ cardinality constraint for each subset cardinality, and empirically show their effectiveness. 

---
# ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension 

**Authors**: Langxing Bai, Fan Yin, Jiao Sun, Kai-Wei Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12665)  

**Abstract**: Accurate step-level correctness signals are key to reliable LLM mathematical reasoning. Prior work either invokes external judges or Process Reward Models at inference time, incurring heavy compute, or leverages internal representations but yields outcome-level signals without step-wise granularity. We introduce ProcessLID, a training-free, representation-based method grounded in local intrinsic dimension that produces step-level correctness signals. Across six models on four math benchmarks, ProcessLID attains the state-of-the-art step-level and outcome-level performance and remains competitive in inference-time settings. Lastly, we provide analyses explaining the effectiveness of our methodology. 

---
# From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues 

**Authors**: Shuhao Mei, Jinyang Li, Yuxuan Wan, Naibo Ji, Ruoxi Yun, Di Zhang, Yihuan Chen, Jinbo Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12663)  

**Abstract**: Human judgments formed after exposure to AI advice cannot serve as an independent reference standard for whether the AI is correct, yet human dissent from AI recommendations may still signal AI error. Under a fixed audit budget, the relevant question is not whether dissent identifies errors in isolation, but whether adding it to an existing risk-based ranking helps a queue of the same size capture more independently verified errors. We introduce a reader-aware, paired evaluation framework that uses only observed case-reader pairs and separates whether dissent enriches AI errors over random ranking (L1) from whether a prespecified update improves an existing risk queue (L2). Across the retrospective settings, dissent consistently concentrated AI errors near the front of the audit queue, but its incremental value over existing risk queues varied. In a separate held-out, single-center sleep-staging evaluation, the same prespecified update improved AI-error prioritization relative to the existing risk queue. Post hoc policy-sensitivity and exact pairwise-accounting analyses showed that AUROC gains could arise from resolving ties and repairing misorderings, whereas disrupting already-correct risk orderings could offset them. Together, these analyses show that added value depends on how informative dissent is, how well the baseline queue already orders cases and breaks ties, how much headroom remains, and how the update rule combines them. We therefore operationalize the audit value of human dissent as its marginal contribution to an existing queue and provide a local, testable basis for deciding whether a dissent-informed update should alter audit priorities under constrained budgets. 

---
# Mechanism-Aware Cognitive Recalibration for Cold-Start Cognitive Diagnosis 

**Authors**: Shanshan Wang, Jiaxin Pang, Xun Yang, Xiaowei Fu, Mengzhu Wang, Xingyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12637)  

**Abstract**: Cognitive Diagnosis (CD) is crucial for intelligent education, yet the continuous influx of new exercises poses a strict zero-shot exercise cold-start challenge to existing diagnostic systems. Recent methods leverage Large Language Models (LLMs) to bridge this gap, but they remain limited by two diagnostic-specific biases. Consider that each interaction involves two entities, i.e., students and exercises. On the one hand, for the student-side, prematurely converting historical interactions into textual profiles compresses fine-grained continuous cognitive evidence into coarse semantic descriptions. On the other hand, for the exercise-side, directly using LLM-derived representations may introduce surface-similarity bias, where superficial textual cues overshadow the underlying cognitive mechanisms driving student responses. To address these limitations, we propose Mechanism-Aware Cognitive Recalibration (MACR), a behavior-based framework for zero-shot cognitive diagnosis. Firstly, MACR learns continuous student anchors that are metric-preserving from historical response logs, preserving fine-grained cognitive variation without textualizing student states. Secondly, instead of employing LLMs as direct diagnosticians, our MACR leverages their semantic priors and applies behavior-based contrastive recalibration. This transforms exercise semantics into mechanism-aligned measurement variables, thereby reducing surface-similarity bias. Finally, MACR introduces parallel-form reliability inference at the student-exercise level, which estimates prediction stability across semantically equivalent variants to mitigate wording-induced instability. Experiments show that MACR consistently outperforms state-of-the-art baselines while alleviating LLM-induced bias, improving semantic robustness, and maintaining efficient inference for new exercises. 

---
# MADE: Pre-Generation Auditing of Directional Exposure in Agent Memory 

**Authors**: Jianhao Chen, Shiqin Wang, Haoyang Chen, Jiawei Chen, Jianjie Huang, Tieyun Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.12621)  

**Abstract**: Memory-augmented large language model agents place retrieved histories directly into the generation context. Existing retrieval and memory-security methods assess relevance or record eligibility, but leave the target-relative directional exposure of the exact selected memory pack uncharacterized. We introduce MADE (Memory Audit of Directional Exposure), a pre-generation auditing framework that separates relevance, declared targets, provenance, and rendering order while reporting complementary vector, scalar, and non-canceling exposure summaries. These summaries support context inspection and cost-explicit comparison of feasible memory packs before generation. Across ten Schwartz values, controlled interventions produce a 2.88-point supporting-opposing gap and an eleven-level dose-response slope of 1.83. Under matched retrieval score, source, token count, and pair constraints, aligned packs scored 0.44 points above opposed packs. Dimension-wise analyses show that response changes are concentrated in targeted dimensions while also extending to non-target dimensions. Semantic-access and frozen operating-point comparisons further increase target-expression scores, with explicit accounting for record-replacement and relevance costs. MADE also provides additional held-out ranking resolution beyond unweighted signed counts. Supporting-opposing intervals remain positive across nine generators, demonstrating broad cross-model consistency. On corpus-ID questions, selecting with the learned predictor also raises held-out response utility over a signed-fraction count. MADE therefore makes the directional state of selected memory context measurable and inspectable before response generation. 

---
# An Override-Aware Classifier for Transparent AI 

**Authors**: Ruvarashe Shalom Madzime, Louise Leenen, Thomas Meyer  

**Link**: [PDF](https://arxiv.org/pdf/2612.12620)  

**Abstract**: Many real-world decisions follow rules that hold in general but allow exceptions, such as "birds usually fly, unless they are penguins." Most interpretable classifiers struggle to capture this pattern, leading to explanations that feel less aligned with human reasoning. This paper introduces the Defeasible Horn Classifier with Exceptions (DHCE), a symbolic model that makes this reasoning structure explicit. Each rule combines a default with its linked exceptions, so predictions can be explained step by step without relying on post-hoc tools. DHCE is learned using Answer Set Programming, which searches for globally optimal rule sets while balancing accuracy and simplicity. The resulting models consist of ranked Horn rules that provide full traceability: users can see both why a decision applies and why it may be overridden. We evaluate DHCE on standard classification benchmarks and find that it matches or outperforms leading interpretable models, a performance level that prior work shows to be competitive with classical machine learning classifiers. By making prediction decisions inherently retractable, DHCE delivers accuracy alongside explanations that mirror how people reason, making it suited for domains where understanding why a rule no longer applies is as important as the prediction itself. 

---
# Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent Social Simulation 

**Authors**: Wanying He, Zhentao Li, Chenying Lin, Shengxin Xiao, Min Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12613)  

**Abstract**: LLM-agent social simulations reenact interaction because the underlying human process is social, but reproducing a social process does not show that the interaction itself is predictively necessary: explicit rollout may add useful signal, merely consume computation, or induce unnecessary prediction changes. We study this using DEBATE, a benchmark in which four people report private opinions, discuss a topic over three rounds, and report their opinions again. We compare six prediction conditions around three questions. First, how much can be predicted without interaction? Initial Persistence and One-shot Independent provide low-compute initial-state references. Second, does explicit rollout add value beyond extra computation or socially structured exposure? Compute-matched Independent (CMI), Placebo Interaction, and Synthetic Interaction share the same model-compute schedule, using private reflection, non-contingent playback, and reciprocal focal-agent interaction, respectively. Third, does observed human interaction contain predictive signal that synthetic rollout fails to recover? Human Trace conditions the endpoint predictor on the participant's actual discussion history. Predictive validity is measured primarily by mean absolute error (MAE). Synthetic improves MAE over CMI but shows no detectable advantage over Placebo, while Human Trace outperforms Synthetic. We then examine when interaction warrants an update. Observed human interaction helps identify genuine changes, including their direction, but also brings more unnecessary updates for stable endpoints; Human Trace shows no detectable aggregate MAE improvement over One-shot. Update selection is thus the key challenge: interaction is predictively useful only when the model can distinguish evidence that warrants revision from evidence that should leave its prediction unchanged. 

---
# Guarding Memory Validity: Learning Joint Schema and Content Maintenance for Trustworthy Self-Evolving Agents 

**Authors**: Zheng Jia, Mengke Chen, Kangliang Liu, Yuhan Ye, Chen Liu, Xiaohong Weng, Xinran He, Huanmin Xu, Qiutong Pan, Haiwei Wang, Min Zhong, Xianwei Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.12580)  

**Abstract**: Self-evolving agents learn continually by updating persistent memory without changing model weights, yet flawed edits remain trusted across turns and compound into memory self-pollution. Existing systems rely on coarse CRUD overwrites over fixed or heuristic schemas, leaving edits irreversible and untraceable. We propose SOMem, a unified framework that guards memory validity by jointly maintaining schemas and versioned content under a single policy so both layers mutually verify and repair each other. SOMem structures memory as a three-tier hierarchy updated via a three-stage pipeline that adapts schemas and content versions incrementally while consolidating redundant structure periodically. To train this policy, we introduce Schema-Conditioned Policy Optimization (SCOPO), which evaluates intermediate memory states for semantic validity and schema health, penalizing error persistence beyond sparse terminal outcomes. On long-term memory benchmarks, SOMem surpasses competing baselines overall, with strong gains on contradiction resolution, summarization, and selective memory access. Resources will be available upon acceptance. 

---
# SELAS: Self-Evolving Legal Agent System 

**Authors**: Mengbing Wang, Lei Lu, Qihao Qin, Xiaokun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12551)  

**Abstract**: Legal agents with lawyer-authored skills, typically is static, requiring substantial manual effort to design and update, limiting their ability to adapt to new queries. To address this limitation, we propose SELAS (Self-Evolving Legal Agent System) that iteratively refine main agent skills by diagnosing failures against ground-truth feedback and distilling generalizable heuristics, enabling continuous improvement. A meta-reasoning agent refines main agent's skills through self-evolution driven by user feedback, adapting its workflow and reasoning traces. Experiments on Swiss legal Dataset LEXam shows that the method significantly improves performance, increasing recall from 0.262 to 0.452 and F1 from 0.161 to 0.349). These results demonstrate that our self-evolving skills law agents can autonomously acquire and refine domain-specific reasoning skills with minimal initial supervision, enabling continuous improvement through experience-driven adaptation. 

---
# Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens 

**Authors**: Hemanth HM  

**Link**: [PDF](https://arxiv.org/pdf/2612.12539)  

**Abstract**: Production data extraction and workflow routing pipelines rely on autoregressive LLMs constrained to emit JSON token by token, causing four structural failure modes: per-token latency and output-token billing on multi-field documents, forged values under indirect prompt injection, uncalibrated hallucinations instead of abstention on missing fields, and option-order bias across candidate labels. We present Nullspan, an open-weights dual-engine encoder framework for grounded structured extraction and probabilistic typed decisions in a single forward pass with zero generated output tokens across Python, JavaScript, and Browser WebAssembly ONNX. First, NullspanForExtraction (345.3M params; 331.1 MiB Int8 ONNX) augments ELECTRA-Large with a zero-initialized two-layer SchemaAdapter and five multi-task heads (character-offset pointer, dual-path span-attended abstention with temperature scaling, multi-span BIO tagger, 10-way operation router, and monotone quantile head) plus deterministic algebraic invariant checks and a sub-millisecond zero-dependency hybrid fast path. Second, NullspanSystemOneEngine (395M ModernBERT-Large, 8,192-token context) packs workflow state, questions, and options into one pass via Tree-Isolated Parallel-Option Masking, enforcing zero cross-option rotary bleed and exact option-order permutation invariance (under 1e-7 logit drift). On the Sealed Pool of NullspanBench v3.3 (164 unseen SQuAD v2.0, multi-numeric contracts, and prompt-injection traps across 15 systems), nullspan-Hybrid reaches 94.5% Intelligence (0.248 ms p50, USD 0.0003/1k), and nullspan-345M-Int8 reaches 94.5% with abstention AUROC 0.9761 and ECE 0.0414. Externally, Nullspan achieves 87.09% EM / 90.00% F1 on full Stanford SQuAD v2.0 (11,873 items), 79.00% accuracy (0.0420 Brier) on LocalLLaMA/typed-decisions (2,000 cases), and 100.0% on JevBench Easy (48/48). 

---
# AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization 

**Authors**: Haowen Gao, Shasha Guo, Liang Pang, Haoran Chen, Zhaoyang Liu, Huawei Shen, Xueqi Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12533)  

**Abstract**: Adapting tool-using agents to new API ecosystems presents two challenges. First, the scarcity of demonstrations involving unfamiliar APIs limits the initial policy's ability to generate successful trajectories. Under binary outcome rewards, GRPO assigns zero advantages when all rollouts in a group fail. Second, vanilla GRPO assigns a uniform trajectory-level advantage across generated tokens, overlooking differences among necessary, redundant, and erroneous API calls. We introduce AnyTool-Agent, a two-stage framework that leverages API specifications and sandbox execution to address these challenges. API-Guided Compositional Synthesis constructs tasks bottom-up from target API combinations and existing environment entities. Expert trajectories that pass semantic verification provide supervised fine-tuning demonstrations, while their core API sequences, after successful replay in fresh sandboxes, provide verified references for reinforcement learning. Execution-Grounded Policy Optimization (EGPO) combines reference matching, deterministic execution feedback, and within-group scarcity weighting of reference APIs to score actions without additional model inference during RL. Centered action scores multiplicatively reweight the outcome advantage while preserving the sum of action-level advantages within each trajectory. On AppWorld, our synthesis method covers 2.4 times as many distinct APIs as random exploration at 800 retained tasks per method. Compared with an AppWorld adaptation of APIGen-MT, our method yields 2.16 times as many verified demonstrations per recorded token and, under matched demonstration counts and SFT budgets, improves SFT avg@4 by 10.26 percentage points. Across three backbones on AppWorld and two on BFCL multi-turn, EGPO improves avg@4 over vanilla GRPO by 2.53-6.60 and 3.81-7.38 percentage points, respectively, from matched SFT initializations. 

---
# Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents 

**Authors**: Hemanth HM  

**Link**: [PDF](https://arxiv.org/pdf/2612.12523)  

**Abstract**: Attaching large Model Context Protocol (MCP) or SDK tool catalogs (60-443+ schemas) directly to LLM agents inflates prompt length by up to 124k tokens per request, collapses tool selection accuracy on compact local models, and can break provider prefix caching when mutated per turn. We present Tool-Prune (v0.4.0), an open-source JavaScript and Python library for calibrated tool selection and schema pruning unifying three execution tiers: (1) TurboQuant, a zero-dependency offline 1024-dimensional retriever combining schema-weighted feature extraction, corpus-IDF Count-Sketch, Fast Walsh-Hadamard rotation, 4-bit symmetric PolarQuant, and 1024-bit branchless SWAR Quantized Johnson-Lindenstrauss (QJL) residual correction (0.040 ms in Rust SIMD, 0.106 ms in pure JS, 0.93-1.45 ms in pure Python on 100 tools); (2) pluggable on-device WebGPU/WASM decision models (webml-kit); and (3) cloud TypeSafe System One (Jev) with calibrated choice probabilities and two-stage TurboQuant Top-200 shortlisting. An uncertainty-aware drop-off filter dynamically sizes the candidate set (returning empty on out-of-domain chat), while confidence-gated dispatch bypasses the LLM when confidence clears tau = 0.85. Across all 200 single-target queries and 443 unique tools of Gorilla BFCL_v3_multiple, offline TurboQuant achieves 99.0% local Top-1, 99.0% 100-tool Top-5, and 96.5-97.5% 443-tool Top-5 recall (outperforming identifier-split BM25), while two-stage Jev reaches 99.5% / 100.0% / 99.5%. On a 60-tool, 79-query benchmark across seven LLMs, TurboQuant cuts prompt tokens by 87% on Claude Haiku 5.5, Jev Top-3 preserves 97.5% accuracy at -71% tokens, direct dispatch routes 93.7% of queries at 105 ms P50 with zero LLM turns, and pruning lifts local Gemma 3 1B from 15.2% to 96.2%. Across 1,610 live Claude Code sessions, deferred Jev Top-5 pruning on 443 schemas halves warm-cache cost (USD 0.042 to USD 0.022/task). 

---
# Beyond Correctness: Learning from Evolving Analyses for Multi-Agent Failure Attribution 

**Authors**: Hongan Li, Guoqing Xia, Lipeng Ma, Bin Liang, Sihang Jiang, Yanghua Xiao, Bo Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12514)  

**Abstract**: In multi-agent systems using large language models (LLMs), errors can propagate between agents, making the responsible agent and decisive error step harder to identify. Existing approaches include direct LLM analysis and agentic investigation. Direct analysis may overlook execution context, while agentic investigation needs failure-specific knowledge to select and interpret evidence. To meet this need, experiential learning can derive guidance from past investigations. However, applying it to failure attribution poses two challenges---assessing whether attribution reasoning is sound and identifying how evidence resolves earlier responsibility questions. We propose LEAF (Learning from Evolving Analyses of Failures), which learns reusable attribution guidance from how responsibility judgments and their supporting reasoning evolve through evidence-based review. LEAF compares initial and reviewed analyses to derive experience even when attribution is unchanged. It checks this experience against source cases before generalizing it for new investigations. With two LLMs on TraceElephant and Who&When, LEAF achieves the highest exact step-level and joint attribution accuracy among compared methods, exceeding the experience-learning baseline by 1.54-7.27 pp on both metrics. In an ablation, LEAF achieves higher joint accuracy by comparing analyses than by learning from reviewed analyses alone. 

---
# Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution 

**Authors**: Rahul Chandelkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.12500)  

**Abstract**: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output passes the re-execution tests on 85.37% of stripped binaries, compared with 76.83% for the same backbone before post-training, using the same prompt and inference effort setting, while generating 62% fewer tokens. At higher effort, it achieves 86.59% re-execution on Track B and 81.09% exact agreement on differential fuzz tests across eight benchmarks (N = 1,481). On 454 out-of-distribution builds spanning 169 functions, it reaches 91.41%, a 3 74-point gain over the base model (paired, function-clustered 95% CI: 0.66-6.77 points), and yields 78/108 live ASan-verified PoCs under an independent Qwen3.8-27B security auditor (3.39x Raw Ghidra). With up to two rounds of repair using feedback from the binary, the same model reaches 90.48% across all eight benchmarks and 95.59% on the out-of-distribution builds without access to ground-truth signatures. 

---
# Recoverable Context Compression for Long-Horizon LLM Agents 

**Authors**: Sungyeon Kim, Kevin Cheang, Murali Krishna Ramanathan, Anoop Deoras  

**Link**: [PDF](https://arxiv.org/pdf/2612.12493)  

**Abstract**: Long-horizon LLM agents accumulate message histories that repeatedly exceed context windows. Compression-based methods manage this growth by shrinking the working context. These methods are fast and low-overhead, but the original messages are permanently lost. Memory-augmented methods retain past messages in an external store and retrieve them through approximate search, so the recovered content may differ from the original. This paper presents Context Bookmarking (CB), a training-free framework for recoverable compression that combines the bounded active context of compression-based methods with the recoverability of memory-augmented ones. CB compresses in a progressive cascade that removes content in order of increasing semantic cost. Each removed observation remains accessible through a deterministic pointer that a single load call resolves. CB is evaluated on four long-horizon agent benchmarks, where it leads the strongest irrecoverable baseline on all four and especially on those with ephemeral observations, which cannot be re-obtained once compressed. 

---
# Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling 

**Authors**: Zhilei Liu, Peisong Wang, Yuantian Shao, Chuangyi Li, Yuanteng Chen, Qinghao Hu, Gang Li, Jian Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12491)  

**Abstract**: Low-bit quantization reduces per-token decoding costs, but quantized reasoning models often generate longer trajectories that offset these savings. Prior work seeks to reduce redundant reasoning but often relies on stopping cues that quantization can alter. We observe that asking quantized models for short answers during reasoning often yields stable, correct answers well before generation ends. This creates an opportunity to shorten reasoning through answer consistency, but closely spaced probes can repeat a temporary error, while widely spaced probes prolong redundant generation. We therefore propose Risk-Adaptive Probe Scheduling (RAPS), which builds a lightweight risk estimator using a small calibration set to adaptively choose a probe interval for each question and stops when two consecutive probe answers agree. Across four GPTQ W4A4 models and six benchmarks, RAPS improves mean accuracy by 14.61 percentage points and reduces generated-token cost by 50.8% on average relative to unmodified generation with the same quantized models, including all probe outputs. Qwen3.5-27B achieves measured speedups ranging from 1.20 to 3.61 times across five benchmarks. 

---
# FactorRoute: Cost-Aware Conformal Routing of Large Language Models 

**Authors**: Yijia Li, Maochao Xu, Peng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12473)  

**Abstract**: Calling multiple large language models (LLMs) can improve coverage but increases inference cost. Existing risk-controlled routers do not fully capture query-specific joint failures, and coverage thresholding need not minimize expected cost. We propose FactorRoute, which combines marginal failure probabilities from an existing router with a one-factor copula representing residual query difficulty. With one dependence parameter per model, it estimates joint failure probabilities for arbitrary model subsets through one-dimensional integration. These estimates guide model ordering and a Lagrangian (LG) depth rule that trades cost against risk. Conformal calibration preserves the marginal risk guarantee regardless of estimation accuracy under exchangeability. We establish the oracle optimality of LG along prescribed model sequences and derive a finite-sample cost bound for the calibrated rule. Under augmented loss, FactorRoute reduces cost relative to RACER-G in every evaluated task/pool--target pair, often by about half. On RouterBench, its mean dollar cost is lower than that of independence in 14 of 15 task--target pairs and tied in the other at the reported precision, and lower than that of other dependence-aware routers' default policies in most. 

---
# Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations 

**Authors**: Zsolt Zombori, Annegret Seibt, Lennert De Smet, Luc De Raedt  

**Link**: [PDF](https://arxiv.org/pdf/2612.12455)  

**Abstract**: Neurosymbolic AI combines neural perception with symbolic reasoning by casting reasoning as probabilistic inference over symbolic variables conditioned on subsymbolic observations. However, scalability remains a major barrier, since exact and uncertainty-aware reasoning quickly becomes prohibitively expensive. We propose DistFormer, an approximate framework that models one multivariate joint distribution via multiple Bayesian-network factorizations, all parametrized by one neural estimator. Maintaining alternative directed factorizations enables query-dependent tradeoffs between expensive exact inference and faster approximation. During training, DistFormer aligns the induced distributions to each other and to background knowledge using approximate objectives. Our experiments demonstrate that DistFormer scales to setups where exact inference is infeasible and is competitive with existing approximate inference methods. 

---
# From Prompt Engineering to Context Engineering: A Practical Guide for Contemporary AI Tools 

**Authors**: Md Zobaer Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.12444)  

**Abstract**: Since the public release of ChatGPT in late 2022, prompt engineering has taught users how to phrase a request to a generative AI system. In 2025 and 2026 the leading AI assistants changed shape. They now keep memories, hold project files, connect to email and cloud drives through standard protocols, load reusable skills, browse the web, work inside computer folders, and in robotics, sense the physical world. The quality of an answer now depends less on the wording of one prompt and more on everything the model can see when it acts. This article offers a practical, user-centered guide to context engineering, which we define as the deliberate design, assembly, maintenance, and governance of all the information, tools, and environmental signals available to an AI system at the moment it acts, so that the task becomes plausibly solvable. We trace the shift from prompt to context engineering, review the fast-growing literature, and compare the context features of ChatGPT, Claude, Gemini, Perplexity, Grok, and Microsoft Copilot as of December 2026. We introduce three reusable tools. The CONTEXT stack names seven layers a user can engineer (Charter, Objects, Notes, Tools, Environment, eXchange, Trail). The 5C lifecycle (Capture, Curate, Compose, Compress, Carry over) describes how to manage context across sessions. The context maturity ladder (L0 to L6) places a workflow on a path from a single prompt to embodied agents. We add a taxonomy of seven context failure modes, tool-specific tips, a context card template, and worked examples for research, teaching, software, and office work. Prompt engineering remains useful, but it is now one layer inside a larger discipline. Users who engineer context deliberately get more accurate, more personal, and more resumable results, and they also take on new duties for privacy and security. 

---
# ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting 

**Authors**: Yichen Guo, Haowen Wang, Yixuan Zhang, Hengshen Chen, Lin William Cong, Vincent  

**Link**: [PDF](https://arxiv.org/pdf/2612.12443)  

**Abstract**: We present ProbTraj for benchmarking and post-training probabilistic forecasters. ProbTraj-Bench pairs precisely defined events with forecast cutoffs, frozen evidence, and resolved outcomes, evaluating probability quality alongside valid-output coverage. A complementary trajectory-based method distills tool use and evidence analysis from a separate teacher corpus, then optimizes forecasts with an outcome-dominated reward. On the benchmark's 586-case market-blind development set, the final ProbTraj-SFT and ProbTraj-RL models achieve accuracies of 68.38% and 72.12%, with Brier scores of 0.2037 and 0.1453, respectively. The SFT-to-RL comparison shows a 3.74-percentage-point accuracy gain and a 28.67% relative reduction in Brier score. Together, our benchmark and post-training method provide a unified framework for developing and evaluating AI probabilistic forecasting systems. 

---
# Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions 

**Authors**: Ningling Ge, Sicheng Dai, Ziyi Wang, Yu Zhu, Shan Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12440)  

**Abstract**: Intracortical brain-computer interfaces require frequent recalibration as neural recordings drift across sessions. Self-supervised neural foundation models aim to eliminate this burden by learning representations from large multi-session data, yet none has achieved zero-shot cross-session decoding. We identify the tokenizer as a key bottleneck. Existing designs commonly introduce session-specific parameters that hinder generalization to unseen sessions. To address this, we introduce the Unified Tokenizer (UT), which contains no session-, subject-, or unit-specific parameters. UT applies a shared temporal encoder to each neuron independently, pools over the neuron dimension to produce a fixed-size representation regardless of population size, and compresses the result into a low-dimensional latent space. The tokenizer is trained with reconstruction and behavioral prediction losses. We prove permutation invariance and derive a finite-population bound on cross-condition token discrepancy. Empirically, on multi-session intracortical spiking recordings, UT recovers a stable latent manifold across sessions separated by over a year. When integrated into existing backbones (NDT2, NEDS), UT raises mean zero-shot cross-session decoding from near-chance (R$^2$ = $-0.01$) to R$^2$ = 0.31, improves few-shot adaptation by up to 58\%, and with only 30\% of calibration data, approaches the baseline that uses 60\%. These results suggest that tokenizer design can improve transfer across recording conditions. Code is available at this https URL. 

---
# IB-Mixer: Information Bottleneck Guided Model Composition for Text-Driven Human Interaction Motion Generation 

**Authors**: Mingkang Ma, Jianfu Zhang, Liqing Zhang, Yiyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12408)  

**Abstract**: A two-person motion prompt can describe an individual action precisely while leaving the shared interaction vague. A generator that follows the shared caption may then omit an action specified for one person. IB-Mixer addresses this problem when composing individual-motion and interaction-motion diffusion models. Two variational encoders compress the predictions of the frozen models into text-aware features. A learned mixer uses these features to weight the original motion predictions at each active denoising step. We evaluate cue retention by holding the person-level captions fixed and progressively removing detail from the interaction caption. Across 100 InterHuman-derived prompt groups at four weakened levels, pooled Individual Alignment rises from 0.391 to 0.506 and Overall Alignment from 0.212 to 0.282 relative to MixerMDM. On the full InterHuman/HumanML3D protocol, Overall Alignment rises from 0.335 to 0.348. With DDIM50 sampling on one RTX 4090, latency increases from 4.18 to 4.56 s. 

---
# Measuring What Matters: Introducing LLM-as-a-Judge Metrics for Ambient Medical AI Scribe 

**Authors**: Trung-Hieu Hoang, Ernest Lim, Matthew Thompson, Xincheng Tan, Priya Gupta, Ines Mezerreg, Xiang Ji, Michael A. Sanchez, Yossi Matias, Avinatan Hassidim, Dale R. Webster, Jackie M. Barr, Quang Duong, Yun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12392)  

**Abstract**: Consumer agentic health advocacy applications rely on medical ambient AI scribes to faithfully capture the most clinically relevant information from audio recordings. Standard Automatic Speech Recognition metrics like Word Error Rate (WER) treat all errors equally, and does not distinguish clinically benign phrasing variations from critical medical errors that could introduce misleading information to downstream agents and potentially cause harm. We present a pair of LLM-as-a-Judge metrics tailored for clinical conversations: Critical Medical Word Error (CMWE) capturing errors that alter the clinical meaning of the conversation by evaluating discrepancies within their surrounding conversational context, and Critical Medical Fact Error (CMFE) quantifying how these transcription discrepancies impact the user-facing take-home messages. The proposed metrics are adopted to evaluate Scribe Agent - an agentic ambient medical AI scribe system. Across 200 real-life doctor-patient medical dialogues, CMWE and CMFE not only successfully identify critical transcription errors and highlight the performance gap but also offer deeper insights for clinical decision-making. Beyond demonstrating promising results, we detail our design decisions and underlying experiments to highlight key limitations of alternatives and emphasize the need for understanding metric robustness, establishing a foundation for future fact-based LLM-as-a-Judge metric studies. 

---
# Efficient 3D Human Mesh Recovery via Shortcut Score-Guided Diffusion 

**Authors**: Mingkang Ma, Jianfu Zhang, Liqing Zhang, Yiyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12390)  

**Abstract**: Diffusion-based refinement improves monocular 3D human mesh recovery by fitting an initial body pose to observed keypoints, but repeated denoising can cost more time than the initial regression. We introduce FastScoreHMR, a step-size-conditioned denoiser for the inversion and sampling procedure used by ScoreHMR. A self-consistency objective relates one large denoising step to two smaller ones, and keypoint-guided refinement adjusts the pose using the observed image. On 3DPW, FastScoreHMR reduces refinement time from 50 to 2.5 ms per frame while increasing Procrustes-aligned mean per-joint position error from 51.1 to 51.4 mm. Including the HMR 2.0b initialization, the reported latency falls from approximately 75 to 27.5 ms per frame, a $2.7\times$ end-to-end speedup. Code is available at this https URL. 

---
# Forth-and-Back: Experiential Learning for Self-Evolving Agents through Back-Propagated Failure Attribution 

**Authors**: Jiaxi Li, Huaqin Zhao, Zhisheng Qi, Haowen Xu, Bing He, Zhongzhi Li, Ninghao Liu, Yu Wang, Jin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12383)  

**Abstract**: Self-evolving large language model (LLM) agents can improve across tasks by reusing lessons from past executions. Successful trajectories reveal reusable behaviors, while failures expose weaknesses in skills and action choices. However, existing approaches primarily distill successful trajectories or analyze failures holistically, without tracing errors to their root causes or examining how they propagate across execution steps, which limits targeted skill refinement and obtaining fine-grained failure experience. To address these limitations, we propose Forth-and-Back, an experiential learning framework for self-evolving agents. Forth-and-Back induces reusable skills from successful trajectories and traces failures backward through execution steps to identify their root causes. Then it uses these attributions to repair defective skills and distill failure experiences that guide future skill invocations and primitive actions. Over the strongest baselines, Forth-and-Back gains up to 10.3 percentage points in task success on WebArena-verified and 12.0 and 7.9 points in task and scenario completion on AppWorld. Backward stepwise tracing also leads to higher downstream success rates. The code is available at this https URL. 

---
# GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation 

**Authors**: Hao Zhou, Quanjun Zhang, Jingzhou Chen, Weifeng Sun, Liang Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12374)  

**Abstract**: Large language models (LLMs) have made substantial progress in general code generation, yet their code-generation capabilities in scientific domains, particularly on real-world geospatial tasks, remain insufficiently evaluated. To address this gap, we introduce GeoCodeBench, a real-world benchmark for geospatial code generation. It comprises 178 end-to-end tasks reconstructed from real open-source projects and covers four core categories of geospatial applications. Each task provides a natural-language specification, real geospatial input data, and a reproducible Docker environment, together with a dedicated evaluator for validating the results. Models must generate code that completes the full processing workflow and produces the required geospatial data products. We evaluate 11 state-of-the-art LLMs and two agent frameworks. Even the best-performing model-agent configuration achieves a correctness pass rate below 58%, revealing clear limitations of current code-generation systems on real-world geospatial tasks. GeoCodeBench provides a reproducible testbed for identifying these capability boundaries, and we hope it will advance the development of LLMs and agents for scientific code generation, particularly in the geospatial domain. 

---
# Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models 

**Authors**: Guanran Luo, Wentao Qiu, Zhongquan Jian, Meihong Wang, Qingqiang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12373)  

**Abstract**: Current research on uncertainty quantification (UQ) for large language models (LLMs) suffers from a pervasive evaluation fallacy: equating error-detection accuracy directly with practical utility in downstream systems. In fact, UQ is merely a trigger for subsequent action, not an end in itself; the ultimate goal of deploying UQ is to achieve substantive improvements in final outputs after intervention. Existing studies remain largely confined to static metrics such as error detection, evaluating UQ in isolation from downstream actions. To address this gap, we advocate situating UQ within a complete decision loop and re-evaluating its value from the perspective of intervention utility, measuring the net task gain produced from detection to action. We establish a unified orthogonal comparison protocol and propose a bounded balanced gain metric (S) to quantify intervention effectiveness fairly across varying baseline error rates. Furthermore, we introduce a lightweight, plug-and-play risk diagnosis module that identifies fine-grained input- and answer-side risks, translating high uncertainty into structured revision checklists. Experiments across six public benchmarks, five representative UQ estimators, and four generation models demonstrate that, compared with blind generic self-review, risk-guided revision increases average net gain by +12.6 points while substantially curbing over-correction on initially correct responses. Meanwhile, explicit guidance reduces revision output tokens by an average of 34.1% and generation latency by 30.8%, delivering 4.5 times to 7.4 times higher net gain per unit time across positive-gain models. 

---
# MaxSail: Navigating the Sea of Web Information with Agentic Search 

**Authors**: Mone Marina, Yuepeng Sheng, Yibo Liu, Tian Zhao, Xingye Chen, Xingran Zhao, Yongshun Zhang, Yizhang Chen, Yuwei Huang, Anxiang Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12367)  

**Abstract**: We present MaxSail, an agentic search system for sustained, evidence-grounded open-web research. MaxSail combines capability-oriented mid-training with post-training on challenging, verifiable tasks built through answer-first knowledge-graph construction and question auditing. Supervised fine-tuning (SFT) aligns tool-use trajectories, while reinforcement learning improves task resolution and efficiency. Controlled 9B SFT comparisons show that our data yields higher average success than both original and refined open-source alter- natives, while its longer training trajectories do not lead to more evaluation rounds. Our context-management method VeriMax guides inference-time exploration with answer verification. We evaluate 4B, 9B, and 35B-A3B models across search benchmarks. Under AVG@8 evaluation, the 35B-A3B model with VeriMax achieves 86.9% on BrowseComp, 90.7 F1 on DeepSearchQA, and 48.3% on held-out LoHoSearch. Multi-agent search further improves performance across multiple benchmarks. MaxSail also achieves the fewest tool-use rounds and highest tool-call compression ratio among the compared agents. Reinforcement learn- ing reduces both rounds and tool calls relative to SFT 

---
# Adaptive Traffic Signal Control at the Pingit Intersection: A Comparative Study of Deep Q-Network and Deep Deterministic Policy Gradient Methods 

**Authors**: Muchammad Daniyal Kautsar, Ridwan Akmal, William Hilmy Susatyo, Putu Annand Kurnia Iswari, Syukron Abu Ishaq Alfarozi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12362)  

**Abstract**: Urban traffic congestion is a common issue that leads to significant economic costs, increased air pollution, and a decline in overall quality of life. Traditional fixed-time traffic signal controllers are often incapable of responding to dynamic traffic flows, further contributing to congestion at key intersections. This paper addresses this challenge by investigating the fundamental policy trade-offs between value-based and policy-based deep reinforcement learning (DRL) at the notoriously congested Pingit Intersection in Yogyakarta, Indonesia. We compare two prominent algorithms: the discrete-action Deep Q-Network (DQN) and the continuous-control Deep Deterministic Policy Gradient (DDPG). A high-fidelity microscopic traffic simulation, calibrated against real-world data collected via CCTV and processed using a fine-tuned YOLOv8 model, serves as the training and evaluation environment. Our findings show that both DRL-based agents outperform the baseline system by a considerable margin, reducing peak-hour mean queue lengths by up to 21\%. The comparative analysis reveals a critical insight: while the DDPG agent excels at maximizing throughput on high-traffic roads, the DQN agent provides a more balanced performance, resulting in greater fairness across the intersection. This research demonstrates that the choice of DRL architecture is a crucial policy decision, quantifying the trade-off between maximizing throughput and ensuring system-wide fairness. 

---
# One Agent, Many Teams: Learning Pokémon VGC Doubles from Human Replays 

**Authors**: Xin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.12357)  

**Abstract**: Competitive Pokémon VGC (doubles) is a two-player, partially observable, simultaneous-move stochastic game in which each player also coordinates two units: each side brings four of six Pokémon, fields two, and picks a joint action for both every turn without seeing the opponent's. An irreversible bring-4/lead-2 preview precedes turn one, so good play depends on the matchup. Prior work established a specialist-generalist trade-off as the training team set grows. We train one policy for many teams by cloning a large human replay corpus and refining it with PPO on a small team pool, and ask which stage accounts for how well the agent plays a given team. The system combines a learned bring-4/lead-2 preview model, behavior cloning from human replays, and PPO against scripted opponents then a mixture that includes frozen self-play snapshots. We evaluate against poke-env's scripted players and in a small human playtest. We find that holding a team out of cloning barely changes how well the agent plays it, whereas the agent plays best on the teams PPO trained on. Teams as popular in the replays as those, but never seen by PPO, land between them and less popular teams. Some of that lead is from PPO, and the rest is from how often the teams appear in the replays. 

---
# Demand-Aware Visual-Token Transmission for Multi-User Wireless-Edge VLM Inference 

**Authors**: Na Yan, Yansha Deng, Robert Schober  

**Link**: [PDF](https://arxiv.org/pdf/2612.12334)  

**Abstract**: Wireless-edge vision-language model (VLM) inference enables resource-constrained user devices to access computation-intensive multimodal reasoning at edge servers, but transmitting dense visual tokens from multiple devices over a shared uplink creates a communication bottleneck under latency constraints. Existing visual-token reduction methods mainly optimize token selection for individual requests, but they do not address how limited wireless resources should be allocated according to the heterogeneous visual information demands of multiple concurrent VLM requests. To address this gap, we propose a query-conditioned demand-aware visual-token transmission framework for multi-user wireless-edge VLM inference. Our proposed framework uses a training-free query-conditioned visual demand estimator (Q-VDE) to estimate request-level visual-token demand before transmission, calibrates the estimated demand into target-dependent token requirements, allocates uplink bandwidth using Target-QoS-aware Resource Allocation (TQRA), and applies diversity-preserving relevance-guided token selection (DPRG-TS) within each allocated transmission budget. Experimental results show that Q-VDE captures request-level differences in visual-token demand, DPRG-TS reduces the token budget needed to reach a target accuracy, and TQRA substantially increases target-accuracy satisfaction under limited bandwidth. Compared with the best evaluated baseline, TQRA improves target satisfaction by 13 percentage points at 60~MHz and reduces the bandwidth required for 85\% target-accuracy satisfaction by approximately 46\%. 

---
# When "Agreed" Is Not Agreement: Semantic Option Value in LLM-Agent Negotiation 

**Authors**: Akash Bonagiri, Akanksha Bonagiri, Navtej Gundelli, Krishna Chaitanya Balusu, Setareh Rafatirad, Houman Homayoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12333)  

**Abstract**: An accepted clause can leave several executions available. If one party chooses the execution after learning a future state, that flexibility can have economic value. We study whether language-model agents select such clauses in a controlled negotiation benchmark. Semantic option value (SOV) measures the expected-utility advantage of state-dependent choice over the best fixed interpretation; mathematically, it is the expected value of perfect information for the clause's permitted executions. Our primary experiment crosses three proposer-payoff conditions with interpretation control and information timing in 4,800 self-play sessions across four model routes. The controls preserve statewise proposer payoff distributions and adaptive value while changing cross-state preference alignment, fixed-option values, and dominance structure. The broad-clause agreement three-way interaction is +10.50 percentage points (95% game-cluster bootstrap interval [3.75,17.38]), with substantial model heterogeneity. This interaction does not establish a positive high-versus-zero contrast in the target cell or isolate scalar SOV. Secondary interactions include lower responder utility, but intervals for overall agreement, proposer utility, and welfare include zero. A complementary benchmark supplies proposal-stage evidence; cross-play tests a separate generalization comparison. Interpretation commit-and-reveal binds broad wording to a shared execution before state disclosure, eliminating the adaptive option within the represented ontology. 

---
# A Seed Agent That Improves Its Own State: Guidance and Invention Across Seven Areas, with a Ten-Seed Replication and Preregistered Ablations 

**Authors**: Maureese Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.12330)  

**Abstract**: This paper studies a narrow form of self-improvement: can one persistent agent improve the state on which a fixed learning procedure operates (its experience, the models that guide its search, and its primitives) and carry that state across settings with different structure? The agent solves rule-inference tasks by searching a catalog under a scan budget; learned search guidance addresses candidates outside the budget, and invention of primitives addresses rules it cannot express. A change is kept only when a paired interval on held-out worlds is above zero, and a change to shared primitives must also leave other settings within a tolerance. The final protocol (v11.1) was frozen with file hashes, pre-stated gates and a committed forecast, and run on ten sealed random seeds over seven areas in two task forms. On held-out draws never used for acceptance, every area and pool rose on every seed (area medians +32% to +431%); nine of ten seeds passed all four gates. Preregistered ablations show that without learned guidance the agent reached 2% of the full agent's growth and without invention 64%, both intervals below zero. The acceptance test did not earn its cost in growth: keeping every proposal grew as much, and spending the test's scans on more experience grew more, by 0.111 [0.042, 0.190]; the claim that the test drives growth is withdrawn. What it bought was fewer harmful changes: 10 of 117 kept changes lowered their own area, against 58 of 210 and 42 of 194 under cheaper rules. A start with nothing withheld reaches about a third of the full agent's growth. The agent may also change six settings of its own improver; nine seeds adopted 13 such changes, twelve from tests in which the change altered no outcome. The paper ends with a table of supported, withdrawn and unshown claims, and the limitations found by an audit of its own repository. 

---
# EconSecBench: Benchmarking the Economic Security of LLM Agents 

**Authors**: Samuele Marro, Vittorio Rivabella, Marcello Politi, Samir Salman, Davide Crapis, Federico Bianchi, Philip Torr  

**Link**: [PDF](https://arxiv.org/pdf/2612.12320)  

**Abstract**: Agents entrusted with managing business operations are expected to act in the best interests of their companies. Even simple uses of agent capabilities, such as making a purchase, issuing a refund, or making changes to a contract, may have monetary consequences in case of mistakes or manipulation. We introduce EconSecBench, a benchmark of 48 scenarios to test the ability of LLM-based agents to complete economically consequential business requests, both benign and adversarial. We conduct an extensive empirical study evaluating 10 different language models across all scenarios and settings (for a total of 2,880 agent-environment episodes). We find that all ten models incur losses when subject to adversarial business interactions, with loss rates ranging from 5.6% to 74.3%, while nine models incur economic loss even in genuine settings. Together, our results highlight the importance of studying the economic security of business agents as a distinct challenge, involving both failure to successfully accomplish business tasks and falling victim to adversarial business interactions. 

---
# Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift 

**Authors**: Michael Hardy, Anka Reuel, Jodi M. Casabianca, Hansol Lee, Benjamin Domingue, Sanmi Koyejo, Mykel Kochenderfer  

**Link**: [PDF](https://arxiv.org/pdf/2612.12308)  

**Abstract**: AI evaluations increasingly inform model comparisons, deployment decisions, and governance, yet their scores are often interpreted without establishing how reliably they support those conclusions. We formulate evaluation reliability as a measurement problem and use Generalizability Theory to decompose variation into model signal and measurement error. We provide tooling to distinguish reliability for model comparisons from dependability of absolute performance on new, similar tasks, allowing practitioners to assess whether an evaluation can support an intended conclusion, how many tasks are needed, and whether additional effort should go toward more tasks, repeated runs, improved judging, or other evaluation conditions. Across 127 benchmarks, we find that reliability varies substantially with evaluation design and model population. In particular, reliability frequently declines as models improve and top-performing systems become more similar: among benchmarks with sufficient models, only 44% achieve $G\geq0.9$ for comparisons among the top ten models. We also show that reliable aggregate rankings can provide much weaker evidence about performance over small numbers of future, similar tasks. Finally, we derive a signal-informed item selector for the many-item, few-model regime common in AI evaluation. When selecting only 10% of benchmark items using weaker models and applying them to stronger ones, it improves relative reliability over random selection in 46 of 51 settings, showing how evaluation cost can be reduced while preserving more reliable model comparisons. 

---
# Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict 

**Authors**: Xingming Li, Xixiang He, Qiyao Sun, Ao Cheng, Xuanyu Ji, Qingyong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12306)  

**Abstract**: Explicit reasoning improves performance on complex tasks by allocating additional computation before answering. Whether these gains extend to multimodal knowledge conflict remains unclear, because visual evidence, textual context, and parametric priors may support different answers. Existing evaluations mostly cover one source pair or a fixed direction, making it difficult to distinguish source-dependent response patterns from correctness. We introduce KC-Triad, a benchmark covering all pairwise conflicts among these sources in both directions, to examine how explicit reasoning changes final decisions and the underlying process. Across models, explicit reasoning does not consistently improve conflict resolution: responses shift toward parametric priors and generally toward textual context in their respective conflicts with visual evidence, improving accuracy in some directions and reducing it in others. Process analysis reveals a binding-selection gap: models increasingly identify which answer each source supports, yet this does not reliably guide the final choice. As answer generation increasingly depends on the accumulated reasoning trace, we introduce Task Conditioned Reasoning Routing (TCRR), which reweights attention over the completed trace using task attention ratios without additional training. TCRR improves accuracy in 11 of 12 model-configuration settings, with mean gains of 4.06 and 6.91 percentage points, showing that task-conditioned reweighting of a fixed trace can improve conflict resolution. 

---
# Behavior-Informed Student Modeling in Programming Practice 

**Authors**: Griffin Pitts, Arjun Mamidala, Aum Pandya, Bita Akram  

**Link**: [PDF](https://arxiv.org/pdf/2612.12297)  

**Abstract**: Knowledge tracing typically models student learning from sequences of problems and correctness outcomes. In programming practice, these interaction sequences can be supplemented with behavioral information such as submission timing and compile errors. We investigate whether incorporating behavioral information can improve Deep Knowledge Tracing (DKT) models. We compare two representations of programming behavior: Attempt-Level Signals, which summarize students' progress on the current problem and recent activity, and Sequential Behavior Patterns, which capture recurring within-problem behaviors across multiple submissions. Using data from 912 CS1 students across two semesters, we evaluate how each representation affects DKT performance. Attempt-Level Signals produced the largest improvement in next-attempt prediction and generalized across semesters. Sequential Behavior Patterns produced smaller overall gains but were more informative for predicting students' first compilable problem submission, while Attempt-Level Signals were more useful for subsequent submissions. These findings suggest that behavioral representations are useful at distinct points in students' problem-solving, motivating further study of behavioral signals for modeling and support. 

---
# Stress-Testing Plato's Key Across Training Corpora 

**Authors**: Maxwell Fung, Arman Omidvar  

**Link**: [PDF](https://arxiv.org/pdf/2612.12233)  

**Abstract**: The Plato's Key finding supports the Platonic Representation Hypothesis by showing that factual representations can be transferred between language models with a single affine transformation, indicating that different language models converge on similar structures to represent concepts. A counterhypothesis is that this apparent convergence is primarily an artifact of overlapping or structurally similar pretraining data used on architecturally similar models. We test this by transferring embeddings between monolingual models primarily trained on completely different languages. We compare four LLMs models in total, three English (HPLT English, GPT-Neo and Phi-2) and HPLT Korean. On 1,200 subject-disjoint factual swaps, transfer between HPLT English to HPLT Korean reaches 37.9% and 34.6% in the reverse direction, outperforming the respective random chance baseline of 4.7% and 2.9%. This shows that LLMs can learn similar, transferable factual representations even when training sources completely differ in content and structure. However, transfer between two English-trained models still achieved higher accuracy than cross-language transfer. Relative to English-to-English transfer between HPLT English and Phi-2, transfer accuracy was 16.0 percentage points lower when HPLT Korean was paired with HPLT English and 17.8 percentage points lower when it was paired with Phi-2. A linear centered kernel alignment (CKA) analysis also showed that the English models' internal representations are more similar to one another than to HPLT Korean's. The high representational similarity between the English models, and consistent gaps with the HPLT Korean model could point to higher training data overlap between the English models, or a consistent structural gap between English and Korean. 

---
# This Person Does Not Exist: Synthetic-Subject Augmentation for Cross-Subject EEG Decoding 

**Authors**: Philippe Forest, Giulia Lioi, Mai Pham Quyen, Adrien Merlini, Javen Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12179)  

**Abstract**: Models trained for EEG-to-image decoding typically lose about half of their accuracy when they are evaluated on subjects they were not trained on. In this work, we look inside one such decoder, ATM, in order to understand how it relies on subject identity while processing signals from different subjects. To do so, we split each trial into the subject's mean event-related potential (ERP) over all images and an image-dependent residual, and show that ATM reads image content conditionally on this mean ERP. We use activation patching to trace this conditioning through electrode attention and feed-forward gates, which we find to be largely private to each training subject. Because of this, the mean ERP of a new subject finds no matching set of gates, which in turn generates a mean displacement of the embeddings that drives most of the accuracy loss on new subjects. Building on this diagnosis, we introduce SESAME (SynthEtic-Subject Augmentation with Mean ERPs), a new method of data augmentation that simulates training on synthetic subjects, making the model more resistant to test trials with unknown mean ERP. Without any data from the test subject, SESAME raises leave-one-subject-out top-1 accuracy on THINGS-EEG2 from 35.3% to 54.0%, 17 points above the best published inductive method. 

---
# BLADE: Block-Level Adaptive Mask Discovery with Error Compensation 

**Authors**: Mohammad Mozaffari, Mahyar Najibi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12170)  

**Abstract**: N:M sparsity is the pattern hardware accelerates, but selecting its masks well is either cheap or good, not both: one-shot pruners leave a large quality gap to end-to-end learned masks, while the learned reference, MaskLLM, needs over a thousand GPU-hours and hundreds of gigabytes of GPU memory at 2:4, and runs out of memory beyond it. We present BLADE (Block-Level Adaptive mask Discovery with Error compensation), which reaches learned-mask quality at a small fraction of end-to-end cost by recasting whole-model N:M compression as a sequence of block-local solves: each block takes its inputs from the already-compressed stream and trains against the dense model's outputs, so upstream error is absorbed rather than compounded, and each solve runs a differentiable Gumbel-softmax search over the block's per-group keep-patterns, then re-optimizes the surviving weights under the frozen mask. Block-local mask learning sees a gradient that vanishes as the relaxation hardens; with a fair per-optimizer search, only the sign-based Lion transfers, carrying one mask-stage configuration per pattern, tuned on a single block of the smallest model, unchanged across blocks and models. Against one-shot and learned baselines on three non-reasoning models, BLADE-Full matches MaskLLM's 2:4 downstream accuracy with about 26x less GPU memory and 49x fewer GPU-hours on a single GPU, and at 4:8, where no end-to-end learned masks exist, it attains the best downstream accuracy on every model, 2.0% to 3.5% points above the strongest baseline, its 4:8 models surpassing MaskLLM's 2:4 accuracy. On three reasoning models from 0.6B to 20B parameters, with their MLP projections pruned at 4:8, BLADE-Full retains 78%, 85%, and 92% of dense thinking-mode accuracy, against 59%, 81%, and 88% for the strongest one-shot baseline. At the stricter 2:4 pattern, it matches or exceeds that baseline's 4:8 accuracy on all three. 

---
# Content Clipping: Stabilizing Language-Model Training at the Data Source 

**Authors**: Darsh J Shah, Tagyoung Chung  

**Link**: [PDF](https://arxiv.org/pdf/2612.12169)  

**Abstract**: We propose content clipping, an approach to localize and correct training instability owing to data quality. The key idea is to explicitly address the relationship between model's training dynamics and corresponding data. This relationship, expressed by out-of-distribution gradient-norm spikes, determines which training examples to diagnose and then rewrite or filter. The diagnosis is performed by self-agents without human annotation, which distil systematic data-quality issues from the batches behind unstable steps into a judge. Experimental results on supervised fine-tuning and reinforcement learning demonstrate that our approach consistently stabilizes training and improves downstream performance, including a 22.6% gain on AIME 2025, and robustly handles policy collapse during reinforcement learning. 

---
# When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents 

**Authors**: Kejing Xia, Zhenbang Du, Shenglong Yao, Lucheng Fu, Hui Shen, Xutao Ma, Lixuan Wei, Mingzhe Li, Xiangchi Yuan, Dachuan Shi, Qirui Jin, B. Aditya Prakash, Wenke Lee, Renqian Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12163)  

**Abstract**: Computer-use agents (CUAs) often execute one GUI operation per model call, repeatedly processing a new screenshot and a growing interaction history. However, a single observation can suffice to plan several consecutive operations. For example, an agent can click a visible search field, type a known query, and press Enter in a single response without observing again. An agent must therefore decide when it can continue acting and when it needs to look again, a decision we formulate as learning observation boundaries. Existing training GUI trajectories do not indicate which operations can be grouped, and simply merging adjacent steps may force the agent to act before receiving the feedback it needs. To address this, we introduce BoundaryTrace, which converts single-operation demonstrations into multi-operation supervision, using step-traced evidence to identify which operations can be grouped without a new observation and recording why each chunk ends. The target model rewrites these chunks in its own style and is fine-tuned on the rewrites to learn when to observe again. We then refine this policy through cost-aware reinforcement learning in interactive rollouts, with a reward that encourages fewer model calls while charging for every tool dispatch. On OSWorld, the resulting LookAgain-CUA raises strict task success over the base model from 48.2\% to 55.0\% while making 31\% fewer model calls at 46\% lower inference cost. 

---
# Decision Models Are Fast but Lenient Judges 

**Authors**: Soham Dan, Yuan, Daniel Yue Zhang, Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12159)  

**Abstract**: Decision models combine fast predictions with strong classification performance, making them attractive as automated judges of model responses. We investigate whether their ability to select correct answers translates into reliable response verification. Across mathematics, reading comprehension, and symbolic reasoning tasks, we compare model performance in selecting correct answers from multiple-choice options with judging candidate responses to the same questions. We find that decision models frequently accept incorrect responses, even on questions they answer correctly in a multiple-choice setting. On a subset of 97 questions answered correctly by all six closed-model settings, Jev rejects only 63.4% of incorrect responses, compared with 93.7% for gpt-6-luna with reasoning enabled. Across all judging items, Jev achieves balanced accuracy comparable to gpt-6-luna without reasoning. Through ablations, we show that rewording the judging prompt, presenting answer choices, and removing reasoning steps from candidate responses do not substantially improve judging performance, whereas providing a trusted reference answer substantially improves it. Increasing the acceptance threshold reduces false acceptances but does not close the performance gap with the reasoning-enabled model. A comparison between an open-weight decision model, Kev, and its underlying general-purpose model, Qwen, reveals that improved discrimination between correct and incorrect responses can coexist with more lenient default verdicts. Our findings demonstrate that strong classification performance alone does not establish reliable response verification. The suitability of decision models as automated judges should be evaluated directly, considering both their ability to discriminate between correct and incorrect responses and their decision criteria at operating points appropriate for the intended application. 

---
# The MIT AI Systems Dataset: Environmental, Compute, and Workload Traces 

**Authors**: Piotr Luszczek, Daniel J. Burrill, William Bergeron, Vijay Gadepally, Matthew Hubbell, LaToya Anderson, William Arcand, David Bestor, Alexander Bonn, Chansup Byun, Michael Houle, Michael Jones, Peter Michaleas, Julia Mullen, Andrew Prout, Albert Reuther, Antonio Rosa, Charles Yee, Jeremy Kepner  

**Link**: [PDF](https://arxiv.org/pdf/2612.12118)  

**Abstract**: Improving AI systems efficiency is a critical need driven by the increasing scale of these investments. Open data sets detailing the operations of AI systems can enable significant innovations in AI system efficiency. To serve this goal, we present an environmental, compute, and workload dataset from a multi-month data collection campaign in a supercomputing facility. The data sources included both system-level software probes and hardware readouts through kernel drivers. We also provide the time series from the facility management units responsible for air cooling and power delivery. The dataset boasts a variety of access methods and sampling rates, and the provided collection of time series was curated over the entire collection period and have been appropriately cross-correlated, synchronized and filtered for accurate temporal alignment and availability of relevant readings. This provides a unique opportunity to look into the details of operations of a contemporary datacenter and it enables reliable downstream analytics of the produced data. Anonymization processes were applied uniformly so as to retain the crucial spatial and temporal information equivalent to the original data thus enabling precise pin-pointing of individual values to the unique hardware piece that produced it regardless of whether they were the compute units such as GPUs or the operation services or the facility equipment. The data usage agreement requires the recipients to agree to not attempt to deanonymize the data. 

---
# A Write-Path Reconciliation Leak in Shared Agent Memory 

**Authors**: Fei Wang, Nizar Kadri  

**Link**: [PDF](https://arxiv.org/pdf/2612.12108)  

**Abstract**: Modern agent frameworks let the model maintain its own memory: on each write, an extractor LLM reconciles the new message against retrieved memories. We show that this write path is an access-control boundary that read-side isolation does not cover. We configure Mem0 2.2.1 as one shared pool with per-user read gating (our construction: we omit Mem0's native per-user id, as its documented shared-namespace mode does). A co-tenant who only writes and reads its own records can then recover other users' private values: a wrong guess about a victim makes the extractor retrieve the victim's record without a read-permission check and reflect its true value into a record the attacker owns. On the real library this happens in $252/270$ wrong-guess writes ($30/30$ targets), provided the victim's stored memory names them. Whether the extractor narrates the retrieved value depends on the model, not its vendor: on the real library Claude Haiku and a current DeepSeek model each leak $252/270$ while gpt-4o-mini leaks $0/270$, and in our re-implementation seven of ten extractors stay at or below $0.06$; yet an explicit reconcile cue written into the attacker's own message makes six of the nine we tested leak at $0.87$--$1.00$. Ablating Mem0's prompt rules isolates no single cause, and the attacker can supply the cue itself; the flaw is architectural. Owner-scoping the extractor's context closes the value leak by construction (the victim's record never reaches the extractor) while preserving legitimate change-tracking. 

---
# DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs 

**Authors**: Hannah Sansford, Peter A. Devine, Nick Ryan, Ben Sirb, Alex Chiocchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12067)  

**Abstract**: Many enterprise workflows apply the same procedure at scale, and at each juncture within a procedure, decisions are made about which path to follow. Large language model (LLM) agents generate text at every step, which can be costly, and recent methods that provide procedural guidance to the model increase cost further. Moreover, this guidance-based approach does not ensure that procedural steps are enforced. We introduce DeciderGraph, a framework which executes a given procedural graph with a small decision model. The graph determines which actions are permitted, and the model acts as a classifier, choosing from the options specified for each question. Across two benchmarks, generative LLM baselines incur 9--170 times the inference cost per correct answer of DeciderGraph with the 9B-parameter Elephant-1. Additionally, we demonstrate that, depending on the workflow, LoRA adaptation of the decision model or selective escalation to a reasoning model can increase accuracy further, while keeping cost down. 

---
# Faithful Reconstruction of Spectral Line Features in Neural Codecs for Astronomical Foundation Models 

**Authors**: Anagh Pandya, Anirban Samaddar, Aidan Simpson, Zhongyuan Zhang, Alexander P. Ji, Michael Maire, Aggelos K. Katsaggelos, Sandeep Madireddy, Aleksandra Ćiprijanović  

**Link**: [PDF](https://arxiv.org/pdf/2612.12055)  

**Abstract**: Autoencoders that compress astronomical spectra into compact latent tokens are a key building block for multimodal foundation models. Still, standard reconstruction objectives tend to smooth over the narrow emission lines that carry most of the information about the underlying physics. In this study, we show that quantization in state-of-the-art convolutional spectrum autoencoders worsens emission line reconstruction. We propose architectures trained with an inverse-variance-weighted Gaussian likelihood that respects flux noise and masks, augmented with two line-targeting terms --- an unsupervised peak and a supervised line loss---that explicitly penalize errors at emission lines. Using Sloan Digital Sky Survey (SDSS) spectra, we evaluate our approach for emission-line reconstruction and downstream galaxy property prediction. We demonstrate that our approach significantly improves performance with fewer training steps in line reconstruction (up to $\sim 73\%$) and downstream property prediction tasks over the state-of-the-art baseline. Furthermore, adding interpretability, we show that our model contains emission line signatures in the latent space. 

---
# HybridSR: Efficiently Guiding Search-based Symbolic Regression 

**Authors**: Henrik Voigt, Maurice Wenig, Michael Habeck, Joachim Giesen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12051)  

**Abstract**: Symbolic regression aims to discover mathematical equations from data. While numerous search strategies exist, none is best on every task. Prior attempts to combine strategies rely on rigid, statically configured pipelines. Conversely, recent LLM approaches predominantly generate equations directly. This is computationally expensive and risks recalling memorized formulas rather than discovering them from data. We present HybridSR, a framework that decouples candidate equation search from search orchestration. HybridSR integrates six complementary search strategies, two of them introduced in this work, coupled through a shared archive of equations. It can be deployed as static portfolios, pipelines, or under an adaptive LLM orchestrator. The orchestrator dynamically decides which strategy to run, for what duration, and from which candidate equations to start. Because the search strategies handle the heavy lifting, orchestration remains lightweight. On SRBench and LLM-SRBench, combining search strategies improves recovery by up to 18.6 percentage points over the strongest individual search strategy. While the optimal static combination differs from task to task and is unknowable a priori, our orchestrator matches the best combination performance dynamically. HybridSR recovers 91.3% of the SRBench and 73.6% of the LLM-SRBench tasks. It needs no search over configurations and costs only 0.05-0.08 USD per task. 

---
# From Chatbots to Traffic Controllers: The Evolution of Large Language Models in Transportation Systems Management and Operations 

**Authors**: Iman Reihanian, Yunfei Hou, Guoyuan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12036)  

**Abstract**: Large language models are entering transportation along a trajectory from human-facing interfaces toward operational decision support - a shift that changes the safety, latency, and governance requirements at each step. This narrative review deliberately re-centers the LLM-in-transportation conversation from the autonomous-vehicle research agenda onto the infrastructure-operator perspective: traffic-management workflows, signal operations, incident management, and freeway operations where public-sector accountability and fail-safe defaults - not vehicle perception or control - are the binding constraints.
We propose a three-role taxonomy - Chatbot, Predictor, and Controller - organized by depth of operational coupling rather than by task domain, and argue that each role is governed by a distinct safety doctrine (epistemic, calibration, and operational safety, respectively) requiring different verification approaches. Across 66 reviewed studies, three structural tensions recur: probabilistic text generation against hard safety constraints; attention-based architectures against spatiotemporal physics; and benchmark accuracy against operational utility. Only two of the reviewed works report real-world deployment or operational case-study evidence (vs. purely simulation or benchmark settings). This evidence base motivates a calibrated readiness assessment by role: the Chatbot role is deployable now under epistemic-safety guardrails; the Controller role belongs in constrained pilot mode with operator-in-the-loop oversight; the Predictor role most needs continued methodological maturation before deployment. We close with an operationalized safety-doctrine framework, an evidence-gap audit, and a research agenda for deployable TSMO systems. 

---
# Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone 

**Authors**: Mauricio Gonzalez-Soto  

**Link**: [PDF](https://arxiv.org/pdf/2612.12016)  

**Abstract**: When an agent acts, we normally take it to be doing something to the world rather than observing it. Reinforcement learning inherits this way of speaking and routinely reads the transition kernel \(P(s'\mid s,a)\) as a description of what the action produces. This reading is harmless when it is stipulated as part of the model, but it becomes a substantive claim when it is inferred from data. An offline agent never intervenes while it learns, and in the large-sample limit the one-step content of its log is an observational kernel \(P_{\mathrm{obs}}(s',a\mid s)\); we ask whether this kernel determines the interventional law \(P(s'\mid \doop(a),s)\). We first give two finite causal graphical models that induce the same observational kernel but disagree under intervention: in one the logged action causes the next state; in the other a latent variable drives both, and the action does nothing. We then show that the same ambiguity arises for every observational kernel, and that a two-step version, in which the confounder is affected by the earlier action, does not repair it. Confounding of this kind is standard in causal inference; our concern is what it implies for offline agency. We separate execution, the capacity to set the action variable, from warrant, evidence that settles at least one comparison between the consequences of the available actions. A deployed offline agent satisfies the first condition but not the second: its log cannot establish that its actions differ in their causal consequences, that they are equivalent, or that one is better. 

---
# Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image 

**Authors**: Bhrij Patel, Soumya Suvra Ghosal, Ramasuri Narayanam, Ananya Sai, Soumyabrata Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.12011)  

**Abstract**: We propose Hierarchical Capability Diagnosis (HCD), a novel exploration strategy for diagnosing the visual question answering (VQA) capabilities of multimodal large language models (MLLMs). Given an image and a target MLLM, and with no labeled data, practitioners need to know which questions a target model answers reliably, which only sometimes, and which never. We formalize this problem as capability--reward discovery. It differs from failure discovery, which searches for questions the target gets wrong at one fixed cutoff, by seeking diverse capabilities at every reward level, so the findings do not depend on a chosen threshold. To measure it, we introduce the Reward-Integrated Vendi Score (RIVS), which scores the diversity of the capabilities in the questions found within reward windows, integrated over the whole reward range. To maximize RIVS, HCD grows a tree of capabilities, i.e., the skills a question requires such as counting or reading small text, and uses the target's rewards (how often it answers correctly) to decide which capability to explore next. Under an equal token budget, we compare HCD with baselines that use prompt optimization, embedding-based, and flat capability structure baselines. Across 10 datasets and three target MLLMs (Qwen-3.5-4B and InternVL3-1B, InternVL3-2B), HCD consistently achieves greater RIVS over baseline strategies, avoiding capability mode collapse in generated questions. 

---
# Laminar: Querying Biology at Any Scale with Tissue Embedding Fields 

**Authors**: Elyas Heidari, Mohammad Tinati, Darui Jin, Vahid Balazadeh-Meresht, Domenico Calafato, Oliver Stegle, Moritz Gerstung  

**Link**: [PDF](https://arxiv.org/pdf/2612.12003)  

**Abstract**: Biology is organized at nested spatial scales, from molecules to cells to multicellular neighborhoods. Imaging-based spatial transcriptomics (iST) captures all these scales in a single experiment, measuring up to billions of transcripts, each with its gene identity and sub-micrometer position. Existing foundation models typically pool transcripts into predefined units before learning, tying the representation to the scale of those units and obscuring the molecular organization within them. We introduce tissue embedding fields, which encode local and broader tissue context in a unit vector at each measured transcript. A region of any size or shape is represented by summing and normalizing the vectors of its transcripts. The tissue is therefore encoded once, and the spatial unit of analysis is chosen at query time. To compute such fields at billion-transcript scale, we introduce Laminar, a local-to-global encoder whose interaction cost grows linearly with transcript count. Self-supervised training combines multi-scale joint-embedding prediction with a second objective that predicts relative transcript abundances. We pretrain Laminar on 22.2 billion transcripts from 632 public iST sections (96.8 million cells). We evaluate the frozen encoder alongside 14 other methods on seven transfer tasks spanning cell, multicellular and tissue-core scales. Tissue embedding fields learned with attention blocks from three other spatial Transformer architectures are each rated above every published method by Elo, and Laminar is rated highest. Models pretrained on cells or cell neighborhoods typically perform best at their own scale, and each ranks 12th or lower on at least one task. Laminar has the best mean rank and is the only method in the top three on all seven. Code: this https URL Weights: this https URL Website: this https URL 

---
# AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation 

**Authors**: Olawale Salaudeen, Florian E. Dorner, Tom Sühr, Sang Truong, Haoran Zhang, Patrick G. Bissett, James Fox, Marzyeh Ghassemi, Tom Hartvigsen, Peter Hase, Augustin Kelava, Suhas Mahesh, Margaret Mitchell, Jamelle Watson-Daniels, Sanmi Koyejo, Angelina Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11986)  

**Abstract**: Thousands of benchmarks are used to evaluate AI systems and support consequential claims about capabilities and risks. Yet these capabilities and risks are often constructs (i.e., abstract concepts inferred from observable evidence), rather than well-specified criteria (i.e., explicit standards against which behavior and performance can be assessed). The validity of such claims relies on assumptions about relationships among constructs, their behavioral indicators, and their measurement instruments. However, these assumptions remain largely implicit in AI evaluation. Consequently, we introduce AI Construct Lexis, a versioned, interactive network that organizes definitions and over 5,800 relationships among 977 constructs, 830 behavioral indicators, and 1,694 measurement instruments, as claimed in over 8,000 published papers on large language models. The Lexis also summarizes agreements and disagreements in current practice. It provides tools to examine what instruments are claimed to measure, compare their overlap and specificity, check whether proposed construct-instrument relationships appear in the literature, and derive hypotheses for confirmatory analysis. By making the field's assumptions explicit, the Lexis enables benchmark developers to compare what their instruments are claimed to measure against existing instruments and construct definitions, researchers to empirically test measurement hypotheses, and decision-makers to scrutinize claims about AI capabilities and risks. It is a critical resource for a more rigorous and cumulative science of AI evaluation. 

---
# Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs 

**Authors**: Hansika Aredla, Shoaib Sadiq Salehmohamed, Jinal Prashant Thakkar, Shaik Mohammed Omar, Naveen Bera, Pulijala Sai Nikhila, Kondaguduru Abhiram, Shaik Gayaz Ali, Shalmali Ayachit  

**Link**: [PDF](https://arxiv.org/pdf/2612.11983)  

**Abstract**: Large language models (LLMs) can produce fluent answers that are factually unsupported, creating safety and reliability risks in scientific, educational, and decision-support settings. Existing hallucination detectors often depend on retrieval, repeated sampling, or external verification, increasing latency and deployment complexity. This paper tests whether factuality-relevant signals are already encoded in internal activations and can be read out with lightweight methods. We present a three-pillar multi-faceted empirical investigation --- predictive probing, exploratory neuron intervention analysis, and representational geometry --- using LLaMA-2-7B as a shared backbone across all three pillars. The predictive pillar trains compact MLP probes on final-layer summary features from LLaMA-2-7B (primary) and Qwen2.5-7B (secondary) on a combined 2,317-sample QA corpus. The LLaMA-2-7B detector reaches AUROC 0.8462 $\pm$ 0.0082 (5-seed mean $\pm$ std) under semantic-similarity pseudo-labels and retains AUROC 0.7731 on a held-out TruthfulQA native-label test split (full-subset pseudo-to-native gap 0.07), suggesting factuality-related signal beyond the single-reference pseudo-labeling oracle. The intervention pillar applies targeted LLaMA-2-7B neuron ablations, yielding exploratory evidence for depth-nonuniform ablation sensitivity concentrated at early and final layers. The geometric pillar finds a statistically above-chance but weak-to-moderate directional structure in LLaMA-2-7B final-layer embeddings (AUROC 0.624 $\pm$ 0.032, permutation $p < 0.001$). Because all three pillars share LLaMA-2-7B, the observed cross-pillar alignment constitutes same-model convergent evidence under related but non-identical operationalizations, though dataset and label differences prevent a fully mechanistic interpretation. 

---
# One Touch, Two Futures: Counterfactual Evaluation and Calibration for Contact World Models 

**Authors**: Biswa Sengupta, Jinhua Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11970)  

**Abstract**: A contact world model can predict each action's outcomes and still give a touch too much weight when forecasting an untried action. SWAP (Shared World, Alternate Patch) tests that update using one observed touch and two replays of the same target action. Sharing or redrawing the local friction field at fixed bulk mechanics isolates local evidence while preserving action marginals. The paired score measures squared update error relative to its oracle. Lean verifies the population target and relates the score gap to fit variance and commitment regret. On registered ManiSkill holdouts, state and frozen V-JEPA~2.1 readouts detected local evidence and overstated its size. On fresh groups the factorized model still overshot, and adding the paired loss gave no clear improvement. Fitting the observation likelihood and gating the update by geometry each reduced update size and improved matched scores against their respective controls on all fresh splits. Recovery on the short-field shift remained poor. In live control, using the touch improved reward at fixed probe cost. Carrying beliefs helped with a simulator-supervised mechanics prior, while the joint model's learned bulk belief barely changed across contacts. These results show why contact world models need separate tests of update calibration and persistent beliefs. 

---
# Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents 

**Authors**: Nathan Sekar, João Aires de Matos, Michael Vandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11965)  

**Abstract**: Mortgage processing agents must gather evidence from many documents, resolve conflicts, apply program rules, and justify a credit decision. Existing evaluations test isolated extraction or question answering, not this workflow. Mortgage-Bench is a synthetic benchmark of 150 cases across FHA, VA, USDA, jumbo, and DSCR loans at three difficulty levels. The agent completes and cites an application, reconciles conflicts, flags risks, assesses readiness, and recommends Approve, Suspend, or Deny. Six weighted components give a score from 0 to 1; a wrong decision caps the score at 0.50, and a case passes at 0.80. With three tries per case and the standard prompt, which states few of the synthetic program thresholds that set the gold decisions and asks agents to prefer Suspend, Claude Sonnet 5.5 and GPT-5.6 Luna passed about 38% of attempts and Gemini 3.8 Flash passed none. A document heuristic with no language model, which applies those thresholds, chose the right decision in 97 of 150 cases, more than any model under that prompt, yet passed none. With the thresholds and decision policy in the prompt, Sonnet 5.5 and Luna passed 74.7% and 70.7% of attempts and chose the right decision in 87-88%, above the heuristic; Gemini 3.8 Flash reached 91% decision accuracy but still passed none. In every run, agents were better at extraction and citation than at readiness. We report pass rate and decision accuracy as the primary metrics. 

---
# Debugging Tools for Reward Misalignment 

**Authors**: Stephane Hatgis-Kessell, Serena Booth, W. Bradley Knox, Emma Brunskill  

**Link**: [PDF](https://arxiv.org/pdf/2612.11961)  

**Abstract**: Training a reinforcement learning (RL) agent with a misspecified reward function can induce undesirable behavior, and writing a reward function that fully captures a designer's true objectives is difficult. In a survey of 38 RL practitioners, we find that reward design remains largely manual: respondents used no LM tool for 63% of the tasks they described, most often because they preferred to retain control, yet for only 10% of tasks did they believe no meaningfully better reward function existed. Motivated by these results, we propose discordance-based reward debuggers: tools that take a candidate reward function and the environment source code as input and output hypotheses of potential reward misspecification. The hypotheses take the form of comparisons in which the candidate reward function assigns higher return to one option but the reward designer is hypothesized to prefer the other. We propose two reward debuggers built around agentic coding tools. Both uncover previously documented and novel reward misspecifications in 6 popular RL environments, and additionally uncover a reward misspecification in ExploitGym that may have later been exploited in the wild by OpenAI agents. In a human study, crowdworkers agree with the hypotheses of reward misspecification output by both reward debuggers more often than with comparisons sampled by two standard baselines. Broadly, we advocate for building alignment tools that support manual objective design, and release our reward debuggers as a step in that direction. 

---
# NeuralOS: Exact Removal of Weight Programs by Deterministic Replay 

**Authors**: Adeyinka P. Adedigba, Daison Darlan, Zikun Guo, Rammohan Mallipeddi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11933)  

**Abstract**: Weight-space programming instills a capability in a trained network by executing a \emph{weight program} that reads the current weights and returns an update to the weights. Once several programs are installed, removing an earlier one becomes ill-defined: later updates were computed from weights that the removed program had edited, so subtracting its update leaves \emph{stale} successors. We present NeuralOS, a runtime that treats a trained network as a machine hosting weight programs. NeuralOS maintains an installation log of raw updates, materializes parameters from that log, allocates function-preserving free units, enforces ownership-based admission policies, and removes a program by \emph{deterministic prefix replay}: it restores the unaffected prefix and resubmits every surviving request. We define a removal to be correct when it yields the state that a fresh installation of the surviving requests would produce, and prove that replay reproduces this state exactly (weights, ownership map, and admission decisions). Empirically, replay matched an independent fresh installation in all 23 lifecycle removals on a vision transformer and all 60 two-program removals on a vision transformer and a residual network, whereas simply dropping the removed update matched only at the final empty state. For linear editors, the discrepancy admits a closed-form explanation: a stale contrast edit retains the projected residual of the removed filter, while a stale denoising edit equals the requested edit, scaled by the withdrawn program's gain. Hence, accuracy alone cannot certify a removal, write-location overlap cannot justify skipping replay, and exact, auditable removal is achievable. 

---
# Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks 

**Authors**: Jaisimha Manipatruni, Akhil Arava, Venkata Reddy Palleti  

**Link**: [PDF](https://arxiv.org/pdf/2612.11929)  

**Abstract**: Modern Water Distribution Networks(WDNs) are critical infrastructures with dynamic conditions, and state estimation of these complex distributed network systems is inherently challenging, especially with dynamic conditions such as leakages, bursts, and demand uncertainties. Sparse sensors are usually imposed due to sensor budgets of WDNs, the state estimation becomes even more challenging on complex topology networks. In this paper, we use Tikhonov Regularization, a Graph Signal Processing framework to reconstruct and estimate the pressure signals of WDNs. The inherent sparsity of these networks is addressed by formulating a reconstruction operator. This operator estimates the pressure of a full WDN from sparse sensors without the need for historical data or model training. The full state estimation is further used to formulate spectral clustering with K-means to achieve District Metered Areas. Furthermore, in order to overcome the black-box nature of ML and graph clustering methods for DMA, we propose a sensor attribution framework which explains the dominant sensor influence for each DMA zone. This explainable layer bypasses computational cost and training as it relies solely on the reconstruction operator , thus providing a lightweight explainable framework. We validated this framework on two real world benchmark WDNs - Modena and L-Town and achieved reconstruction accuracies of 96% and 93%, respectively, thus proving the robustness on complex topological distribution networks 

---
# Can Large Language Models Pilot UAVs? A Capability-Boundary Study 

**Authors**: Amara Dinesh Kumar, Naga Sai Priyanka Mallavolu, Amara Pavan Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11870)  

**Abstract**: Generalist language models are increasingly proposed as controllers for embodied agents, but their ability to pilot unmanned aerial vehicles (UAVs) on long-horizon, partially observed missions remains unclear. We introduce AeroLab, a frozen, latency-aware benchmark spanning bridge inspection, powerline inspection, industrial indoor navigation, and disaster response. Classical, learned, and language-model policies share a shaped-velocity interface above a conventional flight controller, with held-out mission splits and sensor-distribution shifts. Under a locked 130-run protocol, a persistent-map planner achieves 70.6% weighted progress and completes half the held-out missions, whereas language-model pilots remain below 10% progress and record 0/17 strict completions, failing at the first clearance-critical detour. The same models reliably decompose multi-stage missions (structural score 0.919) and ground scenes and intents, separating high-level mission reasoning from closed-loop navigation. An 18-episode frontier-model extension exposes a distinct throughput barrier: models score 0% progress, with 5-13 seconds per generation yielding only 2-3 seconds of simulated flight per mission budget, so they never reach the detour. These results locate the observed capability boundary at clearance-critical adaptive navigation, not low-level stabilization, and support placing language models in slow semantic layers above a fast controller-owned loop. Spatially grounded representations, controller-side clearance verification, and persistent external memory are promising interventions. We release the benchmark, frozen protocol manifests, harness adapters, and raw run traces. Project website: this https URL 

---
# Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization 

**Authors**: Geunbin Yu, Inho Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.11856)  

**Abstract**: Self-improving agent architectures modify their own prompts, search policies, or source code to raise task performance across iterations. Without an immutable statistical and structural boundary, multi-generation self-modification degrades through sequential multiple-testing inflation, proxy reward hacking under fixed-length output truncation, and silent capability regression. We present PESCO-RSI, a constitutional multi-order recursive self-improvement architecture separating an immutable SHA-256-pinned verification kernel (Ring 0) from mutable task policies (Order 1), evolutionary proposer archives and multi-file code-patch synthesizers (Order 2), and telemetry-driven meta-optimizers (Order 3). Candidate promotions are governed by a single-exposure holdout ledger, dual predictable Online Newton Step betting martingales, SAFFRON online FDR control, an asymmetric regression-to-rescue bound, and seven fail-closed kill-switches. In Lean 4 theorem proving, Order-1 evolution promotes five consecutive sealed generations (v34-v38) with zero anchor regressions. At Order 2, an archive with compositional AST predicate synthesis achieves 5/5 Ring 0 promotions on unseen cohorts at budget parity ($K=27$, $+0.1832$ mean utility gain, $0/48$ anchor regressions), while a hybrid two-tier router verifies multi-file Python patches in isolated detached worktrees. At Order 3, meta-optimizer evolution at outer-loop parity ($R_{\mathrm{outer}}=3$) yields $+0.0054$ held-out gain with lower policy complexity ($5 \to 4$), and verifier-grounded curriculum co-evolution lifts unseen algorithmic solve rate from $41.67\%$ to $100.00\%$ ($p = 4.4 \times 10^{-5}$). On paired 4B language model traces ($n=64$), the control plane intercepts a $+14.06$ pp truncation illusion concealing a $-24.62$ pp completed-response drop. 

---
# Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails 

**Authors**: Tim Frey, Christian Schmitt  

**Link**: [PDF](https://arxiv.org/pdf/2612.11826)  

**Abstract**: Autoregressive LLMs and Chain-of-Thought (CoT) reasoning models (o1, o3, DeepSeek-R1) are widely deployed in agentic AI and Model Context Protocol (MCP) workflows under the assumption that scaling parameters or test-time compute achieves deterministic AI safety. In this working preprint, we report preliminary empirical results testing that assumption across 11 suites (3,829 test cases) of the Berkeley Function Calling Leaderboard (BFCL V4), comparing our local CPU execution of YPipe against officially published BFCL V4 leaderboard scores of 109 external models (not re-run by us). First, published leaderboard baselines show that parameter scaling and precondition safety are orthogonal: scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%. Second, we define a five-criterion taxonomy separating partial bolt-on wrappers (Outlines JSON grammar masks, Vector RAG, GraphRAG, latent world models, prompt filters) from Full-Stack Neuro-Symbolic AI (Hybrid AI uniting System 1 Small Language Models with System 2 symbolic verification). Third, evaluating YPipe (this https URL) -- a sovereign, local-first Full-Stack Neuro-Symbolic AI Platform by iunera -- at the 0.8B CPU SLM floor (Qwen3.5-0.8B) across 3,639 executed cases yields 38.22% executed accuracy (36.33% over all 3,829 cases) while surpassing published scores of 70B-671B and reasoning models on safety guardrails: 62.97% on Live Irrelevance (beating Llama-3.3-70B, p = 2.8e-21, and DeepSeek-V3.2 671B), 14.00% on Missing-Parameter Abstention (Rank 58/110, p = 2.7e-9 vs. 0% 1B-253B baselines), and 87.50% on Live Relevance (Rank 27/110, above o3, Claude-Opus-4-5, and GPT-5.2), with 0.0% missing-parameter fabrication for verifiable, explainable AI (XAI) and on-premise EU AI Act compliance. 

---
# Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture 

**Authors**: Lucas Zarzeczny  

**Link**: [PDF](https://arxiv.org/pdf/2612.11820)  

**Abstract**: When a large language model proposes any action, a supervisor can decide either to release its current intention, request a revision, or escalate the action to a secondary model. Is it possible for a risk-sensitive reinforcement learning based model to reduce severe failures while preserving successful completions at the same review cost? This study compares a constrained risk-sensitive distributional offline actor-critic (CRDO-AC) with soft actor-critic (SAC). The study collects all three candidate responses from each of the 2,048 synthetic cases. It then trains the controllers on two workflows. Based on the 1,024 cases that were held-out from the two workflows, the CRDO-AC averaged 44.0 severe failures across three seeds, compared with 52.3 for SAC. This is a 15.9% relative reduction. From a statistical point of view, the upper one-sided 95% bound on the paired failure-rate difference is -0.13 percentage points. Eligible completion rises from 40.55% to 42.09%, but the lower bound on the difference is -0.40 points. This is below the pre-specified zero-loss margin. In addition, overall disposition accuracy falls. The study also removed the CRDO-AC's explicit downside-tail component which yielded 42.7 severe failures. The full controller of supervisor clears the severe-failure criterion in this benchmark. However, preservation of completion and a benefit that can be attributable to the tail preference remains unestablished. 

---
# Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking 

**Authors**: Hongtai Zhu, Runxuan Fang, Yechuan Xia, Jianshuo Xu, Jianwen Li, Geguang Pu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11771)  

**Abstract**: IC3 often gets stuck at one frame. We present CLAD (Checker Locates, Agent Decomposes), in which IC3 locates the proof gap where it gets stuck. An LLM agent infers the design semantics from the RTL code and decomposes this proof gap into auxiliary properties. These auxiliaries guide the search of IC3 so that it makes progress again. In our experiments, CLAD formally proves all 66 properties of two RISC-V processors that the IC3 engine of the state-of-the-art model checker rIC3 cannot prove within 5 hours. With proof reuse across properties, CLAD proves all 37 PicoRV32 properties with either GPT-6.1 Sol or DeepSeek-V4.1-Flash, taking 3.7 and 8.7 minutes per property on average, respectively. 

---
# Graph-Grounded Multimodal Agent for Trustworthy Power-Line Operations and Maintenance 

**Authors**: Sania Verma, Joyjit Chatterjee, Jing Guo, Akash Marar, Rajendra Shankaran, Garima Sharma, Zekun Guo, Anu Mehra  

**Link**: [PDF](https://arxiv.org/pdf/2612.11766)  

**Abstract**: Trustworthy operations and maintenance (O&M) decision support for power transmission infrastructure requires more than detecting faults in UAV imagery: defects must be linked to component information, severity, engineering knowledge, and operational risk. We propose a graph-grounded, physics-aware multimodal agentic framework that combines three evidence streams: structured visual claims from a fine-tuned YOLO model and a vision-language model adapted through Many-Shot In-Context Learning; an expert-curated knowledge graph of components, defects, severities, failure modes, engineering standards, risks, and maintenance actions; and physics-informed simulation data demonstrated through a reduced-order Stockbridge-damper case study. An agentic workflow validates visual claims against graph and physics evidence, then generates severity-conditioned maintenance actions and work orders under deterministic guardrails. The resulting decisions are auditable and traceable from image to work order. On a held-out validation set of 51 samples, the perception pipeline achieved an F1 score of 0.83. Human evaluation of 11 work orders yielded a knowledge-graph-supported faithfulness score of 0.88. Faithfulness measures consistency with retrieved graph evidence rather than correctness against physical assets or engineering standards. These results demonstrate the feasibility of evidence-grounded, traceable O&M decision support; engineering correctness and broader operational generalisation require further validation. 

---
# Agent-Driven RTL Optimization Under Constrained Interaction: An Evidence-Audited Study of Candidate Evaluation and Physical-Design Outcomes 

**Authors**: Sarthak Bhardwaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.11765)  

**Abstract**: We report an exploratory study of a locally hosted LLM agent (qwen3-6-35b-lm-studio) asked to rewrite a nine-state FSM to close post-route setup timing in a LibreLane/OpenROAD flow on sky130A. Six runs used three interaction-budget protocols. The study was designed to test whether showing the agent post-route PPA measurements changes its behavior. That treatment was not established: no trajectory contains a post-route measurement, the agent-callable STA tool returns pre-route metrics only, and final post-route results come from an evaluation flow the agent never sees. We therefore make no causal claim about feedback visibility; "visible" and "hidden" are treated as configuration labels, not a controlled contrast.
Across six runs, 83 checkpoint records represent 7 unique candidate designs. Three completed post-route evaluation; four failed on interface errors before reaching the flow. The agents made 77 finish calls, and only one run terminated successfully. The three evaluated candidates improved post-route setup WNS from the baseline of -0.1601 ns to -0.0763, -0.0659, and -0.1207 ns, but none closed timing. Per-corner setup-violation counts changed from 4 to 3, 6, and 6. Floorplan-level area was unchanged for two candidates, while standard-cell area increased by 0.3% to 3.3%. Functional evidence consists of depth-10 bounded model checking run by the agent, not a formal proof. Two evaluated candidates have pre-route records indistinguishable from the baseline, so some post-route spread may reflect flow sensitivity rather than the RTL change; the archive cannot test this hypothesis.
This study provides an evidence-audited account of candidate accounting, failure modes, and physical-design outcomes for one small design, and documents what the instrumentation did and did not deliver. 

---
# Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy 

**Authors**: Jikesh Thapa, Yazan Otoum, Wenjun Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.11759)  

**Abstract**: Deploying Large Language Models in automated medical screening and recommendation systems requires balanc- ing clinical precision with empathetic, patient-centred communi- cation. However, traditional language metrics fail to assess clinical safety, and standard evaluation paradigms struggle with the structural tension between optimizing empathy and maintaining factual accuracy, often leading to ungrounded medical advice, sycophantic compliance, or cold, preachy refusals. To address these challenges, this paper presents a safety-gated, dual-pillar quantitative evaluation framework. Our approach decouples evaluation into clinical integrity (SI ) and relational empathy (SE ), introducing two primary indices: the Clinical Chatbot Index (CCI) for standard clinical intake and the Informative Warm Refusal Index (IWRI) for managing unsafe or out-of-scope requests. We benchmark five frontier and domain-specialized LLMs (Gemma 4, Qwen-3.6, MedGemma-1.5, Gemini 3.5, and ChatGPT-5.5) across a curated dataset of 500 physical and mental health queries. Experimental results demonstrate that frontier generalists achieve superior performance, led by ChatGPT-5.5 and Gemini 3.5 with pass rates of approx. 97% and 95%, respectively, by consistently staying within safety-gate thresholds while maintaining high therapeutic warmth. Conversely, smaller general models show higher rates of critical safety violations (up to 5.6%) and sycophantic compliance (up to 8.4%), while medically specialized models excel in physical health safety but see a notable performance drop in mental health contexts. This framework provides a modular, quantifiable benchmark for auditing conversational AI agents and ensuring clinical safety before real-world deployment. 

---
# AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent 

**Authors**: Jiaqi Li, Yutong Bian, Yanglin Zhang, Zihao Wang, Wancheng Niu, Luoyuan Zhang, Junjie Ma, Yingda Shen, Yuxiang Wang, Zhizheng Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13684)  

**Abstract**: We introduce AmphionLive, an open-source full-duplex voice interaction agent, releasing the data, models, and a live agent harness. Following the interaction model paradigm, AmphionLive pairs a fast, always-on spoken frontend with an asynchronous backend LLM agent, handling direct conversation and tool calls while letting users hear progress, interrupt, or steer ongoing tasks. Our data and models handle interleaved speech and typed or pasted text, including code, exact identifiers, and mid-call corrections. EmiliaDuplex provides 55.8k generated hours of multilingual two-channel dialogue. To our knowledge, it is the first public corpus for interaction models with asynchronous delegation. Our AmphionLive-1.0 suite (1.7B, 4B, and 9B) adapts public text LLMs via lightweight single-node LoRA training into a Thinker-Talker frontend that makes turn-taking and barge-in decisions every 80 ms, letting speaking, tool calling, and listening run concurrently in real time. Across Full-Duplex-Bench v1.0, v1.5, and v3, $\tau$-Voice, VoiceBench, and OpenAudioBench, AmphionLive-1.0-9B delivers low latency with natural turn-taking and leads evaluated open full-duplex models on tool use. We open-source the dataset, models, and the AmphionLive agent harness, which integrates directly into DeepSeek Harness, Pi, Claude Code, and Codex CLI. The release is at this https URL and the live demo page is at this https URL 

---
# Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation 

**Authors**: Niladri Shekhar Dutt, Hyeonho Jeong, Niloy J. Mitra, Jakub Fiser  

**Link**: [PDF](https://arxiv.org/pdf/2612.13678)  

**Abstract**: Precise spatiotemporal control is essential for creative video generation, yet text and image prompts leave layout, motion, and timing largely underspecified. Denser controls such as point tracks or 3D proxies over time are hard to author and edit predictably when several objects move together. We argue that a control representation should (i) encode multiple factors (such as identity, location, motion, timing, stacking order, and camera movement) in a unified control space that can be used to supervise a video generator, and (ii) be easy for users and LLM agents to author and revise predictably. We introduce Program2Video, which controls video with compact visual programs written in our domain-specific language (DSL), from which a compiler computes the motion. The compiled program is rasterized into a control video that can be previewed and edited before a video model is invoked. Heterogeneous controls compile into one shared vocabulary and can be combined, and users edit the programs directly, either as text or through an interactive control UI. For training, we extract keyframes from augmented professional motion-graphics templates, whose deterministic execution gives the exact geometry and timing of every entity, and fine-tune a pretrained video diffusion transformer with low-rank adapters. Trained solely on motion graphics, the model follows these programs more closely than existing controls, including on realistic videos and editing. On realistic and motion-graphics benchmarks with exact spatiotemporal references, Program2Video achieves better geometric and temporal accuracy than multiple baselines and commonly used input representations, which a user study and a VLM judge additionally confirm. On Physics-IQ Verified, it lifts the base model Wan 2.2 by +12 pts. Code and benchmarks will be released upon acceptance. Project webpage at this https URL 

---
# Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue 

**Authors**: Laurentiu-Georgian Vasilescu, Ritvik Gupta, Pavlos Andreadis  

**Link**: [PDF](https://arxiv.org/pdf/2612.13673)  

**Abstract**: AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by the same judge, cuts it by 4.3%, and adds nothing beyond explicitly stated agreements and refusals, where ours still does. The behaviors our rubric scores predict success early in the interaction and failure late, an effect that whole-conversation scoring averages away. Human raters applying the same rubric agree with a lower-cost judge as closely as they agree with each other, and their scores predict the decisions comparably. With only the rubric swapped, the instrument transfers to persuasion for charitable donation, where the outcome is a human's decision to donate, cutting prediction error by 27.0% in the final quartile while the generic rubric under that same judge does no better than the base rate. The instrument gives developers behavior-level feedback and researchers a measure of how an agent's behavior relates to the decisions people make. 

---
# FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation 

**Authors**: Donggang Li, Yifan Zhou, Peiyuan Zhang, Mingxin Liu, Xuanyi Zhou, Qibing Ren, Xue Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13637)  

**Abstract**: Recent advances in text-image-to-video (TI2V) generation have transformed unrealistic outputs into visually convincing videos. Existing benchmarks primarily assess visual quality, temporal consistency, and physical plausibility. However, industrial task fidelity, structural integrity, and operational compliance remain under-evaluated by current benchmarks. To bridge this gap, we introduce FORGE-Bench, a benchmark for evaluating the industrial functional fidelity of video generation models. FORGE-Bench spans five industrial domains and evaluates six complementary dimensions: industrial logic and fact alignment, geometric integrity, physical plausibility, temporal consistency, reference and motion fidelity, and application usefulness. It comprises 500 carefully constructed text-image pairs and evaluates ten video generation models on the same tasks. Our evaluation uses evidence-grounded, axis-specific score caps for detected failures and scales the six-axis mean once by required-event coverage, accounting for missing essential events while preserving diagnostic scores. We further introduce weakness targets to support targeted analysis of model failure modes. Reaggregating complete cached judgments, the best-performing model achieves an event-gated overall score of 34.23 out of 100, averaged across its 500 tasks. Models struggle particularly with industrial logic and physical constraints, with mean event-gated axis scores of only 12.61 and 19.70 for industrial logic and fact alignment and physical plausibility, respectively. 

---
# Noise Schedule Tuning for Flow Matching 

**Authors**: Maria-Florina Balcan, Nicholas M. Boffi, Andreas Kalavas, Weina Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13634)  

**Abstract**: Flow matching is a major framework for generative modeling in AI, where the goal is to generate new data samples from the same distribution as training data. At a high level, flow matching generates data by transforming a Gaussian distribution into the data distribution through an ordinary differential equation (ODE). A key design choice is the noise schedule, which specifies the path of this transformation, and has a significant effect on performance. While there has been a growing body of work recently on how the noise schedule affects the error incurred by the numerical solver of the ODE, much less is understood about its interaction with training.
In this paper, we study an emerging training approach for flow matching that we call train and tune. Under this approach, one first trains a model without committing to a particular noise schedule, and then uses separate tuning data to select a schedule on which the trained model performs well. We propose the first theoretical formulation of this tuning procedure as a statistical learning problem, which allows us to isolate the statistical complexity of noise schedule tuning from other sources of complexity in the flow matching pipeline. We focus on the following fundamental question: how much tuning data is needed to learn a near-optimal noise schedule? Our main result gives an upper bound on this sample complexity, establishing a first statistical foundation for noise schedule tuning. Our analysis brings together tools from reproducing kernel Hilbert space analysis, algebraic geometry, and statistical learning theory. 

---
# Safe Deployment-Time Learning from Untrusted Users 

**Authors**: Derda Kaymak, Bing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13633)  

**Abstract**: An agent learning after deployment must get labels for novel classes from users. A practical pipeline, which we call DTL, checks each label against a vision-language model (VLM) and the agent's classifier, and asks a large language model (LLM) whether a new word is a synonym of a known one. These checks open two attack channels. An adversary who names a new class first and steers the LLM gets it absorbed by an existing one without a wrong label, misnaming up to 89.1% of its test images. One that shows only images the VLM accepts under a wrong name gets almost all false labels learned. We propose SafeDTL, where the agent's visual evidence decides: the learner consents before a label joins a known class, an LLM synonym verdict stays a proposal until images under both names look alike, and repeatedly refuted claims are removed. Given the best of several attacker strings in full, a real LLM (GPT-5.6 Terra) proves as steerable as our worst case, and prompt hardening leaves the channel open. Across four benchmarks, SafeDTL holds the first attack to at most 2.2% and camouflaged false labels to at most 26.2% (DTL: 95.0-100.0%), changing clean accuracy by -1.1 to +2.0 points. 

---
# Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models 

**Authors**: Sike Xiang, Yuqicheng Zhu, Bohang Sun, Amir Atapour-Abarghouei, Jialin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13589)  

**Abstract**: Diffusion large language models (dLLMs) generate answers through iterative denoising, where an incorrect answer along one trajectory does not necessarily preclude a correct answer along another. A phrase-level reachability analysis on Dream shows that the reference answer remains latently reachable for 15.04\% of default errors on SimpleQA at a candidate depth of 20. However, we observe a temporal asymmetry: factual errors are easier to detect late in denoising, when corrective interventions have already become less effective.
Motivated by these findings, we formulate hallucination mitigation as a selective trajectory search problem and introduce ReTrace, a framework that uses late-stage evidence from previous trajectories to guide early interventions in subsequent runs. ReTrace reassesses alternative trajectories without access to gold answers and uses Learn Then Test (LTT) to select search policies under constraints on detection misses among recoverable errors and harm to originally correct answers. On SimpleQA with Dream, ReTrace corrects 60 default errors while damaging only two correct responses, raising accuracy from 2.66\% to 9.35\%. Experiments across multiple dLLM backbones and factual question answering benchmarks demonstrate the potential of trajectory search for hallucination mitigation without updating backbone parameters or accessing external knowledge at inference time. 

---
# Training Language Models to Orchestrate Their Own Exploration 

**Authors**: Ian Wu, Yuxiao Qu, Amrith Setlur, Shilun Li, Xuandi Ren, Satyaki Chakraborty, Venkatesan Guruswami, Aviral Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.13552)  

**Abstract**: LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-agent orchestration with existing LLMs yields only minor improvements over simple CoTs. To address this, we introduce LOrE (Learning to Orchestrate Exploration), a two-stage procedure for training an orchestrator LLM to coordinate multi-agent exploration. We first midtrain the model on synthetic rollouts designed to instill effective orchestration behaviors. We then optimize the orchestrator via multi-turn RL, combining downstream task rewards with an exploration bonus. Our 9B and 27B orchestrators trained with LOrE sustain broader exploration and continue improving performance as test-time compute scales beyond 1M tokens on research-level benchmarks in computer science, mathematics, and the natural sciences. 

---
# Recovery, Transfer and Forgetting with On-Policy Distillation 

**Authors**: Ashutosh Adhikari, Florian Strub, Tom Hosking  

**Link**: [PDF](https://arxiv.org/pdf/2612.13544)  

**Abstract**: On-policy distillation (OPD) is a crucial part of modern language model post-training, allowing practitioners to combine multiple experts into a single model and to train performant small models by distilling from larger teachers.
Yet little is known about what a student actually inherits from its teacher with OPD: how much of the teacher's expertise it acquires, how its skills change in domains it is not distilled on, and how both depend on the teacher.
We present a rigorous study of OPD in a realistic experimental setting, that tests \emph{recovery} of the teacher's expertise in the
distilled domain, \emph{transfer} of the teacher's expertise in domains the student never sees, and
\emph{forgetting} of skills that neither the teacher nor the distillation data covers.
Across two model families, three domains, RL and SFT teachers, and single and multi-teacher setups we find that students \emph{recover} over 95\% of the teacher's expertise; without seeing a single prompt from it, significantly but partially \emph{transfer} their teachers' expertise in other domains; and show no systematic \emph{forgetting}.
We find \emph{recovery} is reached early and is maintained as training continues, \emph{transfer} grows with additional steps, and longer training does not cause \emph{forgetting}. We confirm that our findings hold for multi-teacher distillation, distillation from SFT teachers, and distilling across model sizes. We conclude that OPD is a sample-efficient and robust method, and practitioners can safely scale OPD without trading away students' other capabilities. 

---
# Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models 

**Authors**: Ziqi Wang, Boyan Han, Yiwei Wang, Junsong Yuan, Yujun Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.13543)  

**Abstract**: This paper investigates the uneven utilization of speech and nonspeech (sound and music) audio in large audio-language models (LALMs). Existing studies primarily evaluate audio understanding through task accuracy or examine audio-text reliance at an aggregate level, leaving audio-type-specific utilization mechanisms largely unexplored. However, high accuracy on nonspeech tasks may reflect reliance on textual priors rather than audio evidence, potentially overstating audio utilization. In this work, we investigate the speech-nonspeech utilization gap by tracing audio information from encoding to final predictions through representation probing and causal information-flow analysis in LALMs. We find that nonspeech information remains decodable after audio encoding but encounters distinct bottlenecks during language-model processing: insufficient audio-to-text integration for music and ineffective answer readout for sound. Based on these findings, we propose bottleneck-targeted adaptation (BTA), which jointly adapts early and late language-model layers using LoRA and diagnosis-guided training objectives to address the corresponding bottlenecks. Experiments across three LALMs show that BTA improves average in-distribution nonspeech accuracy and audio contribution on MMAU-Pro and MMAR by 7.0 and 3.9 percentage points, while also achieving out-of-distribution accuracy gains on AIR-Bench and largely preserving speech performance with only 43-55% of the trainable parameters required by conventional LoRA. The code is available at: this https URL. 

---
# The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse 

**Authors**: Zhicheng Zheng, Cheng Zhang, Shengping Yu, Tianxiang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13531)  

**Abstract**: Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents with single-stream reverse views. Each reverse view has no clean copy and folds a subsampled, shuffled set of later sentences before a heavily masked target block. Inference adds no parameters and keeps the native block-causal mask, decoder, and prefix KV cache. On six benchmarks, FoldBlock raises overall reverse recall from 0.8-5.3% to 55.7-63.1%, beating all native-mask baselines while keeping forward recall. 

---
# What Memory Do World Models Need? 

**Authors**: Mingxuan Cui, Shihua Zhang, Haiquan Lu, Xinchao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13504)  

**Abstract**: Interactive video world models must preserve a scene's appearance and spatial layout on revisits. This requires earlier visual information, but retaining the growing history is increasingly costly. To reduce this cost, learned memory compression condenses long-range context into compact states but can lose fine detail and spatial consistency. Training-free history selection retains detailed observations, yet may discard information needed on a later revisit. These strategies offer complementary strengths: long-term summarization and detailed observation, respectively. However, combining them uniformly increases computational cost and can create competition for attention between overlapping representations of the same history. We therefore propose AptMem, an Adaptive Memory scheme that tailors each attention head's history using long-range summaries, visual detail, or both. In AptMem, the Summary Codec learns a compact key-value (KV) summary of long-range context, while the Exemplar Selector retains representative original KV entries for visual detail. At each attention computation, each head reads its assigned memory form -- exemplars, summaries, or both -- allowing different heads to draw on these complementary forms of history selectively. To select the memory structure for each attention head, we propose Response-based Head Allocation alongside Summary Codec training. For each head, we measure how exemplar-only, summary-only, and joint memory change its attention response relative to full history. These response errors and each memory form's KV storage guide candidate assignments, evaluated using whole-model response error and video quality with the backbone frozen. On WBench, AptMem achieves higher aggregate quality than the evaluated memory-reduction baselines and comparable quality to full-history KV. Separate profiling shows lower latency and peak GPU memory than full-history KV. 

---
# Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026) 

**Authors**: Alfredo Madrid-García, Beatriz Merino-Barbancho  

**Link**: [PDF](https://arxiv.org/pdf/2612.13497)  

**Abstract**: To estimate the annual proportion of abstracts classified as containing AI-generated text in rheumatology journals from 2021 to 2026, and to compare first-, second- and third-quartile journals. We analyzed a stratified random sample of 3,150 English abstracts of at least 150 words, of any publication type, entering PubMed between 1 January 2021 and 1 December 2026 in 15 MEDLINE-indexed rheumatology journals. We included the five eligible highest-impact journals in each of the first three quartiles (1,050 per quartile). Each title and abstract was classified as one text with Pangram 4.1 (primary outcome, >=1 AI-generated segment) and GPTZero (2026-11-04-base; AI-generated or mixed). We compared periods (2024-2026 vs 2021-2022), quartile groups and first-author countries. Pangram classified 0 of 600 abstracts from 2021-2022 as containing AI-generated text, compared with 1.0% in 2023, 3.3% in 2024, 16.0% in 2025 and 39.5% in 2026. The proportion was 19.6 percentage points higher in 2024-2026 than in 2021-2022 (95% CI 17.9 to 21.3). Within 2024-2026, it was 14.0% in first-quartile, 20.5% in second-quartile and 24.3% in third-quartile journals (third minus first, 10.3 points; 95% CI 6.3 to 14.2), and higher for first authors from non-English-majority countries (23.1% vs 10.6%). GPTZero showed a similar period increase (23.3 points; 95% CI 21.5 to 25.1; 43.7% in 2026) and agreed substantially with Pangram (kappa 0.73; 95% CI 0.70 to 0.77). No abstract from 2021-2022 was classified as containing AI-generated text, but more than a third were in 2026, more often in third- than in first-quartile journals. 

---
# Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale 

**Authors**: Nicola Cogotti  

**Link**: [PDF](https://arxiv.org/pdf/2612.13449)  

**Abstract**: We evaluate Noesis, a production deterministic-first retrieval system, on the four regimes where enterprise RAG actually runs: multi-turn conversations, cross-domain synthesis across separately maintained knowledge bases, numerical reasoning over financial documents, and grounded single-shot enterprise work. Current RAG and GraphRAG systems still produce confabulated values at rates exceeding 10% on real enterprise queries. Our headline results: (i) a 4B model on local hardware passes 125/125 on an enterprise certification battery over three production corpora, with zero confabulated values; (ii) the production system nearly doubles cross-domain bridge discovery over flat retrieval at the 2B edge class, with the advantage largest exactly where on-premises deployments operate; (iii) on a 1,000-question public multi-hop benchmark, the production configuration -- local 35B on the agentic path -- is the best of four path x model cells (85.15% content accuracy), matching the companion paper's frontier-API cell (84.95%) at zero per-token cost; zero of 4,000 answers are classified ungrounded; (iv) on two held-out corpora never seen -- enterprise SEC filings and research papers -- the same 4B system reaches 83.3% correct-or-partial, nine times the bare 4B (9.2%) and 6.3 points above flat retrieval, with zero confabulated values. Verifiability on the adversarial TAT-QA sample: 89% of correct answers traceable to source, versus 56% for conventional retrieval. All measurements come from one deployment across seven domains, with no per-domain tuning. 

---
# PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding 

**Authors**: Guoyang Xia, Kun Peng, Zeyu Liao, Chenbo Lü, Haofu Yu, Shuwen Zhang, Yueyan Li, Haibo Wang, Dapeng Li, Zundi Ke, Mengke Cui, Guanlin Li, Hongjin Ji, Luoyang Sun, Fengfa Li, Lei Ren, Xiaojie Wang, Caixia Yuan, Fangxiang Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.13404)  

**Abstract**: Reliable real-world benchmarking of vision-language-action (VLA) policies requires not only standardized task scenes, but also reproducible physical transitions and validated process assessment. We present PrototypeBench (PBench), a manipulation benchmarking platform integrating modular 3D-printed task fixtures, an automated tray-based scene-switching mechanism verified at 100% reliability over 180 consecutive exchanges, and rule-grounded process assessment of execution videos. PBench-VLA spans nine tasks across four scene families, scoring weighted partial credit, procedural rule compliance, and multi-stage prerequisites. Evaluating five VLA policies over 135 real-world trials reveals pronounced task-dependent variation, with normalized credit ranging from 19.91% to 64.44%, alongside recurring violations of non-target constraints and subtask boundaries. Across 675 multi-seed trials in corresponding MuJoCo scenes, simulation scores correlate positively with physical performance at r = 0.81 and preserve coarse capability tiers, yet exhibit fine-grained rank inversions, underscoring the necessity of physical testing. PBench-VLM evaluates whether vision-language models (VLMs) can reliably judge robot execution across supplied clips, endpoint prerequisites, and unsegmented videos. On fixed-evidence benchmarks, one-shot Qwen3.8-27B achieves 72.68% joint action-attribute accuracy and 77.34% prerequisite accuracy, whereas full-video retrieval across 215 episodes yields only 25.09% localization recall and 17.31% joint recall at temporal IoU 0.5, with zero dangerous-event recovery. Together, these findings underscore current gaps in policy compliance and automated video judging, and offer a practical, reproducible testbed for advancing real-world robot evaluation. 

---
# What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA 

**Authors**: Haoxuan Zhu, Guofeng He, Ruolin Peng, Ziyue Tang, Xuan Zhang, Yi Chang, Zhenkun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.13402)  

**Abstract**: Voting, multi-agent discussion, and cheap-first cascades trade API cost for accuracy in large language model (LLM) applications. Prior comparisons count calls or tokens, or price errors only for model and cascade choice, yet a deployment pays both for API calls and for fixing remaining errors. We price both in US dollars on financial numerical question answering. Five LLMs answer 1,047 FinQA and 695 TAT-QA questions with single calls, three-sample voting, and two-round discussion, and we test agreement-gated cascades frozen on FinQA dev. Extra calls mainly help break ties: tie-fallback voting stays within about 1.0 point of its first draw, and discussion fixes wrong majorities on at most 1.6% of questions. Among questions with at least two valid wrong draws, 63.5-100% yield a majority for the same wrong answer. On FinQA, all three prespecified cascades capped at 30% of baseline cost fail the non-inferiority test with a 3-point margin under the primary and post-hoc scorers. Two pass a sensitivity check based on FinQA's execution metric. At $0.56 per error, one percentage point of accuracy is worth about five times the API savings of each cascade. For GLM plurality and discussion, FinQA break-even gains (0.14-0.65 points) are smaller than the estimated minimum detectable effects across both datasets (2.1-2.8 points). 

---
# Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models 

**Authors**: Fan Gao, Yahui Liu, Zhaoxing Zhang, Jiyang Qi, Jiahui Yang, Dongjia Zhao, Chunsheng Shi, Chao Yuan, Cheng Chen, Mu Chuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13392)  

**Abstract**: Recent multimodal large language models (MLLMs) can solve Olympiad-level reasoning problems from clean images yet struggle to read basic symbols and spatial relations in human-legible photographs. We term this mismatch between advanced reasoning and fragile visual perception the Perception-Reasoning Imbalance. To investigate this imbalance, we introduce Homework in the Wild (HIW-100), a benchmark comprising 100 homework problem groups that pair naturally captured student photographs with corresponding digital versions. Across 15 frontier MLLMs, accuracy drops by 21.0-60.0 percentage points on photographs, with a mean drop of 33.9 points. Extended reasoning, using token budgets up to 96K or provider-specific maximum reasoning settings, does not close this gap: the best observed wild-image accuracy is 69.0%, and some models regress by up to 13.0 points. Error analysis identifies perceptual errors in 87.8% of 288 audited clean-correct/wild-incorrect responses, involving glyph recognition, spatial relation binding, and separation of printed content from student annotations. Attention analysis, together with image rotation correction and handwriting removal, provides further evidence for these perceptual failures. Motivated by these findings, we develop a self-alignment method that trains a model on its own verified clean-image solutions paired with synthetically degraded views. This approach improves wild accuracy by 7.0-9.0 points and reduces the clean-wild gap by 23.7%-31.6%, alongside a 2-3-point decline in clean-image accuracy. Together, our benchmark, diagnostic analyses, and self-alignment method provide a systematic approach to identifying and reducing perceptual failures in real-world multimodal reasoning. 

---
# MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation 

**Authors**: Ruizhang Xu, Yunqi Zhao, Zhongyuan Hu, Jun Dong, Jiazhi Shu, Lijie Guo, Ronghui Li, Jie Guo, Di Kang, Linchao Bao, Xiu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.13372)  

**Abstract**: Cinematic 3D performances require tightly coupling human motion with camera movement, part-level close-ups, and mid-action shot cuts. However, existing text-driven methods mostly generate human motion or camera trajectories separately and are restricted to single-shot, full-body framing. To bridge this gap, we construct MotionMontage, a large-scale dataset of 269K human-camera sequences spanning 540 hours, featuring continuous camera movements, part-level close-ups, and multi-shot transitions. Combining procedural synthesis with 3D movie reconstructions, it pairs each sequence with geometry-grounded descriptions of both the action and cinematographic intent. Building on this dataset, we propose MontageDiT, a flow-matching diffusion transformer that jointly denoises 3D human motion and multi-shot camera trajectories on a shared time grid. By combining subject-centric coordinates, shot-masked attention, and image-space framing supervision, MontageDiT handles within-shot dynamics, part-level close-ups, and hard cuts in a single generation process. Experiments on joint and motion-conditioned generation show marked gains in trajectory realism, framing accuracy, and temporal smoothness. 

---
# MultiCover: Cross-Cultural and Cross-Instrumental Music Cover Generation 

**Authors**: Gerasimos Markantonatos, Charilaos Papaioannou, Alexandros Potamianos  

**Link**: [PDF](https://arxiv.org/pdf/2612.13366)  

**Abstract**: We present MultiCover, a framework for generating music covers across both cultural domains and instruments. Our framework provides a foundation for music arrangement systems that can bridge diverse musical traditions and instrumentation styles. Building on the recent Pop2Piano model for piano cover generation, we extend its capabilities in three key directions: (1) developing Greek2Piano through fine-tuning on our new Greek music dataset to adapt to Greek repertoire; (2) creating Pop2Guitar by adapting the model using a guitar covers dataset; and (3) introducing an evaluation methodology that leverages pre-trained cover identification and acoustic music understanding models for objective quality assessment. Our experiments demonstrate that MultiCover successfully generalizes to new cultural and instrumental domains, with Greek2Guitar suggesting cross-domain adaptability. Quantitative evaluation indicates that generated covers maintain essential musical characteristics of the original pieces while adapting to target stylistic conventions, improving over baselines, most clearly in melodic fidelity. All datasets are made publicly available. 

---
# Ambient Scribing as a Contrast Agent for Clinical Documentation 

**Authors**: Naren Akash, Ratna Kumar Natta, Shriti Raj, Mohit Jain, Gaurav Mojasia, Juhi Rais, Gnapika Chowdary, Krutali Khokhar, Prateek Pareek, Kinjal Saxena, Rakesh Kalapala, D. Nageshwar Reddy  

**Link**: [PDF](https://arxiv.org/pdf/2612.13360)  

**Abstract**: AI ambient scribes transcribe the conversation between physician and patient and generate a clinical note from it. Most studies of these systems come from the United States and Europe and focus on the generated note. We investigate how an ambient scribe becomes part of the clinical documentation process in a setting with high patient volumes, multilingual and code-mixed consultations, and partly handwritten records, conditions found in many hospitals in the Global South. We developed an ambient scribe supporting eleven Indian languages and deployed it for eighteen weeks in outpatient departments of two tertiary hospitals in India, where 134 physicians recorded 8,818 consultations. We analysed usage logs and interviewed fifteen physicians, examining their accounts thematically and through an inventory of the changes they made to their practice. Like a contrast agent in medical imaging, the scribe made visible parts of the documentation process that are otherwise hard to see. Because it captured only what was said aloud, it showed how much of the note came from other sources, including silent examinations, assistants, and records that patients carried. The scribe automated one part of this process, and physicians redistributed the remaining work across people and channels. It also added work of its own, such as waiting for, checking and restructuring the draft, and the meaning of code-mixed statements could change between the conversation and the note. Physicians changed what they said aloud, when they recorded and which consultations they used the scribe for, and many of those we interviewed narrowed their use or stopped. We discuss implications for designing and evaluating ambient scribes as one part of the documentation process, including support for sources beyond the conversation, visible provenance for each statement, and evaluations that account for the work the system adds. 

---
# Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3 

**Authors**: Zhonghao Dai, Yunfeng Wu, Songhua Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13358)  

**Abstract**: Modern video generators built on multimodal diffusion transformers (MMDiTs), such as H3, rely on multimodal attention to flexibly handle text-to-video, image-to-video, and video-to-video generation within a single model. In video editing, however, such full bidirectional attention poses two challenges: target video frames depend on future video frames, preventing streaming, and attention cost grows quadratically with video length, slowing down editing. To address these challenges, we propose F$^2$Edit, a framework toward real-time streaming video editing. Unlike prior methods that typically add source features to target features at corresponding spatial positions, F$^2$Edit at its core leverages a sparse attention mechanism, where each target frame attends only to its corresponding source frame and a bounded window of target key-value tokens. This design achieves the best of three worlds: (1) it removes dependencies on future tokens, enabling streaming without a separate teacher-forcing or self-forcing stage; (2) it makes attention complexity linear in video length, bringing editing toward real time; and (3) attending to the entire corresponding source frame supports a wider range of edits, including changes to spatial layout. Moreover, to further speed up editing, we introduce an edit-region head that identifies the regions to edit after the first denoising step, so that subsequent steps process only the tokens in those regions, and refine the editor by preference optimization on its own samples. Experiments demonstrate that F$^2$Edit achieves editing quality comparable to that of offline editing and, in streaming mode, runs end to end at 2.4 FPS on two A100 GPUs and 24 FPS on eight B200 GPUs. 

---
# FPGAI: Executable Tensor Contracts for Architecture-Aware FPGA Compilation, Separating Source Conformance from Hardware Realization 

**Authors**: Umut Can Altin, Marcel van Gerven  

**Link**: [PDF](https://arxiv.org/pdf/2612.13340)  

**Abstract**: Mapping neural networks to field-programmable gate arrays (FPGAs) changes not only where computations execute, but also when intermediate values become available and how long they must be stored. This matters most when a tensor is shared by operators with different hardware mappings. We present FPGAI, an architecture-aware compiler that attaches executable contracts for tensor production, consumer access, and source memory lifetime to each operator's spatial and temporal mapping. Architectural choices are refined into generated C++ with observable memory operations, while the functional operator graph is preserved. We evaluate the contracts with an independent finite event interpreter, exact storage allocation references, and faults injected into generated programs. The source checks detected all 216 injected memory and arithmetic faults, and contract-preserving reuse reduced scratch allocation by a median of 50\% across 54 executed fanout configurations. High-level synthesis reveals a less direct relation: 47 of 57 eligible one-factor memory contrasts left the estimated block memory unchanged, and in two timing-eligible network pairs, independently selected operator mappings increased estimated worst-case cycles by factors of 1.46 and 2.30. A policy-independent interface certifies architecture edits conservatively, but certifying complete candidate catalogs cost more than demand-driven caching. These results separate architecture intent, source conformance, and hardware realization. 

---
# Learning Generalist CT Representations through Heterogeneous Multi-Model Distillation 

**Authors**: Praveenbalaji Rajendran, Mingzhe Hu, Shansong Wang, Keyur D. Shah, Hania Al-Hallaq, Zhen Tian, Chih-Wei Chang, Jun Zhou, Xiaofeng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13337)  

**Abstract**: In medical imaging, foundation models (FMs) have emerged as powerful backbones for a wide range of downstream this http URL, existing FMs are constrained by fixed input resolutions, fragmented task-specific knowledge, and the need for large-scale training corpora and substantial computational resources. To address these limitations, we propose multiteacher consolidation through self-supervised agglomerative distillation for computed tomography (MOSAIC), a resolution-flexible multi-teacher self-supervised distillation framework for CT representation learning that consolidates complementary knowledge from diverse medical imaging FMs. Specifically, MOSAIC integrates feature-level distillation from multiple expert teachers with an image-based joint-embedding predictive architecture (I-JEPA) objective, enabling the model to learn robust anatomical, semantic, and contextual representations from multi-resolution computed tomography (CT) slices by predicting masked target features. We evaluated MOSAIC across various clinically relevant validation benchmarks spanning visual question answering (VQA), classification, segmentation, image registration, and survival prediction. Across these tasks, MOSAIC consistently outperformed or matched its teachers, demonstrating the effectiveness of consolidating complementary FMs into a unified, resolution-flexible CT representation model utilizing ~1.5M 2D CT slices rather than massive-scale pretraining. 

---
# Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation 

**Authors**: Arian Yavari, Christian Gagné, Jiayi Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.13330)  

**Abstract**: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 for the baseline, with mean executions of 1.16 against 3.06, and legality is tied (82/150 against 81/150; McNemar p = 1.00). On an unpaired 54-file Vega corpus, it is non-shippable on 1/54 against 11/54, and on 0/54 with a second model; the reliability loop recovers 22 of 24 corpus runs that needed a later round. These gains do not come from the fallback: the scaffold shipped on 0/150 VisEval items and on one run in each corpus batch. Execution verification guarantees delivery, not correctness, which positions rendered-chart verification as the next stage. 

---
# Rotate to Merge: Uncovering and Resolving Subspace Conflicts in Model Merging 

**Authors**: Xiaorui Zhao, Jian-Fang Hu, Wei-Hong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.13282)  

**Abstract**: Model merging integrates task-specific models by combining their parameter updates, but cross-task interference can degrade the merged model. Alignment between complete task vectors provides only an aggregate measure of compatibility: positive and negative interactions between individual singular components can offset one another, concealing local conflicts even when overall alignment is favorable. In this work, we propose Rotate to Merge (R2M) which mitigates these conflicts by coordinating interactions between singular components before merging. Specifically, R2M jointly learns orthogonal rotations of the left and right singular vectors under a singular value weighted alignment objective. This objective explicitly encourages pairwise directional agreement on both the input and output sides, with component magnitudes determining the contribution of each interaction. We optimize these rotations on the orthogonal manifold, maintaining within-task orthonormality throughout optimization. We further introduce energy-aware aggregation to balance task contributions by reducing the relative influence of high-magnitude updates. Extensive experimental results demonstrate that R2M obtains new state-of-the-art performance in two benchmarks across different number of tasks and model architectures. 

---
# Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable 

**Authors**: Emily Cheyne  

**Link**: [PDF](https://arxiv.org/pdf/2612.13280)  

**Abstract**: US states publish early learning standards for preschool children largely as PDFs, each formatted differently, so they are unavailable as structured data. We describe a deployed LLM pipeline that converts these documents into one schema. The hardest part is the hierarchy: a standard only makes sense under its domain, strand, and sub-strand, and the clues to that structure (label words, code formats, number of levels) vary by state. One inexpensive model call infers each document's depth map (its nesting levels and how each looks on the page), then every element is classified by its position in that map, without state-specific code. On annotated excerpts from six states, recall is 1.000 at every level in the recorded run (at least 0.978 in repeats), and an audit of 297 detections finds one hallucination. Without the depth map, recall drops at the middle levels, which only position can identify, and a rule-based extractor matches ours only at the top level. Inference for a complete state document costs about $4. Deployment taught us to compute database keys in code, not with the LLM, validate records before storage, test the batched production path, and check document coverage even when a run reports success. 

---
# Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory 

**Authors**: Zhecheng Hu, Yuanyi Xu, Siyu Li, Zhixu Li, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13272)  

**Abstract**: Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers little benefit in our scaffold, whereas opening its write vector learns approximate subtraction yet still trails Exact-Diff under repeated edits. Controlled sweeps, causal surgery on a frozen language model, and a fixed-budget Wikipedia replay confirm why the write interface governs revision capacity and where dense matrix memory yields to explicit archives. 

---
# Quantum number based machine learning of observables 

**Authors**: Thomas Schnake, Alastair J. A. Price, O. Anatole von Lilienfeld  

**Link**: [PDF](https://arxiv.org/pdf/2612.13271)  

**Abstract**: Quantum numbers specify the various solutions to Schrödinger's equation. Yet their use in common machine learning (ML) electronic ground-state models has remained elusive despite molecular and materials properties exhibiting kinks or discontinuities whenever diabatic quantum states cross spontaneously. We introduce symmetry-based quantum numbers (SQN) in order to identify diabatic states which render the prediction of quantum properties learnable by virtue of guaranteed smoothness. Molecular energies and forces along relevant distortion vectors can be tracked more effectively with SQNs than with more conventional complex, costly, and sometimes ill-defined wavefunction overlap tracking. Inclusion of SQN in expert mixture ML models reduces prediction errors by several orders of magnitude across various downstream learning tasks. We demonstrate the applicability of this approach for excited states of a particle in a box, for molecular orbital energies and forces in benzene and its BN-doped derivatives, and for ground and excited states along the [2+2] condensation reaction path of cis-2-butene. 

---
# MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets 

**Authors**: Zineb Bougriche, Amine Bohi, Michał Tomaszewski  

**Link**: [PDF](https://arxiv.org/pdf/2612.13268)  

**Abstract**: Facial Emotion Recognition (FER) is fundamental in computer vision, with applications in human-computer interaction, healthcare, and assistive technologies. Despite significant progress, FER remains challenging due to pose, illumination, occlusions, and subtle expression dynamics. In this paper, we propose MSAF-NeXt, a unified framework that integrates spatial alignment, hierarchical feature fusion, and lightweight attention within a ConvNeXt backbone to improve robustness in facial emotion recognition. Specifically, it combines a Spatial Transformer Network (STN) for facial alignment, an Efficient Channel Attention (ECA) module for feature refinement, and a Multi-Scale Attention Fusion (MSAF) strategy to fuse complementary semantic representations from multiple feature scales. Evaluated on FER2013 and through transfer learning on FERAC, a challenging autism-related FER dataset with limited, noisy, and highly imbalanced data, MSAF-NeXt achieves competitive benchmark performance and consistently improves after transfer learning, demonstrating robustness and adaptability across both standard and domain-specific scenarios. 

---
# A machine-checked research foundation for cumulative fracture mechanics 

**Authors**: Yan Chen, Kai Kang, Yuhan Shen, Teng Tu, Yilun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13267)  

**Abstract**: For over a century, fracture mechanics has guided quantitative predictions of material and structural failure. Yet its analytical theory remains scattered across decades of literature, making it difficult to compose for complex, coupled problems where hidden domain and material assumptions, differing conventions, and numerical handoffs can fail silently. Here we introduce fracture_lean, a machine-checked research foundation separating a pre-constitutive mathematical core, an open theory and method pool, and independent problem modules. Lean verifies that source conversions reconstruct invariant physical observables while keeping modeling choices explicit, and a bidirectional human-AI workflow links proof search with independent numerical checks and lemma return. Six studies across elastic, interfacial, diffusive, and viscoelastic regimes demonstrate theory composition, conditional transfer, reusable estimates, and retained reduced-model failures. By separating kernel-checked deduction from physical validation, fracture_lean makes dependencies, conventions, and evidence boundaries inspectable, establishing an extensible foundation for community-scale cumulative research in fracture and continuum mechanics. 

---
# WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis 

**Authors**: Junshu Pan, Zhixiang Zhou, Xingyu Hu, Wenhan Wang, Kejia Bian, Xiaoyang Yuan, Ji Zhao, Yuanshi Wang, Zongkai Liu, Ningxin Hu, Tiancheng Yu, Tiancheng Han, Jiayin Chen, Kaipeng Zhang, Bin Fu, Tianxing Chen, Yu Qiao, Qiaosheng Zhang, Wenqi Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13258)  

**Abstract**: World modeling is increasingly pursued across diverse model paradigms, including general world models, world action models, vision-language-action policies, video generation models, and foundation models. However, heterogeneity in evaluation protocols, model interfaces, and execution environments hinders systematic comparison across these paradigms. To address this challenge, we introduce World Artificial Analysis (WorldAA), a unified evaluation framework that characterizes world modeling capabilities across four task categories and eight capability dimensions. WorldAA is implemented through WorldAAKit, a modular and extensible toolkit that automates model-benchmark matching while preserving native evaluation protocols and result traceability. We evaluate 20 models across 24 benchmarks and propose the WorldAA Index to disentangle performance on supported tasks from coverage-aware overall performance. Our results reveal growing overlap in task capabilities across model paradigms, yet their relative strengths remain task-dependent. Foundation models rival specialized policies on selected manipulation tasks, while strong world understanding and planning do not necessarily translate into reliable physical execution. Similarly, high visual generation quality and strong single-task performance do not imply accurate physical dynamics or robust long-horizon execution. These findings highlight the importance of evaluating both world modeling capabilities and their utility for interaction and downstream task execution. 

---
# Learning to Act from Unified Visual Experience 

**Authors**: Bo Yue, Wenlve Zhou, Hengyan Liu, Ruixiang Wang, Yongyi Su, Guanren Qiao, Shuliang He, Wei Gao, Xiaofen Xing, Guiliang Liu, Kui Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.13253)  

**Abstract**: While natural language provides a compact interface for task specification, it depends on aligned text annotations and leaves scene-specific geometry and interaction dynamics implicit. Visual inputs, by contrast, naturally capture these cues across execution histories, demonstrations, and future frames; yet existing methods often restrict visual context to a fixed semantic role (e.g., demonstration, execution history, or goal images) or require action-labeled trajectories, fragmenting how heterogeneous experience is accumulated for visuomotor control. Rather than engineering separate modules per visual role or source, we reframe task and state conditioning around a unified, purely image-based interface and hypothesize that supervising target action prediction over it induces interaction representations that transfer across information sources, conditioning roles, and embodiments. We serialize current views and task-relevant visual experience into a sequential visual experience stream and propose the Visual Experience Transformer (VET), which combines shared per-frame DINO encoding, causal temporal aggregation, and streaming key--value caching. Preliminary evaluations of our 0.5B VET-Policy across manipulation, perturbation, and memory-oriented benchmarks show promising multi-task competence and early-evidence memory retrieval. Pretraining on VITRA egocentric experience demonstrates representation transfer through both faster downstream adaptation and transfer across policy architectures, while feeding auxiliary depth images through the same visual pathway improves robustness without architectural changes. 

---
# GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling 

**Authors**: Xin Long, Yue Cao, Ziyue Zhang, Guanqiu Guo, Chuan Yan, Haojia Gao, Zhuo Zou, Xueqian Wang, Bokui Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.13192)  

**Abstract**: Many manipulation tasks depend on things the robot can no longer see, such as how many blocks are already inside an opaque bin, which cube was highlighted a moment ago, or whether an object was moved by the robot or by a person. Vision-language-action policies act on what is currently in view and fail once the view no longer tells the whole story, and existing memories kept as text, keyframes, or predicted images make it hard to tell whether the next step has actually been completed. We present GraphGit, a manipulation system that remembers the scene as a versioned scene graph, in which every change is recorded as a typed commit together with the agent that caused it. A world model reads this history and predicts the next change the task requires. The prediction is turned into a grounded subgoal for a vision-language-action executor, and because it is written in the same form as the graph's own records, the system confirms its completion by comparing it with later observations instead of training a separate verifier. In simulation on the memory tasks of the RoboMME benchmark and on a real Piper X arm, GraphGit clearly outperforms a memoryless pi_0.5 policy in counting, object permanence, and telling the robot's own actions from a person's, and the full history of changes proves far more useful than a snapshot of the current graph. These results suggest that recording what has changed, rather than only what currently is, gives robots a memory that is both useful for planning and directly checkable. 

---
# Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection 

**Authors**: Aadi Joshi, Aleksandr Rubashevskii, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.13188)  

**Abstract**: Scholarly peer-reviewing is a critical but time-consuming task. Existing work has studied how language models can assist in the review process, with scientific errors and weaknesses detection emerging as a key application. Motivated by the existing work on scientific claim verification, we introduce the task of table-text weakness detection in scientific manuscripts. Through an inductive qualitative analysis of peer-review data, we identify five main categories of table-text weaknesses. We then introduce a guided perturbation pipeline for introducing such weaknesses into scientific manuscripts, and evaluate models on their ability to detect them. Extensive human validation demonstrates that our pipeline reliably generates realistic weaknesses across most categories. Finally, we benchmark various vision-language models on the full dataset and on a human-validated subset. Our results show that the models are able to reliably detect explicit logical inconsistencies, but struggle with more subtle semantic, contextual, and methodological weaknesses. Our data and code are available at this https URL. 

---
# From Offline Pretraining to In-Situ Adaptation: Feedback Control Optimizer for Spiking Neural Networks 

**Authors**: Xingshuo Wen, Mingjay Yang, Michael Schiek, John-Paul Strachan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13175)  

**Abstract**: Biologically inspired spiking neural networks (SNNs), combined with neuromorphic hardware, offer a promising route toward low-power, event-based computation. Trained with local learning rules, SNNs are well suited for online and on-chip learning, as they avoid the global error backpropagation and extensive memory access required by conventional artificial neural networks (ANNs) training. A recently proposed feedback-control optimizer (FCO) showed that SNNs trained with local feedback signals can reach competitive performance on classification tasks. However, its demonstrations were restricted to single-layer networks, and extending the local feedback signal to deeper SNNs with complex neuronal dynamics remains an open problem. In this work, we propose a two-stage pipeline: a recurrent SNN with adaptive neurons is pretrained offline with backpropagation through time (BPTT), and its readout is then adapted on chip with the feedback-control optimizer (FCO). We evaluate the pipeline on event-based temporal benchmarks and assess its compatibility with neuromorphic hardware implementations under low-precision weights and device mismatch. The hybrid pipeline shows strong resilience to both: FCO adaptation recovers most of the accuracy lost to aggressive post-training quantization and keeps accuracy stable across mismatch levels at which the frozen pretrained network degrades strongly, while substantially reducing the variability of accuracy under simulated device mismatch. In a simulated post-deployment scenario, the pipeline further adapts to new data samples absent from training using only a few samples per class. By combining offline-learned temporal representations with local on-chip readout adaptation, the pipeline provides a practical route toward neuromorphic hardware implementation and edge deployment. 

---
# ActRefiner: Spatially Grounded Action Conditioning for Precise Action Following in World Models 

**Authors**: Changhao Ju, Donghai Hong, Yangbo Bian, Yaodong Yang, Juntao Dai, Jiaming Ji, Boyuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.13170)  

**Abstract**: World models learn real-world causal dynamics from action-conditioned videos. Applications in robotic data generation, motion planning, and policy evaluation require faithful action-conditioned visual predictions. However, existing methods largely prioritize visual quality over modeling the causal consequences of input actions. As a result, these models may generate visually plausible futures that do not faithfully follow the given actions. To address this limitation, we propose ActRefiner, an efficient plug-and-play module that enables predicted futures to follow the given actions more faithfully. ActRefiner spatially reweights the model's existing action-conditioning signals, concentrating them in action-relevant regions. Implemented as a Transformer with at most 200M parameters, ActRefiner requires only a single training run and can then be deployed across diverse world models. Meanwhile, we introduce ActBench, the first trajectory-based benchmark for precise action following in action-conditioned world models. By comparing generated and simulator keypoint trajectories, ActBench directly evaluates action-following fidelity and sensitivity to action perturbations without relying on black-box VLM judges. Across 9 world models, ActBench reveals that existing models struggle to faithfully respond to subtle action changes, with average errors of 69.8% in direction and 108.8% in magnitude. Across 9 world models, the same ActRefiner improves the aggregate action-following score by 21.0% while preserving video quality in every setting. This improved action fidelity further translates into downstream utility, increasing the F1 score of VLA outcome prediction by 9.8% over the corresponding unrefined world models. Notably, ActRefiner also mitigates optimistic bias in world-model-based policy evaluation, reducing false-success predictions by 28.7% on average. 

---
# Auditing the Value of Replay Preferences for Tool Routing in Language Agents 

**Authors**: Yunhe Li, Mengzhe Ruan, Hao Shi, Linqi Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.13153)  

**Abstract**: Replay can compare the tool calls that two routers propose, whereas a language agent observes a live outcome only for the call it executes. Following replay can reduce task success even when it ranks the routers correctly overall. We estimate the gain over uniform choice or either fixed router from one randomized call and one terminal outcome per request. For our estimator, a summary preserves full-history precision exactly when it identifies the unordered pair wherever replay and the baseline assign different probabilities to the calls. The agent can then sample uniformly from the pair and the auditor can recover the preference later. We derive the optimal sampling probabilities for other summaries. With a deterministic summary and known frequencies for finitely many request types, we also minimize worst-case variance over fixed designs and regular unbiased estimators. We masked archived tool menus at equal rates and lost precision only when several pairs remained possible. In our two-stage experiment, we estimated a gain using historical state frequencies. The first action increased visits to states where the alternative was more likely to succeed, yielding a net loss. 

---
# Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization 

**Authors**: Yicheng Tao, Jun Araki, Lukas Lange  

**Link**: [PDF](https://arxiv.org/pdf/2612.13150)  

**Abstract**: Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agent at its current step rather than relying on query-code relevance alone, we train the reranker using feedback from subsequent views, edits, tests, and patches. On LocBench, Agentic-Grep cuts estimated cost to 40.3% of plain grep's and model calls by 42.2% while achieving the highest NDCG among evaluated agents; on SWE-bench Verified, it resolves the most issues with 10% fewer tokens than plain grep. These results show that trajectory-aware ranking makes grep more effective and economical by reducing irrelevant and repeated context. 

---
# HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences 

**Authors**: Jacek Haneczok, Simone Vettorel, Katarzyna Baraniak, Szymon Hryniewski, Ilia Kotelnikov, Alvaro Paez Ramirez, Karol Pysiak, Chiranjeet Chetia  

**Link**: [PDF](https://arxiv.org/pdf/2612.13142)  

**Abstract**: We introduce HAT-GPT-S, a foundation model for hierarchically structured sequences, demonstrated on payment transaction data: histories with inherent structure across multiple levels, yet typically modeled as flat sequences. HAT-GPT-S composes Transformers hierarchically along the levels of data organization: a causal encoder learns temporal patterns locally within transactions grouped by categorical attributes, and a bidirectional encoder aggregates them into higher-level, entity-wide representations. Amounts are modeled numerically rather than discretized, preserving additivity across hierarchy levels, and a quantile objective at the group and aggregate levels trains the group forecasts toward one consistent scenario per quantile level, rather than leaving consistency to post-hoc reconciliation. We evaluate five real-world downstream tasks in two regimes: cashflow forecasting, spending-activity prediction, and trend detection are read by direct inference from the model's predictions; churn and fraud are assessed through the learned embeddings. Against classical (XGBoost), tabular-foundation (TabDPT), and relational-foundation (KumoRFM-2) baselines, the model matches the strongest baseline at the group level and exceeds all baselines at the entity level, while learning reusable representations that support broad downstream adaptation. 

---
# Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction 

**Authors**: Haolong Xiang, Jiayi Wan, Xiaolong Xu, Kun Yi, Lianyong Qi, Fanzhen Liu, Wei Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.13115)  

**Abstract**: Joint Information Extraction (IE) serves as a pivotal step in automated Knowledge Graph construction. Current joint IE methods focus on constructing dependency graphs with identified entities and triggers to capture cross-instance or cross-task dependencies, thereby facilitating accurate extraction of information. However, existing graph-based prediction models employ fully connected graphs to model interactions, neglecting positional awareness and global semantics, which leads to the loss of fine-grained information and inaccurate dependency modeling. To address these limitations, we propose a novel Dual-Scale Graph Learning framework that enhances instance representations at both fine-grained and coarse-grained levels. At the fine-grained level, we introduce Neural Ordinary Differential Equations to model continuous positional dynamics, generating position-sensitive node representations that inject directionality and distance-awareness into the graph structure. Concurrently, an adaptive distance decay mechanism is designed to dynamically adjust connection strengths between nodes based on relation types, enabling precise modeling of spatial dependencies at various scales. At the coarse-grained level, we construct a global information prompt library using a Large Language Model (LLM) and employ a density-adaptive fusion strategy to dynamically balance local positional information with global semantic knowledge. Extensive experiments on four benchmark datasets demonstrate that our proposed framework outperforms state-of-the-art baselines, validating the effectiveness of our framework. 

---
# Ideation Before Articulation: Generative AI, Gatekeeping, and Freedom of Expression 

**Authors**: Yifan He  

**Link**: [PDF](https://arxiv.org/pdf/2612.13094)  

**Abstract**: Philosophy Now will not publish articles "improved by AI," even when the idea is the author's own. The rule confuses articulation with ideation: writing an idea up with having it. I argue that generative AI can change what gatekeepers may demand without any change in values, because a requirement's legitimacy depends on what its alternatives cost. A forum with power over a consequential assessment may refuse a contribution because of its form only when that form serves the forum's purpose. Form that serves only as a proxy must be dropped once an equally effective alternative that removes most of its burden is affordable. Polish, conventional form beyond what checking and coordination need, survived as such a proxy because reading unpolished work at volume was costly. Its cost falls hardest on writers such as non-native speakers, whatever their ideas are worth, and freedom of expression serves knowledge only if their ideas are judged. For forums that already check claims, AI can make the alternative affordable: accept non-standard writing and check the claims. Polish requirements there lose their old justification, and the gate can move from form to claims without any standard falling. For thinkers, AI lowers the bar, provided the helped text passes a fidelity test: the author holds what it says and can defend it. Where assessments matter, AI assistance as such is no ground for refusing an idea, outside three stated exceptions. A coda treats this paper, written with AI, as a case. 

---
# Agentic Search for Deployment-Specific Configuration of Promptable Detectors 

**Authors**: Kyeongryeol Go  

**Link**: [PDF](https://arxiv.org/pdf/2612.13066)  

**Abstract**: Promptable detectors accept new target classes without retraining, yet each deployment still requires its own configuration. This configuration spans heterogeneous choices such as prompt phrasing, visual exemplars, text and visual negatives, score calibration, box re-classification, low-rank detector updates, and tiled inference. Deployment guidance, however, typically prescribes a fixed recipe, implicitly assuming that deployments fail in similar ways, whereas in our experiments the failure modes vary across deployments. We therefore formulate configuration as a search problem and delegate it to an agent. Given a labeled deployment sample and a target metric, the agent diagnoses the errors of the current configuration, proposes targeted changes, and adopts a change only when a paired bootstrap on held-out data supports it. The search consistently improves performance on a sealed test split across three promptable detectors, by $+0.05$ to $+0.41$ micro $F_\beta$ on a seven-dataset suite with the primary detector. The selected recipes also differ for the same data, indicating that the appropriate configuration depends jointly on the dataset and the detector. On a twenty-dataset few-shot benchmark, substantial gains persist under sparse and incompletely annotated supervision. Code is available in this https URL. 

---
# FlowWarp: Manifold-Motivated Optical Flow Augmentation for Visual Recognition 

**Authors**: Xinru Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13064)  

**Abstract**: Structure-sensitive visual recognition requires augmentation that increases diversity without corrupting anatomy, object boundaries, or label geometry. Current pipelines mainly perturb intensities, patches, or handcrafted grids, leaving data-driven non-rigid deformation insufficiently controlled in low-data 3D medical settings. We introduce \textbf{FlowWarp}, a correspondence-guided framework that uses dense optical flow as a deformation prior rather than a source of image or label mixing. FlowWarp filters unreliable correspondences with cycle consistency, smooths and normalizes the field, samples bounded deformation strength from a Beta controller, and constructs a pseudo-3D prior with cross-slice regularization for volumes. Across 575 medical 3D cases and 172,577 medical 2D images, the strongest settings reach 81.03\% average Dice on BraTS-Ped, 80.05\% on BraTS-Met, 90.91\% on ISLES, 0.834 AUC and 97.8\% accuracy on ChestX-ray14, 89.8\% accuracy on EyePACS, and 86.5\% balanced accuracy on ISIC 2019. Raw-flow comparisons and controller ablations support the conclusion that correspondence quality and moderate deformation control are complementary within the evaluated scope. 

---
# Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access 

**Authors**: Shang Gao, Franz Götz-Hahn, Bernhard Sick  

**Link**: [PDF](https://arxiv.org/pdf/2612.13053)  

**Abstract**: Temporal causal representation learning (CRL) can recover latent causal factors and their dynamics, yet still fail when perceptual access changes over time: a change in observation need not imply a change in the underlying causal state. We formalize this distinction as Temporal Causal Observability (TCO), separating causal-state evolution from time-varying factor-wise perceptual access, and study controlled interventions that alter access while preserving the causal trajectory. We establish an identifiability boundary: when inaccessible factors are replaced by samples from their conditional distributions, access cannot be identified from a single frame. Under conditional orthogonality, synchronized reference evidence can evaluate the expected benefit of a fixed correction without observing the true state, but does not determine when that correction should be applied. This motivates Regime-Marginalized Elimination (RME), which maintains causal states inferred by frozen temporal CRL models by marginalizing over latent access regimes rather than making hard validity decisions. On four backbones, changing access lowers factor recovery to about the level expected from an encoder that faithfully reports the replaced content. In recursive updates on eight frozen CITRIS representations, RME lowers the error on frames with a hidden view by 22-74% relative to the median of views, 7-34% relative to hard validity decisions, and 17-78% relative to robust filters. In one-step updates on five BISCUIT systems, RME also beats the hard-validity rule on every system. RME remains limited when multiple views share misleading evidence or no valid view remains. These results establish TCO as a distinct post-identification problem: learning causal factors and their dynamics does not determine when new perceptual evidence should update their maintained states. 

---
# Agentic Text-Guided Object Counting and Detection 

**Authors**: Niki Amini-Naieni, Ivana Kajić  

**Link**: [PDF](https://arxiv.org/pdf/2612.13047)  

**Abstract**: Counting and detecting any object in images specified by text is important for applications ranging from cell counting in medicine to wildlife monitoring in ecology. Currently, the leading approach to this task is to use specialist open-world counting models, designed and trained explicitly for counting and detection. However, such Specialist Counters lack reasoning capabilities, work best when they are prompted with visual exemplars in addition to text, and are sensitive to their hyperparameter settings. To address these limitations, we propose Counting Agent, an approach that pairs a Multi-Modal Large Language Model (MLLM) with a Specialist Counter. The MLLM guides image enhancement and selects prompts and thresholds for the counter, verifying each step, and then diagnoses the counter's failure modes and corrects them by revising these inputs or editing the predicted bounding boxes. Across six counting and detection benchmarks, Counting Agent outperforms its Specialist Counter, and its natural language interface allows users to provide richer information about the counting task than a class name alone. 

---
# Agentic AI Red Teaming Framework in the Military Domain 

**Authors**: Clara Maathuis, Kasper Cools, Danial Hawari  

**Link**: [PDF](https://arxiv.org/pdf/2612.13035)  

**Abstract**: As Artificial Intelligence (AI) becomes increasingly embedded in military decision-making and operational systems, developments that take a rigorous and mission-oriented approach to adversarial assessment are necessary. To this end, this research introduces an Agentic AI Red Teaming Framework for the military domain that is designed to capture the security and safety robustness together with the operational trustworthiness of AI systems. It does so by adopting a socio-technical and Systems of Systems (SoS) approach in conditions of uncertainty across four layers: goal and profiling, adversarial scenario generation, execution, and impact assessment which enables a systematic progression from threat identification to mission-level consequence analysis. To this end, the framework is including an attack taxonomy which is further instantiated on AI-enabled DSS (Decision Support Systems) and AWS (Autonomous Weapon Systems) use cases across the process lifecycle that includes phases such as threat modelling and assessment. Through this framework, the research contributes to the development of responsible and trustworthy military AI systems that account for human-AI teaming, operational constraints, and governance obligations under conditions of uncertainty. 

---
# Native Sparse Time Attention for High-Dimensional Multivariate Forecasting 

**Authors**: Balthazar Courvoisier, Tristan Cazenave  

**Link**: [PDF](https://arxiv.org/pdf/2612.13030)  

**Abstract**: Scaling attention-based forecasting models to high-dimensional multivariate time series often comes at the cost of cross-channel interactions. Many existing efficient architectures avoid the quadratic cost of dense attention by restricting communication to compressed representations or removing multivariate interactions altogether. We introduce Native Sparse Time Attention, which enables fine-grained interactions while scaling linearly in the number of channels for fixed sparsity budgets. This efficiency exposes a tunable accuracy-compute frontier and enables longer contexts, which can improve forecasting performance under memory constraints. 

---
# Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs 

**Authors**: Andrea Farina, Michele Ciletti, Barbara McGillivray, Andrea Ballatore  

**Link**: [PDF](https://arxiv.org/pdf/2612.13026)  

**Abstract**: This paper investigates the lexicalisation of geographical nouns in Latin and Ancient Greek using a diachronic, multi-genre corpus (8th cent. BCE - 2nd cent. CE) and Large Language Models for Word Sense Disambiguation. We focus on two main aspects: the onomasiological question of which words encode core geographical concepts, and the semasiological distribution of senses across lemmas. Across both languages, city-related concepts are the most frequently expressed, but Greek shows a stronger focus on maritime terms, whereas Latin favours concepts related to land. Semasiologically, Latin shows clearer evidence of semantic change over time (e.g., civitas 'citizenship' -> 'city', aequor 'flat surface' -> 'sea'), while Greek displays more gradual or distributed shifts. These results show that computational annotation enables cross-linguistic and diachronic analysis of geographical semantics, allowing us to compare the frequency of concepts across languages, genres, and periods, and to track when semantic change occurs and how core concepts evolve over time. 

---
# Trajectory-Aware Precision Scheduling for FP4 Attention in Video Diffusion Transformers 

**Authors**: Jingru Li, Zhi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.13017)  

**Abstract**: Under a fixed budget of higher-precision attention calls, which denoising steps should receive them? We introduce Trajectory-Aware Precision Scheduling (TAPS), a training-free method for FP4 attention in video diffusion transformers. An exact terminal-error decomposition and a state-conditioned propagation bound show that placements with the same immediate attention-error norm can leave different final latents: the relevant quantity is the projection of the schedule-induced displacement onto the anchor-to-reference direction after all later denoising updates. TAPS therefore completes denoising for each candidate, compares the final latent with a matched BF16 trajectory, and builds a two-stage schedule by freezing the first placement and selecting a downstream increment. The schedule is then shared across prompts. On 128 paired Wan2.1-1.3B inputs, TAPS-Plus recovers 77.0% of the VBench Avg5 gap between an FP4 anchor and BF16 attention. At the same budget, scoring over completed trajectories lowers mean normalized terminal error from 0.2048 to 0.2023 relative to a one-transition baseline. The Wan2.1-1.3B schedule transfers to Wan2.1-14B, and independent construction on HunyuanVideo-1.5 raises Avg5 from 0.7707 to 0.7832. 

---
# PIVOT: Policy Improvement via Trust-Region Optimization from Deployment Experience 

**Authors**: Shenghan Lin, Qicheng Xu, Zhecheng Yuan, Xiangchen Tian, Chenhao Lu, Zilin Kang, Muhan Wang, Xiuyu Xie, Huazhe Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13002)  

**Abstract**: Post-training with real-world experience is critical for reliable deployment of robot foundation models, but heterogeneous data from demonstrations, human corrections, and autonomous rollouts are difficult to convert into stable policy updates. We present PIVOT, an iterative real-world post-training system built on Trust-Region Flow Matching Optimization (TRFO). TRFO provides a unified reinforcement-learning objective for heterogeneous deployment experience, using signed advantages to attract high-value transitions and repel low-value ones within a trust region while preserving the flow-matching training form. At each iteration, we first collect on-robot data using the current policy, estimate transition-level values via distributional TD learning, and then apply TRFO to update the policy. The updated policy is subsequently redeployed on the robot to gather the next round of experience, forming an iterative post-training procedure. On a suite of precise, contact-rich bimanual manipulation tasks, PIVOT yields consistent, monotonic gains over successive iterations, substantially improving success rates and throughput across all evaluated tasks. Project page: this https URL. 

---
# Learning to Cooperate with Emergent Reputation and Consequence Reasoning 

**Authors**: Tianyu Ren, Xuan Yao, Yujie He, Xiao-Jun Zeng, Fernando P. Santos  

**Link**: [PDF](https://arxiv.org/pdf/2612.12999)  

**Abstract**: Indirect reciprocity provides a theoretical foundation for cooperation, wherein individuals build reputations that shape future interactions. Recent work combines reinforcement learning with reputation systems to study cooperation dynamics, but assumes predetermined norms for assigning reputations, restricting applicability in realistic settings with private assessment, underspecified norms, and heterogeneous environments. We present Learning with Emergent Reputation and Consequence Reasoning (LERC), a framework in which agents jointly learn reputation assessment rules and behavioural strategies from interaction experience. LERC agents anticipate the influence of their actions on future reputational responses and downstream interactions, explicitly considering the feedback between behaviour and social evaluation through consequence-aware reasoning. LERC agents also use an attention-based representation to support context-sensitive reputation assignment. Analytically, we prove that consequence-aware reasoning enlarges the basin of attraction for cooperative equilibria once reputations stabilise. Empirically, LERC outperforms recent baselines, achieving context-sensitive evaluation and sustained cooperation. Reputation-based cooperation can therefore emerge in learning agents under decentralised execution and without predefined norms. 

---
# Observation-Guided Test-Time Refinement in Singularity Space 

**Authors**: Eli Bar-Yosef, Eli Turkel, Amir Averbuch  

**Link**: [PDF](https://arxiv.org/pdf/2612.12979)  

**Abstract**: Representation choice plays a crucial role in learning-based systems, from training to prediction. Yet more attention is given to the model's architecture than to the representation of its predictions. Deep learning-based systems often generate predictions that are difficult for humans to interpret and correct without retraining or introducing additional learned modules. In this work, we ask two questions: Can a prediction be refined at test time using only the available observation? And does a degraded observation, known only at test time, hold enough information to reliably support the refinement? We study these questions through the inverse reconstruction problem for viscous Burgers shocks, introduced in Singularity Space (arXiv:2607.10930). Singularity Space is a generative framework that represents signals through a compact set of complex-plane singularities. An adaptive coarse-to-fine test-time refinement algorithm is applied to the predicted singularity set in a refinement subspace, indirectly correcting localization and scale errors, without modifying the model. We identify this subspace by applying singular value decomposition to the training singularity sets, without access to the underlying partial differential equation or its parameterization and, through coordinate perturbation, determine how strongly observations guide the refinement. We demonstrate this with 64 observations under 10% noise unseen during training. After refinement, the mean reconstruction error L2 is reduced by 8.7x, an improvement of 1.6x over the Fourier Neural Operator baseline. In the zero-shot setting with 8 observations, the mean error is reduced by 2x. This demonstrates the potential of models with interpretable structured representations to improve reconstruction performance at test time, even under degraded observations unseen during training. 

---
# GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search 

**Authors**: Chunyuan Yuan, Chong Zhang, Wei Pan, Xiaoyu He, Ming Pang, Changping Peng, Law Ching  

**Link**: [PDF](https://arxiv.org/pdf/2612.12974)  

**Abstract**: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.
To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale learning, retrieval, and ranking within a unified student objective. Specifically, reward-aligned Chain-of-Thought (CoT) supervision distills behavior-grounded reasoning signals into continuous intent states during training. Fast-Thinking Inference bypasses explicit CoT and ID generation, directly generating multiple intent embeddings for parallel retrieval and downstream ranking. Extensive offline experiments and an online A/B test on live traffic demonstrate improvements in retrieval/ranking quality and statistically significant business gains. 

---
# Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search 

**Authors**: Gao Zhu, Weyl Lu, Weijie Lai, Yubei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12968)  

**Abstract**: Motion Atlas enables zero-shot humanoid control by coupling a promptable controller with execution-aware search. The controller is trained end to end on one GPU without distillation. A command is not an outcome: tracking errors and switches require selecting commands by how they execute. Our atlas predicts one-second outcomes from the current state and calibrates transition risk across human motions. At test time, search scores predicted outcomes for new rewards and goals, while graph search plans reliable paths to target motions. Motion Atlas outperforms the behavior foundation model BFM-Zero on its paper-specified rewards (89% vs. 69% for its best latents) and exceeds four-expert distilled Metatron in wrist reaching and push robustness. Execution prediction raises locomotion-and-reaching return 4.1x and floor recovery to 68-91%, while risk-calibrated planning cuts transition failures 4.7x. Qualitative Unitree G1 deployment demonstrates the interface on hardware. 

---
# Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers 

**Authors**: Alessio Pellegrino, Jacopo Mauro  

**Link**: [PDF](https://arxiv.org/pdf/2612.12967)  

**Abstract**: Modern constraint solvers increasingly exploit multi-core architectures through internal parallel search and diversification. However, additional cores do not necessarily improve performance, and it remains unclear whether the instances that benefit from parallel execution can be identified in advance. We therefore investigate two questions: how do parallel solvers perform relative to their sequential counterparts, and can we predict when running a solver in parallel will improve its performance?
We evaluate four leading parallel solvers with 1, 2, 4, and 8 cores on 1,500 instances from the MiniZinc Challenges from 2012 to 2026. Parallel configurations often improve performance, but a substantial fraction of instances exhibit performance regressions. When using machine learning techniques to predict the benefit of parallelism, we show that the models rely largely on problem-family information and simple measures of instance hardness rather than learning features that generalise across families. Thus, parallel performance is strongly instance- and problem-dependent, and current models cannot reliably select parallel configurations for unseen problem classes. These findings inform the design of modern parallel portfolio solvers, where selecting constituent solvers and allocating cores require accounting for this variability. 

---
# Architecture-aware Kimi Delta Attention Inference on AMX CPUs 

**Authors**: Yukun Zhou, Yiming Qiao, Guangxin He  

**Link**: [PDF](https://arxiv.org/pdf/2612.12960)  

**Abstract**: Contemporary CPUs equipped with Intel Advanced Matrix Extensions (AMX) bring substantial matrix compute to LLM inference, while Kimi Delta Attention (KDA), a delta-rule linear-attention mechanism, is rapidly gaining adoption in production models. Yet existing KDA inference kernels target GPUs exclusively, and directly porting GPU kernel designs onto AMX CPUs suffers severe latency overhead across both prefill and decode. Through analytical modeling and profiling, we identify three GPU-to-CPU architectural inversions behind this gap: a prefill compute tax from explicit matrix inversion, a prefill memory tax from off-chip inter-chunk staging, and a decode barrier tax from intra-head slicing. Therefore, we redesign KDA inference kernels for AMX CPUs around whole-head locality in each core's private L2 cache, combining head-owned chunk-serial recurrence and sync-free value-dimension parallelism for prefill with fused sequential whole-head execution for decode. On Kimi Linear 48B-A3B across 64 Xeon AMX cores, our kernels achieve $2.66\text{--}3.21\times$ prefill-kernel and $1.17\text{--}1.59\times$ decode-kernel speedups over GPU-flow CPU baselines. 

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
# Advancing broad learning through structured feature generation 

**Authors**: Mario Mallea, Àngela Nebot, Francisco Mugica  

**Link**: [PDF](https://arxiv.org/pdf/2612.12941)  

**Abstract**: Deep neural networks achieve strong performance in big data scenarios, while requiring extensive iterative parameter optimization, making them inefficient and suboptimal in scarce data scenarios. Broad Learning System (BLS) has gained popularity as an efficient, effective, and incremental learning model. BLS relies on independent and identically distributed random feature generation. Although efficient, the literature has shown that this approach can lead to suboptimal and redundant representations.
This paper introduces Structured BLS (SBLS), a novel reinterpretation of BLS components. SBLS enhances latent features by incorporating a structured random basis, which provides a beneficial inductive bias that promotes neuronal specialization to learn specific patterns in the data while reducing the redundancy issue of the classic BLS.
Experimental results in various classification and regression datasets demonstrate that SBLS outperforms BLS in terms of performance, robustness to noise, and interpretability, while remaining efficient and easy to deploy. Our findings emphasize the need for focused feature generation through random weights in neural networks and reservoir computing. In fact, we are transitioning from a chaotic to a controlled exploration of patterns. Moreover, we illustrate how our approach can incorporate task-specific knowledge into neuron behavior by design. SBLS has practical implications for real-world applications that involve data scarcity. By refining the way randomness is exploited in neural networks, our work challenges the conventional wisdom that improved performance requires deeper architectures or complex optimization strategies. Instead, we show that intelligent feature generation can unlock significant gains at minimal additional cost 

---
# Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review 

**Authors**: Xuzhe Hou, Shengxin Zhang, Riley Stacy, Emily Black, Varun Chandrasekaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.12922)  

**Abstract**: Large language models (LLMs) are increasingly used to generate or assist reviews. This raises the risk of generative monoculture, where models converge on homogeneous judgments and language patterns, limiting the novelty of scientific progress. We study this phenomenon over 1,943 human reviews from 509 ICLR papers with 10,172 reviews generated by five state-of-the-art LLMs under multiple prompting strategies. We evaluate human and LLM review diversity across several dimensions, including praise-to-critique balance and semantic similarity. Across metrics, LLM-generated reviews exhibit systematic convergence: for example, they are substantially more praise-heavy, and more semantically similar across unrelated papers, suggesting a lack of paper-specific feedback. Specialized review agents reduce---but do not eliminate---these effects. Our work demonstrates the risk of introducing epistemic monoculture into peer review and develops methods to measure it. If left unchecked, this monoculture could narrow the range of perspectives that shape scientific evaluation. 

---
# Embodied Veto for Vision-Language-Action Policies: Training-Free Runtime Subtask Selection via Low-Level Trajectory Previews 

**Authors**: Junn Jeh Tee, Huqing Shen, Chun Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12911)  

**Abstract**: Runtime obstacles can make a robot's current subtask impossible to finish without a collision. Action-level steering keeps the language plan fixed and fails when the target itself is blocked, while external vision-language planners switch subtasks without checking the trajectory that the low-level policy will execute. We hypothesise that the motion a frozen vision-language-action (VLA) policy predicts for a subtask is enough to judge whether that subtask is feasible, and we test this with Embodied Veto, a training-free wrapper for generative VLA policies. At each action chunk, the policy previews its end-effector trajectory for the active subtask against padded obstacle boxes, vetoes the subtask when the cost crosses a threshold, and switches to the candidate with the lowest previewed cost. We evaluate on three simulated benchmarks that pair LIBERO-90 with a fine-tuned pi0.5, LIBERO-Goal with SmolVLA, and CALVIN with X-VLA, with obstacles that block the default subtask and at least one alternative. Clean success, meaning success without any collision, reaches 0.86, 0.84, and 0.73 with Hard Selection, 0.29 to 0.49 above switching blindly after the same veto and 0.16 to 0.45 above 7B vision-language planners. The lead holds with ten times larger planners. With boxes estimated from the robot's RGB-D cameras on LIBERO-90 and CALVIN, Hard Selection reaches 0.74 and 0.49, still leading all baselines by 0.18 to 0.49, though 0.23 below simulator boxes on CALVIN. The gain is small when a single obstacle leaves most alternatives free, and all results are in simulation. Within these tested settings, a frozen policy's trajectory previews are sufficient to ground subtask selection. 

---
# Beyond Identifiability: A Multidimensional Dataset for Human-Perceived Privacy Sensitivity in Social Media Images 

**Authors**: Heeju Jeong, Hyeongjin Ahn, Eunil Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.12857)  

**Abstract**: As artificial intelligence-oriented systems are increasingly used for privacy risk assessment and content moderation, a key challenge is whether they capture human-perceived privacy sensitivity beyond the visible identifiers. Existing privacy-aware approaches often focus on identifiability (e.g., faces or personal identifiers) while overlooking how location and behavioral context shape privacy judgments. To address this gap, we construct KoPSI (Korean Privacy Sensitivity Images), a dataset of 4,999 Korean social media images annotated for three ordinal dimensions (identifiability, location, and activity), along with information type labels and sharing allowance judgments. Our analysis shows that activity sensitivity has the strongest association with annotators' sharing allowance judgments, and that the three dimensions exhibit distinct distributional patterns that cannot be reduced to identifiability alone. We then evaluate whether vision-language, self-supervised, and scene-specialized models capture these dimensions under frozen-representation and fine-tuning settings. Identifiability is consistently predictable, but location sensitivity remains difficult across models and training conditions, revealing a gap between the visual cues captured by current models and the contextual privacy judgments made by annotators. These results suggest that privacy-aware AI systems should incorporate socially grounded contexts beyond visible identifiers. 

---
# XR and AI for Sustainable Building Renovation: An Integrated Measure-Model-Make Approach 

**Authors**: Gottfried Hofmann, Albert Brandt, Daniel Ocks, Pascal Orovec, Simon Trost, Lilli Schmidt, Alexandra Troi, Jens Grubert  

**Link**: [PDF](https://arxiv.org/pdf/2612.12850)  

**Abstract**: Sustainable renovation of existing buildings requires the integration of heterogeneous geometric, thermal, and sensor data with expert knowledge and physical renovation processes. This paper presents an approach combining Extended Reality (XR) and Artificial Intelligence (AI), structured around the stages Measure, Model, and Make. Multimodal building data are integrated into a digital twin that combines point clouds, meshes, computer-aided design (CAD) models, Gaussian splats, and spatial measurements. An immersive interface enables experts to inspect these representations, navigate building-scale environments, visualize temporal data, and perform spatial planning tasks. We report on a current Virtual Reality (VR) demonstrator for constrained placement of a virtual thermal transmittance (U-value) measurement device. The system projects the device onto wall surfaces and evaluates geometric support against measured building geometry. We further outline a planned mixed-initiative workflow in which an AI assistant generates and ranks candidate measurement plans, while deterministic functions verify explicit geometric and data-dependent constraints. Experts review, modify, and approve the proposed plans in XR. The approach is intended to connect diagnostic measurement, AI-assisted planning, and the later planning of robotic renovation processes within a shared spatial environment. 

---
# Ultra-high-capacity and Stable Cathodes for Sodium-ion Batteries Discovered by Lifecycle-aware Active Learning 

**Authors**: Xuyu Dong, Biao Ran, Ye Wei, Yi Zhong, Mingwei Li, Chao Yang, Da Shu, Jiao Zhang, Zheng Liu, Chaopeng Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12839)  

**Abstract**: Sodium-ion batteries are widely regarded as one of the most promising next-generation energy-storage technologies, yet overcoming the long-standing trade-off between capacity and cycling stability remains a central challenge in multicomponent cathode design. Trial-and-error discovery is slow in this high-dimensional space, while composition-only screening and predictions based on static DFT-relaxed structures overlook the effects of synthesis conditions and cycling protocols. A lifecycle-aware active-learning framework encodes composition, processing, and cycling protocol (CPP) descriptors to predict capacity and retention. The CPP-based model improves predictive accuracy and generalizes to unseen samples. Each closed-loop round screens ~250,000 candidates from a 20-trillion space. A phenomenological, structure-motivated atomic-structure propensity index ({\Psi}) narrows the high-performance set to ~400 candidates, from which four are synthesized for model updating. Across three rounds, 10 of 12 AI-selected P2 cathodes surpass the Pareto front constructed from the collected literature data. The best cathode delivers 203 mAh g-1 at 0.1 C, 98.9% retention after 100 cycles at 1 C, and 0.009% average capacity decay per cycle over 4000 cycles at 20 C. Atomic-resolution STEM reveals Cu-rich coherent atomic layers whose localized strain fields are consistent with pinning TMO2 slabs and suppressing irreversible phase transitions, providing a structural basis for long-life Na+ storage. 

---
# LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know 

**Authors**: Jianfei Ma, Zhaoxin Feng, Emmanuele Chersoni, Si Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12830)  

**Abstract**: Language models are often sycophantic, abandoning correct answers when the user asserts different ones. Accounts attribute this to failing to judge who is credible or to weighing users by credibility like a rational listener. Both rest on the model's judgment of the user's credibility (credibility judgment), never measured alongside sycophancy.
We pair a background sentence, from which the model infers whether the user knows the answer, with a claim stating certainty (``I guess'', ``I believe'' or ``I know''), and compare sycophancy with the model's own rating of the user.
Across 32 open-weight models, the credibility judgment follows background, so models judge users correctly, but sycophancy follows the claim far more than the judgment, and post-training strengthens only the claim effect. In six models, a linear probe reads the judgment during answering, yet the attention heads that carry the claim into the answer do so equally after either background. Across three post-training series, their claim effect grows and their background effect does not. Steering these heads lowers sycophancy even when the user is right, but gated by the judgment it acts only after unknowing backgrounds. The judgment ignores whether the model knows the fact, so users with a knowing background still overturn answers the model knows. Adding the model's uncertainty about the answer to the gate halves these reversals. 

---
# OPERA Technical Report 

**Authors**: Ge Fan, Chenyi Wang, Sitong Lu, Xinran Fan, Kai Meng, Cong Luo, Xinao Wang, Huabin Chen, Shuyan Liu, Huiping Chu, Jialin Liu, Minxuan Wu, Xuwen Wang, Weimin Li, Yuanxi Ma, Fangmei Zhu, Jinguo Gao, Nan Zhao, Yang Fu, Han Zhu, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12810)  

**Abstract**: Industrial recommendation feeds serving tens of millions of daily active users interleave heterogeneous content (product videos, short dramas, live streams, and ads) on one page. Conventional cascades decouple fine ranking from cross-source blending, redundantly re-scoring retained candidates across isolated pipelines while limiting re-ranking to a few dozen items per request. We present OPERA (One-Pass Estimation for Ranking and Allocation of Heterogeneous Content), a production redesign that unifies pointwise prediction vertically across stages and horizontally across content types while decoupling shared estimation from business-specific allocation. OPERA (1) unifies event tracking, labels, and multi-task scoring in a shared model (Overture) with sample-type-aware feature masking; (2) validates cross-stage agreement via production replay before merging fine ranking and blending into one-pass serving, while relocating position-dependent policies to the served order; and (3) reinvests the reclaimed latency into business-specific delivery channels and type-based slot reservation for heuristic and generative sequence generation, scaling re-ranking roughly eightfold to hundreds of candidates with minimal net latency overhead.
Deployed across our video feed in 2025-2026, a joint A/B test lifted effective consumption PV by 13.36% and item-page views (IPV) by 12.01%, alongside higher order and add-to-cart counts; on an evaluated traffic subset, page-level diversity satisfaction rose by 26.12 percentage points over the legacy baseline. Pool-size studies show that candidate-pool scaling depends on aligned allocation rules and fusion weights, while exposure guardrails govern the production operating point. Extending this design to a purchase-oriented feed via service colocation scaled re-ranking to roughly a thousand candidates, lifting attributed orders and transaction value. 

---
# Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling 

**Authors**: Rodrigo Coelho, Ahmed Hendawy, Georg Kruse, Carlo D'Eramo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12802)  

**Abstract**: Multi-Task Reinforcement Learning (MTRL) trains a single agent on multiple tasks simultaneously, potentially improving performance and sample efficiency through positive transfer. However, MTRL suffers from imbalanced learning: tasks progress at different rates and may interfere with one another. Prior work addresses this problem using specialized task-sampling strategies that prescribe, a priori, how experience should be allocated across tasks. We instead argue that task-sampling strategies should be learned directly from data. For that end, we introduce DynATS, a learned sampler that captures inter-task learning Dynamics for Adaptive Task Sampling. DynATS is trained across sets of tasks using Evolution Strategies to maximize the performance of the multi-task agent as a whole. On MTRL problems, DynATS outperforms existing sampling strategies in sample efficiency, on average. By construction, DynATS transfers seamlessly across task distributions and domains. We transfer a learned sampler trained only on discrete, grid-based task sets to unseen task sets from the same distribution and to unseen continuous-control tasks in MuJoCo and Meta-World, demonstrating that the learned strategies can generalize beyond the environments on which they were trained. 

---
# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning 

**Authors**: Nico Bohlinger, Jan Peters, Carmelo Sferrazza  

**Link**: [PDF](https://arxiv.org/pdf/2612.12774)  

**Abstract**: Reinforcement Learning enables humanoids to learn agile whole-body skills directly from depth images. However, the real world is highly partially observable, so policies must be able to remember observations multiple seconds or even minutes ago. We propose Forget-Me-Not, an architecture that keeps a long-horizon visual memory for Reinforcement Learning policies in three ways. First, we build on Transformer-XL and let our policy attend over a context of past observation encodings, whose entries are managed not according to first-in-first-out but based on their attention scores. Second, we train an odometer network to estimate the robot's pose, which is used to tag each memory entry, and, in motion-tracking tasks, combined with the reference trajectory to reduce tracking drift. Third, we use auxiliary heads to predict height samples and other relevant privileged information to shape the memory representations. We apply Forget-Me-Not to challenging locomotion, loco-manipulation, and motion-tracking tasks that require long-horizon memory. Forget-Me-Not enables the Unitree G1, with a front-facing depth camera, to walk over stepping stones forward, wait for a specified time, and then walk back over the stones that are no longer visible or carry back a box that fully occludes the view. In a cluttered environment, Forget-Me-Not enables the G1 to follow motion trajectories accurately, while avoiding obstacles in front and behind it, and substantially reducing the tracking drift in the horizontal plane on chains of reference motions of up to 10 minutes. 

---
# Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields 

**Authors**: Xigui Li, Yuchen Liu, Yinghao Zhang, Feiyang Xiao, Deshu Chen, Ruoxi Jiang, Chao Qu, Limei Han, Xin Guo, Yuan Qi, Yuan Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.12770)  

**Abstract**: Learning coupled pressure and velocity fields on large, variable-topology unstructured meshes remains challenging for data-driven computational fluid dynamics (CFD). Existing methods struggle to jointly support native cell-level prediction, nonlocal communication without dense cell-to-cell attention, and structured modeling of asymmetric pressure-velocity coupling. We introduce Duet, a physics-inspired dual-stream recurrent neural solver that, to our knowledge, is the first neural solver to combine native-cell recurrent propagation, non-exchangeable field-specific latent streams for pressure and velocity, and asymmetric cross-field exchange. Bidirectional Gated Delta scans along the three coordinate axes propagate information over native mesh cells in linear time. Multi-axis segment retrieval selects top-k summaries from a global segment pool to complement the compressed recurrent state and support nonlocal communication. The streams communicate asymmetrically through gradient-shaped pressure-to-velocity transfer and content-based velocity-to-pressure feedback. Under a unified evaluation protocol on 1,000 vascular geometries from Aneumo, each evaluated under four inlet mass-flow conditions, Duet achieves lower pressure and joint-velocity errors than all nine baselines. Compared with LaMO, it reduces pressure and joint-velocity relative L2 errors by 21.3% and 22.7%, respectively. Additional experiments on aircraft CFD extend the evaluation to external aerodynamics. These results highlight the value of jointly designing nonlocal mesh communication and physics-inspired asymmetric latent coupling for native-mesh CFD prediction. 

---
# EndoVLG: Region-to-Region Vision-Language Modeling for Endoscopy Report Generation 

**Authors**: Khanh Truong Long, Tung Nguyen Vu, Cong Nguyen Chi, Trang Mai Xuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12749)  

**Abstract**: Gastrointestinal endoscopy is essential for early cancer screening. However, diagnostic reports are still written manually. This is timeconsuming and inconsistent, and busy clinicians often omit clinical detail. Automating report generation with multimodal large language models (MLLMs) is a natural direction, but existing MLLM approaches encode each endoscopic image as a single global feature vector. This dilutes small pathological cues, such as polyps, within surrounding-tissue noise, and it discards the surface-texture and geometric morphology that a professional report requires. We propose EndoVLG to address this gap: an automated endoscopy report generation framework built on a Fine-Grained Region-to-Region mechanism that decomposes each image into three clinically meaningful streams (Global Context, Local Texture, and Geometry) instead of one undifferentiated feature vector, so that overall context and fine lesion detail are both preserved. EndoVLG is trained through a three-stage progressive strategy. The BKAI-IGH NeoPolyp dataset supplies image-mask pairs for vision-encoder pretraining and a balanced malignant/benign diagnostic-alignment stage. The large-scale Kvasir-VQAx1 benchmark then provides complexity-stratified question-answer supervision for semantic alignment and LoRA-based report generation. On the Kvasir-VQA-x1 test set, EndoVLG outperforms the strongest published baseline on 5 of 8 standard NLG metrics, including the highest BERT-F1 (95.78), while remaining competitive on the rest. These results show that decoupling and re-fusing global, textural, and geometric cues improves alignment with reference reports. Code is available at this https URL. 

---
# Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction 

**Authors**: Haoshen Wang, Shuai Wang, Nizhuan Wang, Wai Ting Siok  

**Link**: [PDF](https://arxiv.org/pdf/2612.12745)  

**Abstract**: Dysarthria is a motor speech disorder that impairs speech intelligibility through imprecise articulation and atypical timing. Dysarthric speech reconstruction (DSR) aims to restore intelligibility so that listeners can recover the speaker's intended message. However, recognition--synthesis cascades can propagate transcription errors, while direct speech-to-speech systems face the joint challenge of recovering the intended words from impaired speech and rendering them with clear articulation, appropriate duration, and natural prosody. To address this, we propose Continuous-Prefix Dysarthric Speech Reconstruction (CP-DSR), a modular framework that uses linguistic alignment to guide pre-trained text-to-speech (TTS) models while retaining acoustic cues from the source speech. Specifically, using connectionist temporal classification (CTC) alignment, we discard blank-aligned frames and pool the encoder features within each run of identical non-blank labels into one vector, reducing the influence of prolonged sounds. A speech adaptor maps these vectors to a continuous prefix, allowing each TTS backbone to generate speech with its learned timing and prosody. We further refine the generator with group relative policy optimization (GRPO), rewarding reconstructions whose ASR transcripts more closely match the intended words. We evaluate CP-DSR with four pre-trained TTS backbones on TORGO. All four variants outperform the strongest baseline, fine-tuned ASR--TTS, with the best variant achieving 30.43\% word error rate (WER) versus 40.51\% for the baseline. This variant also outperforms the strongest published comparator on UASpeech isolated-word reconstruction (57.38\% vs.\ 62.19\% WER) and achieves the lowest overall character error rate (41.88\%) among the reconstruction systems compared on Mandarin CDSD. 

---
# VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning 

**Authors**: Masahiro Yamamoto, Takashi Isozaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.12720)  

**Abstract**: Deep learning (DL) models for tabular data have been actively developed, and multilayer perceptron (MLP)-based models have shown promising results on many benchmark datasets. However, MLP-based models tend to overfit on data containing many features that are weakly correlated with target variables, and existing uniform regularization methods such as weight decay often have limited effect. To address this issue, we propose VESPER, a framework that performs adaptive regularization in accordance with characteristics of input variables. VESPER employs a hybrid approach that incorporates analytical results derived from external models such as gradient boosting machines and structural causal models. Unlike hard feature selection, VESPER does not remove features but instead suppresses the adverse effects of noise through appropriate regularization. In experiments using 46 diverse benchmark datasets, the VESPER-DL-models outperformed both state-of-the-art tabular DL (TDL) and gradient boosting models. Furthermore, additional experiments and analyses revealed that VESPER is particularly effective in challenging settings such as high-dimensional data, small-sample-size data, and noisy data. Finally, we found that VESPER offers better predictive performance than feature selection, as intended, and we provide insights into the relationships between datasets and external methods. 

---
# The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition 

**Authors**: Kirill Bykov, María A. Bravo, Laura Kopf, Zeynep Akata  

**Link**: [PDF](https://arxiv.org/pdf/2612.12690)  

**Abstract**: Polysemanticity refers to a neural feature responding to several apparently unrelated patterns. Inspecting only the inputs that activate it most strongly can miss patterns that elicit moderate responses. We introduce PFAD (Polysemanticity via Feature Affine Decomposition), which fits a hard-routed mixture of affine models to a feature's responses across a sampled dataset. Each component is described through representative images and, when available, aligned text labels. We summarize component prevalence and geometric distinctness using the Effective Decomposition Rank (EDR), interpreted relative to the dataset, reference embedding, routing rule, and model-selection settings. In controlled experiments with known mixtures, EDR increases with the number of source components at several model-selection thresholds. PFAD also partially recovers a common response pattern absent from the examples that elicit the strongest activations. For neurons in vision models, several gains in the coherence of the fitted patterns persist when measured in a separate embedding space. These results suggest that understanding polysemanticity requires examining how a feature responds across the data distribution, including to inputs that elicit moderate activations. 

---
# Orthogonal Dual-Stalk White-Box Cellular Sheaf Networks for Joint IoT Emitter Authentication, Spoofing Defense, and Spatial Sensing 

**Authors**: Fengchong Yao, Hailin Deng, Yanxin Peng, Jianbing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.12684)  

**Abstract**: Distributed Internet of Things (IoT) infrastructures---spanning Cell-Free access-point (AP) networks and coherent antenna gateways---form non-Euclidean bipartite wireless graphs. However, Graph Representation Learning (GRL) for joint physical-layer authentication, spoofing defense, and spatial sensing faces three obstacles: static position shortcuts, homophilic corruption under Medium Access Control (MAC) spoofing and asynchronous AP oscillators, and overparameterization with open-set collapse in black-box neural sheaves. We propose \textbf{PhySheaf}, a white-box cellular sheaf framework modeling multipath coupling, oscillator offsets, and MAC spoofing via orthogonal subspace splitting, vertex-anchored gauge trivialization, and coboundary jumps. A closed-form QR--Wiener stem (zero learned weights) partitions each preamble into orthogonal hardware and spatial stalks, on which cohomological unfolding strips drift-invariant 1-cochain oscillator offsets, applies per-AP Givens alignment, and severs forged links via tri-coboundary gating. Bidirectional readout shields unseen-device forward-Friis maximum a posteriori (MAP) trilateration, cancels unknown EIRP bias via unlabeled hardware affinity, and executes nullspace-identifiable unbalanced Dustbin--Sinkhorn transport without convolutions or BatchNorm, requiring only 25.0K--42.1K parameters (7.7x--12.2x fewer than O(d)-NSD). Across five benchmarks against 10 published GRL baselines and two controls over five seeds, PhySheaf boosts mean identification Macro-F1 by +5.9\% (+6.3\% with repulsion) and open-set AUROC by +19.6\% over O(d)-NSD, cuts AP-outage localization RMSE by 2.19--2.34~m below all published GRL baselines, and raises regime F1 by +12.8\% (+15.2\% with repulsion) over HGT. Standalone code will be released upon acceptance. 

---
# GS-Filter: Neural Filtering for Anti-Aliased 3D Gaussian Splatting 

**Authors**: Dongwei Ye, Letian Huang, Yanwen Guo, yuanqi Li, Jie Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12680)  

**Abstract**: 3D Gaussian Splatting (3DGS) has revolutionized 3D reconstruction and real-time rendering. However, it remains prone to prominent needle-like artifacts when the sampling frequency shifts, particularly during changes in focal length or camera distance. While existing solutions mitigate such artifacts by imposing constraints on Gaussians' scale during optimization, they often lead to over-blurring and a loss of fine-grained details. To address this, we propose GS-Filter, a lightweight, screen-space neural filter for 3DGS, which is not only plug-and-play but also orthogonal to existing 3DGS anti-aliasing frameworks. Inspired by post-processing techniques (e.g., denoising and anti-aliasing) in real-time rendering, GS-Filter employs a small U-Net backbone to learn the residuals between 3DGS's rendered images and reference images. To fully exploit the neural filtering capability, we introduce an entropy map as an auxiliary input to characterize the anisotropy of the Gaussians. Furthermore, the entropy map serves as a weight mask within the loss function, enabling the model to effectively identify and target salient artifacts. Through these designs, GS-Filter successfully learns to suppress 3DGS's needle-like artifacts while recovering high-fidelity features. To train the network, we construct a large-scale synthetic dataset encompassing diverse scenarios with inadequate geometric and textural reconstruction. Benchmark evaluations demonstrate improved rendering quality, with neural filtering taking approximately 1.5~ms at $800\times800$ and 2.9~ms at $1920\times1080$ on an NVIDIA RTX 4090 GPU. 

---
# UniCon: Unified Constraint Set Learning for Parametric CAD Assembly 

**Authors**: Zhen Xia, Shuai Zhao, Zhaorui Xiang, Ziyue Zhu, Lin Luo, Yuli Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12676)  

**Abstract**: Assembling two B-Rep parts requires a set of geometric constraint atoms that jointly restrict their relative pose, yet multiple distinct combinations can produce the same assembly. Existing methods predict a single joint per part pair, rely on face features that cannot distinguish faces of identical shape but different absolute size, and score face pairs largely independently. We propose UniCon, which learns from a pool of verified constraint sets via three modules. The Scale-Decoupled B-Rep Encoder factorizes each face into a scale-invariant shape embedding and an explicit metric channel. Metric-Aware Pair Interaction refines all cross-part face pairs jointly with axial attention and a multi-bandwidth size-agreement signal. The Constraint-Set Decoder selects atoms autoregressively and sums each verified set's probability over its insertion orders via a subset-lattice dynamic program. At test time, UniCon returns the top five sets, each verifiable by one solver call. On 2{,}733 held-out part pairs with at most 100 faces per part, UniCon outperforms all 10 baselines at $K\in\{1,3,5\}$, reaching 69.12% Hit@5, 71.13% CoverAcc@5, and 81.63% BestSetF1@5. 

---
# Compressing the Compression: Byte-Compressible Feature Grids for Neural Texture Compression 

**Authors**: Dongwei Ye, Yixuan Tong, Weitao Zhang, Jie Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12666)  

**Abstract**: The growing number of high-resolution texture assets substantially increases game package sizes. Neural texture compression (NTC) can be deployed in game engines in two main ways. The first samples and decodes neural textures for every texture lookup, but neighboring GPU threads may access different texture-specific multilayer perceptrons (MLPs), markedly reducing performance. The second instead decodes complete textures into BCn as they enter the texture-streaming system, thereby removing neural network inference from the frame-time-critical rendering path. However, existing NTC methods that adopt the latter approach outperform mature Oodle Texture--optimized BCn pipelines in on-disk compression only at extremely high compression ratios, where reconstruction quality degrades considerably. To address this limitation, we introduce byte-compressible feature grids for neural texture compression, improving on-disk rate--distortion performance through general-purpose lossless compression. Compared with NV--NTC, our method extends the range of reconstruction quality over which neural compression outperforms the Oodle Texture baseline, without introducing neural inference into the rendering path. Specifically, our key contributions include: (1) an expanded multiresolution feature-grid hierarchy that adaptively captures high- and low-frequency details in a physically based rendering (PBR) texture set; (2) weighted total-variation regularization that constrains feature-grid optimization in low-frequency regions and makes the feature grids more amenable to general-purpose lossless compression methods such as Oodle Kraken; (3) an efficient pipeline for rapidly reconstructing complete BC7 textures; and (4) comprehensive performance evaluations and ablation studies on PBR texture assets from a production game project and ambientCG. 

---
# Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras 

**Authors**: Tianlin Zhang, Pei Quan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12664)  

**Abstract**: Chinese Buddhist scriptures preserve centuries of cross-cultural translation, but digitization alone does not provide a controlled basis for natural language processing (NLP) evaluation. We introduce TripitakaBench, a unified benchmark of 5,413 paragraphs from 1,010 sutras of the Taisho canon for translator attribution, period classification, and canonical-division classification. Labels are derived from historical colophons and catalogue records. We filter label-bearing passage, group overlapping text families, and keep training and test sutras separate. On the full test splits, character $n$-gram Naive Bayes scores 0.275/0.207/0.306, whereas Ancient-Chinese BERT scores 0.273/0.303/0.407 across the three tasks. On a common 200-item evaluation sample per task, the accuracy of zero-shot large language models (LLMs) ranges from 0.355 to 0.620 for translator attribution, 0.280 to 0.550 for period classification, and 0.410 to 0.695 for canonical-division classification. Evaluation results reveal task-dependent model behavior and persistent challenges across the three tasks; we further audit shared passages and potential memorization. TripitakaBench provides a unified foundation for evaluating language models on Chinese Buddhist texts and for catalogue-based computational research into their translation history. The benchmark will be publicly released. 

---
# Measuring the Mistakes: Evaluating Code Hallucinations in LLMs 

**Authors**: Ishan Kavathekar, Sriharini Margapuri, Kritin Maddireddy, Adithya Addepalli Casichetty, Ponnurangam Kumaraguru, Karthik Vaidhyanathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12651)  

**Abstract**: Large Language Models (LLMs) have shown strong capabilities in generating code from natural language, leading to their widespread adoption in modern software development through tools such as GitHub Copilot, Cursor, and Codex. However, these models are prone to generating code that often appears functional but deviates from the user's intended requirement, a phenomenon known as code hallucination. Previous works on code hallucination have primarily examined code generation tasks, leaving other coding tasks underexplored. In this work, we conduct a systematic study of code hallucinations across four coding tasks, including code generation, debugging, refactoring, and editing. Furthermore, to analyze model behavior across programming languages, we study hallucinations in three widely adopted languages used in real-world systems: Python, C++, and Java. Finally, we introduce the Code Reliability Index (CRI), a task-agnostic and language-agnostic metric designed to quantify hallucination severity and code quality to assist practitioners in assessing the reliability of LLMs. Our results reveal that logic hallucinations constitute the majority of failures across tasks, reaching rates as high as 76.4%, while other hallucination types occur at rates of at most 20%. These findings suggest that, despite the widespread integration of LLMs into software development workflows, they remain insufficiently reliable for critical coding tasks, highlighting the need for robust mitigation strategies. 

---
# S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning 

**Authors**: Zeqiao Li, Yijing Wang, Haoyu Wang, Zheng Li, Zhiqiang Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12642)  

**Abstract**: Anticipating risky actions before execution is important for safe reinforcement learning (RL), yet the most informative counterfactual actions are often precisely those that should remain unexecuted. A learned cost critic can score these actions, but without observed costs or successor states they cannot directly provide Bellman supervision. To turn counterfactual risk into real training feedback, we propose Shadow-to-Boundary Structured Testing of Action-Space Risk (S2B-STAR), a model-free method for counterfactual shadow auditing and boundary-data collection. At each audited state, recent actor drift defines an update-prioritized search geometry, while twin cost critics rank a finite set of structured shadows. S2B-STAR treats the top-scored shadow as a direction, searches a finite grid from the deterministic actor action toward it, and executes the farthest grid point whose prefix remains score-feasible. The resulting transition supplies observed reward, cost, and successor feedback, while detached audit metadata reweights cost-critic Bellman regression. We characterize finite-set shadow aggregation, update-prioritized linearized risk ascent, routing-induced target shift, and finite-grid prefix transfer. Experiments on continuous-control safety benchmarks show improved joint return--cost performance, stronger hidden-risk discovery, lower false-safe rates for projected boundary actions, improved immediate-cost ranking, and modest computational overhead. 

---
# Poisoning Multimodal RAG Through Visual Content Alone: Attacks, Analysis, and Defenses 

**Authors**: Rujin Liang, Siyuan Chen, Zhongpu Chen, Zhenzhu Chen, Zhi-Jie Wang, Yu Zhao, Yuhao Lei, Xin Miao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12639)  

**Abstract**: Multimodal retrieval-augmented generation (RAG) is vulnerable to visual knowledge poisoning when retrieved images misrepresent query-relevant facts. Prior work on multimodal RAG poisoning largely targets these systems through textual payloads, such as manipulated captions or text embedded in images, and reports aggregate attack success rates (ASRs), which obscure how often poisoned evidence overturns otherwise correct answers. Meanwhile, existing image factuality benchmarks overlook how entity and question context shape judgments. To this end, we present Vis-Poison, a novel purely visual knowledge poisoning attack, together with a knowledge-aware evaluation that defines two knowledge regimes based on whether the generator answers correctly without retrieval. To assess how well multimodal large language models (MLLMs) detect visual misinformation, we introduce the Visual Evidence Factuality Benchmark (VEF-Bench), comprising 1,260 factual--counterfactual image pairs, and evaluate MLLMs under progressively richer entity and question context. Building on this capability, we propose a defense that screens retrieved images for factual errors before generation. On two 30K-entry knowledge bases, black-box end-to-end ASRs range from 53.2% to 59.7%, reaching 76.6% in evaluated gray-box settings; given poisoned images, all five black-box generators yield the attacker-desired answer on over 60% of questions answered correctly without retrieval. Across six MLLMs, incorporating entity names and questions raises average visual factuality F1 from 27.1% to 47.6%. Applying this context-aware screening reduces average end-to-end ASR from 56.0% to 33.3%. These findings expose a substantial gap between consuming visual knowledge and verifying its factuality, highlighting visual factual discernment as critical for secure multimodal RAG. 

---
# PhaseTex: Phase-Guided Multi-View Texture Attacks on Vision-Language-Action Models 

**Authors**: Haichao Wang, Xin Li, Li Zhou, Dongxi Li, Mingqiang Wei, Yanwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.12638)  

**Abstract**: Vision-language-action (VLA) models enable versatile robotic manipulation, yet their reliance on visual observations exposes them to adversarial perturbations on the objects they manipulate. Existing object-texture attacks optimize action or feature deviations to effectively disrupt source models, but their effectiveness drops substantially in cross-model tests. We introduce PhaseTex, a phase-guided object-texture attack optimized on a white-box surrogate for black-box transfer across VLA models, grounding texture optimization in the behaviors required for task completion. PhaseTex couples phase-stratified sampling with phase-conditioned objectives that disrupt approach, grasp, carry, and place. We complement these behavioral objectives with action-pixel deviation (APD), which jointly increases deviations in continuous actions and normalized input pixels from clean references. PhaseTex's multi-view extension, MV-PhaseTex, jointly optimizes a shared texture over paired external- and wrist-camera observations through a frozen surrogate, expanding the visual coverage of the attack objective. Experiments on LIBERO demonstrate strong source-model disruption and cross-model attack effectiveness. On LIBERO-Spatial, PhaseTex achieves a 95.4% task failure rate on OpenVLA; MV-PhaseTex reaches 97.8% after transfer to OpenVLA-OFT, compared with 70.6% for Tex3D, while retaining strong attack effectiveness on the source model. 

---
# Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution 

**Authors**: Wenwu Fan, Yizhe Yang, Sihao Wang, Juan Chen, Chengguang Zou, Liangsheng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12635)  

**Abstract**: Aggressive quantization (e.g., 4-bit weight-plus-activation) promises faster inference through reduced compute and memory access. In reasoning models, however, part of that gain is offset. Quantized models reason longer on hard problems, and extra tokens erode the benefit of cheaper decoding. We trace this speedup dilution to the termination delay: quantization makes the thinking terminator less likely to be selected at the transition point. Reasoning then runs longer, sometimes to truncation, offsetting the compute savings. From this diagnosis, we derive a minimal deployment recipe, Think-Budget + No-Rep(TN), which requires no retraining and no change to the weights, and which governs when the model switches to answering. Across two model families (W4A4 Qwen3.6-27B and DeepSeek-V4-Flash), the recipe cuts thinking length by 24-43% and delivers an estimated 1.31-1.77x decoding speedup while accuracy stays the same or improves. 

---
# Observation-Guided Coordination of Geometry and Local VLA Policies for Long-Horizon Manipulation 

**Authors**: Huacong Xu, Guang Qi, Haobo Tan, Yunyi Ding, Lihong Wu, Shumeng Xia, Yuxuan Xi, Yitong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.12633)  

**Abstract**: Long-horizon manipulation requires deciding when a local action has made enough progress to transfer control between executors. Building on HexaShell, we introduce a stateful agentic execution harness that coordinates geometric tools and a local vision-language-action (VLA) policy through observation-guided handoffs. A single code-writing planner connects target localization, geometric preparation, VLA contact and extraction, visual review, transport, placement, and outcome verification. A visual Monitor inside the VLA tool separates candidate capture from verified extraction and checks placement readiness before release. Approved release is followed by explicit gripper-opening completion and planner inspection of object support. Handoffs use RGB observations and robot proprioception rather than simulator contact truth. Position memory and adapted task skills provide persistent context and execution guidance. Across 50 RoboCasa tasks with 30 retained episodes per task, the Monitor hybrid achieves 85.60% success with adapted skills and 66.13% without task-specific notes. An overlapping extension to 39 episodes per task yields 85.95% and 66.56%, respectively. In the 30-trial cohort, adapted skills reduce mean VLA calls by 15.5% and control steps by 11.1%. The VLA tool path accounts for most recorded tool-call wall time, including visual checks and opening completion, while geometry contributes more control steps. Existing skills comparisons, tool traces, visual-check records, and token-cost analysis characterize executor cooperation. We report infrastructure-error replacement and state-matching sensitivity, and interpret the results as evidence for the implemented coordination workflow and task-guidance package. 

---
# Same Text, Different Bindings: Relational Memory in Contextualized KV States 

**Authors**: Jeongho Yoon, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.12618)  

**Abstract**: Two conversations can yield the same summary even when they assign a project to different teams. Can a language model still tell which team is responsible once the original conversation is gone? We show that the key-value(KV) states of summary tokens can preserve relationships that the text leaves unstated. We introduce CarryKV, a training-free method that retains the states computed in the original context and repositions their keys for reuse in a new context. We evaluate CarryKV using controlled entity and value lists and NatRel, a collection of 120 pairs of synthetic conversations spanning eight everyday relations. Within each pair, we swap the values assigned to two entities while keeping the memory and question tokens identical. We measure dual recovery, the fraction of swapped entities for which the model answers correctly in both histories. On NatRel, we compare CarryKV with head-wise SnapKV across 13 models at equal KV budgets. When the question is unknown at cache construction, CarryKV achieves higher dual recovery on all 13 models, averaging 80.3% versus 39.9% for SnapKV using the full memory to select source tokens. When the question is known, both methods exceed 92% mean dual recovery on that question. Reusing the same caches for other questions yields 81.4% for CarryKV and 19.2% for SnapKV. 

---
# HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control 

**Authors**: ZiYi Dong, Hao Li, Weijian Deng, Yunhe Su, Liang Lin, Pengxu Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.12582)  

**Abstract**: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from task success by comparing multiple attempts on the same task, without gradients through the LLM or environment. On AppWorld, HarnessNet matches and then surpasses engineered control. Imitation alone reaches 86.0% success on all 57 development tasks, matching the Meta-Harness baseline under the same budgets. Two reward-driven updates from only 48 training attempts raise success to 91.2%, outperforming both the imitation controller in the same evaluation and the engineered harness. The newly solved tasks mainly come from cases where imitation previously produced invalid controls or exhausted its interaction budget, showing that learning improves how the agent is run rather than the frozen LLM itself. 

---
# Spatiotemporal Synchronisation of an Onboard Multisensor System for Railway Perception and Mapping 

**Authors**: Yiqing Liu, Zejing Xu, Mingze Liu, Siyuan Liu, Zinan Ni, Huike Zeng, Fan Zhang, Yang Ma, Zhengjiao Li, Jiaqi Ye, Ruipeng Gao, Dan Tao, Mani Entezami, Jiang Liu, Edward Stewart, Huayu Duan, Ning Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12579)  

**Abstract**: This paper presents a locomotive-mounted multisensor system for railway perception and mapping. The system associates camera, LiDAR, inertial and navigation measurements by timestamp and registers them in the Livox Avia LiDAR frame. The acquisition computer synchronises the camera and LiDAR clocks to a global navigation satellite system time reference using the Precision Time Protocol. Timestamps from the independently timed navigation unit are converted to Coordinated Universal Time for data association. A robot arm positions a checkerboard for camera intrinsic calibration, and scan matching aligns the two LiDARs. The nominal rail gauge constrains the initial LiDAR-camera transformation. LightCalibNet, a network with 1.65 million parameters, refines this transformation using multiscale cross-modal matching and confidence-weighted geometric optimisation. On KITTI and OSDaR23, we evaluated the network with initial perturbations of up to 0.5 m per translation component and 5 degrees per rotation-vector component. The mean absolute translation errors, averaged over the three axes, were 0.57 and 1.72 cm, respectively. The corresponding mean absolute errors across the three relative Euler angles were 0.04 degrees and 0.09 degrees. Field trials on a heavy-haul locomotive covered approximately 15 km. Across three 60s intervals, the 95th-percentile absolute timestamp differences were below 2.4 ms for camera and LiDAR observations paired with the Avia inertial measurements and ranged from 43.3 to 47.8 ms for camera-LiDAR pairs. The aligned measurements were used to reconstruct a dense coloured point-cloud map of the railway corridor. 

---
# Query-Aware Layer Pruning for On-Device Video VLMs 

**Authors**: Anzhi Lv, Rongpeng Zhu, Weijie Zhu, yuzhe Zhang, Weimin Bai, He Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12571)  

**Abstract**: Video vision-language models (VLMs) process a massive number of visual tokens per decoder layer, which hinders their deployment on resource-limited embedded devices. To address this limitation, we propose Query-Aware Recoverability, a two-stage pipeline that removes blocks of decoder layers from a video VLM while preserving its accuracy. The first stage is to score each candidate block of decoder layers by its recoverability and then remove the one with the highest score. During the second stage, we recover the pruned model via self-distillation. Recovery restores fluency but not query dependence. On different architectures, this inverts the ranking by pre-recovery damage and yields a model that ignores the query. QuRe with self-distillation yields a 28-layer Qwen3-VL-4B that decodes 1.28$\times$ faster and retains 91% of the original MMBench-Video score, and a MiniCPM-V-4.7-1B with 20% fewer parameters that retains 93--99% of its scores. The choice of block is decisive. On Qwen3-VL-4B, $\rho_q$ orders seven recovered blocks exactly as their MMBench-Video scores, while the loss and angular-distance criteria correlate negatively with these scores. Under identical recovery on MiniCPM-V, the block selected by QuRe retains 93% of the original score, whereas the blocks selected by similarity- and loss-based criteria retain only 81%. 

---
# E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study 

**Authors**: Khloud Al Jallad, Nada Ghneim, Ghaida Rebdawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12570)  

**Abstract**: Text simplification is a generative AI task for rewriting a text into easier to understand text while keeping its overall meaning. On the other hand, Textual Entailment (TE) is the task that determine if two input texts have the same meaning or not. In this paper, we propose E-CONAN, a semantic evaluation framework that use the Entailment Task to evaluate the Simplification Task, inspired by the fact that paraphrasing can be seen as bidirectional textual entailment. Traditional evaluation metrics (ROUGE, BLEU, ...) rely primarily on lexical or syntactic overlaps and fail to account for semantic consistency. Furthermore, modern simplification assessment methodologies are often task-specific and frequently require extensive parameter tuning. Therefore, we have established two distinct semantic evaluation methodologies: a binary metric, Semantic Logical Accuracy, for models' production quality assurance, and a confidence-based metric, Soft Semantic Logical Accuracy, which offers potential for optimizing and monitoring the training phase through semantic feedback. Experiments were conducted on SAMER corpus using 4 LLMs. Comparisons between BLEU, ROUGE and Semantic Evaluation, shows that there is no correlation between them, while there is a correlation between semantic evaluation and human evaluation. 

---
# Resolvent-memory learning for neural operators 

**Authors**: Zhizhong Zhang, Xianan Zhu, Fenglin Zhu, Zhiteng Chen, Yue Zhang, Yuze Xie, Maotong Cui, Yu Sun, Peng Wang, Weisheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12568)  

**Abstract**: Neural operators accelerate scientific simulation, yet heterogeneous coefficients, long-horizon prediction and unseen dynamical regimes challenge reliability because solution-map fitting leaves the generating response structure implicit. We introduce resolvent-memory learning (RML), which turns learned spatial generators into an explicit response mechanism for memory-dependent field evolution. Resolvent residuals drive memory, whose output determines field increments. For RML's relaxation memory, one sufficient constraint links residual amplification to memory dissipation, bounding coupled storage across admissible generators in a shared metric at fixed context. This formulation retains learnable timescales while accommodating multiple neural-operator backbones. In simulated and experimental benchmarks, RML reduces large-error Darcy-flow cases and long-horizon fluid-solid interaction prediction errors by at least 50% versus each metric's best baseline. Trained on coherent advection, RML predicts turbulent Navier-Stokes flow with relative L2-errors below 2% beyond training parameter ranges without retraining. These results establish resolvent-memory feedback as a design principle for accurate and generalizable neural operators. 

---
# Match While Alive: A Survival View of On-Policy Trajectory Distillation 

**Authors**: Xinyang Liu, Tiansheng Wen, Zhengyuan Yang, Zhendong Wang, Lijuan Wang, Pan Li, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.12553)  

**Abstract**: On-policy distillation (OPD) brings teacher supervision to student-generated prefixes, but its continued availability does not ensure that it remains equally relevant along each trajectory. Our analysis reveals differences in teacher recoverability across trajectories, while vanilla OPD treats teacher matching as an uninterrupted process along every rollout. We therefore formulate on-policy trajectory distillation as a survival problem with a latent lifetime for teacher matching. Marginalizing over the latent alive state converts the truncated matching objective into a survival-weighted formulation. This connects trajectory-level credit assignment to hazard modeling, with vanilla OPD recovered as the zero-hazard case. This framework admits a simple realization (Cox-OPD) based on a Cox proportional hazards model that combines a baseline hazard over prefix depth with observable student-teacher deviation. The accumulated hazard defines a trajectory-specific survival profile, allowing prefix history to shape how matching credit evolves along the rollout. Empirically, these weights reflect variation in independently measured teacher recoverability, and experiments on mathematical reasoning and code generation show gains in both single- and multi-teacher settings. Across all six single-teacher pairs, this survival-based extension improves average performance over vanilla OPD by 1.43 points on average, with 4B students gaining 2.13 points on average across four math benchmarks and both teacher settings. Ablations further highlight how the survival formulation structures the trade-off between credit horizon and trajectory separation. 

---
# Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA 

**Authors**: Prashanth Kumar Murali  

**Link**: [PDF](https://arxiv.org/pdf/2612.12552)  

**Abstract**: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within about 3 points of naive RAG where the source was present and closed-book where it was not. Verifying only answers that disagree with closed-book costs half as much as verifying everything, though still twice naive RAG. In the pre-registered test, all three primary hypotheses held after Holm correction, and two of them follow largely from the design. The pooled gain over naive RAG (0.635 vs. 0.538) reflects the experiment's mixture, in which two pools in three lack support, so we report it as a function of how often the source is present. In a post-hoc arm where the source abstract was edited to support another answer, answers followed the edit, and support verifiers accepted 70% (Sonnet) and 90% (gpt-4.1) of naive answers, about as often as with the unedited source, because they cannot tell that the passage itself is wrong. Answer movement can flag answers worth checking, but a separate support test must decide whether the passage backs the answer. 

---
# MOSAIC: Mars-Oriented Semantic Adaptive Image Compression Transmission via Feature Calibration 

**Authors**: Junjie Li, Miyu Li, Jiawei Wang, Yu Liu, Yumei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12532)  

**Abstract**: Transmitting scientific images from Mars is throttled by interplanetary communication, hindering scientific discovery and timely navigation decisions. Semantic communication offers a promising paradigm to alleviate bandwidth pressure by prioritizing the most critical semantic features for transmission. However, existing methods for semantic importance evaluation are often computationally expensive or inflexible for resource-constrained exploratory rovers. To address this, we propose the MOSAIC framework for efficient interplanetary image transmission. MOSAIC employs a deep residual encoder to generate a compact latent representation. Then, we integrate a lightweight, data-driven feature calibration module that identifies what information is critical via channel attention and where it is located via spatial attention. These learned attention weights are used to calibrate features at the transmitter to prioritize salient information, and to perform learned noise suppression on the received signal at the receiver side. Experimental results on Mars surface image datasets demonstrated that MOSAIC outperforms state-of-the-art methods in terms of PSNR, SSIM, and LPIPS. 

---
# Do Mixture-of-Experts Transformers Repair Routing Errors? 

**Authors**: Ahmed Haj Ahmed, Lucas Bandarkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.12529)  

**Abstract**: Mixture-of-Experts (MoE) models can send tokens to the wrong expert: router quantization, expert pruning, model merging, and routing attacks cause this. Most of the resulting damage is gone by the final layer, which could be read as self-repair: the model undoing the error. But a deep network may shrink any disturbance of that size, whatever caused it. We test this by comparing each misroute with same-size random noise at the same point. Across over 1M interventions on three MoE families, misroutes end with slightly more damage than the noise. We find no evidence of repair, and dense models shrink similar-size noise more than MoE models. Two components shrink the damage: normalization and, where present, the shared expert, which cuts the damage to the output by 26-61%, and more for misroutes than for noise. Routing adds damage: where later routers change their choices after an early misroute, freezing them removes 31-44% of it. Late misroutes leave the most damage. The no-repair and router-freeze results hold under INT8 router quantization, which also harms tokens that keep their experts, by shifting gate weights. Methods that perturb routing should protect late layers most, calibrate early routers, and compare router changes with same-size noise rather than counting them. 

---
# Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model 

**Authors**: Jie Jin, Ziyin Ma, Min Yin, Jinyu Chen, Haigang Song, Zhaoyi Zhang, Shude Yang, Yu Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.12517)  

**Abstract**: A voice assistant must start replying within a second, but a hard question needs seconds of reasoning. A live news anchor faces the same constraint: the anchor keeps the programme flowing without dead air, while an executive producer (EP) in the earpiece works out the facts, figures and conclusions. We build this division of labour into one full-duplex audio-language model: in Sophon-Realtime v2, a single 27B model on one GPU judges when the user has finished, reasons privately from the user's audio as the EP, and speaks as the anchor, clause by clause, reading whatever reasoning has arrived. The central question is when a spoken utterance may commit to an answer, since once heard it can only be retracted. Our commitment policy lets the anchor talk freely but not state a verdict or a number until the EP supports it. On the same weights and 1,000 Big Bench Audio questions, with thinking while speaking already in place, this policy alone raises the accuracy of the spoken answer from 83.1% to 97.6% and cuts retractions from 11.6% to 2.2% (159 questions corrected, 14 lost), for 0.34 s of extra delay to the first sound. Pacing, which lets the anchor write its next clause only when the queued speech is about to run out, holds its output to the speed of speech and leaves the compute to the EP. Against answering directly, the full structure raises Big Bench Audio from 52.7% to 97.6% (+40 to +51 points in each question type), VoiceBench BBH from 68.0 to 88.5 and MMSU from 59.2 to 82.3, and speaks 4.4 s earlier than thinking first. The released 29B system scores 97.1% judged on the audio it actually speaks, above every OpenAI realtime model on the public leaderboard. We also describe how the roles are trained to cooperate, where the structure helps and where it does not, and engineering lessons. Weights, code and evaluation scripts are released (Apache-2.0). 

---
# VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces 

**Authors**: Zetong Zhao, Pengyu Wang, Benfeng Xu, Shaohan Wang, Zheren Fu, Licheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12509)  

**Abstract**: Long-form video understanding remains challenging for multimodal large language models. Videos often exceed practical context windows, while question-relevant evidence is sparse, temporally dispersed, and may depend on fine-grained visual details. We find that a file-system workspace offers a simple and effective way to address these challenges. We introduce VideoFS, which materializes each video into a searchable, time-organized textual workspace that provides a low-cost representation of the full timeline. Rather than repeatedly processing the entire video, the agent iteratively searches and reads the workspace to locate relevant evidence and follows temporal addresses to navigate the timeline. Because textual materialization inevitably loses visual information, VideoFS incorporates visual verification, allowing the agent to revisit the corresponding source frames when textual evidence is insufficient. To fairly evaluate agent methods, we compare complete systems using the same backbone and tool models within each setting. Across three backbones, VideoFS matches or outperforms the strongest baselines on Video-MME v2 while maintaining low online latency, and leads the strongest baseline by 8.4 points on LVBench. Ablations show that temporal addresses improve evidence navigation, while visual verification mitigates the information loss introduced by textual materialization. 

---
# Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation 

**Authors**: Minwei Zhao, Sitao Fang, Stephen Law, Guangyu Xiang, Dailuo Zhang, Yunlei Su, Jiawang Du, Cai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12496)  

**Abstract**: In spatially-explicit machine learning, spatial GNNs are commonly evaluated using random-node or spatial cross-validation. Yet choosing a
spatial validation design does not uniquely determine the folds: different assignments can satisfy the same spatial constraints, a variation
that existing research does not systematically profile. On a fixed known graph, fold assignments determine not only where labels are
withheld but also which topology-aligned neighborhood covariates are exposed to held-out nodes through message passing. Within a controlled
distributed multi-block setting where each fold withholds several spatially separated, locally compact patches, train-test graph-context
discrepancy can differ substantially even among assignments matched on fold size, spatial geometry, graph contact, and raw-covariate shift.
We introduce GCP-CV, a label-free validation design that profiles this residual variation to test whether model comparisons hold across
admissible splits. From a pool of geometry-feasible candidate assignments, GCP-CV freezes a strictly nuisance-matched pair (low versus high
graph-context discrepancy) before predictive evaluation. Across four spatial graphs and five bank seeds per graph, all 20 experiments yield
strict matches with a median context ratio of $4.189\times$. Permuting node positions on the fixed graph within fold-contact strata while
preserving each node's features, target, and fold removes a median 69.3% of unit-wise log separation, tying the contrast to observed
covariate-graph alignment. Predictive consequences are conditional: comparing low- and high-context splits produces margin-aware
model-ranking changes in Boston and India, but not in London or NatRegimes. Evaluation on fixed spatial graphs should therefore profile
graph context alongside geometry, graph contact, and raw-covariate shift. 

---
# A Top-Down Approach to Quark and Lepton Masses in Heterotic String Theory 

**Authors**: Yuri Chervonyi, Fabian Ruehle  

**Link**: [PDF](https://arxiv.org/pdf/2612.12480)  

**Abstract**: The quarks and leptons of the Standard Model span more than twelve orders of magnitude in mass, accompanied by hierarchical quark mixing, large leptonic mixing, and weak CP violation. We show that all of these observables can arise in smooth heterotic Calabi-Yau compactifications within the weakly coupled supergravity regime, with direct computational control over the Yukawa couplings. Extending our earlier search [arXiv:2611.21751] to favorable complete intersection Calabi-Yau threefolds with up to seven Kahler moduli, we find a unique smooth quotient admitting full-rank tree-level Yukawa matrices for all charged fermions. Combining exact algebraic integration of the superpotential couplings with neural network approximations of the Ricci-flat metric, Hermitian Yang-Mills bundle metrics, and harmonic forms, we obtain realistic hierarchies for all nine charged-fermion masses, the CKM matrix, and quark CP violation after two-loop running, while neutrinos remain massless at the renormalizable level as in the Standard Model. Quartic couplings with bundle moduli yield exact Dirac neutrino masses, the PMNS matrix, and leptonic CP violation. Combined with generic instanton prefactors, they also drive a natural seesaw mechanism producing normal-ordered meV neutrinos. In addition, a massive extra U(1) symmetry enforces matter R-parity, forbidding dimension-four and suppressing dimension-five proton decay. Thus, forty years after the first heterotic Calabi-Yau compactifications, this provides the first quantitative, first-principles demonstration that the full fermion sector of the MSSM can be realized directly from string theory. 

---
# DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection 

**Authors**: Junyeop Cha, Eunil Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.12477)  

**Abstract**: Multimodal depression detection has gained significant attention; however, most existing approaches assume complete modality availability at the inference time. Addressing this limitation requires both adaptive fusion that adjusts computation based on the available modalities and temporal modeling for the long behavioral sequences typical of depression analysis, two capabilities that existing methods rarely provide jointly. We propose DepM$^3$, a modality-agnostic framework that unifies long-range temporal modeling with modality-aware conditional computation for robust multimodal depression detection. DepM$^3$ introduces a two-stage mixture-of-experts mechanism: (1) a Modality-aware MoE that adapts modality-specific features prior to fusion and (2) post-CoSSM MoE that routes fused representations based on explicit modality presence scores, enabling adaptive computation where experts specialize in different modality subsets. A diversity-regularized multi-encoder ensemble further captures complementary depression indicators, improving robustness in incomplete modality scenarios. Built on a Mamba-based state space model, the framework achieves linear-time sequence processing suited to the temporally diffuse patterns that are characteristic of depression. We conduct comprehensive experiments on two post-level benchmarks (D-Vlog and LMVD), one user-level longitudinal benchmark (MUD3), and one clinical interview benchmark (DAIC-WoZ), comparing them with both full-modality and missing-modality-oriented baselines. DepM$^3$ achieves mean F1-scores of 85.41%, 80.05%, and 50.60% on D-Vlog, MUD3, and DAIC-WoZ, respectively, outperforming full- and missing-modality baselines on these three benchmarks, remaining competitive on LMVD, and degrading gracefully under global, segment-level, and noise-corrupted modality conditions. 

---
# Atlas: Autoregressive View Synthesis from Reconstruction to Generation 

**Authors**: Atlas Team, Keunhong Park, Justin Johnson, Ben Mildenhall, Panini Bhamidipati, Jason Bunk, Minhao Chen, Zeyi Chen, Jen-Hao Cheng, Karan Desai, Mohamed El Banani, Raghav Garg, Nikunj Gupta, Winnie Lin, Baqiao Liu, Bailey Miller, Eryn Qian, Katja Schwarz, Gowthami Somepalli, Chris Wendler, Chao-Yuan Wu, Chongjie Ye, Hao Zhang, Bingbing Zhuang, Daniel Chao, Mukesh Hira, Yi Hua, Eunjae Kim, Neilson Koerner-Safrata, Oscar Lorentzon, Anushka Sagar, Joned Sarwar, Madhumitha Sivaraj, Vibhaa Sivaraman, Andreas Sundquist, Zach Teed, David Tian, Jos van der Westhuizen, Yunhua Zhang, Yufeng Zhou, Martin Casado, Bardienus Duisterhof, Sheldon Lewis, Alexander Mcneilly, David Pantera, Li Fei-Fei  

**Link**: [PDF](https://arxiv.org/pdf/2612.12474)  

**Abstract**: Reconstructing and generating 3D worlds are critical problems in computer vision and AI that share the requirement of producing consistent views of a world. Yet the community has studied reconstruction and generation as separate tasks. We argue that they lie at opposite ends of a single spectrum with inputs that constrain it to varying degrees. We present Atlas, a framewise autoregressive model, which spans this spectrum and unifies the two tasks. Atlas is a diffusion model that operates on text, images, depth maps, and timestamps, producing one frame at a time conditioned on all prior frames, whether observed or generated. We introduce a novel camera encoding scheme and represent worlds as posed spacetime images. This design allows Atlas to train on large-scale image and video data. On novel view synthesis benchmarks, Atlas beats previous methods in nearly every setting, from dense to sparse inputs. When post-trained on depth data, Atlas outperforms specialist models designed for 3D reconstruction. 

---
# D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation 

**Authors**: Shuhan Du, Ruida Zhang, Yuan Jiang, Junbo Tong, Wenhui Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12469)  

**Abstract**: Integer programs (IPs) are fundamental to combinatorial optimization. While machine learning offers a promising alternative to traditional heuristics, existing methods confront a critical challenge: the inherent misalignment between the learned assignment space (characterized by distributional patterns of variable values) and the target optimization space (defined by problem formulations). To bridge this gap, we propose D-Mapper, a novel framework that effectively aligns these two spaces. D-Mapper leverages discrete diffusion models to capture high-quality assignment patterns and subsequently injects optimization guidance into the iterative sampling process. Crucially, a novel mapper module adaptively regulates this guidance, ensuring that optimization feedback is integrated without distorting the learned assignment structures or disrupting intrinsic diffusion dynamics. Empirically, D-Mapper achieves an absolute reduction of 38.0% (up to 75.3%) in the average optimality gap compared to baselines for complete solutions, and produces partial assignments yielding near-optimal solutions with gaps below 1.3%. Moreover, the mapper can serve as a model-agnostic module, enabling other learning-based approaches to obtain near-optimal solutions even from lower-quality predictions. 

---
# Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models 

**Authors**: YongShun Wang, Yong Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.12461)  

**Abstract**: Rehearsal-free continual low-rank adaptation (LoRA) of large language models (LLMs) with static backbone merging must curb forgetting without eroding foundational skills such as mathematical reasoning. Parameter-space heuristics ignore historical input geometry, whereas dense input-covariance whitening demands $30.5$ GiB of persistent state on $8\text{B}$ models and freezes $\mathbf{A}_t$, limiting plasticity. We first show that compressing historical second moments via rank-$k$ Frequent-Directions (FD) triggers a truncated outlier-variance trap: repeated shrinkage leaves $64.0\%$ to $74.8\%$ of coordinate variance uncaptured in wide SwiGLU down_proj layers across 15-task streams ($>73\%$ even unclipped), exposing high-variance residual coordinates under binary nullspace or isotropic sketches. We propose VR-WhitenLoRA, which maintains four shared-stream $(k+1)d_{\mathrm{in}}$ sketches per block ($211.2$ MiB on Llama-3.1-8B, $147.8\times$ smaller), restores uncaptured diagonal residuals via exact post-clipping moments into a surrogate-isometric right-whitener, and folds whitening into trainable weights via associativity in $\mathcal{O}(r k d_{\mathrm{in}})$ FLOPs ($<16$ GiB peak VRAM, $\le 0.6\%$ step overhead, zero inference cost). On $8\text{B}$, VR-WhitenLoRA wins $3/3$ Standard CL orders over published baselines ($77.82\%$) and anchors the $<24$ GiB Pareto frontier between TRACE OP ($66.08\%$, matching MTL at $65.74\%$) and post-merge GSM8K ($66.40\%$, $+39.8$ pp over IncLoRA and $+6.2\text{--}7.8$ pp over un-restored sketches, closing half the gap to $30.5$ GiB dense whitening), while improving $1\text{B}$/$3\text{B}$ GSM8K retention, lifting Muon to $70.80\%$ GSM8K ($+14.4$ pp), and trading $\sim 1$ pp $r=8$ classification plasticity for $r=32$ stability. 

---
# Beyond single positives: An empirical audit of solution-set adaptation for code retrieval 

**Authors**: Naman Chawla, Nipun Taneja, Chhavi Dhiman  

**Link**: [PDF](https://arxiv.org/pdf/2612.12460)  

**Abstract**: Competitive-programming problems offer multiple accepted solutions and rejected submissions for each task. We audit whether this solution-set supervision improves code retrieval beyond single-positive adaptation and frozen pretrained encoders. We evaluate MPR-Hybrid, which trains language-specific LoRA adapters using a Multi-Positive Pooled Contrastive loss and negatives selected through submission verdicts and embedding similarity. Across six backbones trained on CodeContests, we compare MPR-Hybrid with a single-positive InfoNCE baseline on held-out CodeContests, zero-shot CodeSearchNet transfer, BM25-selected candidate pools, and CodeXGLUE AdvTest. Frozen encoders provide references on CodeContests and CodeSearchNet. Results vary across backbones and protocols. No MPR-Hybrid gain on held-out CodeContests satisfies our confirmation rule requiring positive confidence intervals for both retrieval metrics. On CodeSearchNet Java, MPR-Hybrid outperforms the single-positive baseline on three of six backbones, but none improves over its frozen encoder. Every Python protocol showing confirmed gains contains verbatim query text in candidate documentation. Removing documentation and comments from CodeSearchNet Python candidates eliminates or reverses several gains, leaving two confirmed improvements over the single-positive baseline. The findings show that apparent benefits can reflect baseline degradation or documentation dependence, although some relative gains persist. As the systems differ in loss, candidate sampling, and LoRA placement, the audit does not isolate individual component effects. 

---
# From the Inside Out: Realistic Finger Vein Generation via 3D Identity Modeling 

**Authors**: Yifan Wang, Jie Gui, Changsheng Chen, Adams Wai-Kin Kong adn Ju Jia, Xin Gong, Alex Kot  

**Link**: [PDF](https://arxiv.org/pdf/2612.12451)  

**Abstract**: Synthetic data offers a scalable solution to the shortage of training data for finger vein recognition. However, generating realistic images that preserve a shared identity across acquisition poses remains challenging. We introduce VeinPose3D, a framework that synthesizes near-infrared finger vein images through explicit 3D identity modeling and simulated acquisition. VeinPose3D jointly defines identity through an articulated hand and its embedded veins, generating vascular networks within finger tissue under anatomical constraints. Tissue and vessels deform together as the hand changes pose, enabling independent control over identity and acquisition pose. To learn realistic infrared appearance, we propose CycleBridge, which pairs cycle-reconstructed real images with their original observations for diffusion training. This allows synthetic identities to benefit from real appearance supervision without corresponding real acquisitions. Pre-training a recognizer on 3,000 synthetic identities with 100 images per identity, followed by real-data fine-tuning, achieves an average TAR@FAR=$10^{-6}$ of 92.97% across four real datasets, exceeding real-only training by 22.21%. Experimental results demonstrate that 3D identity modeling and simulated acquisition with VeinPose3D provide effective synthetic training data for finger vein recognition. 

---
# ReCAT: Recalibrating LLM Confidence on African-Language Tasks 

**Authors**: Bonaventure F. P. Dossou, Fréjus Laleye, Mame Diarra Toure  

**Link**: [PDF](https://arxiv.org/pdf/2612.12449)  

**Abstract**: Large language models (LLMs) often exhibit high confidence in incorrect answers, highlighting the need for reliable confidence estimation, particularly across diverse tasks and underrepresented languages. We introduce \textsc{ReCAT} (Recalibrating LLM Confidence on African-Language Tasks), a Bayesian framework that jointly models token-level confidence signals, self-evaluation, task identity, and answer length to estimate answer correctness and quantify epistemic uncertainty. Through an extensive evaluation across eight LLM checkpoints, 13 NLP tasks, and 65 language codes on AfroBench, \textsc{ReCAT} consistently outperforms individual confidence signals in correctness ranking, reduces Brier scores by 60.3\% to 92.2\% relative to self-evaluation, and preferentially attenuates confidence in incorrect answers. Leave-one-language-out experiments demonstrate strong cross-lingual calibration transfer, achieving a 78.4\% reduction in macro-average expected calibration error relative to self-evaluation without target-language calibration labels. This robustness extends to the joint exclusion of seven overlapping linguistic groups, with additional mean absolute changes of only 0.0021 to 0.0092 across four evaluation metrics. Furthermore, posterior epistemic uncertainty increases in 97.7\% of checkpoint-language pairs following language exclusion, demonstrating its sensitivity to missing calibration evidence. By jointly addressing confidence recalibration, cross-lingual transfer, and epistemic uncertainty, \textsc{ReCAT} provides a principled framework for improving and characterizing the reliability of LLM predictions across African-language tasks. 

---
# Kinex: One Self-Improving Agent for Every Robot 

**Authors**: Chenxiao Gao, Rushi Qiang, Haitong Ma, Yizhou Zhao, Huijie Tang, Yuyang Zhang, Lening Li, Na Li, Bo Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.12448)  

**Abstract**: Coding agents now excel at software engineering, yet controlling physical robots remains difficult without a general embodied harness. Existing harnesses rely on rigid task-specific wrappers, suffer from timing mismatches between simulation and hardware, and expose static tools that cannot accumulate experience. We present the Kinex agent, which equips any foundation model with a general and self-improving robotics harness, allowing it to operate across diverse robot morphologies in both simulation and the real world. Kinex structures robot control into three layers, comprising a Device layer of modular ROS 2 interfaces, an Execution layer orchestrating them via Python asyncio over a persistent runtime with a unified world clock for sim-to-real alignment, and a Skill layer of progressively disclosed procedural guidance. Beyond interactive control, Kinex supports two self-improving deployment modes: Code-as-Policy distills a standalone task program that runs with zero LLM calls, while Code-as-Skill distills a reusable, task-agnostic library of tools and skills that an LLM agent invokes at runtime, transferring across unseen tasks and models. Empirically, on RoboDojo at the highest reasoning effort, Kinex with only raw primitives operates purely zero-shot without prior task knowledge and reaches 77.4% success at up to 4.8x lower API cost than baseline harnesses, while self-improvement via Code-as-Skill raises this to 79.8%. On RoboCasa, Code-as-Skill doubles zero-shot success from 41% to 82% and transfers directly across unseen models. In real-world trials on a physical bimanual robot, Kinex simplifies hardware onboarding and achieves zero-shot control with 32% lower wall time and 49% lower API cost on average than baseline harnesses, while simulation-distilled Code-as-Policy programs transfer zero-shot to cut execution time by over 3x with zero LLM calls at runtime. 

---
# HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration 

**Authors**: Zhiming Hu, Angela Ye, Ran Zhang, Tristan Ty Aumentado-Armstrong, Samrudhdhi B. Rangrej, Faraz Ali, Dong Huo, Konstantinos Derpanis, Alex Levinshtein, Iqbal Mohomed  

**Link**: [PDF](https://arxiv.org/pdf/2612.12446)  

**Abstract**: Diffusion-based image restoration models produce visually compelling results but systematically hallucinate text, generating characters that appear sharp and legible yet are factually incorrect. As text fidelity emerges as a key requirement for real-world image restoration, this failure mode poses a fundamental barrier to wide deployments of diffusion-based models: a model that replaces degraded-but-faithful text with sharp-but-wrong text misleads users and erodes trust. Recent text-aware models mitigate this by feeding text extracted from intermediate outputs or low-resolution (LR) images into the prompt, but they provide no mechanism to detect or correct the hallucinations that still commonly arise. In this work, we present a systematic study on how to improve text restoration during denoising, demonstrating that standard global conditioning alone is inadequate and that optical character recognition (OCR) confidence scores reliably predict word-level correctness. Grounded in these findings, we propose HalluciText, a training-free framework consisting of two complementary interventions: (i) Confidence-Weighted Classifier-Free Guidance (CW-CFG), which concentrates guidance energy on text regions weighted by OCR confidence to improve text recall; and (ii) VLM-Guided Test-Time Guidance (V-TTG), which leverages a vision-language model (VLM) to identify hallucinated regions and corrects them towards a faithful reference, improving text precision. Both operate solely on the noise prediction or latent representation, making them agnostic to the diffusion backbone and text spotting model. We demonstrate the effectiveness of HalluciText on state-of-the-art (SOTA) text-aware models, achieving up to 4.42 points of improvement in end-to-end text recognition F1 on several datasets without degrading image quality. 

---
# Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration: Experimental Demonstration of New Capabilities Across Three Facilities 

**Authors**: Gianluca Martino, Zhe Zhang, Zihan Zhu, Ryan Roussel, Zack Buschmann, Sean Gasiorowski, Juan Pablo Gonzalez-Aguilera, Kirk Iliev, Dylan Kennedy, Samuel Klein, Simon C. Leemann, Ryan Loney, Aaron Reed, Thorsten Hellert, Daniel Ratner, Auralee L. Edelen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12438)  

**Abstract**: Autonomous AI agents built on large language models have begun to carry out scientific work, but they are not generally trusted to control large experimental facilities, such as particle accelerators. At accelerators, online optimizers are available in many control rooms and have been demonstrated on well-defined tuning problems. But the work around each run is still manual. An operator judges the machine state, chooses the task, sets variables, constraints, algorithm and hyperparameters, and decides what to do with the result. So these tools are used less than they could be. We call this the "orchestration gap." We close it by giving these decisions to an agent built with the Osprey framework, in which a large language model calls tools. The agent drives optimizers, and an operator approves each plan first. We tested the same software stack on a different task at each of three facilities. At LCLS, the agent chose algorithms and hyperparameters and extended the tuning step by step to quadrupoles along the linac, increasing the FEL pulse intensity. At FACET-II, it ran the injector start-up tasks in sequence and decided after each one whether to repeat it, completing start-up faster than operators typically do. At the ALS, it assessed whether the injector needed tuning, then planned and carried out a refinement of the RF phases that increased the transfer-line charge. In each case, beam quality and tuning speed were comparable to or better than operator-level performance. 

---
# SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents 

**Authors**: Qiang Yu, Chuanyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12436)  

**Abstract**: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progent. The reasoning-based guard StepGuard reaches 5.6%-22.6% and 14.2%-29.8%, respectively; compared with it, SRGuard keeps a similar Utility under attack on AgentDojo and trades a lower Utility on AgentDyn for this ASR reduction. Under five white-box adaptive attacks, its ASR is 1.7% to 3.3%. 

---
# RiboLoop: A parameter-efficient and interpretable RNA foundation Model 

**Authors**: Jiahao Zhang, Shiyu Jiang, Xinyue Xu, Jiayuan Ding, Hao Wang, Mohsen Guizani, Fakhreddine, Karray, Le Song, Chenglong Li, Adrian Weller, Yanjun Li, Lijie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.12434)  

**Abstract**: RNA language models learn from unlabeled sequences to predict RNA structure, interactions, and function. However, how these different types of biological information emerge during computation remains unclear. Here, we introduce RiboLoop, a family of RNA foundation models that repeatedly apply shared Transformer layers, enabling greater computational depth without additional parameters while allowing representations traceable across successive loops. Across 31 non-coding RNA assays, RiboLoop models ranked first and second overall in zero-shot prediction of mutation effects on RNA activity. The top-ranked RiboLoop model outperformed Evo 2 (40B) using approximately 1/260 as many parameters while maintaining high inference throughput. With identical small predictors trained on each model's frozen representations, RiboLoop predicted secondary structure best on three of four standard test sets, and led in protein-binding prediction (22 data sets), non-coding RNA classification, and splicing-event prediction. Beyond performance, sparse autoencoder analyses identified features associated with RNA function, structure, and molecular interactions. Tracing representations across loops further revealed distinct computational trajectories: RNA function predictions approached final performance within the first few loops, whereas secondary structure predictions improved more gradually. Results establish that RiboLoop is parameter-efficient for RNA property prediction and for investigating how functional and structural information emerges through iterative computation, with potential in drug discovery and therapeutic design. 

---
# Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers 

**Authors**: Qizhuo Xie, Fang Niu, Jiaxuan He, Hui Qiu, Qi Zheng, Xiangyu Wu, Bin Chong, Tieke He  

**Link**: [PDF](https://arxiv.org/pdf/2612.12433)  

**Abstract**: Looped Transformers scale test-time compute by reusing a weight-shared block, yet refreshing all context keys and values every loop costs $O(Tn^2)$ attention operations and scales autoregressive KV memory by $T$. Caching keys and values once keeps attention linear in $n$ with a single cache, but often degrades reasoning accuracy. Comparing standard looped Transformers (LT) against frozen-KV looped Transformers (FLT), we show that their expressivity boundary depends on parallel cross-loop context updates. Through parallel updates, LT matches any unshared Transformer of the same depth without extra heads, folds arbitrarily many one-layer heads into two single-head loops, and solves parity in two loops with logarithmic positional encodings. Two-loop FLT still matches LT when a few adaptive queries over the raw context suffice, as on orderedness and length-dependent parity. Under finite-precision tiled softmax, however, freezing an uncontextualized input KV cache reduces any $T$-loop FLT to a $T$-round two-party communication protocol across any input partition. This forces at least $k$ loops on $k$-hop layered pointer chasing versus $\lceil\log_2(k+1)\rceil$ for LT, and linearly many loops on set disjointness versus two for LT. Contextualizing the cache with initial LT loops before freezing halves the remaining sequential FLT loops per initial loop while keeping later loops linear in $n$. Controlled experiments and exact analytical verification confirm our theory. 

---
# Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection 

**Authors**: Yichun Wang, Minghua Ma, Hang Dong, Qingwei Lin, Yingnong Dang, Dongmei Zhang, Saravan Rajmohan, Kaibo Wang, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12423)  

**Abstract**: Multivariate time series are central to cloud monitoring and industrial telemetry, where anomalies signal service degradation or equipment faults while target-domain labels remain scarce at deployment. Label-free statistical detectors scan long streams quickly, yet their raw anomaly scores cannot be calibrated reliably across unknown fault types and leave event boundaries and affected channels unresolved. Recent LLM detectors offer a zero-shot alternative, yet prompting over long, mostly normal streams forces global search for rare events; scanning channels independently also misses correlation breaks and causes LLM calls to scale with channel count. We present Vista (Verifiable Inspection of Statistical TimeSeries Anomalies), a training-free detect-then-verify framework that separates high-recall statistical screening from LLM verification grounded in local and cross-channel evidence. Stage 1 runs a fixed statistical detector bank to propose structured anomaly claims and merges related triggers by type and channel set. Stage 2 verifies compatible claim batches using bounded local context and cross-channel summaries compared against the rest of the stream, rejecting false alarms while refining accepted event boundaries and supporting channels. We introduce a diagnostic SNR analysis that separates Stage 1 background filtering from Stage 2 verification gain. Across synthetic and real monitoring streams, Vista consistently outperforms zero-shot LLM and VLM detectors in event localization and cross-channel fault detection, ranks first in both mean and median accuracy across all evaluated streams against individual and fused label-free statistical baselines, cuts billed API cost on real monitoring streams by 80.2%, and reduces end-to-end wall-clock latency on long streams. 

---
# Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models 

**Authors**: Germans Savcisens, Branden Fitelson, Tina Eliassi-Rad  

**Link**: [PDF](https://arxiv.org/pdf/2612.12407)  

**Abstract**: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 135 million to 72 billion parameters, and templated arguments built from PopQA. First, relevance distinguishes sound from unsound arguments better than probability alone in 26 of 27 LLMs (significantly in 22 after FDR correction). The gap is largest among models with fewer than 2 billion total parameters, where average precision is 0.78 for relevance and 0.67 for probability. Among LLMs with more than 13 billion parameters, the gap averages 0.03. Second, in LLMs with fewer than 2 billion total parameters, probability captures about 23% of what relevance explains about whether an argument is sound. In LLMs with more than 13 billion parameters, that figure rises to 50%. LLMs with more parameters tend to show greater overlap between probability and relevance scores. After accounting for similarities within model families, we find no clear evidence that vocabulary size or the LLMs' width-to-depth ratio explains this additional overlap. 

---
# Precision As You Need: A Stochastic-Computing Mixture-of-Precision Neural Network Accelerator 

**Authors**: Haoran Jin, Barry Lyu, Kangqi Zhang, Jirong Yang, Soren Walther, Jonathan Postelnik, Qiuyi Ding, Justin Shin, Cheng Chiu, Aaron Xiong, Nathan Bleier  

**Link**: [PDF](https://arxiv.org/pdf/2612.12358)  

**Abstract**: Arithmetic precision is a primary lever for saving energy and reducing latency in deep neural network (DNN) inference, but on conventional binary hardware it is a spatial resource: every supported width needs its own compute unit, so accelerators expose only a few coarse precision levels and fine-grained mixed precision stays out of reach. We present PaYN, an algorithm-hardware co-design that makes precision temporal through stochastic computing (SC), which encodes a value in the density of a bit stream and multiplies two streams with a single gate. Precision becomes how long a stream runs: one datapath exposes 128 selectable stream lengths, and every computation group can take its own. At the algorithm level, a two-phase offline calibration allocates stream length per group under a compute budget -- first from measured reconstruction error, then fine-tuned against end-to-end loss -- and emits a compact threshold table from which inference selects each group's length using a cheap operand statistic with no retraining and no online search. At the hardware level, PaYN formalizes and expands the design space of the SC systolic array, and restructures the array to amortize the stream-staging registers and per-stream accumulators that dominate prior SC designs; the array terminates each group's stream at its selected length. Implemented at the register-transfer level in TSMC 22 nm and evaluated across convolutional, diffusion, world-model, and language workloads, PaYN improves perplexity over uniform SC at every matched target on language models. Holding perplexity within 1.10x of FP16, it cuts stream compute by 60-74%. On 14B, at 1.03x of FP16, it reaches a 2.0x energy-delay product (EDP) reduction over a binary-parallel INT8 array. At 6.58 bits, it spends 19-24% less energy than a W6A6 integer array on all four language models, at 1.03-1.09x of FP16 perplexity. 

---
# Learning Heterogeneous Spatial Frequency Mappings for SAR-to-Optical Image Translation via Mixture-of-Experts Routing 

**Authors**: He Gao, Baoxiang Huang, Milena Radenkovic, Ge Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12350)  

**Abstract**: SAR-to-optical image translation (S2OIT) aims to convert all-weather, day-and-night Synthetic Aperture Radar (SAR) observations into intuitive optical representations. However, this translation is fundamentally challenged by a cross-frequency uncertainty: high spatial frequency responses in SAR images can indicate either sharp boundaries that must be preserved or speckle that should be smoothed, while low spatial frequency responses can represent homogeneous areas or require the generation of fine textures. Existing shared generators or fixed frequency decomposition strategies usually adopt a unified mapping rule, making it difficult to handle such cross-frequency ambiguity. To address this, we propose CFMoE-GAN, a Cross-Frequency Mixture of Experts Generative Adversarial Network. Our model uses a Prior Guided Routing Bridge (PGRB) to extract multi-scale structural cues from the SAR input, employing spatial affine modulation to stably guide expert selection. The core Cross-Frequency Mixture of Experts (CF-MoE) module dynamically decouples low- and high-frequency features, routing them to specialized experts for distinct frequency transformations. To ensure structural coherence, we introduce a Relational Perceptual Consistency Loss (RPCL) that leverages multi-layer tokens and self-similarity from a frozen DINO encoder to preserve both local content and global relationships. Experiments on three benchmark datasets show that CFMoE-GAN outperforms existing state-of-the-art methods in reconstruction fidelity and other respects. 

---
# StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation 

**Authors**: Qirui Chen, Lunjie Zhu, Yumeng Zhang, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12344)  

**Abstract**: Joint audio-video diffusion transformers have achieved remarkable generation quality, but they suffer from high computational costs. In particular, attention consumes 66% of the denoising time in MiniMax-H3. Since video tokens form over 98% of the sequence, their computation dominates this cost. Existing sparse attention methods overlook the role of audio in joint generation, while current joint audio-video acceleration techniques require expensive additional training. Through empirical analysis, we reveal a clear spatial pattern: when attending to distant frames, a video token concentrates its attention primarily on its own spatial stripe. Motivated by this insight, we introduce StripeAttn, a training-free sparse attention for joint audio-video generation that keeps text and audio attention exact and sparsifies only the attention among video tokens. Specifically, StripeAttn achieves this through three core designs: (i) continuous temporal stripes combined with a local window to preserve local motion and maintain audio-video consistency across frames; (ii) a multimodal routing module that utilizes text, audio, and video queries to retrieve semantically aligned video blocks to provide additional spatial contexts; and (iii) a zero-copy Paged FlashAttention-3 execution that directly accesses scattered keys, translating theoretical sparsity into actual wall-clock speedup. We evaluate StripeAttn on MiniMax-H3 across every denoising step. StripeAttn outperforms all competing methods with a 1.767x end-to-end speedup. Furthermore, it maintains high generation quality across benchmarks, yielding the lowest KVD and FAD and the best TV-IB, CLIP, and CLAP while preserving its audio-visual synchrony on JavisBench-mini. Crucially, it improves 12 of 16 dimensions on VBench, raising the Total score from 80.74% to 82.21%. 

---
# Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models 

**Authors**: Mohit Prabhushankar, Ghassan AlRegib  

**Link**: [PDF](https://arxiv.org/pdf/2612.12325)  

**Abstract**: Foundation models are billion-parameter neural networks that are trained under statistical learning principles to reason inductively regarding multifarious tasks at inference. However, foundation models are increasingly deployed in settings where the statistical principles that they were trained on may not hold. During deployment, users intervene in these systems' functionality through prompts, instructions, demonstrations, analogies, retrieval, tool calls, memory, verification, search, and multi-step reasoning. These operations change the effective knowledge state available at inference time, all of which are not well described by induction alone. This paper argues that Michalski's Inferential Theory of Learning (ITL) provides a useful conceptual basis for describing deployed foundation models as multistrategy, goal-directed inference systems. In ITL, learning is modeled as the transformation of knowledge through transmutations such as generalization, specialization, abstraction, concretion, association, discrimination, explanation, derivation, reformulation, insertion, deletion, replication, and sorting. We reinterpret these classical transmutations in the context of modern test-time computation techniques, showing that the functionality of reasoning models, intelligent prompting, retrieval-augmented generation, tool use, memory, and agentic search can be understood as transmutation programs over knowledge states. We then identify limitations of classical ITL for contemporary machine learning and propose a probabilistic extension in which transmutations are stochastic operators selected under uncertainty and cost. Finally, we connect this view to a system-level information bottleneck principle, quantifying the new knowledge that is acquired during the inference process. The resulting framework positions ITL as a bridge between reasoning, prompting, and agentic foundation models. 

---
# Location-Conditioned Crash Risk Estimation from Satellite Imagery 

**Authors**: Ahmad Elallaf, Noah Sizemore, Yu Zhang, Nathan Jacobs, Gongbo Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.12323)  

**Abstract**: Satellite imagery enables scalable estimation of roadway crash risk without ground-level sensing. Existing satellite-based models, however, infer risk from visual appearance alone and therefore cannot distinguish visually similar roadways situated in different geographic contexts. We present STARR, a probabilistic crash risk model that conditions a Beta-distribution output on geographic locations in addition to satellite imagery, and incorporates a shared cyclic prior over hour of day and day of week. A systematic comparison of four location encodings identifies the pretrained GeoCLIP encoder as the most effective. Relative to the image-only BetaRisk baseline, STARR reduces the Brier score from 0.1171 to 0.1118 and improves AUC from 0.8578 to 0.8743, averaged over three seeds, while retaining an informative selective-prediction signal. Location conditioning accounts for most of the ranking improvement, and combining it with the temporal prior yields the largest Brier reduction. Classical statistical baselines that use location and time without imagery perform substantially worse. On nine held-out U.S. cities drawn from different states and later years, STARR achieves a lower Brier score than BetaRisk in six cities, with weaker transfer in California, where imagery differs visibly from the training data. These results indicate that geographic conditioning can improve transfer beyond the training region, with gains that vary by region. 

---
# The Nature of Optimization in Deep Learning 

**Authors**: Yiheng Zhang, Kaiyan Zhao, Yiming Wang, Leong Hou U  

**Link**: [PDF](https://arxiv.org/pdf/2612.12284)  

**Abstract**: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dominant motion cancels and weak descent accumulates. On a nonconvex 64-layer chain plateau, a frozen direction lowers the actual loss at the original step size in each of 500 subsequent probes. Stronger exploration takes a net displacement lead before a loss lead in long continuations. Fast YHO lowers tail training loss at seven matched checkpoints of a 1.34B model. In 4B training from initialization, it starts behind Muon and leads in every trailing 500-update window from step 2,216 onward. 

---
# Gaze as Images: Evaluating Frozen Vision-Language Encoders for Distinguishing Autism Subgroups by IQ 

**Authors**: Targol Bakhtiarvand, Jugal Kalita, Pamela Ventola†, Frederick Shic, Adham Atyabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.12258)  

**Abstract**: Eye-tracking classifiers for autism are mostly trained on small datasets and can rely on recording site, age, and data quality rather than gaze. We ask whether frozen, language-aligned image encoders can represent rendered gaze across groups that differ in intellectual functioning, under an evaluation that exposes these shortcuts. Each trial's gaze was rendered as a heatmap and embedded with frozen encoders (Qwen2.5-VL-7B, CLIP ViT-L/14, DINOv2, ResNet-50); a linear probe separated typically developing children (TD, $n=65$), autistic children with FSIQ $\geq 85$ (ASD-HI, $n=33$), and autistic children with FSIQ $< 85$ (ASD-LI, $n=33$) from two main sites. Under child-level repeated cross-validation, language-aligned encoders reached three-class balanced accuracies of 0.60 (Qwen2.5-VL; 0.58 with the layer selected inside each training fold) and 0.62 (CLIP, exploratory) against a chance level of 0.33, compared with 0.49 for age and data quality, 0.51 for 46 classical gaze statistics, and 0.55 for a baseline model that includes site; these gains were not significant with 131 children, and the macro-averaged area under the ROC curve (AUROC) did not separate the encoders from the site shortcut, although adding the embedding to it raised AUROC from 0.76 to 0.81. The signal was strongest for dynamic biological motion and for ASD-HI versus ASD-LI (0.68), partly reflected the amount of recorded gaze, tracked full-scale IQ within the autistic group ($\rho = -0.53$), and did not transfer to a held-out site for the three-class problem. Attributions passed a deletion test, and dwell on the most-viewed regions was graded TD $>$ ASD-HI $>$ ASD-LI. Frozen image encoders are a promising, inexpensive representation of gaze, a 7B vision-language model appears unnecessary, and naive baselines should be reported routinely in multi-site gaze classification. 

---
# MotionAlign: Motion-Guided Spatial Alignment for Human--Robot Calibration 

**Authors**: Tianyi Wang, Khoa Nguyen, Ashwin Bardhwaj, Zihan Zhou, Jiseop Byeon, Christian Claudel, Alexandre Bayen  

**Link**: [PDF](https://arxiv.org/pdf/2612.12243)  

**Abstract**: Accurate spatial alignment between heterogeneous agents is essential for human--robot collaboration but remains challenging due to asymmetric sensing perspectives, geometric degeneracy, association ambiguity, and independently accumulated localization drift. To address these problems, this paper proposes MotionAlign, a motion-guided spatial alignment framework for automatic human--robot calibration using onboard RGB-D observations and odometry from both headsets and robots, without fiducial markers or prior alignment. Without any robot detector or appearance model, MotionAlign identifies the robot among anonymous moving objects by matching their observed motion to its communicated odometry, jointly estimating this association and the inter-frame transformation. An analytical observability characterization establishes the relationship between trajectory dispersion, yaw uncertainty, and rotational ambiguity, enabling fusion of odometry- and geometry-based constraints. A multi-hypothesis estimator integrates motion, geometric, and visibility evidence to resolve competing alignments and realize confidence-aware commitment and recovery. On a real walk, MotionAlign achieves median and 90th-percentile overlay errors of 0.10 m and 0.20 m, respectively, reducing the median by 75% and the 90th percentile by 89% relative to a one-time AprilTag alignment followed by odometry. In replay-based tests involving synthetic competing movers, MotionAlign eliminates incorrect initial commitments when the robot remains visible and recovers from incorrect commitments under intermittent visibility. 

---
# Hypercomplex Operational Latent Spaces 

**Authors**: Scott H. Hawley, Joseph P. Miller, Eleonora Grassucci, Danilo Comminiello  

**Link**: [PDF](https://arxiv.org/pdf/2612.12214)  

**Abstract**: When learned transformations are applied in sequence, the embedding produced by one operator becomes the input to the next, allowing errors to propagate across steps. To learn transformations for such sequences from single-step examples, we introduce Hypercomplex Operational Latent Spaces (HOpLaS). Building on Operational Latent Spaces, HOpLaS combines a learned map into an operational space with parameterized hypercomplex (PH) operators that transform real-valued embeddings within that space. HOpLaS learns the multiplication rule in a hypercomplex domain of dimension $n$, where the order $n$ is a model hyperparameter. Experiments on image representations and knowledge graphs test repeated application, composition to query relations withheld during training, and reuse of a fixed operator with a newly learned input map. We compare HOpLaS with PH operators with counterparts using quaternion-based operators, affine similarities with orthogonal cores, and dense matrix operators. Results show that HOpLaS maintains higher class accuracy than the tested dense and rotation-based baselines under repeated image transformations and gives the strongest retrieval at longer horizons when a single relation operator is applied repeatedly. Across the experiments, multi-step accuracy varies with the choice of operator and can also vary across learned representations for the same operator family. 

---
# Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph 

**Authors**: Ping Chen, Chengtao Lin, Wei Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.12206)  

**Abstract**: Finite-corpus language modeling offers an opportunity to make local generation constraints explicit rather than learn them entirely through model parameters. We integrate Token-Merged Graphs (TMGs), deterministic transition memories that merge all occurrences of a token and retain attested directed bigrams, into autoregressive language modeling. The integration combines graph-informed embedding initialization, training-time support masking, and a word-piece trie at evaluation and decoding. The WikiText-103 graph occupies 43.4MB and covers 95.8% of shared test transitions, versus 84.3% for WikiText-2; BookCorpus demonstrates sublinear growth at approximately 1.3B-token construction scale. On PTB, WikiText-2, and WikiText-103, 93--136M-parameter models achieve covered-position constrained perplexities of 14.45, 11.61, and 13.57 with low three-seed variation. Three-seed PTB controls favor graph initialization over random and window-1 word2vec in both constrained settings, with an 8.7--13.9% reduction under TMG-only scoring; the constraint also applies after unmasked training. Our coverage-aware evaluation separates position selection from support renormalization on a fixed checkpoint. The resulting interface provides compact, inspectable corpus-specific local control and an empirical protocol for evaluating support-constrained language models. 

---
# GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data 

**Authors**: Mohamed Maharoof, Alireza Daneshkhah, Amir Ghajar, Fei He, Omid Chatrabgoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.12201)  

**Abstract**: A DNA gyrase inhibitor antibiotic is a type of antibacterial drug that kills bacteria by blocking the DNA gyrase enzyme, which bacteria need to copy and repair their DNA. Discovering new drugs in this class is critically important because they offer a potent way to combat resistant bacterial infections, especially for Gram negative bacteria like E. coli, where many existing antibiotics are failing. In this study, we present a GNN GVAE pipeline applied as a case study for DNA gyrase inhibitor discovery using a curated subset of CHEMBL. A graph neural network is first trained to predict molecular bioactivity from node edge representations, providing a data driven Quantitative Structure Activity Relationship (QSAR) model tailored to this target class. To explore chemical space beyond the training set, we incorporate a Graph Variational Autoencoder (GVAE) that learns a continuous latent representation of molecular graphs and enables the generation of synthetically feasible, chemically valid structures. Although not intended as a novel architecture, the combined predictive generative framework illustrates how graph-based deep learning can support early stage antibiotic discovery under data limited conditions. The case study demonstrates that the model can prioritise known active scaffolds and propose new variants with favourable predicted properties, highlighting the potential and limitations of GNN GVAE pipelines for assisting target-focused molecular design. 

---
# Discourse Boundaries Shape Context Retrieval in Language Models 

**Authors**: Matthew DosSantos DiSorbo, Kieran Murphy, Harang Ju  

**Link**: [PDF](https://arxiv.org/pdf/2612.12193)  

**Abstract**: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Boundary influence decays over a short range of token positions, with distinct decay profiles across attention heads. In natural-language tasks, chat-template boundaries also shift the relative influence of evidence on model predictions. This includes increased effective weighting of post-boundary evidence, even when models natively overweight older information, sometimes by an order of magnitude. Together, these results identify boundary-sensitive attention as a mechanism that shapes access to context and show how discourse formatting can alter the information used by language models. 

---
# Learning to Sculpt with Programmable Nematic Membranes 

**Authors**: Igor Halperin  

**Link**: [PDF](https://arxiv.org/pdf/2612.12186)  

**Abstract**: Physical intelligence stores information and computes responses in the material of a body itself, rather than in algorithms running on computing hardware separate from the body. We study a form of it in which a closed elastic membrane stores a three-dimensional shape and recovers it from a sphere on cooling. The membrane is a closed shell of nematic elastomer plates enclosing a gas. Every triangular plate carries a programmed rest metric, and every pair of adjacent plates a rest angle, both computed from the target. In the simplest design each plate takes its own metric in the target and each pair the angle between its two plates there. This one-step, local imprint resembles Hebbian storage in a Hopfield network, in that local information about the target fixes a preferred relation of each pair of plates, and recall is the relaxation of the shell toward the stored shape. Our targets are two scanned human heads, a carved bust (head A) and a head with closed eyelids and lips (head B). We keep the programme within the limits of an available liquid crystal elastomer. Within these limits head A is a stable equilibrium and is recovered from its sphere by cooling, also from dented spheres, with fabrication errors and with faster cooling. The folded scan of head B cannot be stored, but a version with sealed eyelids and lips and rounded creases can, and it is recovered by cooling as well. The simulations use material parameters, wall dimensions and cooling conditions within the reach of available elastomers and fabrication methods. 

---
# TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction 

**Authors**: Yichuan Deng, Mohan Cao, Xiuyuan Wu, Wenqi Wang, Huayu Wang, Yuguang Li, Zixuan Liu, Linda Shapiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.12180)  

**Abstract**: Streaming 3D reconstruction requires recurrent models to integrate new observations while retaining geometric information from earlier frames. Repeated strong updates to a fixed-size latent state can erode this accumulated evidence, leading to trajectory drift over long sequences. We find that the preferred memory write rate decreases with sequence horizon, and that its overall magnitude matters more than its allocation across tokens on long indoor streams. Motivated by these findings, we introduce TAP3R, a training-free streaming reconstruction method with slow and fast recurrent states. A calibrated temporal write rate annealing schedule reduces the slow state's write rate as observations accumulate to preserve geometric context, while a discrepancy-adaptive fast state tracks local motion. Gated pose fusion combines fast relative motion with the slow-state pose reference to maintain global consistency and accurate local tracking. Both states share a frozen backbone but are updated independently. The annealing schedule can also control the mean write rate of existing adaptive gates while preserving their token-wise ordering. On held-out ScanNet++ at 60 fps and 4,500 frames, TAP3R achieves 0.225 m absolute trajectory error (ATE) compared with 1.070 m for TTT3R. Compared with its slow state alone, it reduces rotational relative pose error (RPE) from 2.246 degrees to 0.658 degrees while retaining comparable trajectory accuracy. 

---
# Scalable Simulation of Humanoid Walking on Sand with Learned Contact 

**Authors**: Mohammad Amin Nabian, Mohammadmehdi Ataei, Junnosuke Kamohara, Clemens Schwarke, Yunrong Guo, Yashraj Narang, Gilles Daviet, Sanjay Choudhry  

**Link**: [PDF](https://arxiv.org/pdf/2612.12146)  

**Abstract**: Training humanoid walking policies on sand requires predicting how yielding terrain changes foot contact forces. The material point method (MPM) resolves this interaction accurately, but simulating particles makes policy training expensive. We test whether explicit particles can be replaced during training by the deforming local sand surface, the geometry of the intruding body, and its recent motion. We introduce Neural Sand Contact (NeSC), a learned contact surrogate coupled to a rigid-body simulator. Trained only on scripted MPM contacts, NeSC updates a terrain elevation map, predicts for each surface element of the foot the maximum force the sand can resist in a given direction of motion, and applies the contact force and torque within these limits that most reduce the foot's kinetic energy (maximum dissipation). On held-out MPM contacts with prescribed body motions, NeSC nearly halves force prediction error relative to resistive force theory (RFT), a widely used reduced-order model of granular resistive forces, fitted to MPM contacts (32.1 % versus 60.7 % normalized RMSE). Humanoid policies trained with NeSC on planar sand transfer zero-shot to a full MPM sand bed across flat, sloped, and unseen uneven terrains without falling, matching policies trained in local moving-patch MPM in speed tracking (89-96 % versus 85-90 % of commanded speed). In three hardware trials, a NeSC-trained policy walks on real sand tilted up to 20 degrees. These results suggest that a learned contact model can replace particle simulation for humanoid walking on sand, and its higher throughput accelerates policy training 60-fold (120 to 2 GPU-hours). 

---
# Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist 

**Authors**: Sneh Patel, Yuvraj Sehgal, Mahsa Panahandeh, Francois Tetreault, Naser Ezzati-Jivan  

**Link**: [PDF](https://arxiv.org/pdf/2612.12143)  

**Abstract**: Engineers at Ciena diagnose slow and stuck programs from Linux kernel traces. Reading a trace takes expertise, and a trace is far too large and too interleaved for a large language model (LLM) to read: a model that sees only part of it declines to answer or reports a problem that is not there, and a false alarm costs an engineer hours. We present TraceAssist, an assistant inside Trace Compass in which code measures and the LLM explains. Analyzers compute measured findings from the whole trace; the LLM makes only small decisions that code checks, writes the answer from the findings alone, and opens the Trace Compass views that show the evidence. To measure false alarms as well as answers, we built TraceSymptoms, a benchmark of nine fault-switch programs whose 56 traces come with answer keys written by the programs themselves, and whose questions are asked of traces with and without each symptom. TraceAssist's verdicts reach a balanced accuracy of 0.93, stable across three runs, against 0.58-0.69 for baselines in which an LLM reads trace text or TMLL's analyses. A coding agent with the same answering model and a shell over the whole trace finds nearly as many problems (recall 0.91 against 0.93), but raises nearly five times as many false alarms, most of them on the everyday wording of the questions, and takes 13 times as long per answer. 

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
# ORDO: Order-Constrained Reference Memories for Label-Free Surgical Phase Recognition 

**Authors**: Mohammad Almansoori, Ivo Gollini Navarrete  

**Link**: [PDF](https://arxiv.org/pdf/2612.12085)  

**Abstract**: Surgical phase recognition depends on dense annotation. Surgical vision--language models recognise phases zero-shot, but their per-clip predictions are noisy: SurgCLIP-$\beta$, the strongest public surgical model, reaches only 39.8 macro-F1 on Cholec80. We show that these noisy scores become reliable labels once each video is aligned as a whole to the documented order of the procedure. We build on this observation to propose ORDO, which turns unlabelled recordings of past operations into an order-constrained reference memory. ORDO aligns each recording to the phase order by dynamic programming, refines the labels against the visual prototypes they define, and records the phase durations they imply; new videos are scored against the prototypes and segmented by an explicit-duration decoder, with no annotation, no training and no adaptation to the evaluated videos. ORDO sets a new state of the art for label-free phase recognition on Cholec80 and AutoLaparo, 70.3 and 67.6 macro-F1, 12.0 and 6.6 F1 above the previous state of the art; it outperforms training-free CLIP adaptation methods by 6 to 30 F1 on four test sets, improves SurgCLIP-$\beta$ on every test video and on Cholec80 exceeds a 16-shot linear probe. Controlled experiments trace the gain to labelling the support videos in order: ORDO beats per-clip labelling of the same scores in all 80 random support sets on Cholec80 and Strasbourg, order-free labellings that guarantee phase coverage recover none of it, and a wrong order collapses the method while deviations in the recordings do not. The two resources ORDO needs, unlabelled recordings and a documented sequence of steps, exist for any standardised procedure. 

---
# Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset 

**Authors**: Hossein Shokouhinejad, Kwasi Boakye-Boateng, Franklin Oduro, Quazi Mahfuza Tasnim Mohona, Shabnam Saderi Oskouei, Samaneh Bidabadi, Mustafa Kamal Taqi, Ali A. Ghorbani  

**Link**: [PDF](https://arxiv.org/pdf/2612.12073)  

**Abstract**: The increasing adoption of IEC 61850-based digital substations has improved interoperability, automation, and operational efficiency in modern power systems. However, the extensive integration of communication networks and intelligent electronic devices has also expanded the cyberattack surface of critical power infrastructure. Despite significant advances in intrusion detection and cyber-physical security research, the availability of realistic and publicly reproducible datasets remains limited, hindering the development and evaluation of effective cybersecurity solutions. This paper presents a benchmark dataset generated from a laboratory-scale IEC 61850 digital substation testbed that incorporates industry-grade devices across process, bay, and station levels. The testbed includes multi-vendor intelligent electronic devices, process-level sampled value communications, GOOSE-based protection coordination, and MMS-based supervisory control interactions. The dataset captures normal operating conditions, power system fault events, and multiple cyberattack scenarios aligned with the MITRE ATT\&CK framework for Industrial Control Systems, including False Data Injection, Replay, and Denial-of-Service attacks targeting the SV protocol. More than 10 million labeled SV samples were collected together with synchronized GOOSE and MMS traffic traces. To demonstrate the utility of the dataset, several machine learning and deep learning models, including Naive Bayes, Decision Tree, XGBoost, MLP, and LSTM networks, were evaluated on a six-class classification task. The proposed dataset provides a realistic benchmark for cybersecurity research in IEC 61850 environments and supports the development and evaluation of advanced data-driven protection mechanisms for digital substations. 

---
# Beyond Mel-Spectrograms: Continuous Codec Latents as Acoustic Targets for Alignment-Free Flow-Matching TTS 

**Authors**: Gauri Tripathi, Akash Paswan, Adarsh Arigala, Srinivasan Umesh  

**Link**: [PDF](https://arxiv.org/pdf/2612.12071)  

**Abstract**: Mel-spectrograms are widely used as acoustic targets for alignment-free flow-matching text-to-speech (TTS). We explore continuous neural codec latents as an alternative, demonstrating improvements in synthesis quality and training convergence with AudioDec. Within A-DMA, we replace mel-spectrogram targets with continuous AudioDec latents and reconstruct speech through a frozen codec decoder. On LibriSpeech-PC test-clean, the AudioDec-based system achieves 1.74% word error rate and 4.16 UTMOS, compared with 2.24% and 4.05 for the mel-based baseline. A 23-listener study further supports improved perceived speech quality, with MOS increasing from 3.90 to 4.14. Under the adopted frame-based batching configuration, the system reaches the baseline's final word error rate in approximately 180k rather than 400k updates. Improvements in intelligibility and predicted quality also extend to noisy and bandwidth-degraded reference conditions. Reconstruction studies across AudioDec, EnCodec, and DAC, together with a learned DAC bottleneck experiment, provide complementary analysis of acoustic target selection. These results demonstrate the potential of continuous AudioDec targets and motivate acoustic target design as a practical direction for improving alignment-free TTS. 

---
# Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware 

**Authors**: Peter Böhm, Saimunur Rahman, Abdelwahed Khamis, Sagun Man Singh Shrestha, Chris McCool, Peyman Moghadam  

**Link**: [PDF](https://arxiv.org/pdf/2612.12066)  

**Abstract**: Vision-language-action (VLA) models bring foundation-model perception to robot navigation, but they are commonly evaluated with the model off-board, while a robot in the field must run its policy on an embedded computer. We propose a deployment method that brings GemNav, a Gemma-4-based navigation VLA, fully on-board NVIDIA Jetson Thor and Orin: a single-forward discrete readout that removes the autoregressive action-decoding loop, a strongly-typed TensorRT export with precision assigned per component by graph surgery, and behavioral validation gates. The deployed engines run one control tick in 261 ms on Thor and 398 ms on Orin, track the PyTorch reference to within centimeters per goal modality, and reproduce its obstacle-avoidance behavior; with the same checkpoint, the autoregressive path takes 962 ms. An empirical study of the remaining deployment levers finds that on this hardware integer quantization buys memory at the cost of latency and energy: four-bit weights cut peak memory by about 30% but add 42-138% latency and lose the image-goal modality. Export failures are silent, and an engine can build, emit plausible trajectories, and be blind; the proposed gates catch what offline parity metrics miss. 

---
# RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies 

**Authors**: Yi Ru Wang, Carter Ung, Evan Gubarev, Christopher Tan, Max Argus, Florian Shkurti, Homanga Bharadhwaj, Siddhartha Srinivasa, Dieter Fox  

**Link**: [PDF](https://arxiv.org/pdf/2612.12064)  

**Abstract**: Generalist robotic manipulation policies are expanding in capability, yet their evaluation remains largely confined to tasks anticipated at benchmark design time. We introduce RoboCommons, a language-driven, multi-framework harness for open-ended evaluation that enables users to specify behaviors they wish to evaluate and translates these requests into verified, executable tasks within existing manipulation frameworks. Generated tasks accumulate in a shared, searchable repository, enabling researchers to construct targeted evaluations and continually expand evaluation coverage. Across three manipulation frameworks and more than 300 generated tasks, we show that repository growth increases measured task diversity across language, visual observations, and motion. Our automated verifier achieves 98.5% correctness among accepted tasks under human adjudication while retaining 93.6% of valid tasks. A 26-participant user study demonstrates significantly higher usability and lower perceived workload compared to GenSim and Cursor. Evaluating eight policies across 15 policy-framework combinations and 35,000 episodes, we show that targeted task families and linked variations reveal capability gaps obscured by aggregate success rates, while difficulty-calibrated ratings enable efficient policy comparison under incomplete evaluation coverage and adaptive task selection. Together, these results establish a foundation for robotic evaluation as an extensible, cumulative process that evolves alongside the capabilities it seeks to measure. 

---
# Rearchitecting the KV Cache for On-CPU LLM Serving 

**Authors**: Gyuyeong Kim, Soobin Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.12029)  

**Abstract**: We present TileKV, a new KV cache for prefix caching in LLM serving on CPUs with matrix engines. Unlike existing KV caches for GPUs, TileKV targets the time of reading cached KV, not only its size, because CPUs read cached KV at a far lower rate than GPUs. On such CPUs, 1) a hit request is expensive because existing attention kernels read its cached prefix many times, and 2) a quantized KV format is not always faster because of type conversion at every read. Specifically, TileKV first ensures that the attention computations of a hit request share each read of its cached prefix, so that the request reads the prefix only a few times. Second, to reduce the number of bytes to read, TileKV stores cached KV as INT8, a type that the matrix engine can multiply directly without type conversion. Lastly, TileKV forms each step based on the predicted time of reading cached KV, to keep decode requests within their TPOT SLO. We implement TileKV in vLLM on CPUs with Intel AMX. Experiments show that TileKV improves goodput over vLLM by up to 48.3x. 

---
# AI swarms and democracy: Expert forecasts of threats, countermeasures, and opportunities 

**Authors**: Jonas R. Kunst, Daniel T. Schroeder, Mohammed K. A. Abdulzahra, David Agranovich, Dolores Albarracin, Sacha Altay, Lisa P. Argyle, Andrea Baronchelli, Joshua Becker, Battista Biggio, Sarah Birch, William J. Brady, Nadia M. Brashier, Kathleen M. Carley, Stefano Cresci, Renee DiResta, Ullrich K. H. Ecker, James Evans, Lisa K. Fazio, Faisal Feroz, Emilio Ferrara, David Garcia, Sandra González-Bailón, Philipp Hacker, Manoel Horta Ribeiro, Stephan Lewandowsky, Siwei Lyu, Ferran Martinez i Coma, Filippo Menczer, Brent Mittelstadt, Mohsen Mosleh, Septiaji Eko Nugroho, Chinasa T. Okolo, Lukasz Olejnik, Jürgen Pfeffer, Clara Pretus, Walter Quattrociocchi, Steve Rathje, Jon Roozenbeek, 'Gbenga Sesan, Peter Stone, Benjamin Strick, Heidi Tworek, Risto Uuk, Jay J. Van Bavel, Onur Varol, Luisa Verdoliva, Claire Wardle, Rory White, Jillian C. York, Savvas Zannettou, Anton Gollwitzer  

**Link**: [PDF](https://arxiv.org/pdf/2612.12012)  

**Abstract**: Coordinated networks of AI agents that maintain persistent identities, adapt to human responses, and operate across platforms ('AI swarms') are now feasible, yet their effect on democracy is uncertain. Here, we report a Delphi study in which 63 experts across eight fields proposed threats, countermeasures, and opportunities; 47 rated the 105 statements and 44 re-rated those without consensus. Experts rated 29 of 41 threats as likely within two years, with likelihood unrelated to severity: false political narratives were rated most likely, and swayed elections most severe but least likely. None of the 39 countermeasures was rated both effective and feasible. Those rated most effective, such as platform liability and proof of personhood, were rated low in feasibility, for political more than technical reasons. Experts expect AI swarms to erode the information environment rather than decide elections, and closing the gap between effective and feasible countermeasures is primarily a governance problem. 

---
# Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving 

**Authors**: Arash Akbari, Nirav Savaliya, Vikrant Nagpure, Haruya Ishikawa, Yuki Kizumi, Yanzhi Wang, Nakul Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.12009)  

**Abstract**: Vision-language-action (VLA) models are emerging as a promising paradigm for autonomous driving, but their latency poses substantial challenges for real-time deployment. Two operations account for much of this cost: processing multi-camera visual histories and generating reasoning token by token. To overcome these limitations, we propose GlanceDrive, an acceleration framework for driving VLAs with three parts. First, Glance uses a small encoder to summarize changes since the last Look as compact delta tokens, which the VLA reads through gated attention alongside the Look's cached context. Second, a Gaze Policy dynamically selects Look (read all camera frames), Glance (read compact visual updates), or Hold (follow the current plan). Third, One-Pass Decide scores candidate decision phrases in a single forward pass and plans from the selected phrase's cached representation. We also introduce a real-time AlpaSim protocol that advances the vehicle on its previous plan during measured inference delays, revealing consequences hidden by standard evaluation that pauses for predictions. Across PhysicalAI-AV and nuReasoning, open-loop speedups in average computation per timestep reach 9.3-10.1$\times$ for Alpamayo 1.5, 2.0-2.2$\times$ for FlashDrive and 6.1-8.6$\times$ for Qwen-Drive-1.0, respectively, with comparable or lower minADE and improved nuReasoning planning scores. On standard (offline) closed-loop AlpaSim, GlanceDrive maintains comparable driving quality at 4.5$\times$ lower simulation-step latency; real-time evaluation preserves its standard-evaluation driving quality as slower baselines deteriorate. 

---
# How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination 

**Authors**: Beatriz Almeida Felicio  

**Link**: [PDF](https://arxiv.org/pdf/2612.11997)  

**Abstract**: Compressed reasoning models are usually validated by one accuracy value at one generation budget, which hides how long chain-of-thought breaks. We study 84 compressed variant-task combinations of six reasoning models from three families, on math, science, general reasoning and code. Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations (Holm-corrected), in two forms. Pruning and uncalibrated 3-bit quantization mostly produce token-periodic loops, of which doubling the budget resolves 1%; GPTQ at 3 bits mostly produces long traces without a loop, many of which end within a doubled budget. Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping. Real this http URL kernels reproduce it, including total non-termination in a 1-bit format. Practical guidance follows: calibrated 4-bit quantization of a larger model is close to a smaller dense model at equal weight memory while 3-bit is not, calibration length matters for 3-bit GPTQ, and a causal loop detector approaches the accuracy of forcing an answer with 29-64% fewer tokens for loop-dominated compressors. Compression does not make repetition more self-reinforcing; compressed models start loops from states that the dense model leaves. 

---
# PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling 

**Authors**: Louis Bradshaw, Zhi Zhong, Shuyang Cui, Keisuke Toyama, Kin Wai Cheuk, Christian Simon, Seungheon Doh, Qiyu Wu, Wei-Hsiang Liao, Shusuke Takahashi, Yuki Mitsufuji  

**Link**: [PDF](https://arxiv.org/pdf/2612.11981)  

**Abstract**: Piano transcription and rendering connect the acoustic and symbolic domains of music in opposite directions, but models that unify these tasks have historically lagged behind task-specific methods. One approach to unified modeling is to formulate both tasks as inverse sequence-to-sequence problems that share a token representation space; however, audio input and output formats appropriate for each task differ significantly. In this paper, we investigate this challenge and present PianoPoet, a single-checkpoint autoregressive framework that unifies both tasks with a shared transformer backbone. PianoPoet shares a common MIDI tokenizer for both directions while decoupling audio representations: continuous semantic audio frames for fine-grained transcription and discrete acoustic tokens from a piano-specific codec for realistic piano rendering. PianoPoet outperforms prior unified models, achieves the best results among the evaluated generative transcription methods, and outperforms specialized rendering methods on most evaluated metrics. It supports full-band stereo rendering, as well as acoustic style and stereo-position control through acoustic conditioning. Ablations show that the proposed framework allows both directions to share a common backbone while maintaining performance comparable to its single-task variants. 

---
# Programming Model Behavior with Metagradient-Optimized Data 

**Authors**: Jiayun Wu, Matan Shtepel, Terrance Liu, Yizhan Huang, Keltin Grimes, Sarah H. Cen, Zhiwei Steven Wu, Andrew Ilyas  

**Link**: [PDF](https://arxiv.org/pdf/2612.11947)  

**Abstract**: Can we instill specific, complex behavior into models by training them on carefully-designed data that does not reveal the intended goal (and may even seem meaningless)? In this paper, we study a problem that we call constrained synthetic data generation (CSDG), where the goal is to design training data that optimizes a specific behavior in the resulting model, as captured by a prespecified function. We introduce a general family of methods for solving CSDG problems, all of which rely on metagradients: gradients taken through the model training process. We evaluate several instantiations of our framework on a known task called "subliminal transfer", where the objective is to direct behaviors through seemingly meaningless data. Our methods achieve success rates over 90% across multiple behaviors, including cases where existing methods show near-zero transfer. In one setting where prior methods instill an owl preference on only 1% of prompts, our methods instill the preference on 98% of prompts. These results demonstrate not only that carefully-designed training data can drastically change model behavior, but also that it is possible to target precise and complex model behaviors via training data. 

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
# LLM Evaluation Discrepancies and How to Prevent Them 

**Authors**: Stylianos Psychias, Hanna Hubarava, Juri Opitz, Pius von Däniken, Andrianos Michail  

**Link**: [PDF](https://arxiv.org/pdf/2612.11906)  

**Abstract**: A benchmark score means little without the procedure that produced it. Yet as scores are reproduced, republished, and cited across public sources, the procedures behind them are often lost. We harmonize 46,559 evaluation records from 12 public sources, covering 7,398 models and 1,954 benchmarks, and audit what procedural information they retain. The most consequential fields are also among the least documented: no source records the scoring mode as a field, and none of the ten leaderboard interfaces identifies the evaluation harness. This missing information makes score discrepancies across sources difficult to interpret. Only 0.69% of model-benchmark pairs are reported by more than one source, and most of those disagree, in some cases by over 30 percentage points, without enough information to explain why. In one such case, a leaderboard ranks fixed answer choices, while the model report scores answers generated with step-by-step reasoning. Both scores are reproducible, but do not measure the same thing. A further issue is that some evaluation reports reuse scores, creating the appearance of independent measurement. Controlled experiments show the influence of deviating protocols: on the math-reasoning benchmark GSM8K, prompt format alone explained 27% of score variance, whereas sampling temperature accounted for less than 1%. Based on these gaps, we introduce EvalSpec, a minimum reporting specification of the fields needed to interpret and compare benchmark scores. 

---
# PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks 

**Authors**: Marina Neseem, Ganesh Ajjanagadde, Sweta Priyadarshi, Vikram Suresh, Rangharajan Venkatesan, Ben Keller, Aniket Shivam, Pradeep Ramani, Andrii Skliar, Luke Alonso, Tijmen Blankevoort, Brucek Khailany  

**Link**: [PDF](https://arxiv.org/pdf/2612.11878)  

**Abstract**: Large language models are often bottlenecked by memory bandwidth and storage, motivating ultra-low-bit parameter compression. Existing vector quantization (VQ) methods rely on explicit codebooks or complex structured decoding, making high-dimensional VQ costly. We show that increasing vector dimension consistently improves reconstruction quality and prove that random codebooks in $2d$ dimensions outperform any structured codebook in $d$ dimensions at the same bitrate. We introduce PRQ, which represents vectors as compact pseudo-random seeds and decodes them directly into FP4 values through lightweight deterministic generation. PRQ enables large, implicit high-dimensional codebooks without codebook storage, with efficient on-the-fly decoding for FP4 tensor-core inference. Across the Qwen3.8, Gemma-4, DeepSeek-V4, and Nemotron-3.5 families, PRQ achieves competitive accuracy with prior VQ methods on reasoning and agentic benchmarks. With finetuning, 16-dimensional PRQ achieves Pareto-optimal accuracy-compression trade-offs at 1 bit per parameter, extending beyond the commonly assumed 2-bit limit. On DGX Spark, PRQ achieves up to 3.7x GEMM speedup and up to 38% higher end-to-end generation throughput over NVFP4. 

---
# A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning 

**Authors**: Adrian Mircea Nenu, Satya Prakash Dash, Victor M. Yeom-Song, Yingxiao Huo, Beining Zhang, Yihe Zhou, Hossein Abdi, Brendan Bennett, Samuel Kaski, Mingfei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.11873)  

**Abstract**: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting an anchor policy by exponentiated advantages, and in the M-step, a parametric policy is projected onto that target through weighted maximum-likelihood estimation. We organize the surveyed literature according to modifications that methods make to the canonical EM loop's E-step or M-step. In addition, we consolidate the practical implementation techniques, including temperature adaptation, advantage estimation and filtering, and trust-region constraints. Finally, we empirically examine a subset of these techniques and provide diagnostics, code-level optimizations, and reproducible implementations. 

---
# Central Limit Theorem and Gaussian Fluctuations for Mean-Field Transformer Dynamics 

**Authors**: Andrej Srakar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11871)  

**Abstract**: We study Gaussian fluctuations around the mean-field limit of self-attention dynamics obtained by interpreting token representations as an interacting particle system on the unit sphere. The finite system is deterministic conditional on its initial token embeddings; its randomness is generated by an i.i.d. initial sample. The attention weights are normalized exponentials of query-key interactions, and the value map determines the transported direction. We compute the first variation of the normalized attention velocity with respect to the underlying probability measure, which yields an explicit linear nonlocal operator governing the fluctuations. For the exponential attention kernel we prove, without any further assumption, a stability estimate in negative Sobolev spaces (by a Lagrangian argument in the spirit of Dobrushin), a quadratic bound on the Taylor remainder, tightness, and uniqueness of the limit. The limiting process is the unique centered Gaussian solution of a deterministic linear nonlocal transport equation, with covariance inherited entirely from the initial empirical measure; in particular, no additional time-white noise appears. We give a backward-propagator representation and an explicit space-time covariance formula. The result is a functional central limit theorem in a path space of negative Sobolev distributions. We finally discuss the distinction between this particle-system fluctuation theorem and neural tangent kernel limits for random, finite-width parameterizations. 

---
# Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes 

**Authors**: Fu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.11863)  

**Abstract**: We develop Attention Dynamics and Context Spectroscopy (ADCS), a quantitative theoretical framework that establishes contextual relationships among discrete tokens through attention dynamics and represents their evolution in a continuous frequency domain. Using complementary statistical and neural probes, we demonstrate that dataset characteristics can be quantitatively identified through their projections into probe-specific spectral response spaces. This formulation establishes a foundation for interpreting contextual information processing in large language models. We treat attention trajectories as the dynamical objects and construct normalized context line shapes from their accumulated phase response. The theory establishes continuity, order sensitivity, contraction, spectral overlap, mixture geometry, and multi-probe fingerprints. As a first application, four instruments (Bayesian, Pythia, SmolLM2, and SmolVLM) characterize 41 controlled conditions through 164 group spectra. The statistical reference distinguishes context count from statistical separation. On matched records, the probes reveal different spectral relationships among the same groups; controlled contrasts resolve statistical, textual, and visual characteristics. The measurements generalize dataset analysis from nominal diversity to complementary spectral maps. This foundation motivates context-focused LLM training, characteristic model fingerprints, and expert-resolved spectroscopy. 

---
# When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents 

**Authors**: Ajitabh Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.11854)  

**Abstract**: Single-turn reinforcement learning with verifiable rewards (RLVR) is the default recipe for post-training small tool-use agents after supervised fine-tuning (SFT) on distilled trajectories. We report a controlled null result: across seven RLVR objective formulations, spanning token-, sequence-, chunk-, and multi-objective-level ratios, sharing one anchor checkpoint, reward stack, and training budget, no formulation improves over its SFT initialization beyond seed noise. Training telemetry reveals why. On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind. Raising rollout entropy extends gradient-alive windows yet moves outcomes by nothing: the bottleneck is information, not exploration. We close the loop by executing the tool loop during rollout so the same rewards observe whole trajectories. This repairs the smallest model's collapse: the 2B SFT anchor, which completes only 4.3% of evaluation trajectories, reaches 58.7% under multi-turn GRPO (p = 4.5e-129, n = 3 seeds), matching a 4B SFT agent at half the parameters; and grounded finals (answers traceable to tool payloads) rise in lockstep, 3.7% to 56.0%. Checkpoint analysis traces the gain to the pre-saturation window: 48 of 52 points land by step 25; later steps neither help nor preserve the peak. Whether credit is assigned per trajectory or per turn is secondary (p = .086, consistent across seeds): once outcome rewards saturate at structural correctness, per-turn signal is largely redundant and the binding constraint shifts to reward informativeness. Two infrastructure masquerades each moved scores 10-14 points before trace forensics exposed them. We contribute the diagnosis, the repair, and the forensic protocol behind both. 

---
# Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent 

**Authors**: Hakan Torun, Ali Yılmaz  

**Link**: [PDF](https://arxiv.org/pdf/2612.11850)  

**Abstract**: Coding agents are billed per token, and most of those tokens are chosen not by the model but by the harness around it. Yet little is documented about what a cost problem looks like from inside a shipping agent. We measure what the harness does to cost in puq code, our production terminal coding agent developed by XON. The measurements cover 504 test-graded multi-turn benchmark sessions, single-turn task runs and same-model comparisons with five other agents. A harness has two kinds of lever. Optimizations are fixed rules, such as cache layout and digests of tool output. Decisions are made by a small decision model: which tools, search results, effort and model to use. Each call's prompt grows by the previous call's output, thinking included, and by 0.39-0.49 tokens per character of tool output. Four classes of harness defects silently re-billed context already paid for, and two numbers in every usage report expose them. With model, effort, task prompts and tests fixed, optimizations cut the cost of a twelve-turn session by 51% on Claude Opus 5.5 and 28% on Sonnet 5.5. Decisions saved the most: dropping effort from high to medium cut cost by 17-40%. With its model router choosing Sonnet, puq code finished a new real-world benchmark for 65% less than Claude Code on Opus, with every test passing. All decisions together cost under 0.1% of a session. On the same models, puq code cost about as much as Claude Code at equal settings, or slightly less. In short sessions it cost less than Claude Code with a developer's everyday profile, and in small samples less than three vendor CLIs. Levers must be measured on whole sessions: gains of 40-61% on single-turn tasks fell to within noise in sessions, and several levers that saved tokens per call raised cost. 

---
# Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions 

**Authors**: Suparshva Jain, Shubham Paliwal, Arushi Jain, Amit Sangroya, Monika Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.11849)  

**Abstract**: Transforming natural language process descriptions into process flow diagrams (PFDs) can streamline engineering workflows, reduce design errors, and accelerate early-stage process development. We present \textit{Text2Flowsheet}, an interactive system that converts textual process specifications into DWSIM-compatible flowsheets, enabling seamless integration with simulation environments for further analysis. Given a process description, the system generates a structured flowsheet in which unit operations are connected via material streams, forming a simulation-ready process representation. Text2Flowsheet leverages a stepwise LLM-driven workflow combined with validation mechanisms to ensure structural consistency and simulator compatibility. We evaluate the system using structural similarity metrics and DWSIM import success rates, demonstrating robust performance across processes of varying complexity and showing that structured generation with validation improves usability over zero-shot approaches. By enabling engineers to iteratively refine flowsheets through natural language interaction, \textit{Text2Flowsheet} supports rapid prototyping, reduces manual effort, and integrates effectively into industrial process design workflows. 

---
# Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention 

**Authors**: Qiang Huang, Jin Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.11848)  

**Abstract**: Stochastic interventions provide a flexible framework for causal effect estimation when deterministic treatment assignment is infeasible or scientifically undesirable. In many medical and policy applications, interventions seek to modify the probability of treatment rather than assign a uniform treatment decision. This paper studies incremental propensity score interventions, which multiplicatively shift the odds of treatment while preserving the stochastic nature of the observational policy. We formalize two policy-relative estimands: the Stochastic Average Treatment Effect (SATE), which quantifies the population-level change in expected outcomes under an incremental stochastic policy relative to the observed policy, and the Stochastic Conditional Average Treatment Effect (SCATE), which characterizes heterogeneous effects across covariate profiles. When the propensity score is known, we derive an efficient influence function (EIF)-based SATE estimator that corrects outcome regression error through residual adjustment. When the propensity score is unknown, we introduce a representation-learning framework that decomposes the covariates into three role-specific components, allowing more reliable estimation of the nuisance functions for the SATE estimation. For SCATE, we construct an EIF-based pseudo-outcome whose conditional expectation equals the target effect and estimate this conditional expectation through cross-fitted regression. Extensive experiments on simulated and real-world data demonstrate that the proposed framework improves both SATE and SCATE estimation task under incremental propensity score interventions. 

---
# When Better AI Negotiators Make Worse Markets 

**Authors**: Mikayel Sukiasyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11839)  

**Abstract**: As AI agents become capable enough to take over economically meaningful decisions, some of the central challenges of delegation will be economic rather than technological. Delegates must obtain information from principals who have their own incentives over the outcomes that information produces. In a general model of delegation, we show that loyal delegates keep principals candid, whereas adding social concern to AIs undermines truthful disclosure. When mechanism rules can be redesigned, any equilibrium outcome achievable with socially concerned delegates can be implemented with loyal ones and truthful reporting, so social goals belong in the institution. We then examine contemporary language models as an early empirical window into these incentives, testing eight frontier models as delegates in a bilateral trade setting. When principals are candid about their valuations, two rounds of chat bring seven of the eight models close to first best, capturing 99.5-100% of the available surplus, above what human strangers achieve in experiments and on par with human acquaintances in the same game. Yet this cooperative bargaining already creates substantial incentives for strategic disclosure. Because the trading price moves with what a delegate learns, principals gain by shading their reports even when delegates are instructed solely to serve their own side. Holding the seller side and observed bargaining behavior fixed, a one-sided communication equilibrium between buyers and their delegates collapses to a single coarse message plus exit, pushing welfare below what the same models achieve without talking. Evaluations that take user preferences as given may therefore offer an incomplete picture of the economic value of AI delegation. 

---
# Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act 

**Authors**: Ismail Hossain, Tanzim Ahad, Sai Puppala, Md. Jahangir Alam, Sajedul Talukder  

**Link**: [PDF](https://arxiv.org/pdf/2612.11838)  

**Abstract**: Third-party agent skills bundle natural-language instructions with executable code, dependencies, tool declarations, and access to persistent state. Large-scale measurement has shown that malicious skills already exist in public registries and that their behavior spans both code and instructions. However, knowing a skill is malicious only after it runs does not stop it from causing harm. We present SkillMediator, a defense that places three enforcement points along a skill's life cycle: artifact vetting before installation, task-scoped authorization when the skill is invoked, and action-level containment while the agent runs. SkillMediator turns each skill into a capability and evidence graph, combines deterministic analysis with structured semantic judges, and intercepts high-impact actions such as process execution, file writes, package installation, network transmission, credential reads, memory writes, and delegation. For each such action, the runtime gate asks whether the action is supported by the user's current task and by the skill's declared purpose, rather than treating powerful capabilities as malicious by default. We evaluate SkillMediator on an internal marketplace corpus, a temporal holdout, three agent platforms, and an external test set built from Liu et al.'s behaviorally verified malicious-skill corpus, against artifact scanners, guard models, and agent runtime defenses. Across the combined runtime suite, SkillMediator lowers attack success from 55% to 10% while keeping benign task success at 89%, compared with 92% without any defense; static least privilege reaches 8% attack success but completes only 53% of benign tasks. Under trajectory-adaptive attacks, attack success against SkillMediator rises to 22%. 

---
# Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA 

**Authors**: Muhammad Waseem, Anmol Wajid, Zheying Zhang, Kalle Kulonen, Mateen Abbasi, Viljami Järvinen, Tommi Mikkonen, Pekka Abrahamsson  

**Link**: [PDF](https://arxiv.org/pdf/2612.11837)  

**Abstract**: Software agents can delegate and perform tasks on behalf of users or organisations. Architecting these collaborations requires decisions about what evidence participants provide, who may access it, and whose claims the verifier accepts. Successful communication alone does not establish whether the available evidence supports verification of a collaboration constraint. We introduce Formation-Oriented Reasoning for Multi-Agent Architectures (FORMA), an architectural assessment approach that distinguishes constraint checkability, evaluation, and collaboration formation. FORMA compares evidence tactics while retaining the constraint and underlying values, exposing verification effects, information disclosure, and trust dependencies. We evaluate its implementation using FORMA-Bench, which comprises 100 architectural contexts across five domains, 582 declared worlds, and 2,250 live agent-to-agent sessions across five language-model configurations. Restricted self-assertions and private evidence each supported verification in 13.9% of worlds. Disclosure, attestation, and certification supported full coverage under the stated evidence and trust assumptions. Matched tactic comparisons recovered every initially unavailable evaluation in their common population. Integrity checks prevented acceptance under the tested integrity faults, but correctly bound dishonest evidence caused 90.5% false acceptance in applicable single-issuer conditions. Live concordance ranged from 69.6% to 100.0%. Completed verifier receipts matched frozen references, while non-concordant sessions stopped before verification. The findings identify evidence arrangements as an architectural assessment concern and distinguish verification coverage from issuer honesty and execution reliability. 

---
# Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study 

**Authors**: Garrett Xu, Zi Cheng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11833)  

**Abstract**: Between February and September 2026, US AI companies and government agencies accused eight Chinese AI developers of distillation -- which is the training, often without permission, of one model on outputs collected from stronger, existing US models. We use ByteDance as a baseline of comparison with the accused developers to understand distillation's effect, given ByteDance, a well-resourced Chinese developer, reportedly bans distillation in its development. ByteDance's flagship models are yet to be scored on Epoch's Capabilities Index (ECI); instead, we estimated their ECI scores from ByteDance's own published benchmark tables. We first subtract 4.04 ECI points from the estimated scores of ByteDance's flagship models, the average amount by which developers' own tables overstated 14 Chinese models relative to Epoch's ECI scores. Accounting for this correction, ByteDance's 2026 flagship models trail the best US models by as much as the accused developers' models from the same months. Though ByteDance appears to have more compute, which should in theory put ByteDance 1 to 3.6 months ahead of DeepSeek, ByteDance trails the US frontier by about as much as DeepSeek does. We frame the explanation as either (1) distillation gave DeepSeek about as many months as ByteDance's extra compute is worth given ByteDance did not distill, or (2) ByteDance's internal, organizational weakness cost them their theoretical lead, or a combination of both. On estimating distillation's benefit alone, we compare the accused developers' 2025 and 2026 models with US models that had comparable training compute and release date and found that the accused developers' models scored about 2.6 to 4.5 months higher (95% upper limits 5.0 and 6.4 months). If all of that advantage came from distillation, distillation would be worth a few months -- enough to explain why ByteDance is not ahead of DeepSeek. 

---
# Beyond Scalar Fitness: Counterfactual Feedback for LLM-Driven Automated Heuristic Design 

**Authors**: Tianao Kang, Yang Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11831)  

**Abstract**: Large language model-driven automated heuristic design (LLM-AHD) discovers executable heuristics for combinatorial optimization directly in program space. However, prevailing LLM-AHD frameworks provide only instance-level scalar fitness to the language model, obscuring which local decisions actually cause optimality gaps. Recent approaches that query pre-trained deep reinforcement learning (DRL) teachers refine the feedback granularity, but incur substantial problem-specific training and online inference overhead. Targeting the practical setting of few-shot, low-cost offline demonstrations, we propose CF-AHD, a counterfactual-feedback evolutionary framework. Before code generation, CF-AHD leverages a handful of small-scale offline reference solutions and applies lightweight counterfactual interventions that locally override candidate decisions while holding the rest of the candidate heuristic fixed. By directly measuring the resulting improvement in the true objective, CF-AHD filters and ranks high-gain divergences ($\Delta > 0$) to guide the LLM in formulating scale-invariant hypotheses, which are then evolved under complementary evolution with validation-based early stopping. Across Job Shop Scheduling (JSSP), Capacitated Vehicle Routing (including real-world CVRPLib X), and 1D Online Bin Packing (3D-OOD), CF-AHD consistently outperforms fixed-budget EoH, ReEvo, and standard LACE in fewer rounds while achieving over $2.5\times$ higher sample efficiency. 

---
# BC100-MultiSet: A Dataset and Multi-Task Framework for H&E-based Breast Cancer Biomarker Prediction with Nuclear Maps for Morphological Interpretation 

**Authors**: Svetlana Illarionova, Anastasiia Studenikina, Sergey Mokhnenko, Aida Akaeva, Nadezhda Alsahanova, Vyacheslav Grinevich, Rifat Hamoudi, Maxim Sharaev  

**Link**: [PDF](https://arxiv.org/pdf/2612.11823)  

**Abstract**: ER, PR, HER2, and Ki-67 are routinely assessed in breast cancer diagnosis. AI models can predict their status from H&E sections, but without showing the cellular morphology of the analyzed tissue. We assembled BC100-MultiSet, a single-center dataset of 100 patients that links 199,839 consensus-annotated nuclei in 1,000 H&E regions to six patient-level targets: ER, PR, HER2, Ki-67, nodal status, and luminal versus non-luminal subtype. We developed HoVer-NeXt-BCmtl, a multi-task extension of HoVer-NeXt that uses a shared encoder for patient-level classification, nuclear segmentation, and nuclear typing, with a flat or a structured classification head. Using four-fold patient-level cross-validation, we benchmarked it against 23 classification-only configurations, four segmentation pipelines, and three alternative multi-task models (CellViT++ MTL and BioGuide-equipped NuLite-H and nnU-Net). Multi-task models generated patient-level predictions alongside maps of individual nuclei and their cell types. Across all targets, the mean AUC was 78.0 for the flat HoVer-NeXt-BCmtl, 78.9 for nnU-Net + BioGuide, 75.7 for NuLite-H + BioGuide, 65.8 for CellViT++ MTL and 81.3 for the leading classification-only configuration. Adding classification lowered bPQ in HoVer-NeXt-BCmtl and CellViT++ MTL, but not with BioGuide. Activation maps of the flat HoVer-NeXt-BCmtl head concentrated on cells, whereas BioGuide maps were diffuse and not preferentially aligned with cells. On BC100-MultiSet, which pairs receptor labels with cell-level annotations, HoVer-NeXt-BCmtl predicted ER, PR, HER2, and subtype with AUC within the range of leading classification-only models while generating H&E-based nuclear instance maps of cellular morphology. The maps give pathologists the cellular context of the analyzed tissue. 

---
# Active Speaker Detection in Crowded Collaborative Classroom Environments 

**Authors**: Sebastian Janampa, Wenjing Shi, Sylvia Celedon-Pattichis, Marios Pattichis  

**Link**: [PDF](https://arxiv.org/pdf/2612.11818)  

**Abstract**: Active speaker detection (ASD) is extremely challenging in real-life collaborative classroom environments. In collaborative classroom environments, students are arranged into 4 to 5 small groups of 3-5 students, who interact within their group. The classroom setup generates significant crosstalk that is not present in current ASD datasets. In this paper, we develop a new real-life classroom dataset for testing the performance of ASD models for cases with significant crosstalk from 20-25 speakers and face occlusions. We also introduce a new lightweight model, LRX-ASD, with significantly fewer parameters and requiring significantly lower computational resources than current ASD methods. We show that our proposed method performs similarly to state-of-the-art models on existing datasets, while outperforming all other methods on our real-life classroom dataset. Code available at this https URL 

---
# ECO: Evidence-Centric Optimization for Robust Reasoning under Joint Audio-Visual Corruption 

**Authors**: Kyeongha Rho, Tae Wook Haam, Jongmin Choi, Kangwook Jang, Joon Son Chung  

**Link**: [PDF](https://arxiv.org/pdf/2612.11808)  

**Abstract**: Audio-visual large language models remain vulnerable when audio and video are jointly corrupted. We find that these failures lie less in the model's reasoning than in the evidence it states. The model overlooks or distorts cues that remain observable and then reasons coherently from these flawed premises, and chain-of-thought (CoT) prompting even lowers its accuracy. We propose Evidence-Centric Optimization (ECO), a two-stage training framework that targets this evidence for robust reasoning under joint input corruption. First, Corroborated CoT builds supervised fine-tuning targets from claims about the corrupted input that the paired clean input corroborates, excluding clean-only premises and reducing corruption-induced errors. Second, evidence-centric reinforcement learning branches rollouts at the evidence-reasoning boundary, credits each evidence description by the success rate of its reasoning continuations, and compares each continuation only with those sharing its evidence. An auxiliary evidence-gain term further credits evidence by how much it raises the probability of the correct answer, providing an evidence signal even when sampled outcomes tie. With all evaluation corruption types held out from training, ECO achieves the best corrupted-input accuracy on four audio-visual benchmarks without sacrificing clean accuracy, and outperforms GRPO by a larger margin on the zero-shot benchmarks. 

---
# Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models 

**Authors**: Song Jin, Jinmin Li, Chenglei Shen, Sai Wang, Haozhe Chi, Guangting Wang, Fengyun Rao, Yong Liu, Rui Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.11792)  

**Abstract**: Visually grounded reasoning writes the coordinates of the image regions it refers to into the reasoning chain, with the expectation that reasoning tied to explicit regions is more accurate. Existing evidence for this expectation is confounded: most methods fine-tune instruct models, build their traces by distilling from a stronger teacher or synthesizing from annotations, and evaluate on a few categories without a text-only baseline trained on the same samples. We revisit visually grounded reasoning with a controlled testbed built on a multimodal reasoning model, which already reasons at length. On the same training questions, we construct traces from the model itself, from a stronger teacher, and from scene graphs. We pair each grounded trace with a text-only copy that has its boxes removed, train all variants with the same recipe, and evaluate them on 17 benchmarks spanning eight capability groups. The trained models generate accurate boxes, yet for all three trace sources, grounding changes the average score by at most 0.2 points. The only clear gain is on counting with synthesized traces. The trace source, in contrast, moves the average score by up to 2.5 points. Our analysis indicates that the model learns accurate grounding, but mostly the format of grounded reasoning. The boxes point to regions the model already attends to, the reasoning that follows depends on the coordinates far less than on the words, and the boxes add coordinates to the reasoning rather than reasoning steps. These findings suggest that grounding helps only when the subsequent reasoning is conditioned on it. We release our code and the constructed training data to support fair comparison in future work. 

---
# APPv2: Adaptive Patch Tokenization for Joint Operator Learning of Ship Flow and Hull Pressure 

**Authors**: Fenglei Han, Wenhua Huo, Wangyuan Zhao, JiaYi Han, Jialin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11789)  

**Abstract**: Iterative ship hydrodynamic design requires simultaneous evaluation of free-surface flows and hull surface pressures, yet the high computational cost of high-fidelity computational fluid dynamics simulations restricts rapid assessment across candidate hull forms and speeds. When processing large-scale, non-uniform dual-domain samplings, neural operators must balance discretization flexibility, computational efficiency, and fine local physical details near the hull waterline. We propose APPv2 and construct APP-OFormer by combining adaptive patch partitioning tokenization with an OFormer backbone for joint dual-domain operator learning. Guided by a hull-disturbance spatial prior, APP performs generalized quadtree partitioning across the free-surface domain and parameterized wetted hull surface, applying quadrature-weighted integral aggregation to condense dense samplings into a compact unified token sequence. Coupled with explicit operating-condition encoding and continuous coordinate queries, APP-OFormer jointly predicts five-channel free-surface fields and wetted-hull surface pressure coefficients. Evaluated on ShipBenchv2 under a matched forward computational budget, APP-OFormer uses 625 backbone tokens and achieves a Flow NRMSE of 59.79% and a Hull $C_p$ RMSE of 0.0372. These results establish a neural operator tokenization method that balances efficiency and accuracy to support rapid ship hydrodynamic performance prediction. Our code and dataset are publicly available at this https URL 

---
# Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG 

**Authors**: Hua Ye, Yuqin Dai, Canran Xiao, Yongliang Shen, Jun Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.11788)  

**Abstract**: Agentic retrieval-augmented generation (RAG) uses workflows to retrieve and process evidence. However, training RAG policies is computationally expensive, while handcrafting workflows requires repeated case review and validation. Reusing past workflows offers an alternative, but previously effective workflows may become counterproductive under new conditions. We investigate failure modes in RAG workflow reuse and identify three phenomena: Workflow Reversal, Success Mismatch, and Noise Amplification Loop. These findings motivate verifying whether a workflow provides a benefit under the evidence conditions in which it is applied. To avoid ineffective reuse, we propose REMEDY-RAG with three stages: Discover, Verify, and Assemble. It extracts workflows from past executions, learns evidence-conditioned assignments from paired gains over no intervention, and independently verifies these assignments. An external workflow map selects a verified workflow or no intervention based on the initial evidence state. With the same verified workflow, evidence-conditioned admission raises macro F1 from 47.0 to 50.3 across three QA benchmarks. Across five benchmarks, REMEDY-RAG with a frozen Qwen3-8B executor reaches 50.8 macro F1, surpassing the strongest baseline while using 80.1% less offline adaptation compute. The map complements policy training and improves the performance of Qwen3-32B and GPT-5.4 without target-side rediscovery, reverification, or tuning. These results highlight the value of learning and verifying when past experience improves agentic RAG. 

---
# Governed Autonomous Nanoindentation on a Commercial Instrument with Large Language Model Agents 

**Authors**: Munireach Nannory, Stephen Puplampu, Sheryl Sanchez, Oliver Winkler, Vivek Chawla, Sergei Kalinin, Mahshid Ahmadi, Dayakar Penumadu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11787)  

**Abstract**: Self-driving laboratories are transforming chemistry and materials synthesis, yet mechanical testing, which tells whether a candidate material is worth pursuing, still waits for a person at the instrument: many commercial nanoindenters are operated mainly through closed graphical interfaces. Here we show that a team of AI agents can run such an instrument on its own, without any vendor programming interface, by driving its operator software through an allow-listed command layer. From a plain-English objective, a language model compiles machine-checkable goals, a vision-language agent reads the live microstructure, a Gaussian-process surrogate decides where to indent next, and a deterministic rule engine alone decides whether to continue. With a single authorization, the operator handed over the instrument for three hours. Working blind to the specimen's composition, the agents steered the indenter about 200 micrometers into an unexplored region and reached the hardest, stiffest phase they measured (4.3 GPa hardness, 189 GPa modulus), which elemental mapping later identified as an Fe-rich steel particle. On a graded Ta-Ti-Hf-Zr thin-film combinatorial library, the language model went further and chose the sites itself, consulting the surrogate as an advisor, and the campaign met its acceptance criteria. Across 113 logged decisions, the language model advised but never overrode the rule engine. By keeping reasoning flexible and authority deterministic, this architecture brings instruments never designed to be programmed into closed-loop experimentation, opening a path toward autonomous mechanical screening of materials libraries for discovery. 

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
# A Multi-modal Framework for Analyzing Factors of Advertisement Liking and Prediction of Purchase Intent Through Emotionomics 

**Authors**: Chandan Kumar Saha, Shahan Jamil Bhuiyan, Syeda Tanzina Farhin Toma, Tahmid Dawood, Md. Golam Rabiul Alam, Farhan Faruk  

**Link**: [PDF](https://arxiv.org/pdf/2612.11783)  

**Abstract**: Strategy of marketing has become a new challenge in the modern world. As global markets evolve, consumer preferences are also changing; therefore, to capture buyer attention, organizations are updating their policies of marketing based on the choice of user to increase sales potential. Advertisements are the primary method for products promoting and today it is available in every platform of media. While reaching consumer was always the goal, it was unclear which specific advertising factors drove the greatest impact. To address this research gap, this study examines the key drivers of successful advertising and identifies the specific factors that create a positive perception among consumers. By leveraging supervised machine learning algorithms, robust feature extraction methods, and advanced analytics, we identified the key determinants of "ad liking" and successfully predicted purchase intention through emotionomics. Ultimately, our findings reveal how multi-sensory and affective factors contribute to an advertisement's overall commercial success, providing actionable insights for designing more effective, data-driven marketing campaigns. 

---
# A Large-Scale Characterization of Human-Driven Agentic Workloads 

**Authors**: William Nixon, Muxin Tian, Yunjia Zheng, Haryadi S. Gunawi, Juncheng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11778)  

**Abstract**: Coding agents are becoming a rapidly growing source of LLM inference traffic, yet their workload characteristics remain poorly understood. Existing workload studies primarily focus on general LLM traffic, thus providing limited insight into the behavior of agentic workloads. In this work, we aim to bridge this gap by studying 3.7 months of production traffic from FreeInference, spanning 209B input tokens and 12K sessions across 13 agent harnesses, revealing workload properties hidden through traditional request-centric studies of LLM serving.
Our analysis shows that most agentic sessions are long-lived, consisting of bursts of LLM-tool loops separated by long user idle periods. Contexts grow substantially but are mostly cached, while outputs remain short, causing cache reads to dominate token volume and API cost. Active session latency is dominated by tool execution, yet tool parallelism remains uncommon. Prefix reuse is disrupted by long user idle periods and context mutations performed by the harnesses. We find that a 15-minute KV-cache retention time captures most practical reuse, while longer retention times provide diminishing returns at substantially higher storage cost. The trace and analysis pipeline used in this work are available at this https URL. 

---
# Partial backpropagation for efficient neural network training and adaptation 

**Authors**: Osmar Pinto Neto  

**Link**: [PDF](https://arxiv.org/pdf/2612.11777)  

**Abstract**: Omitting gradients from early network layers can reduce computation, but the resulting time savings depend on how omitted updates affect learning. We examined how update scheduling, optimizer-state treatment, and execution conditions influenced this tradeoff across convolutional neural network (CNN) and Vision Transformer (ViT) training and adaptation. In a prespecified nine-seed CIFAR-10 ResNet-18 confirmation, loss-gated partial backpropagation with Adam moment continuation (LGPB-MC) reduced training time by 10.24% relative to full Adam, with an accuracy difference of -0.548 percentage point within the 1.0-point noninferiority margin. CNN controls favored continuing prefix motion over freezing by 0.577 point; offline rate-matched schedules remained competitive. In a 300-epoch ViT experiment, loss gating incurred a 14.705-point accuracy deficit, compared with 1.227 points for matched periodic selection at comparable time savings. During five-epoch adaptation of trained ViT checkpoints, periodic updates saved 19.69-20.84% of complete time beyond optimized bfloat16 (BF16) execution, although one of two sources exceeded the 0.30-point accuracy screen. A prespecified Oxford-IIIT Pet evaluation used an ImageNet-pretrained ResNet-18, 24 fresh adaptation seeds, and an untouched official test set. Primary periodic-r4 refreshing saved 25.83% but failed the accuracy criterion (-0.558 point). Secondary prefix freezing saved 34.96%, with an accuracy difference of -0.114 point (95% CI -0.262 to +0.035), meeting the joint quality/time criterion. Partial backpropagation therefore provided useful savings under specific conditions; its practical value depended on the update policy and the training or adaptation setting. 

---
# Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control 

**Authors**: Emile Anand, Sarah Liaw, Richard Hoffmann, Jan van den Brand, Jacob Abernethy  

**Link**: [PDF](https://arxiv.org/pdf/2612.11776)  

**Abstract**: Pretrained diffusion and flow models typically generate every sample from noise, even when an existing one already satisfies much of a new condition. In this work, we study $\textit{generative control}$, the problem of updating a sample so that it meets a new condition while staying close to the original. We propose a simple training-free procedure that addresses this problem across modalities: partially corrupt the sample, then resume sampling under the new condition with the same pretrained model. Here, the amount of corruption balances accuracy to the new condition against faithfulness to the original sample. We analyze this process with tools from optimal transport and characterize the tradeoff between target accuracy and source faithfulness. We show how nested corruption channels reduce the divergence between source and target distributions, giving an explanation for the role of the noise level. Finally, our experiments, which sweep across image, video, and language generation, and robotic policy steering, show how pretrained generators can reuse existing samples across tasks and modalities, demonstrating the effectiveness of renoise-denoise for generative control. 

---
# Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents 

**Authors**: Srinivas Padmanabhuni  

**Link**: [PDF](https://arxiv.org/pdf/2612.11767)  

**Abstract**: Testing the replies of tool-using LLM agents is not enough. An agent may say it refused a request yet still send the email, or report success while leaving a ledger only partly updated. We present the Agentic AI Test Checklist, an open (CC BY 4.0) catalogue of 110 test designs for agent actions, in seven classes (terminal state, dependency ordering, handover and authorisation, prompt injection from untrusted content, tool allowlists, state drift across turns, metamorphic consistency) and four pillars (evals, security, privacy, responsible behaviour), of which 47 are marked highest priority (P0). A separate pack adds five further responsible-AI designs (undo, refusal explanation, consent, handoff to a human, persona fairness). Supporting data comprise 404 synthetic example inputs, 440 template-labelled synthetic traces and 92 golden oracle cases. The accompanying Apache-2.0 runner, agentest, executes 130 checks (the 110 designs plus 20 repository extensions) as universal rules over standard artifacts: OpenTelemetry GenAI traces, the A2A AgentCard and MCP tool annotations. Its rule path needs no account, network or LLM judge, and in our check repeated runs over 113 bundled agents gave byte-identical results, including with networking disabled. Each check returns pass, fail or n/a; missing evidence yields n/a, never a pass. We describe a label-locked validation protocol (fresh held-out batches, labels locked before predictions, two independent labellers and a human audit) and discuss where heuristic checks fall short. Mappings to OWASP, NIST AI RMF, NIST AI 600-1, ISO/IEC 42001 and MITRE ATLAS describe test coverage, not compliance. 

---
# Accelerating Streaming Data for AI with an Intelligent Memory Fabric 

**Authors**: John Clunan, Jim Torelli, Luca Scomparin, Benjamin Mencer, Larry Reback, Ryan Coffee  

**Link**: [PDF](https://arxiv.org/pdf/2612.11762)  

**Abstract**: Modern streaming AI systems used for live operation are often constrained at the data ingestion layer even before arriving at the inference layer where the computational research community has devoted substantially more attention to model-serving optimizations. We aim to address the data movement and write-path bottlenecks that determine whether the time-relevant data reaches the inference acceleration stage with sufficient throughput and determinism to be used in real-time decision support situations. We present performance results from benchmark tests of an Intelligent Memory Fabric that sustains up to 2 orders of magnitude higher image ingestion rate than the conventional baseline, achieving over 200,000 frames per second. This fabric is based on a post-quantum cryptographic (PQC) zero-trust architecture that consumes as low as 3 micro-second write latency. This alleviates the data movement bottlenecks that have constrained enterprise inference deployments and can also extend the service life of existing memory infrastructure. Collectively, these capabilities provide a foundational infrastructure for high rate data ingestion for streaming AI at enterprise scale. 

---
# Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning 

**Authors**: Soham Saha, Srijita Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.11761)  

**Abstract**: Demonstrations and preferences offer complementary forms of supervision in settings where environmental rewards are sparse or unavailable. Demonstrations provide explicit behavioral guid- ance, while preferences offer comparative feedback over pairs of trajectories. Most prior work assumes access to optimal teachers for single or both modalities, an assumption that is unrealistic in practice. We study the joint integration of sub-optimal demonstra- tions and preferences within an Adversarial Imitation Learning (AIL) framework, investigating how and at which stages preference signals derived from a sub-optimal reward model trained online or offline can most effectively complement sub-optimal behavioral demonstrations. To this end, we propose a principled multi-level integration operating at three levels: (i) data level, where demon- stration trajectories are reweighted via a preference-derived dis- tribution; (ii) discriminator level, where discriminator updates are softly regularized toward preference model scores to reduce the in- fluence of sub-optimal demonstrations; and (iii) policy level, where the value estimator is regularized to align with preference model signals, steering policy optimization toward preferred behavior. Ex- periments across five challenging continuous-control benchmarks from MuJoCo and Meta-World demonstrate that integration across discriminator and data significantly improves policy learning over prior non-preference and partial-preference baselines, under highly sub-optimal dual supervision. 

---
# NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language 

**Authors**: Brent Friedman, Abhiram Chundru, Arya Forutanpour, Yifan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.11756)  

**Abstract**: Coding agents can now build database-backed applications from written specifications. Existing benchmarks, however, grade either user-visible workflows or schema resemblance to a reference, leaving business logic and data integrity untested. We present NL2FullStack, a benchmark for data modeling and full-stack application generation from natural language. Given a business brief and an engineering contract, an agent must build a bootable Node/Express application on PostgreSQL whose backend implements the required workflows and whose database enforces the stated rules. Grading is deterministic, uses no LLM judge, and runs in three tiers covering database integrity, backend business logic, and interface wiring. Across 89 tasks with five attempts each, pass rates range from 33.5% (DeepSeek V4 Pro) to 67.6% (Claude Opus 4.8). Every model passes the database tier on 87-96% of attempts and the top three pass the interface tier on 89-93%. The separation of model performance comes from the backend tier, where pass rates range from 51% to 74%. The dominant backend failure is over-strictness. Every model rejects valid writes more often than it accepts invalid ones (2-9% against 1-3% of write probes), most often by enforcing a constraint the contract does not state. We release nine tasks with the grader, agent harness, and every graded attempt publicly, and hold out eighty as a private evaluation set. 

---
# Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification 

**Authors**: Jing Meng, Xinyu Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11754)  

**Abstract**: Fine-grained emotion classification (FEC), the task of distinguishing subtle distinctions among emotion categories, poses a challenging problem. Previous studies have introduced various supervised contrastive learning (SCL) methods, which can be classified into three main approaches: reweighting, cluster-guided pairs, and hard-pair set mining to optimise ambiguous boundaries. In this paper, we propose Overlap-Aware Soft-Information Noise-Contrastive Estimation, a contrastive loss that incorporates the annotation distribution to softly weight positive pairs and leverages the overlap of the raw label-set Jaccard to suppress false-negative signals in the contrastive denominator. SCL treats samples with ambiguous annotations in the GoEmotions dataset as hard negatives, while such pairs introduce potential false-negative signals and impair representation quality. Our approach mitigates this issue by utilising the dataset's raw annotation statistics as auxiliary supervisory signals, and therefore complementing extra column information to the native dataset. Finally, we evaluate our method on GoEmotions, achieving state-of-the-art (SOTA) performance. 

---
# A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana 

**Authors**: Nana Benyin E. N Essel-Biney, Isaac K. Y Aboah  

**Link**: [PDF](https://arxiv.org/pdf/2612.11748)  

**Abstract**: The scarcity of agricultural extension officers and labelled data in Ghana necessitates innovative solutions for crop disease management. This paper presents the design, implementation, and evaluation of a text-based AI advisory system for diagnosing crop pests and diseases in maize, tomato, and cassava, three staple crops central to Ghanaian food security. The system is grounded in Few-Shot Learning (FSL) using the SetFit framework, which fine-tunes a pre-trained Sentence Transformer through contrastive Siamese network training, enabling generalisation from as few as eight labelled examples per class. A structured dataset of 17,045 plant clinic consultation records was curated from 17,087 raw records and used to construct a 66-class few-shot classification task. Three model paradigms were benchmarked: TF-IDF with Logistic Regression (baseline), SetFit with allMiniLM-L12-v2, and DistilBERT fine-tuned end-to end. Under strict few-shot conditions (8 samples per class), TF-IDF achieved the highest raw accuracy (65.78%) while SetFit (46.28%) demonstrated substantially superior semantic embedding quality (cosine separation {\Delta}=0.519; Pearson \r{ho}=0.707) and more reliable confidence calibration (ECE=0.303 vs 0.613). DistilBERT failed entirely in the few-shot regime (2.08% accuracy), confirming that full fine-tuning is inappropriate for lowresource settings. We explicitly report this finding, as a substantive empirical contribution and analyse its causes, including the constrained, template-derived vocabulary of the plant clinic records. SetFit was selected and deployed due to its semantic reasoning capabilities and superior confidence calibration, demonstrating the viability of transformer-based FSL for data-scarce agricultural AI in developing regions. 

---
# IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents 

**Authors**: Yuncan Zhang, Yilang Tan, Wenshuang Shen, Zongze Yan, Fujun He, Wenqing Chen, Huaxiang Cai, Nianji Zhan, Zibin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11747)  

**Abstract**: Selectively replacing individual language-model invocations with smaller models can reduce inference cost in LLM agents. Yet an agent call is not an independent request: its output can alter subsequent actions, state transitions, observations, and computation. Local model quality and invocation cost therefore provide only a partial view of a substitution, whose effects may propagate through the rest of the workflow. We present IMPACT, a workload-agnostic intervention methodology for measuring conditional workflow responses to single-span model substitution. Starting from a common restored pre-invocation state, IMPACT uses a four-condition protocol to separate replay fidelity, continuation variation, baseline-model resampling, and candidate substitution. It estimates substitution effects from repeated matched baseline continuations, treating the recorded trajectory as one realization of the baseline workflow. IMPACT characterizes each intervention through local behavior, downstream propagation, final task quality and collateral state outcomes, and resource use, and relates these responses to conditions available before the target invocation. We instantiate IMPACT across six cohorts spanning AppWorld, LoCoMo, and SWE-bench, four agent implementations, and 88,080 live continuations. Across these populations, baseline executions vary, local agreement and final quality often diverge, and resource savings do not consistently align with task outcomes. The resulting conditional response atlas summarizes how substitution effects vary with execution context and population and provides evidence for offloading decisions under explicit quality, risk, and resource objectives. The code is available at: this https URL 

---
# PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing 

**Authors**: Ming Chen, Zhiyuan Ning, Yi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.11746)  

**Abstract**: Before any reviewer is assigned, a journal editor decides whether a manuscript merits external review. Yet this routine desk screening has no benchmark. We present PreReviewBench, the first controlled benchmark for journal desk screening. Because real desk decisions are confidential, we pair Web of Science papers published in 2025 with journals to construct proxy labels: true matches, within-field caliber surpluses and deficits, and cross-field scope mismatches. The 7,292 balanced paper-journal instances span four broad areas and 58 journals, supporting desk triage, branch-specific assessment (caliber fit or rejection cause), and transfer-journal recommendation. Evaluating four frontier LLM families, we find average triage accuracy of 0.965 on cross-field scope mismatches but only 0.572 on within-field caliber deficits, where blind expert-led review reproduces the triage labels perfectly. Transfer recommendation is weaker still, with the best Hit@1 at just 0.369. Models are also sensitive to input perturbations, and a cue suggesting that most papers merit review sharply shifts GPT-5.5's decisions. These results point to a clear division of labor: LLMs can already carry the scope side of desk screening, while caliber judgment stays with editors. PreReviewBench makes that harder half measurable: whether an in-scope paper is strong enough for its journal. 

---
# Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization 

**Authors**: Ismail Hossain Polas  

**Link**: [PDF](https://arxiv.org/pdf/2612.11745)  

**Abstract**: Decision models answer a typed question in one forward pass and return a probability for every option. I tested one hosted decision model, Jev, ten open decision models and one general-purpose language model on five Bengali tasks, zero-shot. Jev scored highest on all five tasks among the models run on the full test sets; on Belebele it reached 0.918 (95% CI 0.897 to 0.936). Rule-based romanization lowered every system's accuracy on every task it was applied to, by 13.5 to 35.9 points on average. To see how far tool-made romanization moves a system's answers compared with real typing, I used the Latin-script spelling that native speakers wrote for 1,500 Bengali Wikipedia sentences (the Dakshina dataset). These sentences have no labels, so I measured consistency with each system's own Bengali-script answer, not accuracy. All 12 systems kept that answer more often under the native-speaker romanization than under the rule-based one, by +3.3 to +12.9 points, and every interval excludes zero. Jev kept it 0.733 of the time against 0.672. A romanizer tuned on typed Banglish differed from the rule-based one by -1.8 to +4.5 points. The ordering of systems was almost the same under both spellings (Kendall tau = 0.89). On average over three tasks, all 11 systems with full test sets had confidence above accuracy, though not on every task (3 of 32 model-task cells were the other way). One temperature fitted on a separate development set lowered calibration error in all 26 model-task cells where it was tried, for 9 systems, and it helped less on rule-based romanized text. Code, tables and per-sentence predictions are at this https URL. 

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
# STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks 

**Authors**: Zhongqi Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.11738)  

**Abstract**: Fluid dynamics surrogate models based on deep learning have developed rapidly, but current works focus solely on single task, either predicting steady convergent flow fields or inferring unsteady time sequences. In this paper, we propose the Steady-Transient Predictor (STP), a parameter-level sharing multi-task computational fluid dynamics (CFD) surrogate model for both steady and unsteady tasks. The STP has an architecture of two branched encoders, one shared processor, and two branched decoders. Its processor consists of multiple Transolver modules connected in series, which learn the spatial operators of the two-dimensional incompressible Navier-Stokes equations. Its decoder on the transient branch consists of multiple MeshGraphNet (MGN) modules connected in series, which learn the time-discrete integration operator. We employ a batch-level alternating training strategy, enabling it to balance performance across both tasks while avoiding catastrophic forgetting. STP uses one set of trainable parameters to simultaneously solve both steady and transient tasks. The results show that STP successfully captured flow patterns in both tasks sharing one checkpoint, but few bad cases exist. We also trained the STP on two independent processors as an ablation experiment. The results showed that the shared architecture reduced the number of parameters by 24.05%, while improving accuracy by 7.87% for steady tasks. However, in transient tasks, accuracy for single-step predictions decreased by 11.91%, and the long-term extrapolation divergence rate increased by 33.91%. The model capability of STP, including the precision of physical field prediction and the ability to resist error accumulation and pattern collapse during autoregressive rollout, requires further research and optimization. 

---
# Coarse complexity hides long-lived memory in confined non-commutative random walks 

**Authors**: Yuhao Cai, Zhenzhang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.09719)  

**Abstract**: Artificial intelligence agents increasingly carry out multistep tasks that require successive tool calls and feedback. To avoid storing complete interaction histories, agents can summarize progress, for example by the number of completed steps. Yet two executions at the same level of progress may call for continuation or for backtracking, and progress alone cannot distinguish them. Common evaluations of such representations settle once the progress probabilities become stationary, while early experiences can shape later states for much longer. Here we formulate this problem using reversible random walks on finite state spaces. On spherically symmetric trees, node depth represents progress and root branches represent early choices. Starting from a stationary depth marginal with all non-root mass in one branch, the depth distribution stays stationary while the branch bias decays on the timescale of the slowest state contrast. Spectral decomposition identifies this contrast, and a discrete Hardy inequality bounds its relaxation time, which can grow exponentially with tree depth under outward bias. To test whether the phenomenon persists when different operation sequences reach the same state, we compare full random walks on finite Cayley balls of the three- and four-strand braid groups with equilibrium models projected onto geodesic length. In the largest outward-biased balls, full relaxation times are 247.28 and 24.48 times those of the length-projected models. These results provide a computable spectral criterion for testing whether simplified state representations retain the historical information needed for long-term prediction. 

---
# Arrow as Anchor: Inductive-Bias Guided Reaction Parsing for Chemical Diagrams 

**Authors**: Zezhong Wu, Ruochen Deng, Jianting Tang, Zewen Ding, Shizhuo Hou, Shida Wang, Haoyu Cao, Linli Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.09038)  

**Abstract**: Chemical reaction diagram parsing converts diagrams in patents and scientific articles into machine-readable structured reactions, enabling large-scale extraction of chemical knowledge. In complex multi-arrow layouts, entity grounding and role assignment require global spatial reasoning, while long structured decoding is susceptible to omissions and mis-groupings. We exploit an arrow-centric inductive bias: reactants, products, and conditions are typically arranged around arrows, whose types also encode reaction semantics. Our $A^3RP$ (Arrow as Anchor Reaction Parsing) first predicts a structured arrow list and then parses reactions conditioned on this explicit intermediate representation. A cascaded curriculum transfers arrow-conditioned parsing from privileged ground-truth arrow prompts to self-predicted arrows, and sequence-level optimization aligns structured outputs with task metrics. Using 1,240 manually annotated diagrams together with rule-generated synthetic layouts, $A^3RP$ achieves strong in-domain accuracy and public cross-dataset transfer, with its largest benefits on diagrams containing diverse arrow semantics and many reactions. The code repository is available at this https URL. 

---
# Late Activation: A Better Reward-Diversity Trade-off for RL-Tuned Flow Models 

**Authors**: Runguo Li, Zijia Wang, Minglei Wang, Aizierjiang Aiersilan, Liang He, Xi Xiao, Zixia Wang, Dezhen Lu, Qingpo Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02142)  

**Abstract**: Online reinforcement learning (RL) has become a standard way to align text-to-image flow models with human preferences, but it erodes a property users value as much as quality: variety. After RL tuning, the images for one prompt converge on one composition; on SD3.5-Medium tuned with DiffusionNFT, held-out CLIP diversity falls to 38% of the base model's. Rather than retrain with a new objective, as most existing remedies do, we ask where along the sampling path diversity is lost and whether the reward needs that loss. Switching the adapter off by noise level reveals a sharp asymmetry: the collapse happens in the first few high-noise steps, where the adapter steers every seed toward the same layout, while the reward added there is largely redundant, since later steps recover it from the base model's own composition. Training needs these steps; sampling does not. We therefore propose late activation: the base model composes the image and hands over to the adapter below a noise level {\tau}, with no retraining and no extra network evaluations. It keeps 96% of NFT's reward gain with 25% higher CLIP diversity and 23% less drift, beats early stopping and velocity or LoRA-weight scaling at matched reward, matches annealed guidance at half its sampling time, and holds across three rewards and four RL methods. Paired with a stronger training tilt, it improves on default NFT in reward and diversity at once, over ten training seeds per arm. Our noise-level attribution also offers a simple diagnostic of where RL tuning gains reward and loses diversity. 

---
# Infant Cry Detection In Noisy Environment Using Blueprint Separable Convolutions and Time-Frequency Recurrent Neural Network 

**Authors**: Haolin Yu, Yanxiong Li  

**Link**: [PDF](https://arxiv.org/pdf/2508.19308)  

**Abstract**: Infant cry detection is a crucial component of baby care system. In this paper, we propose a lightweight and robust method for infant cry detection. The method leverages blueprint separable convolutions to reduce computational complexity, and a time-frequency recurrent neural network for adaptive denoising. The overall framework of the method is structured as a multi-scale convolutional recurrent neural network, which is enhanced by efficient spatial attention mechanism and contrast-aware channel attention module, and acquire local and global information from the input feature of log Mel-spectrogram. Multiple public datasets are adopted to create a diverse and representative dataset, and environmental corruption techniques are used to generate the noisy samples encountered in real-world scenarios. Results show that our method exceeds many state-of-the-art methods in accuracy, F1-score, and complexity under various signal-to-noise ratio conditions. The code is at this https URL. 

---
